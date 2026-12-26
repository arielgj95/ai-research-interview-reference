# Data parallelism, ZeRO, and FSDP

Training a language model with 8 billion weights on one GPU would take years, and the training state would not even fit. So we use many GPUs. The simplest way to divide the work is to divide the *data*: every GPU gets a copy of the model and a part of the batch, all of them compute gradients at the same time, and then they agree on one common gradient. This is **data parallelism**.

Two questions follow at once. How do hundreds of machines agree on eight billion numbers several times per minute, without waiting most of the time? And why should each of them store the complete training state, if all these copies are equal? The answer to the first question is a small theory of communication. The answer to the second is called ZeRO, or FSDP in PyTorch.

We start with a model that has eight weights and with four machines, and do one complete training step on paper. Then we use the same ideas for real models.

| Part | The question that it answers |
|---|---|
| Eight weights on four ranks | What exactly is stored and sent in one step? |
| Distributed data parallel | When is the average of several gradients the right gradient? |
| Collectives and their cost | How long does it take until all have the sum, and what is the limit? |
| Overlap, buckets and scaling | When is the communication hidden behind the calculation? |
| ZeRO and FSDP | How can the copies share one training state? |
| Choosing a scheme | Which one do I take for my model and my machines? |
| Batch size, numerics and stragglers | What changes in the training itself when there are many ranks? |
| Sending less | What do compression and local steps save, and what do they cost? |
| Real processes, hangs and tests | How do I write, test and repair such a program? |

The chapter needs the gradient of a small network (Chapter 2), the optimizer Adam (Chapter 5) and the count of 16 bytes per weight from Chapter 40, which is repeated here. You need not have used two GPUs together before. All programs run on the CPU of one machine. How the *model* itself can be cut into pieces is the subject of Chapter 42, and how one runs a large job for weeks that of Chapter 43. The networks behind the communication are described in Chapter 98.

## Eight weights on four ranks

### The words

A **process** is a running program with its own memory. In distributed training, one usually starts one process per GPU, and all processes run the same program. Each has a number, its **rank**. With four processes the ranks are 0, 1, 2 and 3, and the number four is the **world size**. We write $N$ for it. A **node** is one computer, which often contains eight GPUs. The number of a process within its node is the **local rank**. It tells the process which GPU to use.

The processes cannot look into each other's memory. If one needs a number from another, the number must be sent as a **message**. A **process group** is a set of ranks that communicate with each other, for example all of them, or the eight ranks of one node. A **collective** is a communication in which all members of a group take part, such as "form the sum of our numbers and give it to everybody".

Two numbers describe a connection. The **latency** is the time that passes before the first byte arrives, whatever the size of the message. The **bandwidth** is the number of bytes per second once the data flow. For a small message the latency counts, for a large one the bandwidth.

### One step on one machine

Our model has two layers without activation functions. An input is a row $x$ of two numbers, and

```math
h=xW_1,\qquad \hat y=hW_2,\qquad
W_1=\begin{pmatrix}0&1\cr1&1\end{pmatrix},\qquad
W_2=\begin{pmatrix}-1&1\cr0&1\end{pmatrix}.
```

The loss of one example is half the squared length of the error $e=\hat y-y$. From the chain rule, the gradients for one example are

```math
\frac{\partial\ell}{\partial W_2}=h^\top e,\qquad
\frac{\partial\ell}{\partial W_1}=x^\top\left(eW_2^\top\right).
```

The batch has four examples. For the first one, $x=(1,0)$, so $h=(0,1)$ and $\hat y=(0,1)$. Its target is $(-2,2)$ and the error is $(2,-1)$. The gradient of $W_2$ is the column $(0,1)$ times the row $(2,-1)$, which gives the four numbers 0, 0, 2, −1, if we read the matrix row by row. The table shows all four examples.

| Example | $x$ | $h$ | $\hat y$ | Target | Error | Gradient of $W_1$ | Gradient of $W_2$ |
|---|---|---|---|---|---|---|---|
| 0 | 1, 0 | 0, 1 | 0, 1 | −2, 2 | 2, −1 | −3, −1, 0, 0 | 0, 0, 2, −1 |
| 1 | 0, 1 | 1, 1 | −1, 2 | −4, 4 | 3, −2 | 0, 0, −5, −2 | 3, −2, 3, −2 |
| 2 | 1, 1 | 1, 2 | −1, 3 | −1, 4 | 0, −1 | −1, −1, −1, −1 | 0, −1, 0, −2 |
| 3 | 2, 1 | 1, 3 | −1, 4 | −2, 5 | 1, −1 | −4, −2, −2, −1 | 1, −1, 3, −3 |
| Sum | | | | | | −8, −4, −8, −4 | 4, −4, 8, −8 |
| Mean | | | | | | −2, −1, −2, −1 | 1, −1, 2, −2 |

The loss of the batch is the mean of the four losses, 2.625, and its gradient is the mean of the four gradients, the last line. Now the optimizer changes the weights. We take Adam with the learning rate 0.1. Adam divides an average of the gradients by the square root of an average of their squares. In the very first step, both contain only the present gradient $g$, and after Adam's correction for the start, the quotient is $g/|g|$. So every weight moves by 0.1 against the sign of its gradient. The new weights are 0.1, 1.1, 1.1, 1.1 and −1.1, 1.1, −0.1, 1.1. The loss falls to 1.716.

### The same step on four ranks

Now give one example to each of four ranks. Every rank has a copy of the eight weights and of Adam's averages. Rank 0 calculates the first line of the table, rank 1 the second, and so on. After the backward pass the ranks have different gradients. If each used its own, the copies would drift apart. So they form the sum of their gradients, divide it by four, and all have the last line of the table. All use the same rule with the same numbers, so they end with the same new weights. Nobody has to send the weights.

Each rank did a quarter of the calculation. In return, there was an exchange. How can four ranks form a sum if they can only send messages?

The obvious way is that ranks 1, 2 and 3 send their numbers to rank 0, which adds and sends the result back. Then rank 0 receives three lists and sends three, while the others receive and send one. With 1,000 ranks, rank 0 would drown. The **ring** divides the work evenly.

### The sum in a ring, step by step

Take the four numbers of $W_2$. We cut the list into four parts, one per rank, so here each part is a single number. The ranks sit in a circle, and each sends only to the next one: 0 to 1, 1 to 2, 2 to 3, and 3 to 0.

In the first round each rank $r$ sends part $r-1$, and rank 0 sends part 3. Rank 0 sends its −1 to rank 1, which has −2 at this place and now has −3. At the same moment rank 1 sends its 3 (part 0) to rank 2, rank 2 sends −1 (part 1) to rank 3, and rank 3 sends 3 (part 2) to rank 0, which has 2 there and gets 5. In the second round each rank passes on the part that it has just changed. In the third round it does so again. The picture shows all numbers.

![Three rounds of a ring that adds the gradients of the second layer. Each part travels past all four ranks and collects their numbers.](../diagrams/ring-reduce-scatter-four-ranks.svg)

Follow part 0. It starts with the 3 of rank 1, passes rank 2, which adds 0, then rank 3, which adds 1, and arrives with the value 4 at rank 0, which adds its own 0. After three rounds each part has visited all four ranks. Rank 0 has the finished sum 4 of part 0, rank 1 has −4, rank 2 has 8 and rank 3 has −8. The sum is complete, but it is scattered over the ranks. This first half is therefore called a **reduce-scatter**. The word *reduce* stands for adding.

In the second half the finished numbers travel around the circle in the same way, and nobody adds anything any more. After three further rounds, everybody has all four. This half is an **all-gather**. Both halves together are an **all-reduce**: everybody has the complete sum.

Each rank has sent six numbers in six rounds, and all ranks were busy in all rounds. In FP32 these are 24 bytes. The list itself has 16 bytes. For $W_1$ the same happens once more, so a rank sends 48 bytes per step.

### What is stored four times

Let us count the memory of one rank. In FP32 a number takes 4 bytes. The eight weights need 32 bytes, their gradients 32, and Adam's two averages 64. Together this is 128 bytes on each of the four ranks. But all four store the same Adam averages and the same weights. After the reduction even the gradients are equal. This is where **ZeRO** begins.

*Stage 1.* After the first half of the ring, rank 0 has the finished gradient of part 0, rank 1 that of part 1, and so on. So let rank $r$ update only part $r$ of the weights. Then it needs only Adam's averages of this part, 16 bytes instead of 64. In the second half of the ring, the ranks send around the *new weights* instead of the gradients. Every rank stores 32 + 32 + 16 = 80 bytes, and it has sent 48 bytes as before.

*Stage 2.* A rank needs the finished gradient only for its own part. The rest can be thrown away as soon as it has been sent. This leaves 32 + 8 + 16 = 56 bytes.

*Stage 3.* Why should a rank keep all weights, if it uses the first layer only for a moment? Let it keep only its own quarter of each matrix. Before a layer is used, the ranks do an all-gather of this layer, and afterwards they throw the foreign parts away. What remains is 8 + 8 + 16 = 32 bytes, a quarter of everything.

### Stage 3 in slow motion

Stage 3 is the difficult one, so we follow the memory of one rank through the complete step. Before the step it has 2 weights and 4 Adam numbers, 24 bytes. We do not count the activations here, because they are the same in all schemes.

| Moment | Live bytes | Sent so far |
|---|---|---|
| Start | 24 | 0 |
| All-gather of $W_1$ | 40 | 12 |
| First layer calculated, $W_1$ thrown away | 24 | 12 |
| All-gather of $W_2$ | 40 | 24 |
| Second layer calculated, $W_2$ thrown away | 24 | 24 |
| All-gather of $W_2$ again, for the backward pass | 40 | 36 |
| Own full gradient of $W_2$ | 56 | 36 |
| Reduce-scatter: my part of the mean gradient | 60 | 48 |
| $W_2$ and its full gradient thrown away | 28 | 48 |
| All-gather of $W_1$ again | 44 | 60 |
| Own full gradient of $W_1$ | 60 | 60 |
| Reduce-scatter: my part | 64 | 72 |
| $W_1$ and its full gradient thrown away | 32 | 72 |
| Update of my two weights | 32 | 72 |

An all-gather or a reduce-scatter of 16 bytes costs each rank three messages of 4 bytes, so 12 bytes. There are three of them per layer: two gathers and one reduction. For two layers this gives 72 bytes, one and a half times the 48 bytes of before. This is the price of stage 3. The highest memory is 64 bytes, not 32, because one complete layer and its gradient are there for a moment. With two layers this moment is expensive. With 80 layers, one layer is small beside the rest.

Why must $W_2$ be gathered twice? The backward pass needs it to calculate $eW_2^\top$, the signal for the layer below. If the rank had kept the matrix, it would have saved the second gather and paid with memory. We will meet this choice again as an option of FSDP.

The program does the step on one machine and in stage 3, compares the results and prints the table.

```python
# One training step of a model with eight weights on four ranks, by hand rules.
import numpy as np

W1 = np.array([[0., 1.], [1., 1.]])
W2 = np.array([[-1., 1.], [0., 1.]])
X = np.array([[1., 0.], [0., 1.], [1., 1.], [2., 1.]])
Y = np.array([[-2., 2.], [-4., 4.], [-1., 4.], [-2., 5.]])

def gradients(W1, W2, x, y):
    """Mean gradients of half the squared error over the rows of x."""
    h = x @ W1
    e = h @ W2 - y
    return x.T @ (e @ W2.T) / len(x), h.T @ e / len(x), 0.5 * (e**2).sum(1).mean()

def adam_first_step(w, g, lr=0.1):
    """In the first step, Adam's two averages give g / |g|, which is the sign."""
    return w - lr * g / np.abs(g)

big1, big2, loss = gradients(W1, W2, X, Y)
print("one machine: loss", loss, "gradients", big1.ravel(), big2.ravel())
new = adam_first_step(W1, big1), adam_first_step(W2, big2)
print("loss after the step:", round(gradients(*new, X, Y)[2], 4))

RANKS, BYTES = 4, 4
local = [gradients(W1, W2, X[r:r + 1], Y[r:r + 1]) for r in range(RANKS)]
for r in range(RANKS):
    print(f"rank {r}: gradient of layer 2 = {local[r][1].ravel()}")

class Ledger:
    """Live bytes and sent bytes of one rank."""
    def __init__(self, start):
        self.live = self.peak = start
        self.sent = 0
        self.lines = [("start", start, 0)]
    def add(self, name, size, sent=0):
        self.live += size
        self.sent += sent
        self.peak = max(self.peak, self.live)
        self.lines.append((name, self.live, self.sent))

def sharded_step():
    """ZeRO stage 3: every rank keeps one number of each 2 x 2 matrix."""
    shards = [[W[r // 2, r % 2] for W in (W1, W2)] for r in range(RANKS)]
    gather = lambda k: np.array([s[k] for s in shards]).reshape(2, 2)
    full, part = 4 * BYTES, 1 * BYTES
    hop = (RANKS - 1) * part                 # an all-gather or a reduce-scatter
    led = Ledger(2 * part + 4 * part)        # weights and two Adam averages
    h = [X[r:r + 1] for r in range(RANKS)]
    kept = []
    for k in (0, 1):
        led.add(f"gather W{k + 1}", full, hop)
        W = gather(k)
        kept.append(h)
        h = [a @ W for a in h]
        led.add(f"forward {k + 1} done, free W{k + 1}", -full)
    d = [h[r] - Y[r:r + 1] for r in range(RANKS)]
    grads = [[None, None] for _ in range(RANKS)]
    for k in (1, 0):
        led.add(f"gather W{k + 1} again", full, hop)
        W = gather(k)
        G = [kept[k][r].T @ d[r] for r in range(RANKS)]
        led.add(f"full local gradient of W{k + 1}", full)
        d = [a @ W.T for a in d]
        total = sum(G) / RANKS               # the reduce-scatter
        for r in range(RANKS):
            grads[r][k] = total[r // 2, r % 2]
        led.add("reduce-scatter: my part", part, hop)
        led.add(f"free W{k + 1} and its full gradient", -2 * full)
    for r in range(RANKS):
        shards[r] = [adam_first_step(w, g) for w, g in zip(shards[r], grads[r])]
    led.add("update my numbers", 0)
    return gather(0), gather(1), led

s1, s2, led = sharded_step()
assert np.allclose(s1, new[0]) and np.allclose(s2, new[1])
for name, live, sent in led.lines:
    print(f"{name:38s} live {live:3d} B   sent so far {sent:3d} B")
print("peak", led.peak, "B; a full copy of all states needs", 8 * 4 * BYTES, "B")
```

The ranks never had more than one complete matrix, and still the new weights are exactly those of a single machine. The comparison inside the program checks this. Keep this picture in mind. Everything that follows are the same five or six actions with larger numbers.

### Practice

**Question (warm-up).** In the ring of the picture, which rank would hold the finished sum of part 2 after the first half, and how many ranks has this part visited?

*Answer.* Rank 2. The part started at rank 3, went to 0, 1 and 2, and so it contains the numbers of all four ranks after three messages.

**Question (calculation).** The same model runs on two ranks with two examples each. How many bytes does a rank store and send in stage 1 and stage 3?

*Answer.* Stage 1: weights 32, gradients 32, and half of Adam's 64 bytes, so 96. Stage 3: half of 128, so 64, plus one gathered matrix. An all-reduce on two ranks sends twice one half of the list, so 32 bytes for the 32 bytes of gradients. Stage 3 sends one half of each matrix three times: 3 · 2 · 8 = 48 bytes.

**Question (understanding).** Rank 3 uses the learning rate 0.2 by mistake. What happens in plain data parallelism, and what in stage 1?

*Answer.* In plain data parallelism the copy on rank 3 moves twice as far and is different from the others for ever, and nothing reports it. In stage 1 only rank 3 updates part 3, and all receive its result. So all copies stay equal, but part 3 of the model is trained with a wrong rate. Equal copies are no proof of a correct training.

## Distributed data parallel

### Gradient averaging

What we did with four examples works for any batch. Let $\mathcal B$ be the **global batch** with $B$ examples, and let $\mathcal B_r$ be the part on rank $r$. Example $i$ has the loss $\ell_i(\theta)$, where $\theta$ stands for all weights. Suppose that each rank has the same number of examples, $B/N$. We want the gradient of the mean loss. First we sort the sum by ranks, then we write the factor $1/B$ as $1/N$ times $1/(B/N)$:

```math
\nabla\mathcal{L}(\theta)
=\frac1B\sum_{i\in\mathcal B}\nabla\ell_i(\theta)
=\frac1B\sum_{r=0}^{N-1}\sum_{i\in\mathcal B_r}\nabla\ell_i(\theta)
=\frac1N\sum_{r=0}^{N-1}
   \underbrace{\frac{1}{B/N}\sum_{i\in\mathcal B_r}\nabla\ell_i(\theta)}_{\text{mean gradient on rank }r}.
```

So if each rank averages over its own examples and the ranks then average their results, the outcome is the gradient of the complete batch. This is a plain rearrangement of a sum, and it holds for every model whose loss is a mean over separate examples.

PyTorch does this with `DistributedDataParallel`, or **DDP**. Its [documentation](https://docs.pytorch.org/docs/2.16/generated/torch.nn.parallel.DistributedDataParallel.html) describes the contract. When the wrapper is created, the weights of rank 0 are sent to all others, so that all start equal. In each backward pass the gradients are averaged over the ranks. After that every rank runs its optimizer alone. By induction all copies stay equal: if they were equal before the step, they receive the same gradient and apply the same rule. The weights themselves are never sent again. Buffers, such as the running averages of batch normalization, are an exception. By default DDP sends those of rank 0 to all ranks before each forward pass.

DDP *averages*. If your loss is a sum over the examples and not a mean, the result is $N$ times smaller than that of one machine with the whole batch. The documentation warns of this case.

### When the average is not the large-batch step

The derivation used three assumptions, and each can fail without any error message.

**The loss of an example must not depend on the other examples.** Batch normalization breaks this. It subtracts the mean of the batch, and each rank sees only its own part. Let rank 0 have the values 1 and 3, and rank 1 the values 5 and 11. One machine normalizes all four with the mean 5 and the variance 14, which gives −1.07, −0.53, 0 and 1.60. On two ranks each pair is normalized alone, and we get −1, 1, −1, 1. The large difference between the ranks has vanished. **Synchronized batch normalization** (`SyncBatchNorm`) repairs it. The ranks exchange the number of values, their sum and the sum of their squares, here 4, 20 and 156. From these follow the mean $20/4=5$ and the variance $156/4-5^2=14$. It is wrong to average the two local variances: they are 1 and 9 with the mean 5. This misses the distance between the two groups. Contrastive losses, which compare each example with all others in the batch, need a similar exchange (Chapter 40). Layer normalization and RMSNorm work on one example at a time and have no such problem.

**The ranks must see different examples, and each example must be counted once.** The order of the data needs an agreement. `DistributedSampler` gives each rank every $N$-th index of a common random order. If five examples are divided between two ranks, one example is missing at the end. By [default](https://docs.pytorch.org/docs/2.16/utils/data.html) the sampler repeats examples from the beginning. Rank 0 gets the examples 0, 2, 4 and rank 1 gets 1, 3, 0. For training this hardly matters. For an evaluation it is wrong: if example 0 is the only one that the model answers correctly, the true accuracy is 1/5, but the measured one is 2/6. The option `drop_last=True` leaves out the remainder instead. For evaluations, let each rank process its share without repetitions, and add up numbers of correct answers and numbers of examples. The method `set_epoch` must be called before each epoch, because otherwise every epoch has the same order.

Random numbers need care too. All ranks must start from the same weights, but dropout masks and data augmentation should differ between the ranks. Otherwise the noise of all ranks is the same, and averaging does not reduce it. A usual pattern is one common seed for the initialization and the seed plus the rank for everything that belongs to the data.

```python
# Two things that data parallelism changes silently: who sees which example, and
# what batch normalization normalizes with.
import torch
from torch.utils.data.distributed import DistributedSampler

data = list(range(5))
for drop in (False, True):
    parts = [list(DistributedSampler(data, 2, r, shuffle=False, drop_last=drop))
             for r in range(2)]
    print("drop_last", drop, "->", parts)
right = torch.tensor([1.0, 0, 0, 0, 0])           # example 0 is the only correct one
index = torch.tensor([list(DistributedSampler(data, 2, r, shuffle=False))
                      for r in range(2)])
print(f"accuracy: true {right.mean():.3f}, with the repeated example"
      f" {right[index].mean():.3f}")
sampler = DistributedSampler(list(range(8)), 2, 0, seed=0)
first, second = list(sampler), list(sampler)
sampler.set_epoch(1)
print("rank 0, two epochs without set_epoch:", first, second, "with:", list(sampler))

x = torch.tensor([1.0, 3.0, 5.0, 11.0])           # rank 0 has 1, 3 and rank 1 has 5, 11
norm = lambda v: (v - v.mean()) / v.std(correction=0)
together = norm(x)
apart = torch.cat([norm(x[:2]), norm(x[2:])])
print("one batch:", [round(v, 2) for v in together.tolist()],
      "| two ranks:", apart.tolist())
# SyncBatchNorm exchanges counts, sums and sums of squares.
count, total, squares = 4, x.sum(), (x**2).sum()
mean, var = total / count, squares / count - (total / count) ** 2
print("from sums:", mean.item(), var.item(), "| average of the local variances:",
      (x[:2].var(correction=0) + x[2:].var(correction=0)).item() / 2)
```

**Each rank must have the same weight in the mean.** This fails most often in language models, so it gets its own section.

### Weight a rank by its supervised tokens

The loss of a language model is a mean over tokens, and the ranks rarely have equally many. Texts have different lengths, and the padding that fills the rows does not count. In fine-tuning, the tokens of the question often do not count either. A token that contributes to the loss is a **supervised** token.

Take a single weight. Rank A has one supervised token with the gradient 4. Rank B has three, each with the gradient 0. The mean over all four tokens is $4/4=1$. But if each rank calculates its own mean and the ranks average, they get $(4+0)/2=2$. The single token on rank A has received half of the total weight instead of a quarter.

In general, let rank $r$ have $k_r$ supervised tokens and let $g_r$ be the *sum* of their gradients. With $K=\sum_rk_r$ tokens in total, we want $\sum_rg_r/K$. DDP calculates the average of what the ranks deliver, so $\frac1N\sum_r(\cdot)$. If rank $r$ delivers

```math
N\thinspace\frac{g_r}{K},\qquad\text{then DDP returns}\qquad \frac1N\sum_rN\thinspace\frac{g_r}K=\frac{\sum_rg_r}K .
```

The factor $N$ cancels the division that DDP adds. In practice, each rank multiplies its loss *sum* by $N/K$ before the backward pass. For this it must know $K$, so the ranks first add their token counts with a small all-reduce.

A rank without any supervised token delivers zero, but it must still take part in the exchange. Otherwise the others wait for it. If all ranks together have no token, $K$ is zero and the division fails. Then all must agree to skip the step.

### The program behind DDP

What does DDP do inside? Interviewers like to ask for a small version, because it shows whether the candidate knows the order of the events. The key is a **hook**: a function that the library calls at a certain moment, here when the gradient of a weight is complete. The gradients of the last layer are complete first. Several gradients are collected in a **bucket**, a common buffer. When a bucket is full, its all-reduce starts in the background (`async_op=True`), and the backward pass continues with the earlier layers.

First we need a tool that starts several processes on one machine. `run_ranks` writes a text to a file, runs it in the given number of processes, collects what they print, and stops everything after a time limit. A distributed program that waits for a message that never comes would otherwise block for ever. The processes find each other through a common file, and they communicate through **Gloo**, the library that PyTorch uses for CPUs. For GPUs from NVIDIA the library is called **NCCL**.

```python
# Start real processes on this machine, with a time limit. Later programs use run_ranks.
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

PRELUDE = '''
import os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
rank, world, folder = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
torch.set_num_threads(1)
dist.init_process_group("gloo", init_method="file://" + folder + "/meeting",
                        rank=rank, world_size=world, timeout=timedelta(seconds=30))
'''

def run_ranks(body, world, limit=90, **settings):
    """Run the text `body` in `world` processes. Whoever needs longer is stopped."""
    environment = {"GLOO_SOCKET_IFNAME": "lo", **os.environ, **settings}
    with tempfile.TemporaryDirectory() as folder:
        program = Path(folder) / "program.py"
        program.write_text(PRELUDE + textwrap.dedent(body))
        command = [sys.executable, str(program)]
        jobs = []
        for rank in range(world):
            jobs.append(subprocess.Popen(
                command + [str(rank), str(world), folder], env=environment,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
        end = time.time() + limit
        outputs = []
        for job in jobs:
            try:
                out, _ = job.communicate(timeout=max(0.1, end - time.time()))
            except subprocess.TimeoutExpired:
                job.kill()
                out = job.communicate()[0] + "\nSTOPPED AFTER THE TIME LIMIT"
            lines = [l for l in out.splitlines() if not l.startswith("[Gloo]")]
            outputs.append("\n".join(lines))
    return outputs, [job.returncode for job in jobs]

hello = '''
mine = torch.tensor([[0., 0, 2, -1], [3, -2, 3, -2], [0, -1, 0, -2], [1, -1, 3, -3]])
mine = mine[rank]                          # the gradient of layer 2 on this rank

a = mine.clone()
dist.all_reduce(a)                         # sum, in place
b = torch.empty(1)
dist.reduce_scatter_tensor(b, mine)        # sum, but only my quarter
c = torch.empty(4)
dist.all_gather_into_tensor(c, b)          # put the quarters together
d = mine.clone()
dist.broadcast(d, src=1)                   # everybody gets the list of rank 1
print(f"rank {rank} of {world}:", "all-reduce", a.tolist(),
      "| reduce-scatter", b.tolist(), "| all-gather", c.tolist(),
      "| broadcast", d.tolist())
dist.barrier()
dist.destroy_process_group()
'''
outputs, codes = run_ranks(hello, 4)
print("\n".join(outputs), "\nexit codes", codes)
```

| Rank | After the all-reduce | After the reduce-scatter | After the all-gather | After the broadcast from rank 1 |
|---|---|---|---|---|
| 0 | 4, −4, 8, −8 | 4 | 4, −4, 8, −8 | 3, −2, 3, −2 |
| 1 | 4, −4, 8, −8 | −4 | 4, −4, 8, −8 | 3, −2, 3, −2 |
| 2 | 4, −4, 8, −8 | 8 | 4, −4, 8, −8 | 3, −2, 3, −2 |
| 3 | 4, −4, 8, −8 | −8 | 4, −4, 8, −8 | 3, −2, 3, −2 |

These are the numbers of our picture, now exchanged by four real processes. In a real job one would not write such a starter but use PyTorch's `torchrun`, for example `torchrun --standalone --nproc-per-node=4 train.py`. It starts the processes and gives each its numbers in the environment variables `RANK`, `LOCAL_RANK` and `WORLD_SIZE` ([documentation](https://docs.pytorch.org/docs/2.16/distributed/elastic/run.html)).

Now the small DDP. Look at three places: the buckets are filled in *reverse* order of the weights, because this is roughly the order in which gradients become ready. A bucket starts only when all earlier buckets have started, even if it is ready before them. And with `sync = False` nothing is sent, which we need for accumulation.

```python
# Data parallelism written by hand: buckets, hooks, and sums that run in the background.
mini_ddp = '''
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

class MiniDDP:
    """Average the gradients of all ranks during the backward pass."""
    def __init__(self, model, bucket_bytes):
        self.model = model
        for p in model.parameters():
            dist.broadcast(p.data, src=0)              # equal start
        self.buckets, size = [[]], 0
        for p in reversed(list(model.parameters())):   # backward order
            if size + p.numel() * p.element_size() > bucket_bytes and size:
                self.buckets.append([])
                size = 0
            self.buckets[-1].append(p)
            size += p.numel() * p.element_size()
        self.waiting = [len(b) for b in self.buckets]
        self.next, self.running, self.sync = 0, [], True
        for number, bucket in enumerate(self.buckets):
            for p in bucket:
                p.register_post_accumulate_grad_hook(
                    lambda p, number=number: self.ready(number))

    def ready(self, number):
        if not self.sync:
            return
        self.waiting[number] -= 1
        # Start full buckets, always in the same order on all ranks.
        while self.next < len(self.buckets) and self.waiting[self.next] == 0:
            bucket = self.buckets[self.next]
            flat = torch.cat([p.grad.flatten() for p in bucket]) / world
            work = dist.all_reduce(flat, async_op=True)
            self.running.append((bucket, flat, work))
            self.next += 1

    def finish(self):
        """After backward: wait, and copy the averages back."""
        for bucket, flat, work in self.running:
            work.wait()
            for p, part in zip(bucket, flat.split([p.numel() for p in bucket])):
                p.grad.copy_(part.view_as(p))
        started = len(self.running)
        self.waiting = [len(b) for b in self.buckets]
        self.next, self.running = 0, []
        return started

def network(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(6, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(),
                         nn.Linear(32, 3)).double()

torch.manual_seed(1)
X, Y = torch.randn(32, 6).double(), torch.randn(32, 3).double()
loss_of = lambda model, x, y: ((model(x) - y) ** 2).mean()

one = network(0)                                       # reference: the whole batch
loss_of(one, X, Y).backward()
want = torch.cat([p.grad.flatten() for p in one.parameters()])

model = network(rank)                                  # different start on purpose
mini = MiniDDP(model, bucket_bytes=4000)
x, y = X[rank::world], Y[rank::world]                  # my quarter of the batch
loss_of(model, x, y).backward()
started = mini.finish()
got = torch.cat([p.grad.flatten() for p in model.parameters()])

library = DDP(network(rank))                           # the same with PyTorch
loss_of(library, x, y).backward()
theirs = torch.cat([p.grad.flatten() for p in library.module.parameters()])

# Accumulate two halves; only the second one communicates.
model.zero_grad()
mini.sync = False
(loss_of(model, x[:4], y[:4]) / 2).backward()
mini.sync = True
(loss_of(model, x[4:], y[4:]) / 2).backward()
mini.finish()
twice = torch.cat([p.grad.flatten() for p in model.parameters()])
if rank == 0:
    gap = lambda g: f"{(g - want).abs().max().item():.0e}"
    print(f"{started} buckets | largest difference to one process: MiniDDP {gap(got)},"
          f" DDP {gap(theirs)}, MiniDDP with accumulation {gap(twice)}")
dist.destroy_process_group()
'''
outputs, codes = run_ranks(mini_ddp, 4)
print(outputs[0], codes)
```

All three gradients agree with that of one process up to 3 · 10⁻¹⁷, the rounding error of 64-bit numbers. The ranks started from different random weights on purpose. The broadcast at the beginning made them equal.

Why is the fixed order of the buckets necessary? The ranks run the same program, but not at the same speed, and the order in which gradients become ready can differ. Suppose that rank 0 starts the all-reduce of bucket 1 and rank 1 that of bucket 0. The library does not know their names. It joins the first call of rank 0 with the first call of rank 1 and adds numbers that do not belong together, or waits for ever. The [design notes of DDP](https://docs.pytorch.org/docs/2.16/notes/ddp.html) say that it always starts the reductions in the order of the bucket numbers for this reason.

**What if a weight gets no gradient?** Suppose that a branch of the network was not used in this step. Then its hook is never called, and its bucket never becomes full and is never averaged. If this happens on all ranks, DDP stops with an error in the next step. If it happens on one rank only, the others wait for it. With `find_unused_parameters=True`, DDP goes through the graph after each forward pass and marks unused weights as ready. This costs time in every step, so switch it on only when needed. If the graph is the same in every step, `static_graph=True` is the better choice.

### Accumulation without unnecessary traffic

With **gradient accumulation**, a rank calculates several small batches one after another, adds their gradients, and updates once (Chapter 40). It is enough to exchange the sum at the end. DDP offers the context `no_sync()` for this. Both the forward and the backward pass must be inside it, since DDP decides during the forward pass whether this step will communicate. Whoever puts only the backward pass inside gets the traffic after all.

The result is the same with and without `no_sync()`, but forgetting it costs four times the traffic with four small batches. The token weights must refer to the whole update: $K$ is the number of supervised tokens of all ranks in *all* small batches of this update. The laboratory near the end of the chapter does this with real processes.

### Practice

**Question (calculation).** Three ranks have 2, 5 and 1 supervised tokens. The means of their local gradients are 3, 0 and 8. What does plain DDP return, and what is right?

*Answer.* DDP returns $(3+0+8)/3=3.67$. The sums are 6, 0 and 8, so the right value is $14/8=1.75$. Each rank should multiply its loss sum by $3/8$.

**Question (reported, answered in our words).** *Describe the main types of distributed training. What does each device hold, and what must the backward pass communicate?* *(Reported: Roblox, PracHub, 2026, in our wording.)*

*Answer.* In data parallelism each device holds all weights and a part of the examples. The backward pass runs locally, and then the gradients are averaged. If the training state is sharded (ZeRO, FSDP), each device holds only a part of weights and states, gathers the weights of a layer before using it, and the backward pass ends each layer with a reduce-scatter. In tensor parallelism each device holds a part of every matrix and all devices work on the same examples. Then partial results of activations are exchanged in every layer, forward and backward. In pipeline parallelism each device holds some consecutive layers. It sends activations forward and their gradients backward. The last two are the subject of Chapter 42.

## Collectives and their cost

### Collective operations

We have met four collectives. Here is the complete family. Take two ranks with the lists 1, 2 and 3, 4. The table says what each rank has afterwards.

| Collective | Rank 0 | Rank 1 | Use in training |
|---|---|---|---|
| **Broadcast** from rank 0 | 1, 2 | 1, 2 | equal start, settings |
| **Reduce** to rank 0 | 4, 6 | nothing new | a loss for the log file |
| **All-reduce** | 4, 6 | 4, 6 | gradients in DDP |
| **Reduce-scatter** | 4 | 6 | gradients in ZeRO and FSDP |
| **All-gather** | 1, 2, 3, 4 | 1, 2, 3, 4 | weights in ZeRO and FSDP |
| **All-to-all** | 1, 3 | 2, 4 | tokens to experts (Chapter 42) |
| **Barrier** | unchanged | unchanged | wait until all have arrived |

In the all-to-all, each rank has one piece for each rank. Rank 0 keeps its 1 and sends its 2 to rank 1. Rank 1 sends its 3 to rank 0 and keeps its 4. Nothing is added.

The most important relation is the one that the ring uses:

```math
\text{all-reduce}=\text{reduce-scatter}\ \text{followed by}\ \text{all-gather}.
```

DDP uses the complete all-reduce. ZeRO puts the optimizer step between its two halves.

Two more relations help in deriving backward passes. A broadcast in the forward pass becomes a reduce in the backward pass, because a number that was copied to several places influences the loss through all of them, and these influences add up. For the same reason, an all-gather in the forward pass becomes a reduce-scatter in the backward pass. This is exactly what stage 3 does: it gathers the weights, and it reduce-scatters the gradients.

A sum can be formed in any order only if the operation allows it. Collectives assume that $(a+b)+c=a+(b+c)$. For floating-point numbers this is only approximately true, which will explain why two runs on different numbers of ranks do not agree to the last digit.

### The $\alpha$–$`\beta`$ cost model and ring all-reduce

How long does a collective take? We use the simplest useful model. A message of $m$ bytes takes

```math
\alpha+m\beta
```

seconds. Here $\alpha$ is the latency, the fixed cost of each message, and $\beta$ is the time per byte. If $\mathrm{BW}$ is the bandwidth in bytes per second, then $\beta=1/\mathrm{BW}$. Note the convention: this chapter and most papers on collectives use $\beta$ for *seconds per byte*. Chapter 98 writes $\beta$ for the bandwidth itself and divides by it. The model is the same.

We assume further that a rank can send one message and receive one at the same time at full speed, and that different pairs do not disturb each other. The time for the addition is neglected.

Let the list have $S$ bytes. The ring cuts it into $N$ parts of $S/N$ bytes. Each of the two halves has $N-1$ rounds, and a round takes $\alpha+\frac SN\beta$. So

```math
T_{\text{ring}}=2(N-1)\alpha+2\thinspace\frac{N-1}{N}\thinspace S\beta .
```

For our small list with $N=4$ and $S=16$ bytes, a rank sends $2\cdot\frac34\cdot16=24$ bytes in 6 rounds, as we counted by hand.

Look at the second term. The factor $2(N-1)/N$ is 1 for two ranks, 1.5 for four and 1.97 for 64. It never exceeds 2. **In a ring, the bytes per rank hardly grow with the number of ranks.** This is why data parallelism works at all with thousands of GPUs. The first term is different. It grows with $N$. For small lists on many ranks, the ring is slow.

**Quick exercise.** Four ranks each have a gradient of 64 MiB. How much does each rank send in the ring, and how many rounds are needed?

**Solution.** The parts have 16 MiB. There are 3 + 3 rounds, so each rank sends 6 · 16 = 96 MiB and receives as much.

**Sent or received or both?** Each rank sends 96 MiB and receives 96 MiB. Whoever adds both gets 192. The time is the same, because both happen at once. When you quote a volume, say which one you mean. NVIDIA quotes NVLink with both directions added, for example 900 GB/s for an H100, so one must calculate with 450 GB/s for sending.

**Bus bandwidth.** The measuring program `nccl-tests` prints two speeds. The first is $S/T$. It falls with the number of ranks even if the hardware works perfectly. The second multiplies it by the factor of the ring, $2(N-1)/N$ for an all-reduce. This **bus bandwidth** is the speed at which each rank really sends, and it can be compared with the data sheet ([description](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)). A value far below the hardware speed is a sign of a wrong configuration.

### No all-reduce needs fewer rounds, and none sends less

Is the ring good? To judge it, we ask what *no* method can do better. There are two limits.

**The number of rounds.** At first, each rank knows only its own numbers. In one round it can receive one message. After it, the rank knows at most what it knew before plus what the sender knew. So the number of ranks whose contributions a rank has heard of can at most double in each round. After $t$ rounds it is at most $2^t$. The final sum contains all $N$ contributions. Hence $2^t\ge N$, and at least $\lceil\log_2N\rceil$ rounds are necessary, where the brackets mean rounding up. For 1,024 ranks these are 10. The ring uses 2,046.

**The number of bytes.** Look at one position of the list, a single number per rank. We count the messages that carry a value for this position. One message carries one value, for example a partial sum of several contributions.

**Claim.** Any method that gives the sum of $N$ separate numbers to all $N$ ranks needs at least $2(N-1)$ such messages.

The proof is short. Put the messages in the order in which they arrive. If some arrive together, take any order among them. Consider the first moment at which some rank has the complete sum. Call this rank the winner.

*Before the moment.* Each of the other $N-1$ ranks must have sent at least one message, since its own contribution had to leave it to reach the winner. These messages have different senders, so there are at least $N-1$ of them.

*After the moment.* A message completes only the rank that receives it. So at this moment all other $N-1$ ranks are still without the complete sum. Each of them must receive at least one more message. These are again at least $N-1$.

Together this makes $2(N-1)$. The proof did not assume where the sum is formed. It covers the case in which several ranks form the same sum independently, as in recursive doubling, or in which partial sums are added at many places. Such methods can need *more* messages, but never fewer. ([Patarasuk and Yuan, 2009](https://www.cs.fsu.edu/~xyuan/paper/09jpdc.pdf), prove the same bound by induction.)

Now take the whole list of $S$ bytes. If values of different positions cannot be packed together, each position needs its own $2(N-1)$ transfers. All ranks together therefore receive at least $2(N-1)S$ bytes. Since there are $N$ ranks, some rank must receive at least the average:

```math
\text{received by the busiest rank}\ \ge\ 2\thinspace\frac{N-1}N\thinspace S .
```

The same holds for sending, because every byte that arrives was sent by a rank. The ring reaches this limit exactly. It is **bandwidth-optimal**.

What did we assume? First, that the contributions are independent numbers and are not compressed. Second, that only the $N$ ranks add and send. If a switch in the network adds, it is an additional participant that carries a part of the load, and the average over $N$ ranks no longer applies. We will see what this gains. Third, that all begin at the same time. Devraj et al. ([2025, preprint](https://arxiv.org/abs/2505.23523)) use the waiting time for a late rank to do part of the reduction among the others already, and so beat the bound in the time that counts after the last rank has arrived.

A short program confirms the count for few ranks by trying *all* possible orders of messages.

```python
# How few one-way messages can give every rank the sum of all? A complete search.
from itertools import permutations

def fewest_messages(n):
    """State: for each rank, the set of ranks whose numbers it has heard of."""
    everything = (1 << n) - 1
    start = tuple(1 << r for r in range(n))
    level, seen, count = {start}, {start}, 0
    while True:
        if any(all(k == everything for k in state) for state in level):
            return count
        following = set()
        for state in level:
            for a, b in permutations(range(n), 2):
                new = list(state)
                new[b] |= state[a]           # a tells b everything it knows
                # Ranks are interchangeable, so keep one order of each state.
                following.add(min_form(new, n))
        level = following - seen
        seen |= level
        count += 1

def min_form(state, n):
    best = None
    for p in permutations(range(n)):
        moved = [0] * n
        for r in range(n):
            moved[p[r]] = sum(1 << p[q] for q in range(n) if state[r] >> q & 1)
        best = tuple(moved) if best is None or tuple(moved) < best else best
    return best

for n in (2, 3, 4):
    print(f"{n} ranks: {fewest_messages(n)} messages, 2(N-1) = {2 * (n - 1)}")
```

It finds 2, 4 and 6 messages for two, three and four ranks. This is a check of the statement and not a proof for all $N$. The proof is above.

### Algorithms between the bounds

The ring has the best traffic and the worst number of rounds. Other methods lie elsewhere. Chapter 98 follows some of them with four lists and a simulation. Here is the comparison, for $N$ a power of two.

**Recursive doubling.** In round $j$ each rank exchanges its *complete* list with the partner at distance $2^j$: first the neighbour, then the one at distance 2, then 4. The number of lists in the sum doubles each time. With our four ranks, ranks 0 and 1 first both get 3, −2, 5, −3 for $W_2$, and ranks 2 and 3 both get 1, −2, 3, −5. Then 0 exchanges with 2 and 1 with 3, and all have 4, −4, 8, −8. Two rounds instead of six, the smallest possible number. But each rank has sent 8 numbers instead of 6. In general it sends $\log_2N$ complete lists.

**Recursive halving and doubling.** First each rank sends only the half of the list that its partner will care for, then half of the half, and so on. This is a reduce-scatter. In the second phase, the finished pieces are exchanged in the opposite order and double in size. With $N=2^k$, the first phase sends $S/2+S/4+\dots+S/2^k$. This sum is $S(1-2^{-k})=\frac{N-1}NS$. The second phase sends the same again. So the traffic is as small as in the ring, and there are only $2\log_2N$ rounds. The method is known from Rabenseifner and from Thakur, Rabenseifner and Gropp (2005).

**Trees.** In a tree the sums go up from the leaves to a root, and the result goes down again. A list that is sent in one piece needs $2\log_2N(\alpha+S\beta)$ for this. One improves it in two ways. The list is cut into many small pieces that follow one another, as cars on a road. This is called **pipelining**. And one uses two trees at once, so that a rank that must forward data in one tree is a leaf in the other. In this **double binary tree** (Sanders, Speck and Träff, 2009), all connections are used, and the time approaches $2\log_2N\cdot\alpha+2S\beta$ in the ideal case. NCCL uses such trees ([Hu et al., 2025](https://arxiv.org/abs/2507.04786)).

| Method | Rounds | Bytes sent per rank | Good for |
|---|---|---|---|
| Ring | $2(N-1)$ | $2\frac{N-1}NS$ | long lists, few ranks |
| Recursive doubling | $\log_2N$ | $S\log_2N$ | very short lists |
| Halving and doubling | $2\log_2N$ | $2\frac{N-1}NS$ | all sizes, if the network has no bottlenecks |
| Double binary tree | about $2\log_2N$ | about $2S$ | medium and long lists, many ranks |
| Lower limit | $\lceil\log_2N\rceil$ | $2\frac{N-1}NS$ | |

With $\alpha=5$ microseconds and 25 GB/s, the laboratory below calculates these times in milliseconds:

| Ranks, size | Ring | Doubling | Halving–doubling | Double tree | Limit |
|---|---|---|---|---|---|
| 1,024, 1 kB | 10.23 | 0.050 | 0.100 | 0.100 | 0.050 |
| 64, 1 MB | 0.709 | 0.270 | 0.139 | 0.140 | 0.079 |
| 64, 1 GB | 79.4 | 240.0 | 78.8 | 80.1 | 78.8 |
| 1,024, 1 GB | 90.2 | 400.1 | 80.0 | 80.1 | 79.9 |

On paper, halving and doubling is nearly always best. Why does nobody use only this? Its first round sends half of the list to a partner at the other end of the machine, and all ranks do so at once. If they share cables, our assumption that pairs do not disturb each other fails. A ring talks only to neighbours. So libraries keep several methods and choose by size and network. In NCCL the variable [`NCCL_ALGO`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) can force a choice for tests. Its documentation lists ring, tree, two methods for reductions in network switches (Collnet), two for NVSwitch (NVLS), and PAT. If it is not set, NCCL chooses by itself, and this is the recommended state.

**All-to-all.** The direct method sends $N-1$ separate messages of $S/N$ bytes. **Bruck's algorithm** (1997) needs only $\lceil\log_2N\rceil$ rounds. Number the pieces by the distance that they must travel. In round $j$, a rank forwards to the rank at distance $2^j$ all pieces whose distance contains the power $2^j$ in its binary form. A piece with distance 5 = 4 + 1 travels in round 0 by one place and in round 2 by four places. Each round moves about half of the data, so the traffic is about $\frac S2\log_2N$ instead of $\frac{N-1}NS$. Fewer messages, more bytes: useful for small pieces.

### Ring versus tree all-reduce

From which size on is the ring faster than the double tree? Set both times equal:

```math
2(N-1)\alpha+2\thinspace\frac{N-1}NS\beta=2\log_2N\cdot\alpha+2S\beta .
```

Bring the bytes to one side. Because $1-\frac{N-1}N=\frac1N$, only $\frac2NS\beta$ remains there, and $2(N-1-\log_2N)\alpha$ on the other. So

```math
S^\ast=\frac{N\alpha}{\beta}\big(N-1-\log_2N\big).
```

For longer lists the ring wins, for shorter ones the tree. The limit grows with the *square* of $N$. With $\alpha=5$ microseconds and 25 GB/s it is 4 MB for 8 ranks. A gradient bucket of 25 MB is larger, so the ring is right. For 1,024 ranks it is 130 GB. No list is that long, and the tree always wins. For 1 MB the ring needs 10.3 ms there and the tree 0.18 ms.

### What hierarchical reduction saves

Within a node, GPUs are connected by NVLink with hundreds of GB/s. Between nodes, there is usually one network card per GPU with 25 to 50 GB/s. Let there be $M$ nodes with $G$ GPUs each, and write $\beta_{\text{in}}$ and $\beta_{\text{out}}$ for the time per byte within and between nodes.

If all $GM$ GPUs form one long ring, every round waits for the slow hops between the nodes. The time is about $2S\beta_{\text{out}}$. In this ring, only one of the $G$ cards of a node sends to the next node, and the others do nothing.

A **hierarchical** all-reduce has three phases. First, each node does a reduce-scatter inside. Every GPU now holds a $G$-th of the sum of its node. Second, the GPUs with the same number in all nodes do an all-reduce of their part, all $G$ groups at the same time, each over its own card. Third, each node does an all-gather inside:

```math
T_{\text{hier}}\approx2\thinspace\frac{G-1}{G}S\beta_{\text{in}}+2\thinspace\frac{M-1}{M}\thinspace\frac SG\beta_{\text{out}}.
```

The slow term has become $G$ times smaller. For a gradient of 2 GB on 16 nodes with 8 GPUs, 300 GB/s inside and 25 GB/s outside, the long ring needs 159 ms and the hierarchical method 30 ms. This is why a job should fill complete nodes, and why networks are often built so that GPU number $i$ of every node hangs on the same switch (**rail-optimized**, Chapter 98).

### Follow the bytes across two nodes

Let us count this with small numbers. Eight ranks have a list of 160 MB. Ranks 0 to 3 are in one node and 4 to 7 in the other.

In one long ring, each rank sends $2\cdot\frac78\cdot160=280$ MB to its neighbour. There is one crossing from the first node to the second (3 to 4) and one back (7 to 0). So 280 MB cross in each direction.

In the hierarchical method, each rank first has a quarter, 40 MB, of the sum of its node. Each rank exchanges it with its partner in the other node and adds. So four times 40 MB, 160 MB, cross in each direction. For this saving, the ranks sent 120 MB for the reduce-scatter and 120 MB for the all-gather *inside* the nodes, where it is cheap.

The same program checks an example of overlap that we need in the next section: three buckets are ready after 2, 6 and 9 ms, and their transfers take 5, 4 and 3 ms.

```python
from fractions import Fraction

flat_per_direction = 2 * Fraction(7, 8) * 160
hierarchical_per_direction = 4 * (160 // 4)
assert (flat_per_direction, hierarchical_per_direction) == (280, 160)
assert 2 * Fraction(3, 4) * 160 == 240
free_at = 0
finish = []
for ready, duration in [(2, 5), (6, 4), (9, 3)]:
    free_at = max(ready, free_at) + duration
    finish.append(free_at)
assert finish == [7, 11, 14] and finish[-1] - 9 == 5
```

### In-network reduction

What if the switch can add? Each rank sends its $S$ bytes to the switch once, and the switch sends the sum of $S$ bytes back to each. Per direction this is $S\beta$ instead of $2\frac{N-1}NS\beta$: 1.75 times less for 8 ranks and nearly 2 times less for many. Our lower limit is not violated. The switch receives and sends as well, and has taken over a part of the load.

NVIDIA offers this under the name SHARP in InfiniBand networks and in NVSwitch. The second is called NVLS in NCCL and is switched on by default where the hardware has it (NVLink 4 with Hopper GPUs and later, according to the documentation). The additions now happen in the arithmetic of the switch and in its order. For gradients in short formats one should check which precision it uses.

### Measure it: does the formula hold on this machine?

Formulas like these are often quoted and seldom tested. The next program measures the all-reduce of Gloo between processes on one computer, an Intel i9-12900KF with 16 cores, for lists from 16 bytes to 16 MiB and for 2, 4, 8 and 16 processes. The [source code of Gloo](https://github.com/pytorch/gloo/blob/main/gloo/allreduce.cc) shows that its default method is a ring. We determine $\alpha$ and $\beta$ from the runs with *two* processes only, and then predict the others with the formula.

```python
# Measure all-reduce on this machine and compare it with the formula of the ring.
import json
import numpy as np

measure = '''
import json
sizes = [4 ** k for k in range(2, 13)]                 # 16 bytes to 16 MiB
result = {}
for size in sizes:
    x = torch.zeros(size // 4)
    repeat = 60 if size < 2 ** 20 else 12
    times = torch.zeros(repeat)
    for i in range(repeat + 5):                        # five calls to warm up
        dist.barrier()
        start = time.perf_counter()
        dist.all_reduce(x)
        if i >= 5:
            times[i - 5] = time.perf_counter() - start
    dist.all_reduce(times, op=dist.ReduceOp.MAX)       # the slowest rank counts
    result[size] = times.median().item()
if rank == 0:
    print("RESULT" + json.dumps(result))
dist.destroy_process_group()
'''

def one_run(world):
    text = run_ranks(measure, world, limit=60)[0][0]
    table = json.loads(text.split("RESULT")[1])
    return np.array([float(k) for k in table]), np.array(list(table.values()))

worlds, repeats = (2, 4, 8, 16), 3
times = {}
for world in worlds:
    runs = [one_run(world) for _ in range(repeats)]
    size = runs[0][0]
    times[world] = np.array([t for _, t in runs])

# T = 2 (N-1) alpha + 2 (N-1)/N S beta. Fit alpha and beta with two ranks only.
two = np.median(times[2], 0)
A = np.stack([np.full(len(size), 2.0), size], 1) / two[:, None]
alpha, beta = np.linalg.lstsq(A, np.ones(len(size)), rcond=None)[0]
print(f"from two ranks: alpha = {alpha * 1e6:.0f} us, 1/beta = {1e-9 / beta:.2f} GB/s")
print("bytes      " + "".join(f"   N={w}: ms (range)  ring" for w in worlds))
for i, s in enumerate(size):
    line = f"{int(s):9d} "
    for w in worlds:
        t = times[w][:, i] * 1e3
        ring = (2 * (w - 1) * alpha + 2 * (w - 1) / w * s * beta) * 1e3
        line += f" {np.median(t):7.3f} ({t.min():.3f}-{t.max():.3f}) {ring:6.3f}"
    print(line)
for w in worlds:
    bus = 2 * (w - 1) / w * size[-1] / np.median(times[w][:, -1]) / 1e9
    print(f"N={w}: 16 MiB, bytes sent per rank and second {bus:.2f} GB/s,"
          f" all ranks together {w * bus:.1f} GB/s")
```

The numbers are medians, in milliseconds, of three separate runs. In each call the slowest rank counts. Other programs were running on the machine at the same time, so your numbers will differ.

| List | 2 ranks: measured, ring | 4 ranks | 8 ranks | 16 ranks |
|---|---|---|---|---|
| 1 KiB | 0.076, 0.084 | 0.34, 0.25 | 0.87, 0.58 | 2.17, 1.25 |
| 256 KiB | 0.12, 0.13 | 0.42, 0.32 | 0.98, 0.66 | 2.38, 1.33 |
| 16 MiB | 3.6, 2.9 | 9.0, 4.5 | 18.9, 5.6 | 36.1, 6.6 |

For two ranks the formula fits within about 25 percent for the three rows, which is no surprise, because it was fitted to them. The fit gives $\alpha=42$ microseconds and 5.9 GB/s. For short lists the prediction for more ranks has the right form: the time grows with the number of rounds. But the cost per round grows too, from 38 microseconds with two ranks to 72 with sixteen.

For long lists the formula is wrong by a factor of more than five. It says that 16 ranks need hardly more time than 8, since the bytes per rank hardly grow. The measurement says that the time doubles whenever the number of ranks doubles. The last lines of the output show why. Each rank sends 4.7 GB/s with two ranks but only 0.9 GB/s with sixteen, while *all ranks together* send 9 to 14 GB/s in every case. So there seems to be one common road with a nearly fixed total speed, and not a separate road for each pair. In one computer, all messages go through the same memory. If a common road carries $C$ bytes per second, the total traffic of $2(N-1)S$ bytes takes $2(N-1)S/C$. With $C=14$ GB/s and 16 ranks this is 36 ms, as measured. That the memory is the bottleneck is our explanation and was not tested separately. The fit itself is not very stable: two other complete runs gave 47 and 67 microseconds and 3.7 and 4.7 GB/s. With the slowest of these fits the error for 16 ranks is a factor of 3.6 instead of 5.5. The doubling of the time with the number of ranks was the same.

So the famous sentence "the ring needs the same time for any number of ranks" is a statement about networks in which every pair of neighbours has its own full connection. If eight ranks share one network card, or if many jobs share an oversubscribed switch, the measured curve will look like ours. Before you trust a formula, measure with the number of ranks that you will use. This experiment says nothing about NCCL or GPUs. It says that the assumptions of the model matter more than its algebra.

### Practice

**Question (reported, answered in our words).** *Which collectives does large-model training use, and for what?* *(Reported: Amazon, PracHub, 2025, in our wording.)*

*Answer.* All-reduce averages gradients in data parallelism and adds partial results in tensor parallelism. Reduce-scatter and all-gather are its two halves. ZeRO and FSDP use the reduce-scatter for gradients and the all-gather for weights. Broadcast distributes the initial weights. All-to-all sends tokens to experts. I would add the costs: for a list of $S$ bytes, about $2S$ sent per rank for an all-reduce, and $S$ for each half.

**Question (calculation).** An all-reduce of 200 MB on 16 ranks with 50 GB/s and $\alpha=5$ microseconds: how long do a ring and recursive doubling take?

*Answer.* Ring: 30 rounds, 0.15 ms, plus $2\cdot\frac{15}{16}\cdot0.2/50$ s = 7.5 ms, together 7.65 ms. Doubling: $4\cdot(0.005+4)$ = 16.0 ms.

**Question (understanding).** Where does the proof of the lower limit fail, if each rank's list contains only zeros except for one place?

*Answer.* The messages can then be compressed, because a rank can send "only place 17, value 3" instead of the complete list. The proof assumed that each value of each position has to be sent. Sparse gradients use exactly this gap.

## Overlap, buckets and scaling

### Overlapping communication with backward

During the backward pass the gradients of the last layer are ready first and those of the first layer last. So the exchange need not wait for the end. DDP starts the all-reduce of a bucket as soon as it is full, and the calculation of the earlier layers goes on at the same time. A part of the communication is then **hidden** behind the calculation. The part that is still running when the backward pass has ended is **exposed**. Only the exposed part makes the step longer.

We can calculate this with a simple timetable. Bucket $j$ is ready at the time $r_j$, and its transfer takes $c_j$. The connection handles one bucket after the other. So bucket $j$ starts when it is ready *and* the one before it is finished. It ends at

```math
f_0=0,\qquad f_j=\max(r_j,f_{j-1})+c_j .
```

If the backward pass ends at the time $T_b$ and $f$ is the end of the last bucket, the exposed time is $\max(0,f-T_b)$.

**Example.** The backward pass takes 9 ms. Three buckets are ready at 2, 6 and 9 ms and need 5, 4 and 3 ms. The first runs from 2 to 7. The second is ready at 6 but must wait until 7, and ends at 11. The third is ready at 9, waits until 11 and ends at 14. So 5 ms are exposed. Someone who forgets the queue would say that the third bucket ends at 9 + 3 = 12.

The last bucket is always the critical one. It becomes ready near the end of the backward pass, so there is nothing left to hide it.

### Choosing the bucket size

By default a bucket of DDP has 25 MiB (`bucket_cap_mb`). Is that good? Small buckets start early, but each pays the fixed costs of a collective. Large buckets pay them rarely, but the last one is long and exposed. Somewhere in between is the best size. We can derive it.

Suppose that the backward pass takes $T_b$ seconds and produces $Q$ bytes of gradients at a constant rate. A bucket of $b$ bytes costs $\alpha_e+bc$. For a ring, $\alpha_e=2(N-1)\alpha$ is the fixed cost of the complete collective, and $c=2\frac{N-1}N\beta$ is the time per byte of the list. A new bucket is ready every $bT_b/Q$ seconds.

If the connection finishes a bucket before the next one is ready, there is never a queue. Then only the last bucket is exposed, for $\alpha_e+bc$. This argues for small buckets. But if they are too small, the connection cannot keep up, and a queue builds up that grows until the end. The condition for keeping up is

```math
\alpha_e+bc\le\frac{bT_b}{Q}.
```

Bring the terms with $b$ to one side, $\alpha_e\le b\left(\frac{T_b}Q-c\right)$, and divide. The smallest bucket that keeps up is

```math
b^\ast=\frac{\alpha_e}{T_b/Q-c},\qquad\text{exposed time}\approx\alpha_e+b^\ast c .
```

This works only if $T_b/Q>c$, which means $Qc< T_b$: all transfers together must be shorter than the backward pass. If not, no bucket size can hide them.

**Example.** 2 GB of gradients, a backward pass of 200 ms, 64 ranks, 25 GB/s and $\alpha=5$ microseconds. Then $\alpha_e=126\cdot5$ microseconds $=0.63$ ms. All transfers together take 158 ms, less than 200. The formula gives a bucket of 29.6 MB and 3.0 ms of exposed time. The simulation in the laboratory below finds its best value at 31 MB with 3.1 ms. With buckets of 1 MB, 1,218 ms are exposed because of the queue, and with 1 GB, 79 ms because of the long last bucket.

The default of 25 MiB is near this optimum, but only by the choice of our numbers. In the simulation, 25 MB already gives 10 ms, since it lies just *below* the limit and a queue builds up. To the left of the best size the exposed time rises steeply, to the right only slowly (100 MB give 8.5 ms). So it is safer to choose too large than too small. The authors of DDP measured the same trade-off ([Li et al., 2020](https://arxiv.org/abs/2006.15704)): on 16 GPUs with NCCL, 10 to 25 MB were best for a ResNet-50 and 50 MB for the larger BERT.

In a real run the overlap is never perfect. The collectives use some of the compute units and the memory of the GPU, so the calculation becomes slower while they run. A [report of 2026](https://arxiv.org/abs/2611.18075) (He et al., preprint) gives a number: overlapped matrix products were slowed down by 33 percent in the median, and by 4 percent with a new version of NCCL that uses no compute units.

### When does data parallelism scale?

Now we ask for the whole gradient, without details about buckets. Can the exchange hide behind the calculation at all?

A dense Transformer needs about 2 operations per weight and token in the forward pass and 4 in the backward pass (Chapter 12). Let the model have $P$ weights, let each rank process $T$ tokens per step, and let the GPU really perform $F$ operations per second. The backward pass takes $4PT/F$ seconds. The gradients in BF16 have $2P$ bytes. An all-reduce on many ranks sends about twice this, $4P$ bytes, in $4P/\mathrm{BW}$ seconds. The exchange fits into the backward pass if

```math
\frac{4P}{\mathrm{BW}}\le\frac{4PT}{F}\qquad\Longleftrightarrow\qquad T\ge\frac F{\mathrm{BW}} .
```

The number of weights has cancelled. A larger model has more to send, but also more to calculate. **What counts is the number of tokens that each rank processes between two exchanges.** With $F=150$ TFLOP/s and 25 GB/s, each rank needs at least 6,000 tokens. Over NVLink with 300 GB/s, 500 are enough.

**Two different windows.** You will also meet the condition $T\ge\frac23F/\mathrm{BW}$, which gives 4,000 tokens for the same numbers. Earlier editions of this chapter used it, and two of the programs below still print it. It compares the exchange with the *whole* step of $6PT/F$ seconds, including the forward pass. If the exchange is to be hidden at all, this condition is certainly necessary, whatever the schedule. But in plain DDP no gradient exists during the forward pass, so this part of the step cannot hide anything. The backward pass is the honest window, and the limit is $F/\mathrm{BW}$, as in Chapters 75 and 98. If someone quotes such a rule, ask which window it uses. With activation checkpointing the backward pass contains one more forward pass, 6 instead of 4 operations, and then the condition is $\frac23F/\mathrm{BW}$ again, for another reason.

Faster GPUs raise $F$. If the network stays the same, more tokens per rank are needed. That is why networks must grow with the GPUs.

Can we simply take more tokens per rank? Memory limits this, and accumulation helps: with four small batches per update, one exchange stands against four times the calculation. But the global batch $NT$ grows too, and above a certain size a larger batch no longer helps the learning. A later section derives this **critical batch size**. So with a fixed useful global batch, there is a largest useful number of ranks. Beyond it one must divide the model itself (Chapter 42).

### Scaling efficiency

Two experiments are called scaling. In **weak scaling** each rank keeps its batch, and the global batch grows with $N$. In **strong scaling** the global batch is fixed and each rank gets less. Weak scaling looks good for much longer, because $T$ does not change. The **efficiency** is the throughput with $N$ ranks divided by $N$ times the throughput with one.

Amdahl's law describes strong scaling. If a fraction $f$ of the work of one machine cannot be divided, then $N$ machines need $f+(1-f)/N$ of the time, and the speed-up is

```math
\frac1{f+(1-f)/N}\le\frac1f .
```

With $f=0.02$ and 64 ranks this is $1/(0.02+0.0153)=28$, and it can never exceed 50.

Usual reasons for poor scaling are exposed communication, ranks that wait for data, unequal sequence lengths, slow machines, and hidden synchronization. The last one is easy to overlook. Each call of `.item()` or `print` with a GPU tensor makes the CPU wait until the GPU has finished, and then no work is queued any more.

### Follow one exchange from bytes to time

Eight ranks average 80 MB of gradients in a ring with 25 GB/s. The parts have 10 MB. Each rank sends seven of them in each half, together 140 MB, and receives as many. The transfer takes $140/25=5.6$ ms plus 14 times $\alpha$.

Is this good? The question cannot be answered yet. If the backward pass takes 30 ms and the first bucket is ready after 3 ms, nearly everything is hidden, and an exchange twice as fast would gain almost nothing. If the backward pass takes 4 ms, the exchange dominates the step. So always put the traffic beside the calculation *at the same time*. And measure it under the placement of the real job. Eight connections that are fast one at a time need not be fast all together, as our experiment has shown.

### Practice

**Question (calculation).** Buckets are ready at 4, 8 and 12 ms, the backward pass ends at 12 ms, and each transfer takes 5 ms. How much is exposed? What if the transfers took 3 ms?

*Answer.* The ends are 9, 14 and 19, so 7 ms are exposed. With 3 ms the ends are 7, 11 and 15, so 3 ms: no queue, only the last bucket.

**Question (calculation).** A GPU reaches 400 TFLOP/s and has 50 GB/s of network. How many tokens per step does each rank need? And with a hierarchical all-reduce on nodes with eight GPUs?

*Answer.* $4\cdot10^{14}/(5\cdot10^{10})=8{,}000$ in one long ring. In the hierarchical method each card carries an eighth, so about 1,000 tokens are enough for the network part. The phases over NVLink come on top.

**Question (diagnosis).** You double the number of GPUs at a fixed global batch, and the step becomes only 10 percent shorter. What do you calculate first?

*Answer.* The tokens per rank and the limit $F/\mathrm{BW}$. If the tokens per rank have fallen below the limit, the exchange is exposed and the step can hardly become shorter. If they are far above it, the reason lies elsewhere: data loading, stragglers or synchronization. Then I look at a timeline of all ranks.

## Memory: the cost of replication

Now to the second question of the beginning. In mixed precision with Adam, each weight costs 16 bytes: 2 for the weight in BF16, 2 for its gradient, and 12 for the optimizer. The 12 are a **master copy** of the weight in FP32, which receives the updates, and the two averages of Adam, also in FP32 (Chapter 40 derives this).

In plain data parallelism every rank stores all of it. A model with 7 billion weights needs 112 GB on each GPU, before a single activation is stored. On a GPU with 80 GB it cannot be trained, no matter how many GPUs there are. More GPUs bring more memory, but the scheme fills it with more copies of the same numbers. DDP adds its buckets, which are a second copy of the gradients. With `gradient_as_bucket_view=True` the gradients live directly in the buckets, and this copy disappears.

## ZeRO: removing the redundancy

The Zero Redundancy Optimizer, **ZeRO** ([Rajbhandari et al., 2020](https://arxiv.org/abs/1910.02054)), divides the training state among the $N$ ranks and leaves the calculation of data parallelism unchanged. Such a part is called a **shard**. We already know the three stages from the small model. Now with the 2 + 2 + 12 bytes and any $N$. We write $\Psi$ for the number of weights.

**Stage 1: divide the optimizer states.** Every rank still has all weights and all gradients, 4 bytes per weight. Of the 12 bytes it keeps an $N$-th. After the backward pass, a reduce-scatter gives each rank the finished gradient of its shard. The rank updates its part of the master copy, rounds it to BF16, and an all-gather distributes the new weights. The memory is $(4+12/N)\Psi$ bytes.

**Stage 2: divide the gradients too.** As soon as a bucket of gradients has been reduce-scattered during the backward pass, the rank keeps its shard and frees the rest. This gives $(2+14/N)\Psi$ bytes, plus the bucket that is just being filled. The weights are still complete everywhere, so stage 2 does not help the forward pass.

**Stage 3: divide the weights too.** Every rank keeps an $N$-th of everything, $16\Psi/N$ bytes. Before a layer runs, its weights are gathered, and afterwards they are freed. The layers that are complete at the moment come on top.

![Bytes that each of eight ranks stores for one weight, and bytes that it sends per step in BF16.](../diagrams/zero-stages-bytes-per-parameter.svg)

**The traffic.** We count the bytes that a rank sends for BF16 numbers, 2 bytes each, on many ranks, so that $(N-1)/N$ is nearly 1. A reduce-scatter or an all-gather of all weights or gradients then costs $2\Psi$ bytes. (For the eight ranks of the picture the factor is $\frac78$, which gives 3.5 instead of 4 and 5.25 instead of 6 bytes per weight.)

| Scheme | Stored per rank | Exchanges per step | Sent per rank |
|---|---|---|---|
| DDP | $16\Psi$ | all-reduce of the gradients | $4\Psi$ |
| ZeRO-1 | $4\Psi+12\Psi/N$ | reduce-scatter of gradients, all-gather of weights | $4\Psi$ |
| ZeRO-2 | $2\Psi+14\Psi/N$ | the same, bucket by bucket | $4\Psi$ |
| ZeRO-3, FSDP | $16\Psi/N$ + gathered layers | all-gather of weights forward and again backward, reduce-scatter of gradients | $6\Psi$ |

Stages 1 and 2 send as much as DDP, because DDP's all-reduce *is* a reduce-scatter and an all-gather. Only the content of the second half has changed: new weights instead of finished gradients. Stage 3 must gather twice and so sends one and a half times as much.

**Example.** With $\Psi=7.5\cdot10^9$ and $N=64$, DDP needs 120 GB per rank, ZeRO-1 31.4 GB, ZeRO-2 16.6 GB and ZeRO-3 1.9 GB plus gathered layers. These numbers are also in the paper.

**The same bytes, but not the same time.** Stage 1 is often called free. For the bytes this is right. For the time it is not quite. In DDP, both halves of the exchange can hide behind the backward pass. In stages 1 and 2 the all-gather sends *new* weights. They exist only after the optimizer step, when the backward pass is over. In a simple program this half is exposed. A good one starts the next forward pass at the same time and gathers the weights layer by layer just before they are needed. So in an interview I would say: the same volume, but another place in the timetable.

Libraries also differ in what they really send. PyTorch's `ZeroRedundancyOptimizer` divides only the optimizer and is used together with DDP. DDP still does its complete all-reduce, and then each rank [broadcasts](https://docs.pytorch.org/docs/2.16/distributed/optim.html) its updated weights to the others. That is $6\Psi$ and not $4\Psi$. It assigns whole tensors to ranks and does not cut them. In [DeepSpeed](https://www.deepspeed.ai/docs/config-json/), the stage is chosen in the configuration under `zero_optimization`. The documentation we read gives as defaults `overlap_comm: false`, so the overlap must be switched on, and buckets of $5\cdot10^8$ elements. In BF16 one such bucket has 1 GB, which may be too much for a small GPU.

**ZeRO-3 is still data parallelism.** Each rank calculates complete layers for its own examples. The *storage* is divided and not the *work* on a layer. Therefore the activations per rank are the same as in DDP, and so is the need for enough tokens per rank. After stage 3 the activations are often the largest part of the memory, and checkpointing becomes important. Tensor parallelism, which divides matrices and activations, is another idea (Chapter 42).

### ZeRO-1 with real processes

The following program contains a complete ZeRO-1 step in about twenty lines. It packs all gradients into one flat list, filled up with zeros so that it can be divided by four. Then it does the reduce-scatter, clips, lets AdamW update only the own quarter, and gathers. A second model is trained in one process with the complete batches for comparison.

```python
# ZeRO-1 with real collectives: reduce-scatter, my part of Adam, all-gather.
zero_one = '''
import torch.nn as nn
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(6, 32), nn.Tanh(), nn.Linear(32, 3)).double()
twin = nn.Sequential(nn.Linear(6, 32), nn.Tanh(), nn.Linear(32, 3)).double()
twin.load_state_dict(model.state_dict())               # trained on one process
X, Y = torch.randn(320, 6).double(), torch.randn(320, 3).double()

numbers = sum(p.numel() for p in model.parameters())
padded = -(-numbers // world) * world                  # round up to a multiple
flat = torch.zeros(padded, dtype=torch.float64)

def pack(tensors):
    out = torch.zeros(padded, dtype=torch.float64)
    torch.cat([t.flatten() for t in tensors], out=out[:numbers])
    return out

part = padded // world
mine = nn.Parameter(pack([p.data for p in model.parameters()])[rank * part:][:part])
optimizer = torch.optim.AdamW([mine], lr=0.01)         # states for my part only
reference = torch.optim.AdamW(twin.parameters(), lr=0.01)
sent = 0
for step in range(10):
    x, y = X[step * 32:][:32], Y[step * 32:][:32]
    reference.zero_grad()
    ((twin(x) - y) ** 2).mean().backward()
    nn.utils.clip_grad_norm_(twin.parameters(), 0.5)
    reference.step()

    model.zero_grad()
    ((model(x[rank::world]) - y[rank::world]) ** 2).mean().backward()
    mine.grad = torch.empty_like(mine)
    dist.reduce_scatter_tensor(mine.grad, pack([p.grad for p in model.parameters()]))
    mine.grad /= world
    square = mine.grad.square().sum()                  # my part of the squared norm
    dist.all_reduce(square)
    mine.grad *= min(1.0, 0.5 / (square.sqrt().item() + 1e-6))
    optimizer.step()
    dist.all_gather_into_tensor(flat, mine.data)
    start = 0
    for p in model.parameters():
        p.data.copy_(flat[start:start + p.numel()].view_as(p))
        start += p.numel()
    sent += 2 * (world - 1) * part                     # what a ring would send
gap = max((p - q).abs().max().item()
          for p, q in zip(model.parameters(), twin.parameters()))
if rank == 0:
    state = sum(v.numel() for v in optimizer.state[mine].values() if v.dim())
    print(f"{numbers} parameters, padded to {padded}; this rank keeps {state} numbers"
          f" of Adam instead of {2 * numbers}")
    print(f"largest difference to one process after 10 steps: {gap:.0e};"
          f" ring traffic {sent // 10} numbers per step")
dist.destroy_process_group()
'''
outputs, codes = run_ranks(zero_one, 4)
print(outputs[0], codes)
```

The two models agree up to 1 · 10⁻¹⁶ after ten steps with clipping. Each rank holds 162 of Adam's 646 numbers. Note the line with `square`. Each rank has only a part of the gradient, so the squared lengths of the parts are added with a small all-reduce before the root is taken. If one forgets it, each rank clips by a different factor, and no error message appears.

### Offloading

**ZeRO-Offload** ([Ren et al., 2021](https://arxiv.org/abs/2101.06840)) puts the optimizer states into the memory of the CPU and runs the optimizer there. In each step the gradients go to the CPU and the new weights come back, together about 4 bytes per weight. This is possible if the step is long enough to hide these transfers. **ZeRO-Infinity** ([Rajbhandari et al., 2021](https://arxiv.org/abs/2104.07857)) extends this to the weights and to solid-state disks. Weights that live on the CPU must travel in each forward and backward pass, which is much slower. Chapter 40 calculates when such a transfer can be hidden.

## Fully Sharded Data Parallel

**FSDP** is the implementation of stage 3 in PyTorch ([Zhao et al., 2023](https://arxiv.org/abs/2304.11277)). There are two versions. The older one wraps the model in the class `FullyShardedDataParallel`. The newer one, **FSDP2**, is a function `fully_shard`, and the [documentation](https://docs.pytorch.org/docs/2.16/distributed/fsdp.html) recommends it for new programs. What follows describes FSDP2 as documented for PyTorch 2.16, unless we say otherwise.

### Units

Each call of `fully_shard(module)` creates one **unit**. All weights of a unit are gathered together in one collective, and their gradients are reduce-scattered together. One applies the function from the inside to the outside: first to each Transformer block, then to the whole model. The last call collects the weights that belong to no block, such as the embedding and the output matrix.

Units play the role of the buckets. If you call the function only for the whole model, all weights are gathered at once. The memory for the complete model is needed again, and nothing overlaps. If the units are too small, each pays the latency of a collective. One unit per block is the usual choice.

### Shards as DTensors

How is a unit cut? The old FSDP joins all weights of a unit into one long list, fills it up and cuts it into equal parts. A rank then holds, say, the end of one matrix and the beginning of another. This is efficient, but hard to work with. FSDP2 cuts each weight separately along its first dimension, so each rank holds complete rows of every matrix.

Such a divided matrix is described by a **DTensor**, a distributed tensor. It knows the full shape, the group of ranks (a **device mesh**) and its **placement**. There are three placements. `Shard(0)` means: cut along dimension 0, each rank has its rows. `Replicate()` means: every rank has everything. `Partial()` means: every rank has a summand, and the sum has not been formed yet. The gradient after a local backward pass is of the last kind. The collectives are then nothing else than changes of the placement:

| From | To | Collective |
|---|---|---|
| Shard | Replicate | all-gather |
| Partial | Shard | reduce-scatter |
| Partial | Replicate | all-reduce |
| Shard(0) | Shard(1) | all-to-all |

This table is part of the [documentation of DTensor](https://docs.pytorch.org/docs/2.16/distributed/tensor.html), where the method is called `redistribute`. Chapter 47 describes how the same idea lets a compiler plan complete programs.

The cut follows `torch.chunk`. This has a consequence that is easy to miss. If 6 rows are divided among 4 ranks, `chunk` gives 2, 2, 2 and 0 rows. The last rank holds nothing of this matrix. For matrices with thousands of rows this does not matter. For bias vectors, small heads and many ranks it does.

### The life of a unit in one step

**Forward.** Before the unit runs, its shards are gathered. In mixed precision they are converted to BF16 first. After the unit has run, the full weights are freed, if `reshard_after_forward=True`.

**Why gather again?** Take a layer $y=Wx$, and let $g_y$ be the gradient of the loss with respect to its output. A small change $\delta x$ of the input changes the output by $W\delta x$ and so the loss by $g_y^\top W\delta x=(W^\top g_y)^\top\delta x$. The gradient with respect to the input is thus $W^\top g_y$. For this the complete matrix is needed. The gradient of the weights is $g_yx^\top$ and does not need $W$.

**Backward.** The unit is gathered again. The rank calculates its complete local gradient. A reduce-scatter forms the mean and leaves each rank its shard. Then the full weights and the full gradient are freed. At the end the optimizer updates the shards.

With `reshard_after_forward=False` the weights stay until the backward pass. This saves the second gather, so $4\Psi$ instead of $6\Psi$ bytes for the units that do it. In return, all of them are complete at the end of the forward pass. By default this is used only for the outermost unit, because its weights are needed again immediately when the backward pass begins.

**Prefetching.** A gather should be finished when its unit begins. So the gather of the *next* unit runs while the present one calculates. In the backward pass FSDP2 does this by itself. In the forward pass the CPU usually runs ahead of the GPU and starts the next gather early enough. If it does not, `set_modules_to_forward_prefetch` starts it explicitly.

**Accumulation.** With several small batches per update there are two possibilities. Either each small batch ends with a reduce-scatter, and only shards are accumulated. Or one switches it off with `set_requires_gradient_sync(False)` and accumulates the complete gradients, which costs the memory that stage 3 wanted to save. In both cases the weights are gathered for *every* small batch again. In DDP accumulation makes the traffic per token smaller. In FSDP it does so only for the gradients.

### Mixed precision

FSDP keeps the shards in FP32. They *are* the master copy. The policy `MixedPrecisionPolicy(param_dtype=torch.bfloat16)` converts them on the way into the gather, which halves its traffic. A permanent BF16 copy does not exist. The gradients of the shards are stored in the type of the weights, FP32. So a rank has 4 bytes for the weight, 4 for the gradient and 8 for Adam. This is again 16 bytes per weight divided by $N$, but composed differently than in the ZeRO paper.

With which precision are the gradients added? This is `reduce_dtype`. Here an update changed the behaviour. If the option is not set, versions before 2.15 reduced in `param_dtype`, for example BF16. Since 2.15, the type of the gradient of the original weights is used, which is FP32 for FP32 weights. The old FSDP still behaves in the old way. So after an update of PyTorch the reduce-scatter can suddenly send twice as many bytes, and be more exact. Set the option explicitly.

### FSDP's peak memory

How much does a rank need at the worst moment? With prefetching, two gathered units can be there during the backward pass, the present and the next one, and also the complete gradient of the present unit. If all three are in BF16 and the largest unit has $\Psi_u$ weights,

```math
M_{\text{peak}}\approx\frac{16\Psi}{N}+3\cdot2\Psi_u .
```

For 70 billion weights in 80 blocks on 64 ranks, the shards need 17.5 GB. One gathered block has 1.75 GB. The peak is 17.5 + 5.25 = 22.8 GB. Activations, buffers for the communication and the losses of the allocator come on top. With gradients reduced in FP32 the last unit counts 4 bytes per weight.

The largest unit decides. An embedding for 128,000 tokens with 8,192 numbers each has one billion weights, more than a block of this model. And if the whole model is one unit, $\Psi_u=\Psi$, and nothing is gained at the peak.

**A smaller calculation.** A model with 7 billion weights on eight ranks, and two units of 400 million weights gathered: $16\cdot7/8=14$ GB plus $2\cdot0.4\cdot2=1.6$ GB, together 15.6 GB, still without gradient buffers and activations.

### A memory peak between two layers

Here is an example in which the peak is not where one expects it. Eight ranks train a model with three units A, B and C, with 200, 350 and 150 million weights. The states cost 16 bytes per weight before the division. A gathered unit needs 2 bytes per weight, and so does an unreduced gradient. The next unit is always prefetched. Is a budget of 3 GB per rank enough for this part?

The shards need $700\cdot10^6\cdot16/8=1.4$ GB. The complete units have 0.4, 0.7 and 0.3 GB.

*Forward.* While A runs, B is already there: $0.4+0.7=1.1$ GB. While B runs, C is there: 1.0 GB. So the peak is $1.4+1.1=2.5$ GB.

*Backward.* The order is C, B, A. During C we have C, the prefetched B and the gradient of C: $0.3+0.7+0.3=1.3$ GB. During B we have B, A and the gradient of B: $0.7+0.4+0.7=1.8$ GB. During A: $0.4+0.4=0.8$ GB. The peak is at B with $1.4+1.8=3.2$ GB. The budget of 3 GB is too small.

Without prefetching B would need only $1.4+0.7+0.7=2.8$ GB. That fits, but now each gather delays the calculation. Memory and time are exchanged for each other.

What if all three units keep their weights after the forward pass? Then all are complete at its end: $1.4+1.4=2.8$ GB. The second gather is saved. Each rank would have received $\frac78$ of the 1.4 GB in it, 1.2 GB. Whether the step becomes faster by this, the bytes alone do not tell. If the gather was hidden, nothing is gained.

### Hiding FSDP's communication

When is FSDP as fast as DDP? Compare each phase with its own traffic. A unit has $\Psi_u$ weights, and each rank processes $T$ tokens. In the forward pass, $2\Psi_uT$ operations stand against one gather of $2\Psi_u$ bytes. In the backward pass, $4\Psi_uT$ operations stand against a gather and a reduce-scatter, $4\Psi_u$ bytes. Both give the same condition:

```math
T\ge\frac{F}{\mathrm{BW}} .
```

This is the same as for DDP with the honest window. The additional traffic of FSDP hides behind the forward pass, which DDP cannot use. (One often reads that FSDP needs 1.5 times as many tokens, 6,000 instead of 4,000. This compares the 6,000 with the condition of the whole step for DDP.)

In practice FSDP is still more sensitive. Its gathers must be finished *before* a layer can start, while DDP only has to finish before the optimizer. Every unit has two or three collectives with their own latency. And with accumulation, $T$ must be counted for *one* small batch, since the gathers are repeated for each.

### Hybrid sharding

If all $N$ ranks share one set of shards, each gather goes through the whole cluster, also over the slow network. **Hybrid sharding** (HSDP) divides the training state only within a group of $N_s$ ranks, for example one node. The groups are complete copies of each other. Gathers and reduce-scatters stay inside a group, on fast connections. Then the ranks with the same shard in different groups average their gradient shards with an all-reduce.

The memory is $16\Psi/N_s$, so it depends on the size of the group and not on that of the cluster. What crosses the network? Only the all-reduce of the shards, $2\Psi/N_s$ bytes of BF16 gradients per rank, and so about $4\Psi/N_s$ sent. For $N_s=8$ this is an eighth of the $4\Psi$ of an all-reduce in one long ring, and the same as in the hierarchical all-reduce.

In FSDP2 one passes a device mesh with two dimensions, copies first and shards second. A middle way exists too: `reshard_after_forward` may be an integer. Then the weights are, after the forward pass, kept in larger shards within a small group, so that the second gather is short.

### ZeRO++

**ZeRO++** ([Wang et al., 2023](https://arxiv.org/abs/2306.10209)) attacks each of the three exchanges of stage 3 between the nodes. Let the size of the model in 16-bit numbers be 1. Stage 3 sends 3.

The forward gather sends weights rounded to 8 bits, in small blocks with a scale each: 0.5. For the backward gather each node keeps a second copy of the weights, divided among its own GPUs. So this gather stays inside the node: 0 between the nodes, paid with memory. The gradients are sent with 4 bits, and first reduced inside the node: 0.25. Together 0.75 instead of 3.

The price is rounding errors in the weights of the forward pass and in the gradients, more memory and additional calculations. The authors report up to 2.16 times the throughput on 384 GPUs, and that the accuracy was preserved in their tests. The gain is large where the communication is exposed: small batches per GPU or slow networks. In DeepSpeed the three parts are separate switches, `zero_quantized_weights`, `zero_hpz_partition_size` and `zero_quantized_gradients`, all off by default.

Do not confuse the second copy with hybrid sharding. In HSDP *all* states exist once per group. In ZeRO++ only the 16-bit weights do, and everything else stays divided among all ranks.

### FSDP2 with real processes

FSDP2 also runs on CPUs with Gloo, so we can look at it without a GPU. The program counts the collectives of one step, prints shards, trains three steps on four ranks, saves, and trains three further steps. Then it starts again with *two* ranks, loads the saved states and trains the same three steps. The result is compared with a single process that did all six steps.

```python
# PyTorch's FSDP2 on four CPU processes against one process; then save and reload.
import shutil

fsdp_program = '''
import torch.nn as nn, torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor.debug import CommDebugMode

def network():
    torch.manual_seed(0)
    block = lambda: nn.Sequential(nn.Linear(6, 6), nn.Tanh())
    return nn.Sequential(block(), block(), block(), nn.Linear(6, 3))

def sharded(keep_after_forward=False, only_sums=True):
    model = network()
    mesh = init_device_mesh("cpu", (world,))
    for block in model[:3]:                        # each block is one unit
        fully_shard(block, mesh=mesh, reshard_after_forward=not keep_after_forward)
    fully_shard(model, mesh=mesh)                  # the rest: the last layer
    for unit in (*model[:3], model):               # see the text for the reason
        unit.set_force_sum_reduction_for_comms(only_sums)
    return model, torch.optim.AdamW(model.parameters(), lr=0.01)

def train(model, optimizer, steps, share=slice(None)):
    for step in steps:
        torch.manual_seed(100 + step)
        x, y = torch.randn(24, 6)[share], torch.randn(24, 3)[share]
        ((model(x) - y) ** 2).mean().backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        optimizer.zero_grad()

def full(model):
    whole = lambda p: p.full_tensor() if hasattr(p, "full_tensor") else p
    return torch.cat([whole(p).detach().flatten() for p in model.parameters()])

place = os.environ["PLACE"]
one = network()
optimizer = torch.optim.AdamW(one.parameters(), lr=0.01)
train(one, optimizer, range(6))
my_share = slice(rank, None, world)

if os.environ["PART"] == "save":
    for keep in (False, True):
        model, optimizer = sharded(keep)
        count = CommDebugMode()
        with count:
            x = torch.randn(4, 6, requires_grad=True)
            model(x).sum().backward()
        if rank == 0:
            calls = count.get_comm_counts().items()
            names = {str(k).split(".")[-1]: v for k, v in calls}
            print("weights kept after the forward pass:", keep, names)
    for only_sums in (False, True):
        model, _ = sharded(only_sums=only_sums)
        reference = network()
        x, y = torch.randn(24, 6), torch.randn(24, 3)
        ((reference(x) - y) ** 2).mean().backward()
        ((model(x[my_share]) - y[my_share]) ** 2).mean().backward()
        ratio = model[3].bias.grad.full_tensor() / reference[3].bias.grad
        if rank == 0:
            print("only sums:", only_sums, "| gradient / correct gradient",
                  [round(v, 3) for v in ratio.tolist()])
    model, optimizer = sharded()
    weight = model[0][0].weight
    print(f"rank {rank}: weight {tuple(weight.shape)}, here"
          f" {tuple(weight.to_local().shape)}, {weight.placements}")
    train(model, optimizer, range(3), my_share)
    weights, states = get_state_dict(model, optimizer)
    dcp.save({"model": weights, "optimizer": states}, checkpoint_id=place)
    train(model, optimizer, range(3, 6), my_share)
else:
    model, optimizer = sharded()                   # now with fewer ranks
    weights, states = get_state_dict(model, optimizer)
    saved = {"model": weights, "optimizer": states}
    dcp.load(saved, checkpoint_id=place)
    set_state_dict(model, optimizer, model_state_dict=saved["model"],
                   optim_state_dict=saved["optimizer"])
    train(model, optimizer, range(3, 6), my_share)
gap = (full(model) - full(one)).abs().max().item()
if rank == 0:
    print(f"{world} ranks, {os.environ['PART']}: difference to one process after"
          f" 6 steps {gap:.0e}")
dist.destroy_process_group()
'''
place = tempfile.mkdtemp()
outputs, codes = run_ranks(fsdp_program, 4, PLACE=place, PART="save")
print("\n".join(outputs), codes)
outputs, codes = run_ranks(fsdp_program, 2, PLACE=place, PART="load")
print(outputs[0], codes)
print("files:", sorted(p.name for p in Path(place).iterdir()))
shutil.rmtree(place)
```

| What | Result |
|---|---|
| Collectives per step, weights freed after the forward pass | 7 all-gathers, 4 reduce-scatters |
| The same, weights kept | 4 all-gathers, 4 reduce-scatters |
| Shards of a 6 × 6 matrix on four ranks | 2, 2, 2 and 0 rows |
| Difference to one process, 4 ranks for 6 steps | 3 · 10⁻⁸ |
| Difference, 4 ranks for 3 steps, saved, 2 ranks for 3 steps | 3 · 10⁻⁸ |

There are four units: three blocks and the rest. With freeing, the three blocks are gathered twice and the outermost unit once, because it keeps its weights by default: 3 · 2 + 1 = 7.

**A trap that we fell into.** Look at the line `only sums`. Our first version of the program did not have it, and the comparison with one process failed. The gradients were four times too large. The reason: FSDP2 asks the library for a reduce-scatter with the operation *average*. In our PyTorch version, 2.8, the Gloo backend accepts this request for a reduce-scatter and silently returns the *sum*. For an all-reduce the same backend averages correctly. The option `set_force_sum_reduction_for_comms(True)` lets FSDP2 ask for a sum and divide itself.

The instructive part is how well the error was hidden. The training ran without any message, and all ranks agreed. Gradient clipping had scaled long gradients back to the same length, and Adam is almost insensitive to a constant factor, as we will see. So after six steps the weights were wrong by only about 0.01. Only the comparison with an independent calculation in one process showed it. We did not check whether newer versions behave in the same way, and NCCL was not tested.

### Checkpoints

A **sharded checkpoint** lets each rank write only its own shards, all at the same time. PyTorch's module `torch.distributed.checkpoint` (**DCP**) writes at least one file per rank and one file with metadata: which part of which tensor lies where. In our program these were four data files and `.metadata`. When loading, each rank reads only the parts that it needs in the new layout. This is why two ranks could continue what four had begun. The [documentation](https://docs.pytorch.org/docs/2.16/distributed/checkpoint.html) stresses that loading works in place: first build the model and the optimizer in the new layout, then fill them. Loading requires the same keys on all ranks, otherwise it may hang.

The alternative is to gather everything on rank 0 and write one file. For large models rank 0 does not have the memory, and all others wait.

`async_save` first copies the states to the memory of the CPU and writes them in the background. It was marked as experimental in the documentation we read. For DeepSpeed there is a [tool](https://www.deepspeed.ai/tutorials/universal-checkpointing/) that converts the files of ZeRO to a "universal" format, which can be loaded with another number of ranks.

A complete checkpoint contains more than weights: the states of the optimizer, the step and the learning-rate schedule, the random generators of each rank, and the position in the data. Two ranks cannot take over four random states, so a restart with another number of ranks is correct but not identical in every random number. Chapter 43 treats how often to save.

### Rules that save time

Create the optimizer *after* `fully_shard`, because it must hold the sharded weights. Call `model(x)` and not `model.forward(x)`, otherwise the hooks that gather do not run. Weights that are used in two places, such as an embedding that is also the output matrix, must be in the same unit. Do not change weights between the forward and the backward pass. For clipping use a function that knows the shards, as `torch.nn.utils.clip_grad_norm_` does for DTensors. In our program it gave the same result as one process.

### Practice

**Question (calculation).** A model with 13 billion weights runs on 16 ranks in FSDP with 40 equal blocks. How large is the peak of the states with prefetching?

*Answer.* The shards need $16\cdot13/16=13$ GB. A block in BF16 has $2\cdot13/40=0.65$ GB. Three of them are 1.95 GB. Together 15 GB.

**Question (understanding).** Does FSDP reduce the memory for activations?

*Answer.* No. Each rank still processes its examples through all layers. Only the states are divided. For activations one uses checkpointing, smaller batches per rank, or a division of the model itself.

**Question (depth).** Why does stage 2 not reduce the peak of the forward pass?

*Answer.* All weights are complete on each rank during the forward pass, and no gradients exist then. Stage 2 divides gradients. It lowers the peak at the end of the backward pass and in the optimizer step.

## Choosing among DDP, ZeRO, and FSDP

The order of the questions is: does it fit, does the communication hide, and only then, is it convenient?

If the states and the activations fit on one GPU with some room for buckets, take **DDP**. It is the simplest and the least sensitive. If only the optimizer states are too much, **ZeRO-1** or **2** help without more traffic. If weights and gradients do not fit, or nearly do not, take **FSDP** or ZeRO-3. If a node together has enough memory, use **hybrid sharding**, so that the gathers stay on fast connections. If even one group of nodes is too small, make the groups larger. If the tokens per rank fall below the limit $F/\mathrm{BW}$, or the activations of one sequence do not fit on a GPU, no kind of data parallelism helps, and the model itself must be divided (Chapter 42). In large trainings one uses both: FSDP between groups and tensor or pipeline parallelism within them.

### A worked decision

*An 8-billion-parameter model is to be trained on 8 nodes with 8 GPUs of 80 GB each. A GPU reaches 200 TFLOP/s, NVLink gives 300 GB/s and the network 25 GB/s per GPU. Each GPU should process 8,192 tokens per step.*

*Memory.* DDP needs $16\cdot8=128$ GB for the states alone. This is impossible. ZeRO-1 needs $4\cdot8+12\cdot8/64=33.5$ GB. ZeRO-2 needs $2\cdot8+14\cdot8/64=17.8$ GB. Hybrid sharding over the 8 GPUs of a node needs 16 GB plus three gathered layers of 0.5 GB, so 17.5 GB. Full sharding needs 2 + 1.5 = 3.5 GB. With one checkpoint per layer, a block like that of Chapter 40 keeps about 0.45 MB per token, so 3.7 GB for the activations. Everything except DDP fits.

*Time.* The forward pass takes $2\cdot8\cdot10^9\cdot8{,}192/(2\cdot10^{14})=0.66$ s and the backward pass, with the repeated forward pass, 1.97 s. The complete step is 2.6 s. The slowest exchange, a gather over all ranks, takes 0.12 s. All exchanges hide easily, except the all-gather after the optimizer in ZeRO-1 and 2.

*Decision.* I would take hybrid sharding by node. It uses 21 of 80 GB, leaves room for longer sequences, and keeps all gathers off the network. Full sharding would be the choice if memory were scarce. Then I would name what would change my mind: with only 512 tokens per GPU, nothing hides any more, and hybrid sharding stays at 59 percent efficiency while full sharding falls to 47.

The program makes the same calculation for four cases. Its assumptions are written in its first lines: perfect overlap within each phase, no latency, no stragglers. It is meant for ruling things out and not for predicting a step time to the last percent.

```python
# Which scheme fits, and how long is a step? A calculation with stated assumptions.
def plan(params, ranks, tokens, layers, saved, memory=80e9, node=8,
         flops=200e12, inside=300e9, outside=25e9):
    """tokens: per GPU and step; saved: bytes of activations per token, with one
    checkpoint per layer. The backward pass repeats the forward pass once."""
    def half(size, group):
        """Seconds of an all-gather or reduce-scatter: in the node, then outside."""
        near, nodes = min(group, node), max(1, group // node)
        time = (near - 1) / near * size / inside
        return time + (nodes - 1) / nodes * size / near / outside
    forward = 2 * params * tokens / flops
    backward = 3 * forward
    weights = 2 * params                                  # BF16, same size as gradients
    unit = weights / layers                               # one gathered layer
    all_ranks = half(weights, ranks)
    rows = [
        ("DDP", 16 * params, forward + max(backward, 2 * all_ranks)),
        ("ZeRO-1", 4 * params + 12 * params / ranks,
         forward + max(backward, all_ranks) + all_ranks),
        ("ZeRO-2", 2 * params + 14 * params / ranks,
         forward + max(backward, all_ranks) + all_ranks),
    ]
    for group in (8, 32, ranks):
        gather, copies = half(weights, group), ranks // group
        # The copies of a shard sit in different nodes and average their gradients.
        between = 2 * (copies - 1) / copies * weights / group / outside
        name = f"HSDP, groups of {group}" if group < ranks else "FSDP over all"
        rows.append((name, 16 * params / group + 3 * unit,
                     max(forward, gather) + max(backward, 2 * gather + between)))
    for name, states, seconds in rows:
        need = states + tokens * saved
        verdict = "fits" if need < 0.9 * memory else "too big"
        print(f"   {name:18s} states {states / 1e9:7.1f} GB, with activations"
              f" {need / 1e9:7.1f} GB: {verdict:7s} step {seconds:6.3f} s,"
              f" efficiency {(forward + backward) / seconds:.2f}")

for title, *numbers in (
    ("1.5B parameters, 64 GPUs, 8,192 tokens each", 1.5e9, 64, 8192, 48, 0.2e6),
    ("8B parameters, 64 GPUs, 8,192 tokens each", 8e9, 64, 8192, 32, 0.45e6),
    ("8B parameters, 64 GPUs, 512 tokens each", 8e9, 64, 512, 32, 0.45e6),
    ("70B parameters, 256 GPUs, 8,192 tokens each", 70e9, 256, 8192, 80, 1.7e6),
):
    print(title)
    plan(*numbers)
```

| Case | DDP | ZeRO-1 | ZeRO-2 | HSDP, 8 | HSDP, 32 | FSDP, all |
|---|---|---|---|---|---|---|
| 1.5B, 8,192 tokens | 26 GB, 1.00 | 8 GB, 0.96 | 5 GB, 0.96 | 5 GB, 1.00 | 3 GB, 1.00 | 2 GB, 1.00 |
| 8B, 8,192 tokens | too big | 37 GB, 0.96 | 21 GB, 0.96 | 21 GB, 1.00 | 9 GB, 1.00 | 7 GB, 1.00 |
| 8B, 512 tokens | too big | 34 GB, 0.58 | 18 GB, 0.58 | 18 GB, 0.59 | 6 GB, 0.48 | 4 GB, 0.47 |
| 70B, 8,192 tokens, 256 GPUs | too big | too big | too big | too big | 54 GB, 1.00 | 24 GB, 1.00 |

Each entry gives the memory with activations and the efficiency. For the small model DDP is the right answer: it fits, and nothing else is faster.

## Mechanisms in depth: collective costs, batch size, numerics, and sharded memory

Until now we asked how to calculate the *same* step on many machines. This part asks what many machines change in the training itself. How large may the global batch become? What does a sum instead of a mean do to Adam? How exact are sums over many ranks? What do slow ranks cost? A program at the end checks the numbers of this part and also those for the ring, the tree and the hierarchy from above.

### The gradient noise scale and the useful batch size

Data parallelism makes the global batch larger. A gradient from a small batch contains much chance, one from a large batch little. But once the gradient is nearly exact, even more examples do not improve it. Where is this limit? [McCandlish et al. (2018)](https://arxiv.org/abs/1812.06162) derive it from a single step.

**One weight first.** Let the loss be $L(w)=\frac h2w^2$ with the curvature $h$, and let the true gradient be $g=hw$. We see only an estimate $\hat g$ from a batch of $B$ examples. Its mean is $g$, and its variance is $s^2/B$, where $s^2$ is the variance for a single example. A step of the size $\epsilon$ goes to $w-\epsilon\hat g$. The new loss is $\frac h2(w-\epsilon\hat g)^2$. We subtract the old loss and get the change

```math
\Delta L=-\epsilon\thinspace hw\hat g+\frac{\epsilon^2}{2}h\hat g^2 =-\epsilon\thinspace g\hat g+\frac{\epsilon^2}{2}h\hat g^2.
```

Now take the mean over the batches. The mean of $\hat g$ is $g$, and the mean of $\hat g^2$ is $g^2+s^2/B$, the square of the mean plus the variance:

```math
\mathbb E[\Delta L]=-\epsilon g^2+\frac{\epsilon^2}2h\Big(g^2+\frac{s^2}B\Big).
```

The noise makes the step worse, and more so for a small batch.

**Many weights.** With a gradient vector $g$, the matrix of second derivatives $H$ (the Hessian) and the covariance matrix $\Sigma$ of the gradient of one example, the same calculation gives

```math
\mathbb{E}[\Delta L]=-\epsilon\vert g\vert^2+\frac{\epsilon^2}{2}\Big(g^\top Hg+\frac{\mathrm{tr}(H\Sigma)}{B}\Big).
```

Here $\mathrm{tr}$ is the sum of the diagonal entries. We have used that the mean of $z^\top Hz$ for a noise vector $z$ with covariance $\Sigma/B$ is $\mathrm{tr}(H\Sigma)/B$.

**The best step.** Set the derivative with respect to $\epsilon$ to zero and solve. With the abbreviation

```math
B_{\text{noise}}=\frac{\mathrm{tr}(H\Sigma)}{g^\top Hg}
```

we get

```math
\epsilon^\ast(B)=\frac{\vert g\vert^2}{g^\top Hg}\cdot\frac1{1+B_{\text{noise}}/B},\qquad\Delta L^\ast(B)=\frac{\Delta L_{\max}}{1+B_{\text{noise}}/B}.
```

$\Delta L_{\max}=\vert g\vert^4/(2g^\top Hg)$ is the decrease with an exact gradient. (Insert $\epsilon^\ast$: the first term gives $-\epsilon^\ast\vert g\vert^2$, the second half of this with the opposite sign.)

The **gradient noise scale** $B_{\text{noise}}$ is the batch size at which the noise is as strong as the signal. Below it, doubling the batch nearly doubles the progress of a step, and twice the ranks save nearly half of the time. Far above it, the progress is nearly $\Delta L_{\max}$ whatever we do, and additional ranks calculate for nothing. At $B=B_{\text{noise}}$ a step makes half of the possible progress.

The program checks this with a linear regression in 20 dimensions, where $B_{\text{noise}}=30.5$. The measured mean decrease is 0.122, 0.539 and 0.945 for $B=4$, 32 and 256. The formula gives 0.123, 0.542 and 0.946.

**A whole training.** If each step makes a share $1/(1+B_{\text{noise}}/B)$ of the best progress, we need more steps by the inverse factor. Let $U$ be the number of updates and $E=UB$ the number of examples:

```math
U=U_{\min}\Big(1+\frac{B_{\text{noise}}}{B}\Big),\qquad E=UB=U_{\min}\left(B+B_{\text{noise}}\right).
```

The smallest number of examples is needed for very small batches, $E_{\min}=U_{\min}B_{\text{noise}}$. So $U/U_{\min}-1=B_{\text{noise}}/B$ and $E/E_{\min}-1=B/B_{\text{noise}}$. The product is

```math
\Big(\frac U{U_{\min}}-1\Big)\Big(\frac E{E_{\min}}-1\Big)=1 .
```

This curve says how time and calculation are exchanged for each other. At $B=B_{\text{noise}}$ we pay twice the smallest number of updates and twice the smallest number of examples. The ratio $E_{\min}/U_{\min}$ is called the **critical batch size**.

*What this derivation assumes.* The loss is quadratic near the present point, every step uses its best size, and the noise scale is constant over the training. In reality it grows during training: the gradient becomes shorter when the loss falls, while the noise of single examples remains. So larger batches become useful later. The formula was derived for plain gradient descent. For Adam and Muon other directions count.

### Measure the noise scale with what the ranks already have

If one takes the matrix $H$ as a multiple of the identity, the noise scale becomes $\mathrm{tr}(\Sigma)/\vert g\vert^2$, the variance of the gradient divided by its squared length. This can be measured in data-parallel training almost for free. The trick is from the appendix of the same paper.

Let each rank have $b$ examples and all together $B=Nb$. The squared length of a noisy gradient is too long on average, by its variance:

```math
\mathbb E\vert g_{\text{rank}}\vert^2=\vert g\vert^2+\frac{\mathrm{tr}(\Sigma)}b,\qquad
\mathbb E\vert g_{\text{mean}}\vert^2=\vert g\vert^2+\frac{\mathrm{tr}(\Sigma)}B .
```

These are two equations with two unknowns. Subtracting them gives $\mathrm{tr}(\Sigma)$. Multiplying the first by $b$ and the second by $B$ and then subtracting removes $\mathrm{tr}(\Sigma)$ and gives $\vert g\vert^2$:

```math
\mathrm{tr}(\Sigma)\approx\frac{\vert g_{\text{rank}}\vert^2-\vert g_{\text{mean}}\vert^2}{1/b-1/B},\qquad
\vert g\vert^2\approx\frac{B\vert g_{\text{mean}}\vert^2-b\vert g_{\text{rank}}\vert^2}{B-b}.
```

Each rank knows the length of its gradient before the exchange and that of the mean after it. One small all-reduce averages the first.

```python
# The noise scale from numbers that data-parallel training has anyway: the squared
# length of each rank's gradient, and that of their average.
import numpy as np
rng = np.random.default_rng(41)

d, ranks, b = 50, 16, 32                  # weights, ranks, examples per rank
g_true = np.full(d, 0.02)                 # |g|^2 = 0.02
sigma = np.linspace(0.05, 0.35, d)        # noise of one example, per weight
true_scale = (sigma**2).sum() / (g_true**2).sum()

def two_lengths():
    local = g_true + sigma / np.sqrt(b) * rng.standard_normal((ranks, d))
    small = (local**2).sum(1).mean()      # mean squared length of a rank's gradient
    large = (local.mean(0) ** 2).sum()    # squared length of the average
    return small, large

def noise_scale(small, large):
    B = ranks * b
    noise = (small - large) / (1 / b - 1 / B)         # estimates tr(Sigma)
    signal = (B * large - b * small) / (B - b)        # estimates |g|^2
    return noise / signal

pairs = np.array([two_lengths() for _ in range(200)])
single = np.array([noise_scale(*p) for p in pairs])
print(f"true value {true_scale:.0f}")
print(f"from one step each: median {np.median(single):.0f}, middle 80 % from"
      f" {np.quantile(single, .1):.0f} to {np.quantile(single, .9):.0f}")
print(f"lengths averaged over 200 steps first: {noise_scale(*pairs.mean(0)):.0f}")
small, large = pairs.mean(0)
noise = (small - large) / (1 / b - 1 / (ranks * b))
print(f"wrong, with the length of a rank's gradient as the signal: {noise / small:.0f}")
```

The true value in this example is 120. Estimates from a single step lie between 100 and 151 in the middle 80 percent. Averaging both lengths over many steps *before* dividing gives 122. Whoever forgets that the length of a rank's gradient contains noise, and uses it as the signal, gets 25.

### Learning rates for larger batches

If the batch becomes $k$ times larger, should the learning rate change? For plain gradient descent there is a simple argument. Take $k$ small steps with the learning rate $\eta$. If the weights change little in the meantime, all $k$ gradients are taken at nearly the same point, and the total change is $-\eta\sum_{j=1}^kg_j$. One step with the $k$ times larger batch uses the mean, $-\eta'\cdot\frac1k\sum_jg_j$. Both agree for $\eta'=k\eta$. This is the **linear scaling rule**. [Goyal et al. (2017)](https://arxiv.org/abs/1706.02677) trained a ResNet-50 with it on 256 GPUs with batches of 8,192 images without loss of accuracy. They needed a warmup, because at the beginning the weights change quickly and the assumption fails.

For Adam the usual rule is the square root, $\eta'=\sqrt k\thinspace\eta$. Here is the idea in the case that noise dominates the gradient. Adam divides by the typical size of the gradient. This is mostly noise, which falls as $1/\sqrt B$. So one step is about $\eta$ times (signal + noise)/noise. With $k$ times the batch the noise is $\sqrt k$ times smaller. The drift per step in the direction of the signal is then $\sqrt k$ times larger, and with $\eta'=\sqrt k\eta$ it is $k$ times larger: one large step replaces $k$ small ones. The random part fits as well. $k$ small steps of random directions with the length $\eta$ add up to the length $\sqrt k\eta$, which is that of the one large step. [Malladi et al. (2022)](https://arxiv.org/abs/2205.10287) turn this idea into a proof with stochastic differential equations. The proof is long, and we give only the idea. The other settings of Adam must be adapted too, since its averages now run over fewer, larger steps.

Both rules are starting points. Above the critical batch size neither saves you. [Shallue et al. (2018)](https://arxiv.org/abs/1811.03600) compared 168,160 trained models and found that the useful batch size differs extremely between tasks, and that many contradictions in the literature can be explained by settings that were not tuned again for each batch size and by different budgets.

### What summing gradients does to Adam, and why clipping must be global

A frequent mistake is a missing or a double division by $N$. Then the gradient is $N$ times too large or too small. In plain gradient descent the step changes by the factor $N$, and the training usually explodes or stands still. One notices it.

With Adam one often does not notice. Adam's step is $\hat m/(\sqrt{\hat v}+\varepsilon)$. If all gradients are multiplied by $N$ from the beginning, $\hat m$ grows by $N$, $\hat v$ by $N^2$ and its root by $N$. The factor cancels, except for the small constant $\varepsilon$. A factor of $N$ on the gradient has the same effect as dividing $\varepsilon$ by $N$. With gradients around $10^{-4}$ and $N=64$ the first step changes only by a factor of 1.0009 if $\varepsilon=10^{-8}$, but by 4.36 if $\varepsilon=10^{-4}$.

The error still does harm. The threshold for clipping now has another meaning, a printed gradient norm is wrong, and if one changes the convention *during* a run, Adam's averages do not fit to the new gradients. This is why a test must compare the *gradients* and not only the losses.

**Clipping.** Gradient clipping shortens the gradient to a maximal length $c$, if it is longer. It is not linear, so its order relative to the mean matters. Take four ranks with gradients of the lengths 1, 1, 1 and 50 and $c=1$. If the mean is clipped, the result has the length 1.000 and the direction of the mean. If each rank clips first and then the mean is taken, the result has the length 0.512, and its direction has a cosine of only 0.584 with the correct one. The unusual example has lost its weight. This can even be wanted, but it is another algorithm.

With DDP the right order comes by itself: after the backward pass all ranks have the mean, and each clips the same vector. With shards, each rank has a part, and the squared lengths of the parts must be added over the ranks, as in our ZeRO-1 program.

### Numerical error of low-precision reduction

In a ring, a sum over $N$ ranks is formed by $N-1$ additions, one after the other, and each result is rounded. BF16 has 8 binary digits, so an addition can be wrong by a relative error of up to $2^{-8}=0.4$ percent. The program adds numbers of 64 ranks. Their mean is as large as their standard deviation, so most are positive. In BF16 the median error of the sum is 0.51 percent. If the exact sum is rounded only once, it is 0.14 percent. In FP32 it is $7.8\cdot10^{-6}$ percent. So with the weights in BF16 one can still reduce the gradients in FP32, at twice the traffic. This is the option `reduce_dtype` of FSDP.

Is half a percent bad? Compared with the random noise of a batch it is often small. But the experiment used mostly positive numbers in one order. If positive and negative numbers cancel, the *relative* error of the small remainder can be much larger. It shows the mechanism and gives no general error level.

### Why two runs do not agree in every bit

Floating-point addition depends on the order. Suppose that a computer keeps three decimal digits, so that near 1,000 it knows only 1,000, 1,010, 1,020 and so on. Then $(1000+4)+4$ gives 1,000, because 1,004 is rounded back twice. But $1000+(4+4)$ gives 1,008, which is rounded to 1,010. A ring, a tree and another number of ranks add in different orders. In a ring even two *positions* of the list are added in different orders, since each part starts at another rank.

So a run on 8 and a run on 16 ranks differ in the last digits from the first step on. The difference grows during the training, and after some thousand steps the weights differ clearly, although both are correct. What can one demand? With the *same* number of ranks, the same library, the same algorithm and deterministic kernels, equal results in every bit are possible and useful for finding errors. Between different numbers of ranks, compare one step in FP64 up to a tolerance, as our programs do, and compare long runs by their loss curves over several seeds.

All *copies* within a run must agree exactly, because they receive the same bytes. A cheap test is to let each rank calculate a checksum of its weights every few hundred steps and compare. If they differ, a rank has used another rule, or its hardware is defective. This test is blind to an error that all ranks make together.

### Stragglers grow with the number of ranks

Each collective waits for the slowest rank. If the times of the ranks vary by chance around the mean $\mu$ with a standard deviation of $\sigma$, the largest of $N$ times is about $\mu+\sigma\sqrt{2\ln N}$ for normally distributed times and large $N$. Chapter 98 derives this. The formula is a little too large. With a variation of 5 percent the simulation gives 1.071, 1.117 and 1.162 times the mean for 8, 64 and 1,024 ranks. What nobody notices in one node costs 16 percent with a thousand GPUs, although no machine is broken.

The remedies are to give all ranks equal work, for example equal numbers of tokens and not of sequences, to keep data loading and logging out of the way, and to record for each rank when it *enters* a collective. The rank that always enters last is the one to look at. The others only seem slow, because they wait. Gradient accumulation helps against random variations, since several small batches average them out before the ranks meet. It does not help against a rank that is always slow.

```python
# Checks for the derivations of this section.
import numpy as np, torch
rng = np.random.default_rng(0); torch.manual_seed(0)

# 1. Ring versus tree all-reduce under the alpha-beta model; crossover message size.
alpha, beta = 5e-6, 1 / 25e9      # 5 us latency, 25 GB/s per GPU
ring = lambda n, N: 2 * (N - 1) * alpha + 2 * (N - 1) / N * n * beta
tree = lambda n, N: 2 * np.log2(N) * alpha + 2 * n * beta        # pipelined double binary tree, idealized
for N in (8, 1024):
    cross = 2 * alpha * ((N - 1) - np.log2(N)) / (2 * beta * (1 - (N - 1) / N))
    print(f"1. N={N}: 1 MB ring {ring(1e6, N) * 1e3:.3f} ms, tree {tree(1e6, N) * 1e3:.3f} ms; 1 GB ring {ring(1e9, N) * 1e3:.1f} ms, tree {tree(1e9, N) * 1e3:.1f} ms; crossover {cross / 1e6:.1f} MB")

# 2. Hierarchical all-reduce: G GPUs per node, M nodes, one NIC per GPU.
n, G, M = 2e9, 8, 16; b_in, b_out = 1 / 300e9, 1 / 25e9
flat = 2 * (G * M - 1) / (G * M) * n * b_out                    # a flat ring is paced by its inter-node hops
hier = 2 * (G - 1) / G * n * b_in + 2 * (M - 1) / M * (n / G) * b_out
print(f"2. 2 GB gradient, 8 GPUs x 16 nodes: flat ring {flat * 1e3:.0f} ms, hierarchical {hier * 1e3:.0f} ms")

# 3. Gradient noise scale on linear regression: B_noise = tr(Sigma) / |g|^2, and the optimal-step loss decrease
#    Delta(B) = Delta_max / (1 + B_noise / B) for a quadratic loss with Hessian H (here: Hessian-weighted B_simple version).
d = 20; X = rng.standard_normal((200000, d)); w_true = rng.standard_normal(d); y = X @ w_true + rng.standard_normal(200000)
w = w_true + 0.3 * rng.standard_normal(d)
per = X * (X @ w - y)[:, None]                                   # per-example gradients of 0.5 (x w - y)^2
g = per.mean(0); Sigma = np.cov(per.T); Hs = X.T @ X / len(X)
B_crit = np.trace(Hs @ Sigma) / (g @ Hs @ g)                     # McCandlish et al. B_noise with the Hessian
def best_decrease(B, trials=3000):
    # optimal fixed learning rate for batch B from theory, then the realized mean decrease
    eps = (g @ g) / (g @ Hs @ g + np.trace(Hs @ Sigma) / B); dec = []
    for _ in range(trials):
        idx = rng.integers(0, len(X), B); gb = per[idx].mean(0)
        dec.append(eps * g @ gb - 0.5 * eps ** 2 * gb @ Hs @ gb)
    return np.mean(dec)
dmax = 0.5 * (g @ g) ** 2 / (g @ Hs @ g)
for B in (4, 32, 256):
    print(f"3. B={B:3d}: measured decrease {best_decrease(B):.4f}, predicted {dmax / (1 + B_crit / B):.4f} (B_noise = {B_crit:.1f})")

# 4. Summing instead of averaging: SGD step scales by N; Adam is unchanged except through eps.
grad = torch.randn(1000) * 1e-4; N = 64
def adam_first_step(gr, eps=1e-8):
    m, v = 0.1 * gr, 0.001 * gr ** 2; return (m / 0.1) / ((v / 0.001).sqrt() + eps)
print(f"4. Adam first-step ratio (summed / averaged) with eps 1e-8: {(adam_first_step(grad * N) / adam_first_step(grad)).mean():.4f};",
      f"with eps 1e-4: {(adam_first_step(grad * N, 1e-4) / adam_first_step(grad, 1e-4)).mean():.2f}")

# 5. Clipping local gradients before averaging is not clipping the global gradient.
locs = [torch.randn(100) * s for s in (0.1, 0.1, 0.1, 5.0)]; c = 1.0
clip = lambda t: t * min(1.0, c / t.norm().item())
glob = clip(sum(locs) / 4); loc = sum(clip(t) for t in locs) / 4
print(f"5. global clip norm {glob.norm():.3f}; average of locally clipped {loc.norm():.3f}; cosine {torch.nn.functional.cosine_similarity(glob, loc, 0):.3f}")

# 6. Reducing over 64 ranks in bf16 (sequential ring accumulation) versus fp32.
vals = torch.randn(64, 100000) * 1e-3 + 1e-3
ref = vals.double().sum(0)
acc16 = torch.zeros(100000, dtype=torch.bfloat16); acc32 = torch.zeros(100000)
for r in range(64): acc16 = acc16 + vals[r].bfloat16(); acc32 = acc32 + vals[r]
rel = lambda a: ((a.double() - ref).abs() / ref.abs()).median().item()
print(f"6. median relative error of a 64-rank sum: bf16 accumulation {rel(acc16):.2e}, fp32 {rel(acc32):.2e}, single bf16 rounding {rel(ref.bfloat16()):.2e}")

# 7. FSDP versus DDP overlap thresholds (tokens per GPU per step): F / BW versus 2F / (3 BW).
F, BW = 150e12, 25e9
print(f"7. tokens per GPU to hide communication: DDP {2 * F / (3 * BW):.0f}, FSDP (ZeRO-3) {F / BW:.0f}")

# 8. FSDP peak model-state memory for a 70B model, 80 blocks, 64 ranks, two gathered units plus one unit of unsharded gradients.
P, L, Nd = 70e9, 80, 64
shard = 16 * P / Nd; unit = 2 * P / L
print(f"8. sharded states {shard / 1e9:.1f} GB, one gathered block {unit / 1e9:.2f} GB, peak model-state memory {(shard + 3 * unit) / 1e9:.1f} GB")

# 9. Stragglers: the step waits for the slowest of N ranks with 5% Gaussian jitter.
for N in (8, 64, 1024):
    mx = (1 + 0.05 * rng.standard_normal((4000, N))).max(1).mean()
    print(f"9. N={N:4d}: expected slowest-rank time {mx:.3f} x mean (asymptotic 1 + 0.05 sqrt(2 ln N) = {1 + 0.05 * np.sqrt(2 * np.log(N)):.3f})")
```

In line 7 of its output, the program prints 4,000 tokens for DDP and 6,000 for FSDP. As explained above, the first number uses the whole step as the window. With the backward pass as window it would be 6,000 too.

### Practice

**Question (calculation).** The noise scale is 2,000. You double the batch from 1,000 to 2,000 with twice as many GPUs. How much shorter does the training become, and how much more does it calculate?

*Answer.* Updates: the factor $1+B_{\text{noise}}/B$ goes from 3 to 2, so 1.5 times fewer. Examples: $B+B_{\text{noise}}$ goes from 3,000 to 4,000, so a third more. The time falls by a third if a step takes equally long.

**Question (calculation).** On 8 ranks with 64 examples each, the mean squared length of the rank gradients is 5, and that of their average is 1.5. Estimate the noise scale.

*Answer.* $1/b-1/B=1/64-1/512=0.01367$. So $\mathrm{tr}(\Sigma)=3.5/0.01367=256$. The signal is $(512\cdot1.5-64\cdot5)/448=1.0$. The noise scale is about 256. The global batch of 512 is twice as large.

**Question (debugging).** After moving from 8 to 64 GPUs a colleague reports: "The loss curve is nearly the same, so the reduction is right." What do you answer?

*Answer.* With Adam a wrong constant factor hardly shows in the loss. I would compare the gradient of one step with that of one process on the same examples, look at the logged gradient norm and check how often clipping was active.

## Sending less

If the communication is exposed and cannot be hidden, one can send less. There are three ways: fewer bytes per exchange (**compression**), fewer exchanges (**local steps**), or a larger batch with fewer updates, which we have just discussed. The first two change the algorithm. So the question is not how many bytes they save, but how good the model is after the same number of examples or the same time.

### Compression and error feedback

Some methods round each number to fewer bits. Others send only the largest entries (**top-$`k`$**). **PowerSGD** ([Vogels et al., 2019](https://arxiv.org/abs/1905.13727)) replaces the gradient of a matrix by a product of two narrow matrices.

A compression is called **unbiased** if its mean over the random choices is the original. Random rounding up or down can have this property, for example QSGD ([Alistarh et al., 2016](https://arxiv.org/abs/1610.02132)). It only adds noise. Top-$`k`$, a sign, or a low-rank approximation is **biased**: it is wrong in the same way each time.

**Why bias is dangerous.** Let a gradient have two entries, and let us send only the larger one. The first is 1 and −1 in turn, pure noise with the mean 0. The second is always 0.1, a small but reliable signal. The first is always larger. So the second is never sent, and its weight never moves, however long we train.

**Error feedback** repairs this. Each rank remembers what it has not sent and adds it to the next gradient. Let $e_t$ be the memory, $C$ the compression and $\eta$ the learning rate:

```math
p_t=g_t+e_t,\qquad w_{t+1}=w_t-\eta\thinspace C(p_t),\qquad e_{t+1}=p_t-C(p_t).
```

In our example the second entry of the memory grows: 0.1, 0.2, 0.3 and so on. After about ten steps it is larger than the first entry, and the whole collected amount is sent at once.

In general, nothing is lost. Look at the point $\tilde w_t=w_t-\eta e_t$. It is where the weights would be if the memory had already been applied. From one step to the next,

```math
\tilde w_{t+1}=w_t-\eta C(p_t)-\eta\big(p_t-C(p_t)\big)=w_t-\eta p_t=w_t-\eta e_t-\eta g_t=\tilde w_t-\eta g_t .
```

So $\tilde w$ makes exactly the uncompressed steps. The real weights stay close to it as long as the memory stays bounded. The only difference is that the gradients are calculated at $w_t$ and not at $\tilde w_t$. The proofs of convergence bound this difference ([Stich et al., 2018](https://arxiv.org/abs/1809.07599); [Karimireddy et al., 2019](https://arxiv.org/abs/1901.09847)). They need smooth losses and a compression that always sends at least a fixed share of the squared length. We do not repeat them.

**Two practical limits.** First, compressed messages do not fit well to the ring. The largest entries of eight ranks lie at different places. Their sum has up to eight times as many entries, so one uses an all-gather instead, whose traffic grows with $N$. And each entry needs its position in addition to its value. PowerSGD avoids this problem, because its narrow matrices can be added. Second, compression costs calculation. If the exchange was hidden anyway, the training becomes slower. With Adam a further question arises, since its step is not linear in the gradient. 1-bit Adam ([Tang et al., 2021](https://arxiv.org/abs/2102.02888)) therefore trains without compression first, and then keeps the average of the squares fixed.

The simplest compression is a shorter number format, FP32 to BF16. It halves the bytes and works with every collective, and most trainings do it.

### Local steps

In **local SGD** each rank makes $H$ steps alone, with its own examples. Then all average their *weights* and continue from the average. The traffic is $H$ times smaller. [Stich (2018)](https://arxiv.org/abs/1805.09767) proved for convex problems that this can converge as fast as training with one exchange per step, if $H$ is not too large.

What goes wrong if $H$ is large? Take one weight and two ranks. Rank 1 has the loss $\frac12w^2$ and would like $w=0$. Rank 2 has the loss $\frac32(w-4)^2$ and would like $w=4$. The sum of both is smallest at 3, because the second is three times as steep. But if each walks alone until it stands still, they end at 0 and 4, and the average is 2. This is called **drift**. It disappears if all ranks have similar examples. Chapter 150 calculates where local SGD stops for any $H$.

**DiLoCo** ([Douillard et al., 2023](https://arxiv.org/abs/2311.08105)) uses the idea for language models. Each worker, which can itself be a cluster, makes $H$ steps with AdamW. The mean distance that the workers have travelled is then treated like a gradient. An **outer optimizer** applies it, with Nesterov momentum, a learning rate of 0.7 and a momentum of 0.9. With eight workers the authors reached the quality of the synchronous training while communicating 500 times less.

### An experiment: equal examples, unequal bytes

How do these methods compare on one task? We train a small network with 2,410 weights to recognize handwritten digits (1,000 images for training). There are eight workers. Each processes 8 images per step for 480 steps. Every method sees exactly the same number of images. Only the exchange differs. The learning rate is chosen for each method separately from seven values, on images and random starts that are not used afterwards. The final values are means over 20 new starts on 447 other images.

There are two situations. In the first the images are mixed. In the second they are sorted by digit, so that each worker sees only two or three different digits.

```python
# Eight workers, one small network, the same examples: who learns, with how many bytes?
import numpy as np
import torch
from sklearn.datasets import load_digits

digits = load_digits()
images = torch.tensor(digits.data / 16.0, dtype=torch.float32)
labels = torch.tensor(digits.target)
order = torch.randperm(len(images), generator=torch.Generator().manual_seed(0))
fit, choose, final = order[:1000], order[1000:1350], order[1350:]
WORKERS, BATCH, STEPS = 8, 8, 480                 # 8 workers x 8 images x 480 steps
D_IN, HIDDEN, OUT = 64, 32, 10
P = D_IN * HIDDEN + HIDDEN + HIDDEN * OUT + OUT

def unpack(w):
    """The last axis of w holds all weights of one network."""
    a, b, c, d = w.split([D_IN * HIDDEN, HIDDEN, HIDDEN * OUT, OUT], -1)
    return a.unflatten(-1, (D_IN, HIDDEN)), b, c.unflatten(-1, (HIDDEN, OUT)), d

def logits(w, x):
    a, b, c, d = unpack(w)
    return torch.tanh(x @ a + b.unsqueeze(-2)) @ c + d.unsqueeze(-2)

def gradient(w, x, y):
    w = w.detach().requires_grad_(True)
    lp = torch.log_softmax(logits(w, x), -1)
    right = lp.gather(-1, y.expand(lp.shape[:-1]).unsqueeze(-1))
    loss = -right.mean((-1, -2)).sum()
    return torch.autograd.grad(loss, w)[0]

def start_weights(seeds):
    out = []
    for s in seeds:
        g = torch.Generator().manual_seed(s)
        w = torch.randn(P, generator=g) / np.sqrt(D_IN)
        w[-(HIDDEN * OUT + OUT):] *= np.sqrt(D_IN / HIDDEN) * 0.5
        out.append(w)
    return torch.stack(out)

def batches(seeds, sorted_data):
    """Index of every image: seed, step, worker, place in the batch."""
    out = []
    for s in seeds:
        g = torch.Generator().manual_seed(1000 + s)
        if sorted_data:                           # each worker sees few digits only
            pool = fit[labels[fit].argsort(stable=True)].view(WORKERS, -1)
            pick = torch.randint(0, 125, (STEPS, WORKERS, BATCH), generator=g)
            out.append(pool[torch.arange(WORKERS)[None, :, None], pick])
        else:
            pick = torch.randint(0, 1000, (STEPS, WORKERS, BATCH), generator=g)
            out.append(fit[pick])
    return torch.stack(out)

def keep_largest(g, k):
    top = g.abs().topk(k, -1).indices
    return torch.zeros_like(g).scatter(-1, top, g.gather(-1, top))

RING = 2 * (WORKERS - 1) / WORKERS * 4 * P        # bytes sent per all-reduce

def train(method, rates, seeds, sorted_data=False, every=1, k=0, outer=0.0):
    """Networks for all rates and seeds at once. Returns weights and bytes sent."""
    S, R = len(seeds), len(rates)
    index = batches(seeds, sorted_data)
    lr = torch.tensor(rates).view(R, 1, 1, 1)
    w = start_weights(seeds)[None, :, None].repeat(R, 1, WORKERS, 1)
    velocity, error = torch.zeros_like(w), torch.zeros_like(w)
    store, anchor = torch.zeros_like(w), w.clone()
    outer_velocity, sent = torch.zeros_like(w), 0.0
    for step in range(STEPS):
        pick = index[:, step]
        g = gradient(w, images[pick], labels[pick])
        last = (step + 1) % every == 0
        if method == "local":                     # every worker walks alone
            velocity = 0.9 * velocity + g
            w = w - lr * velocity
            if last:
                move = (w - anchor).mean(2, keepdim=True).expand_as(w)
                outer_velocity = outer * outer_velocity + move
                step_out = move + outer * outer_velocity if outer else move
                anchor = anchor + (0.7 if outer else 1.0) * step_out
                w = anchor.clone()
                sent += RING
            continue
        store = store + g / every
        if not last:
            continue
        if method in ("top", "top+memory"):
            whole = store + error if method == "top+memory" else store
            message = keep_largest(whole, k)
            error = whole - message
            sent += (WORKERS - 1) * k * 8         # all-gather: value and position
        else:
            message = store
            sent += RING
        velocity = 0.9 * velocity + message.mean(2, keepdim=True)
        w = w - lr * velocity
        store = torch.zeros_like(store)
    return w.mean(2), sent

def quality(w, rows):
    lp = torch.log_softmax(logits(w, images[rows]), -1)
    truth = labels[rows].expand(lp.shape[:-1])
    loss = -lp.gather(-1, truth.unsqueeze(-1)).squeeze(-1).mean(-1)
    return loss, (lp.argmax(-1) != truth).float().mean(-1)

RATES = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
K = P // 100
METHODS = [
    ("every step, all numbers", dict(method="full")),
    ("batch 8x larger, 1/8 updates", dict(method="full", every=8)),
    ("batch 32x larger, 1/32 updates", dict(method="full", every=32)),
    ("top 1%, rest thrown away", dict(method="top", k=K)),
    ("top 1%, rest remembered", dict(method="top+memory", k=K)),
    ("8 local steps", dict(method="local", every=8)),
    ("32 local steps", dict(method="local", every=32)),
    ("32 local steps, outer momentum", dict(method="local", every=32, outer=0.9)),
]
tuning, testing = range(100, 105), range(20)      # different starts for the choice
print("method; MB sent per worker | mixed data: rate, loss, errors | sorted data")
for name, options in METHODS:
    line = ""
    for sorted_data in (False, True):
        w, sent = train(rates=RATES, seeds=tuning, sorted_data=sorted_data, **options)
        score = quality(w, choose)[0].mean(1).nan_to_num(1e9)
        best = RATES[int(score.argmin())]
        w, _ = train(rates=[best], seeds=testing, sorted_data=sorted_data, **options)
        loss, wrong = quality(w[0], final)
        spread = loss.std() / len(testing) ** 0.5
        line += (f" | {best:5} {loss.mean():.3f}+-{spread:.3f}"
                 f" {100 * wrong.mean():4.1f}%")
    print(f"{name:32s}{sent / 1e6:6.2f}{line}")
```

| Method | MB sent per worker | Loss, mixed | Errors | Loss, sorted | Errors |
|---|---|---|---|---|---|
| Exchange in every step | 8.10 | 0.096 ± 0.002 | 2.7 % | 0.097 ± 0.002 | 2.6 % |
| Batch 8 times larger, 1/8 of the updates | 1.01 | 0.125 ± 0.005 | 3.2 % | 0.127 ± 0.002 | 3.7 % |
| 8 local steps | 1.01 | 0.098 ± 0.002 | 2.9 % | 0.142 ± 0.002 | 4.1 % |
| Top 1 %, rest thrown away | 0.65 | 0.170 ± 0.004 | 4.7 % | 0.210 ± 0.005 | 6.0 % |
| Top 1 %, rest remembered | 0.65 | 0.149 ± 0.003 | 4.2 % | 0.138 ± 0.001 | 3.8 % |
| Batch 32 times larger, 1/32 of the updates | 0.25 | 0.179 ± 0.004 | 5.6 % | 0.181 ± 0.003 | 5.8 % |
| 32 local steps | 0.25 | 0.099 ± 0.002 | 2.9 % | 0.379 ± 0.027 | 12.3 % |
| 32 local steps with outer momentum | 0.25 | 0.142 ± 0.003 | 4.1 % | 0.173 ± 0.003 | 5.0 % |

The number after ± is the standard error over the 20 starts.

First compare rows with the same bytes. With mixed images, 8 local steps are clearly better than one large batch with the same traffic, and even 32 local steps cost almost nothing. With sorted images the picture turns around. 8 local steps are worse than the large batch, and 32 without momentum are the worst method of all. So "local steps are nearly free" is a statement about the *data* as much as about the method.

Then look at what contradicts the usual stories. "Top 1 percent" does not send 1 percent of the bytes here but 8 percent, because positions are sent too and the all-gather grows with the number of workers. Although it sends more than the 32 local steps, it is worse for mixed images. The memory of the error helps, as the theory says, but it does not bring back the quality of the full exchange. And the outer momentum of DiLoCo *hurts* with mixed images and helps only with sorted ones.

What can be concluded? The network is tiny, the training short, the inner optimizer is gradient descent with momentum and not AdamW, and the outer settings of DiLoCo were taken over without tuning. The rates were tuned on a coarse grid with a factor of three. So the table does not say which method is best for a language model. It shows that the ranking depends on how the data are divided, and that a comparison at equal bytes can look different from one at equal examples.

## Sharding, batch size and communication-efficient training, 2024–2026

### Sharding matrix optimisers

Adam treats each number separately. So ZeRO may cut its states anywhere. **Muon** (Chapter 5) is different. It takes the momentum of a whole weight matrix and changes it so that all its singular values are close to 1. This is done with about five Newton–Schulz steps, which are products of the matrix with itself. A rank that has only some rows cannot calculate its part of this result.

```python
# Muon needs whole matrices. What happens if each rank works on its rows alone?
import numpy as np
rng = np.random.default_rng(7)

def orthogonal(M, steps=5):
    """Newton-Schulz with Muon's usual numbers: singular values move towards 1."""
    X = M / np.linalg.norm(M)
    for _ in range(steps):
        Y = X @ X.T
        X = 3.4445 * X - 4.7750 * Y @ X + 2.0315 * Y @ Y @ X
    return X

M = rng.standard_normal((32, 8)) @ np.diag(2.0 ** -np.arange(8)) \
    @ rng.standard_normal((8, 64))        # 32 x 64, rank 8, unequal directions
whole = orthogonal(M)
rows = np.concatenate([orthogonal(part) for part in np.split(M, 4)])
cosine = (whole * rows).sum() / np.linalg.norm(whole) / np.linalg.norm(rows)
print(f"cosine between the update of the matrix and of 4 row blocks: {cosine:.2f}")
flat = np.sign(M)
parts = np.concatenate([np.sign(p) for p in np.split(M, 4)])
same = bool((flat == parts).all())
print("an elementwise rule (sign) does not notice the cut:", same)

# Give whole matrices to ranks. Largest work first, always to the rank with least work.
def owners(shapes, ranks):
    work = np.zeros(ranks)
    numbers = np.zeros(ranks)
    for m, n in sorted(shapes, key=lambda s: -min(s) * s[0] * s[1]):
        r = int(work.argmin())
        work[r] += min(m, n) * m * n
        numbers[r] += m * n
    return work, numbers

h, f = 4096, 14336                        # 4 attention and 3 MLP matrices per layer
layer = [(h, h), (1024, h), (1024, h), (h, h), (f, h), (f, h), (h, f)]
for layers, ranks in ((32, 8), (32, 64), (32, 512)):
    work, numbers = owners(layer * layers, ranks)
    print(f"{layers} layers on {ranks:3d} ranks: busiest rank"
          f" {work.max() / work.mean():.2f} x mean work,"
          f" {numbers.max() / numbers.mean():.2f} x mean memory,"
          f" {(work == 0).sum()} ranks without a matrix")
```

If each of four ranks treats its rows as if they were a matrix, the result has a cosine of only 0.81 with the right update in this example. For an elementwise rule, here the sign, the cut makes no difference.

There are three ways out.

*Gather.* Moonlight ([Liu et al., 2025](https://arxiv.org/abs/2502.16982)) keeps the shards of ZeRO-1. In the optimizer step, a rank gathers the complete matrices of which it owns a part, calculates the whole update, keeps its own part and throws away the rest. No scatter is needed afterwards. The matrix for the calculation is sent in BF16. The authors estimate the additional traffic at no more than a quarter of that of AdamW with ZeRO-1, and usually much less. (An earlier edition of this chapter described this method as gathering on one owner and scattering back, with the traffic of ZeRO-3. The paper says otherwise.) If *all* weights are cut into $N$ parts, as in FSDP, the simple version of this idea must gather nearly everything on all ranks, and each matrix is calculated $N$ times.

*Owners.* One can give each matrix as a whole to one rank. The reduce-scatter then brings the complete gradient to its owner, who updates it alone. This needs no additional exchange. But the shards have different sizes, and the work must be balanced. The program gives the matrices of a model with 32 layers to ranks, the largest first and always to the rank with the least work. On 8 ranks the balance is perfect. On 64 the busiest rank has 1.11 times the mean work. On 512 ranks there are more ranks than matrices: 288 ranks have none, and the busiest has 4.4 times the mean. So this scheme needs groups that are not too large, which fits to hybrid sharding.

*Change the optimizer.* Dion ([Ahn et al., 2025](https://arxiv.org/abs/2504.05295)) replaces the Newton–Schulz steps by a low-rank method that works with shards.

The arithmetic itself is not the problem. For a matrix with $m\le n$, one Newton–Schulz step needs the product $XX^\top$ ($2m^2n$ operations), its square ($2m^3$) and the product with $X$ ($2m^2n$). Training costs $6mnT_{\text{all}}$ operations for the same matrix, where $T_{\text{all}}$ is the number of tokens of the whole batch. For a 4,096 × 4,096 matrix and 4 million tokens, five steps are 0.5 percent of the training. For small batches it is more.

In 2026 this has become a busy field. MatrixFSDP ([Gao et al., preprint](https://arxiv.org/abs/2607.05895)) and DMuon ([Liu et al., preprint](https://arxiv.org/abs/2611.07084)) use owners inside FSDP. The first reports an optimizer step 4.2 times shorter than Muon on the usual FSDP2 on one node with A100 GPUs, and 54.6 times on eight. The second reaches at least the speed of FSDP2 with AdamW on up to 256 GPUs. veScale-FSDP ([Wang et al., preprint](https://arxiv.org/abs/2602.22437)) allows shards of unequal form that respect blocks and matrices. DeepSpeed's documentation lists Muon as supported for stages 1 to 3. These are reports of the authors about their own systems, which we did not repeat.

### What the critical batch size does in practice

Two studies measured the critical batch size directly, by training with different batches. [Zhang et al. (2024)](https://arxiv.org/abs/2410.21676) trained language models with 85 million to 1.2 billion weights. They found that it grows mainly with the amount of training data and hardly with the size of the model. [Merrill et al. (2025)](https://arxiv.org/abs/2505.23971) measured it during the training of OLMo models. It is near zero at the beginning, rises quickly and then stays level, in the same way for 1 and 7 billion weights. They conclude that one should start with a small batch and enlarge it. With this they reached a slightly better loss than the original training of the 1B model with 43 percent fewer updates.

How good is the cheap noise scale as a prediction? OpenGNS ([Aach et al., 2026, preprint](https://arxiv.org/abs/2611.24331)) collects more than 400 measured curves. In them, the noise scale tends to be larger than the critical batch size for classification and smaller for language and image generation. It is a rough guide and not a measuring instrument. For Muon and for sign methods the length of a gradient must be measured differently ([Naganuma et al., 2026, preprint](https://arxiv.org/abs/2602.03001)).

Even "number of tokens" is not a safe measure. Tokens of the same document resemble each other. [Guha (2026, preprint)](https://arxiv.org/abs/2612.03183) finds that beyond a certain length, longer sequences hardly reduce the noise any more. In reinforcement learning of language models, [Bansal et al. (2026, preprint)](https://arxiv.org/abs/2612.07110) find that more prompts help up to larger batches than more answers per prompt, because several answers share the noise of their prompt.

For the planning of ranks this means: the number of useful GPUs at a fixed batch per GPU is no property of the model. It grows early in training and with the length of the run.

### Communicating rarely: DiLoCo at scale

A synchronization in DiLoCo moves the complete model at once. The *average* traffic is small, but the *peak* is not. **Streaming DiLoCo** ([Douillard et al., 2025](https://arxiv.org/abs/2501.18512)) divides the weights into fragments, exchanges one after the other, continues training while a fragment is travelling, and rounds what it sends. The authors report a similar quality for models with a billion weights, with about a hundredth of the bandwidth.

[Charles et al. (2025)](https://arxiv.org/abs/2503.09799) studied how DiLoCo behaves for models of different sizes. Tuned well, it scaled better than data parallelism in their experiments and could reach a lower loss with the same number of tokens. Works of 2026 are more careful about the number of workers. [Horoi et al. (preprint)](https://arxiv.org/abs/2607.03011) state that the quality falls below data parallelism with more workers and more local steps, and propose another way of averaging. [Belilovsky et al. (preprint)](https://arxiv.org/abs/2610.19064) find that the *inner* optimizer matters, and that Muon loses less than AdamW with many workers. For mixtures of experts, [Xin (preprint)](https://arxiv.org/abs/2612.01273) found in 35 small trainings that experts may be synchronized rarely, but not more rarely than the shared layers. LACCO ([Kopyshevskiy et al., preprint](https://arxiv.org/abs/2611.17991)) hides the exchange behind the calculation without using old values.

**DeMo** ([Peng et al., 2024](https://arxiv.org/abs/2411.19870)) goes the way of compression instead. It transforms the momentum like a picture in JPEG, sends the largest coefficients and keeps the rest as memory. The authors report up to 85 times less traffic than AdamW with DDP for models of 300 million and one billion weights.

All these methods change the optimization. The honest comparison is the loss at equal tokens *and* at equal time, with every method tuned. The number of saved bytes alone says nothing.

### Collectives that survive a weak connection

At the scale of thousands of nodes, something is always broken. [Chen et al. (2026, preprint)](https://arxiv.org/abs/2606.01680) prove a lower limit for the all-reduce when one rank has lost a part of its bandwidth. If it keeps at least half, the unavoidable loss of time is only of the order $1/N$. A ring does much worse, since every round waits for the weak rank. Their method stays within 2 to 6 percent of the time without a failure, in simulations.

[Salpekar et al. (2026, preprint)](https://arxiv.org/abs/2602.00277) describe training on about 100,000 GPUs in which the copies of hybrid sharding are the units of failure. If a GPU fails, only its group stops and restarts, and the others continue to average without it. According to the authors, the effective training time rose from 44 to 80 percent.

### Implementations

FSDP2 combines with tensor parallelism through device meshes with several dimensions. **SimpleFSDP** ([Zhang et al., 2024](https://arxiv.org/abs/2411.00284)) writes the same sharding with ordinary operations, so that a compiler sees the collectives and can join and move them. The authors report up to 69 percent more throughput than FSDP2 in eager mode, in combination with other methods. **TorchTitan** ([Liang et al., 2024](https://arxiv.org/abs/2410.06511)) is PyTorch's open training system that combines FSDP with the methods of Chapter 42. **MegaScale** ([Jiang et al., 2024](https://arxiv.org/abs/2402.15627)) reports on training with more than 10,000 GPUs. Much of its content is not about formulas but about finding slow and broken machines, the subject of Chapter 43.

### Laboratory: collective algorithms, buckets and sharded optimisers

This program belongs to the sections on algorithms, buckets, ZeRO++ and Muon. Part 1 calculates the times in the table of methods. Part 2 plays recursive halving and doubling with real numbers. Part 3 does the same for Bruck's algorithm, also for 6 and 13 ranks. Part 4 compares ring and switch. Part 5 looks for the best bucket. Parts 6 and 7 calculate the traffic of ZeRO++ and the work of Newton–Schulz.

```python
# Collective algorithms, their lower bounds, bucket sizing and sharded optimisers: simulations and cost models on the CPU.
import heapq, math
import numpy as np
c41_rng = np.random.default_rng(4101)

# 1. Costs of all-reduce algorithms under the alpha-beta model, against the lower bounds.
c41_alpha, c41_beta = 5e-6, 1 / 25e9
c41_algs = {
    "ring": lambda n, N: 2 * (N - 1) * c41_alpha + 2 * (N - 1) / N * n * c41_beta,
    "recursive doubling": lambda n, N: math.log2(N) * (c41_alpha + n * c41_beta),
    "halving-doubling": lambda n, N: 2 * math.log2(N) * c41_alpha + 2 * (N - 1) / N * n * c41_beta,
    "double binary tree": lambda n, N: 2 * math.log2(N) * c41_alpha + 2 * n * c41_beta,
}
c41_lower = lambda n, N: max(math.ceil(math.log2(N)) * c41_alpha, 2 * (N - 1) / N * n * c41_beta)
for c41_N in (8, 64, 1024):
    for c41_n in (1e3, 1e6, 1e9):
        c41_t = {k: f(c41_n, c41_N) for k, f in c41_algs.items()}
        c41_best = min(c41_t, key=c41_t.get)
        print(f"1. N={c41_N:4d}, n={c41_n:7.0e} B: " + ", ".join(f"{k} {v * 1e3:.3f}" for k, v in c41_t.items())
              + f" ms; best {c41_best}; lower bound {c41_lower(c41_n, c41_N) * 1e3:.3f} ms")

# 2. Recursive halving (reduce-scatter) then recursive doubling (all-gather), with explicit messages.
def c41_halving_doubling(bufs, sent):
    N = len(bufs); L = len(bufs[0]); lo = [0] * N; hi = [L] * N; data = [b.copy() for b in bufs]
    d = N // 2; steps = 0
    while d >= 1:                                              # reduce-scatter: exchange half of the current range
        new = [x.copy() for x in data]
        for r in range(N):
            p = r ^ d; mid = (lo[r] + hi[r]) // 2
            keep = (lo[r], mid) if r < p else (mid, hi[r]); give = (mid, hi[r]) if r < p else (lo[r], mid)
            new[p][give[0]:give[1]] += data[r][give[0]:give[1]]; sent[r] += give[1] - give[0]
        for r in range(N):
            p = r ^ d; mid = (lo[r] + hi[r]) // 2
            lo[r], hi[r] = ((lo[r], mid) if r < p else (mid, hi[r]))
        data = new; d //= 2; steps += 1
    d = 1
    while d < N:                                               # all-gather: exchange the owned range, doubling it
        new = [x.copy() for x in data]; nlo, nhi = lo[:], hi[:]
        for r in range(N):
            p = r ^ d; new[p][lo[r]:hi[r]] = data[r][lo[r]:hi[r]]; sent[r] += hi[r] - lo[r]
            nlo[r], nhi[r] = min(lo[r], lo[p]), max(hi[r], hi[p])
        data, lo, hi = new, nlo, nhi; d *= 2; steps += 1
    return data, steps
c41_N, c41_L = 8, 8 * 1000
c41_bufs = [c41_rng.standard_normal(c41_L) for _ in range(c41_N)]; c41_sent = [0] * c41_N
c41_out, c41_steps = c41_halving_doubling(c41_bufs, c41_sent)
print(f"2. halving-doubling all-reduce, N=8: correct {all(np.allclose(o, sum(c41_bufs)) for o in c41_out)}, "
      f"{c41_steps} steps (2 log2 N = {2 * int(math.log2(c41_N))}), elements sent per rank {c41_sent[0]} (2(N-1)/N n = {2 * (c41_N - 1) * c41_L // c41_N})")

# 3. Bruck all-to-all: ceil(log2 N) steps for any N, each moving about half of the data.
def c41_bruck(blocks):                                         # blocks[r][j]: data rank r sends to rank j
    N = len(blocks); B = [[blocks[r][(r + j) % N] for j in range(N)] for r in range(N)]   # local rotation
    steps, sent = 0, 0; k = 1
    while k < N:
        moving = [j for j in range(N) if j & k]
        newB = [row[:] for row in B]
        for r in range(N):
            for j in moving: newB[(r + k) % N][j] = B[r][j]; sent += 1
        B = newB; k <<= 1; steps += 1
    return [[B[r][(r - j) % N] for j in range(N)] for r in range(N)], steps, sent / N   # inverse rotation
for c41_n in (8, 6, 13):
    c41_blk = [[(r, j) for j in range(c41_n)] for r in range(c41_n)]
    c41_res, c41_st, c41_per = c41_bruck(c41_blk)
    c41_ok = all(c41_res[j][r] == (r, j) for r in range(c41_n) for j in range(c41_n))
    print(f"3. Bruck all-to-all, N={c41_n:2d}: correct {c41_ok}, {c41_st} steps (ceil log2 N = {math.ceil(math.log2(c41_n))}), "
          f"blocks sent per rank {c41_per:.1f} (direct exchange: {c41_n - 1} messages of 1 block)")

# 4. In-network (switch) reduction: each rank sends n and receives n.
for c41_N in (8, 72):
    print(f"4. N={c41_N}: ring bytes per rank 2(N-1)/N n = {2 * (c41_N - 1) / c41_N:.2f} n; switch reduction n in + n out -> "
          f"bandwidth term {2 * (c41_N - 1) / c41_N:.2f}x smaller")

# 5. DDP bucket size: exposed communication after the backward pass, simulated against the analytic optimum.
def c41_exposed(G, T, b, alpha_eff, c):
    """Gradients appear uniformly during a backward pass of T seconds; buckets of b bytes are all-reduced in order
    on one channel, each costing alpha_eff + b c. Returns the time after the backward pass until the last finishes."""
    nb = math.ceil(G / b); free = 0.0
    for i in range(nb):
        ready = min(G, (i + 1) * b) / G * T; size = min(b, G - i * b)
        free = max(free, ready) + alpha_eff + size * c
    return free - T
c41_G, c41_T, c41_Nr = 2e9, 0.2, 64
c41_c = 2 * (c41_Nr - 1) / c41_Nr / 25e9; c41_aeff = 2 * (c41_Nr - 1) * c41_alpha
for c41_b in (1e6, 1e7, 2.5e7, 1e8, 2.5e8, 1e9):
    print(f"5. bucket {c41_b / 1e6:6.0f} MB: exposed communication {c41_exposed(c41_G, c41_T, c41_b, c41_aeff, c41_c) * 1e3:7.1f} ms")
c41_grid = np.geomspace(1e6, 2e9, 400); c41_ex = [c41_exposed(c41_G, c41_T, b, c41_aeff, c41_c) for b in c41_grid]
c41_bstar = c41_grid[int(np.argmin(c41_ex))]
c41_bkeep = c41_aeff / (c41_T / c41_G - c41_c)                # smallest bucket for which the channel keeps up with production
print(f"5. simulated optimum {c41_bstar / 1e6:.0f} MB ({min(c41_ex) * 1e3:.1f} ms exposed); analytic b* = alpha_eff / (T/G - c) = "
      f"{c41_bkeep / 1e6:.1f} MB with exposed alpha_eff + b* c = {(c41_aeff + c41_bkeep * c41_c) * 1e3:.1f} ms; "
      f"total communication {(c41_G * c41_c) * 1e3:.0f} ms vs backward {c41_T * 1e3:.0f} ms")

# 6. ZeRO-3 versus ZeRO++ cross-node volume per step, in units of the bf16 model size.
c41_z3 = {"forward all-gather": 1.0, "backward all-gather": 1.0, "gradient reduce-scatter": 1.0}
c41_zpp = {"forward all-gather": 0.5, "backward all-gather": 0.0, "gradient reduce-scatter": 0.25}
print(f"6. cross-node volume: ZeRO-3 {sum(c41_z3.values()):.2f} M, ZeRO++ {sum(c41_zpp.values()):.2f} M "
      f"(INT8 weights, intra-node secondary copy, INT4 hierarchical gradients)")

# 7. Muon with sharded states: Newton-Schulz FLOPs relative to the training FLOPs of the same parameters.
def c41_ns_flops(m, n, iters=5):                               # quintic iteration on an m x n matrix (m <= n): X X^T, (X X^T)^2, products
    return iters * (2 * m * m * n + 2 * m * m * m + 2 * m * m * n)
for c41_m, c41_n2, c41_tok in ((4096, 4096, 4e6), (4096, 14336, 4e6), (8192, 28672, 1.6e7)):
    c41_ratio = c41_ns_flops(c41_m, c41_n2) / (6 * c41_m * c41_n2 * c41_tok)
    print(f"7. {c41_m}x{c41_n2} matrix, {c41_tok:.0e} tokens per step: Newton-Schulz FLOPs / training FLOPs = {c41_ratio:.4f}")
```

Look at three results. With eight ranks and lists of 8,000 numbers, halving and doubling sends 14,000 numbers per rank in 6 rounds. This is exactly the lower limit $2\cdot\frac78\cdot8000$. Bruck's algorithm is correct for 8, 6 and 13 ranks and needs 3, 3 and 4 rounds. It sends 12, 7 and 22 pieces per rank instead of 7, 5 and 12 in the direct exchange. And the best bucket in the simulation has 31 MB, close to the 29.6 MB of the formula.

## A real multi-process laboratory: objective, collective sequence, and state

How can you tell that two workers took the right step? If their weights are equal, you know that the copies agree. They can agree on a wrong step. To test the step itself, one must calculate the gradient independently, over all tokens, in one process.

The program of this section does this with two real processes and unequal numbers of tokens. It uses Gloo, a common file to find each other, and connections inside the computer. The file is [`code/distributed_token_mean.py`](../code/distributed_token_mean.py), and it can be started with `python ml-interview-book/code/distributed_token_mean.py`. It tests whether sums and updates are right. It says nothing about the speed on GPUs.

### Derive the denominator before writing backward

We repeat the rule for token weights in the form in which one writes it into a program. Rank $r$ has $k_r$ valid tokens and the *sum* of their losses $S_r(\theta)$. Padding and ignored labels count in neither. The goal is

```math
L(\theta)=\frac{\sum_r S_r(\theta)}{K},\qquad K=\sum_r k_r .
```

The library averages over $N$ ranks. If rank $r$ calls the backward pass on $S_r/K$, the result is $\nabla L/N$, because the library divides once more. So the rank must use $N S_r/K$. The numbers $k_r$ are constants here. No derivative goes through the choice of the tokens.

**Example.** Two ranks have 3 and 1 tokens, and the sums of their derivatives are 9 and 5. The right value is $14/4=3.5$. The mean of the two local means is $(3+5)/2=4$. If each rank divides by $K=4$ and DDP averages, we get 1.75. Only $2\cdot9/4$ and $2\cdot5/4$ give 3.5. The three values show which mistake was made: 4 is a wrong weighting, 1.75 is a second division. Comparing only the two copies would find neither.

**With accumulation** the denominator covers all small batches of the update. Whoever divides each small batch by its own number of tokens gives every *batch* the same weight again. Either count the tokens of the whole update before the first backward pass, or add up sums and divide once at the end, before clipping.

The program contains a case that often causes errors: the last update of an epoch has only two small batches instead of four. The tokens are (1, 2) in the first and (0, 2) in the second, so $K=5$. Each backward pass uses $2/5$ times the local loss sum. Rank 0 has nothing in the second small batch, but it still runs the forward and backward pass with an empty input. This adds zero to its gradient and lets it take part in the exchange. The last small batch is the one that communicates, and the program finds it from the *real* length of the window and not from the planned number four.

If all ranks together have no token, all must skip the step in the same way, before the forward pass. A step with a zero gradient is not the same as no step. Momentum and weight decay would still change the weights. Not every model accepts an empty input. A linear layer does, some others do not.

### Monitoring and ownership are separate contracts

**Metrics.** For a global loss in the log file, add the loss sums and the token counts of all ranks and divide once. Averaging the displayed means of the ranks repeats the old mistake, even if the training is right. And a right display does not prove that the training is right, because the two use different exchanges.

**Norms.** What a sum over ranks means depends on who owns what. After DDP every rank has the *same* complete gradient. Its length can be calculated locally. If a function adds the squared lengths over $N$ ranks, the result is too long by $\sqrt N$. With shards every rank has a *different* part, and then the squares must be added. In hybrid sharding each part exists several times, and each must be counted once. The word "global" in the name of a function does not tell which case it assumes. Write down who owns the numbers, and then choose the collective.

### Complete executable program

The program first checks all-reduce, all-gather, broadcast, and that a reduce-scatter followed by an all-gather gives the same as an all-reduce. It uses lists with different entries, since equal entries would hide a wrong order of the shards. Then it runs four windows: unequal tokens, an empty rank, a partial window with accumulation, and one without any tokens. Each time it compares gradients, loss, and the weights after a step with values calculated separately.

{{include:code/distributed_token_mean.py|python}}

It prints one line that begins with `PASS`. On our machine it takes about two seconds.

### Interview follow-ups with solutions

**Exercise 41.P1.** Four ranks have 100, 100, 100 and 1 valid tokens. The local mean gradients are 0 on the first three and 30 on the last. What is wrong with averaging the four means?

**Solution.** The average is $30/4=7.5$. The mean over all 301 tokens is $30/301=0.0997$, 75 times less. The single token has received a quarter of the total weight. Each rank should call the backward pass on four times its loss sum divided by 301. Equal weights for ranks would be right only if one really wanted the mean over ranks. But the division into ranks is a technical detail, and it should not change what is learned.

**Exercise 41.P2.** Eight DDP copies hold the same averaged gradient with the length 2. A helper function adds the squared lengths over all ranks, takes the root, and clips to the length 1. By which factor does it scale, and by which should it?

**Solution.** It finds $\sqrt{8\cdot4}=5.66$ and scales by $1/5.66=0.18$. Right is $1/2$, because every rank already has the whole gradient. The clipped gradient is $\sqrt8$ times too short. For eight *different* shards with the length 2 each, the function would be right.

**Exercise 41.P3.** One rank has no more data. The other has one step left, which contains an own all-reduce of token counts before the forward pass of DDP. Is it enough to put the loop into `join()`?

**Solution.** No. `join()` answers for the collectives of DDP. The own all-reduce of the counts finds no partner on the finished rank. In the best case the program hangs, in the worst the counts are joined with another collective. Agree on the number of steps beforehand, send an empty batch, or use the option that stops all ranks together. Simply continuing with fewer ranks is no solution either, because the weights of the tokens and the assignment of the data would then be wrong.

## Hangs, tests and failures

### Why distributed programs stand still

An ordinary program with an error stops with a message. A distributed one often simply stops moving. The GPUs may even show full load, because they wait in a busy loop. The cause is nearly always the same: **the ranks do not call the same collectives in the same order**. The usual ways to get there are the following.

One rank takes another branch. For example, it skips a batch without valid tokens, or it saves a checkpoint `if rank == 0`, and this function contains a collective. Or one rank has fewer batches than the others, so it leaves the loop first. Or a rank stops with an error, such as too little memory, and the others wait for it. Or a weight gets no gradient on one rank. Or groups were created in a different order. PyTorch requires that *all* ranks create all groups in the same order, even those to which they do not belong.

The program produces some of these cases on purpose, with short time limits.

```python
# Hangs on purpose, each with a short time limit.
skipped = '''
group = dist.new_group(timeout=timedelta(seconds=3))
x = torch.ones(4)
start = time.time()
result = "finished"
try:
    if rank != 2:                         # rank 2 had "an empty batch" and skipped
        dist.all_reduce(x, group=group)
except RuntimeError as problem:
    result = "error: " + str(problem).splitlines()[0][-45:]
print(f"rank {rank}: {result} after {time.time() - start:.0f} s", flush=True)
time.sleep(4)
os._exit(0)
'''
print("A. rank 2 skips an all-reduce")
print("\n".join(run_ranks(skipped, 4, limit=30)[0]))

barrier = '''
try:
    if rank != 2:
        dist.monitored_barrier(timeout=timedelta(seconds=2), wait_all_ranks=True)
except RuntimeError as problem:
    if rank == 0:
        print(str(problem).splitlines()[0][-60:], flush=True)
time.sleep(3)
os._exit(0)
'''
print("B. the same with a barrier that takes attendance")
print(run_ranks(barrier, 4, limit=30, TORCH_CPP_LOG_LEVEL="FATAL")[0][0])

mixed = '''
x = torch.ones(4)
calls = [dist.all_reduce, lambda t: dist.broadcast(t, 0)]
try:
    for call in (calls if rank == 0 else calls[::-1]):
        call(x)
    print(f"rank {rank}: no error, x = {x.tolist()}", flush=True)
except RuntimeError as problem:
    print(f"rank {rank}:", str(problem).splitlines()[0][:128], flush=True)
time.sleep(1)
os._exit(0)
'''
print("C. two ranks, different order, checks switched on")
print("\n".join(run_ranks(mixed, 2, limit=30, TORCH_DISTRIBUTED_DEBUG="DETAIL")[0]))
print("D. the same without checks")
print("\n".join(run_ranks(mixed, 2, limit=6)[0]))
```

| Case | What we see |
|---|---|
| A. Rank 2 skips an all-reduce, limit 3 s | Rank 2 finishes at once. The three others stop with an error after 3 s |
| B. A barrier that takes attendance | "Ranks 2 failed to pass monitoredBarrier in 2000 ms" |
| C. All-reduce and broadcast exchanged, checks on | "Detected mismatch between collectives on ranks", with the names of both calls |
| D. The same without checks | Nothing. Both ranks wait until our time limit stops them |

In case A, the innocent ranks report the error, and the guilty one reports nothing. Two of the messages speak of a time limit, and one says that a connection was closed. Such a message is easily taken for a network problem. In case D, one rank complains only when we stop the other. So **do not begin with the loudest rank. Look for the first one that did something different.**

### How to debug a hang

First, find out where each rank stands. `py-spy dump --pid` prints the present line of a running Python process. If all stand in the same collective, one of them may have arrived with another shape, or the network is broken. If one stands somewhere else, this is the place.

Second, use what the libraries offer. PyTorch's collectives have a time limit. The [documentation](https://docs.pytorch.org/docs/2.16/distributed.html) gives 10 minutes as default for NCCL and 30 minutes for other backends. For tests, set a short one. With `TORCH_DISTRIBUTED_DEBUG=DETAIL` every collective is first checked: do all ranks call the same, with the same shapes? This is slow and meant for debugging only. `monitored_barrier` names the ranks that are missing, but it exists only for Gloo. For NCCL, PyTorch has the **Flight Recorder** ([tutorial](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html)). It keeps the last collectives of each rank in a ring buffer, 2,000 by default, and writes them to a file after a time limit if `TORCH_NCCL_DUMP_ON_TIMEOUT` is set. Comparing the files shows the first call that differs.

Third, do not try to repair a hang with additional barriers. A barrier is one more collective on which the ranks can disagree.

**Unequal numbers of batches** deserve their own rule. DDP has the context `join()`. A rank that has run out of data then answers the collectives of the others with zeros. This works for the exchanges of DDP itself. It does not know about your own collectives, such as a sum of token counts, nor about synchronized batch normalization. For these the documentation demands the option `throw_on_early_termination=True`, which stops all ranks as soon as one has no data. A simpler design is better: let all ranks agree on the number of steps before the epoch.

There is an active search for automatic help. CCL-D ([Gu et al., 2026, preprint](https://arxiv.org/abs/2605.04478)) watched a cluster with 4,000 GPUs for a year and, according to its authors, found the responsible rank within six minutes. [Stupple et al. (2026, preprint)](https://arxiv.org/abs/2612.12035) wrote down a formal description of what NCCL guarantees, tested with 147 small programs, and found places where the documentation is ambiguous.

### Test a distributed program on one machine

One can find most errors without a cluster. We have used this method all along.

Start with **one rank**. The distributed program with $N=1$ must give the same as the ordinary one. Then use **two or four CPU processes** with Gloo and compare the gradient of one step with that of one process, in FP64. Use weights that start differently on each rank, so that a missing broadcast is found. Use lists whose entries all differ, so that exchanged shards are found. Use sizes that cannot be divided by $N$. Use **unequal** numbers of tokens and an empty rank. Compare gradients before clipping and before Adam, because both hide constant factors. Then save with one number of ranks, load with another, and compare again. Give every test a time limit.

What this does *not* test is everything that belongs to speed and to the real hardware: overlap, latency, memory peaks, the behaviour of NCCL, and rare failures. As our trap with the average has shown, a backend can also behave differently from another. So repeat the comparison once on two real GPUs.

### Failures and elasticity in short

With thousands of GPUs some machine fails every few hours. In the simple scheme every failure stops all ranks, because they wait for each other. `torchrun` can then restart the job. With `--max-restarts=3` it does so up to three times, and with `--nnodes=6:8` it continues with any number of nodes between six and eight. The [documentation](https://docs.pytorch.org/docs/2.16/distributed/elastic/run.html) says clearly what happens: *all* workers are stopped and started again with new ranks and a new world size. Nothing is remembered. The program must load its last checkpoint.

A change of the number of ranks changes the training, if one is not careful. With a fixed batch per rank the global batch changes, and so does the right learning rate. The assignment of the data changes too. Keep the global batch fixed instead, or accept the change knowingly and write it down.

Newer systems avoid the detour over the disk. LiveR ([Liu et al., 2026, preprint](https://arxiv.org/abs/2605.22014)) prepares the new group while the old one still trains, and sends the states directly. The authors report 14 to 23 times faster changes. How often to save, how long a restart takes and what a failure costs is the subject of Chapter 43.

### Practice

**Question (debugging).** A job with 64 ranks stops after some hours. 63 ranks report a time limit in an all-reduce, rank 17 reports nothing. What do you do?

*Answer.* I look at rank 17 first: is the process alive, where does it stand, what are its last lines and the messages of its system? Silence is suspicious, because all others at least reached the collective. Possible causes are a data loader that waits, an error in a background thread, or a defective GPU. I also compare the last recorded collectives of rank 17 with those of another rank.

**Question (code).** What is wrong with `if loss.isfinite(): loss.backward()` in a DDP program?

*Answer.* The ranks decide separately. If only one loss is infinite, this rank skips the backward pass and its collectives, and the others wait. All ranks must decide together: add a flag with an all-reduce, and skip everywhere if any rank has set it.

## Implementation laboratory

The last program simulates the schemes in a single process, with lists instead of messages. It is a good template for an interview, because it contains no library calls. The ring functions return for each rank what it owns and count the numbers that it sends. Then a small network is trained for 30 Adam steps as DDP, ZeRO-1 and ZeRO-3.

```python
import torch, torch.nn as nn, torch.nn.functional as F, copy
torch.manual_seed(0)

def ring_reduce_scatter(bufs, sent):
    """bufs: list of N equal-length 1-D tensors. Returns the reduced chunk owned by each rank."""
    N = len(bufs); chunks = [list(b.clone().chunk(N)) for b in bufs]
    for step in range(N - 1):
        msgs = [(r, (r - step - 1) % N, chunks[r][(r - step - 1) % N].clone()) for r in range(N)]
        for r, c, m in msgs:                      # rank r sends chunk c to rank r+1, which accumulates it
            chunks[(r + 1) % N][c] += m; sent[r] += m.numel()
    return [chunks[r][r] for r in range(N)]       # after N-1 steps, rank r owns the full sum of chunk r

def ring_all_gather(owned, sent):
    N = len(owned); chunks = [[None] * N for _ in range(N)]
    for r in range(N): chunks[r][r] = owned[r].clone()
    for step in range(N - 1):
        msgs = [(r, (r - step) % N, chunks[r][(r - step) % N]) for r in range(N)]
        for r, c, m in msgs:
            chunks[(r + 1) % N][c] = m.clone(); sent[r] += m.numel()
    return [torch.cat(chunks[r]) for r in range(N)]

N, n = 8, 8 * 1000
bufs = [torch.randn(n) for _ in range(N)]; sent = [0] * N
res = ring_all_gather(ring_reduce_scatter(bufs, sent), sent)
print("ring all-reduce correct:", all(torch.allclose(x, sum(bufs), atol=1e-5) for x in res),
      f"| elements sent per rank {sent[0]} vs 2(N-1)/N*n = {2 * (N - 1) * n // N}")

# Data-parallel training of a small MLP with 4 ranks, comparing DDP and ZeRO-1/2/3 semantics.
R = 4
base = nn.Sequential(nn.Linear(20, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 3))
flat0 = torch.cat([p.detach().flatten() for p in base.parameters()])
pad = (-flat0.numel()) % R; Psz = flat0.numel() + pad          # pad so the flat buffer splits evenly, as FSDP does
data = [(torch.randn(16, 20), torch.randint(0, 3, (16,))) for _ in range(R * 30)]

def set_flat(model, flat):
    i = 0
    for p in model.parameters():
        p.data.copy_(flat[i:i + p.numel()].view_as(p)); i += p.numel()
def flat_grad(model):
    return torch.cat([p.grad.flatten() for p in model.parameters()] + [torch.zeros(pad)])

class AdamShard:                                     # Adam on a 1-D shard of the flat parameters
    def __init__(s, w, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8):
        s.w, s.m, s.v, s.t, s.h = w.clone(), torch.zeros_like(w), torch.zeros_like(w), 0, (lr, b1, b2, eps)
    def step(s, g):
        lr, b1, b2, eps = s.h; s.t += 1
        s.m = b1 * s.m + (1 - b1) * g; s.v = b2 * s.v + (1 - b2) * g * g
        s.w -= lr * (s.m / (1 - b1 ** s.t)) / ((s.v / (1 - b2 ** s.t)).sqrt() + eps)
        return s.w

def run(mode):
    models = [copy.deepcopy(base) for _ in range(R)]
    full = torch.cat([flat0, torch.zeros(pad)])
    if mode == "ddp": opts = [AdamShard(full) for _ in range(R)]                  # replicated optimizer state
    else: opts = [AdamShard(full.chunk(R)[r]) for r in range(R)]                   # each rank: 1/R of the state
    state_elems = sum(o.w.numel() * 3 for o in opts) / R                           # master w, m, v per rank
    for step in range(30):
        grads = []
        for r in range(R):
            if mode == "zero3": set_flat(models[r], full[:flat0.numel()])        # all-gather params just in time
            xb, yb = data[step * R + r]; models[r].zero_grad()
            F.cross_entropy(models[r](xb), yb).backward(); grads.append(flat_grad(models[r]) / R)
        sent = [0] * R
        if mode == "ddp":
            g = ring_all_gather(ring_reduce_scatter(grads, sent), sent)          # all-reduce
            new = [opts[r].step(g[r]) for r in range(R)]; full = new[0]
        else:
            gs = ring_reduce_scatter(grads, sent)                                 # each rank keeps only its gradient shard
            shards = [opts[r].step(gs[r]) for r in range(R)]
            full = ring_all_gather(shards, sent)[0]                               # updated parameters gathered
        if mode != "zero3":
            for m in models: set_flat(m, full[:flat0.numel()])
    return full[:flat0.numel()], state_elems, sent[0]

ref, st_ddp, c_ddp = run("ddp")
for mode in ("zero1", "zero3"):
    out, st, c = run(mode)
    print(f"{mode}: max |param - DDP| = {(out - ref).abs().max().item():.1e}; optimizer elems/rank {st:.0f} vs DDP {st_ddp:.0f}; "
          f"elements sent per step {c} vs DDP {c_ddp}")
print(f"ZeRO-3 would add one more all-gather in backward: {c_ddp * 3 // 2} elements per step per rank (1.5x DDP)")

# Minimum tokens per GPU for communication to hide behind compute: T >= 2F / (3 BW).
for F_, bw, name in ((150e12, 25e9, "inter-node 200 Gb/s"), (150e12, 300e9, "NVLink 300 GB/s"), (400e12, 50e9, "H100-class, 400 Gb/s")):
    print(f"{name}: T_loc >= {2 * F_ / (3 * bw):,.0f} tokens per GPU per step")
```

**What to see.** The ring gives the right sum and sends 14,000 numbers per rank for lists of 8,000 on eight ranks. The two sharded variants end with exactly the same weights as DDP, with a difference of 0, because they do the same operations on the same sums. With a real library the order of the additions could differ. Each rank stores 4,275 numbers of states instead of 17,100. The simulated ZeRO-3 gathers the weights once per step and not twice. So the program prints the same traffic as for DDP, and the last line of this part adds the missing gather. The variant called `zero1` keeps only its shard of the gradient, so in truth it is stage 2.

The final lines print the smallest number of tokens per rank with the window of the whole step, $\frac23F/\mathrm{BW}$: 4,000 over a network of 200 Gb/s, 333 over NVLink, and 5,333 for a faster GPU with 400 Gb/s. With the backward pass as window, multiply them by 1.5.

## Interview questions with model answers

**"Why doesn't DDP communicate parameters?"** All copies start equal, because the weights are broadcast once at the beginning. In each step all receive the same mean gradient and apply the same rule to it, so they stay equal. Sending the weights would add nothing. The argument fails if ranks use different learning rates, different random numbers in the optimizer, or if someone changes weights on one rank only.

**"What is the cost of a ring all-reduce, and why is it bandwidth-optimal?"** It takes $2(N-1)$ rounds with a part of $S/N$ bytes each: $2(N-1)\alpha+2\frac{N-1}NS\beta$. For each position, at least $N-1$ messages are needed before the first rank can have the sum, because every other rank must send its contribution. After that, $N-1$ ranks still lack the result and must each receive a message. So all ranks together move at least $2(N-1)S$ bytes, and some rank moves the average, which is what the ring needs. In the number of rounds the ring is not optimal.

**"How does DDP overlap communication with backward?"** Gradients become ready from the last layer to the first. DDP collects them in buckets of 25 MiB. When a bucket is full, its all-reduce starts in the background, while the earlier layers are calculated. Only what is still running at the end of the backward pass costs time. The last bucket is always exposed. The buckets start in a fixed order, so that the calls of the ranks match.

**"What do ZeRO stages 1, 2, and 3 shard, and what do they cost?"** Stage 1 divides the optimizer states, stage 2 also the gradients, stage 3 also the weights. The memory per weight falls from 16 bytes to $4+12/N$, $2+14/N$ and $16/N$ plus gathered layers. Stages 1 and 2 send as many bytes as DDP, because the all-reduce is only split into its halves. But the second half comes after the optimizer step and is harder to hide. Stage 3 sends 1.5 times as much: two gathers of the weights and one reduction.

**"Is FSDP model parallelism?"** No. Each rank calculates complete layers for its own examples, as in data parallelism. Only the storage of the states is divided. The activations per rank and the need for enough tokens per rank do not become smaller. In tensor parallelism, by contrast, the work on one example is divided.

**"Training with FSDP OOMs despite 128-way sharding. Why?"** I ask what is not divided. First the activations, which are the same as without sharding. Then the gathered units: a very large unit, such as the embedding or a model wrapped only once, or several units through prefetching or because the weights are kept after the forward pass. Then complete gradients, if one accumulates without exchange. Then uneven shards of small tensors, buffers of the communication library and fragmentation. A memory snapshot shows which one it is (Chapter 40).

**"How large must the per-GPU batch be for data parallelism to scale?"** Large enough that the exchange hides behind the backward pass: $4P/\mathrm{BW}\le4PT/F$, so $T\ge F/\mathrm{BW}$ tokens per rank and update. The model size cancels. With 150 TFLOP/s this is 6,000 tokens at 25 GB/s and 500 at 300 GB/s. With the whole step as window one gets two thirds of this, which is necessary but not sufficient for DDP.

**"Two ranks have different numbers of tokens. What do you change?"** I sum the token counts with an all-reduce and call the backward pass on $N$ times the local loss sum divided by the global count. The factor $N$ cancels DDP's average. Then every token has the same weight. An empty rank still takes part with zero.

**"Your job hangs. What is your first thought?"** That the ranks have called different collectives. I look for the rank that did something different, not for the one that complains. I compare the position of each process and the last recorded collectives, and run a small case with the consistency checks switched on.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Questions about data-parallel training are mostly quantitative: how long does a collective take, how much more does a scheme send, what can be hidden? The speeds are nominal values for the calculation.

**Q1 (math). "How long does the gradient all-reduce of a 7B model take on 8 GPUs connected by NVLink, and on 64 nodes connected by InfiniBand?"**

The gradients in BF16 have $7\cdot10^9\cdot2=14$ GB.

*One node.* An H100 sends up to 450 GB/s over NVLink. A ring on 8 GPUs sends $2\cdot\frac78\cdot14=24.5$ GB per GPU, so it takes about 54 ms.

*64 nodes with 8 GPUs and 50 GB/s per GPU.* I use the hierarchical method. After the reduce-scatter inside the node, each GPU has an eighth, 1.75 GB. The all-reduce over 64 nodes sends $2\cdot\frac{63}{64}\cdot1.75=3.45$ GB and takes 69 ms. The two phases inside the node take together the 54 ms from above. So the total is about 123 ms plus latency.

*Is this a problem?* If the backward pass takes one second, it can hide completely. If the batch per GPU shrinks until the backward pass takes 100 ms, it cannot. *Follow-up: what would one long ring over all 512 GPUs cost?* About $2\cdot14/50=560$ ms, because each GPU would send almost 28 GB, and the hops between nodes set the pace.

**Q2 (math). "Compare a ring, recursive doubling and a tree for all-reduce."**

The ring has $2(N-1)$ rounds with $S/N$ bytes each: $2(N-1)\alpha+2\frac{N-1}NS\beta$. Few bytes, many rounds.

Recursive doubling has $\log_2N$ rounds, and in each the complete list is exchanged: $\log_2N(\alpha+S\beta)$. Few rounds, many bytes.

A simple tree adds from the leaves to the root and sends the result back, $2\log_2N$ levels. With pipelining and two complementary trees it approaches $2\log_2N\cdot\alpha+2S\beta$.

For 1,024 ranks and $\alpha=5$ microseconds, the latency parts are 10.23 ms, 0.05 ms and 0.1 ms. For short lists, this decides against the ring. For long lists on few ranks, the ring wins against doubling, because it sends less than $2S$, and doubling sends $S\log_2N$, which is at least $2S$ from four ranks on. *Follow-up: what does the model leave out?* Shared cables, the time for adding, and the fact that real libraries use several channels at once.

**Q3 (math). "Why does ZeRO-3 communicate 1.5 times as much as DDP?"**

Count in numbers, with $\Psi$ weights and many ranks. A reduce-scatter or an all-gather of $\Psi$ numbers sends about $\Psi$ per rank. DDP's all-reduce is one of each: $2\Psi$.

In ZeRO-3 a rank does not have the weights of a layer. It gathers them for the forward pass ($\Psi$), frees them to save memory, and gathers them again for the backward pass ($\Psi$), because $W^\top g_y$ needs them. The gradients are reduce-scattered ($\Psi$). A gather of updated weights at the end is not needed, since each rank keeps only its shard. Together $3\Psi$, so 1.5 times.

If the weights are kept after the forward pass, the second gather disappears and the traffic is $2\Psi$ again, but the memory at the end of the forward pass contains all weights. *Follow-up: does 1.5 times the traffic make the step 1.5 times longer?* No. If the traffic is hidden, not at all. The additional gather lies in the forward pass, where DDP sends nothing.

**Q4 (depth). "What is hybrid sharding, and when do you use it?"**

With full sharding over all ranks, every gather crosses the slow network. In hybrid sharding a group, for example a node, holds one complete set of shards. The groups are copies. Gathers and reduce-scatters stay in the group. Then the ranks with the same shard average over the groups.

The memory is $16\Psi/N_s$ for groups of $N_s$. Over the network goes only an all-reduce of $\Psi/N_s$ gradients. I use it when the states fit into the memory of a small group. If not, I make the group larger or divide the model too.

ZeRO++ has a related idea, but it is not the same. There only the 16-bit weights exist a second time per node, and the optimizer states stay divided among all ranks. This saves the second gather over the network for less memory. *Follow-up: 70 billion weights, nodes with 8 GPUs of 80 GB?* 140 GB per GPU with groups of one node, impossible. Four nodes per group give 35 GB plus gathered layers.

**Q5 (depth). "How large should DDP's gradient buckets be?"**

There is a trade-off. Small buckets start early, but each pays the fixed cost of a collective, and with too many the connection falls behind. Large buckets are efficient, but the last one is long and exposed. The default is 25 MiB.

The best size is the smallest for which the connection keeps up (Q10). It grows with the latency of the collective, so with the number of ranks in a ring, and with the ratio of communication to calculation. I would measure 10, 25, 50 and 100 MB, because the exposed time rises only slowly above the best value and steeply below it.

Two things disturb the overlap whatever the size. If the order in which the weights are registered is not the order of their use, a bucket waits for a late gradient. And unused weights need `find_unused_parameters`, which searches the graph in each step.

**Q6 (math). "How does gradient compression with error feedback work, and why is the feedback necessary?"**

Each worker sends a compressed gradient, for example the $k$ largest entries. This choice is biased. An entry that is small but always has the same sign is never sent, and its weight never moves.

With feedback the worker keeps the rest, $e_{t+1}=g_t+e_t-C(g_t+e_t)$, and adds it to the next gradient. So everything is sent sooner or later. Formally, the point $w_t-\eta e_t$ makes exactly the uncompressed steps, and the weights stay near it as long as the rest is bounded.

In the program below, with four weights and one entry sent per step, the fourth weight stays at 0.975 of its start after 5,000 steps without feedback and reaches 0.007 with it.

*Follow-up: would you use it in a data centre?* Usually not beyond BF16. Fast connections and overlap hide the exchange, the sparse sum grows with the number of ranks, and Adam's step is not linear. It becomes interesting between data centres, where local steps are the main competitor.

**Q7 (debugging). "With FSDP, step time is twice what you expected, and the profiler shows long gaps between kernels. What do you check?"**

Gaps mean that the GPU waits. For what? I look at the end of each gap.

If a gather ends there, the weights came too late. Then I check whether the next gather starts during the present unit (prefetching), whether the units are blocks and not the whole model or single layers, and whether weights are gathered in FP32 instead of BF16, which doubles the traffic. If the network itself is slow, I measure the all-gather alone with the same sizes.

If no collective is near the gap, the CPU is too slow in starting kernels: many tiny operations, Python code between them, or calls such as `.item()` and logging that wait for the GPU. Compiling the model helps against the first.

If the gaps occur on one rank only, it waits for a slower one. *Follow-up: which number would show that the network is innocent?* The tokens per rank against $F/\mathrm{BW}$ with the measured bandwidth. If they are far above, the traffic should have been hidden, and the schedule is wrong. Chapter 43 continues the diagnosis for large jobs.

**Q8 (math). "In the pairwise endpoint model, derive the total received-byte lower bound $2(N-1)S$ and the corresponding bound for the busiest rank. Which algorithms meet the latency bound?"**

*Bytes.* Take one position of the list and count messages that carry a value for it. Look at the first moment at which a rank has the complete sum. Until then each of the other $N-1$ ranks has sent at least once, since its contribution had to leave it. Afterwards each of these ranks must still receive at least once, since a message completes only its receiver. So at least $2(N-1)$ messages per position, $2(N-1)S$ bytes in total, and at least $2\frac{N-1}NS$ received by some rank. Where the sum is formed, and how often, plays no role.

*Rounds.* The number of contributions that a rank can know at most doubles in a round, so $\lceil\log_2N\rceil$ rounds are needed.

The ring meets the limit for the bytes. Recursive doubling meets the one for rounds. Halving and doubling meets the bytes exactly and needs twice the smallest number of rounds. *Follow-up: how can a switch beat this?* It adds itself. It is one more participant that sends and receives, so the average over $N$ ranks no longer bounds the busiest rank. Each rank sends only $S$.

**Q9 (math). "Your all-to-all for expert parallelism uses 63 point-to-point messages per rank on 64 ranks. When would Bruck's algorithm be better?"**

Let each rank have $S$ bytes in total. Directly: $63\alpha+\frac{63}{64}S\beta$. Bruck: 6 rounds with half of the data each, $6\alpha+3S\beta$.

Bruck saves $57\alpha$ and pays $(3-0.98)S\beta\approx2S\beta$. It is better for $S< 28\alpha/\beta$. With 5 microseconds and 25 GB/s this is 3.5 MB per rank.

In training, a rank usually sends more than this, so the direct method is used. Real libraries also send many messages at once, which our model forbids and which favours the direct method further. In inference with few tokens per step, the pieces are tiny and few rounds matter.

**Q10 (math). "How would you choose DDP's bucket size from first principles?"**

Let the backward pass produce $Q$ bytes in $T_b$ seconds at a constant rate. A bucket of $b$ bytes costs $\alpha_e+bc$. A new one is ready every $bT_b/Q$ seconds. The connection keeps up if $\alpha_e+bc\le bT_b/Q$. Then only the last bucket is exposed, which argues for the smallest bucket that satisfies this: $b^\ast=\alpha_e/(T_b/Q-c)$.

For 2 GB in 200 ms on 64 ranks with 25 GB/s and 5 microseconds, $\alpha_e=0.63$ ms, and $b^\ast=29.6$ MB with 3.0 ms exposed. The simulation confirms it with 31 MB and 3.1 ms. With 1 MB more than a second is exposed.

If $Qc>T_b$, no size helps, because all transfers together are longer than the backward pass. *Follow-up: which assumption is the weakest?* The constant rate. A large embedding delivers its gradient at the very end, in one piece.

**Q11 (depth). "What does ZeRO++ change, and what does it cost?"**

It reduces what stage 3 sends between nodes from 3 model sizes to 0.75. The forward gather sends 8-bit weights: 0.5. A second set of 16-bit weights inside each node serves the backward gather: 0. The gradients are first reduced inside the node and then sent with 4 bits: 0.25.

The costs are rounding errors in the weights of the forward pass and in the gradients, the memory for the second set, and the calculations for packing. The paper reports no loss of accuracy in its experiments and up to 2.16 times the throughput on 384 GPUs. It helps when the communication is exposed. If it is hidden, one pays for nothing.

**Q12 (depth). "You switch from AdamW to Muon in an FSDP run. What breaks, and how do you shard it?"**

Muon changes the whole matrix of the momentum by products with itself. With FSDP a rank has only some rows. If it treats them as a matrix of their own, it calculates another update. No error message appears.

I see three ways. Gather the matrix for the calculation and keep only the own part of the result: simple, but additional traffic, and several ranks calculate the same. Or give whole matrices to owners, so that the reduce-scatter already delivers the complete gradient to one rank: no additional traffic, but the work must be balanced, and there must be more matrices than ranks. Or use an optimizer that works on blocks and accept another algorithm.

The arithmetic is small: five steps on a 4,096 × 4,096 matrix are 0.5 percent of the training work at 4 million tokens per batch. *Follow-up: what else must be checked?* Embeddings and vectors usually stay with AdamW. The learning rate must be tuned again. And saved states must contain the layout, because the shards are now uneven.

**Q13 (code). "Write the gradient synchronization of DDP without using DDP."**

The shortest correct version, after `loss.backward()` and before clipping and the optimizer:

```python
# fragment
for p in model.parameters():
    if p.grad is None:                    # an unused weight must take part too
        p.grad = torch.zeros_like(p)
    dist.all_reduce(p.grad)
    p.grad /= dist.get_world_size()
```

At the start, `dist.broadcast(p.data, src=0)` for each weight. Then I would name what is missing. One collective per weight pays the latency hundreds of times, so gradients should be joined in buckets. Nothing overlaps with the backward pass, so one uses hooks and asynchronous calls. And the mean is right only if all ranks have equally many tokens. The program `MiniDDP` in this chapter adds the first two.

**Q14 (diagnosis). "After moving from 8 to 512 GPUs with the same batch per GPU, the loss per token is worse. The systems team says all gradients are correct. What do you think?"**

The global batch is 64 times larger, so for the same number of tokens there are 64 times fewer updates. If the batch is now above the critical size, this is the expected result and no error. I would measure the noise scale from the lengths of the gradients before and after averaging.

Then I check the settings that depend on the batch: the learning rate, the length of the warmup in tokens, the momentum constants, the weight decay per token. A warmup of 1,000 steps now consumes 64 times as many tokens.

To separate the causes, I train on 512 GPUs with a 64th of the batch per GPU, which gives the old global batch, or on 8 GPUs with accumulation to the large batch. If the second shows the same worse loss, the hardware is innocent. *Follow-up: what if the large batch is not above the critical size?* Then the settings were not adapted.

**Q15 (design). "Train one model across two data centres with 10 Gb/s between them. What do you do?"**

First the numbers. 10 Gb/s are 1.25 GB/s, shared by everybody. A model with 10 billion weights has 20 GB of BF16 gradients. With a complete set of shards in each centre, an exchange sends 20 GB in each direction, 16 s. If a step takes 5 s, an exchange in every step is impossible.

So I would exchange rarely. Each centre trains synchronously inside. Every $H$ steps the changes of the weights are averaged, as in DiLoCo. With $H=100$ the exchange has 500 s of time for 16 s of traffic, or 32 s if the changes are sent in FP32. If one sends fragments in turn, there is no peak.

What can go wrong? The data must be mixed equally in both centres, otherwise they drift apart. The outer step must be tuned. A baseline is needed: the same number of tokens with one exchange per step on a smaller model, and a training in one centre alone for the same time. If the second is nearly as good, the second centre is not worth the trouble.

**Q16 (depth). "A checkpoint from 64 ranks must continue on 48. What has to work?"**

The states: weights and optimizer states must be saved with their global position, not as "file of rank 17". Then each of the 48 ranks reads the pieces of its new shard. The step and the schedule are copied.

The data: the position must be stored globally, as a number of consumed examples or a state of the loader that can be divided again. The 64 separate positions cannot be given to 48 ranks.

The training: with the same batch per rank the global batch falls by a quarter. I would keep it, for example with more tokens per rank or accumulation, or adapt the learning rate. The random generators cannot be continued exactly. So I expect the same loss within noise but no equal bits, and I test this once with a small model: 4 ranks, save, 2 ranks, compare with one process.

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q1: all-reduce times.
grad_bytes = 7e9 * 2
print(f"Q1 NVLink ring over 8 GPUs: {2 * 7 / 8 * grad_bytes / 450e9 * 1e3:.0f} ms; inter-node stage over 64 nodes: {2 * 63 / 64 * grad_bytes / 8 / 50e9 * 1e3:.0f} ms")

# Q2: latency terms for 1024 ranks.
alpha, p = 5e-6, 1024; print(f"Q2 ring latency term {2 * (p - 1) * alpha * 1e3:.2f} ms, tree latency term {2 * np.log2(p) * alpha * 1e3:.2f} ms")

# Q3: a simulated ring all-reduce gives the sum and moves 2(p-1)/p of the data per rank.
p, n = 4, 12; data = [rng.standard_normal(n) for _ in range(p)]; chunks = [np.array_split(d.copy(), p) for d in data]; sent = 0
for step in range(p - 1):                       # reduce-scatter
    msgs = [(r, (r - step) % p, chunks[r][(r - step) % p].copy()) for r in range(p)]
    for r, c, m in msgs: chunks[(r + 1) % p][c] += m; sent += m.size
for step in range(p - 1):                       # all-gather
    msgs = [(r, (r + 1 - step) % p, chunks[r][(r + 1 - step) % p].copy()) for r in range(p)]
    for r, c, m in msgs: chunks[(r + 1) % p][c] = m; sent += m.size
result = [np.concatenate(c) for c in chunks]
print("Q3 ring all-reduce error:", max(np.abs(r - sum(data)).max() for r in result), " elements sent per rank / n:", sent / p / n, " 2(p-1)/p =", 2 * (p - 1) / p)
print("Q3 ZeRO-3 vs DDP traffic:", 3 / 2)

# Q6: top-1 compression with and without error feedback. Coordinates 0-2 carry gradient noise (as in SGD),
# coordinate 3 has a small but consistent gradient. Without feedback it is never selected and never moves.
H = np.diag([1.0, 1.0, 1.0, 0.05])
for feedback in (False, True):
    r = np.random.default_rng(1); w = np.ones(4); e = np.zeros(4)
    for _ in range(5000):
        g = H @ w + np.r_[0.3 * r.standard_normal(3), 0.0] + (e if feedback else 0)
        keep = np.argmax(np.abs(g)); c = np.zeros(4); c[keep] = g[keep]
        if feedback: e = g - c
        w -= 0.1 * c
    print(f"Q6 error feedback={feedback}: w[3] after 5000 steps = {w[3]:.4f} (optimum 0)")
```

## Exercises

**Exercise 41.1.** Calculate the memory for the states of a model with 13 billion weights on 32 GPUs, for DDP and the three stages of ZeRO.

*Solution.* DDP: $16\cdot13=208$ GB. ZeRO-1: $4\cdot13+12\cdot13/32=52+4.9=56.9$ GB. ZeRO-2: $2\cdot13+14\cdot13/32=26+5.7=31.7$ GB. ZeRO-3: $208/32=6.5$ GB plus the gathered layers.

**Exercise 41.2.** A ring adds lists of 1 GB on 64 ranks with $\alpha=10$ microseconds and 25 GB/s. How long does it take, and which share is latency? And for 1 MB?

*Solution.* Bytes: $2\cdot\frac{63}{64}\cdot1/25$ s = 78.8 ms. Latency: 126 · 10 microseconds = 1.26 ms, about 1.6 percent of the total. For 1 MB the bytes need only 0.079 ms, and the latency of 1.26 ms dominates.

**Exercise 41.3.** Why is it different to clip each rank's gradient before the all-reduce, or the mean afterwards?

*Solution.* Clipping is not linear. Take two ranks with the gradients 10 and −9 and the limit 1. The mean is 0.5 and is not clipped. If each clips first, we get 1 and −1 with the mean 0. The reverse cannot happen. The mean is never longer than the longest single gradient. So if no rank has to clip, the mean is not clipped either, and both ways agree.

**Exercise 41.4.** Show that the reduce-scatter and the all-gather of ZeRO-1 send as much as DDP's all-reduce.

*Solution.* A ring all-reduce of $\Psi$ numbers is a reduce-scatter with $\frac{N-1}N\Psi$ numbers per rank and an all-gather with the same amount. ZeRO-1 does the same two collectives. Only the second one carries new weights instead of finished gradients, and both lists have $\Psi$ numbers. This assumes the same number format for both.

**Exercise 41.5.** Hybrid sharding with 8 GPUs per node on 16 nodes and 70 billion weights: how much memory per GPU, and what goes over the network?

*Solution.* $16\cdot70/8=140$ GB, too much for 80 GB. Groups of two nodes give 70 GB, which is still too tight with activations, and four nodes give 35 GB. Over the network goes the all-reduce of the gradient shards between the copies. With groups of one node it would be $2\cdot70/8=17.5$ GB of BF16 gradients per GPU, sent $2\cdot\frac{15}{16}$ times, so 32.8 GB. With larger groups a part of the gathers crosses the network too.

**Exercise 41.6.** Show that recursive halving followed by doubling sends exactly $2\frac{N-1}Nn$ numbers per rank for $N=2^k$ and lists of $n$ numbers.

*Solution.* In round $i$ of the first phase each rank sends half of its present piece, $n/2^i$ numbers. The sum for $i=1$ to $k$ is $n(1-2^{-k})=\frac{N-1}Nn$. The second phase sends the same amounts in the opposite order. For $N=8$ and $n=8{,}000$ these are 14,000, as the laboratory counts.

**Exercise 41.7.** With $\alpha=5$ microseconds and 25 GB/s: from which size on does a ring on 1,024 ranks become *faster* than the double binary tree?

*Solution.* The difference in latency is $2(1023-10)\alpha$, the difference in bytes $2S\beta/N$. Equal for $S=1013\cdot1024\cdot5\cdot10^{-6}\cdot25\cdot10^9=1.3\cdot10^{11}$ bytes. Below about 130 GB the tree is faster, so always.

**Exercise 41.8.** A switch does the additions. How long does an all-reduce of 1 GB take on 64 ranks with 25 GB/s per direction, and which new question arises?

*Solution.* Each rank sends 1 GB and receives 1 GB at the same time: 40 ms, instead of 79 ms in the ring. The sums are now formed in the arithmetic and the order of the switch. So one must ask whether BF16 gradients are added in BF16 or in FP32, and whether two runs give the same bits.

**Exercise 41.9.** Streaming DiLoCo exchanges the model in 8 fragments during an outer step of $H=100$ inner steps. By how much does it reduce the peak and the average traffic, compared with DiLoCo and with data parallelism?

*Solution.* DiLoCo already sends on average 100 times less than data parallelism, but the whole model at once. With fragments, each exchange is 8 times smaller, and there is one every 12.5 steps. So the peak falls by 8. The average stays the same as in DiLoCo, because each fragment is still sent once per outer step. It falls further only if the numbers are rounded.

### Warm-up

**Exercise 41.10 (easy).** Eight processes run on two nodes with four GPUs each. Which rank, local rank and world size does the second process on the second node have in the usual numbering?

*Solution.* Rank 5, local rank 1, world size 8. The ranks 0 to 3 are on the first node.

**Exercise 41.11 (easy).** Four ranks have the numbers 1, 2, 3, 4. What does each have after an all-reduce with the sum, after an all-gather, and after a broadcast from rank 2?

*Solution.* All have 10. All have 1, 2, 3, 4. All have 3.

**Exercise 41.12 (easy).** In a ring with 5 ranks and a list of 100 MB: how large is a part, how many rounds are there, and how much does each rank send?

*Solution.* 20 MB, 8 rounds, 160 MB. The formula gives $2\cdot\frac45\cdot100$, the same.

**Exercise 41.13 (easy).** Your loss is the *sum* over the examples of a rank, and DDP averages over 4 ranks. By which factor does the gradient differ from that of one process that sums over all examples?

*Solution.* It is 4 times smaller. DDP forms the sum of the four rank gradients, which is right, and then divides by 4.

**Exercise 41.14 (easy).** A test set of 1,000 examples is evaluated on 7 ranks with `DistributedSampler` and its default setting. How many examples are counted twice?

*Solution.* Each rank gets $\lceil1000/7\rceil=143$ examples, together 1,001. One example is counted twice.

**Exercise 41.15 (easy).** The test program of a library prints 180 GB/s as $S/T$ for an all-reduce on 8 GPUs. What is the bus bandwidth? Is it good for a hardware speed of 450 GB/s?

*Solution.* $2\cdot\frac78\cdot180=315$ GB/s, or 70 percent of the hardware. That is mediocre. For large lists more is usual, so check the size of the list and the topology.

### Medium

**Exercise 41.16 (medium).** Continue the ring of the picture for the first layer. The four gradients of $W_1$ are (−3, −1, 0, 0), (0, 0, −5, −2), (−1, −1, −1, −1) and (−4, −2, −2, −1). Follow part 2.

*Solution.* Part 2 starts at rank 3 with −2. Rank 0 adds 0: −2. Rank 1 adds −5: −7. Rank 2 adds −1: −8. Rank 2 owns the finished sum −8. The mean is −2.

**Exercise 41.17 (medium).** Reduce the four lists of $W_2$ by recursive halving instead of the ring. What do ranks 0 and 1 have after each round?

*Solution.* Round 1 with rank 2: rank 0 keeps parts 0 and 1 and adds 0 and −1 to its 0 and 0, which gives 0, −1. Rank 1 does this with rank 3 and has 4, −3. Round 2 with rank 1: rank 0 keeps part 0, $0+4=4$, and rank 1 has part 1, $-1-3=-4$. These are the sums of the table, after two rounds instead of three.

**Exercise 41.18 (medium).** Rank 0 has the values 2, 4 and rank 1 the values 6. Give the mean and variance that synchronized batch normalization uses. What would the average of the two local means be?

*Solution.* Count 3, sum 12, sum of squares 56. Mean 4, variance $56/3-16=2.67$. The average of the local means is $(3+6)/2=4.5$, because the ranks have different numbers of values.

**Exercise 41.19 (medium).** Two ranks accumulate two small batches. The token counts are (4, 1) and (2, 3) for rank 0 and rank 1. By which factor must each rank multiply its loss sums?

*Solution.* $K=4+1+2+3=10$ and $N=2$, so every loss sum is multiplied by $2/10$, in both small batches and on both ranks.

**Exercise 41.20 (medium).** Buckets are ready every 10 ms, ten times. Each costs 0.5 ms plus 1 ms per 4 MB, and has 40 MB. The backward pass takes 100 ms. How much is exposed? And if the buckets are halved?

*Solution.* A bucket costs 10.5 ms, more than the 10 ms until the next. Each adds 0.5 ms to the queue. The first ends at 20.5, the tenth at 115 ms. So 15 ms are exposed. With 20 MB a bucket costs 5.5 ms and comes every 5 ms. Again 0.5 ms are added each time, but 20 times: the end is at 5 + 20 · 5.5 = 115 ms. The same. Here $\alpha_e/(T_b/Q-c)=0.5/(0.25-0.25)$ has no finite value: the transfers alone fill the whole backward pass.

**Exercise 41.21 (medium).** An H100-like GPU reaches 300 TFLOP/s and has 50 GB/s of network. A sequence has 2,048 tokens. How many sequences per GPU hide the exchange in DDP?

*Solution.* $3\cdot10^{14}/(5\cdot10^{10})=6{,}000$ tokens, so 3 sequences with 6,144 tokens just suffice without reserve. I would plan 4 to 6.

**Exercise 41.22 (medium).** FSDP with three small batches per update and reduce-scatter in each. Count the traffic per update in units of the model size, and compare with DDP with `no_sync()`.

*Solution.* Each small batch has two gathers and one reduction: 3 · 3 = 9. DDP sends 2 once. If the reduction is done only once, FSDP sends $3\cdot2+1=7$, but must keep the complete gradients.

**Exercise 41.23 (medium).** Three units with 1, 4 and 1 billion weights are trained on 16 ranks with prefetching. All gathered weights and complete gradients are in BF16. Where is the peak, and how can it be lowered?

*Solution.* Shards: $16\cdot6/16=6$ GB. In the backward pass at the middle unit: its weights 8, the next unit 2, its gradient 8, together 18 GB. The peak is 24 GB. Divide the middle unit into four units of one billion. Then at most $2+2+2=6$ GB are there, and the peak is 12 GB.

**Exercise 41.24 (medium).** A matrix with 10 rows is sharded over 4 ranks with the rule of `torch.chunk`. How many rows has each rank? How much larger is the largest shard than the mean?

*Solution.* The pieces have $\lceil10/4\rceil=3$ rows: 3, 3, 3, 1. The mean is 2.5, so the largest is 1.2 times as large.

**Exercise 41.25 (medium).** The noise scale is 8,000 and a GPU can process 250 examples at a time. How many GPUs give at least 80 percent of the largest possible progress per step? How many updates and examples relative to the smallest values does this cost?

*Solution.* $1/(1+8000/B)\ge0.8$ gives $B\ge32{,}000$, so 128 GPUs. Updates: 1.25 times the minimum. Examples: $E/E_{\min}=1+B/B_{\text{noise}}=5$ times the minimum. The last bit of speed is expensive.

**Exercise 41.26 (medium).** A gradient has the entries (3, 0.5) in every step, and only the larger entry is sent. In which step is the second entry sent for the first time with error feedback, and how large is it then?

*Solution.* The first entry is always sent completely while it is larger, so its memory is 0. The second grows by 0.5 per step. It is 3.0 in step 6 (equal) and 3.5 in step 7, where it is larger than 3 and is sent with the value 3.5, the sum of seven steps. In step 7 the first entry stays in the memory and is 6 in the next step.

### Hard

**Exercise 41.27 (hard).** Prove that a reduce-scatter on $N$ ranks needs at least $N-1$ messages per position, and that an all-gather needs $N-1$ messages per piece. Conclude which rank load is unavoidable.

*Solution.* For the reduce-scatter, one rank must know the sum of a position. Each of the other $N-1$ contributions must leave its rank, so each of these ranks sends at least once: $N-1$ messages. For the all-gather, each of the $N-1$ ranks that do not have a piece must receive it at least once. With $S$ bytes in total, all ranks together move at least $(N-1)S$ bytes in each case, so the mean per rank is $\frac{N-1}NS$. The ring reaches this in both halves.

**Exercise 41.28 (hard).** In recursive doubling every rank forms the complete sum itself. How many messages per position are sent in total for $N=2^k$? Compare with the lower limit. Where in the proof is there room for the additional messages?

*Solution.* In each of the $k$ rounds all $N$ ranks send: $N\log_2N$, for 8 ranks 24 instead of 14. The proof counts for each rank one message before the first complete sum and one after it. In recursive doubling all ranks become complete in the last round together. Before it, many messages have been sent that carry the same partial sums to several ranks. If one puts the messages of the last round in an order, the first of them completes the first rank, and the seven others are "after the moment". Before it there were $16+1$ messages instead of the necessary 7.

**Exercise 41.29 (hard).** A rank can send and receive at the same time. Show that a broadcast of $S$ bytes in a chain of $N$ ranks takes about $S\beta$ and not $(N-1)S\beta$, if the list is cut into $m$ pieces. Which $m$ is best?

*Solution.* The first piece reaches the last rank after $N-1$ rounds. After that one more piece arrives per round. So there are $N-2+m$ rounds with $\alpha+\frac Sm\beta$ each. The terms with $m$ are $m\alpha+(N-2)\frac Sm\beta$. The derivative is zero for $m=\sqrt{(N-2)S\beta/\alpha}$. For large $S$ the time approaches $S\beta$. This is the idea behind the pipelined trees.

**Exercise 41.30 (hard).** Hybrid sharding with groups of $N_s$ ranks and $N/N_s$ copies. Derive the bytes sent per rank and step, separately for traffic inside a group and between groups. Which $N_s$ makes the traffic between groups smallest, and what limits it?

*Solution.* Inside: two gathers and one reduce-scatter of $2\Psi$ bytes, $6\Psi\frac{N_s-1}{N_s}$. Between: an all-reduce of $2\Psi/N_s$ bytes over $N/N_s$ copies, $\frac{4\Psi}{N_s}\left(1-\frac{N_s}N\right)$. This falls with $N_s$ and is 0 for $N_s=N$, that is full sharding. But then the traffic "inside" the group crosses the network. The count is useful only as long as a group lies on fast connections. So one takes the largest group that still does, or the smallest that fits into memory if this is larger.

**Exercise 41.31 (hard).** Derive the condition under which ZeRO-1 is as fast as DDP, if the all-gather of the new weights is hidden behind the *next* forward pass.

*Solution.* The backward pass ($4PT/F$ seconds) hides the reduce-scatter ($2P/\mathrm{BW}$), which needs $T\ge\frac12F/\mathrm{BW}$. The forward pass ($2PT/F$) must hide the all-gather ($2P/\mathrm{BW}$), which needs $T\ge F/\mathrm{BW}$. So $F/\mathrm{BW}$ again. If the gather is not hidden, the step becomes $2P/\mathrm{BW}$ longer whatever $T$ is.

**Exercise 41.32 (hard).** Local gradient descent with $H$ steps on the losses $\frac{a_1}2w^2$ and $\frac{a_2}2(w-c)^2$ on two ranks. Show that for small learning rates the result of the averaging approaches the right minimum, whatever $H$ is.

*Solution.* After $H$ steps, rank 1 has $(1-\eta a_1)^Hw\approx(1-\eta Ha_1)w$, and rank 2 has $c+(1-\eta Ha_2)(w-c)$, up to terms of the order $(\eta H)^2$. The average is $w-\frac{\eta H}2\left(a_1w+a_2(w-c)\right)$. It does not move if $a_1w+a_2(w-c)=0$. This is exactly the condition for the minimum of the sum. So the drift is of the order $\eta H$. What counts is the product of the learning rate and the number of steps.

**Exercise 41.33 (hard).** All ranks use the same dropout mask by mistake. The gradient noise of an example consists of a part from the data with the variance $s^2$ and a part from dropout with the variance $d^2$. Each of $N$ ranks has one example. How large is the variance of the mean gradient, and what does it do to the useful batch size?

*Solution.* The data are independent: $s^2/N$. The dropout part is, as a simple model, the same number on all ranks, and its mean has the variance $d^2$. So the total is $s^2/N+d^2$ instead of $(s^2+d^2)/N$. More ranks no longer remove the second part. The noise has a floor. The training runs without an error message but gains less from more ranks than expected.

**Exercise 41.34 (hard).** The all-gather of the shards takes 40 ms for a unit, and the calculation of a unit 25 ms in the forward pass. Prefetching starts one gather at the beginning of the previous unit. How long does the forward pass of 80 equal units take approximately? Would it help to start two gathers in advance?

*Solution.* The connection needs 40 ms per unit, the GPU 25. The connection is the bottleneck, and the pass takes about 80 · 40 = 3,200 ms plus 25 for the last unit. Gathering further in advance helps against variations but not against a connection that is too slow on average. It only costs memory. Helpful are more tokens per rank, a smaller format, or groups with fast connections.

**Exercise 41.35 (hard).** Two ranks use FP32 weights that differ in one bit of one weight because of a hardware error in step 1,000. What does DDP do with this difference in the following steps? How would you find it cheaply?

*Solution.* DDP exchanges only gradients. The difference between the copies remains, and it changes slightly the gradients of the two ranks, but both receive the same mean. The copies continue side by side, each with its own version. With Adam the states are equal, so the difference in this weight stays nearly constant. Nothing reports it. A checksum of all weights on each rank every few hundred steps, compared with a small all-gather, finds it. Afterwards broadcast the weights from a healthy rank, or load the last checkpoint.

**Exercise 41.36 (project).** Extend the program `zero_one` to stage 3. Keep only shards of each layer, gather a layer before it is used in both passes, and count the sent numbers. Which tests do you write before you believe it?

*Solution.* Write the network as a list of layers with explicit forward and backward functions, as in our program with eight weights. For each layer: `all_gather_into_tensor`, calculation, throw away; in the backward pass gather again, `reduce_scatter_tensor` on the complete gradient, divide by $N$. Tests: one rank equals the ordinary program; four ranks equal one process in FP64 after several steps with clipping; sizes that are not divisible by four; different starting weights on the ranks; the counted traffic equals $3\frac{N-1}N$ times the padded size; and a time limit around everything.

### Check the small calculations of this chapter

```python
# The small hand calculations of this chapter.
from math import ceil, log2, sqrt
import numpy as np

def near(x, y, tol=0.006):
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    return x.shape == y.shape and bool(np.all(abs(x - y) <= tol * abs(y) + 1e-9))

ring = lambda n, size: 2 * (n - 1) / n * size
# Eight weights: bytes stored and sent, on four and on two ranks.
assert [32 + 32 + 64, 32 + 32 + 16, 32 + 8 + 16, 8 + 8 + 16] == [128, 80, 56, 32]
assert near([ring(4, 32), 3 * 24, ring(2, 32), 3 * 2 * 8], [48, 72, 32, 48])
# The three rounds of the ring for the second layer.
lists = np.array([[0, 0, 2, -1], [3, -2, 3, -2], [0, -1, 0, -2], [1, -1, 3, -3]])
state = lists.copy()
for k in range(3):
    sent = [(r, (r - k - 1) % 4, state[r, (r - k - 1) % 4]) for r in range(4)]
    for r, part, value in sent:
        state[(r + 1) % 4, part] += value
assert (np.diag(state) == lists.sum(0)).all() and (state[0] == [4, -2, 5, -1]).all()
# Token weights, batch normalization, sampler.
assert near([(4 + 0) / 2, (3 + 0 + 8) / 3, (6 + 0 + 8) / 8], [2, 3.67, 1.75])
assert near([9 / 3 / 2 + 5 / 2, 14 / 4, 14 / 4 / 2, 30 / 301], [4, 3.5, 1.75, 0.0997])
assert near([56 / 3 - 16, sqrt(32), 1 / sqrt(32)], [2.67, 5.66, 0.177])
# Collectives.
assert near([ring(4, 64), ring(8, 160), ring(8, 80), ring(64, 1)], [96, 280, 140, 1.97])
assert near([30 * 0.005 + ring(16, 0.2) / 50 * 1e3, 4 * (0.005 + 4)], [7.65, 16.0])
cross = lambda n: n * 5e-6 * 25e9 * (n - 1 - log2(n))
assert near([cross(8) / 1e6, cross(1024) / 1e9], [4, 130], 0.02)
assert near([ring(8, 14) / 450, ring(64, 1.75) / 50, 28 / 50], [0.0544, 0.0689, 0.56])
assert near([57 * 5e-6 * 25e9 / (3 - 63 / 64) / 1e6], [3.5], 0.02)
assert near(2 * 15 * 16 * 2**20 / 14e9 * 1e3, 36, 0.01)
# Queues of buckets: ready times and durations.
def last(ready, cost):
    end = 0.0
    for r in ready:
        end = max(end, r) + cost
    return end
assert [last((4, 8, 12), 5), last((4, 8, 12), 3)] == [19, 15]
assert near([last(range(10, 101, 10), 10.5), last(range(5, 101, 5), 5.5)], [115, 115])
# Thresholds and efficiency.
assert near([150e12 / 25e9, 150e12 / 300e9, 400e12 / 50e9], [6000, 500, 8000])
assert near([1 / (0.02 + 0.98 / 64), 3e14 / 5e10], [28.3, 6000])
# States and peaks, in GB.
assert near([16 * 7, 32 + 96 / 64, 16 + 112 / 64], [112, 33.5, 17.75])
assert near([17.5 + 5.25, 14 + 1.6, 1.4 + 1.8, 13 + 1.95], [22.75, 15.6, 3.2, 14.95])
assert near([1.4 * 7 / 8, 6 + 18, 6 + 6, 128e3 * 8192 / 1e9], [1.225, 24, 12, 1.05])
assert near([4 * 13 + 12 * 13 / 32, 2 * 13 + 14 * 13 / 32], [56.9, 31.7])
assert near([2 * 8e9 * 8192 / 2e14, 6 * 8e9 * 8192 / 2e14], [0.655, 1.966])
assert near([ring(16, 17.5), 35 + 0, 16 * 70 / 32], [32.8, 35, 35])
# Noise scale.
noise = 3.5 / (1 / 64 - 1 / 512)
assert near([noise, (512 * 1.5 - 64 * 5) / 448], [256, 1])
assert near([1 + 8000 / 32000, 1 + 4], [1.25, 5])
# Rounding to three decimal digits near 1000.
near_1000 = lambda x: 10 * round(x / 10)
assert [near_1000(near_1000(1004) + 4), near_1000(1000 + 8)] == [1000, 1010]
# Exercises.
assert [ceil(1000 / 7) * 7 - 1000, 3 * 3, 3 * 2 + 1, 8 * 3] == [1, 9, 7, 24]
assert near([ring(8, 180), 8 * 20, 20 / 1.25, 100 * 5], [315, 160, 16, 500])
print("all small calculations of this chapter: passed")
```

## Fundamentals and follow-up

### Distributed loss normalization

**Fundamentals.** Two workers supervise 30 and 10 tokens. What fraction of the examples in a global token mean should come from the second worker?

**Follow-up.** The workers' local mean gradients are 2 and 6 for one parameter. Find the global token-mean gradient. If the framework averages two worker gradients, how should each local mean be scaled?

### Worked solutions

**Fundamentals.** Each supervised token counts once. The second worker has 10 of 40 tokens, so a quarter.

**Follow-up.** The sums of the gradients are 30 · 2 = 60 and 10 · 6 = 60. The mean over all tokens is $120/40=3$. If the library averages over two workers, each must multiply its local *mean* by $2k_i/40$, where $k_i$ is its number of tokens. The scaled values are $2\cdot60/40=3$ on both, and their average is 3. The factor 2 cancels the division by the number of workers. Without the rescaling the result would be $(2+6)/2=4$.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes. For the background in optimization see [Patterns, Predictions, and Actions](source:B05). In this book, Chapter 98 describes networks and collectives, Chapter 40 the memory of one GPU, Chapter 42 the division of the model, Chapter 43 the practice of large trainings, and Chapter 150 local steps.

*Revised in December 2026.* What was read for this edition, and how far: for every arXiv link of this chapter the abstract was read and compared with our sentences. Of these papers we also read the parts that we quote: ZeRO (memory and traffic of the stages), ZeRO++ (the three exchanges and the relation to other partitions), Moonlight (the section on distributed Muon), McCandlish et al. (the derivation and the appendix on measuring the noise scale), DiLoCo (the algorithm and the outer settings), Li et al. (the measurements of bucket sizes). We repeated none of their experiments. Works marked as preprints have, as far as we know, not been reviewed.

**Documents of libraries, opened on 26 December 2026.** PyTorch 2.16: [DistributedDataParallel](https://docs.pytorch.org/docs/2.16/generated/torch.nn.parallel.DistributedDataParallel.html) and its [design notes](https://docs.pytorch.org/docs/2.16/notes/ddp.html), [torch.distributed](https://docs.pytorch.org/docs/2.16/distributed.html), [fully_shard (FSDP2)](https://docs.pytorch.org/docs/2.16/distributed/fsdp.fully_shard.html), [the older FSDP](https://docs.pytorch.org/docs/2.16/distributed/fsdp.html), [DTensor](https://docs.pytorch.org/docs/2.16/distributed/tensor.html), [distributed checkpoints](https://docs.pytorch.org/docs/2.16/distributed/checkpoint.html), [torchrun](https://docs.pytorch.org/docs/2.16/distributed/elastic/run.html), [ZeroRedundancyOptimizer](https://docs.pytorch.org/docs/2.16/distributed/optim.html), [SyncBatchNorm](https://docs.pytorch.org/docs/2.16/generated/torch.nn.SyncBatchNorm.html), [samplers](https://docs.pytorch.org/docs/2.16/utils/data.html) and the [Flight Recorder tutorial](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html). DeepSpeed: [configuration](https://www.deepspeed.ai/docs/config-json/), [ZeRO++ tutorial](https://www.deepspeed.ai/tutorials/zeropp/), [universal checkpoints](https://www.deepspeed.ai/tutorials/universal-checkpointing/). NVIDIA: [environment variables of NCCL 2.32](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) and the [explanation of nccl-tests](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md). Defaults change between versions. Our programs ran with PyTorch 2.8.0, so options that exist only in newer versions were not tried.

**Collectives.** [Patarasuk and Yuan, "Bandwidth optimal all-reduce algorithms for clusters of workstations"](https://www.cs.fsu.edu/~xyuan/paper/09jpdc.pdf) (JPDC, 2009; the proof was read). Hu et al., ["Demystifying NCCL"](https://arxiv.org/abs/2507.04786) (2025); Devraj et al., ["Efficient AllReduce with stragglers"](https://arxiv.org/abs/2505.23523) (2025); Chen et al., ["Don't let a few network failures slow the entire AllReduce"](https://arxiv.org/abs/2606.01680) (2026); He et al., ["Zero-SM NCCL"](https://arxiv.org/abs/2611.18075) (2026). Cited from the earlier edition and not opened again: Thakur, Rabenseifner and Gropp, "Optimization of collective communication operations in MPICH" (IJHPCA, 2005); Chan et al., "Collective communication: theory, practice, and experience" (CCPE, 2007); Sanders, Speck and Träff, "Two-tree algorithms for full bandwidth broadcast, reduction and scan" (Parallel Computing, 2009); Bruck et al., "Efficient algorithms for all-to-all communications in multiport message-passing systems" (IEEE TPDS, 1997).

**Data parallelism and sharding.** Li et al., ["PyTorch Distributed: experiences on accelerating data parallel training"](https://arxiv.org/abs/2006.15704) (VLDB, 2020); Sergeev and Del Balso, ["Horovod"](https://arxiv.org/abs/1802.05799) (2018), which made the ring popular for deep learning; Rajbhandari et al., ["ZeRO"](https://arxiv.org/abs/1910.02054) (SC, 2020); Ren et al., ["ZeRO-Offload"](https://arxiv.org/abs/2101.06840) (2021); Rajbhandari et al., ["ZeRO-Infinity"](https://arxiv.org/abs/2104.07857) (2021); Zhao et al., ["PyTorch FSDP"](https://arxiv.org/abs/2304.11277) (VLDB, 2023); Wang et al., ["ZeRO++"](https://arxiv.org/abs/2306.10209) (2023); Zhang et al., ["SimpleFSDP"](https://arxiv.org/abs/2411.00284) (2024); Liang et al., ["TorchTitan"](https://arxiv.org/abs/2410.06511) (2024); Jiang et al., ["MegaScale"](https://arxiv.org/abs/2402.15627) (2024); Wang et al., ["veScale-FSDP"](https://arxiv.org/abs/2602.22437) (2026).

**Batch size.** Goyal et al., ["Accurate, large minibatch SGD"](https://arxiv.org/abs/1706.02677) (2017); McCandlish et al., ["An empirical model of large-batch training"](https://arxiv.org/abs/1812.06162) (2018); Shallue et al., ["Measuring the effects of data parallelism on neural network training"](https://arxiv.org/abs/1811.03600) (2018); You et al., ["Large batch optimization for deep learning"](https://arxiv.org/abs/1904.00962) (LAMB, 2019), a rule with one learning rate per layer; Malladi et al., ["On the SDEs and scaling rules for adaptive gradient algorithms"](https://arxiv.org/abs/2205.10287) (2022); Zhang et al., ["How does critical batch size scale in pre-training?"](https://arxiv.org/abs/2410.21676) (2024); Merrill et al., ["Critical batch size revisited"](https://arxiv.org/abs/2505.23971) (2025); Naganuma et al., ["Adaptive batch sizes using non-Euclidean gradient noise scales"](https://arxiv.org/abs/2602.03001) (2026); Aach et al., ["OpenGNS"](https://arxiv.org/abs/2611.24331) (2026); Guha, ["Critical sequence length"](https://arxiv.org/abs/2612.03183) (2026); Bansal et al., ["Critical batch size for LLM policy optimization"](https://arxiv.org/abs/2612.07110) (2026).

**Compression and local steps.** Alistarh et al., ["QSGD"](https://arxiv.org/abs/1610.02132) (2016); Lin et al., ["Deep gradient compression"](https://arxiv.org/abs/1712.01887) (2017); Stich et al., ["Sparsified SGD with memory"](https://arxiv.org/abs/1809.07599) (2018); Karimireddy et al., ["Error feedback fixes signSGD and other gradient compression schemes"](https://arxiv.org/abs/1901.09847) (2019); Vogels et al., ["PowerSGD"](https://arxiv.org/abs/1905.13727) (2019); Tang et al., ["1-bit Adam"](https://arxiv.org/abs/2102.02888) (2021); Iosub and Levy, ["Do compress, feel uncompressed"](https://arxiv.org/abs/2612.32490) (2026), who compress another quantity and need no error feedback in their convex theory; Stich, ["Local SGD converges fast and communicates little"](https://arxiv.org/abs/1805.09767) (2018); Lin et al., ["Don't use large mini-batches, use local SGD"](https://arxiv.org/abs/1808.07217) (2018); Douillard et al., ["DiLoCo"](https://arxiv.org/abs/2311.08105) (2023) and ["Streaming DiLoCo"](https://arxiv.org/abs/2501.18512) (2025); Charles et al., ["Scaling laws for DiLoCo"](https://arxiv.org/abs/2503.09799) (2025); Peng et al., ["DeMo"](https://arxiv.org/abs/2411.19870) (2024); Horoi et al., ["Can model merging improve aggregation in DiLoCo?"](https://arxiv.org/abs/2607.03011) (2026); Belilovsky et al., ["How inner optimizers shape replica scaling"](https://arxiv.org/abs/2610.19064) (2026); Kopyshevskiy et al., ["LACCO"](https://arxiv.org/abs/2611.17991) (2026); Xin, ["Distributed MoE pretraining with DiLoCo"](https://arxiv.org/abs/2612.01273) (2026); Basit et al., ["Scalable decentralized training on heterogeneous GPU clusters"](https://arxiv.org/abs/2612.39911) (2026), who also report that an asynchronous variant did not work well.

**Matrix optimizers.** Liu et al., ["Muon is scalable for LLM training"](https://arxiv.org/abs/2502.16982) (2025); Ahn et al., ["Dion"](https://arxiv.org/abs/2504.05295) (2025); Gao et al., ["MatrixFSDP"](https://arxiv.org/abs/2607.05895) (2026); Liu et al., ["DMuon-2"](https://arxiv.org/abs/2611.07084) (2026); Shen and Li, ["Muon-LoGo"](https://arxiv.org/abs/2611.39929) (2026), who decide for each matrix whether blocks suffice; Fong et al., ["Dobb"](https://arxiv.org/abs/2610.39412) (2026).

**Failures and diagnosis.** Salpekar et al., ["Training LLMs with fault tolerant HSDP on 100,000 GPUs"](https://arxiv.org/abs/2602.00277) (2026); Liu et al., ["LiveR"](https://arxiv.org/abs/2605.22014) (2026); Gu et al., ["CCL-D"](https://arxiv.org/abs/2605.04478) (2026); Wang, ["SCOUT"](https://arxiv.org/abs/2608.11034) (2026), which compares equal copies to find the defective one; Stupple et al., ["Making sense of NCCL"](https://arxiv.org/abs/2612.12035) (2026).

**Programs.** All programs run on a CPU. Those with several processes use Gloo on one machine and stop after a time limit. The times of the all-reduce were measured on 26 December 2026 on an Intel i9-12900KF (16 cores, 62 GB) under Linux with PyTorch 2.8.0, while other programs were running. They say nothing about GPUs or NCCL. The experiment on compression and local steps uses one small network, one dataset, 5 starts for the choice of the learning rate and 20 other starts for the results.

**Reported questions.** The question on the types of distributed training follows [an entry on PracHub](https://prachub.com/interview-questions/distributed-training-strategies-and-how-backpropagation-works-in-each) that names Roblox, a technical screen for machine learning engineers (November 2026). The question on collectives is a part of [another entry](https://prachub.com/interview-questions/explain-parallelism-and-collectives-in-training) that names Amazon, an onsite interview for applied scientists (December 2025). We read summaries of both pages. The wording and the answers are ours. Whether and where these questions were really asked was not verified.
