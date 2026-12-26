# Tensor, pipeline, context, and expert parallelism

Chapter 41 divided the *data*: every GPU gets some of the examples, and the training state is shared. But each GPU still calculates complete layers for complete examples. This is not enough if a single layer is too large, if a single sequence needs more memory than a GPU has, or if there are more GPUs than examples. Then the calculation itself must be cut. A weight matrix lies on eight GPUs, the first layers on one machine and the last on another, one half of a sentence here and the other half there.

There are only a few ways to cut, and all of them follow from the rules of matrix multiplication. The difficulty is the bookkeeping. After each cut one must know who holds which numbers, which results are only partial, who has to send something to whom, and who waits. So we start with a network that fits on a page and cut it in every possible way. Afterwards the same questions return with real sizes.

| Part | The question that it answers |
|---|---|
| One small network on two devices | What does each way of cutting store, calculate and send? |
| Tensor parallelism | How do several GPUs share one matrix, and why must they sit close together? |
| Pipeline parallelism | How do GPUs share the layers, and where does the waiting come from? |
| Context parallelism | How do GPUs share one long sequence, although every token looks at the others? |
| Expert parallelism | How do tokens find their experts, and who waits for whom? |
| Placements and compilers | How does one write all this with three words, so that a library can do it? |
| Composing the dimensions | How does one combine the cuts and choose a layout for a given cluster? |
| Real processes | How does one test such a program, find a hang, and compare the model with a measurement? |

You need the matrix product and backpropagation (Chapter 2), attention (Chapter 16) and the count of training memory (Chapter 40). The collectives from Chapter 41 are repeated where they are used. You need not have divided a model before. All programs run on the CPU of one machine. How to run a large job for weeks, with data, checkpoints and failures, is the subject of Chapter 43.

## One small network on two devices

### Why copying the model is not enough

A model with 70 billion weights needs 16 bytes per weight during training, so 1,120 GB for its states (Chapter 40). No GPU has that. Sharding the states with ZeRO-3 over 64 GPUs leaves 17.5 GB on each. This solves the problem of the states, but three others remain.

*The activations are not divided.* One sequence of 8,192 tokens through 80 layers of this model leaves 228 GB of saved arrays, if nothing is recomputed. We calculate this number later. A GPU that has to process at least one complete sequence cannot avoid it by sharding weights.

*The batch cannot grow without limit.* With 16,384 GPUs and one sequence per GPU, a step would contain 134 million tokens of 8,192-token sequences. Beyond a certain size a larger batch hardly helps the training (Chapter 41).

*The traffic may not be hidden.* With ZeRO-3 each microbatch gathers all weights over the network again. If a GPU has only one short sequence per microbatch, it waits.

So one needs cuts inside the model. They divide the *work on one example*.

### The words

A **device** is one GPU. We run one process per device, and the number of a process is its **rank**. The ranks that work on the same cut form a **group**, and the number of members is the **degree** of the cut. We write $t$ for tensor, $p$ for pipeline, $c$ for context, $e$ for expert and $d$ for data parallelism.

An array can lie in the group in three ways. It is **replicated** if every rank has a complete copy. It is **sharded** if every rank has a different piece, a **shard**, and the pieces together give the array. And it is **partial** if every rank has an array of the full size, and the true array is the *sum* of them all. The last case is unusual for beginners. Nobody has the right numbers then, although everybody has an array that looks right.

Four collectives change one state into another. An **all-gather** puts shards together, so that everyone has the whole. An **all-reduce** adds partial arrays, so that everyone has the sum. A **reduce-scatter** adds them too, but each rank keeps only its shard of the sum. In an **all-to-all**, every rank has a separate piece for every other rank, and all pieces are delivered at once.

For $S$ bytes, a group of $N$ and a ring, an all-gather or a reduce-scatter costs each rank $\frac{N-1}NS$ sent bytes, and an all-reduce, which is one after the other, costs $2\frac{N-1}NS$. The time is this number divided by the bandwidth, plus a **latency** $\alpha$ per message (Chapters 41 and 98).

### The network on one device

Our network has two layers with a ReLU between them and no biases. The input $X$ has two rows with two numbers. The first matrix $A$ makes four numbers out of two, and the second matrix $B$ makes two out of four:

```math
X=\begin{pmatrix}1&2\cr3&-1\end{pmatrix},\quad
A=\begin{pmatrix}1&0&1&-1\cr0&1&1&1\end{pmatrix},\quad
B=\begin{pmatrix}1&0\cr0&1\cr1&1\cr2&-1\end{pmatrix}.
```

*Forward.* The product $XA$ has the rows (1, 2, 3, 1) and (3, −1, 2, −4). ReLU replaces the negative numbers by zero, which gives $Z$ with the rows (1, 2, 3, 1) and (3, 0, 2, 0). The output $Y=ZB$ has the rows (6, 4) and (5, 2).

*Loss.* The targets are (5, 6) and (4, 2). The loss is half the sum of the squared errors. The errors are (1, −2) and (1, 0), so the loss is 3. The matrix of errors is also the gradient $G$ of the loss with respect to $Y$.

*Backward.* The gradient with respect to $Z$ is $GB^\top$. Behind the ReLU only the places with a positive input survive. This gives $D$ with the rows (1, −2, −1, 4) and (1, 0, 1, 0). From it follow $\nabla A=X^\top D$, $\nabla B=Z^\top G$ and, for a layer that may lie before ours, $\nabla X=DA^\top$ with the rows (−4, 1) and (2, 1).

There are 16 weights. The two products of the forward pass cost 16 multiplications each. If two examples are two microbatches, their gradients are added.

### Cut the matrices

Two devices share each matrix. Device 0 gets the first two *columns* of $A$ and the first two *rows* of $B$. Device 1 gets the rest. Both know $X$.

Device 0 multiplies $X$ by its columns and gets the first two columns of $XA$, the rows (1, 2) and (3, −1). These numbers are final. Nothing is missing in them, so the ReLU can be applied at once. Then device 0 multiplies its two columns of $Z$ by its two rows of $B$. The result has the full shape of $Y$, with the rows (1, 2) and (3, 0). But it is only a part of the truth, because the third and fourth column of $Z$ are missing. Device 1 gets (5, 2) and (2, 2). The sum of the two is (6, 4) and (5, 2), the right $Y$. So one all-reduce with four numbers is necessary, and it comes at the end.

What would happen with the first cut in the other direction? If $A$ were divided by rows, each device could use only one column of $X$, and it would get a partial $XA$. For the first example device 0 has 1 · (1, 0, 1, −1), and device 1 has 2 · (0, 1, 1, 1). The sum is (1, 2, 3, 1), as it should be. But if each applies the ReLU first, device 0 replaces its −1 by 0, and the sum of the last places becomes 2 instead of 1. **A nonlinear function must not be applied to partial numbers.** One would need an additional all-reduce before it. This is why the first matrix is cut by columns and the second by rows.

*Backward.* Both devices know the complete $Y$ and thus the complete $G$. Device 0 calculates the gradients of its own weights without any help. For $\nabla X$ it can only calculate the part that flows through its own columns: (1, −2) and (1, 0). Device 1 has (−5, 3) and (1, 1). The sum is (−4, 1) and (2, 1). This is the second all-reduce.

### Cut between the layers

Now device 0 has all of $A$ and device 1 all of $B$. Device 0 calculates $Z$ and sends it, and device 1 calculates $Y$. In the backward pass device 1 sends the gradient of $Z$, and device 0 finishes. Such a group of layers is called a **stage**.

With both examples in one piece, device 1 waits while device 0 works, and the other way round. Half of the time is lost. So we send the examples one by one. Each is a **microbatch**, a piece of the batch that passes through the network on its own. Let every stage need one tick for the forward pass of a microbatch and one for its backward pass.

| Tick | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Device 0 | forward 1 | forward 2 | | backward 1 | | backward 2 |
| Device 1 | | forward 1 | backward 1 | forward 2 | backward 2 | |

The step takes six ticks. Each device works in four of them and waits in two. This waiting time at the beginning and at the end is the **bubble**. The two gradients that a device finds for its two microbatches are added, and then it updates its weights. Per example four numbers cross the border forward and four backward.

### Cut the sequence

Now regard the two rows of $X$ as two *tokens* of one sequence, and give each device one row. Both devices need all weights. Each calculates its own row of $Y$, and nothing has to be sent, because $A$ and $B$ treat every row alone. Only the gradients of the weights must be added at the end. For our network this is the same as data parallelism.

The difference comes with **attention**, where a token looks at the others. Let the second token look at both. Suppose that its scores are 0 for the first token and $\log3$ for itself, and that the values of the tokens are 10 and 18. The softmax turns the scores into the weights 1 and 3, and the output is (1 · 10 + 3 · 18) / 4 = 16. But the value 10 lies on device 0. One possibility is that device 0 sends its key and value to device 1. Then device 1 processes two pieces, one after the other. It must not average the two results, which would give 14. It must keep the *sum of the weights* of each piece, 1 and 3, and divide only at the end. The section on context parallelism is about this exchange.

### Cut by experts

Look again at the two halves of the first cut. Device 0 has two columns of $A$ and two rows of $B$. This is a small complete network, which maps two numbers to two numbers. The same holds for device 1. In tensor parallelism *every* row goes through *both* halves, and the results are added.

In a **mixture of experts** the two halves are two **experts**, and a small network called the **router** chooses one of them for each token (Chapter 20). Suppose that the first token chooses expert 1 and the second expert 0. The tokens lie on the devices 0 and 1, and each has chosen the expert on the other side. So the first row travels to device 1, is transformed into (5, 2) and travels back. The second goes to device 0, becomes (3, 0) and returns. Every token costs only half of the calculation. In return, a row must travel whenever its expert is elsewhere. And if both tokens choose expert 0, device 0 has twice the work while device 1 has none.

### The cuts side by side

![Four ways to cut the small network. The colours show which device holds which numbers.](../diagrams/parallel-four-cuts.svg)

The table counts for each device, for one step with both rows. "Multiplications" are those of the forward pass. "Sent" counts numbers, with an all-reduce counted as in a ring.

| Cut | Weights stored | Multiplications | Sent forward | Sent backward | Who waits? |
|---|---|---|---|---|---|
| One device | 16 | 32 | 0 | 0 | nobody |
| By examples (Chapter 41) | 16 | 16 | 0 | 16, once per step | nobody, if the exchange can be hidden |
| Matrices | 8 | 16 | 4 | 4 | both, in the middle of every pair of layers |
| Between layers | 8 | 16 | 8 or 0 | 0 or 8 | one third of the time here |
| By tokens | 16 | 16 | 0, plus keys and values in attention | 16, plus gradients of keys and values | the rank with the most pairs decides |
| By experts | 8 | 8 on average | 2 there, 2 back | the same | all wait for the busiest expert |

Three facts of this table return in the whole chapter. Cutting matrices or layers divides the *weights*. Cutting by examples or tokens divides the *activations*, but copies the weights. And the exchange of tensor parallelism lies in the middle of the calculation, where it is hard to hide.

```python
# The network on paper: one device, then the four ways to cut it.
import numpy as np

X = np.array([[1, 2], [3, -1]])
A = np.array([[1, 0, 1, -1], [0, 1, 1, 1]])
B = np.array([[1, 0], [0, 1], [1, 1], [2, -1]])
T = np.array([[5, 6], [4, 2]])

def relu(u):
    return np.maximum(u, 0)

def serial(X, T):
    U = X @ A
    Z = relu(U)
    G = Z @ B - T                      # gradient of the loss with respect to Y
    D = (G @ B.T) * (U > 0)            # gradient with respect to U
    return dict(Y=Z @ B, A=X.T @ D, B=Z.T @ G, X=D @ A.T)

one = serial(X, T)
print("one device: Y =", one["Y"].tolist(), " gradient of X =", one["X"].tolist())
print("  gradient of A =", one["A"].tolist(), "\n  gradient of B =", one["B"].tolist())

# Cut the matrices: device i has two columns of A and the matching two rows of B.
A_part, B_part = np.split(A, 2, axis=1), np.split(B, 2, axis=0)
U = [X @ a for a in A_part]
partial_Y = [relu(u) @ b for u, b in zip(U, B_part)]
Y = sum(partial_Y)                     # first all-reduce
G = Y - T
D = [(G @ b.T) * (u > 0) for u, b in zip(U, B_part)]
partial_X = [d @ a.T for d, a in zip(D, A_part)]
assert (Y == one["Y"]).all()
assert (sum(partial_X) == one["X"]).all()      # second all-reduce
assert (np.hstack([X.T @ d for d in D]) == one["A"]).all()
assert (np.vstack([relu(u).T @ G for u in U]) == one["B"]).all()
print("columns and rows: partial Y", [p.tolist() for p in partial_Y],
      "\n                  partial gradients of X", [p.tolist() for p in partial_X])

# Cut A by rows instead. ReLU before the sum gives something else.
pieces = [X[:, [i]] @ A[[i], :] for i in range(2)]
print("rows first: ReLU of the sum", relu(sum(pieces)).tolist(),
      " sum of the ReLUs", sum(relu(p) for p in pieces).tolist())

# Cut between the layers: one example is one microbatch, gradients add up.
grad = [serial(X[[i]], T[[i]]) for i in range(2)]
assert (grad[0]["A"] + grad[1]["A"] == one["A"]).all()
assert (grad[0]["B"] + grad[1]["B"] == one["B"]).all()

# Cut by experts: the two halves are now two experts, and a token visits only one.
choice = [1, 0]                        # expert of token 0 and of token 1
out = [relu(X[i] @ A_part[e]) @ B_part[e] for i, e in enumerate(choice)]
print("experts: outputs", [o.tolist() for o in out])
```

The program repeats the hand calculation with loops instead of devices. The assertions compare every gradient with that of one device.

### Practice

**Question (warm-up).** In the cut by columns and rows, which arrays are replicated, which are sharded, and which are partial?

*Answer.* $X$ is replicated. $A$, $XA$ and $Z$ are sharded by columns, $B$ by rows. The local products $Z_iB_i$ are partial until the all-reduce. After it, $Y$ is replicated. In the backward pass $G$ is replicated, $D$ is sharded, and the local gradients of $X$ are partial.

**Question (understanding).** Someone wants to save the all-reduce and applies the next ReLU directly to the partial outputs. For which of the four numbers of $Y$ would this go wrong here?

*Answer.* For none. The partial outputs are (1, 2), (3, 0), (5, 2) and (2, 2), and none is negative. So a test with these numbers finds no error, although the program is wrong. Tests need random numbers with both signs.

**Question (calculation).** The batch has 20 examples in 20 microbatches. How many ticks does the pipeline with two stages need, and what share of the time is lost?

*Answer.* Each device works 40 ticks. One tick is lost while the first forward pass reaches device 1, and one while the last backward pass reaches device 0. The step takes 42 ticks, and 2/42 = 4.8% is lost.

## Tensor parallelism

### Column- and row-parallel linear layers

Now the same idea with real sizes. A linear layer calculates $Y=XW$. The input $X$ has one row per token, so $n=bs$ rows for $b$ sequences of length $s$, and $h$ numbers per row. The matrix $W$ has $h$ rows and $h'$ columns. We cut $W$ into $t$ equal pieces. The important question is whether a device can finish some numbers of the result alone, or only contributes to a sum.

**Column parallel.** Cut $W=[W_1,\dots,W_t]$ by columns. Device $i$ has $W_i$ with $h'/t$ columns. It needs the complete $X$ and calculates $Y_i=XW_i$. These columns of $Y$ are final. The result is sharded, and no communication was needed.

*The backward pass* is different. Let $G_i$ be the gradient of the loss with respect to $Y_i$. If the input changes by $\delta X$, the slice $Y_i$ changes by $\delta X\thinspace W_i$. The loss changes by the sum of all products of a gradient and its change. Write this out for one slice and exchange the order of the sums:

```math
\sum_{a,j}(G_i)_{aj}\sum_k(\delta X)_{ak}(W_i)_{kj}
=\sum_{a,k}(\delta X)_{ak}\underbrace{\sum_j(G_i)_{aj}(W_i)_{kj}}_{(G_iW_i^\top)_{ak}} .
```

The factor that belongs to the change of $X_{ak}$ is the gradient with respect to $X_{ak}$. So slice $i$ contributes the matrix $G_iW_i^\top$, which has the full shape of $X$. All devices used the same $X$, so all contributions must be added: $\nabla X=\sum_iG_iW_i^\top$. This is an all-reduce. The gradient of the own weights, $X^\top G_i$, needs nothing from the others.

**Row parallel.** Cut $W$ by rows, and the input by columns, $X=[X_1,\dots,X_t]$, so that the pieces match. The rule for the product of blocks gives $Y=\sum_iX_iW_i$. Each device calculates a partial result of the full shape, and an all-reduce adds them. In the backward pass every device knows the complete gradient $\nabla Y$ and calculates $\nabla X_i=\nabla Y\thinspace W_i^\top$, which is exactly the piece that it needs. There is nothing to send.

So the two cuts are mirror images. One communicates only backward, the other only forward.

| Cut | Input | Output | Communication forward | Backward |
|---|---|---|---|---|
| Columns | replicated | sharded by columns | none | all-reduce of $\nabla X$ |
| Rows | sharded by columns | partial, then replicated | all-reduce of $Y$ | none |

There is a general rule behind this. *Where an array is copied to several users in the forward pass, its gradients are added in the backward pass, and where arrays are added forward, the gradient is copied backward.* The same rule holds inside one GPU, when a variable is used twice (Chapter 2).

**The pairing.** Megatron-LM ([Shoeybi et al., 2019](https://arxiv.org/abs/1909.08053)) puts the two cuts one behind the other. For the MLP $Y=\phi(XA)B$, the matrix $A$ is cut by columns and $B$ by rows. Device $i$ calculates $Z_i=\phi(XA_i)$. The function $\phi$ acts on each number alone, so $Z_i$ is really the $i$-th block of columns of $\phi(XA)$. This is just the piece that $B_i$ needs. Between the two matrices nothing is sent. The complete MLP costs one all-reduce forward, for $Y$, and one backward, for $\nabla X$.

If $A$ were cut by rows, a sum would be needed before $\phi$, since $\phi(u+v)$ is not $\phi(u)+\phi(v)$. We have seen it with the number that became 2 instead of 1. A normalization over the *width* between $A$ and $B$ would also break the scheme, because each device knows only a part of the width.

**A gated MLP** (SwiGLU) has two matrices in front, the gate and the up projection, whose results are multiplied number by number (Chapter 13). Both must be cut by columns *in the same way*, so that the partners of each product lie on the same device.

### Attention heads and grouped keys

Attention has the same form. The projections to queries, keys and values are cut by columns, and the output projection by rows. But the cut must respect the heads. With $a$ heads, each device gets the columns of $a/t$ complete heads. A head needs only its own queries, keys and values. So each device calculates the attention of its heads alone, with the usual fused kernel (Chapter 39). The large table of $s\times s$ scores is never sent. The output projection mixes the heads, and it is the place of the sum.

A Transformer layer consists of one attention and one MLP. So it needs **two all-reduces forward and two backward**, each with an array of $n\times h$ numbers.

**Grouped queries.** In many models several query heads share one head of keys and values (Chapter 16). Take 32 query heads and 8 key–value heads, so groups of four. With $t=8$ each device has 4 query heads and the one key–value head that they share. With $t=16$ a device has two query heads, and there is half a key–value head for it. The solution is a copy: two devices hold the same key–value head. Then these weights are replicated, and their gradients must be added over the two devices. Megatron Core handles this case in its own way: the code of December 2026 gathers and picks the heads so that every rank has one key–value head. In short, choose $t$ as a divisor of the number of key–value heads if you can.

### Tensor-parallel backward and replicated parameters

We collect all gradients of the MLP $Y=\phi(XA)B$. Let device $i$ calculate $U_i=XA_i$, $Z_i=\phi(U_i)$ and the partial output $Z_iB_i$. Let $G$ be the gradient of the loss with respect to the complete $Y$. Then

```math
\nabla B_i=Z_i^\top G,\qquad
D_i=(GB_i^\top)\odot\phi'(U_i),\qquad
\nabla A_i=X^\top D_i,\qquad
\nabla X=\sum_iD_iA_i^\top .
```

The sign $\odot$ is the product number by number. Read the line from left to right, as the backward pass does. The first three results are local, and only the last contains a sum over the devices. In our small network $D_0$ had the rows (1, −2) and (1, 0).

A correct output says nothing about this last sum. If it is forgotten, the loss of the first step is right, and the layers below learn from a wrong gradient. The training still runs and is only worse. **So a test must compare gradients and not only outputs.**

**Biases.** The bias of a column-parallel layer is cut like the columns, and each device adds its part before $\phi$. The bias of a row-parallel layer must be added once, *after* the sum. If each device adds it to its partial result, the sum contains it $t$ times. The error disappears if the bias is zero, as it often is at the beginning, or if $t=1$. So a test needs nonzero biases and at least two devices.

**Replicated weights.** The scales of the normalization layers are small and are copied to all devices. Do their gradients need a sum? It depends on what each device has seen. If all devices process all tokens, all calculate the same complete gradient, and a sum would make it $t$ times too large. If each device processes only its share of the tokens, as in the next section, each has a different part, and the sum is necessary. The shape of the weight does not tell which case it is. The program below shows both.

**Random numbers.** Dropout needs a decision for each mask. On a replicated array all devices must draw the *same* mask, or the copies become different. On a sharded array each device must draw its own. Megatron keeps two states of the random-number generator for this purpose. For a test, first switch dropout off.

**The norm of the gradient** for clipping needs the squares of all weights exactly once: add the squares of the sharded weights over the group, and count a replicated weight only once (Chapter 41 does this for sharded states).

### Sequence parallelism

Look at what lies between the two all-reduces of a layer. The normalization, dropout and the residual addition work with the complete array of $n\times h$ numbers on each device. All $t$ devices do the same work and, worse, store the same activations.

[Korthikanti et al. (2022)](https://arxiv.org/abs/2205.05198) count them. Of the $34sbh$ bytes that a classical layer saves (Chapter 40), 24 belong to operations inside the parallel parts, and 10 to those between them. Tensor parallelism alone gives

```math
sbh\left(10+\frac{24}t+\frac{5as}{ht}\right).
```

For large $t$ the 10 remains. With $t=8$ it is 10 against 3.

The remedy uses a special property. Between the parallel parts every *token* is treated alone. So one can cut these parts along the tokens, and each device keeps $n/t$ of them. This is **sequence parallelism** in the sense of Megatron. The result is $sbh(34/t+5as/(ht))$, everything divided by $t$, as Chapter 40 promised.

How do the devices get from one cut to the other? At the end of the MLP each has a partial $Y$. Before, an all-reduce gave everyone the complete sum. Now each wants only its own tokens of the sum. This is a **reduce-scatter**. At the entry of the next parallel part all tokens are needed again, because a column cut needs a complete $X$. This is an **all-gather**.

An all-reduce in a ring is just a reduce-scatter followed by an all-gather. So the all-reduce was only torn into its two halves, and the cheap work of the normalization now lies between them, on $n/t$ tokens. The number of bytes in the forward pass is the same. In the backward pass the two exchange their roles: the gradient of a gather is a reduce-scatter, and the reverse.

One detail is often forgotten, and the earlier edition of this book forgot it too. The gradient $\nabla A_i=X^\top D_i$ needs the *complete* $X$. If each device kept it, the memory would not shrink by $t$. So one keeps only the own tokens and gathers $X$ a second time in the backward pass. The paper hides this gather behind the calculation of $\nabla X$, and Megatron Core does the same. But the bytes are sent. Per parallel part one now has a gather and a reduce-scatter forward, the same backward, and one additional gather: five halves instead of four. The traffic is **5/4 of that of plain tensor parallelism**.

The name is unlucky. This sequence parallelism is *not* a way to cut attention. In the attention part each device sees all tokens, but only some heads. Cutting the tokens also in attention is context parallelism. Many papers call that sequence parallelism too, so look at what is meant.

### Tensor parallelism with real processes

Now we write a complete modern block: RMS normalization, attention with four query heads and two key–value heads, and SwiGLU. First we need a tool that starts several processes, as in Chapter 41, and the communications with their backward passes.

The program defines four functions. `enter` copies forward and adds backward. `leave` adds forward and copies backward. These two make plain tensor parallelism. `gather` and `scatter` are the pair for sequence parallelism. Everything else is ordinary PyTorch. The first test is our small network.

```python
# Real processes on this machine with a time limit, and four communications whose
# backward passes are written out. The later programs use run_ranks and TOOLS.
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

TOOLS = '''
import json, math, os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.nn.functional as F
rank, world, folder = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
torch.set_num_threads(1)
dist.init_process_group("gloo", init_method="file://" + folder + "/meeting",
                        rank=rank, world_size=world, timeout=timedelta(seconds=30))
sent = {}                                    # numbers sent by this rank, per purpose

def count(name, numbers):
    sent[name] = sent.get(name, 0) + numbers

def all_reduce(x, name):
    y = x.clone()
    dist.all_reduce(y)
    count(name, 2 * (world - 1) * x.numel() // world)      # as in a ring
    return y

def all_gather(x, name):                                   # join the rows
    parts = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(parts, x.contiguous())
    count(name, (world - 1) * x.numel())
    return torch.cat(parts)

def reduce_scatter(x, name):                               # sum, keep my rows
    y = x.clone()
    dist.all_reduce(y)                                     # gloo: sum, then cut
    count(name, (world - 1) * x.numel() // world)
    return y.chunk(world)[rank].clone()

def pair(forward_rule, backward_rule):
    """A function with a given communication in each direction."""
    class Op(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return forward_rule(x)
        @staticmethod
        def backward(ctx, g):
            return backward_rule(g)
    return Op.apply

enter = pair(lambda x: x.clone(), lambda g: all_reduce(g, "backward"))
leave = pair(lambda x: all_reduce(x, "forward"), lambda g: g)
gather = pair(lambda x: all_gather(x, "forward"),
              lambda g: reduce_scatter(g, "backward"))
scatter = pair(lambda x: reduce_scatter(x, "forward"),
               lambda g: all_gather(g, "backward"))
'''

def run_ranks(body, world, limit=90, **settings):
    """Run the text `body` in `world` processes. Whoever needs longer is stopped."""
    environment = {"GLOO_SOCKET_IFNAME": "lo", **os.environ, **settings}
    end_of_program = "\ndist.barrier()\ndist.destroy_process_group()\n"
    with tempfile.TemporaryDirectory() as folder:
        program = Path(folder) / "program.py"
        program.write_text(TOOLS + textwrap.dedent(body) + end_of_program)
        jobs = []
        for rank in range(world):
            command = [sys.executable, str(program), str(rank), str(world), folder]
            jobs.append(subprocess.Popen(
                command, env=environment, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True))
        end = time.time() + limit
        outputs = []
        for job in jobs:
            try:
                out, _ = job.communicate(timeout=max(0.1, end - time.time()))
            except subprocess.TimeoutExpired:
                job.kill()
                out = job.communicate()[0] + "\nSTOPPED AFTER THE TIME LIMIT"
            # Drop the log lines of the library, but keep every error message.
            noise = re.compile(r"\[Gloo\]|\[rank\d+\]:\[")
            lines = [l for l in out.splitlines() if not noise.match(l)]
            outputs.append("\n".join(lines))
    return outputs, [job.returncode for job in jobs]

hello = '''
G = torch.tensor([[1., -2], [1, 0]])                       # gradient of Y, everywhere
A = torch.tensor([[1., 0, 1, -1], [0, 1, 1, 1]]).chunk(world, 1)[rank].requires_grad_()
B = torch.tensor([[1., 0], [0, 1], [1, 1], [2, -1]]).chunk(world)[rank]
X = torch.tensor([[1., 2], [3, -1]], requires_grad=True)
Y = leave(torch.relu(enter(X) @ A) @ B)
Y.backward(G)
print(f"rank {rank}: Y {Y.tolist()} gradient of X {X.grad.tolist()}",
      f"of my A {A.grad.tolist()} sent {sent}")
'''
outputs, codes = run_ranks(hello, 2)
print("\n".join(outputs), "\nexit codes", codes)
```

Both processes print the output (6, 4), (5, 2) and the gradient (−4, 1), (2, 1) that we found by hand, each has its half of the gradient of $A$, and each has sent four numbers in each direction.

```python
# One modern Transformer block: serial, tensor parallel (TP), and TP with sequence
# parallelism (SP). Four query heads, two key-value heads, SwiGLU, RMS norms.
block = '''
torch.set_default_dtype(torch.float64)
torch.manual_seed(42)
n, h, heads, kv, d, f = 8, 16, 4, 2, 4, 24        # tokens, width, heads, MLP width
full = {
    "norm1": torch.rand(h) + .5, "norm2": torch.rand(h) + .5,
    "Q": torch.randn(h, heads * d), "K": torch.randn(h, kv * d),
    "V": torch.randn(h, kv * d), "O": torch.randn(heads * d, h),
    "gate": torch.randn(h, f), "up": torch.randn(h, f), "down": torch.randn(f, h)}
full = {k: w / 4 if w.dim() == 2 else w for k, w in full.items()}
x0, G = torch.randn(n, h), torch.randn(n, h)
identity = lambda x: x

def rms_norm(x, scale):
    return x * scale / x.pow(2).mean(-1, keepdim=True).sqrt()

def attention(x, w, heads, kv):
    q = (x @ w["Q"]).view(n, heads, d).transpose(0, 1)
    k = (x @ w["K"]).view(n, kv, d).transpose(0, 1)
    v = (x @ w["V"]).view(n, kv, d).transpose(0, 1)
    k, v = (z.repeat_interleave(heads // kv, 0) for z in (k, v))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return o.transpose(0, 1).reshape(n, heads * d) @ w["O"]

def mlp(x, w):
    return (F.silu(x @ w["gate"]) * (x @ w["up"])) @ w["down"]

def transformer_block(x, w, t, before, after):
    x = x + after(attention(before(rms_norm(x, w["norm1"])), w, heads // t, kv // t))
    return x + after(mlp(before(rms_norm(x, w["norm2"])), w))

def cut(name, w):                                 # columns, rows, or a full copy
    if name in ("O", "down"):
        return w.chunk(world, 0)[rank]
    return w if name.startswith("norm") else w.chunk(world, 1)[rank]

def run(t, before, after, by_tokens):
    w = {k: (cut(k, v) if t > 1 else v).clone().requires_grad_()
         for k, v in full.items()}
    mine = (lambda z: z.chunk(world)[rank]) if by_tokens else identity
    x = mine(x0).clone().requires_grad_()
    y = transformer_block(x, w, t, before, after)
    (y * mine(G)).sum().backward()
    return y.detach(), x.grad, {k: v.grad for k, v in w.items()}

y1, gx1, gw1 = run(1, identity, identity, False)
report = {}
for name, before, after, by_tokens in (("TP", enter, leave, False),
                                       ("TP+SP", gather, scatter, True)):
    sent.clear()
    y, gx, gw = run(world, before, after, by_tokens)
    mine = (lambda z: z.chunk(world)[rank]) if by_tokens else identity
    error = lambda a, b: (a - b).abs().max().item()
    before_sum = max(error(gw[k], gw1[k]) for k in ("norm1", "norm2"))
    if by_tokens:                                 # each rank saw only its tokens
        for k in ("norm1", "norm2"):
            dist.all_reduce(gw[k])
    errors = [error(y, mine(y1)), error(gx, mine(gx1))]
    errors.append(max(error(gw[k], cut(k, gw1[k])) for k in full))
    report[name] = (errors, before_sum, dict(sent))
if rank == 0:
    for name, (errors, before_sum, s) in report.items():
        print(name, "errors of output, input gradient, weight gradients:",
              " ".join(f"{e:.0e}" for e in errors))
        print("  norm gradients before their own sum: off by", f"{before_sum:.2g}")
        print("  sent by rank 0, in units of n h:",
              {k: v / (n * h) for k, v in s.items()})
'''
outputs, codes = run_ranks(block, 2)
print(outputs[0], "\nexit codes", codes)
```

| | Plain | With sequence parallelism |
|---|---|---|
| Largest error of output and all gradients, FP64 | about 4e-15 | about 4e-15 |
| Gradient of the norm scales before a sum over the ranks | already right | wrong by up to 5.2, right after the sum |
| Sent forward, in units of $nh$ | 2.0 | 2.0 |
| Sent backward | 2.0 | 2.0 |

With $t=2$ an all-reduce sends $2\cdot\frac12nh$ numbers, and a layer has two forward and two backward. This is what the counter shows. Our program keeps the gathered input. So it saves no memory at this place, and it needs no fifth exchange. A real implementation would add it.

Look at the line about the norms. In the plain version a sum over the ranks would be an error, and in the other version its absence is the error.

### Cost and placement

How long does the communication take, compared with the calculation? We count one layer and one microbatch with $n=sb$ tokens. For the classical layer, attention has $4h^2$ weights and the MLP $8h^2$. Each weight costs two operations per token forward and four backward, so together $6\cdot12\thinspace nh^2=72nh^2$ operations. Divided by $t$ and by the speed $F$ of a device this is the time for calculating. We leave out the scores of the attention.

There are four all-reduces of $nh$ numbers with two bytes. In a ring each sends $2\frac{t-1}t$ of its buffer:

```math
4\times2\thinspace\frac{t-1}t\times2nh=16\thinspace\frac{t-1}t\thinspace nh\ \text{bytes}.
```

Divide by the bandwidth $\mathrm{BW}$, and then by the time for calculating:

```math
R_{\mathrm{TP}}=\frac{16(t-1)nh/(t\thinspace\mathrm{BW})}{72nh^2/(tF)}
=\frac{2(t-1)F}{9h\thinspace\mathrm{BW}} .
```

Three things are interesting. The number of tokens has cancelled, so a larger microbatch does not help. The width $h$ stands below, so wide models suffer less. And the ratio grows with $t-1$: with more devices each has less to calculate, but nearly the same number of bytes to send.

*Numbers.* Take $h=8192$, $t=8$ and a real speed of 300 TFLOP/s. Over NVLink with 450 GB/s in one direction the ratio is 0.127, so the exchange adds 13% to the time. Over a network card with 50 GB/s it is 1.139. Then the devices would talk longer than they calculate. This is the reason for the rule that **tensor parallelism stays inside a fast domain**. This was a server with 8 GPUs for a long time. NVIDIA's NVL72 connects 72 GPUs with NVLink. Its [data page](https://www.nvidia.com/en-us/data-center/nvlink/) gives 1,800 GB/s per GPU for this generation and 3,000 GB/s for the next one, Rubin, both directions added, so 900 and 1,500 GB/s for sending. With sequence parallelism and the second gather, multiply the ratio by 5/4.

### A consistent communication-to-compute budget

Such ratios are often wrong by a factor, because the two sides count different things. We counted the complete step on both sides: four all-reduces and $72nh^2$ operations. If you count only the forward pass, there are two all-reduces and $24nh^2$ operations. That is half of the communication and a third of the calculation, so the ratio is 1.5 times as large. Both are right for what they describe. It is wrong to put the traffic of the whole step over the operations of the forward pass. This gives a factor of three too much.

What does the formula leave out? The latency of each collective, which dominates when a model generates single tokens. The attention scores, which make long sequences look better, because they add work without traffic. And the *efficiency* of small matrices: with $t=8$ each product has an eighth of its former size, and $F$ may fall. A larger $t$ can therefore save memory and still make the step slower. Before you believe a plan, measure the products and the messages in their final sizes.

**Memory.** The weights of a layer, their gradients and the optimizer states are divided by $t$. With sequence parallelism the activations are too. If FSDP is used in the data dimension, the largest unit that is gathered shrinks by $t$ as well.

### Vocabulary-parallel embeddings and loss

A vocabulary of 128,000 tokens with the width 8,192 needs a table with more than a billion numbers. It is cut by rows, so each device owns a range of tokens. **For the input,** the owner of a token looks up its row, and all others give zeros. The sum over the devices is the result of the complete table. With sequence parallelism a reduce-scatter adds and distributes the positions in one step.

**The output layer** multiplies each hidden vector with all rows of a table and gives one number per token of the vocabulary, the **logit** $z_v$. The table is cut by the vocabulary. So device $i$ gets the logits of its range $I_i$. The loss of a position with the target $y$ is

```math
L=\log\sum_ve^{z_v}-z_y .
```

One could gather all logits. For one sequence of 8,192 tokens these are 8,192 · 128,000 numbers, in FP32 4.2 GB. We want to avoid this. The sum can be calculated in parts, and only the parts must be added.

There is a numerical problem. For logits such as 1,000 the exponential function overflows. The usual remedy is to subtract the largest logit $m$ first. For this the devices exchange their local maxima, one number per position. Then each device calculates two numbers:

```math
s_i=\sum_{v\in I_i}e^{z_v-m},\qquad
u_i=\begin{cases}z_y-m,&y\in I_i,\cr0,&\text{otherwise.}\end{cases}
```

The first is its part of the sum. The second is the shifted logit of the target, which only its owner knows. Both are added over the devices, in one message if they are packed together. With $s=\sum_is_i$ and $u=\sum_iu_i$ the probability of the target is $e^{u+m}/(e^ms)=e^u/s$, because the factor $e^m$ stands above and below. So $L=\log s-u$. Instead of 128,000 numbers per position, three are sent.

*Stay in shifted numbers.* One could also calculate $m+\log s$ first and subtract $z_y$ afterwards. Take two equal logits of $10^{20}$. The loss is $\log2$. But $10^{20}+\log2$ is rounded to $10^{20}$, and the difference is 0. The shifted form gives $\log2-0$ exactly.

*By hand.* Device A has the logits $0,\log2$ and device B has $\log3,\log4$. The target is the first entry of B. Then $m=\log4$, the partial sums are (1 + 2)/4 = 3/4 and (3 + 4)/4 = 7/4, and $u=\log(3/4)$. The sum is 5/2, and the loss is $\log(5/2)-\log(3/4)=\log(10/3)$. This is right: the four weights are 1, 2, 3 and 4, and the target has the probability 3/10.

### Vocabulary-parallel loss and its gradient

For the backward pass we differentiate $L$ with respect to one logit. The derivative of the logarithm is one over the sum, the inner derivative is $e^{z_v}$, and $z_y$ contributes −1 only for $v=y$. After the shift, for $v$ in the range of the device,

```math
\frac{\partial L}{\partial z_v}=\frac{e^{z_v-m}}s-\mathbf 1[v=y].
```

The sign $\mathbf 1[\cdot]$ is 1 if the statement is true and 0 otherwise. Each device knows $s$ from the forward pass and can calculate its gradients alone. In our example they are (0.1, 0.2) on A and (−0.7, 0.4) on B. Their sum is zero, as it must be, because the probabilities add up to one. The maximum $m$ is only an aid for the numerics. The loss does not depend on it, so no gradient must flow through it. In PyTorch one uses `detach`.

The loss is cheap now, but the output layer itself is an ordinary column-parallel layer. Its input is replicated or gathered, so its backward pass needs a sum.

**Label smoothing** replaces the target by a mixture: the weight $1-\epsilon$ for the right token and $\epsilon/V$ for each of the $V$ tokens. Now the loss also contains the mean of *all* log-probabilities, and this mean needs a further sum over the devices. If each device takes the mean over its own range, another function is minimized. This trap is real. In the [function of Megatron Core](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/ops/loss/cross_entropy.py), as we read it on 26 December 2026, the smoothing uses the size of the local range and the mean over it, without a sum over the group. For one rank this is correct. For several ranks, by our reading, it is not the smoothing over the vocabulary. We did not run this code. Its default is no smoothing.

### Keep padding outside a vocabulary reduction

The vocabulary often has an unpleasant size, such as 50,257. One fills it up to a multiple of $t$ and of a good size for the hardware. The last device then has columns that belong to no token. Such a column gets a logit too, whatever its weights produce. Even a zero is not harmless, since $e^0=1$ enters the sum. With the value 50 it would dominate everything. If the loss of the original vocabulary is wanted, leave the filled columns out of the maximum and of the sum. Then their gradient is zero.

The function of Megatron Core has no argument for the real width. The filled entries take part there as words that are never the target, and the training pushes them down. This is a possible model, with a slightly larger vocabulary. But the loss differs a little from the unpadded one, and it depends on the padding. Remember this when you compare two layouts.

A second kind of padding are *positions* without a label, such as filled ends of short texts. Such a row contributes nothing to the loss and nothing to the number by which the loss is divided. If the batch consists of the row from above and a row without a label, the mean loss is $\log(10/3)$ and not half of it. If no row has a label, there is no mean, and one must decide what to do before dividing.

The program has two shards of the vocabulary. The second one contains filled columns with the value 80, and the second row has no label.

```python
import torch

dense = torch.arange(1., 5., dtype=torch.float64).log().repeat(2, 1)
left = dense[:, :2].clone().requires_grad_()
right = torch.cat((dense[:, 2:], torch.full((2, 2), 80., dtype=dense.dtype)), dim=1)
right.requires_grad_()
targets = torch.tensor([2, -100])
rows = targets != -100
shards = [(0, left, 2), (2, right, 2)]  # global start, values, number of real columns
active = [logits[rows, :width] for _, logits, width in shards]
shift = torch.stack([x.amax(1) for x in active]).amax(0).detach()
normalizer = sum((x - shift[:, None]).exp().sum(1) for x in active)
target_logit = torch.zeros_like(shift)
owners = torch.zeros_like(targets[rows])
for (start, _, width), values in zip(shards, active):
    local = targets[rows] - start
    owns_target = (local >= 0) & (local < width)
    owners += owns_target
    picked = values.gather(1, local.clamp(0, width - 1)[:, None]).squeeze(1)
    target_logit += torch.where(owns_target, picked, 0)
assert (owners == 1).all()
loss = (shift + normalizer.log() - target_logit).mean()
reference = dense.clone().requires_grad_()
expected = torch.nn.functional.cross_entropy(reference, targets)
torch.testing.assert_close(loss, expected)
left_grad, right_grad = torch.autograd.grad(loss, (left, right))
expected_grad, = torch.autograd.grad(expected, reference)
torch.testing.assert_close(torch.cat((left_grad, right_grad[:, :2]), dim=1), expected_grad)
assert torch.count_nonzero(right_grad[:, 2:]) == 0
assert torch.count_nonzero(expected_grad[1]) == 0
```

The program prints nothing. Its assertions say that loss and gradients agree with the ordinary function on four classes, that the filled columns get the gradient zero, and that the row without a label does too.

### Overlapping tensor-parallel communication with computation

Data parallelism can exchange gradients in the background, because nobody needs them soon. In tensor parallelism the next product waits for the exchange. Can one hide it nevertheless? One can, if the product is cut into pieces.

With sequence parallelism, device $i$ has its own share $X_i$ of the tokens and needs all shares, because it must calculate $XW_i$. But it can begin with $X_iW_i$ at once. Meanwhile it sends $X_i$ to its neighbour in a ring and receives another share. When this has arrived, it calculates the next piece, and so on. After $t$ pieces it has all rows of $XW_i$. At the other end, the reduce-scatter after the second matrix can be cut in the same way.

How long does this take? Let the complete product take $T_{\mathrm{comp}}$ and the complete gather $T_{\mathrm{comm}}$. If the pieces arrive fast enough, the device calculates without a break, and the time is $T_{\mathrm{comp}}$. If they arrive slowly, the last share comes at $T_{\mathrm{comm}}$, and then one piece of the product remains. So the time is

```math
\max\left(T_{\mathrm{comp}},\ T_{\mathrm{comm}}+\frac{T_{\mathrm{comp}}}t\right)
```

instead of the sum of both. A share is never late in the middle, if it is not late at the end, because the shares come at equal distances. The laboratory plays the steps for $t=8$. At a ratio of 0.13 or 0.5 the exchange costs nothing. At 1.14 the time is 1.265 instead of 2.14. Ratios up to $1-1/t$ are hidden completely.

The price is that a large product becomes $t$ small ones, and a small one uses the hardware less well. The copies also need the memory and sometimes the processors of the GPU. The authors of a study of communication libraries ([He et al., 2026, preprint](https://arxiv.org/abs/2611.18075)) report that usual communication kernels slowed simultaneous matrix products by 33% in the median, and that copies without such kernels reduced this to 4%. So "hidden" does not mean "free".

The method is part of the XLA compiler, of the Transformer Engine that Megatron uses (`tp_comm_overlap`, which demands sequence parallelism), and of other frameworks. **Domino** ([Wang et al., 2024](https://arxiv.org/abs/2409.15241)) goes another way. It cuts the *batch* into independent halves. While the first half communicates, the second calculates.

### Two-dimensional tensor parallelism

Megatron cuts only the weights. The number of bytes per device does not fall when $t$ grows, since each needs the complete $X$. Can one cut both, the weights and the activations?

Put the $t=q^2$ devices into a square with $q$ rows and $q$ columns. Cut $X$ and $W$ into $q\times q$ blocks each, one block of each per device. The block of the result in row $i$ and column $j$ is $\sum_kX_{ik}W_{kj}$. The algorithm **SUMMA** calculates this sum in $q$ steps. In step $k$, the owners of the blocks $X_{ik}$ send them along the rows of the square, and the owners of $W_{kj}$ send them along the columns. Then each device multiplies the two blocks that it has just received and adds the product to its result.

*Count.* A block of $X$ has $nh/t$ numbers. A device receives $q-1$ blocks of $X$ and $q-1$ blocks of $W$:

```math
(q-1)\thinspace\frac{nh+hh'}{q^2}\ \text{numbers per product.}
```

This falls roughly like $1/q$. But now the *weights* travel too, which they did not do before.

When is it worth it? Compare the MLP with $h'=4h$, forward pass only. The two products together need $(q-1)(5nh+8h^2)/q^2$ numbers. Megatron needs one all-reduce, $2(q^2-1)nh/q^2$. Divide both by $(q-1)/q^2$. They are equal if $5nh+8h^2=2(q+1)nh$, so for

```math
q=\frac32+\frac{4h}n .
```

With as many tokens as the width, $n=h$, the square needs a side of 5.5, or about 30 devices. With $n=16h$ tokens per microbatch, a side of 1.75 is enough, and two dimensions win already with four devices. The laboratory runs SUMMA on a square of 4 × 4, compares the product and counts exactly the predicted 672 numbers per device. For $n=h=8192$ it gives 218 against 101 million numbers with 4 devices, 164 against 126 with 16, and 95 against 132 with 64.

So the common statement "two dimensions pay only for very many devices" holds for short microbatches. It is an argument about bytes only. The square needs more and smaller messages, all layers must fit the scheme, and the libraries are made for one dimension. This is why the simple form is still the usual one inside a server. The idea was worked out for Transformers in Optimus ([Xu et al., 2021](https://arxiv.org/abs/2104.05343)), with an additional dimension in Tesseract ([Wang et al., 2021](https://arxiv.org/abs/2105.14500)) and in three dimensions by [Bian et al. (2021)](https://arxiv.org/abs/2105.14450). With domains of 72 GPUs the question becomes interesting again.

### Two inputs, two gathers: a common view

A matrix product has two inputs, activations and weights. Each can be cut, and each can be gathered just before it is used. In November 2026 a group at NVIDIA described the known methods in this way and called the frame **generalized tensor parallelism** ([Fan et al., 2026, preprint](https://arxiv.org/abs/2611.32057)). Let the weights be cut into $t$ pieces and the tokens into $c$.

| Method | Weights cut | Tokens cut | Gathered before the product |
|---|---|---|---|
| Data parallelism | no | yes | nothing |
| Tensor parallelism | yes | no | nothing, activations are replicated |
| with sequence parallelism | yes | no | activations |
| ZeRO-3, FSDP | no | yes | weights |
| Both | yes | yes | both |

The view explains an old question. Should one gather activations or weights? Activations of $s$ tokens per device and weights of $h\times h'$ numbers have different sizes. With many tokens per device the weights are the smaller thing, so FSDP wins. With few tokens the activations are smaller, and tensor parallelism wins. The authors derive from a model of bytes that the best degree is $\sqrt{1.2\cdot(h'/s)\cdot(B_t/B_c)}$, where $s$ is the number of tokens per device and $B_t$, $B_c$ are the bandwidths of the two groups. For $h'=32{,}768$, $s=1024$ and equal bandwidths this is 6.2, for $s=32{,}768$ it is 1.1.

There is a second difference. The gather of weights does not depend on the calculation before it. It can start early and be hidden. The gather of activations cannot. For this reason the group prefers to shard the weights within the fast domain and to avoid pipelines where possible. They report 1.27 to 1.31 times the speed of a tuned layout with pipelines on a proxy of a large mixture of experts, and 98% weak scaling from 4,096 to 12,288 GPUs. These are results of the vendor of the hardware and the library, in a preprint. We have not checked them. The authors themselves say that a pipeline helps when the batch is large enough and the gathers cannot be hidden.

### Tensor parallelism in inference

When a model writes an answer, each step processes one new token per conversation. The time goes into reading the weights from memory (Chapter 44). With tensor parallelism each of $t$ devices reads only its part, so the time per token falls nearly by $t$. This is something that no pipeline can do.

The exchange has another character than in training. For 32 conversations and $h=8192$ an all-reduce has 0.5 MB. At 450 GB/s this takes about a microsecond per half. The latency of a collective is larger than that. With 80 layers there are 160 all-reduces per token, and at 5 microseconds each they add 0.8 ms to every token. So in inference the latency $\alpha$ decides, not the bandwidth.

The cache of keys and values is divided with the heads. If the goal is not a short answer time but many answers per hour, several small groups are often better than one large group, because they lose less time with exchanges.

### Practice

**Question (warm-up).** A layer has an 8,192 × 32,768 matrix. What does each of eight devices hold if the layer is column-parallel, and what if it is row-parallel?

*Answer.* Column-parallel: 8,192 rows and 4,096 columns. Row-parallel: 1,024 rows and 32,768 columns. Both are an eighth, about 33.6 million numbers.

**Question (calculation).** Use the ratio $R_{\mathrm{TP}}$ for a small model with $h=4096$, $t=8$, 400 TFLOP/s and 450 GB/s. What changes with $t=2$?

*Answer.* 2 · 7 · 400e12 / (9 · 4096 · 450e9) = 0.34. With $t=2$ the factor $t-1$ is 1 instead of 7, so the ratio is 0.048. For narrow models a high degree is expensive even inside a server.

**Question (debugging).** After switching sequence parallelism on, the loss of the first step is identical, but the training becomes worse. Only the scales of the norms develop differently. What is missing?

*Answer.* The sum of their gradients over the tensor group. Each rank has now seen only its share of the tokens. The first loss cannot show this, because it uses the weights before the first update.

## Pipeline parallelism

### Stages, microbatches, and the bubble

Pipeline parallelism cuts the model between its layers. The $L$ layers are divided into $p$ consecutive groups, the **stages**, and each device has one. Stage $k$ receives the activations of stage $k-1$, calculates its layers and sends the result on. In the backward pass the gradients come back the same way. We number the stages from 0.

With one large batch only one stage works at a time. This is like a car factory in which the second worker waits until the first has finished all cars of the day. **GPipe** ([Huang et al., 2019](https://arxiv.org/abs/1811.06965)) therefore cuts the batch into $m$ microbatches. While stage 1 works on the first, stage 0 already begins the second. When all forward passes are done, the backward passes follow, and then one common update. The waiting for all microbatches before the update is called a **flush**. All microbatches use the same weights, so the result is the same as without a pipeline.

*How long does it take?* Let each stage need the time $t_f$ for the forward pass of one microbatch and $t_b$ for the backward pass. We ignore the messages. The first microbatch leaves the last stage after $p\thinspace t_f$. Then one more comes out in each $t_f$, so the last leaves after $(p+m-1)\thinspace t_f$. The backward passes run through the same line in the opposite direction and need $(p+m-1)\thinspace t_b$. Each stage has really worked $m(t_f+t_b)$. So the useful share is $m/(m+p-1)$, and the rest is the bubble:

```math
\text{idle share}=\frac{p-1}{m+p-1},\qquad\text{or relative to the useful work}\quad\frac{p-1}m .
```

Two definitions are in use. The first divides the lost time by the total time, the second by the useful time. For $p=8$ and $m=32$ they are 7/39 = 18% and 7/32 = 22%. Say which one you mean.

*Example with times.* A pipeline has four stages, with 2 ms forward and 4 ms backward, and three microbatches. The first forward pass is complete after 4 · 2 = 8 ms, the others after 10 and 12. The backward passes take (3 + 4 − 1) · 4 = 24 ms more. The step needs 36 ms, and each stage has worked 3 · (2 + 4) = 18 ms, one half.

To make the bubble small, one needs many more microbatches than stages. But all microbatches of a step together are the batch. It is limited by what is good for the training, and it is shared with the data-parallel copies. This is the central conflict of pipelines.

**1F1B.** In GPipe the first stage must keep the activations of all $m$ microbatches until the first backward pass arrives. More microbatches mean more memory. (The original GPipe softens this by recomputing activations, as in Chapter 40.) The schedule **one forward, one backward** starts each backward pass as early as possible. Stage $k$ first does $p-1-k$ forward passes. Then it alternates: one forward, one backward. As soon as a microbatch has finished its backward pass, its activations are freed.

Why this number $p-1-k$? Microbatch 1 needs $p-1-k$ further forward passes until it has reached the last stage. In the meantime stage $k$ can do just as many forward passes for the following microbatches. Then the last stage turns around, and the gradient travels back. In this time stage $k$ waits. It could do more forward passes now, but this would not shorten the step, because the last stage sets the pace, and it would only fill the memory. So together with microbatch 1 at most $p-k$ microbatches wait in stage $k$. The first stage has the most, $p$ of them, however large $m$ is.

*The time is the same as for GPipe.* The last stage begins after $(p-1)\thinspace t_f$. From then on it is never idle and works $m(t_f+t_b)$. After that the last gradient travels back over $p-1$ stages, $(p-1)\thinspace t_b$. The sum is $(m+p-1)(t_f+t_b)$, as before. So 1F1B saves memory, and it does *not* make the bubble smaller. This is a favourite question in interviews.

```python
# Timetables of three schedules. F = forward, B = gradient for the stage below,
# W = gradient of the own weights. GPipe and 1F1B do both in one job, D.
def orders(p, m, kind, lead=1, extra=0):
    """The list of jobs of every stage, in the order in which it does them."""
    lists = []
    for d in range(p):
        if kind == "GPipe":
            lists.append([("F", i) for i in range(m)] + [("D", i) for i in range(m)])
            continue
        ahead = min(lead * (p - 1 - d) + extra, m)   # forwards before the first B
        jobs, next_f, next_w = [("F", i) for i in range(ahead)], ahead, 0
        for i in range(m):
            if next_f < m:
                jobs.append(("F", next_f))
                next_f += 1
            jobs.append(("B" if kind == "ZB-H1" else "D", i))
            if kind == "ZB-H1" and i >= d:           # stage d postpones W by d
                jobs.append(("W", next_w))
                next_w += 1
        if kind == "ZB-H1":
            jobs += [("W", i) for i in range(next_w, m)]
        lists.append(jobs)
    return lists

def play(lists, duration):
    """Start each job when its stage is free and its input has arrived."""
    p, end, free = len(lists), {}, [0.0] * len(lists)
    position, spans = [0] * p, [[] for _ in range(p)]
    moved = True
    while moved:
        moved = False
        for d in range(p):
            while position[d] < len(lists[d]):
                kind, i = lists[d][position[d]]
                if kind == "F":
                    needs = ("F", d - 1, i) if d > 0 else None
                elif kind in "BD":
                    needs = ("B", d + 1, i) if d < p - 1 else ("F", d, i)
                else:
                    needs = ("B", d, i)
                if needs is not None and needs not in end:
                    break
                start = max(free[d], end.get(needs, 0.0))
                free[d] = start + duration(kind, d, i)
                end["B" if kind == "D" else kind, d, i] = free[d]
                spans[d].append((kind, i, start, free[d]))
                position[d] += 1
                moved = True
    assert all(position[d] == len(lists[d]) for d in range(p)), "deadlock"
    return spans, max(free)

def most_waiting(spans):
    """Largest number of microbatches between the start of F and the end of B."""
    result = []
    for jobs in spans:
        events = [(s, 1) for k, _, s, _ in jobs if k == "F"]
        events += [(e, -1) for k, _, _, e in jobs if k in "BD"]
        level = peak = 0
        for _, change in sorted(events):
            level += change
            peak = max(peak, level)
        result.append(peak)
    return result

p, m = 4, 6
unit = lambda kind, d, i: 2.0 if kind == "D" else 1.0
for kind in ("GPipe", "1F1B", "ZB-H1"):
    spans, total = play(orders(p, m, kind), unit)
    print(f"{kind}: {total:.0f} ticks, idle {1 - 3 * m / total:.1%},",
          "waiting microbatches per stage:", most_waiting(spans))
    for d, jobs in enumerate(spans):
        row = [" ."] * int(total)
        for k, i, start, stop in jobs:
            for tick in range(int(start), int(stop)):
                row[tick] = k.lower() + str(i + 1)
        print(f"  stage {d}  " + " ".join(row))
```

![The three schedules of the program with four stages and six microbatches. The numbers are those of the microbatches.](../diagrams/pipeline-timetables.svg)

The program first writes the list of jobs for each stage and then plays them. A job starts when its stage is free and its input has arrived. Here a forward pass takes one tick and a backward pass two. We come to the third schedule below.

| Schedule | Ticks | Idle | Most waiting microbatches in the stages 0 to 3 |
|---|---|---|---|
| GPipe | 27 | 33.3% | 6, 6, 6, 6 |
| 1F1B | 27 | 33.3% | 4, 3, 2, 1 |
| ZB-H1 | 21 | 14.3% | 4, 3, 2, 1 |

**Interleaved stages.** Give each device $v$ smaller groups of layers instead of one, for example layers 1 to 5 and 41 to 45. A microbatch passes every device $v$ times, and each visit takes only $1/v$ of the time. The beginning, in which the later devices wait, becomes shorter by this factor. The bubble relative to the useful work falls to

```math
\frac{p-1}{vm},\qquad\text{and as a share of the total time to}\quad\frac{p-1}{vm+p-1} .
```

The price is $v$ times as many messages, and a schedule in which a stage must sometimes wait for its own second group. The original schedule wants $m$ to be a multiple of $p$ ([Narayanan et al., 2021](https://arxiv.org/abs/2104.04473)). Llama 3 changed it so that any number of microbatches works. The first stage also stores a little more. Korthikanti et al. give the activations of $L(1+\frac{p-1}{pv})$ layers instead of $L$.

### Zero-bubble pipelines and their memory

The backward pass of a linear layer consists of two products. One is the gradient of the input, $\nabla X=\nabla Y\thinspace W^\top$. The stage before waits for it. The other is the gradient of the weights, $\nabla W=X^\top\nabla Y$. Nobody needs it before the update at the end. In the usual schedules both are calculated together, so the stage before waits also for a result that it does not need.

[Qi et al. (2023)](https://arxiv.org/abs/2401.10241) separate them. Let $T_F$ be the time for the forward pass, $T_B$ for the gradient of the input and $T_W$ for the gradients of the weights, for one microbatch and stage. The job $B$ is urgent, and $W$ can fill holes.

Their schedule **ZB-H1** keeps the order of $F$ and $B$ from 1F1B, but stage $k$ postpones each of its $W$ jobs by $k$ microbatches. The last stage postpones the most. Look at the third timetable. At its end all stages finish together: while the last gradient travels upward, the later stages do their saved $W$ jobs.

*Calculate the time.* The last stage starts after $(p-1)T_F$. Until the end of its last $B$ it does all $m$ forward jobs, all $m$ jobs $B$, but only $m-p$ of the jobs $W$, since $p-1$ are postponed and the last one comes after the last $B$. Then the gradient needs $(p-1)T_B$ to reach stage 0, which finishes with one $W$. Add everything up:

```math
(p-1)T_F+m(T_F+T_B)+(m-p)T_W+(p-1)T_B+T_W
=m(T_F+T_B+T_W)+(p-1)(T_F+T_B-T_W).
```

The first term is the useful work, and the second is the bubble. In 1F1B it is $(p-1)(T_F+T_B+T_W)$. If the three times are equal, only a third remains. This assumes $m\ge p$ and that no stage in the middle waits, which the simulation confirms. In our timetable the bubble is 3 ticks instead of 9.

*The memory does not grow.* After $B$, a microbatch keeps only what $W$ needs, the inputs of the linear layers and the gradients of their outputs. This is less than before. Stage $k$ has $p-k$ microbatches in the full state and $k$ in the small one, never more than the $p$ full ones of the first stage.

The schedule **ZB-H2** starts with more forward jobs. Its bubble is $(p-1)(T_F+T_B-2T_W)$, which is zero for equal times. In return the first stage holds $2p-1$ microbatches. In a Transformer the times are not equal. The paper finds $T_W< T_F< T_B$ and $T_B+T_W=2T_F$, and it searches a schedule by program for measured times. Its automatic schedule with twice the memory had bubbles below 1% in most of its settings, where 1F1B had 11 to 26%. The authors report up to 23% more speed than 1F1B with similar memory and 31% with more memory. A later paper by the group ([Qi et al., 2024](https://arxiv.org/abs/2405.15362)) builds schedules from a repeated block and reports half of the activation memory of 1F1B without loss of efficiency.

A last obstacle is the update. Clipping the gradient needs its norm over *all* stages, so all must wait for each other once per step, and a new bubble appears. The authors update first and check afterwards. In the rare case that the norm was too large, they take the step back and repeat it.

**DualPipe** in DeepSeek-V3 ([report, Section 3.2](https://arxiv.org/abs/2412.19437)) has another goal. This model sends its tokens to experts on other servers, and the report says that without countermeasures the calculation and the communication take about equally long. So DualPipe puts the forward pass of one microbatch and the backward pass of another together. While one calculates, the other communicates. Microbatches enter the pipeline from both ends. For this, each device must hold two different groups of layers, so the weights are stored twice. The report compares, with $B$ here for the *complete* backward pass:

| Schedule | Bubble | Weights | Waiting microbatches |
|---|---|---|---|
| 1F1B | $(p-1)(F+B)$ | once | $p$ |
| ZB-1P | $(p-1)(F+B-2W)$ | once | $p$ |
| DualPipe | $(p/2-1)(M+B-3W)$ | twice | $p+1$ |

The second line is our formula for ZB-H1, since $F+B-2W=T_F+T_B-T_W$. Here $M$ is the time of a forward and a backward job that run together.

### When the stage times are random

All formulas so far assume that each job always takes the same time. In reality the times vary: attention masks differ, experts are loaded differently, the machine does something else for a moment. Does the bubble still disappear with many microbatches? The usual formula says yes. We test it.

Each job gets a random time with the mean 1. The spread is the standard deviation relative to the mean, 0, 0.1 or 0.3. All jobs are independent, and there are eight stages. The rest is the program from above.

```python
# The same schedules with random times. Does the idle share still go to zero with m?
import numpy as np

def idle_share(p, m, kind, spread, rng, lead=1, extra=0):
    """Every job takes a random time with mean 1 and relative deviation `spread`."""
    if spread == 0:
        duration = unit
    else:
        k = 1 / spread ** 2
        times = rng.gamma(k, 1 / k, size=(3, p, m))

        def duration(kind, d, i):
            if kind == "D":
                return times[1, d, i] + times[2, d, i]
            return times["FBW".index(kind), d, i]
    spans, total = play(orders(p, m, kind, lead, extra), duration)
    work = sum(e - s for jobs in spans for _, _, s, e in jobs)
    return 1 - work / (p * total)

p, repeats = 8, 40
rng = np.random.default_rng(42)
kinds = ("GPipe", "1F1B", "ZB-H1")
print("p = 8; idle share: mean and standard deviation over", repeats, "runs")
print("spread    m  " + "".join(f"{k:>17s}" for k in kinds) + "   formula for 1F1B")
for spread in (0.0, 0.1, 0.3):
    for m in (8, 32, 128, 512):
        cells = []
        for kind in kinds:
            runs = [idle_share(p, m, kind, spread, rng)
                    for _ in range(repeats if spread else 1)]
            cells.append(f"{np.mean(runs):9.1%} ± {np.std(runs):.1%}")
        print(f"{spread:5.1f} {m:5d}   " + " ".join(f"{c:>16s}" for c in cells)
              + f"   {7 / (m + 7):.1%}")

print("1F1B with m = 512 and more microbatches in flight (first stage: number)")
for spread in (0.0, 0.1, 0.3):
    cells = []
    for lead, extra in ((1, 0), (1, 7), (2, 0), (3, 0), (4, 0)):
        runs = [idle_share(p, 512, "1F1B", spread, rng, lead, extra)
                for _ in range(repeats if spread else 1)]
        waiting = lead * (p - 1) + extra + 1
        cells.append(f"lead {lead}, extra {extra} ({waiting}): {np.mean(runs):.1%}")
    print(f"  spread {spread}:", " | ".join(cells))
```

| Spread | $m$ | GPipe | 1F1B | ZB-H1 | Formula for GPipe and 1F1B |
|---|---|---|---|---|---|
| 0 | 512 | 1.3% | 1.3% | 0.5% | 1.3% |
| 0.1 | 32 | 21.3 ± 0.4% | 21.8 ± 0.4% | 10.0 ± 0.4% | 17.9% |
| 0.1 | 128 | 7.7 ± 0.3% | 10.6 ± 0.3% | 3.9 ± 0.2% | 5.2% |
| 0.1 | 512 | 2.7 ± 0.1% | 7.3 ± 0.1% | 2.1 ± 0.1% | 1.3% |
| 0.3 | 512 | 5.4 ± 0.4% | 17.7 ± 0.3% | 9.5 ± 0.4% | 1.3% |

The numbers are means and standard deviations over 40 runs. The first line reproduces the formula exactly. The others do not. With a spread of only 10%, 1F1B loses 7.3% at 512 microbatches, not 1.3%. And this loss hardly falls any more. *The famous statement that GPipe and 1F1B have the same bubble is true only for constant times.*

Why? In GPipe, finished microbatches pile up before a slow stage. If a job takes long, the next stage works on the pile. In 1F1B each stage does exactly one forward and one backward job and then needs something fresh from both neighbours. It always waits for the slower one. The larger of two random times is on average larger than the mean, so a little is lost in *every* round, and more rounds do not help.

Our first idea was to allow 1F1B more waiting microbatches. We gave every stage seven additional forward passes at the start. The program shows that this changed nothing, 7.3% as before. The pile was in the wrong place. All stages were ahead by the same number, so between neighbours there was still no reserve. If instead each stage is *two* forward passes ahead of the next, not one (`lead 2`), the loss falls to 1.8%, with the same 15 microbatches in the first stage. The reserve must lie between the stages.

What does this show, and what not? It shows that the formula is not robust against its main assumption. It is a simulation with independent times, and real delays often hit all stages at once or one stage for a long time. We did not measure a real GPU pipeline. For an interview the lesson is: name the assumption of equal times when you use the formula, and ask for the measured spread of the stages.

### Communication, balance, and memory

At each border, a microbatch sends $sbh$ numbers forward and the same number backward. This is much less than what tensor parallelism sends in each layer.

*Count a border once in each direction.* A microbatch has two sequences of 2,048 tokens, and the width is 8,192. In BF16 the activations have 2 · 2,048 · 8,192 · 2 = 67,108,864 bytes, or 64 MiB. The first stage sends 64 MiB in the forward pass and receives 64 MiB in the backward pass. With 32 microbatches, 2 GiB go over this border in each direction. If each stage consists of eight ranks and the activations are cut into eight shares, as with sequence parallelism, each pair of partners sends an eighth. If they are replicated in each stage, one must not divide by eight. So first say which axis is cut at the border.

At 50 GB/s, 64 MiB take 1.3 ms, and they can travel while the stage calculates the next microbatch. This is why pipelines may cross from server to server.

*Waiting for each other.* Point-to-point messages have their own kind of standstill. Two neighbours want to exchange large arrays, and both first call the blocking function `send`. Each waits until the other receives, and neither gets there. The remedy is a send that returns at once, or a fixed order: even ranks send first, odd ranks receive first.

```python
# Two neighbours exchange large messages. The order of the calls decides.
blocked = '''
dist.barrier()
x, y = torch.zeros(4_000_000), torch.empty(4_000_000)
other = 1 - rank
def attempt(name, action, seconds):
    import threading
    job = threading.Thread(target=action, daemon=True)
    job.start()
    job.join(seconds)
    print(f"rank {rank}: {name}:", "still waiting" if job.is_alive() else "done")
    sys.stdout.flush()
def safe():
    work = dist.isend(x, other)
    dist.recv(y, other)
    work.wait()
def both_send_first():
    dist.send(x, other)
    dist.recv(y, other)
attempt("isend, recv, wait", safe, 3)
attempt("both send first", both_send_first, 3)
os._exit(0)
'''
print("\n".join(run_ranks(blocked, 2, limit=30)[0]))
```

The first variant is done at once, the second is still waiting when we stop it. With small messages it often works by chance, because the library copies them into a buffer. So such a program can pass all tests with a small model and stop with a large one.

*Memory.* Each stage stores the states of its own layers, a $p$-th of the model. The activations are another matter. The first stage keeps $p$ microbatches of $L/p$ layers, which is again $L$ layers. **A pipeline does not reduce the activations of the first stage.** Here one needs sequence parallelism, context parallelism or recomputation.

*Tied weights.* If the output layer uses the table of the input embedding, this table lies on the first and on the last stage. Each finds only a part of the gradient. The two parts must be added, and then both must do the same update.

*Data parallelism* is combined simply. Each stage has copies with other data, and a stage adds its gradients with its own copies. It can begin when its last backward pass is done.

*Without a flush.* PipeDream ([Harlap et al., 2018](https://arxiv.org/abs/1806.03377)) does not wait at the end of a batch. New microbatches follow at once, and the bubble disappears. But then the weights change between the forward and the backward pass of a microbatch. So old versions of the weights must be kept, and the gradients belong to weights that are already outdated. Most large trainings wait, so that the training is the same as without a pipeline.

*In inference* a new token must pass all stages one after the other, so a pipeline does not shorten the answer. If many conversations fill the stages, the total throughput can be good. A pipeline is used there when a model does not fit into one server.

### A pipeline with real processes

The program trains a small language model in four stages: a table for the input, four blocks, and the same table for the output. Some positions have no label. Look at three things: the order of the jobs, the division of the loss by the number of *all* valid labels, and the sum for the tied table.

```python
# A small language model in four stages with the 1F1B order: embedding, four blocks,
# output layer tied to the embedding, and labels that are partly missing.
pipe = '''
torch.set_default_dtype(torch.float64)
torch.manual_seed(1)
V, h, m, size, s = 50, 16, 6, 2, 10             # vocabulary, width, microbatches
table = torch.randn(V, h) / 4
layers = [(torch.randn(h, 32) / 4, torch.randn(32, h) / 4) for _ in range(4)]
ids = torch.randint(0, V, (m, size, s))
labels = torch.randint(0, V, (m, size, s))
labels[torch.rand(m, size, s) < .3] = -100      # these positions have no label
valid = int((labels != -100).sum())             # count over ALL microbatches

def block(x, a, b):
    return x + F.gelu(x @ a) @ b

def loss_sum(x, tab, y):
    return F.cross_entropy((x @ tab.T).flatten(0, 1), y.flatten(), reduction="sum")

def serial():
    tab = table.clone().requires_grad_()
    w = [(a.clone().requires_grad_(), b.clone().requires_grad_()) for a, b in layers]
    x = tab[ids.flatten(0, 1)]
    for a, b in w:
        x = block(x, a, b)
    loss = loss_sum(x, tab, labels.flatten(0, 1)) / valid
    loss.backward()
    return loss.item(), tab.grad, w

first, last = rank == 0, rank == world - 1
a, b = (z.clone().requires_grad_() for z in layers[rank])
tab = table.clone().requires_grad_() if first or last else None
waiting, peak, total, pending = {}, 0, 0.0, []

def send(x, to):
    x = x.detach().contiguous()
    pending.append((dist.isend(x, to), x))      # keep x alive until it has left

def forward(i):
    global peak
    if first:
        x = None
        y = block(tab[ids[i]], a, b)
    else:
        x = torch.empty(size, s, h)
        dist.recv(x, rank - 1)
        y = block(x.requires_grad_(), a, b)
    if last:
        y = loss_sum(y, tab, labels[i]) / valid
    else:
        send(y, rank + 1)
    waiting[i] = x, y
    peak = max(peak, len(waiting))

def backward(i):
    global total
    x, y = waiting.pop(i)
    if last:
        total += y.item()
        y.backward()
    else:
        g = torch.empty(size, s, h)
        dist.recv(g, rank + 1)
        y.backward(g)
    if not first:
        send(x.grad, rank - 1)

ahead = min(world - 1 - rank, m)
for i in range(ahead):
    forward(i)
for i in range(m):
    if ahead + i < m:
        forward(ahead + i)
    backward(i)
for work, _ in pending:
    work.wait()
ends = dist.new_group([0, world - 1])           # every process calls this line
own_part = tab.grad.clone() if first or last else None
if first or last:
    dist.all_reduce(tab.grad, group=ends)       # the two uses of one matrix
loss1, gtab, w1 = serial()
error = lambda p, q: (p - q).abs().max().item()
report = {"stage": rank, "peak": peak, "error of the block":
          max(error(a.grad, w1[rank][0].grad), error(b.grad, w1[rank][1].grad))}
if first or last:
    report["table before the sum"] = error(own_part, gtab)
    report["table after the sum"] = error(tab.grad, gtab)
if last:
    report["error of the loss"] = abs(total - loss1)
print({k: v if isinstance(v, int) else float(f"{v:.1g}") for k, v in report.items()})
'''
outputs, codes = run_ranks(pipe, 4)
print("\n".join(outputs), "\nexit codes", codes)
```

| Stage | Most waiting microbatches | Error of the block's gradient | Table, before the sum | After the sum |
|---|---|---|---|---|
| 0 | 4 | 3e-17 | 0.09 | 3e-17 |
| 1 | 3 | 3e-17 | | |
| 2 | 2 | 6e-17 | | |
| 3 | 1 | 3e-17 | 0.1 | 3e-17 |

The loss agrees with that of one process. Without the sum, the gradient of the table is wrong on both ends, although nothing else shows it. If each microbatch were divided by its *own* number of labels, the result would also be wrong, because the microbatches have different numbers (Chapter 41).

### Balancing stages

The slowest stage determines the speed. Suppose three stages need 1 unit per microbatch and one needs 1.5. In the steady state one microbatch comes out every 1.5 units. In this time the four devices could do 4 · 1.5 = 6 units of work, but they do 4.5. At most 75% of the capacity is used, *however many microbatches there are*. More microbatches remove the bubble, not the imbalance.

Equal numbers of layers are not balanced, because the first stage has the embedding and the last one the output layer with the loss. Llama 3 removed one layer from the first and one from the last stage. How does one find the best borders in general? Let layer $i$ cost $c_i$. We look for $p$ consecutive groups whose largest sum is as small as possible.

**With a guess and a check.** Guess a limit $C$. Go through the layers and start a new group whenever the next layer would exceed $C$. This greedy method needs the fewest groups that are possible with this limit. The reason: its first group ends as late as possible. So the rest is at most as long as in any other solution, and the same argument holds again for the rest. If the greedy method needs more than $p$ groups, $C$ is too small. A larger $C$ never needs more groups. So one can find the smallest good $C$ by halving an interval.

*Example.* 32 blocks cost 1 each, the embedding 0.3 and the output layer with the loss 2.5. There are 8 stages. Equal numbers give the last stage 4 + 2.5 = 6.5, and 34.8/(8 · 6.5) = 67% of the capacity is used. Is a limit below 5 possible? The first stage could take at most 4 blocks, the last at most 2, and the six others at most 4 each. That is room for 30 blocks, and there are 32. So 5 is the smallest limit, and it is reached with 4, 4, 4, 4, 4, 5, 5 and 2 blocks. The use rises to 87%.

**With a table.** Dynamic programming gives the same result for any costs. Let $S_j$ be the sum of the first $j$ costs, and let $B_k(j)$ be the best possible maximum if the first $j$ layers are divided into $k$ stages. The last of these stages begins after some layer $i$. Its cost is $S_j-S_i$, and the layers before it are divided as well as possible:

```math
B_k(j)=\min_{i< j}\max\left(B_{k-1}(i),\ S_j-S_i\right).
```

The table has $pL$ entries with up to $L$ choices each, so the effort is $O(pL^2)$. The laboratory solves our example in this way and finds the limit 5.0 and groups with 5, 4, 4, 4, 4, 5, 5 and 3 elements, where the embedding and the output layer are counted.

Use *measured* costs, including recomputation if it is switched on. And check the memory of the first stage too, because the best borders for the time may not fit.

### Pipeline scheduling is constrained by memory and statistics

The number of microbatches is not free. Let $B$ be the number of sequences per step, $d$ the number of data-parallel copies and $b$ the size of a microbatch. Then $m=B/(db)$. More copies mean fewer microbatches for each pipeline.

*Example.* With $B=512$, $d=16$, $b=2$ and 8 stages there are 16 microbatches, and the bubble is 7/23 = 30.4%. There are three ways out. With $b=1$ there are 32 microbatches and a bubble of 7/39 = 17.9%, but smaller matrices use the hardware less well. A larger $B$ also gives more microbatches, but it is another training, and beyond a certain size it is wasteful (Chapter 41). Interleaving or a zero-bubble schedule changes neither.

There is one more trap. A layer that uses statistics of the batch, such as batch normalization, sees only one microbatch at a time. Its result then depends on $b$. GPipe calculates these statistics for each microbatch in training and keeps moving averages over the whole batch for the evaluation. For layer normalization and RMSNorm the problem does not exist.

When you quote a bubble formula, say which schedule it is for, whether there is a flush, and whether the times of the stages are equal.

### Practice

**Question (warm-up).** Six stages process 24 microbatches. How large is the idle share? What does interleaving with $v=3$ give?

*Answer.* 5/29 = 17.2%. With $v=3$: 5/(72 + 5) = 6.5%.

**Question (calculation).** For $T_F=1$, $T_B=1.2$ and $T_W=0.8$ and four stages, how large are the bubbles of 1F1B, ZB-H1 and ZB-H2 in units of time?

*Answer.* 3 · 3 = 9, then 3 · (2.2 − 0.8) = 4.2, and 3 · (2.2 − 1.6) = 1.8.

**Question (understanding).** A team doubles the number of stages from 4 to 8 with the same model and is surprised that the first stage still runs out of memory. Why?

*Answer.* The weights per stage were halved. But the first stage now has half as many layers and twice as many waiting microbatches. So its activations are the same as before.

## Context parallelism

### Splitting the sequence

A sequence of a million tokens does not fit on one GPU, even if only the inputs of the layers are stored (Chapter 40). So we cut the sequence itself. With $c$ devices each gets $s/c$ token positions. Embedding, normalization and MLP treat each token alone and work on the local tokens without any exchange. Only attention needs the others.

A query near the end of a document must be compared with keys from its beginning, which lie on another device. There are three ways to bring them together. All keys and values can be gathered on every device. They can travel around a ring, one piece at a time. Or the data can be regrouped, so that every device has all tokens but only some heads. We begin with the ring, because its mathematics contains everything that is needed.

In **ring attention** ([Liu et al., 2023](https://arxiv.org/abs/2310.01889)) each device keeps its queries. It first processes its own keys and values. Then it passes this block to the next device and receives another one from the previous. After $c$ steps each device has seen all blocks, and never more than two blocks were in its memory.

The small example from the beginning shows the point that is easily missed. A query has two blocks with one entry each, the scores 0 and $\log3$ and the values 10 and 18. Alone, block 1 would give the output 10 and block 2 the output 18. The average 14 is wrong. The softmax divides by the sum of the weights over *both* blocks, 1 + 3, and the right output is 16. So one must not merge finished outputs. One merges unfinished sums.

### Distributed attention is an associative reduction

For one query we describe a set of keys by three numbers or vectors. $m$ is the largest score in the set. $\ell$ is the sum of the weights after subtracting $m$, so $\ell=\sum_je^{S_j-m}$. And $u=\sum_je^{S_j-m}v_j$ is the weighted sum of the values. The maximum is subtracted for the same reason as in the loss above: large scores would overflow. The output of the attention is $u/\ell$, because the factor $e^{-m}$ stands above and below.

Now let two sets $A$ and $B$ have no key in common. The largest score of both is $m=\max(m_A,m_B)$. The weights of $A$ were calculated relative to $m_A$. To express them relative to $m$, multiply by $e^{m_A-m}$, because $e^{S_j-m_A}\cdot e^{m_A-m}=e^{S_j-m}$. So

```math
\ell=e^{m_A-m}\ell_A+e^{m_B-m}\ell_B,\qquad
u=e^{m_A-m}u_A+e^{m_B-m}u_B .
```

*By hand.* Block 1 has $m=0$, $\ell=1$, $u=10$, and block 2 has $m=\log3$, $\ell=1$, $u=18$. The common maximum is $\log3$. The factor for block 1 is $e^{-\log3}=1/3$. So $\ell=1/3+1=4/3$ and $u=10/3+18=64/3$. The quotient is 16.

The merged state describes the union of the sets, whatever the order was. So the merge is **associative** and commutative, like a sum. A ring, a tree or tiles inside one GPU (Chapter 39) can all use it. This holds for exact numbers. In floating point the order changes the last digits, so compare with a tolerance.

*Blocks without any allowed key* occur often with causal masks. Such a block has $m=-\infty$, $\ell=0$ and $u=0$. If both blocks are empty, $m_A-m$ is $-\infty-(-\infty)$, which is not a number. The program must treat this case separately.

![Attention states merge after rescaling to a common maximum. The final normalization produces the same mathematical output as attention over all key blocks.](../diagrams/attention-state-merge.svg)

**The backward pass.** A key was used by queries on many devices. So its gradient is a sum over all of them. It is not enough to calculate gradients for the own queries. Let $g$ be the gradient of the loss with respect to the output $o$ of one query, and $P_j$ the final attention weights. The softmax rule from Chapter 16 gives

```math
\frac{\partial L}{\partial S_j}=P_j\thinspace(g\cdot v_j-g\cdot o),\qquad
\frac{\partial L}{\partial v_j}=\sum_{\text{queries}}P_j\thinspace g .
```

From the gradient of the scores follow those of queries and keys, because $S=QK^\top/\sqrt d$. For $P_j=e^{S_j}/\sum e^{S}$ one needs the logarithm of the complete sum, $m+\log\ell$, which each device knows after the first trip. So the blocks go around a second time. Each block of keys and values now carries an empty array for its gradients. Each device adds the contributions of its queries. After $c$ steps the block is home again, and its gradients are complete.

### A ring and an all-to-all with real processes

```python
# Causal attention over a sequence that is spread over four processes: a ring with a
# second trip for the gradients, and Ulysses. Both are compared with one process.
ring = '''
torch.set_default_dtype(torch.float64)
torch.manual_seed(7)
s, heads, d = 32, 4, 6                                 # tokens, heads, width per head
Q, K, V, G = (torch.randn(heads, s, d) for _ in range(4))
q1, k1, v1 = (z.clone().requires_grad_() for z in (Q, K, V))
o1 = F.scaled_dot_product_attention(q1, k1, v1, is_causal=True)
o1.backward(G)                                         # the reference
error = lambda a, b: (a - b).abs().max().item()

def positions(r, zigzag):
    if not zigzag:
        return torch.arange(s).chunk(world)[r]
    parts = torch.arange(s).chunk(2 * world)
    return torch.cat([parts[r], parts[2 * world - 1 - r]])

def pass_on(*tensors):                                 # to rank+1, from rank-1
    packet = torch.stack(tensors)
    arrived = torch.empty_like(packet)
    work = dist.isend(packet, (rank + 1) % world)
    dist.recv(arrived, (rank - 1) % world)
    work.wait()
    count("ring", packet.numel())
    return arrived.unbind()

def ring_attention(zigzag):
    where = [positions(r, zigzag) for r in range(world)]
    mine = where[rank]
    q, k, v, g = (z[:, mine] for z in (Q, K, V, G))
    top = torch.full((heads, len(mine), 1), -math.inf)  # running maximum
    mass, total, pairs = torch.zeros_like(top), torch.zeros_like(q), []
    for step in range(world):                           # first trip: the output
        theirs = where[(rank - step) % world]
        allowed = mine[:, None] >= theirs[None, :]
        pairs.append(int(allowed.sum()))
        score = q @ k.transpose(1, 2) / d ** .5
        score = score.masked_fill(~allowed, -math.inf)
        new = torch.maximum(top, score.amax(-1, keepdim=True))
        base = torch.where(new.isfinite(), new, 0.)     # empty blocks stay empty
        weight, old = (score - base).exp(), (top - base).exp()
        mass = old * mass + weight.sum(-1, keepdim=True)
        total = old * total + weight @ v
        top = new
        k, v = pass_on(k, v)                            # after world steps: home
    out, log_sum = total / mass, top + mass.log()
    dq, dk, dv = (torch.zeros_like(q) for _ in range(3))
    inner = (g * out).sum(-1, keepdim=True)
    for step in range(world):                           # second trip: gradients
        theirs = where[(rank - step) % world]
        score = q @ k.transpose(1, 2) / d ** .5 - log_sum
        prob = score.exp() * (mine[:, None] >= theirs[None, :])
        ds = prob * (g @ v.transpose(1, 2) - inner) / d ** .5
        dq += ds @ k
        dk += ds.transpose(1, 2) @ q                    # belongs to the block
        dv += prob.transpose(1, 2) @ g
        k, v, dk, dv = pass_on(k, v, dk, dv)
    errors = [error(out, o1[:, mine]), error(dq, q1.grad[:, mine]),
              error(dk, k1.grad[:, mine]), error(dv, v1.grad[:, mine])]
    return max(errors), pairs

def switch(x, to_heads):                                # all-to-all, both directions
    if to_heads:                                        # tokens split -> heads split
        pieces = x.chunk(world, 0)
    else:
        pieces = x.chunk(world, 1)
    send = torch.stack([p.contiguous() for p in pieces])
    got = torch.empty_like(send)
    dist.all_to_all_single(got, send)
    count("Ulysses", send.numel() * (world - 1) // world)
    return torch.cat(got.unbind(), 1 if to_heads else 0)

results = {}
for zigzag in (False, True):
    sent.clear()
    results["zigzag" if zigzag else "contiguous"] = ring_attention(zigzag), dict(sent)
sent.clear()
mine = positions(rank, False)
q, k, v = (switch(z[:, mine], True) for z in (Q, K, V))
o = switch(F.scaled_dot_product_attention(q, k, v, is_causal=True), False)
results["Ulysses"] = (error(o, o1[:, mine]), None), dict(sent)
everybody = [None] * world
dist.all_gather_object(everybody, results)
if rank == 0:
    for name in results:
        worst = max(e[name][0][0] for e in everybody)
        print(f"{name:10s} largest error {worst:.0e}  numbers sent per rank",
              everybody[0][name][1])
        if name != "Ulysses":
            print("   allowed pairs per rank (line) and step:",
                  [e[name][0][1] for e in everybody])
'''
outputs, codes = run_ranks(ring, 4)
print(outputs[0], "\nexit codes", codes)
```

The program calculates causal attention for 32 tokens with 4 heads on four processes: with the ring, once with contiguous pieces and once with a layout that we explain now, and with the third method, called Ulysses. All outputs and all gradients agree with one process up to 2e-15. The program also prints how many pairs of query and key each rank processes in each step.

### Causal load balance

With a causal mask, position $j$ (counted from zero) may look at $j+1$ keys. Late tokens have more work. If the pieces are contiguous, the last device gets the most.

*Count.* Let each device have $\ell$ tokens. Within its own block it has $\ell(\ell+1)/2$ allowed pairs. Rank $r$ also sees the $r$ complete blocks before it, $r\ell^2$ pairs. The last rank therefore has about $2c-1$ times as many pairs as the first, and nearly twice as many as the average. In our program with $\ell=8$ the ranks have 36, 100, 164 and 228 pairs.

**Zigzag** cuts the sequence into $2c$ smaller pieces and gives device $i$ the pieces $i$ and $2c-1-i$, one early and one late. For four devices these are 0 and 7, 1 and 6, 2 and 5, 3 and 4. The numbers add up to the same value, 7, so the work is the same for all, here 132 pairs for each. **Striped attention** ([Brandon et al., 2023](https://arxiv.org/abs/2311.09431)) distributes single tokens in turn, with a similar effect. The authors report up to 1.45 times the speed of the simple ring for causal models on GPUs.

![Which rank calculates which part of the causal table, and in which step of the ring. Left: contiguous pieces. Right: zigzag.](../diagrams/ring-causal-tiles.svg)

Look at the steps in the picture and in the output.

| Layout | Pairs of the four ranks in step 0 | In step 1 | In step 2 | In step 3 |
|---|---|---|---|---|
| Contiguous | 36, 36, 36, 36 | 0, 64, 64, 64 | 0, 0, 64, 64 | 0, 0, 0, 64 |
| Zigzag | 36 each | 32 each | 32 each | 32 each |

With contiguous pieces the last rank has a *full* block of 8 · 8 = 64 pairs in every later step. With zigzag every rank has *half* a block, 32 pairs. The reason: a device's early tokens may not see the late tokens of another device, and of the two pairs early–early and late–late only one is allowed. We need this fact in a moment.

So zigzag takes half the time for the calculation, if the kernel really leaves out what is masked. The number of pairs says nothing about a kernel that calculates everything and then throws half away.

### Context parallelism: thresholds, volumes and balance

**When does the ring hide its transfers?** While a device processes one block, the next one travels. The travel costs nothing if it takes less time than the calculation. Let $L=s/c$ be the tokens per device. A full pair of blocks has $L^2$ pairs of tokens. With the total width $h$ of the query heads, the scores cost $2L^2h$ operations and the sum of the values the same, together $4L^2h$. The block that travels has $2Lh_{\mathrm{kv}}$ numbers with $b$ bytes each, where $h_{\mathrm{kv}}$ is the total width of the key heads. So the condition is

```math
\frac{4L^2h}F\ge\alpha+\frac{2bLh_{\mathrm{kv}}}{\mathrm{BW}},\qquad\text{and without }\alpha:\qquad
L\ge\frac{F\thinspace b\thinspace h_{\mathrm{kv}}}{2\thinspace\mathrm{BW}\thinspace h}.
```

The calculation grows with the square of $L$ and the transfer only linearly. So long pieces always win in the end. With 400 TFLOP/s, 50 GB/s, BF16 and eight query heads per key head, the limit is 1,000 tokens per device. Without grouped heads it is 8,000. This is a surprisingly small number, and so the ring works even between servers.

**What does a causal mask change?** Here the previous edition of this book had it the wrong way round. With *zigzag*, every step contains only half of the pairs. The calculation takes half the time, the block that travels is the same, so the limit *doubles* to 2,000 tokens per device. With *contiguous* pieces the last rank has full blocks, and for it the limit stays at 1,000. This does not make contiguous pieces better. The last rank calculates twice as long, and long work hides more. Compare the total times: with zigzag the calculation takes half as long, and at most the same transfers are exposed. In practice both limits are small compared with the pieces that one uses.

The limits hold for the steady state of the forward pass. The backward trip carries twice as many arrays and also has more to calculate.

**All-gather.** The simplest way is to gather all keys and values first and then to calculate. Each device receives $c-1$ foreign blocks, exactly as many bytes as in the ring. But nothing hides them, and all keys and values must fit into the memory. Llama 3 did it this way, with zigzag pieces. The [report](https://arxiv.org/abs/2407.21783) (Section 3.3) gives two reasons: masks between documents are easier, and the exposed time is small, since grouped heads make keys and values small and the attention grows with the square of the length.

**Ulysses** ([Jacobs et al., 2023](https://arxiv.org/abs/2309.14509)) uses an all-to-all. Before the attention, each device has $s/c$ tokens with all heads. It sends to every other device the numbers of its tokens for the heads of that device. Afterwards each has *all* tokens for $a/c$ heads and calculates ordinary attention, with any kernel and any mask. A second all-to-all brings the outputs back. A device receives

```math
\frac{c-1}c\cdot\frac sc\thinspace(2h+2h_{\mathrm{kv}})\ \text{numbers,}
```

for queries, outputs, keys and values. Compare this with the ring, $\frac{c-1}cs\cdot2h_{\mathrm{kv}}$. In the ring the number does not fall if devices are added, because everybody must see all keys. In Ulysses it falls like $1/c$. In our small program a rank sends 576 numbers with Ulysses. The first trip of the ring needs 1,152, if the last way home is left out.

| Tokens, devices | Ring or all-gather, per rank | Ulysses |
|---|---|---|
| 131,072 on 8 | 0.47 GB | 0.53 GB |
| 131,072 on 32 | 0.52 GB | 0.15 GB |
| 1,048,576 on 32 | 4.16 GB | 1.17 GB |

The numbers are for one layer, $h=8192$ and $h_{\mathrm{kv}}=1024$. The disadvantage of Ulysses is its limit: $c$ cannot be larger than the number of key–value heads, here 8, unless these are copied. The line with 32 devices needs such copies or a combination.

**Combinations.** One can put Ulysses inside a server and a ring between servers. USP ([Fang and Zhao, 2024](https://arxiv.org/abs/2405.07719)) and LoongTrain ([Gu et al., 2024](https://arxiv.org/abs/2406.18485)) do this. Megatron Core calls the four variants `p2p`, `allgather`, `a2a` and `a2a+p2p`, with the ring as default. PyTorch's experimental `context_parallel` replaces its attention function by a distributed one. By its [tutorial](https://docs.pytorch.org/tutorials/unstable/context_parallel.html) the all-gather is the default and the rotation by all-to-all an option.

**Can one do better than the ring?** The ring gives each device complete rows of the attention table, so every device needs all keys. If a device gets a *square* tile, it needs only some queries and some keys. This is the idea of two-dimensional tensor parallelism again. Mesh-Attention ([Chen et al., 2025, preprint](https://arxiv.org/abs/2512.20968)) reports large gains over the ring on up to 256 GPUs with it.

**Documents in one sequence.** Training sequences are often packed from several documents, and a token may look only at its own document. Then the work depends on the position *in the document*. Neither contiguous nor zigzag pieces are balanced. The laboratory packs 65,536 tokens from 16 documents of random lengths onto 8 ranks. The busiest rank has 2.28 times the average work with contiguous pieces and 1.70 times with zigzag. One can cut the sequence so that each piece has the same work. This gives 1.00. But then the ranks have different numbers of tokens, and the MLP and the memory are unbalanced. One has to weigh both. ByteScale ([Ge et al., 2025](https://arxiv.org/abs/2502.21231)) and Megatron's option for dynamic context parallelism go further: they choose the number of devices for each sequence by its length. Short sequences stay on one device.

### Long prompts and long answers

What changes in inference? Reading a long prompt (**prefill**) resembles the forward pass of training, and all three methods can be used. During the answer there is one new query per step. The cache of keys and values can stay distributed: each device keeps the keys of its positions. The new query is sent to all, each calculates its unfinished state $(m,\ell,u)$, and the states are merged. This needs few bytes, since the state has the size of one query, and not of the cache. It does need an exchange in every layer for every token, so the latency counts.

If the cache is replicated on all devices after a parallel prefill, the memory for it does not grow with the devices. TriShard ([Yin et al., 2026, preprint](https://arxiv.org/abs/2612.26616)) describes this problem for a serving system and shards the stored cache by pages.

### Attention that is not dense

The derivation above assumes a softmax over all keys. By 2026 many models mix it with other kinds: sparse attention with selected blocks, and linear attention with a state that is passed from token to token. A state that depends on the order cannot be merged in any order. It must be passed from rank to rank in the sequence of the positions. [Ma et al. (2026, preprint)](https://arxiv.org/abs/2612.28227) sorted the parts of such models by what they need from the rest of the sequence and list seven conditions for combining them, each with a failure that they observed. Three are good advice for any program with context parallelism. The gradient of a weight must be summed over *every* rank that has other tokens, so over the context ranks too. The results of a collective must be used on all ranks, or else its backward pass is missing on some and the others wait. And a shard should be a *copy*. A mere view of the complete array keeps the whole array in memory.

### Practice

**Question (warm-up).** A sequence of 100,000 tokens lies on 4 devices. How many tokens does each device hold, and how many foreign blocks does it process in the ring?

*Answer.* 25,000 tokens, and three foreign blocks after its own.

**Question (calculation).** Merge the states $(m,\ell,u)=(2,1.5,3)$ and $(1,2,4)$.

*Answer.* The maximum is 2. The second set gets the factor $e^{-1}=0.368$. So $\ell=1.5+0.736=2.236$, $u=3+1.472=4.472$, and the output is 2.0. Both sets alone also have the output 2, so the result must be 2.

**Question (understanding).** Why can a device not simply detach the foreign keys from the calculation of gradients?

*Answer.* The queries of this device influence the loss through these keys. Without their contribution the gradient of a key contains only the queries of its own device. The output layer of the attention would be right and the key projection would learn from wrong gradients. The same problem appears if one gathers embeddings for a contrastive loss and detaches them (Chapter 25).

## Expert parallelism

### Tokens travel to their experts

A layer with a mixture of experts has $E$ small MLPs. A router gives each token a score for every expert, and the token uses the best $k$ of them (Chapter 20). The weights of all experts together are huge, but each token needs only a few. It would be wasteful to gather all experts on every device, as ZeRO-3 does. So we let the *tokens* travel. **Expert parallelism** of degree $e$ places $E/e$ experts on each of $e$ devices.

A layer then works in five steps. Each device calculates the scores of its own tokens and chooses the experts. It sorts copies of its tokens by the target device. The **dispatch**, an all-to-all, delivers them. Each device runs its experts on whatever has arrived. The **combine**, a second all-to-all, returns the results. The home device multiplies them with the weights of the router and adds them up. In the backward pass the gradients take the same two ways in the opposite direction. So there are four all-to-alls per layer and step.

*By hand.* Two devices have two tokens each and one expert each, with $k=1$. Tokens 0 and 1 lie on device 0, tokens 2 and 3 on device 1. The choices are expert 1, 0, 1, 1. Device 0 sends token 0 away and keeps token 1. Device 1 keeps both of its tokens. So device 0 processes one token and device 1 three. The average is two. Both devices need the time for three, because the next layer needs all results. The load is counted by the busiest device, not by the average.

The numbers of tokens are not known in advance. A device must first learn how many rows it will receive from each other one. So a real program exchanges the *counts* first and then the rows.

```python
# A mixture-of-experts layer on four processes: route, exchange the counts, send the
# tokens to their experts, compute, send back, add up. Compared with one process.
moe = '''
torch.set_default_dtype(torch.float64)
torch.manual_seed(3)
T, h, f, E, k = 64, 8, 16, 8, 2                 # tokens, width, expert width, experts
per_rank, mine = E // world, T // world
X, G, R = torch.randn(T, h), torch.randn(T, h), torch.randn(h, E)
A, B = torch.randn(E, h, f), torch.randn(E, f, h)

class Exchange(torch.autograd.Function):        # all-to-all with unequal pieces
    @staticmethod
    def forward(ctx, x, out_counts, in_counts, name):
        ctx.saved = out_counts, in_counts, name
        got = x.new_empty(sum(in_counts), x.shape[1])
        dist.all_to_all_single(got, x.contiguous(), in_counts, out_counts)
        count(name, (sum(out_counts) - out_counts[rank]) * x.shape[1])
        return got
    @staticmethod
    def backward(ctx, g):
        out_counts, in_counts, name = ctx.saved
        back = Exchange.apply(g, in_counts, out_counts, name + " backward")
        return back, None, None, None

def expert(x, a, b):
    return F.silu(x @ a) @ b

def route(x, r):
    value, index = (x @ r).topk(k, dim=1)
    return value.softmax(1), index

def serial():
    x, r, a, b = (z.clone().requires_grad_() for z in (X, R, A, B))
    weight, index = route(x, r)
    y = torch.zeros(T, h)
    for e in range(E):
        row, slot = (index == e).nonzero(as_tuple=True)
        y = y.index_add(0, row, weight[row, slot, None] * expert(x[row], a[e], b[e]))
    y.backward(G)
    return y.detach(), x.grad, r.grad, a.grad, b.grad

def parallel():
    own = slice(rank * mine, (rank + 1) * mine)
    held = slice(rank * per_rank, (rank + 1) * per_rank)
    x, a, b = (z.clone().requires_grad_() for z in (X[own], A[held], B[held]))
    r = R.clone().requires_grad_()                         # the router is replicated
    weight, index = route(x, r)
    order = index.flatten().argsort(stable=True)           # sort copies by expert
    row = torch.arange(mine).repeat_interleave(k)[order]
    chosen = index.flatten()[order]
    out_counts = (chosen // per_rank).bincount(minlength=world)
    in_counts = torch.empty_like(out_counts)
    dist.all_to_all_single(in_counts, out_counts)          # first the numbers
    out_counts, in_counts = out_counts.tolist(), in_counts.tolist()
    ids = torch.empty(sum(in_counts), dtype=torch.long)
    dist.all_to_all_single(ids, chosen, in_counts, out_counts)
    tokens = Exchange.apply(x[row], out_counts, in_counts, "dispatch")
    done = torch.zeros_like(tokens)
    for e in range(per_rank):
        here = (ids == rank * per_rank + e).nonzero().squeeze(1)
        done = done.index_add(0, here, expert(tokens[here], a[e], b[e]))
    back = Exchange.apply(done, in_counts, out_counts, "combine")
    part = weight.flatten()[order][:, None] * back
    y = torch.zeros(mine, h).index_add(0, row, part)
    y.backward(G[own])
    dist.all_reduce(r.grad)                                # replicated: add up
    return (y.detach(), x.grad, r.grad, a.grad, b.grad), len(ids), own, held

y, gx, gr, ga, gb = serial()
got, load, own, held = parallel()
want = y[own], gx[own], gr, ga[held], gb[held]
errors = [(p - q).abs().max().item() for p, q in zip(got, want)]
everybody = [None] * world
dist.all_gather_object(everybody, (max(errors), load, sent))
if rank == 0:
    print("largest error of outputs and all gradients:",
          f"{max(e[0] for e in everybody):.0e}")
    print("rows computed per rank:", [e[1] for e in everybody], "mean", T * k / world)
    print("numbers sent for dispatch:", [e[2]["dispatch"] for e in everybody],
          "uniform estimate", T * k * h * (world - 1) / world / world)
    print("numbers sent for combine: ", [e[2]["combine"] for e in everybody])
'''
outputs, codes = run_ranks(moe, 4)
print(outputs[0], "\nexit codes", codes)
```

The program compares an expert layer on four processes with one process: 64 tokens, the best 2 of 8 experts, and gradients for tokens, router and experts. All agree up to 7e-15. The ranks calculate 34, 26, 39 and 29 rows, with the mean 32. Look at two lines of the program. The router is replicated, and each rank uses it for its own tokens only. So its gradient must be summed. The experts are not replicated, so their gradients are complete, because all tokens that use an expert come to it.

### Expert capacity, dropped assignments, and group ownership

Variable numbers of rows are inconvenient. Memory must be reserved, and some fast kernels need fixed shapes. Many systems therefore fix a **capacity**. With $T$ tokens in the batch, the average expert gets $kT/E$ assignments. The capacity is a factor $C$ times this number, for example 1.25. If more tokens want the expert, the excess is **dropped**: these tokens skip the expert and pass only through the residual connection. Or they are sent to the next best expert.

How many are dropped, if the router chooses evenly at random? With $k=1$ each token chooses a given expert with the probability $1/E$. The load $X$ of this expert is then binomially distributed with $T$ trials. Let $K$ be the capacity in tokens. The expected excess of one expert is the sum over all loads above $K$, each multiplied by its probability. For all experts together:

```math
E\thinspace\mathbb E[(X-K)_+]=E\sum_{x=K+1}^T(x-K)\Pr(X=x).
```

The small plus sign means that negative values count as zero. The loads of different experts are not independent, since a token that goes to one does not go to another. But for the mean of a sum this does not matter. With $k$ choices per token and without repetition the probability is $k/E$ instead of $1/E$.

*Example.* 128 tokens and 8 experts give a mean of 16. With the capacity 16, about 11.9 of the 128 assignments are dropped, with 20 it is 2.4, and with 24 only 0.26. The first laboratory below calculates this sum. So even a perfect router needs a reserve. A real router is not even, and then the reserve is quickly used up.

Two details decide what a dropped assignment means. If a token loses one of its two experts, are the remaining weights scaled up to the sum 1? And if a token is sent to another expert, this is a different function and additional traffic. State both when you describe a system. **Dropless** systems reserve for the real maximum or allocate anew in every step. They avoid the loss in quality. They do not avoid the waiting for the busiest device.

**Bytes.** Let each device have $n$ tokens. With even routing a share $1-1/e$ of the assignments belongs to other devices. So a device sends $kn(1-1/e)h$ numbers in the dispatch and the same in the combine, and all of it again in the backward pass. If one token chooses two experts on the same device, a clever program sends the row only once.

**Which ranks share a gradient?** An expert exists only on one device of the expert group. Its gradient is added only over the ranks that have a copy of *the same* expert, for example in other data-parallel groups. A dense weight, such as an attention projection, is copied on all devices of the expert group, and its gradient must be added over this group too. In our program this was the router. Such mixed groups are a frequent source of errors.

Another trap is the number of devices. One might multiply all degrees, including $e$. But the expert group is usually not an additional dimension. The devices of the data-parallel dimension have different tokens anyway, and one lets them exchange tokens. So expert parallelism is taken *out of* the data-parallel or context-parallel ranks. (Megatron's guide writes the number of GPUs as the product of all degrees *including* the expert degree. There the data degree counts only the copies of the complete expert group.) Write down one example: rank 13 holds which experts, processes which tokens, and shares which gradients with whom?

### Expert parallelism: load tails and the overlap condition

**How much more has the busiest expert?** Suppose again an even router. Let each expert have the mean load $\mu=kT/E$. The load varies by about $\sqrt\mu$, as for every count of many rare events. The largest of $E$ such numbers lies higher than a typical one. For normally distributed numbers with the standard deviation $\sigma$, the mean of the maximum of $E$ values is at most $\sigma\sqrt{2\ln E}$ above the mean, and for large $E$ it comes close to this. Here is the short proof of the bound. For any $\lambda>0$, the exponential function is convex, and the maximum is smaller than the sum. So for deviations $X_i$ from the mean

```math
e^{\lambda\mathbb E[\max X_i]}\le\mathbb E\left[e^{\lambda\max X_i}\right]\le\sum_i\mathbb E\left[e^{\lambda X_i}\right]=E\thinspace e^{\lambda^2\sigma^2/2}.
```

Take the logarithm and divide by $\lambda$. This gives $\mathbb E[\max X_i]\le\ln E/\lambda+\lambda\sigma^2/2$. The best choice is $\lambda=\sqrt{2\ln E}/\sigma$, and then the right side is $\sigma\sqrt{2\ln E}$. The proof does not need independence. With $\sigma^2=\mu$ the busiest expert has about

```math
\mu+\sqrt{2\mu\ln E}
```

assignments. That a count behaves like a normal number is an approximation for large $\mu$.

The laboratory compares. For 64 experts with the mean 256 the estimate is 302, and the simulated mean of the maximum 295, which is 1.15 times the mean. For 256 experts with the mean 2,048 it is 2,199 against 2,178, or 1.06 times. So with an even router one loses 6 to 15% through chance alone, and larger batches make this share smaller.

**Can the traffic be hidden?** Look at one assignment to a foreign expert. Let the numbers go there in FP8 with one byte and return in BF16 with two, as in DeepSeek-V3. These are $3h$ bytes. The expert is a SwiGLU network of width $f_e$, with $3hf_e$ weights and $6hf_e$ operations. A share $\rho$ of the assignments is foreign. The ratio of the two times is

```math
\frac{T_{\mathrm{a2a}}}{T_{\mathrm{expert}}}=\frac{3h\rho/\mathrm{BW}}{6hf_e/F}=\frac{\rho\thinspace F}{2f_e\thinspace\mathrm{BW}}.
```

The width $h$ cancels, and the number of tokens too. Only the width of the expert counts. Chapter 20 gives the same rule with other letters. For $F=400$ TFLOP/s and the experts of DeepSeek-V3 with $f_e=2048$:

| Connection | Foreign share $\rho$ | Traffic / calculation |
|---|---|---|
| 50 GB/s between servers, 8 devices | 7/8 | 1.71 |
| the same, with fewer servers per token | 0.4 | 0.78 |
| 400 GB/s inside a server | 7/8 | 0.21 |

A ratio above 1 cannot be hidden by any schedule, because the communication alone takes longer than the calculation. Smaller experts make it worse. DeepSeek-V3 reports a ratio of calculation to communication of about 1 to 1 for its cross-node expert parallelism without countermeasures. The remedies follow from the formula. Limit the number of devices or servers per token (device-limited or node-limited routing), which reduces $\rho$ on the slow network (Chapter 20). Send fewer bytes, with FP8. Overlap the traffic with the calculation of *another* microbatch, as DualPipe does. In that report, 20 of the 132 stream processors of a GPU worked only for the communication.

One can also overlap inside one layer. **Comet** ([Zhang et al., 2025](https://arxiv.org/abs/2502.19811)) divides the matrix products and starts each piece when its rows have arrived. DeepSeek-V4 ([report, 2026](https://arxiv.org/abs/2606.19348)) divides the experts into **waves**: while one wave calculates, the rows of the next arrive and the results of the last one leave.

### Popular experts and tokens of one topic

The estimate above assumes that tokens choose independently and evenly. Neither is true. Some experts are popular in the long run. And the tokens of one text resemble each other, so they choose the same experts at the same time. How much does each effect matter for a *device* that holds several experts? The simulation has 65,536 tokens in sequences of 512, with the best 8 of 64 experts on 8 devices.

```python
# The busiest rank of an expert-parallel layer under four models of the routing.
import math
import numpy as np

def loads(T, E, k, rng, skew=0.0, topics=0, strength=0.0, length=512):
    """Number of assignments of every expert for one batch of T tokens."""
    logit = -skew * np.log(np.arange(1, E + 1))          # long-term popularity
    logit = logit[rng.permutation(E)]
    result = np.zeros(E, int)
    sequences = T // length
    table = rng.normal(size=(topics, E)) if topics else None
    for _ in range(sequences):
        own = logit.copy()
        if topics:                                       # one sequence, one topic
            own = own + strength * table[rng.integers(topics)]
        noise = rng.gumbel(size=(length, E))             # top-k of logit + noise
        chosen = np.argpartition(-(own + noise), k, axis=1)[:, :k]
        result += np.bincount(chosen.ravel(), minlength=E)
    return result

def balance(load, ranks):
    """Largest expert first, always to the least loaded rank with a free place."""
    size, places = np.zeros(ranks), np.full(ranks, len(load) // ranks)
    for x in np.sort(load)[::-1]:
        r = min((r for r in range(ranks) if places[r]), key=lambda r: size[r])
        size[r] += x
        places[r] -= 1
    return size.max() / size.mean()

T, E, k, ranks, repeats = 65536, 64, 8, 8, 20
mean = T * k / E
print(f"{T} tokens, top-{k} of {E} experts on {ranks} ranks, {mean:.0f} per expert")
estimate = 1 + math.sqrt(2 * math.log(E) / mean)
print(f"Gaussian estimate for the busiest expert: {estimate:.3f}")
print("busiest / mean, average and standard deviation over", repeats, "batches")
cases = (("uniform", {}), ("skewed popularity", dict(skew=0.5)),
         ("topics, no skew", dict(topics=16, strength=1.0)),
         ("both", dict(skew=0.5, topics=16, strength=1.0)))
for name, options in cases:
    rng = np.random.default_rng(5)
    rows = []
    for _ in range(repeats):
        x = loads(T, E, k, rng, **options)
        rows.append((x.max() / x.mean(),
                     x.reshape(ranks, -1).sum(1).max() / (x.sum() / ranks),
                     balance(x, ranks)))
    a, s = np.mean(rows, 0), np.std(rows, 0)
    print(f"{name:18s} expert {a[0]:.2f} ± {s[0]:.2f}   rank {a[1]:.3f} ± {s[1]:.3f}"
          f"   rank after balancing {a[2]:.3f}")
```

The numbers are the load of the busiest divided by the average, with standard deviations over 20 batches. In every batch the popular experts are drawn anew, so they lie on other devices.

| Routing | Busiest expert | Busiest device | Device, after sorting the experts by this load |
|---|---|---|---|
| Even and independent | 1.03 ± 0.01 | 1.006 | 1.000 |
| Popular experts | 3.65 ± 0.01 | 1.36 ± 0.11 | 1.08 |
| Even in the long run, but one topic per text | 1.68 ± 0.15 | 1.13 ± 0.04 | 1.008 |
| Both | 3.15 ± 0.39 | 1.29 ± 0.11 | 1.04 |

The Gaussian estimate for the first line is 1.032. It fits, and it says nothing about the other lines. In the third line every expert is equally popular in the long run. Still the busiest expert has 68% more than the average, although the batch has 65,536 tokens. The reason is that not the tokens are independent, but only the 128 texts. *The number of independent things counts.* A loss or a bias that evens the long-term popularity does not remove this.

A second lesson is in the columns. The device suffers much less than the expert, because several experts on one device average out. With one expert per device the first column would be the loss.

The last column needs a warning. It sorts the experts knowing the loads of *this* batch, which no real system can do in advance. It is a lower limit and not a method. The strength of topics and popularity are our assumptions. How strong they are in a real model must be measured. Two works of December 2026 did this for serving. Cov-EPLB ([Yin et al., 2026, preprint](https://arxiv.org/abs/2612.28972)) finds in real traces that most of the imbalance comes from fluctuations between steps, when experts on the same GPU become busy together, and places experts accordingly. And [Xing et al. (2026, preprint)](https://arxiv.org/abs/2612.37069) measured that the placement with the most even token counts is often not the fastest one.

### Expert parallelism in inference

When a model answers, each step has only one token per conversation. With 256 conversations, 8 experts per token and 256 experts, an expert gets 8 tokens on average. For so few tokens the reading of the expert's weights dominates, and the fixed costs of the all-to-all do too. So serving systems collect many conversations over many GPUs. The DeepSeek-V3 report describes its service: for reading prompts 32 GPUs, with 8 of the 256 experts and one additional copy on each; for answering 320 GPUs with one expert each. 64 of those hold copies of popular experts and the shared expert. The copies are chosen from the measured load, for example every ten minutes.

There are other ways. For small batches one can cut every expert by tensor parallelism. Then all devices have equal work by construction. **Dual-column tensor parallelism** ([Du et al., 2026, preprint](https://arxiv.org/abs/2612.16928)) cuts both matrices of an expert by columns for this purpose. And for large $k$ a token goes nearly everywhere anyway. FacetMoE ([Liu et al., 2026, preprint](https://arxiv.org/abs/2612.12992)) then replaces the all-to-all by an all-gather, which needs no sorting and no counts.

### Practice

**Question (warm-up).** 16 devices share 256 experts. A device has 4,000 tokens with 8 experts each, and the routing is even. How many rows leave the device in the dispatch?

*Answer.* 32,000 assignments, of which 15/16 are foreign: 30,000 rows, if no two copies of a token are merged.

**Question (calculation).** How wide must an expert be so that the traffic can just be hidden at $\rho=7/8$, 400 TFLOP/s and 100 GB/s?

*Answer.* The ratio is 1 for $f_e=\rho F/(2\thinspace\mathrm{BW})$ = 0.875 · 400e12/(2 · 100e9) = 1,750.

**Question (understanding).** The balancing loss reports even popularity over an hour, but the profiler shows a different slow device in every step. What is happening?

*Answer.* The balance is right on average and wrong in the single step. Texts of one topic in a batch use the same experts. Mix the texts better, put experts that are used together on *different* devices, or use larger expert groups. More weight for the balancing loss does not address this.

## Placements and compilers

### Placements: shard, replicate, partial

All layouts of this chapter can be written with three words. For a group of devices, an array is **R** (replicated), **S0** or **S1** (sharded by rows or by columns), or **P** (partial, a sum that has not been formed yet). The rules for a product $Y=XW$ follow from the multiplication of blocks.

| $X$ | $W$ | $Y$ | Name |
|---|---|---|---|
| R | S1 | S1 | column parallel, nothing to send |
| S0 | R | S0 | cut by examples or tokens |
| S1 | S0 | P | row parallel, the sum is still missing |
| R | R | R | everybody does everything |
| S0 | S1 | none of them | each device could calculate only one block, so one input must be gathered first |

The third line is the interesting one. The dimension over which the product sums is cut in both inputs, and so each device has one part of the sum.

For functions of single numbers, such as ReLU, S stays S and R stays R. On P they are *not allowed*, as we have seen, unless the function is linear. An addition of two partial arrays is fine, since sums may be exchanged. Adding a replicated array to a partial one is wrong, because it would be counted on every device. This is our error with the bias.

Between placements there are fixed ways, and each has a price. The names are those of the [documentation of PyTorch](https://docs.pytorch.org/docs/2.16/distributed/tensor.html).

| From | To | Operation |
|---|---|---|
| S | R | all-gather |
| P | R | all-reduce |
| P | S | reduce-scatter |
| S0 | S1 | all-to-all |
| R | S | nothing to send, keep your piece |

With these two tables one can translate a layout into communication without thinking. Megatron's MLP begins with R. After the first matrix (S1) the activations are S1, and ReLU or GELU leaves them so. The second matrix (S0) gives P. An all-reduce makes R of it: plain tensor parallelism. A reduce-scatter makes S0: sequence parallelism. The next layer needs R again, so an all-gather follows. Ulysses is a change from S0, tokens, to S1, heads, and back: two all-to-alls. The backward pass follows by exchange of the roles: where the forward pass has R, the gradient of several users is P, and where it has P, the gradient is R.

### Let a library insert the communication

This table is what **sharding propagation** does. The user states the placement of the weights and perhaps of a few activations. The program goes through the operations, applies the rules, and inserts a change of placement where a rule demands it. PyTorch's **DTensor** does this while the program runs. **GSPMD** ([Xu et al., 2021](https://arxiv.org/abs/2105.04663)) does it in a compiler, and JAX uses this way.

```python
# The same MLP written with PyTorch's DTensor: we state placements, and the library
# inserts the communication. CommDebugMode counts what it inserted.
dtensor = '''
from torch.distributed.tensor import (Partial, Replicate, Shard, distribute_tensor,
                                      init_device_mesh)
from torch.distributed.tensor.debug import CommDebugMode
mesh = init_device_mesh("cpu", (world,))
torch.manual_seed(0)
x, a, b = torch.randn(4, 8), torch.randn(8, 16), torch.randn(16, 8)
true = torch.relu(x @ a) @ b

def put(z, place):
    return distribute_tensor(z, mesh, [place])

def show(name, action):
    with CommDebugMode() as counter:
        y = action()
    calls = {str(k).split(".")[-1].rstrip(")>").strip("'"): v
             for k, v in counter.get_comm_counts().items()}
    exact = torch.allclose(y.full_tensor(), true, atol=1e-5)
    if rank == 0:
        print(f"{name:42s} -> {str(y.placements[0]):4s} right: {exact}",
              f" inserted: {calls}")

A, B, X = put(a, Shard(1)), put(b, Shard(0)), put(x, Replicate())
mlp = lambda x, a, b: torch.relu(x @ a) @ b
show("R x S1, ReLU, S1 x S0", lambda: mlp(X, A, B))
show("  then ask for a full copy",
     lambda: mlp(X, A, B).redistribute(mesh, [Replicate()]))
show("  then ask for a share of the tokens",
     lambda: mlp(X, A, B).redistribute(mesh, [Shard(0)]))
X0, A_all, B_all = put(x, Shard(0)), put(a, Replicate()), put(b, Replicate())
show("tokens split, weights copied", lambda: mlp(X0, A_all, B_all))
X1, A0 = put(x, Shard(1)), put(a, Shard(0))
show("A cut by rows: ReLU needs the sum first", lambda: mlp(X1, A0, B_all))
'''
outputs, codes = run_ranks(dtensor, 2)
print(outputs[0], "\nexit codes", codes)
```

| Program | Result | Inserted |
|---|---|---|
| Columns, ReLU, rows | P | nothing |
| the same, and we ask for R | R | one all-reduce |
| the same, and we ask for S0 | S0 | one reduce-scatter |
| Tokens cut, weights copied | S0 | nothing |
| First matrix cut by rows | R | one all-reduce, before the ReLU |

All results are right. The last line is instructive. We gave a bad layout, and the library made it correct by an additional all-reduce. **Such a system protects from wrong results, but not from slow ones.** A layout with ten unnecessary gathers also gives the right loss. So look at the list of inserted operations, as we did here with `CommDebugMode`.

In PyTorch one usually writes this with `parallelize_module` and the styles `ColwiseParallel` and `RowwiseParallel` (Chapter 47). By [default](https://docs.pytorch.org/docs/2.16/distributed/tensor.parallel.html) the first expects a replicated input and gives a sharded output, and the second expects a sharded input and gives a replicated output. So the pair fits together without further options.

```python
# The same MLP in JAX on four devices that the CPU pretends to have. We only say how
# the arrays lie; the compiler (XLA) decides which communication it inserts.
import os
import subprocess
import sys

program = '''
import re
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
mesh = Mesh(jax.devices(), ("tp",))
key = jax.random.split(jax.random.key(0), 3)
x, a, b = (jax.random.normal(k, s) for k, s in zip(key, ((8, 8), (8, 16), (16, 8))))
f = lambda x, a, b: jax.nn.relu(x @ a) @ b
place = lambda z, *spec: jax.device_put(z, NamedSharding(mesh, P(*spec)))
cases = {"weights by columns, then rows": (P(), P(None, "tp"), P("tp", None)),
         "tokens split, weights copied": (P("tp", None), P(), P()),
         "first weight by rows": (P(None, "tp"), P("tp", None), P())}
for name, specs in cases.items():
    args = [place(z, *s) for z, s in zip((x, a, b), specs)]
    out = NamedSharding(mesh, P("tp", None) if "tokens" in name else P())
    g = jax.jit(f, out_shardings=out)
    text = g.lower(*args).compile().as_text()
    names = "all-reduce|all-gather|reduce-scatter|all-to-all"
    ops = re.findall(rf"= \\S+ ({names})\\(", text)
    print(f"{name:32s} right: {bool(jnp.allclose(g(*args), f(x, a, b), atol=1e-4))}",
          " inserted:", ops)
'''
flags = "--xla_force_host_platform_device_count=4"
job = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True,
                     timeout=120, env={**os.environ, "XLA_FLAGS": flags,
                                       "JAX_PLATFORMS": "cpu"})
print(job.stdout or "JAX is not installed here: " + job.stderr.strip()[-60:])
```

In JAX we only said how the arrays lie. The compiler inserted one all-reduce in the first and in the third case and nothing in the second. The [present documentation](https://docs.jax.dev/en/latest/parallel.html) of JAX describes three styles. In the first, the compiler decides alone. In the second, the placement is part of the type of the array, and JAX stops with an error if a result could have several placements. In the third, one writes the program of a single device with explicit collectives. The partial state is called *unreduced* there. Our program uses the first style, with JAX 0.4.30.

Who chooses the layout? **Alpa** ([Zheng et al., 2022](https://arxiv.org/abs/2201.12023)) searches automatically, first the layouts within operations and then the division into stages. In practice experts still often choose by hand, with a cost model as below, because the best choice depends on details that a model does not know.

### Practice

**Question (warm-up).** $X$ is S0 and $W$ is R. What are the placements of $Y$ and of the gradient of $W$?

*Answer.* $Y$ is S0. Each device calculates $X_i^\top G_i$ from its own rows, and the true gradient is the sum. So it is P. The all-reduce of data parallelism turns it into R, and the reduce-scatter of FSDP into S.

**Question (understanding).** May one apply dropout, a scaling by 0.5, and a softmax over the width to an array in the state P?

*Answer.* The scaling yes, because it is linear. Dropout only if all devices use the same mask, since it is then a fixed linear map. The softmax no.

## Composing the dimensions

### A mesh of ranks

Real trainings combine several cuts. The devices are arranged in a grid with one axis per cut, a **mesh**. With the degrees $d$, $p$, $c$ and $t$ there are $d\cdot p\cdot c\cdot t$ devices. Each has a coordinate on every axis, and it belongs to one group per axis: all devices that differ from it only in this coordinate. The expert groups are usually taken out of the axes for data and context.

How do coordinates become numbers? In Megatron the default order is `tp-cp-ep-dp-pp`, and the first name varies fastest. Llama 3 used tensor, context, pipeline, data. The neighbours in the fastest axis have consecutive ranks, so they usually sit in the same server. This is why the order matters.

```python
# From a rank number to its coordinates, its groups, and the links that they use.
import itertools

def groups(order, sizes):
    """For each dimension, the lists of ranks that differ only in this coordinate.
    The first name in `order` varies fastest, as in Megatron and Llama 3."""
    stride, step = {}, 1
    for name in order:
        stride[name] = step
        step *= sizes[name]
    result = {}
    for name in order:
        others = [range(sizes[o]) for o in order if o != name]
        bases = [sum(c * stride[o] for c, o in zip(cs, (o for o in order if o != name)))
                 for cs in itertools.product(*others)]
        result[name] = [[b + i * stride[name] for i in range(sizes[name])]
                        for b in sorted(bases)]
    return result

sizes = dict(tp=4, cp=2, pp=2, dp=2)
for order in (("tp", "cp", "pp", "dp"), ("dp", "pp", "cp", "tp")):
    print("fastest first:", order)
    for name, lists in groups(order, sizes).items():
        nodes = max(len({r // 8 for r in ranks}) for ranks in lists)
        print(f"  {name}: {len(lists):2d} groups, the first one {str(lists[0]):16s}",
              "inside a node of 8" if nodes == 1 else f"spread over {nodes} nodes")
rank = 13
print("rank 13 in the first order:", {name: next(g for g in lists if rank in g)
      for name, lists in groups(("tp", "cp", "pp", "dp"), sizes).items()})
```

The program has 32 ranks and servers of 8. In the first order the tensor and context groups lie inside a server, and only pipeline and data cross the network. In the second order it is the other way round. The tensor group of rank 0 is 0, 8, 16, 24, on four servers. Both orders give the same results. The second one would send four all-reduces per layer through the slow network.

**Which cut goes where?** Sort by how badly a delay hurts.

| Cut | When does it communicate? | Can it hide? | Place |
|---|---|---|---|
| Tensor | several times per layer, in the critical path | hardly | innermost, NVLink |
| Expert | twice per layer and direction, large | partly | as far inside as possible |
| Context | once per layer, with keys and values | yes, for long pieces | inside, or the next level |
| Pipeline | once per microbatch and border | yes | between servers |
| Data | once per step, or per microbatch with FSDP | yes, with enough work | outermost |

*Example.* Llama 3 with 405 billion weights was trained on up to 16,384 GPUs with tensor, context, pipeline and sharded data parallelism ([Section 3.3](https://arxiv.org/abs/2407.21783)). The product must fit: with $t=8$ and $p=16$ there are 128 devices per copy, so $d=128$ copies at $c=1$ and 8 copies at $c=16$. This is arithmetic. Which $c$ was used for which run is another question. One cannot add a cut without reducing another or adding GPUs.

**How does one choose?** First the memory. The states are divided by $t\cdot p$ and by the sharding, the activations by $t\cdot c$ and by recomputation, and *not* by $p$. Then the batch: the number of copies times the number of microbatches times the size of a microbatch is the number of sequences per step. It limits $d$ and $m$ together. Then the time.

### Choosing a layout with a cost model

The model has 70 billion weights: 80 layers, $h=8192$, key heads of the total width 1,024 and an MLP width of 28,672. There are 1,024 GPUs with 80 GB, of which at most 72 may be used, and a step has 1,024 sequences of 8,192 tokens. We try all combinations of $t$ from 1 to 8, $p$ from 1 to 16, and $c$ of 1 or 2, with and without recomputation of each layer, and FSDP or ZeRO-1 for the data dimension. These are 160 candidates.

*Memory.* The states follow from Chapter 40: 16 bytes per weight divided by $tp$ and by the number of shards for FSDP, or $4+12/N$ bytes for ZeRO-1. The activations follow from the modern block. It keeps $7h+2h_{\mathrm{kv}}+4f$ numbers per token and layer, here 174,080, or 348 kB in BF16. One sequence of 8,192 tokens through 80 layers gives 228 GB, the number from the beginning. It is divided by $t$ and $c$. For a pipeline, multiply the layers per stage by the waiting microbatches.

*Time.* The calculation needs 6 operations per weight and token at 400 TFLOP/s, and a third more with recomputation. The ratio $R_{\mathrm{TP}}$ and the bubble are added. For the data dimension the bytes over 50 GB/s are compared with the time that can hide them, and only the rest counts.

Of the 160 candidates 110 fit into the memory. The best are:

| Layout | Microbatches | States | Activations | Step |
|---|---|---|---|---|
| $t=4$, FSDP over 256 ranks | 4 | 1.1 GB | 57.0 GB | 9.30 s |
| $t=4$, $p=2$, $c=2$, ZeRO-1 | 16 | 36.1 GB | 28.5 GB | 9.88 s |
| $t=8$, FSDP or ZeRO-1 over 128 ranks | 8 | 1.1 or 36.1 GB | 28.5 GB | 10.13 s |

*Read the table like an interviewer.* Why does $t=4$ win over $t=8$? Because the ratio of the exchange grows with $t-1$. Why is $t=2$ not better still? Without $c=2$ its activations of 114 GB do not fit. With $c=2$ and FSDP it fits, but each microbatch must gather all weights over 50 GB/s, and 8.3 s per step remain visible. Why do deep pipelines not appear? Because 1,024 sequences on many copies leave few microbatches. Each candidate fails for a nameable reason. This is the purpose of the model.

The program of this calculation is part 8 of the second laboratory below. There we also change the inputs. The list of what the model ignores belongs to the answer: smaller matrices are less efficient, attention scores are not counted, the second gather of sequence parallelism would add a quarter to the exchange, transfers of context and pipeline are assumed hidden, and nobody else uses the network. Differences of 10% are therefore not a decision. They are a reason to measure the best three.

## Deriving and checking a parallel layout

A layout is more than a list of degrees. For each array it says who owns it, who has a copy, and where its gradient is added. A test must check these statements.

### Which test finds which mistake?

A parallel layer has a perfect reference: the same layer on one device. Which comparison is needed? We take a tensor-parallel MLP with biases, build in five typical errors, and look at which test notices them.

```python
# Which test finds which mistake? Each mutant of the tensor-parallel MLP contains one
# typical error. The columns say whether a test notices it.
import torch

def parallel_mlp(x, A, B, a0, b0, t, mutant=None):
    """Simulates t ranks. The groups of the communication are visible as sums."""
    outputs = []
    for i in range(t):
        a, b = A.chunk(t, 1)[i], B.chunk(t, 0)[i]
        seen = x if mutant != "no sum in backward" or i == 0 else x.detach()
        u = seen @ a + a0.chunk(t)[i]
        if mutant == "columns swapped":
            a = A.chunk(t, 1)[(i + 1) % t]
            u = seen @ a + a0.chunk(t)[(i + 1) % t]
        outputs.append(torch.relu(u) @ b)
        if mutant == "bias added on every rank":
            outputs[-1] = outputs[-1] + b0
    y = sum(outputs)
    if mutant == "output averaged":
        y = y / t
    if mutant == "gradient counted t times":       # a sum in backward that is too much
        y = t * y - (t * y - y).detach()
    return y if mutant == "bias added on every rank" else y + b0

def check(mutant, t, zero_bias=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    new = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float64)
    x, A, B, a0, b0, G = new(5, 8), new(8, 16), new(16, 8), new(16), new(8), new(5, 8)
    if zero_bias:
        a0, b0 = 0 * a0, 0 * b0
    results = []
    for f in (lambda *z: torch.relu(z[0] @ z[1] + z[3]) @ z[2] + z[4],
              lambda *z: parallel_mlp(*z, t, mutant)):
        z = [v.clone().requires_grad_() for v in (x, A, B, a0, b0)]
        y = f(*z)
        results.append([y.detach(), *torch.autograd.grad((y * G).sum(), z)])
    same = [torch.allclose(p, q) for p, q in zip(*results)]
    return same[0], same[1], all(same[2:])

columns = ("t = 1", "zero biases", "output", "gradient of x", "gradient of weights")
print(f"{'mutant':26s}" + "".join(f"{c:>21s}" for c in columns))
mutants = (None, "no sum in backward", "bias added on every rank", "columns swapped",
           "output averaged", "gradient counted t times")
for mutant in mutants:
    out, gx, gw = check(mutant, 4)
    cells = [all(check(mutant, 1)), check(mutant, 4, zero_bias=True)[0], out, gx, gw]
    words = ["-" if ok else "notices" for ok in cells]
    print(f"{str(mutant):26s}" + "".join(f"{w:>21s}" for w in words))
```

| Error | Only one rank | Zero biases, output | Output | Gradient of $X$ | Gradients of weights |
|---|---|---|---|---|---|
| No sum in the backward pass | – | – | – | found | – |
| Bias added on every rank | – | – | found | – | found |
| Columns given to the wrong rank | – | found | found | found | found |
| Output averaged instead of added | – | found | found | found | found |
| One sum too many in the backward pass | – | – | – | found | found |

No error is found with one rank. The comparison of outputs misses the first and the last error completely. In the first case even the gradients of the layer's own weights are right, and only the layers *below* suffer. So the smallest sufficient test is: at least two ranks, nonzero biases, random numbers in FP64, and the comparison of the output, of the input's gradient and of all weight gradients. Then repeat it with different degrees, with a size that is not divisible where the layout permits it, with rows without labels, and after one update of the optimizer. Dropout stays off until everything agrees.

If a training diverges between two layouts later, first compare the loss of the first step, then the norms of the gradients per layer. The first layer that differs shows the place.

### When a parallel job stands still

The general method is in Chapter 41: all ranks of a group must call the same collectives in the same order, and one looks for the first rank that did something else. With several cuts there are some special causes.

The groups must be created on all ranks and in the same order, also those to which a rank does not belong. Two neighbours in a pipeline must agree on shape and number format, for if the sender sends BF16 and the receiver expects FP32, the byte counts differ. All copies must have the same number of microbatches. A stage without a trainable weight, or a token group that sends nothing to an expert, must still take part in the exchange. And the cause often lies in *another* group than the symptom. If one rank waits in its pipeline, its tensor group waits for it, and then their data groups. Within seconds the whole job stands still, and most ranks report a harmless all-reduce.

So collect the last calls of all ranks, together with the name of the group. Sort by time and look for the oldest unfinished call. PyTorch's Flight Recorder writes such lists for NCCL.

### Laboratory: gradients, attention merging, and routing tails

This program checks the main formulas of the first half of the chapter in one process: the MLP with four devices and all its gradients, the ratio of traffic and calculation, the vocabulary loss with targets on every shard, the limit for unequal stages, the merge of attention states in two orders with empty blocks, the pairs of contiguous and zigzag pieces, and the expected number of dropped assignments.

```python
# Deterministic local checks; no multi-GPU benchmark is implied.
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import binom

torch.manual_seed(42)
Xc = torch.randn(7, 8, dtype=torch.float64, requires_grad=True)
Ac = torch.randn(8, 16, dtype=torch.float64, requires_grad=True)
Bc = torch.randn(16, 8, dtype=torch.float64, requires_grad=True)
Gc = torch.randn(7, 8, dtype=torch.float64)
fullc = F.gelu(Xc @ Ac) @ Bc
full_grads = torch.autograd.grad((fullc * Gc).sum(), (Xc, Ac, Bc))
parts = [F.gelu(Xc @ a) @ b for a, b in zip(Ac.chunk(4, 1), Bc.chunk(4, 0))]
shardedc = sum(parts)
shard_grads = torch.autograd.grad((shardedc * Gc).sum(), (Xc, Ac, Bc))
assert torch.allclose(fullc, shardedc, atol=1e-12, rtol=1e-12)
for expected, actual in zip(full_grads, shard_grads):
    assert torch.allclose(expected, actual, atol=1e-11, rtol=1e-11)
print('TP forward and all parameter/input gradients agree')
for bandwidth in (450e9, 50e9):
    ratio = 2 * 7 * 300e12 / (9 * 8192 * bandwidth)
    print(f'TP full-step bandwidth ratio at {bandwidth / 1e9:.0f} GB/s: {ratio:.3f}')

zv = torch.randn(5, 24, dtype=torch.float64) * 100
zv.requires_grad_(); targetv = torch.tensor([0, 6, 12, 18, 23])
mv = zv.detach().max(1).values
slicesv = zv.chunk(4, 1)
normalizerv = sum(torch.exp(z - mv[:, None]).sum(1) for z in slicesv)
losssh = (mv + normalizerv.log() - zv[torch.arange(5), targetv]).mean()
lossfull = F.cross_entropy(zv, targetv)
gsh, = torch.autograd.grad(losssh, zv)
gfull, = torch.autograd.grad(lossfull, zv)
assert torch.allclose(losssh, lossfull, atol=1e-12)
assert torch.allclose(gsh, gfull, atol=1e-12)
print('Vocabulary loss and gradient agree, including targets on every shard')
print('Pipeline ceiling with stage costs 1,1,1,1.5:', 4.5 / 6)
for microb in (2, 1):
    micro_count = 512 // (16 * microb)
    print(f'microbatch {microb}: m={micro_count}, bubble={7 / (micro_count + 7):.3%}')

qc = torch.randn(9, 4, dtype=torch.float64)
kc = torch.randn(13, 4, dtype=torch.float64)
vc = torch.randn(13, 3, dtype=torch.float64)
scoresc = qc @ kc.T / 2
maskc = torch.arange(13)[None, :] <= torch.arange(9)[:, None]
scoresc = scoresc.masked_fill(~maskc, -float('inf'))
def attention_state(scores, values):
    maximum = scores.max(1).values
    safe = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
    weights = torch.exp(scores - safe[:, None])
    return maximum, weights.sum(1), weights @ values

def merge_attention(left, right):
    ma, la, ua = left; mb, lb, ub = right
    m = torch.maximum(ma, mb)
    safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    wa, wb = torch.exp(ma - safe), torch.exp(mb - safe)
    return m, wa * la + wb * lb, wa[:, None] * ua + wb[:, None] * ub

statesc = [attention_state(scoresc[:, j:j+3], vc[j:j+3]) for j in range(0, 13, 3)]
for state_order in (statesc, list(reversed(statesc))):
    statec = state_order[0]
    for next_state in state_order[1:]:
        statec = merge_attention(statec, next_state)
    outc = statec[2] / statec[1][:, None]
    assert torch.isfinite(outc).all()
    assert torch.allclose(outc, torch.softmax(scoresc, 1) @ vc, atol=1e-12)
print('Distributed softmax merge agrees in both orders with fully masked blocks')
positionsc = np.arange(128) + 1
contigc = [a.sum() for a in np.array_split(positionsc, 4)]
chunkc = np.array_split(positionsc, 8)
zigzagc = [chunkc[i].sum() + chunkc[7-i].sum() for i in range(4)]
assert len(set(zigzagc)) == 1
print('Causal pairs contiguous / zigzag:', contigc, zigzagc)
for capacityc in (16, 20, 24):
    loadc = np.arange(129)
    overflowc = 8 * np.sum(np.maximum(loadc-capacityc, 0) * binom.pmf(loadc, 128, 1/8))
    print(f'128 uniform top-1 tokens, 8 experts, capacity {capacityc}: expected dropped assignments {overflowc:.3f}')
```

| Output | Value |
|---|---|
| Ratio $R_{\mathrm{TP}}$ at 450 and 50 GB/s | 0.127 and 1.139 |
| Limit with stage costs 1, 1, 1, 1.5 | 0.75 |
| Bubble with 16 and 32 microbatches on 8 stages | 30.4% and 17.9% |
| Causal pairs for 128 tokens on 4 ranks, contiguous | 528, 1,552, 2,576, 3,600 |
| the same with zigzag | 2,064 each |
| Dropped of 128 assignments with capacity 16, 20, 24 | 11.879, 2.379, 0.255 |

## Schedules, overlap and placement in depth

### Laboratory: schedules, overlap, placement and layouts

The second laboratory belongs to the sections on overlap, two dimensions, zero-bubble schedules, balance, context and expert parallelism, placements and the cost model. It has eight numbered parts. It is an older program and written more densely than the others. All numbers are calculated on one CPU, and none of them is a measurement with several GPUs.

```python
# Parallel layouts in depth: simulations and cost models on the CPU. No multi-GPU measurement is implied.
import itertools, math
import numpy as np
p42_rng = np.random.default_rng(4201)

# 1. 2D (SUMMA) tensor parallelism on a q x q grid: correctness and per-device communication versus 1D.
def p42_summa(X, W, q):
    n, h = X.shape; h2 = W.shape[1]; Xb = [np.hsplit(r, q) for r in np.vsplit(X, q)]; Wb = [np.hsplit(r, q) for r in np.vsplit(W, q)]
    Y = [[np.zeros((n // q, h2 // q)) for _ in range(q)] for _ in range(q)]; recv = 0
    for k in range(q):                                        # step k: X[:, k] broadcast along rows, W[k, :] along columns
        for i in range(q):
            for j in range(q):
                if j != k: recv += Xb[i][k].size              # device (i, j) receives X block (i, k) unless it owns it
                if i != k: recv += Wb[k][j].size
                Y[i][j] += Xb[i][k] @ Wb[k][j]
    return np.block(Y), recv / q ** 2
p42_X, p42_W = p42_rng.standard_normal((64, 32)), p42_rng.standard_normal((32, 48))
p42_Y, p42_recv = p42_summa(p42_X, p42_W, 4)
print(f"1. SUMMA on a 4x4 grid: max error {np.abs(p42_Y - p42_X @ p42_W).max():.1e}; received per device {p42_recv:.0f} elements "
      f"= (q-1)/q (nh + hh')/q = {3 / 4 * (64 * 32 + 32 * 48) / 4:.0f}")
p42_n, p42_h = 8192, 8192
for p42_t in (4, 16, 64):
    p42_q = math.isqrt(p42_t)
    one_d = 2 * (p42_t - 1) / p42_t * p42_n * p42_h          # one all-reduce of the n x h output per column/row pair
    two_d = (p42_q - 1) / p42_q * ((p42_n * p42_h + p42_h * 4 * p42_h) + (p42_n * 4 * p42_h + 4 * p42_h * p42_h)) / p42_q   # both products
    print(f"1. t={p42_t:2d}: MLP pair, elements received per device: 1D {one_d / 1e6:6.1f} M, 2D {two_d / 1e6:6.1f} M (n=h=8192, h'=4h)")

# 2. Overlapping the tensor-parallel all-gather with the GEMM it feeds (decomposed ring, as in collective matmul / async TP).
def p42_overlap(T_comp, T_comm, t):
    c, m = T_comp / t, T_comm / (t - 1)                       # per-chunk compute and per-hop transfer
    arrive, done = 0.0, 0.0
    for k in range(t):                                       # chunk k is local (k = 0) or arrives after k hops
        if k > 0: arrive = arrive + m
        done = max(done, arrive) + c
    return done
for p42_ratio in (0.13, 0.5, 1.14):
    p42_tot = p42_overlap(1.0, p42_ratio, 8)
    print(f"2. comm/compute {p42_ratio:.2f}, t=8: sequential {1 + p42_ratio:.3f}, decomposed and overlapped {p42_tot:.3f} "
          f"(formula max(T_comp, T_comm + T_comp/t) = {max(1.0, p42_ratio + 1 / 8):.3f})")

# 3. Pipeline schedules with split backward: F, B (input gradient) and W (weight gradient). 1F1B runs B and W together;
#    ZB-H1 keeps 1F1B's order of F and B but lets stage d delay its W passes by d microbatches, so they fill the drain.
def p42_orders(p, m, kind):
    out = []
    for d in range(p):
        w = min(p - d - 1, m); ops = [("F", i) for i in range(w)]; fi, bi = w, 0
        while bi < m:
            if fi < m: ops.append(("F", fi)); fi += 1
            ops.append(("B", bi)); bi += 1
        if kind == "1F1B": out.append([(k, i) if k == "F" else ("BW", i) for k, i in ops]); continue
        res, nbk, nw = [], 0, 0
        for k, i in ops:
            res.append((k, i))
            if k == "B":
                nbk += 1
                if nbk - d > nw: res.append(("W", nw)); nw += 1
        out.append(res + [("W", j) for j in range(nw, m)])
    return out
def p42_simulate(p, m, ords, tF, tB, tW):
    done, ptr, clock, live, peak, prog = {}, [0] * p, [0.0] * p, [0] * p, [0] * p, True
    while prog:
        prog = False
        for d in range(p):
            if ptr[d] == len(ords[d]): continue
            k, i = ords[d][ptr[d]]
            if k == "F": dep = 0.0 if d == 0 else done.get(("F", d - 1, i))
            elif k in ("B", "BW"): dep = done.get(("F", d, i)) if d == p - 1 else done.get(("B", d + 1, i))
            else: dep = done.get(("B", d, i))
            if dep is None: continue
            clock[d] = max(clock[d], dep) + {"F": tF, "B": tB, "W": tW, "BW": tB + tW}[k]
            done[("B" if k == "BW" else k, d, i)] = clock[d]; ptr[d] += 1; prog = True
            if k == "F": live[d] += 1; peak[d] = max(peak[d], live[d])
            if k in ("W", "BW"): live[d] -= 1
    assert all(ptr[d] == len(ords[d]) for d in range(p))
    return 1 - m * (tF + tB + tW) / max(clock), peak
for p42_p, p42_m, (tF, tB, tW) in ((4, 16, (1, 1, 1)), (8, 32, (1, 1, 1)), (8, 32, (1.0, 1.2, 0.8))):
    b1, pk1 = p42_simulate(p42_p, p42_m, p42_orders(p42_p, p42_m, "1F1B"), tF, tB, tW)
    b2, pk2 = p42_simulate(p42_p, p42_m, p42_orders(p42_p, p42_m, "ZB-H1"), tF, tB, tW)
    f1 = (p42_p - 1) * (tF + tB + tW); f2 = (p42_p - 1) * (tF + tB - tW); u = p42_m * (tF + tB + tW)
    print(f"3. p={p42_p}, m={p42_m}, (TF,TB,TW)=({tF},{tB},{tW}): 1F1B bubble {b1:.3f} (formula {f1 / (u + f1):.3f}), "
          f"ZB-H1 {b2:.3f} (formula {f2 / (u + f2):.3f}); microbatches alive from F to W: 1F1B {pk1}, ZB-H1 {pk2}")

# 4. Balancing pipeline stages: optimal contiguous partition by dynamic programming.
def p42_partition(costs, p):
    L = len(costs); pre = np.concatenate([[0], np.cumsum(costs)]); INF = float('inf')
    best = [[INF] * (L + 1) for _ in range(p + 1)]; best[0][0] = 0.0; cut = [[0] * (L + 1) for _ in range(p + 1)]
    for k in range(1, p + 1):
        for j in range(1, L + 1):
            for i in range(k - 1, j):
                v = max(best[k - 1][i], pre[j] - pre[i])
                if v < best[k][j]: best[k][j], cut[k][j] = v, i
    bounds, j = [], L
    for k in range(p, 0, -1): bounds.append((cut[k][j], j)); j = cut[k][j]
    return best[p][L], bounds[::-1]
p42_costs = np.array([0.3] + [1.0] * 32 + [2.5])               # embedding, 32 layers, output projection and loss
p42_eq = [p42_costs[0] + 4.0] + [4.0] * 6 + [4.0 + p42_costs[-1]]
p42_opt, p42_b = p42_partition(p42_costs, 8)
print(f"4. 8 stages: equal layers -> max stage {max(p42_eq):.1f}, utilisation {p42_costs.sum() / (8 * max(p42_eq)):.3f}; "
      f"optimal partition -> max stage {p42_opt:.1f}, utilisation {p42_costs.sum() / (8 * p42_opt):.3f}, items per stage (including embedding and head) "
      f"{[b - a for a, b in p42_b]}")

# 5. Context parallelism: overlap threshold of ring attention and communication volumes of ring, all-gather and Ulysses.
p42_F, p42_BW, p42_hh, p42_hkv = 400e12, 50e9, 8192, 1024
p42_b = 2  # bytes per BF16 key or value element
p42_thr = p42_F * p42_b * p42_hkv / (2 * p42_BW * p42_hh)
print(f"5. bandwidth-only threshold F b h_kv / (2 BW h) = {p42_thr:.0f} tokens per rank (GQA 8:1, 400 TFLOP/s, 50 GB/s)")
for p42_s, p42_c in ((131072, 8), (131072, 32), (1048576, 32)):
    ring = (p42_c - 1) / p42_c * p42_s * 2 * p42_hkv * 2          # bytes of K and V received per rank (forward)
    allg = ring                                                  # all-gather of K and V: the same volume, not overlapped
    uly = (p42_c - 1) / p42_c * (p42_s / p42_c) * (2 * p42_hh + 2 * p42_hkv) * 2
    print(f"5. s={p42_s:7d}, c={p42_c:2d}: per-rank bytes, ring or all-gather {ring / 1e9:6.2f} GB, Ulysses {uly / 1e9:6.2f} GB")
p42_docs = np.diff(np.r_[0, np.sort(p42_rng.choice(np.arange(1, 65536), 15, replace=False)), 65536])
p42_work = np.concatenate([np.arange(1, L + 1) for L in p42_docs]).astype(float)   # causal keys per query within its document
def p42_imbalance(parts): w = np.array([p42_work[idx].sum() for idx in parts]); return w.max() / w.mean()
p42_c = 8; p42_N = len(p42_work)
p42_contig = np.array_split(np.arange(p42_N), p42_c)
p42_ch = np.array_split(np.arange(p42_N), 2 * p42_c); p42_zig = [np.r_[p42_ch[i], p42_ch[2 * p42_c - 1 - i]] for i in range(p42_c)]
p42_cum = np.cumsum(p42_work); p42_cuts = np.searchsorted(p42_cum, p42_cum[-1] * np.arange(1, p42_c) / p42_c)
p42_bal = np.split(np.arange(p42_N), p42_cuts)
print(f"5. packed sequence of 16 documents, 8 ranks, document-causal work: max/mean contiguous {p42_imbalance(p42_contig):.2f}, "
      f"zigzag {p42_imbalance(p42_zig):.2f}, work-balanced contiguous cuts {p42_imbalance(p42_bal):.2f}")

# 6. Expert parallelism: expected maximum expert load, and whether all-to-all hides behind expert compute.
for p42_mu, p42_E in ((256, 64), (2048, 256)):
    p42_loads = p42_rng.multinomial(p42_mu * p42_E, np.full(p42_E, 1 / p42_E), size=2000).max(1)
    print(f"6. {p42_E} experts, mean load {p42_mu}: mean of max load {p42_loads.mean():.0f}, mu + sqrt(2 mu ln E) = "
          f"{p42_mu + math.sqrt(2 * p42_mu * math.log(p42_E)):.0f} ({p42_loads.mean() / p42_mu:.2f} x mean)")
for p42_fe, p42_bw, p42_frac in ((2048, 50e9, 7 / 8), (2048, 50e9, 0.4), (2048, 400e9, 7 / 8)):
    p42_r = p42_F / (2 * p42_fe * p42_bw) * p42_frac             # (3 bytes per element moved) / (6 f_e FLOPs per element)
    print(f"6. expert width {p42_fe}, {p42_bw / 1e9:.0f} GB/s, remote fraction {p42_frac:.2f}: all-to-all time / expert compute = {p42_r:.2f}")

# 7. Placement algebra on a 1-D mesh: Shard(dim), Replicate, Partial, and the collective each output needs.
def p42_matmul_rule(px, pw):
    table = {("R", "S1"): ("S1", None), ("S0", "R"): ("S0", None), ("S1", "S0"): ("P", None),
             ("R", "R"): ("R", None), ("S0", "S1"): ("S0", "all-gather W"), ("R", "S0"): ("P", "slice X (no comm)")}
    return table[(px, pw)]
def p42_shards(A, pl, t):
    return {"R": [A] * t, "S0": np.split(A, t, 0), "S1": np.split(A, t, 1)}[pl]
p42_t = 4; p42_Xm = p42_rng.standard_normal((8, 16)); p42_A = p42_rng.standard_normal((16, 32)); p42_B = p42_rng.standard_normal((32, 16))
gelu = lambda z: 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3)))
p42_h1 = [x @ a for x, a in zip(p42_shards(p42_Xm, "R", p42_t), p42_shards(p42_A, "S1", p42_t))]      # R x S1 -> S1
p42_h1 = [gelu(z) for z in p42_h1]                                                                     # elementwise keeps S1
p42_part = [z @ b for z, b in zip(p42_h1, p42_shards(p42_B, "S0", p42_t))]                             # S1 x S0 -> Partial
p42_ar = sum(p42_part); p42_rs = np.split(p42_ar, p42_t, 0)                                           # all-reduce or reduce-scatter
print(f"7. rules: R x S1 -> {p42_matmul_rule('R', 'S1')[0]}, S1 x S0 -> {p42_matmul_rule('S1', 'S0')[0]} (Partial: all-reduce to R or "
      f"reduce-scatter to S0), S0 x S1 -> needs {p42_matmul_rule('S0', 'S1')[1]}; Megatron MLP via the rules: error "
      f"{np.abs(p42_ar - gelu(p42_Xm @ p42_A) @ p42_B).max():.1e}, reduce-scatter shards match: {all(np.allclose(r, s) for r, s in zip(p42_rs, np.split(gelu(p42_Xm @ p42_A) @ p42_B, p42_t, 0)))}")

# 8. Choosing a 4D layout for a 70B dense model on 1,024 GPUs with a transparent cost model.
#    Assumptions: TP inside a node; data-parallel traffic over 50 GB/s per GPU; context-parallel and pipeline
#    transfers hidden; attention FLOPs and kernel efficiency losses from smaller GEMMs ignored.
P42 = dict(L=80, h=8192, hkv=1024, f=28672, V=128256, seq=8192, gbs=1024, gpus=1024, node=8, F=400e12, nvl=450e9, ib=50e9, mem=80e9)
def p42_layout(t, p, c, ckpt, shard):
    g = P42; d = g["gpus"] // (t * p * c)
    if g["gpus"] % (t * p * c) or g["gbs"] % d or t > g["node"] or g["L"] % p: return None
    Psi = g["L"] * (g["h"] * (g["h"] + 2 * g["hkv"]) + g["h"] * g["h"] + 3 * g["h"] * g["f"]) + 2 * g["V"] * g["h"]
    m = g["gbs"] // d                                                  # one-sequence microbatches per pipeline per step
    shard_dp = d * c                                                   # parameters are replicated across d and c ranks
    states = (16 / shard_dp if shard == "FSDP" else 4 + 12 / shard_dp) * Psi / (t * p)
    n = g["seq"] / c
    per_layer = 2 * n * (7 * g["h"] + 2 * g["hkv"] + 4 * g["f"]) / t     # bytes, with sequence parallelism
    act = (g["L"] / p) * min(p, m) * (2 * n * g["h"] / t if ckpt else per_layer) + (per_layer if ckpt else 0)
    if states + act > 0.9 * g["mem"]: return None
    t_comp = 6 * Psi * g["gbs"] * g["seq"] * (4 / 3 if ckpt else 1) / (g["gpus"] * g["F"])
    tp = 2 * (t - 1) * g["F"] / (9 * g["h"] * g["nvl"]) if t > 1 else 0.0
    bubble = (p - 1) / (m + p - 1)
    if shard == "FSDP": comm, window = m * 6 * Psi / (t * p) / g["ib"], t_comp       # gathers and reduce-scatter per microbatch
    else: comm, window = 4 * Psi / (t * p) / g["ib"], t_comp * 2 / 3                  # one gradient all-reduce per step, under the backward
    exposed = max(0.0, comm - window)
    return dict(d=d, m=m, states=states / 1e9, act=act / 1e9, step=t_comp * (1 + tp) / (1 - bubble) + exposed, exposed=exposed)
p42_rows = []
for t, p, c, ck, sh in itertools.product((1, 2, 4, 8), (1, 2, 4, 8, 16), (1, 2), (False, True), ("FSDP", "ZeRO-1")):
    r = p42_layout(t, p, c, ck, sh)
    if r: p42_rows.append((r["step"], t, p, c, ck, sh, r))
p42_rows.sort(key=lambda x: x[0])
for ts, t, p, c, ck, sh, r in p42_rows[:5]:
    print(f"8. t={t} p={p:2d} c={c} d={r['d']:3d} {sh:6s} ckpt={'yes' if ck else 'no '}: m={r['m']:3d}, states {r['states']:5.1f} GB, "
          f"activations {r['act']:5.1f} GB, exposed DP {r['exposed']:4.2f} s, step {ts:5.2f} s")
p42_fsdp_small = p42_layout(2, 1, 2, False, "FSDP")
print(f"8. {len(p42_rows)} of 160 candidates fit; e.g. t=2 p=1 c=2 with FSDP fits but exposes {p42_fsdp_small['exposed']:.1f} s of data-parallel traffic per step")
```

Part 1 multiplies on a 4 × 4 square and counts the 672 received numbers. Part 2 plays the overlap of a gather with eight pieces. Part 3 simulates 1F1B and ZB-H1. For $p=8$, $m=32$ and equal times the idle shares are 0.179 and 0.068, for the times 1, 1.2 and 0.8 they are 0.179 and 0.093, exactly as the formulas say. Its last numbers count the microbatches from $F$ to $W$, and not to $B$ as in our timetable. So for ZB-H1 it shows 8 on every stage, of which stage $k$ holds $k$ in the small state. Part 4 finds the best borders of the stages, part 5 the volumes of the context methods and the balance with documents, part 6 the load of the busiest expert and the ratios of the traffic, part 7 the rules for placements, and part 8 the layouts.

### What if the inputs change?

A cost model is most useful when one turns its knobs. The next program uses the functions of the laboratory with other inputs.

```python
# The same cost model with other inputs. Which layout wins, and by how much?
def best_layouts(count, **changes):
    saved = dict(P42)
    P42.update(changes)
    found = []
    for t, p, c, ck, sh in itertools.product((1, 2, 4, 8), (1, 2, 4, 8, 16), (1, 2),
                                             (False, True), ("FSDP", "ZeRO-1")):
        r = p42_layout(t, p, c, ck, sh)
        if r:
            found.append((r["step"], f"t={t} p={p} c={c} {sh}" + " ckpt" * ck))
    P42.clear()
    P42.update(saved)
    return sorted(found)[:count]

cases = (("as above", {}), ("network 25 GB/s", dict(ib=25e9)),
         ("network 100 GB/s", dict(ib=100e9)), ("memory 48 GB", dict(mem=48e9)),
         ("256 sequences per step", dict(gbs=256)),
         ("32,768 tokens, 256 sequences", dict(seq=32768, gbs=256)))
for name, changes in cases:
    text = "; ".join(f"{layout} {s:.2f} s" for s, layout in best_layouts(3, **changes))
    print(f"{name:29s} {text}")

# One-dimensional against two-dimensional tensor parallelism for other token counts.
def received(n, h, t):
    q = math.isqrt(t)
    return 2 * (t - 1) / t * n * h, (q - 1) / q ** 2 * (5 * n * h + 8 * h * h)

for n in (2048, 8192, 32768, 131072):
    row = [received(n, 8192, t) for t in (4, 16, 64)]
    side = 1.5 + 4 * 8192 / n
    print(f"n = {n:6d}: break-even grid side {side:5.2f};  2D / 1D volume",
          " ".join(f"{two / one:.2f}" for one, two in row), "for t = 4, 16, 64")
```

| Change | Best layout | Second |
|---|---|---|
| none | $t=4$, FSDP, 9.30 s | $t=4$, $p=2$, $c=2$, ZeRO-1, 9.88 s |
| network 25 GB/s | $t=4$, $p=2$, $c=2$, ZeRO-1, 9.88 s | $t=8$, ZeRO-1, 10.13 s |
| network 100 GB/s | $t=2$, $c=2$, FSDP, 8.88 s | $t=4$, FSDP, 9.30 s |
| memory 48 GB | $t=8$, FSDP, 10.13 s | $t=4$, $p=8$, $c=2$, ZeRO-1, 10.31 s |
| 32,768 tokens, 256 sequences | $t=8$, $c=2$, FSDP, 10.13 s | $t=8$, $p=2$, $c=2$, FSDP, 11.40 s |

With half the network, FSDP can no longer hide its gathers, and the layout with a pipeline and ZeRO-1 wins, which sends the weights only once per step. With twice the network, smaller tensor groups become possible. With less memory, larger tensor groups or pipelines are needed. So there is no best layout in itself. In an interview, first ask for these four numbers: bandwidth inside and between servers, memory, batch, and length.

The last lines of the program compare one- and two-dimensional tensor parallelism for other numbers of tokens. With 131,072 tokens per microbatch two dimensions need fewer bytes already for four devices (0.92), and with 2,048 tokens not even for 64 (2.06).

## Compare the model with a measurement

### Cut a small network in three ways and take the time

How good is such a cost model? We test it where we can: on one CPU, with Gloo and real processes. A network of 8 blocks with width 256 and MLP width 1,024 trains on 512 rows. One process with one thread needs about 105 ms per step. The program cuts it by data, by matrices, and by layers with 4, 8 and 16 microbatches, on 2 and 4 processes.

The model says: the time of one process divided by the number of processes, plus the exchange, or times $(m+p-1)/m$ for the pipeline. The time of the exchange is measured alone in the same run. There are two controls. One process also trains with small microbatches, to see whether they are less efficient. And 2 or 4 processes do the *complete* step independently at the same time, to see whether they disturb each other. The better model multiplies by both factors.

```python
# Measure training steps of a small network that is cut in three ways, and compare
# them with the cost model. Two controls: small microbatches, and busy neighbours.
import json
import numpy as np

steps = '''
L, h, f, n = 8, 256, 1024, 512                  # blocks, width, MLP width, tokens
torch.manual_seed(0)
start_weights = [(torch.randn(h, f) / f, torch.randn(f, h) / f) for _ in range(L)]
inputs, targets = torch.randn(n, h), torch.randn(n, h)

def one_way(kind, m):
    """Returns a function that does one training step and gives the loss."""
    X, Y, full, before, after = inputs, targets, start_weights, lambda x: x, lambda x: x
    if kind == "data":
        X, Y = X.chunk(world)[rank], Y.chunk(world)[rank]
    if kind == "tensor":
        full = [(a.chunk(world, 1)[rank], b.chunk(world, 0)[rank]) for a, b in full]
        before, after = enter, leave
    if kind == "pipeline":
        full = full[rank * L // world:(rank + 1) * L // world]
    w = [tuple(z.clone().requires_grad_() for z in two) for two in full]
    flat_list = [z for two in w for z in two]

    def layers(x):
        for a, b in w:
            x = x + after(F.gelu(before(x) @ a) @ b)
        return x

    def loss_of(y, target):
        return (y - target).pow(2).sum() / (2 * n)

    def pipeline_step():
        first, last, waiting, pending = rank == 0, rank == world - 1, {}, []
        xs, ys, loss = X.chunk(m), Y.chunk(m), 0.0
        def send(x, to):
            x = x.detach().contiguous()
            pending.append((dist.isend(x, to), x))
        def forward(i):
            x = xs[i] if first else torch.empty(n // m, h)
            if not first:
                dist.recv(x, rank - 1)
                x.requires_grad_()
            y = layers(x)
            if last:
                y = loss_of(y, ys[i])
            else:
                send(y, rank + 1)
            waiting[i] = x, y
        ahead = min(world - 1 - rank, m)
        for i in range(ahead):
            forward(i)
        for i in range(m):
            if ahead + i < m:
                forward(ahead + i)
            x, y = waiting.pop(i)
            g = None
            if last:
                loss += y.item()
            else:
                g = torch.empty(n // m, h)
                dist.recv(g, rank + 1)
            y.backward(g)
            if not first:
                send(x.grad, rank - 1)
        for work, _ in pending:
            work.wait()
        return loss

    def step():
        loss = 0.0
        if kind == "pipeline":
            loss = pipeline_step()
        else:                                   # m > 1: accumulate gradients
            for x, y in zip(X.chunk(m), Y.chunk(m)):
                part = loss_of(layers(x), y)
                part.backward()
                loss += part.item()
        if kind == "data":
            flat = torch.cat([z.grad.flatten() for z in flat_list])
            dist.all_reduce(flat)
            for z, g in zip(flat_list, flat.split([z.numel() for z in flat_list])):
                z.grad = g.view_as(z)
        with torch.no_grad():
            for z in flat_list:
                z -= 0.1 * z.grad
                z.grad = None
        return loss
    return step

def slowest_median(action, repeat, skip):
    times = torch.zeros(repeat)
    for i in range(skip + repeat):
        dist.barrier()
        begin = time.perf_counter()
        result = action()
        if i >= skip:
            times[i - skip] = time.perf_counter() - begin
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    return times.median().item(), result

report = {}
for name in os.environ["PLAN"].split():
    kind, m = name.split(":")
    report[name] = slowest_median(one_way(kind, int(m)), 6, 2)
if world > 1:
    for name, size in (("activation", n * h), ("gradients", 2 * L * h * f)):
        buffer = torch.zeros(size)
        report[name] = slowest_median(lambda: dist.all_reduce(buffer) and None, 9, 3)
if rank == world - 1:
    print("RESULT" + json.dumps(report))
'''
plans = {1: "alone:1 alone:4 alone:8 alone:16"}
plans[2] = plans[4] = "alone:1 data:1 tensor:1 pipeline:4 pipeline:8 pipeline:16"
starts, runs = 3, {}
for _ in range(starts):
    for world, plan in plans.items():
        out, _ = run_ranks(steps, world, limit=60, PLAN=plan)
        for name, (seconds, loss) in json.loads(out[-1].split("RESULT")[1]).items():
            runs.setdefault((world, name), []).append((seconds * 1e3, loss))
ms = {key: np.median([t for t, _ in v]) for key, v in runs.items()}
one, reference = ms[1, "alone:1"], runs[1, "alone:1"][0][1]
print("one process, 1, 4, 8, 16 microbatches:",
      " ".join(f"{ms[1, f'alone:{m}']:.1f}" for m in (1, 4, 8, 16)), "ms")
print("the same step in 2 and in 4 processes at once:",
      f"{ms[2, 'alone:1']:.1f} and {ms[4, 'alone:1']:.1f} ms")
print("way          ranks  measured ms (range)    model   ratio   with controls  ratio")
worst = 0.0
for (world, name), v in runs.items():
    if world == 1 or ":" not in name or name.startswith("alone"):
        continue
    kind, m = name.split(":")
    t, m = np.array([t for t, _ in v]), int(m)
    crowd = ms[world, "alone:1"] / one                  # slower beside neighbours
    small = ms[1, f"alone:{m}"] / one                   # slower in small pieces
    extra, stretch = 0.0, 1.0
    if kind == "data":
        extra = ms[world, "gradients"]
    if kind == "tensor":
        extra = 2 * 8 * ms[world, "activation"]         # one per block and direction
    if kind == "pipeline":
        stretch = (m + world - 1) / m
        worst = max(worst, max(abs(l - reference) / reference for _, l in v))
    model = one / world * stretch + extra
    better = one / world * stretch * crowd * small + extra
    print(f"{name:12s} {world:5d}  {np.median(t):7.1f} ({t.min():.1f}-{t.max():.1f})"
          f"{model:10.1f} {np.median(t) / model:7.2f} {better:12.1f}"
          f" {np.median(t) / better:10.2f}")
print(f"largest relative difference of a pipeline loss from one process: {worst:.0e}")
```

We called the program six times, and each call uses the median of three starts. Other programs ran on the machine in some of the calls. The table shows the median over the six calls, and in brackets the smallest and the largest.

| Way | Processes | Measured, ms | Simple model, ms | Measured / model | With both controls |
|---|---|---|---|---|---|
| Data | 2 | 64 (60–70) | 58 | 1.06 | 1.06 (1.00–1.20) |
| Tensor | 2 | 64 (59–70) | 56 | 1.10 | 1.06 (1.00–1.13) |
| Pipeline, 4 microbatches | 2 | 74 (70–77) | 65 | 1.10 | 0.96 (0.94–1.04) |
| Pipeline, 8 | 2 | 74 (71–93) | 59 | 1.25 | 1.02 (0.74–1.26) |
| Pipeline, 16 | 2 | 91 (82–102) | 56 | 1.56 | 1.13 (0.95–1.33) |
| Data | 4 | 48 (41–59) | 38 | 1.28 | 1.18 (0.63–1.40) |
| Tensor | 4 | 55 (39–72) | 37 | 1.47 | 1.12 (1.00–1.82) |
| Pipeline, 4 | 4 | 60 (54–76) | 46 | 1.32 | 1.07 (0.71–1.24) |
| Pipeline, 8 | 4 | 62 (49–74) | 36 | 1.57 | 1.32 (0.62–1.58) |
| Pipeline, 16 | 4 | 65 (51–81) | 31 | 2.08 | 1.28 (0.84–1.70) |

*More microbatches did not make the pipeline faster.* The bubble formula promises 65, 59 and 56 ms for two processes. We measured 74, 74 and 91. The control gives the main reason. One process alone needs about 105 ms with one large batch and about 145 ms with 16 small ones, since small matrices and many small steps of the program cost more. The bubble shrinks, and the work grows.

*With two processes the corrected model fits within about 13% in the median.* With four it is still 7 to 32% too optimistic, and the spread between the calls is large. We have not isolated the reasons. Candidates are the variation of the stage times, which we studied above, and processor cores of different speed in this machine.

The numbers say nothing about GPUs. The exchange here is a copy in memory, and the matrices are tiny. But the way of working is the same. Measure the time of one device with the *small* microbatch. Measure the exchange alone. Then see what is left unexplained, and do not trust a plan whose rest is larger than the differences between the candidates.

## Recent systems

### Research state, 2024–2026

**What large trainings used.** Llama 3 (2024): tensor, context by all-gather, interleaved pipeline and FSDP, on up to 16,384 GPUs. DeepSeek-V3 (2024): 16 pipeline stages with DualPipe, expert groups of 64 GPUs in 8 servers, ZeRO-1 for the data dimension, and no tensor parallelism. The report calls the latter costly and says that a careful use of memory made it unnecessary. DeepSeek-V4 (2026) still uses the adjusted DualPipe idea and context parallelism that respects its compressed keys.

**Weights or activations?** Two reports of late 2026 move away from pipelines for mixtures of experts. We have described generalized tensor parallelism. DModel ([Wang et al., 2026, preprint](https://arxiv.org/abs/2612.15224)) combines FSDP, expert and context parallelism, with a common plan for all transfers. The authors report 97.7% weak scaling from 256 to 1,024 GPUs. Olmo-core went in the other direction for its experts: [Tao et al. (2026, preprint)](https://arxiv.org/abs/2611.18956) replaced FSDP by ordinary data parallelism with expert and pipeline parallelism. Their note is worth remembering: overlapping communication can slow the simultaneous calculation by more than it saves. The reports measure different models, machines and competitors, so their factors cannot be compared.

**Communication inside the kernels.** Instead of a collective before and a matrix product after it, one kernel does both, and some of its threads copy while others calculate. Examples are LigerMoE ([Kolehmainen et al., 2026, preprint](https://arxiv.org/abs/2612.13720)) for experts, Lightning Context Parallel ([Aryan V S et al., 2026, preprint](https://arxiv.org/abs/2612.04363)) for attention on up to eight GPUs, and FuseFlow ([Zhang et al., 2026, preprint](https://arxiv.org/abs/2612.16414)) for tensor parallelism in inference.

**Fewer foreign tokens.** Tokens choose their experts in patterns. [Gulhane et al. (2026, preprint)](https://arxiv.org/abs/2610.09372) put experts that are often chosen together on the same GPU and send tokens to the place where their next experts are. The authors report up to 1.41 times faster steps without changing the choice. Note the conflict with our practice question above: experts of one topic on one device save traffic and hurt the balance. Another way changes the model: [Sun and Waleffe (2026, preprint)](https://arxiv.org/abs/2608.28511) use fewer layers with experts, and larger ones.

**Sequences of different lengths.** NSP ([Wang et al., 2026, preprint](https://arxiv.org/abs/2609.22755)) lets groups of different size overlap on the same GPUs. PanPipe ([Zhang et al., 2026, preprint](https://arxiv.org/abs/2612.40826)) uses pieces of one long sequence as the microbatches of a pipeline.

**Optimizers that need whole matrices,** such as Muon, do not fit tensor parallelism, since each rank has only a piece. Chapter 41 treats this question for shards. Muon-LoGo ([Shen and Li, 2026, preprint](https://arxiv.org/abs/2611.39929)) decides for each matrix whether the pieces must be brought together.

**What remains open?** The cost models assume fixed times, even experts and a quiet network. Our two simulations show how much the first two matter. Which layout is best for a model with several kinds of attention, experts and changing lengths is still found by trial. And most numbers of this section come from the authors of the respective system.

## Implementation laboratory

The last large program collects the core of the chapter once more in one process: the tensor-parallel MLP and attention against the uncut versions, the vocabulary loss with unequal shards and padding, the schedules GPipe, 1F1B and interleaved with a backward pass that takes twice as long, ring attention with zigzag, and the dispatch to experts with a capacity.

```python
import torch, torch.nn.functional as F, math
torch.manual_seed(0); torch.set_default_dtype(torch.float64)

# 1. Tensor-parallel MLP (column then row) and attention (heads), t = 4.
n, h, t = 64, 32, 4
X, A, B = torch.randn(n, h), torch.randn(h, 4 * h), torch.randn(4 * h, h)
ref = F.gelu(X @ A) @ B
partials = [F.gelu(X @ Ai) @ Bi for Ai, Bi in zip(A.chunk(t, 1), B.chunk(t, 0))]   # no communication in between
print("TP MLP error:", (sum(partials) - ref).abs().max().item(), "(one all-reduce of an n x h tensor)")
bad = F.gelu(sum(X_i @ A_i for X_i, A_i in zip(X.chunk(t, 1), A.chunk(t, 0))))      # row-split first: needs all-reduce before GELU
print("row-parallel A needs communication before GELU; skipping it gives error:",
      (sum(F.gelu(X_i @ A_i) for X_i, A_i in zip(X.chunk(t, 1), A.chunk(t, 0))) - bad).abs().max().item())

a, dh, S = 8, 4, 16
Wq, Wk, Wv, Wo = torch.randn(h, a * dh), torch.randn(h, a * dh), torch.randn(h, a * dh), torch.randn(a * dh, h)
x = torch.randn(S, h)
def attn(x, Wq, Wk, Wv, Wo, heads):
    q, k, v = ((x @ W).view(S, heads, dh).transpose(0, 1) for W in (Wq, Wk, Wv))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return o.transpose(0, 1).reshape(S, heads * dh) @ Wo
ref = attn(x, Wq, Wk, Wv, Wo, a)
tp = sum(attn(x, Wq_i, Wk_i, Wv_i, Wo_i, a // t) for Wq_i, Wk_i, Wv_i, Wo_i in
         zip(Wq.chunk(t, 1), Wk.chunk(t, 1), Wv.chunk(t, 1), Wo.chunk(t, 0)))
print("TP attention (heads split) error:", (tp - ref).abs().max().item())

# 2. Simulate vocabulary-parallel cross-entropy without gathering the logits.
# Each nonempty storage shard has a prefix of valid classes, possibly length zero.
# The labels use contiguous IDs across the valid prefixes. An ignored row returns zero.
def sharded_cross_entropy(shards, valid_widths, labels, ignore_index=-100):
    vocab_size = sum(valid_widths)
    if vocab_size == 0:
        raise ValueError("the vocabulary must contain at least one class")
    supervised = labels != ignore_index
    if ((labels[supervised] < 0) | (labels[supervised] >= vocab_size)).any():
        raise ValueError("target is outside the vocabulary")

    masked_shards = [
        logits.masked_fill(torch.arange(logits.shape[1], device=logits.device) >= width,
                           -torch.inf)
        for logits, width in zip(shards, valid_widths)
    ]
    local_maxima = [logits.detach().amax(dim=1) for logits in masked_shards]
    maximum = torch.stack(local_maxima).amax(dim=0)                 # max all-reduce
    shifted = [logits - maximum[:, None] for logits in masked_shards]
    mass = sum(logits.exp().sum(dim=1) for logits in shifted)        # sum all-reduce

    target = torch.zeros_like(maximum)
    offset = 0
    for logits, width in zip(shifted, valid_widths):
        owns_target = supervised & (labels >= offset) & (labels < offset + width)
        local_index = (labels - offset).clamp(0, logits.shape[1] - 1)
        selected = logits.gather(1, local_index[:, None]).squeeze(1)
        target = target + torch.where(owns_target, selected, 0.)    # sum all-reduce
        offset += width
    return torch.where(supervised, mass.log() - target, 0.)


V, T = 1000, 50
Z, y = torch.randn(T, V) * 3, torch.randint(0, V, (T,))
shards = Z.chunk(t, dim=1)
valid_widths = [shard.shape[1] for shard in shards]
torch.testing.assert_close(sharded_cross_entropy(shards, valid_widths, y),
                           F.cross_entropy(Z, y, reduction="none"))

# Unequal valid widths; the last shard contains only padding. Dummy scores dominate
# if the mask is lost. The second row tests a common offset that defeats logsumexp-z_y.
shards = (
    torch.tensor([[0.], [1e20], [3.]], dtype=torch.float64, requires_grad=True),
    torch.tensor([[0.7, 1.1, 50.], [1e20, 1e20, 1e30], [2., 4., 50.]],
                 dtype=torch.float64, requires_grad=True),
    torch.full((3, 2), 1e30, dtype=torch.float64, requires_grad=True),
)
valid_widths = (1, 2, 0)
labels = torch.tensor([2, 0, -100])
actual = sharded_cross_entropy(shards, valid_widths, labels)
dense = torch.cat([shard[:, :width] for shard, width in zip(shards, valid_widths)], dim=1)
expected = F.cross_entropy(dense, labels, reduction="none")
torch.testing.assert_close(actual, expected)
torch.testing.assert_close(actual[1], actual.new_tensor(np.log(3)))
for grad, reference in zip(torch.autograd.grad(actual.sum(), shards),
                           torch.autograd.grad(expected.sum(), shards)):
    torch.testing.assert_close(grad, reference)
ignored = sharded_cross_entropy(shards, valid_widths, torch.full_like(labels, -100))
torch.testing.assert_close(ignored, torch.zeros_like(ignored))
print("Vocabulary-parallel losses and gradients match the dense reference.")

# 3. Pipeline schedules: unit forward time 1, backward time 2; simulate and measure the bubble.
def simulate(p, m, sched, v=1):
    """Event simulation of synchronous pipeline schedules; returns (bubble fraction, max in-flight microbatches at stage 0)."""
    tf, tb = 1.0 / v, 2.0 / v
    # build per-device op order as lists of (kind, microbatch, chunk)
    orders = []
    for d in range(p):
        if sched == "gpipe":
            ops = [("F", i, 0) for i in range(m)] + [("B", i, 0) for i in reversed(range(m))]
        elif sched == "1f1b":
            w = min(p - d - 1, m); ops = [("F", i, 0) for i in range(w)]
            fi, bi = w, 0
            while bi < m:
                if fi < m: ops.append(("F", fi, 0)); fi += 1
                ops.append(("B", bi, 0)); bi += 1
        else:  # interleaved: forward all chunks in groups of p microbatches, then backward in reverse (GPipe-style per group)
            ops = [("F", i, c) for g in range(0, m, p) for c in range(v) for i in range(g, min(g + p, m))]
            ops += [("B", i, c) for g in reversed(range(0, m, p)) for c in reversed(range(v)) for i in reversed(range(g, min(g + p, m)))]
        orders.append(ops)
    done, ptr, clock = {}, [0] * p, [0.0] * p
    stage = lambda d, c: c * p + d                                                  # virtual stage index
    nst = p * v
    progress = True
    while progress:
        progress = False
        for d in range(p):
            if ptr[d] == len(orders[d]): continue
            kind, i, c = orders[d][ptr[d]]; s = stage(d, c)
            if kind == "F": dep = done.get(("F", i, s - 1)) if s > 0 else 0.0
            else: dep = done.get(("B", i, s + 1)) if s < nst - 1 else done.get(("F", i, s))
            if dep is None: continue
            start = max(clock[d], dep); clock[d] = start + (tf if kind == "F" else tb)
            done[(kind, i, s)] = clock[d]; ptr[d] += 1; progress = True
    total = max(clock); useful = m * (tf + tb) * v
    inflight, peak = 0, 0
    for kind, i, c in orders[0]:
        inflight += 1 if kind == "F" else -1; peak = max(peak, inflight)
    return 1 - useful / total, peak
for p_, m_ in ((4, 8), (8, 32)):
    for sched, v in (("gpipe", 1), ("1f1b", 1), ("interleaved", 2)):
        bub, peak = simulate(p_, m_, sched, v)
        print(f"p={p_} m={m_} {sched:11s}: bubble {bub:.3f} (theory {(p_ - 1) / (v * m_ + p_ - 1):.3f}), "
              f"max in-flight at stage 0: {peak}{' chunk-microbatches' if v > 1 else ''}")

# 4. Ring attention with zigzag partitioning: exact, and balanced under a causal mask.
c, Sq, d = 4, 64, 8
q, k, v = torch.randn(Sq, d), torch.randn(Sq, d), torch.randn(Sq, d)
ref = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
chunks = torch.arange(Sq).chunk(2 * c)
owned = [torch.cat([chunks[i], chunks[2 * c - 1 - i]]) for i in range(c)]          # zigzag: early + late chunk
out, work = torch.empty_like(q), []
for r in range(c):
    qi = owned[r]; mx = torch.full((len(qi),), -math.inf); l = torch.zeros(len(qi)); acc = torch.zeros(len(qi), d); pairs = 0
    for step in range(c):                                                            # KV block of rank (r - step) arrives
        kj = owned[(r - step) % c]
        s = q[qi] @ k[kj].T / math.sqrt(d); mask = qi[:, None] >= kj[None, :]
        pairs += mask.sum().item(); s = s.masked_fill(~mask, -math.inf)
        mn = torch.maximum(mx, s.max(1).values); p_ = (s - mn[:, None]).exp().nan_to_num(0.)
        corr = (mx - mn).exp().nan_to_num(0.); l = l * corr + p_.sum(1); acc = acc * corr[:, None] + p_ @ v[kj]; mx = mn
    out[qi] = acc / l[:, None]; work.append(pairs)
contig = [sum(min(qq + 1, Sq) for qq in range(r * Sq // c, (r + 1) * Sq // c)) for r in range(c)]
print("ring attention error:", (out - ref).abs().max().item(), "| unmasked pairs per rank, zigzag:", work, "contiguous:", contig)

# 5. Expert parallelism: top-2 dispatch to 8 experts on 4 devices with capacity factor 1.25.
E, devs, k_, Tt, C = 8, 4, 2, 4096, 1.25
logits = torch.randn(Tt, E) + torch.linspace(0, 1.0, E)                            # mildly skewed router
top = logits.topk(k_, 1).indices
load = torch.bincount(top.flatten(), minlength=E)
cap = int(C * k_ * Tt / E)
dropped = (load - cap).clamp(min=0).sum().item()
remote = sum(1 for tok in range(Tt) for e in top[tok].tolist() if e // (E // devs) != tok * devs // Tt)
print(f"expert loads {load.tolist()} (capacity {cap}): {dropped} of {k_ * Tt} assignments dropped; "
      f"{remote / (k_ * Tt):.0%} of assignments cross devices")
```

**Measured results.** The cut MLP and the cut attention agree with the uncut ones up to about $10^{-13}$ in FP64. If GELU is applied to the partial products before the sum, the error is 11. The losses over the cut vocabulary agree with PyTorch, also for the shard that contains only padding.

| Schedule | Idle share | Most microbatches in the first stage |
|---|---|---|
| $p=4$, $m=8$: GPipe, 1F1B | 0.273, 0.273 | 8, 4 |
| the same, interleaved with $v=2$ | 0.158 | 16 half ones |
| $p=8$, $m=32$: GPipe, 1F1B | 0.179, 0.179 | 32, 8 |
| the same, interleaved with $v=2$ | 0.099 | 64 half ones |

All shares agree with the formulas. The interleaved order in this program is a simplified one in the style of GPipe, and not that of Megatron. So its number of waiting microbatches is higher than in a real system.

Ring attention with zigzag agrees with the full attention up to $7\times10^{-16}$. Each rank has 520 pairs, against 136, 392, 648 and 904 with contiguous pieces. In the last part the router prefers some experts slightly. The loads lie between 483 and 1,748 at a capacity of 1,280, so 658 of 8,192 assignments are dropped, 8%. 75% of the assignments go to another device, as expected for four devices and a choice that does not know the place of the token.

## Interview questions with model answers

**"Explain Megatron tensor parallelism for an MLP."** The first matrix is cut by columns and the second by rows. Each device calculates its columns of the first product completely, applies the activation function to them, and multiplies them with its rows of the second matrix. This gives partial results of the full shape, and one all-reduce adds them. In the backward pass one more all-reduce adds the gradients of the input. Attention is cut by heads in the same way. So a layer has two all-reduces in each direction.

**"Why is tensor parallelism kept within a node?"** The exchange lies between two matrix products that depend on each other, so everybody waits for it, several times in every layer. The ratio of its time to the calculation is about $2(t-1)F/(9h\thinspace\mathrm{BW})$. For $h=8192$, eight devices and 300 TFLOP/s this is 0.13 with NVLink and 1.14 over a card with 50 GB/s. A larger batch does not improve it. Only wider layers, a faster connection or a cleverer overlap do.

**"What is the pipeline bubble, and how do you reduce it?"** It is the time in which stages wait because the pipeline fills and drains, $(p-1)/(m+p-1)$ of the total time for equal stages. One reduces it with more microbatches, with interleaved groups of layers, which divide it by about $v$, or with zero-bubble schedules, which fill it with gradients of weights. 1F1B does *not* reduce it. It limits the memory of the first stage to $p$ microbatches. And I would add that the formula assumes constant times. If they vary, 1F1B also loses time in the steady state.

**"How does ring attention stay exact?"** Each device keeps for every query the largest score so far, the sum of the weights relative to it, and the weighted sum of the values. A new block is merged by scaling both sides to the common maximum. The division comes only at the end. So the result is that of the complete softmax, in any order of the blocks. In the backward pass the blocks travel a second time and collect their gradients.

**"Why zigzag partitioning?"** Under a causal mask late tokens see more keys. With contiguous pieces the last of $c$ ranks has nearly twice the average work. If each rank gets one early and one late piece, all have the same number of pairs. It balances the attention for one long document. For several documents in a sequence it does not.

**"What limits expert parallelism?"** Three things. The traffic: each token vector travels to $k$ experts and back, and again in the backward pass. The balance: all wait for the device with the most tokens. And the size of the matrix products: with many small experts each gets few tokens. The traffic can be hidden if the experts are wide enough, since the ratio is $\rho F/(2f_e\mathrm{BW})$. Remedies are fewer foreign servers per token, FP8 for the transport, overlap with another microbatch, balancing of the router, and a good placement.

**"How would you lay out 1,024 GPUs to train a 70B dense model?"** I first ask for the memory per GPU, both bandwidths, the length of the sequences and the global batch. Then I keep tensor parallelism inside a server, with degree 4 or 8. The states are divided by FSDP or by a short pipeline with ZeRO-1. Context parallelism comes in for long sequences. I check that activations fit and that the pipeline has many more microbatches than stages. Under the assumptions of this chapter $t=4$ with FSDP comes out best, and with half the network bandwidth a pipeline with two stages does. I would measure the best two or three.

**"Compare tensor parallelism and pipeline parallelism. When do you combine them?"** *(Reported: Mistral AI, technical screen, PracHub, 2026, in our wording.)* Tensor parallelism cuts each matrix. It exchanges activations in every layer, needs fast links, and divides weights, work and, with sequence parallelism, activations. It also makes a single answer faster in inference. Pipeline parallelism cuts between layers. It sends one array per border and microbatch, so slow links are enough. But it has a bubble, it needs balanced stages, it does not reduce the activations of the first stage, and it does not shorten the time for one token. One combines them when a model does not fit into one server: tensor inside, pipeline between.

**"What do all-reduce, all-gather, reduce-scatter and all-to-all do in a tensor- and expert-parallel model?"** *(Part of a reported question: Amazon, onsite for applied scientists, PracHub, 2025, in our wording. The original also asks for the main kinds of parallelism and why column and row cuts alternate.)* An all-reduce adds the partial outputs after the row cut. With sequence parallelism it is split: a reduce-scatter leaves everyone with the sum for its own tokens, and an all-gather collects all tokens before the next column cut. An all-to-all carries tokens to their experts and back. It also changes a cut by tokens into a cut by heads. Columns and rows alternate because the output of the one is exactly the input that the other needs.

**"What is the difference between sequence parallelism and context parallelism?"** In Megatron's language, sequence parallelism cuts the tokens only *between* the parallel parts, for the norms and the residual connection. In attention each device still sees all tokens, for some heads. Context parallelism cuts the tokens everywhere, so attention needs an exchange of keys and values. Many papers use the first name for the second thing.

## Hard interview questions with worked answers

These questions ask for volumes, shares of time and reasons. State the assumptions first: which direction is counted, one step or only the forward pass, equal stages or not.

**Q1 (math). "How much does tensor parallelism communicate per Transformer layer, and how long does it take?"** There are two all-reduces of the activations in the forward pass, after the output projection of the attention and after the second matrix of the MLP, and two in the backward pass. Take $h=8192$, 4,096 tokens and one sequence in BF16. Each array has 67 MB. In a ring over 8 GPUs each sends $2\cdot\frac78$ of it, 117 MB, which takes 0.26 ms at 450 GB/s. Four of them take 1.04 ms. The calculation is $72nh^2$ operations for forward and backward without the attention scores. At 40% of $10^{15}$ per second on 8 GPUs this takes 6.2 ms. So the exchange adds 17%, unless it is overlapped. The number of tokens cancels, so larger microbatches do not help. Over a network with a ninth of the bandwidth the exchange would take 9.4 ms, longer than the calculation.

**Q2 (depth). "What does sequence parallelism add to tensor parallelism?"** With plain tensor parallelism all $t$ devices store the complete activations between the parallel parts, the inputs of the norms and the dropout masks. These are 10 of the 34 units of a classical layer, and they do not shrink with $t$. Sequence parallelism gives each device only $1/t$ of the tokens there. The all-reduce at the end of a parallel part becomes a reduce-scatter, and an all-gather stands before the next one. Together these have the bytes of the all-reduce. All 34 units are now divided by $t$. *Follow-up: is it really free?* Almost. The column-parallel matrix needs the gathered input once more for its gradient. If one stores only the own share, one must gather it a second time in the backward pass. So there are five half exchanges instead of four, 5/4 of the bytes. The second gather can be hidden behind the calculation of the input's gradient.

**Q3 (math). "Give the pipeline bubble fraction for GPipe and 1F1B, and the effect of interleaving."** Both have the idle share $(p-1)/(m+p-1)$ for equal and constant stage times. For $p=8$ this is 18% with 32 microbatches and 5.2% with 128. They differ in memory: $m$ microbatches in the first stage against $p$. With $v$ groups of layers per device the share becomes $(p-1)/(vm+p-1)$, for $v=4$ and $m=32$ again 5.2%, at the price of $v$ times as many messages. *Follow-up: are the two really equally fast?* Only with constant times. In our simulation with 10% spread and 512 microbatches GPipe idles 2.7% and 1F1B 7.3%, because 1F1B has no reserve between neighbouring stages.

**Q4 (depth). "Ring attention or Ulysses for context parallelism?"** The ring keeps the queries and passes keys and values around. Its traffic per device is about $2sh_{\mathrm{kv}}$ numbers, however many devices there are. But it can hide behind the calculation, and the number of devices is not limited. Ulysses regroups the data by heads with an all-to-all. Its traffic per device falls like $1/c$, and any attention kernel and mask works unchanged. But the degree is limited by the number of key–value heads, and the exchange is exposed. I would take Ulysses inside a server, where an all-to-all is fast, and a ring or an all-gather between servers for more devices. For short pieces with grouped heads a simple all-gather may be the best choice.

**Q5 (math). "Show that splitting an MLP column-wise then row-wise across devices gives the same result as the unsplit MLP."** Write $A=[A_1,\dots,A_t]$ by columns and $B$ as a stack of row blocks $B_1,\dots,B_t$ of the matching sizes. Then $XA=[XA_1,\dots,XA_t]$. The function $\phi$ acts on each number, so $\phi(XA)=[\phi(XA_1),\dots,\phi(XA_t)]$. The product of a row of blocks with a stack of blocks is the sum $\sum_i\phi(XA_i)B_i$. Each device calculates one term. The proof fails if $\phi$ mixes columns, like a softmax or a normalization over the width. For a gated MLP the function is a product of two arrays number by number, so both must be cut in the same places.

**Q6 (debugging). "A 3D-parallel job hangs at the first step without an error. What are the likely causes?"** Some rank does not make the same calls as the others in one of its groups. At the first step I think of setup errors: groups created in a different order, a different configuration on one rank, a shape or number format that differs between the sender and the receiver of a pipeline, two neighbours that both send first, or a branch such as `if rank == 0` that contains a collective. I collect the stacks of all ranks with `py-spy` and the last collectives with the Flight Recorder, sorted by group. The rank that is somewhere else is the interesting one. Then I repeat it with two devices per cut and switch the cuts on one at a time. Short time limits help during the search.

**Q7 (math). "Derive the bubble of zero-bubble pipeline schedules and explain why ZB-H1 needs no more memory than 1F1B."** Split the backward pass into $B$, the gradient of the input, and $W$, the gradients of the weights. In 1F1B a stage hands the gradient on only after both. This gives the bubble $(p-1)(T_F+T_B+T_W)$. ZB-H1 hands it on after $B$, and stage $k$ postpones its $W$ jobs by $k$ microbatches. The last stage has then done $m-p$ of the $W$ jobs when its last $B$ ends. The remaining path to stage 0 takes $(p-1)T_B$ and one $W$. The sum minus the useful work is $(p-1)(T_F+T_B-T_W)$, a third for equal times. *Memory:* a microbatch that waits only for $W$ needs just the inputs of the linear layers and the gradients of their outputs. Stage $k$ has $p-k$ full microbatches and $k$ of these smaller ones, never more than $p$ full ones. *Follow-ups:* ZB-H2 has the bubble $(p-1)(T_F+T_B-2T_W)$ with $2p-1$ microbatches. The norm for clipping forces all stages to wait once per step, so it must be checked afterwards. And zero bubble means filled time. The work is the same.

**Q8 (depth). "Your tensor-parallel all-gather is exposed between two GEMMs. How do you hide it, and what does it cost?"** With sequence parallelism each device already has a share of the input. It multiplies this share while the others travel in a ring, and so on piece by piece. The time becomes $\max(T_{\mathrm{comp}},T_{\mathrm{comm}}+T_{\mathrm{comp}}/t)$ instead of the sum. For $t=8$ and a ratio of 1.14 this is 1.265 instead of 2.14, and up to a ratio of 7/8 everything is hidden. The costs are $t$ smaller products, which use the GPU less well, and copies that compete for memory bandwidth and perhaps for processors. The alternative is to cut the batch into two halves, one of which calculates while the other communicates, as in Domino.

**Q9 (math). "When does ring attention across nodes cost nothing, and when would you use all-gather or Ulysses instead?"** One step calculates $4L^2h$ operations for $L=s/c$ tokens and moves $2Lh_{\mathrm{kv}}$ numbers. In BF16 the transfer is hidden for $L\ge Fh_{\mathrm{kv}}/(\mathrm{BW}\thinspace h)$. This is 1,000 tokens per rank with 8 query heads per key head, 400 TFLOP/s and 50 GB/s. This holds for full blocks. With a causal mask and zigzag each step has only half of the pairs, so the limit is 2,000. With contiguous pieces the last rank has full blocks, but it works twice as long. All-gather moves the same bytes without hiding them. It is simpler and good for complicated masks. Ulysses moves less for many devices, 0.15 against 0.52 GB for 131,072 tokens on 32 ranks in our example, but only up to the number of key–value heads.

**Q10 (math). "Will expert-parallel all-to-all be hidden behind expert computation on your cluster?"** For each foreign assignment $h$ numbers go there and back. With FP8 and BF16 these are $3h$ bytes. The expert needs $6hf_e$ operations. So the ratio of the times is $\rho F/(2f_e\mathrm{BW})$. With $f_e=2048$, 400 TFLOP/s, 50 GB/s and $\rho=7/8$ it is 1.71. No overlap can hide this. If each token visits fewer servers and $\rho$ falls to 0.4, it is 0.78. Inside a server with 400 GB/s it is 0.21. In addition the busiest expert is late. Even with an even router it has about $\sqrt{2\mu\ln E}$ assignments more than the mean $\mu$, 15% for 64 experts and $\mu=256$. With tokens that belong to common texts it is much more.

**Q11 (depth). "Express Megatron tensor parallelism and sequence parallelism as placements, and say what a compiler must insert."** The input is replicated and the first matrix is cut by columns: R × S1 gives S1. The activation function keeps S1. The second matrix is cut by rows: S1 × S0 gives a partial result, P. Now a reduction is necessary before anything nonlinear. For plain tensor parallelism the compiler inserts an all-reduce, P to R. For sequence parallelism it inserts a reduce-scatter, P to S0 over the tokens, and before the next layer an all-gather, S0 to R. In the backward pass the gradient of the replicated input is P and needs the mirror image. The compiler guarantees the right result for *any* choice. The choice of the placements decides the cost.

**Q12 (design). "Choose a layout for a 70B dense model on 1,024 GPUs with 8,192-token sequences."** I begin with limits. The states need 1,120 GB, and one sequence leaves 228 GB of activations without recomputation. So a GPU with 80 GB needs $tc\ge4$ or recomputation. Tensor parallelism stays inside the server, $t\le8$. FSDP gathers the weights for each microbatch. At 50 GB/s this is hidden only if each GPU has enough work. With $t=2$ and $c=2$, 8.3 s per step remain visible. A pipeline needs many microbatches, and with 1,024 sequences there are few. In the model of this chapter $t=4$ with FSDP needs 9.3 s, $t=4$, $p=2$, $c=2$ with ZeRO-1 9.9 s, and $t=8$ 10.1 s. These differences are smaller than the errors of the model. So I would measure these three, starting with the efficiency of the matrix products at $t=8$ and the real speed of the gathers.

**Q13 (depth). "You double the pipeline stages, and the first stage still runs out of memory. Explain, and give three remedies."** The weights per stage are halved. But the first stage holds $p$ microbatches of $L/p$ layers each. The product is always $L$ layers. With interleaving it is even a little more. Remedies: divide each activation, by sequence parallelism or context parallelism. Store less, by recomputing or by moving activations to the host. Or take a schedule whose microbatches live shorter. The group behind the zero-bubble schedules reports half of the memory of 1F1B for such a schedule. Smaller microbatches also help, since $m$ does not enter.

**Q14 (coding). "Write the vocabulary-parallel cross-entropy with its communication, and say what can go wrong."** Per position: the local maximum, a max all-reduce, subtract, exponentiate, the local sum, and the shifted target logit on its owner or zero. Then a sum all-reduce of these two numbers, and $\log s-u$. Possible errors: filled columns enter the maximum or the sum. The index of the target is not shifted by the start of the range. The maximum is not detached. The loss is calculated as $m+\log s-z_y$, which loses digits for large logits. Rows without labels are counted in the mean, or each rank divides by its own count. And with label smoothing the mean over the vocabulary is taken only locally. I would test with a target on every shard, unequal shards, a shard with only filled columns, and logits of $10^{20}$.

**Q15 (math). "A mixture of experts has even popularity over a day, yet the busiest expert has 70% more than the average in a batch of 65,536 tokens. Is this possible by chance?"** Not if the tokens choose independently. With 8 of 64 experts each has a mean of 8,192, and the expected excess of the largest is about $\sqrt{2\cdot8192\cdot\ln64}=261$, or 3%. But tokens of one text choose alike. If the batch has only 128 texts, the effective number of independent choices is nearer to 128 than to 65,536. In our simulation with 16 topics the excess was 68%. A stronger balancing loss does not cure this. More different texts per batch, larger expert groups and a placement that separates related experts do.

**Q16 (design). "One sequence has a million tokens. Which cuts do you use, and in which order?"** The activations decide. For the 70B model one token leaves 348 kB per layer, so a million tokens leave 28 TB in 80 layers, and 1.3 TB with recomputation of every layer, if only the inputs are kept. So I need a high degree of context parallelism, for example 64 ranks, plus recomputation: 20 GB per rank for the inputs. Each rank has 16,000 tokens, far above the limit for a hidden ring. Zigzag balances the causal mask. Tensor parallelism with sequence parallelism divides further inside the server. The microbatch is one sequence and the global batch is small, so a long pipeline would have a large bubble. The weights are sharded by FSDP over the context ranks, which have different tokens and the same weights. I would also ask whether the model really uses dense attention, since sparse and linear kinds need other exchanges.

**Q17 (debugging). "With tensor parallelism of 4 the loss of step 0 equals that of one GPU, but after 100 steps it is worse. How do you search?"** The forward pass is right, so I suspect the backward pass or the update. I compare the gradients of step 0 in FP64 without dropout, layer by layer from the output to the input. If the error begins below a certain layer, its sum for the input's gradient is missing. If all gradients of one kind are too large by a factor of 4 or 2, there is one sum too many, or the loss was scaled wrongly. If only the norms differ, their gradients were not added under sequence parallelism. If all gradients agree, I look at the clipping: the norm must count sharded weights once and replicated ones once. Then come the initialization of the shards and the random numbers of the dropout.

**Q18 (depth). "When is two-dimensional tensor parallelism better than Megatron's?"** Megatron sends the activations, $2\frac{t-1}t nh$ numbers forward per MLP, which does not fall with $t$. SUMMA on a $q\times q$ square sends parts of activations and weights, $(q-1)(5nh+8h^2)/q^2$ for an MLP with $4h$. The two are equal at $q=3/2+4h/n$. For $n=h$ this means about 30 devices, for $n=16h$ four devices are already enough. So it is a question of tokens per microbatch, not only of the number of devices. This counts bytes. More and smaller messages, the smaller blocks and the missing support in libraries speak against it.

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q1: tensor-parallel communication per layer.
B, S, h, t = 1, 4096, 8192, 8; act = B * S * h * 2
per_allreduce = 2 * (t - 1) / t * act; time_ar = per_allreduce / 450e9
compute = 3 * 24 * B * S * h * h   # forward 24 B S h^2 (12 h^2 weights x 2 FLOPs), x3 for backward
compute = compute / (0.4 * 1e15) / t
print(f"Q1 activation {act / 1e6:.0f} MB, per all-reduce {per_allreduce / 1e6:.0f} MB, {time_ar * 1e3:.2f} ms; four: {4 * time_ar * 1e3:.2f} ms; compute per layer per GPU {compute * 1e3:.2f} ms")

# Q2: reduce-scatter + all-gather equals all-reduce.
parts = [rng.standard_normal((8, 6)) for _ in range(4)]; total = sum(parts)
rs = [sum(p[i * 2:(i + 1) * 2] for p in parts) for i in range(4)]; ag = np.vstack(rs)
print("Q2 reduce-scatter + all-gather vs all-reduce:", np.abs(ag - total).max())

# Q3: bubble fractions.
for p, m, v in ((8, 32, 1), (8, 128, 1), (8, 32, 4)):
    print(f"Q3 p={p}, m={m}, v={v}: bubble {(p - 1) / (v * m + p - 1):.3f}")

# Q5: column-then-row split of an MLP equals the full MLP; splitting A by rows does not commute with GELU.
X = rng.standard_normal((5, 16)); A = rng.standard_normal((16, 32)); Bm = rng.standard_normal((32, 16))
gelu = lambda z: 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3)))
full = gelu(X @ A) @ Bm; tp = sum(gelu(X @ A[:, i * 8:(i + 1) * 8]) @ Bm[i * 8:(i + 1) * 8] for i in range(4))
row_first = gelu(sum(X[:, i * 4:(i + 1) * 4] @ A[i * 4:(i + 1) * 4] for i in range(4)))   # all-reduce before GELU: correct
row_wrong = sum(gelu(X[:, i * 4:(i + 1) * 4] @ A[i * 4:(i + 1) * 4]) for i in range(4))    # GELU before the sum: wrong
print("Q5 column/row split error:", np.abs(full - tp).max(), " GELU applied before the reduction differs by:", round(np.abs(row_wrong - row_first).max(), 3))
```

The program checks the numbers of Q1, the equality of a reduce-scatter with an all-gather and an all-reduce for Q2, the shares of Q3, and the identity of Q5 together with the wrong order.

## Exercises

**Exercise 42.1.** With $p=16$ stages, how many microbatches give a bubble of at most 10% (GPipe or 1F1B)? With interleaving $v=4$?

*Solution.* The idle share is $(p-1)/(m+p-1)=15/(m+15)$. It is at most 0.1 if $m+15\ge150$, so $m\ge135$. With $v=4$ the condition is $4m\ge135$, so $m\ge34$.

**Exercise 42.2.** Compute the tensor-parallel communication per layer in the forward pass for $s=4096$, $b=1$, $h=8192$, $t=8$, BF16, using ring all-reduce.

*Solution.* Each array has 4,096 · 8,192 · 2 bytes = 64 MiB. In a ring each device sends $2\cdot\frac78$ of it, 112 MiB. The two all-reduces of the forward pass make 224 MiB, and the backward pass needs the same again.

**Exercise 42.3.** Show that with the column-then-row pairing, the backward pass of the MLP needs exactly one all-reduce.

*Solution.* The gradient of the output is known to all devices. Through the row cut each device calculates $\nabla Y\thinspace B_i^\top$, the gradient of its own columns, which is complete. The activation function acts on single numbers, so this step is local as well. Through the column cut each device gets a contribution $D_iA_i^\top$ to the gradient of the common input. All contributions must be added, by one all-reduce. The gradients of the weights are complete on their owners.

**Exercise 42.4.** For zigzag partitioning with $c$ ranks and $2c$ equal chunks of length $\ell$, show that each rank has the same number of unmasked pairs.

*Solution.* Count the chunks from 0. A query in chunk $j$ sees all $j\ell$ keys of the earlier chunks. The queries of chunk $j$ together have $j\ell^2$ such pairs, and $\ell(\ell+1)/2$ pairs inside their own chunk. Rank $i$ has the chunks $i$ and $2c-1-i$. The sum is $(2c-1)\ell^2+\ell(\ell+1)$, and $i$ has disappeared. For $c=4$ and $\ell=4$ this is 7 · 16 + 20 = 132, as in the program.

**Exercise 42.5.** An MoE layer with top-2 routing, $h=7168$, and 8,192 tokens per device in BF16 over 8 devices, with uniform routing: estimate the dispatch all-to-all volume per device.

*Solution.* 8,192 tokens with two copies each, of which 7/8 are foreign, are 14,336 rows. Each has 7,168 · 2 bytes. Together these are 205 MB for the dispatch, the same for the combine, and both again in the backward pass.

**Exercise 42.6.** With $T_F=1$, $T_B=1.2$ and $T_W=0.8$, $p=8$ and $m=32$, compute the bubble fractions of 1F1B and ZB-H1.

*Solution.* The useful work per stage is 32 · 3 = 96. The bubble of 1F1B is 7 · 3 = 21, a share of 21/117 = 0.179. That of ZB-H1 is 7 · (1 + 1.2 − 0.8) = 9.8, a share of 9.8/105.8 = 0.093. The laboratory finds the same numbers.

**Exercise 42.7.** For SUMMA on a $q\times q$ grid, compare the per-device volume of an MLP pair ($h\to4h\to h$) with 1D tensor parallelism's all-reduce, for $n=h$, and find the break-even degree.

*Solution.* The first product receives $(q-1)(nh+4h^2)/q^2$ numbers and the second $(q-1)(4nh+4h^2)/q^2$. For $n=h$ the sum is $13h^2(q-1)/q^2$. The one-dimensional way receives $2h^2(q^2-1)/q^2$. Both are equal if $13(q-1)=2(q-1)(q+1)$, so for $q=5.5$, about 30 devices. Above it two dimensions need fewer bytes.

**Exercise 42.8.** Ring attention with $h=8192$, $h_{\mathrm{kv}}=1024$ runs on 32 ranks over 50 GB/s at 400 TFLOP/s. What is the smallest sequence for which the transfers are hidden, with and without the zigzag layout?

*Solution.* For full blocks the limit is $L\ge Fh_{\mathrm{kv}}/(\mathrm{BW}\thinspace h)=1000$ tokens per rank. Without zigzag the last rank has full blocks in every step after its own, so 32,000 tokens are enough for it. With zigzag every step has only half of the pairs, while the block that travels is the same. So the limit is 2,000 per rank, or 64,000 tokens. The zigzag layout is still faster, since each rank calculates only about half as long as the last rank without it. (Earlier editions of this book gave the two numbers in the wrong order.)

**Exercise 42.9.** A mixture-of-experts layer has 128 experts and 16,384 top-8 assignments per step on each expert-parallel group. Estimate the busiest expert's load relative to the mean for a uniform router.

*Solution.* We read this as 16,384 tokens with 8 experts each. The mean is 16,384 · 8/128 = 1,024. The estimate for the maximum is $1024+\sqrt{2\cdot1024\cdot\ln128}=1024+99.7\approx1124$, 1.10 times the mean. A real router adds its own imbalance.

### Warm-up

**Exercise 42.10 (easy).** In the small network of the beginning, let the output bias be (1, 1). What do the devices get if each adds it before the sum?

*Solution.* The bias is counted twice. The result has the rows (8, 6) and (7, 4) instead of (7, 5) and (6, 3).

**Exercise 42.11 (easy).** Four ranks hold partial arrays (1, 2), (0, 5), (−1, 1) and (3, 0). What does each have after an all-reduce, and what after a ReLU and then an all-reduce?

*Solution.* The sum is (3, 8). With the ReLU first, −1 becomes 0, and the sum is (4, 8), which is wrong.

**Exercise 42.12 (easy).** A model has 12 query heads and 4 key–value heads. Which tensor-parallel degrees work without copying key–value heads?

*Solution.* The degree must divide 4, and then it divides 12 as well: 1, 2 and 4.

**Exercise 42.13 (easy).** Draw the timetable of GPipe with 2 stages and 3 microbatches, one tick for each forward and each backward pass. How long is it, and how much is idle?

*Solution.* The forward passes occupy the ticks 1 to 3 on stage 0 and 2 to 4 on stage 1. The backward passes occupy 5 to 7 on stage 1 and 6 to 8 on stage 0. The step needs 2 · (3 + 1) = 8 ticks. Each stage works in 6 of them, so a quarter is idle.

**Exercise 42.14 (easy).** There are 512 GPUs with $t=8$, $p=4$ and $c=2$. How large is $d$? A step has 256 sequences and a microbatch has one. How many microbatches does each pipeline get, and how large is the bubble?

*Solution.* $d=512/64=8$. Each copy gets 32 sequences, so 32 microbatches. The idle share is 3/35 = 8.6%.

**Exercise 42.15 (easy).** What are the placements of $Y=XW$ if $X$ is S1 and $W$ is S0? Which operation gives S0, and which gives R?

*Solution.* P. A reduce-scatter gives S0 and an all-reduce gives R.

**Exercise 42.16 (easy).** Which of these divide the activations of a layer per device: ZeRO-3, tensor parallelism with sequence parallelism, a pipeline, context parallelism?

*Solution.* Tensor parallelism with sequence parallelism, and context parallelism. ZeRO-3 divides only states. A pipeline divides the layers, but in the first stage more microbatches wait, so the sum stays the same.

### Medium

**Exercise 42.17 (medium).** Calculate the activation memory per layer for the classical formula with $s=4096$, $b=1$, $h=4096$, $a=32$ and $t=8$, for plain tensor parallelism and with sequence parallelism.

*Solution.* $sbh$ = 16.8 million, and $5as/h=160$. Plain: 16.8e6 · (10 + 3 + 20) = 554 MB. With sequence parallelism: 16.8e6 · 194/8 = 407 MB. The attention tables dominate here. With a fused attention kernel they disappear, and the comparison is 218 MB against 71 MB.

**Exercise 42.18 (medium).** The logits of three devices for one position are (1, 3), (2, 0) and (3, 1), and the target is the first entry of the second device. Calculate the loss by the parallel method.

*Solution.* The maximum is 3. The local sums are $e^{-2}+1=1.135$, $e^{-1}+e^{-3}=0.418$ and $1+e^{-2}=1.135$, together 2.688. The shifted target is 2 − 3 = −1. The loss is $\log2.688+1=1.989$.

**Exercise 42.19 (medium).** Derive the time of the overlapped gather if the pieces arrive at distances of $T_{\mathrm{comm}}/(t-1)$ and each piece of the product takes $T_{\mathrm{comp}}/t$.

*Solution.* Piece 0 is there at time 0, piece $k$ at $kT_{\mathrm{comm}}/(t-1)$. If the distance between arrivals is smaller than the time of a piece, no piece is late, and the total is $T_{\mathrm{comp}}$. Otherwise every piece starts when it arrives. The last one starts at $T_{\mathrm{comm}}$ and ends $T_{\mathrm{comp}}/t$ later. In each case the other expression is smaller, so the time is the maximum of both.

**Exercise 42.20 (medium).** A microbatch has one sequence of 8,192 tokens with $h=6144$ in BF16. How many bytes cross a pipeline border per step with 24 microbatches, in one direction? How long does one message take at 25 GB/s, and with $t=4$ and sequence parallelism?

*Solution.* One message has 8,192 · 6,144 · 2 = 101 MB, 24 of them have 2.4 GB. At 25 GB/s one takes 4.0 ms. With four ranks per stage each sends a quarter through its own card, which takes 1.0 ms.

**Exercise 42.21 (medium).** Stage costs are 2, 3, 2 and 1 units per microbatch. Give the highest possible utilization and a better distribution, if the layers cost 1, 1, 1, 1, 1, 1, 1 and 1.

*Solution.* The slowest stage needs 3, so 8/(4 · 3) = 67% is the limit. Eight layers of cost 1 can be divided into 2, 2, 2 and 2. Then 100% is possible in the steady state.

**Exercise 42.22 (medium).** Merge three attention states for one query: $(0,1,2)$, $(\log2,1,5)$ and an empty block. What is the output?

*Solution.* The empty block changes nothing. The maximum is $\log2$, and the first state gets the factor 1/2. So $\ell=1.5$ and $u=1+5=6$. The output is 4. Check: the weights 1 and 2 with the values 2 and 5 give 12/3 = 4.

**Exercise 42.23 (medium).** A model has $h=5120$, $h_{\mathrm{kv}}=1280$ and 200,000 tokens on 10 ranks. How many bytes does a rank receive in the forward pass per layer with the ring and with Ulysses in BF16? How many key–value heads must it have for Ulysses?

*Solution.* Ring: 0.9 · 200,000 · 2 · 1,280 · 2 = 922 MB. Ulysses: 0.9 · 20,000 · (10,240 + 2,560) · 2 = 461 MB. The number of key–value heads must be a multiple of 10, or some must be copied.

**Exercise 42.24 (medium).** Router and experts: 4 devices with 8 experts, $k=2$, 1,000 tokens per device. All tokens choose expert 0 as one of their two experts, and the second choice is even among the others. How many rows does each device calculate, and how much slower is the layer than a balanced one?

*Solution.* There are 8,000 assignments, 2,000 per device on average. Expert 0 gets 4,000. The other 4,000 are divided among 7 experts, 571 each. Device 0 with the experts 0 and 1 has 4,571, the others 1,143. The layer takes 4,571/2,000 = 2.3 times as long as a balanced one.

**Exercise 42.25 (medium).** In the default order of Megatron, `tp-cp-ep-dp-pp`, let tp = 4, dp = 2 and pp = 2, and the others 1. Which ranks form the groups of rank 6?

*Solution.* The distances are 1 for tp, 4 for dp and 8 for pp. Rank 6 has the coordinates tp = 2, dp = 1, pp = 0. The tensor group is 4, 5, 6, 7, the data group 2, 6, and the pipeline group 6, 14.

**Exercise 42.26 (medium).** A replicated weight is used on four ranks. In which of these cases must its gradient be added: (a) each rank has the same tokens and the same activations, (b) each rank has other tokens, (c) each rank has the same tokens and calculates only its own heads with it?

*Solution.* (a) No, each has the complete gradient. (b) Yes. (c) Yes, each has only the part that flows through its own heads. A copied key–value head is an example of case (c).

**Exercise 42.27 (medium).** For the common view with weights and tokens, use $t^\ast=\sqrt{1.2\thinspace(h'/s)(B_t/B_c)}$ with $h'=16{,}384$. What does it say for 512 tokens per GPU, if the tensor group has nine times the bandwidth of the other group? Is the number to be taken literally?

*Solution.* $\sqrt{1.2\cdot32\cdot9}=18.6$. It recommends large tensor groups, about 16. It is only a guide. The formula counts bytes only, ignores overlap and latency, and the efficiency of small matrices falls with $t$. A group of 16 must also fit into the fast domain, or else the bandwidth in the formula is wrong.

**Exercise 42.28 (medium).** Count the exchanged halves. How many all-gathers and reduce-scatters does one Transformer layer with tensor and sequence parallelism need in a complete step, if the gathered inputs are not stored? What is the ratio to the volume of four all-reduces?

*Solution.* Each of the two parallel parts needs a gather and a reduce-scatter forward and the same backward, and one more gather for the weight gradients. These are five halves, ten per layer: six gathers and four reduce-scatters. Four all-reduces have eight halves. The ratio is 5/4.

### Hard

**Exercise 42.29 (hard).** Prove that the schedule 1F1B with constant times has at most $p-k$ waiting microbatches in stage $k$ and the same length as GPipe.

*Solution.* Before its first backward pass stage $k$ does $p-1-k$ forward passes and then one more, so $p-k$ microbatches wait. Afterwards each backward pass frees one before the next forward pass adds one, so the number never exceeds $p-k$. For the length, look at the last stage. It starts after $(p-1)t_f$. Its input is always ready, because each earlier stage has a lead of one microbatch over it. It works $m(t_f+t_b)$ without a pause. The last gradient then passes $p-1$ stages, each of which can take it at once, since its own work on earlier microbatches is done. This gives $(p-1)t_b$ more. The sum is $(m+p-1)(t_f+t_b)$.

**Exercise 42.30 (hard).** Show that for ZB-H2 with its bubble $(p-1)(T_F+T_B-2T_W)$ and $T_B+T_W=2T_F$ the bubble is $(p-1)\cdot3(T_F-T_W)$. How large is it for $T_F=1$ and $T_W=0.8$ with 8 stages?

*Solution.* Insert $T_B=2T_F-T_W$: $T_F+2T_F-T_W-2T_W=3(T_F-T_W)$. For the numbers this is 7 · 0.6 = 4.2 units, against 21 for 1F1B. It is zero only for $T_F=T_W$.

**Exercise 42.31 (hard).** A stage time has the mean 1 and the relative spread $\sigma$. In every round a stage must wait for the slower of two independent, normally distributed times. How much longer than 1 is a round on average? Compare with the simulation for $\sigma=0.1$ if a job of a forward and a backward pass has the mean 3 and consists of three independent parts with the spread 0.1 each.

*Solution.* The mean of the larger of two normal numbers is $\mu+\sigma/\sqrt\pi$, because the difference has the standard deviation $\sqrt2\sigma$ and the mean of its absolute value is $2\sigma/\sqrt\pi$, of which half is added. A round of three parts has the mean 3 and the standard deviation $0.1\sqrt3=0.173$. The slower of two needs 3 + 0.098, or 3.3% more. The simulation shows 7.3% including 1.3% of filling, so about 6%. The simple model explains the order of magnitude and that the loss does not depend on $m$. It is too small, probably because a delay is passed on through all eight stages. We have not tested this explanation.

**Exercise 42.32 (hard).** Tensor parallelism of degree $t$ has the exchange ratio $R=r(t-1)$, and the matrix efficiency falls such that the calculation takes $(1+\varepsilon(t-1))/t$ of the time on one device. Find the time per step and the best $t$. What does it say for $r=0.02$ and $\varepsilon=0.01$?

*Solution.* The exchange takes $R$ times the ideal calculation $1/t$. So the time is $\frac1t(1+(r+\varepsilon)(t-1))=\frac{1-(r+\varepsilon)}t+(r+\varepsilon)$. It falls with every further device, but it never gets below $r+\varepsilon$, here 0.03. So one device's work can be accelerated at most 33 times. What falls is the use per device, $1/(1+0.03(t-1))$: 83% for $t=8$ and 32% for $t=72$. Whether a larger $t$ is worthwhile depends on what else the devices could do.

**Exercise 42.33 (hard).** A global sequence of $s$ tokens is processed with zigzag on $c$ ranks and by a kernel that calculates complete tiles and masks afterwards. A tile is a pair of one query chunk and one key chunk, with $2c$ chunks. Tiles that are completely masked are skipped. How much more than the necessary pairs is calculated?

*Solution.* The tiles on and below the diagonal are calculated, $2c(2c+1)/2=c(2c+1)$ tiles with $(s/2c)^2$ pairs. This is $s^2\frac{2c+1}{4c}$. Necessary are about $s^2/2$. The ratio is $1+\frac1{2c}$, so for $c=4$ 12.5% too much, and for large $c$ hardly anything.

**Exercise 42.34 (hard).** Show that an expert layer with even, independent routing needs a relative reserve that falls like $1/\sqrt n$ with the number $n$ of tokens per expert. How many tokens per expert are needed for an expected excess of the busiest of 256 experts below 5%?

*Solution.* The estimate of the relative excess is $\sqrt{2n\ln E}/n=\sqrt{2\ln E/n}$. Set it to 0.05: $n=2\ln256/0.0025=4{,}436$ tokens per expert. With $k=8$ these are 142,000 tokens in the batch of the group. The assumption of independence is the weak point, as our simulation with topics shows.

**Exercise 42.35 (hard, coding).** Change the program with the real tensor-parallel block to four ranks. What fails, and which small change of the model repairs it?

*Solution.* There are two key–value heads for four ranks, so the function calculates `kv // t = 0` heads, and the reshaping fails. With `kv = 4` it runs, and the errors stay near 1e-15. To keep two key–value heads one must give two ranks the same head and add the gradients of its weights over these two ranks, as in Exercise 42.26 (c).

**Exercise 42.36 (hard, coding).** In the timetable program, give 1F1B one stage that takes twice as long. Predict the length for large $m$ before you run it.

*Solution.* For large $m$ the slow stage determines the rhythm: 2 · 3 = 6 ticks per microbatch instead of 3. The length is about $6m$ plus a constant for filling and draining. All other stages are idle half of the time. More microbatches in flight do not help, since the slow stage is always busy.

**Exercise 42.37 (hard, design).** You serve a dense model with 400 GB of weights to a few users who want fast answers, on servers with 8 GPUs of 80 GB. Compare $t=8$ alone, $t=8$ with two pipeline stages, and $t=16$ over two servers.

*Solution.* $t=8$ alone needs 50 GB per GPU for the weights, which leaves up to 30 GB for the cache and buffers. Each token must read 50 GB per GPU. With two stages there are 25 GB per GPU. But a token passes both stages one after the other, so again 50 GB are read in sequence, and the time per token is not better. It gives room for more conversations. $t=16$ halves the reading. But 160 all-reduces per token for 80 layers now cross the network. With 20 microseconds each they cost 3.2 ms. At 3 TB/s the reading falls from 16.7 to 8.3 ms, so $t=16$ is still faster in this estimate, 11.5 ms, if the latency is really that low. With 60 microseconds the gain is gone. Measure the latency of a small all-reduce first.

```python
# The small hand calculations of this chapter.
from math import exp, log, pi, sqrt
import numpy as np

def near(x, y, tol=0.006):
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    return x.shape == y.shape and bool(np.all(abs(x - y) <= tol * abs(y) + 1e-9))

# Sizes of the beginning and of the cost model.
numbers = 7 * 8192 + 2 * 1024 + 4 * 28672
assert numbers == 174_080
assert near([70 * 16, 70 * 16 / 64, 2 * numbers * 8192 * 80 / 1e9, 16384 * 8192 / 1e6],
            [1120, 17.5, 228, 134])
assert near([(1 * 10 + 3 * 18) / 4, 2 / 42, 5 / 29, 5 / 77], [16, .0476, .172, .065])
# Tensor parallelism.
ratio = lambda t, F, h, bw: 2 * (t - 1) * F / (9 * h * bw)
assert near([ratio(8, 300e12, 8192, 450e9), ratio(8, 300e12, 8192, 50e9)],
            [.127, 1.139])
assert near([ratio(8, 400e12, 4096, 450e9), ratio(2, 400e12, 4096, 450e9)],
            [.34, .048], .02)
assert near([8192 * 128_000 * 4 / 1e9, log(5 / 2) - log(3 / 4)], [4.2, log(10 / 3)])
assert near([max(1, r + 1 / 8) for r in (.13, .5, 1.14)], [1, 1, 1.265])
assert near([sqrt(1.2 * 32768 / 1024), sqrt(1.2), 1.5 + 4 / 16], [6.2, 1.1, 1.75])
assert near([32 * 8192 * 2 * 7 / 8 / 450e9 * 1e6, 160 * 5e-3], [1.0, .8], .03)
# Pipelines.
assert near([27 - 18, 21 - 18, 3 * 6 / 36], [9, 3, .5])
assert 2 * 2048 * 8192 * 2 == 67_108_864
assert near([2**26 / 50e9 * 1e3, 4.5 / 6, 34.8 / (8 * 6.5), 34.8 / 40],
            [1.34, .75, .669, .87])
assert near([7 / 23, 7 / 39, 3 * 1.4, 3 * .6], [.304, .179, 4.2, 1.8])
# Context parallelism.
merged = lambda *s: sum(exp(m) * u for m, _, u in s) / sum(exp(m) * l for m, l, _ in s)
assert near([merged((0, 1, 10), (log(3), 1, 18)), merged((2, 1.5, 3), (1, 2, 4)),
             merged((0, 1, 2), (log(2), 1, 5))], [16, 2, 4])
assert [36 + 64 * r for r in range(4)] == [36, 100, 164, 228]
assert 7 * 16 + 4 * 5 == 132
assert near([400e12 * 2 * 1024 / (2 * 50e9 * 8192), 400e12 / 50e9], [1000, 8000])
# Experts.
rho = lambda share, bw: share * 400e12 / (2 * 2048 * bw)
assert near([rho(7 / 8, 50e9), rho(.4, 50e9), rho(7 / 8, 400e9)], [1.71, .78, .21], .02)
assert near([256 + sqrt(512 * log(64)), 2048 + sqrt(4096 * log(256))], [302, 2199])
assert near([.875 * 400e12 / 200e9, 32000 * 15 / 16], [1750, 30000])
# Hard questions.
assert near([2 * 7 / 8 * 67.1e6 / 450e9 * 1e3, 72 * 4096 * 8192**2 / 3.2e15 * 1e3],
            [.26, 6.2])
assert near([36 * .261, sqrt(2 * 8192 * log(64)), 2 * numbers / 1e3], [9.4, 261, 348])
assert near([2 * numbers * 80 / 1e6, 16384 * 80 / 1e6, 16384 * 80e6 / 64e9],
            [28, 1.31, 20.5])
# Exercises.
assert near([15 / 150, 14336 * 7168 * 2 / 1e6, 21 / 117, 9.8 / 105.8],
            [.1, 205, .179, .093])
size = 4096 * 4096
assert near([size * 33 / 1e6, size * 194 / 8e6, size * 13 / 1e6, size * 34 / 8e6],
            [554, 407, 218, 71])
total = 2 * (exp(-2) + 1) + exp(-1) + exp(-3)
assert near([total, log(total) + 1, 1024 + sqrt(2048 * log(128))], [2.688, 1.989, 1124])
assert near([8192 * 6144 * 2 / 1e6, 24 * .1007, 100.7 / 25], [101, 2.4, 4.0], .01)
assert near([.9 * 2e5 * 2 * 1280 * 2 / 1e6, .9 * 2e4 * 12800 * 2 / 1e6], [922, 461])
crowded, best_t, late = 4571 / 2000, sqrt(1.2 * 32 * 9), .1 * sqrt(3 / pi)
assert near([crowded, best_t, late], [2.3, 18.6, .098], .01)
assert near([1 / 1.21, 1 / 3.13, 2 * log(256) / .0025], [.83, .32, 4436], .01)
assert near([50 / 3, 25 / 3 + 3.2], [16.7, 11.5])
print("all small calculations of this chapter: passed")
```

This last program repeats the small calculations of the chapter.

## Fundamentals and follow-up

### Pipeline schedules

**Fundamentals.** Two serial stages each take one time unit per item. When can the first item finish both stages?

**Follow-up.** For four items, allow each stage to start the next item as soon as its current work finishes and enough buffer space exists. Find elapsed time and per-stage utilization.

### Worked solutions

**Fundamentals.** The first item needs one unit in stage one and one in stage two, and the second begins only when the first is done. So the earliest completion is after two units. More devices do not make a single item faster.

**Follow-up.** Stage one works in the units 1 to 4 and stage two in the units 2 to 5. All four items are finished after five units. Each stage has worked in four of them, so both have a utilization of 4/5. The two unused places are the first unit of stage two and the last unit of stage one, the filling and the draining. In general, $n$ items on $p$ equal stages need $n+p-1$ units. If the second stage needed two units per item, the time would be 1 + 4 · 2 = 9, and stage one would be busy only 4 of 9 units, however large the buffer is.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes. In this book, Chapter 41 treats collectives, ZeRO and hangs, Chapter 40 the memory, Chapter 20 the modelling of experts, Chapter 98 networks, and Chapter 44 inference.

*Revised in December 2026.* What was read, and how far: for every arXiv link below the abstract was read and compared with our sentences. Of some papers we also read the parts that we quote: Korthikanti et al. (Section 4), Qi et al. on zero-bubble schedules (Sections 2 to 5), DeepSeek-V3 (Sections 3.2, 3.4 and 3.5), DeepSeek-V4 (Section 3.1), Llama 3 (Section 3.3), Liu et al. on ring attention (Section 3), Jacobs et al. (Section 3.2), Fan et al. (Sections 1, 2 and 6) and Ma et al. (Section 6). We repeated none of their experiments. The works of 2026 are mostly preprints without review, and many come from the makers of the hardware or the library that they praise.

**Tensor parallelism.** Shoeybi et al., ["Megatron-LM"](https://arxiv.org/abs/1909.08053) (2019); Narayanan et al., ["Efficient large-scale language model training on GPU clusters using Megatron-LM"](https://arxiv.org/abs/2104.04473) (2021), with interleaved pipelines; Korthikanti et al., ["Reducing activation recomputation in large Transformer models"](https://arxiv.org/abs/2205.05198) (2022), with sequence parallelism; Fan et al., ["Generalized tensor parallelism"](https://arxiv.org/abs/2611.32057) (2026); Wang et al., ["Domino"](https://arxiv.org/abs/2409.15241) (2024); He et al., ["Zero-SM NCCL"](https://arxiv.org/abs/2611.18075) (2026); Zhang et al., ["FuseFlow"](https://arxiv.org/abs/2612.16414) (2026). Two and more dimensions: Xu et al., ["An efficient 2D method for training super-large deep learning models"](https://arxiv.org/abs/2104.05343) (Optimus, 2021); Wang et al., ["Tesseract"](https://arxiv.org/abs/2105.14500) (2021); Bian et al., ["Maximizing parallelism in distributed training for huge neural networks"](https://arxiv.org/abs/2105.14450) (2021).

**Pipelines.** Huang et al., ["GPipe"](https://arxiv.org/abs/1811.06965) (2019); Harlap et al., ["PipeDream"](https://arxiv.org/abs/1806.03377) (2018); Narayanan et al., ["Memory-efficient pipeline-parallel DNN training"](https://arxiv.org/abs/2006.09503) (2020); Qi et al., ["Zero bubble pipeline parallelism"](https://arxiv.org/abs/2401.10241) (2023) and ["Pipeline parallelism with controllable memory"](https://arxiv.org/abs/2405.15362) (2024); Zhang et al., ["PanPipe"](https://arxiv.org/abs/2612.40826) (2026). For further study: Jung et al., ["CoverPipe"](https://arxiv.org/abs/2612.36109) (2026), who compress the messages between stages for slow networks.

**Long sequences.** Liu, Zaharia and Abbeel, ["Ring attention with blockwise Transformers"](https://arxiv.org/abs/2310.01889) (2023); Brandon et al., ["Striped attention"](https://arxiv.org/abs/2311.09431) (2023); Jacobs et al., ["DeepSpeed Ulysses"](https://arxiv.org/abs/2309.14509) (2023); Fang and Zhao, ["USP"](https://arxiv.org/abs/2405.07719) (2024); Gu et al., ["LoongTrain"](https://arxiv.org/abs/2406.18485) (2024); Ge et al., ["ByteScale"](https://arxiv.org/abs/2502.21231) (2025); Chen et al., ["Mesh-Attention"](https://arxiv.org/abs/2512.20968) (2025); Wang et al., ["NSP"](https://arxiv.org/abs/2609.22755) (2026); Aryan V S et al., ["Lightning context parallel"](https://arxiv.org/abs/2612.04363) (2026); Ma et al., ["Composable and exact context parallelism for million-token LLM training"](https://arxiv.org/abs/2612.28227) (2026); Yin et al., ["TriShard"](https://arxiv.org/abs/2612.26616) (2026).

**Experts.** Lepikhin et al., ["GShard"](https://arxiv.org/abs/2006.16668) (2020); Fedus et al., ["Switch Transformers"](https://arxiv.org/abs/2101.03961) (2021); Zhang et al., ["Comet"](https://arxiv.org/abs/2502.19811) (2025); Tao et al., ["Supercharging Olmo-core"](https://arxiv.org/abs/2611.18956) (2026); Kolehmainen et al., ["LigerMoE"](https://arxiv.org/abs/2612.13720) (2026); Liu et al., ["FacetMoE"](https://arxiv.org/abs/2612.12992) (2026); Gulhane et al., ["Expert coupling in MoE pretraining"](https://arxiv.org/abs/2610.09372) (2026); Sun and Waleffe, ["Training communication-efficient mixture-of-experts language models with layer re-configuration"](https://arxiv.org/abs/2608.28511) (2026); Yin et al., ["Cov-EPLB"](https://arxiv.org/abs/2612.28972) (2026); Xing et al., ["Beyond token balance"](https://arxiv.org/abs/2612.37069) (2026); Du et al., ["Dual-column tensor parallelism for MoE inference"](https://arxiv.org/abs/2612.16928) (2026).

**Whole systems and compilers.** Dubey et al., ["The Llama 3 herd of models"](https://arxiv.org/abs/2407.21783) (2024); DeepSeek-AI, ["DeepSeek-V3 technical report"](https://arxiv.org/abs/2412.19437) (2024) and ["DeepSeek-V4"](https://arxiv.org/abs/2606.19348) (2026); Wang et al., ["DModel"](https://arxiv.org/abs/2612.15224) (2026); Shazeer et al., ["Mesh-TensorFlow"](https://arxiv.org/abs/1811.02084) (2018); Xu et al., ["GSPMD"](https://arxiv.org/abs/2105.04663) (2021); Zheng et al., ["Alpa"](https://arxiv.org/abs/2201.12023) (2022); Shen and Li, ["Muon-LoGo"](https://arxiv.org/abs/2611.39929) (2026). For inference on several nodes, Singhania et al., ["Evaluating parallelism strategies in LLM inference via performance modeling and benchmarking"](https://arxiv.org/abs/2612.17570) (2026), compare tensor, pipeline, data and expert parallelism on two supercomputers.

**Documents of libraries and hardware, opened on 26 December 2026.** Megatron Core: the [guide to parallelism](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html), the page on [context parallelism](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html), and in the source code of the main branch the [loss over the cut vocabulary](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/ops/loss/cross_entropy.py), the [linear layers](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/tensor_parallel/layers.py), the [attention](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/attention.py) and the [order of the ranks](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/parallel_state.py). This code changes every week. PyTorch 2.16: [DTensor](https://docs.pytorch.org/docs/2.16/distributed/tensor.html), [tensor parallelism](https://docs.pytorch.org/docs/2.16/distributed/tensor.parallel.html), [pipelines](https://docs.pytorch.org/docs/2.16/distributed/pipelining.html), which offers GPipe, 1F1B, interleaved, zero-bubble and DualPipe schedules, and the [tutorial on context parallelism](https://docs.pytorch.org/tutorials/unstable/context_parallel.html). JAX: [distributed arrays and automatic parallelization](https://docs.jax.dev/en/latest/parallel.html). NVIDIA: [NVLink](https://www.nvidia.com/en-us/data-center/nvlink/). Our programs ran with PyTorch 2.8 and JAX 0.4.30, so newer options were not tried.

**Not opened again for this edition,** and cited from the earlier one: van de Geijn and Watts, "SUMMA: scalable universal matrix multiplication algorithm" (1997).

**Programs.** All programs run on one CPU. The programs with several processes use PyTorch's Gloo backend and a time limit. They ran on a machine with an Intel Core i9-12900KF on 26 December 2026. Nothing in this chapter was measured on several GPUs.

**Reported questions.** The comparison of tensor and pipeline parallelism follows [an entry on PracHub](https://prachub.com/interview-questions/compare-tensor-parallelism-and-pipeline-parallelism) that names Mistral AI, a technical screen, September 2026. The question on collectives follows [another entry](https://prachub.com/interview-questions/explain-parallelism-and-collectives-in-training) that names Amazon, an onsite interview for applied scientists, December 2025. The wording and the answers are ours. Whether and where these questions were really asked was not verified.
