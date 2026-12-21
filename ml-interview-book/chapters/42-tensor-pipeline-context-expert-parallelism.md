# Tensor, pipeline, context, and expert parallelism

Dividing a batch across GPUs helps only if one device can still run the computation assigned to it. Suppose a layer has a weight matrix that is too large for one GPU, or a single sequence requires more activation memory than a device has. The split then has to happen inside the model. We will start by splitting a matrix multiplication, where it is possible to see exactly what each device computes and which pieces must be combined.

## Tensor parallelism

### Column- and row-parallel linear layers

Start with a linear layer $Y=XW$. The input $X$ has one row for each of $n$ tokens and $h$ features per row. In a batch of $b$ sequences of length $s$, $n=bs$. The matrix $W$ has $h$ rows and $h'$ output columns, so each output row has $h'$ features. We can split $W$ over $t$ devices along either dimension. Assume equal slices for this first example. The important choice is whether each device can finish some output columns on its own or needs to contribute to a sum.

**Column parallel.** Partition $W=[W_1,\dots,W_t]$ by columns. Device $i$ holds $W_i\in\mathbb{R}^{h\times h'/t}$ and, given a copy of the full $X$, computes $Y_i=XW_i$. Each output column is already complete. The devices can leave the result split if the next layer accepts that layout.

For backward, write $G_i$ for the matrix of loss gradients with respect to $Y_i$. Changing the input by $\delta X$ changes every slice by $\delta X W_i$. The contribution from slice $i$ to the first-order change in the loss is the sum of elementwise products $`\sum_{a,j}(G_i)_{aj}(\delta X W_i)_{aj}`$. Expanding $`(\delta X W_i)_{aj}=\sum_k(\delta X)_{ak}(W_i)_{kj}`$ gives the coefficient $`\sum_j(G_i)_{aj}(W_i)_{kj}`$ of $`(\delta X)_{ak}`$. This is entry $(a,k)$ of $G_i W_i^\top$. Every device has a contribution of the full input shape. Summing them by all-reduce gives $\nabla_X L=\sum_i G_i W_i^\top$ on every device.

**Row parallel.** Partition $W$ by rows, $`W=\begin{bmatrix}W_1\cr \vdots\cr W_t\end{bmatrix}`$, and the input by columns, $X=[X_1,\dots,X_t]$. Then $Y=\sum_iX_iW_i$. Each device computes a partial product of full output shape, and an all-reduce sums them in the forward pass. In the backward pass, $\nabla X_i=\nabla Y\thinspace W_i^\top$ needs only the replicated $\nabla Y$, with no communication.

**The pairing trick.** Megatron-LM (Shoeybi et al., 2019) applies these to the MLP $Y=\phi(XA)B$. $A$ is column-parallel, so device $i$ computes $Z_i=\phi(XA_i)$. The nonlinearity is elementwise, so it applies to each column slice independently, and $Z_i$ is exactly the $i$-th column block of $\phi(XA)$. $B$ is row-parallel, so the row blocks $B_i$ consume the column blocks $Z_i$ without any communication in between. One all-reduce at the end produces $Y=\sum_iZ_iB_i$. The MLP thus costs one all-reduce in the forward pass and one in the backward pass. Splitting $A$ by rows instead would require an all-reduce before $\phi$, because $\phi(\sum_iX_iA_i)\ne\sum_i\phi(X_iA_i)$. For gated MLPs (SwiGLU), the gate and up projections must be partitioned identically so that matching columns land on the same device for the elementwise product.

**Attention.** Heads are independent until the output projection. Partitioning the $Q$, $K$, and $V$ projections by heads (column-parallel, with $a/t$ heads per device) lets each device run attention, including FlashAttention, on its heads locally. The output projection is row-parallel, with one all-reduce. A Transformer layer therefore needs two all-reduces of an $n\times h$ activation in the forward pass and two in the backward pass. With grouped-query attention, $t$ should divide the number of KV heads, or KV heads are replicated. The attention score matrix is never communicated, so tensor-parallel communication is $O(sbh)$, not $O(s^2)$.

### Sequence parallelism

Between the tensor-parallel blocks, layer norms, dropout, and residual additions operate on the full replicated activation $n\times h$, wasting memory and compute $t$ times over. Sequence parallelism (Korthikanti et al., 2022) shards these regions along the sequence dimension. Each all-reduce is replaced by a reduce-scatter (leaving each device with $n/t$ rows of the summed output, for its layer norm and dropout) followed by an all-gather before the next tensor-parallel block. The ring communication volume can stay the same as an all-reduce. Activations stored in the sequence-sharded regions are divided by $t$ in the balanced layout. Activation memory per layer becomes $sbh(34/t+5as/(ht))$ bytes (Chapter 40). Megatron's "sequence parallelism" is not context parallelism. It shards only the elementwise regions, and attention still sees the whole sequence for its heads.

### Cost and placement

Per layer and per microbatch, the forward pass has two all-reduces and the backward pass two more. Each has a BF16 buffer of $2sbh$ bytes, so the full-step ring traffic is about $16\frac{t-1}{t}sbh$ bytes per rank, while the projection compute for forward and backward is about $72sbh^2/t$ FLOPs. The ratio of communication time to compute time is

```math
\frac{16sbh\cdot\frac{t-1}{t}/\text{BW}}{72sbh^2/(tF)}\approx\frac{2(t-1)F}{9h\thinspace \text{BW}},
```

which grows with $t$ and with the ratio $F/\text{BW}$ and falls with the hidden size. With $F=300$ TFLOP/s, $h=8192$, and $t=8$, it is $0.13$ over a link sustaining 450 GB/s per direction and $1.14$ over a 50 GB/s network, using the same full-step convention for communication and compute. Tensor parallelism is therefore kept inside an NVLink domain (8 GPUs per node, or 72 in NVL72 racks), and $t$ rarely exceeds that domain. Tensor-parallel all-reduces sit on the critical path between dependent matrix multiplications. They can be overlapped only by splitting the GEMMs into chunks and pipelining communication with compute, or by fusing communication into the GEMMs. Smaller per-device GEMMs also lose efficiency, because their intensity drops, so increasing $t$ can reduce memory without improving speed.

**Memory.** Tensor parallelism divides the layer's parameters, gradients, and optimizer states by $t$, and (with sequence parallelism) its activations. Combined with FSDP in the data-parallel dimension, it also divides the largest gathered unit by $t$.

### Vocabulary-parallel embeddings and loss

A vocabulary of $V=128{,}000$ tokens with embedding width $h=8192$ needs over one billion embedding entries. To distribute the embedding matrix, assign disjoint vocabulary rows to the devices. During an input lookup, only the device that owns a token returns its embedding, and other devices contribute zero for that position. Summing the contributions recovers the dense lookup. A reduce-scatter can combine those contributions and leave different devices holding different token positions.

The output loss is more subtle. For one prediction position, let $z_v$ be the logit for vocabulary index $v$, and $y$ the index of the target token. Device $i$ computes $z_v$ only for indices in its vocabulary slice $I_i$. With a dense vector of logits the negative log-probability of $y$ would be $\log\sum_v e^{z_v}-z_y$. To calculate it without gathering the vector, first reduce each device's local maximum with a max all-reduce. The result is the global maximum $m$. Now each device can compute two quantities,

```math
s_i=\sum_{v\in I_i}e^{z_v-m},
\qquad
u_i=
\begin{cases}
z_y-m,& y\in I_i,\\
0,& y\notin I_i.
\end{cases}
```

The first is that device's portion of the denominator. Only the device that owns the target contributes its shifted logit to the second sum. A sum all-reduce gives $s=\sum_i s_i$ and $u=\sum_i u_i$. The two sums can share one operation if their buffers are packed together. To see the loss, expand $e^{z_v}=e^m e^{z_v-m}$. The factor $e^m$ cancels between numerator and denominator, so the target probability is $e^u/s$. Taking its negative logarithm gives $\log s-u$. Keep both terms in shifted coordinates. For example, with two identical logits equal to $10^{20}$, adding $\log 2$ to the maximum and then subtracting the target can round away $\log 2$ entirely. The shifted calculation yields $\log 2$ directly. [Megatron Core reference implementation](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/tensor_parallel/cross_entropy.py).

To get the derivative, differentiate the dense expression $\log\sum_j e^{z_j}-z_y$ with respect to $z_v$. The derivative of the logarithm is the reciprocal of its argument, the derivative of the sum is $e^{z_v}$, and the derivative of $z_y$ is 1 only when $v=y$. Thus the local answer is $e^{z_v-m}/s-\mathbf1[v=y]$, where the indicator is 1 for the target and 0 otherwise. Its entries sum to zero across devices because the probabilities sum to one and exactly one entry has the target indicator.

**Worked example.** Device A has logits $0,\log 2$ for the first two vocabulary entries and device B has $\log 3,\log 4$ for the next two. The target is the first entry on B. Then $m=\log 4$, the local denominator contributions are $(1+2)/4=3/4$ and $(3+4)/4=7/4$, and $u=\log(3/4)$. The summed denominator is $5/2$. The loss is $\log(5/2)-\log(3/4)=\log(10/3)$. This agrees with the negative log-probability of the dense target, whose unnormalized weight is $3$ out of $1+2+3+4=10$.

**When some columns or rows are padding.** Suppose device B also has a column added to align its matrix dimensions. If that entry gets a logit of 50, it would dominate both the maximum and the denominator if included. The vocabulary still has four entries, so exclude the dummy column from both reductions. It contributes zero to the gradient. A different mask applies to a prediction position with no supervised label. That row contributes zero loss and zero gradient, and a mean divides by the number of supervised rows. For example, if the batch consists of the row above and a second ignored row, the mean is $\log(10/3)$ because just one row is supervised. An all-ignored batch has no mean loss. Decide whether to skip the update before dividing.

### Tensor parallelism in inference

For latency-bound decoding, tensor parallelism splits each layer's weight reads across $t$ devices, nearly dividing per-token latency by $t$ when communication is fast, at the price of two all-reduces per layer per token. These are small, so latency-bound, which makes their $\alpha$ term decisive. Head-sharded attention also shards the KV cache by heads (Chapter 44). For throughput-bound serving, replicating smaller tensor-parallel groups is often more efficient than one large group.

## Pipeline parallelism

### Stages, microbatches, and the bubble

Pipeline parallelism splits the $L$ layers into $p$ consecutive stages on $p$ devices. Stage $k$ receives activations from stage $k-1$, computes its layers, and sends its outputs to stage $k+1$. The backward pass flows in reverse. With one batch, only one stage works at a time. GPipe (Huang et al., 2019) splits the batch into $m$ microbatches. All $m$ forwards flow through the pipeline, then all $m$ backwards, and a synchronous optimizer step follows (a "flush"). Assume every stage takes the same forward time $t_f$ for one microbatch, and the same backward time $t_b$. Ignore communication and optimizer time. In the forward phase, filling the $p$ stages takes $p-1$ ticks before a new completed microbatch comes out at every tick. Finishing $m$ forwards takes $(m+p-1)t_f$. The backwards follow the reverse path and take $(m+p-1)t_b$. Each stage does $m(t_f+t_b)$ of useful work across the two phases. Dividing by total time gives useful fraction $m/(m+p-1)$, so the idle fraction (the bubble) is

```math
\frac{p-1}{m+p-1},\qquad\text{or relative to useful work,}\quad\frac{p-1}{m}.
```

With $p=8$ stages, $m=32$ microbatches gives a bubble of $`7/39\approx18\%`$. Reducing it needs $m\gg p$. The microbatches of one step form one optimizer batch, which is gradient accumulation by another name, so $m$ is limited by the global batch size divided by the data-parallel degree and the microbatch size. That is the central tension of pipeline parallelism.

**1F1B.** In GPipe, stage 0 holds the activations of all $m$ microbatches before any backward pass frees them, so its activation memory grows with $m$. The one-forward-one-backward schedule (PipeDream-Flush, used in Megatron) starts backward passes as soon as possible. After a warm-up of $p-k-1$ forwards at stage $k$, each stage alternates one forward and one backward. The bubble is the same, $(p-1)/m$ relative to useful work, but at most $p$ microbatches are in flight at stage 0, so activation memory is bounded by $p$ microbatches instead of $m$. The earliest stage holds the most.

**Interleaved stages.** If each device holds $v$ non-consecutive chunks of layers (device $k$ holds chunks $k,k+p,k+2p,\dots$), each microbatch passes through every device $v$ times with $1/v$ of the work each time. The bubble overhead relative to useful work shrinks to $\frac{p-1}{vm}$ (the idle fraction of total time is $\frac{p-1}{vm+p-1}$), at the cost of $v$ times as many point-to-point messages (Narayanan et al., 2021).

**Zero-bubble schedules.** The backward pass of a linear layer consists of two parts: the input gradient $\nabla X=\nabla YW^\top$, which the previous stage is waiting for, and the weight gradient $\nabla W=X^\top\nabla Y$, which nobody downstream needs until the optimizer step. Splitting them lets the weight-gradient computations be postponed to fill the bubble (Qi et al., 2024), at the cost of holding the needed activations longer and scheduling complexity. DeepSeek-V3's DualPipe additionally overlaps the communication of one direction with the computation of the other.

**Practice drawing a four-stage schedule.** Suppose forward time per microbatch is 2 ms and backward is 4 ms on each stage. With three microbatches, the first forward leaves stage 4 after $4\cdot2=8$ ms. The next two complete at 10 and 12 ms. After the forward flush, the three backwards complete over another $(3+4-1)\cdot4=24$ ms. In total the step takes 36 ms before synchronization or optimization, of which each stage spends $3(2+4)=18$ ms doing work. If stage 3 becomes slower because it runs a large additional layer, the equal-stage calculation no longer applies. Draw its actual dependency and communication times rather than substituting an average. [Huang et al., GPipe](https://proceedings.neurips.cc/paper_files/paper/2019/hash/093f65e080a295f8076b1c5722a46aa2-Abstract.html).

### Communication, balance, and memory

Between stages, each microbatch sends one activation of $sbh$ elements forward and its gradient backward, point to point. That is much less than tensor parallelism's per-layer all-reduces, and it is easy to overlap with compute, so pipeline stages can span nodes. Stages must be balanced, because the slowest stage sets the pace. Equal layer counts are not balanced when the first stage carries the embedding and the last stage carries the output projection and loss over a large vocabulary. Those stages are therefore given fewer Transformer layers. Activation checkpointing within stages changes their durations and must be included in balancing. Each stage stores only its layers' model states, so pipeline parallelism divides parameter memory by $p$. Pipeline parallelism composes with data parallelism: each stage's gradients are all-reduced among its data-parallel replicas, and these all-reduces can start as soon as the stage's last backward finishes. Tied weights (input embedding and output layer) live on the first and last stages and need their gradients summed across those two stages.

**Asynchronous pipelines.** PipeDream without flushes keeps multiple weight versions so that each microbatch's forward and backward use the same weights, which avoids the bubble at the cost of stale gradients and extra memory. Most large-scale training uses synchronous flushes so that optimization matches non-pipelined training exactly.

**Inference.** For decoding, pipeline parallelism adds latency (a token passes through all stages in sequence) without reducing it. It can sustain throughput when many requests fill the pipeline, and it is used when a model does not fit in one tensor-parallel group.

## Context parallelism

### Splitting the sequence

Suppose one long sequence exceeds the memory available to a single device. Split its $s$ token positions across $c$ devices. A token-wise layer, such as a feed-forward layer that applies the same function to each row, can process just its local $s/c$ positions. Attention couples positions. The query near the end of a document can use keys from the beginning even if those keys live on another device. An all-gather gives every rank a full copy of the keys and values. With a ring, each rank keeps its queries and receives one block of remote keys and values at a time.

Consider two devices. The first uses its local keys and values to compute part of a query's attention result while the other does the same for its own queries. They exchange the blocks, and each computes the contribution of the block it received. The denominator of the softmax includes the scores from both blocks that pass the attention mask. If the two blocks contain one allowed score and value each, with scores $0$ and $\log 3$ and values 10 and 18, their exponential weights are 1 and 3. Averaging the two block outputs would give 14. The shared softmax gives $(1\cdot10+3\cdot18)/(1+3)=16$. The exact merge below keeps the weight sum for every query and rescales it when the maximum changes, so even large scores can be combined safely.

With $c$ devices, processing the local block plus the $c-1$ remote blocks visits the entire sequence without materializing a full key-value copy on each device. In backward, the gradient for a key or value must include contributions from all query blocks that used it. As its block goes around the ring again, ranks can accumulate these contributions and return the resulting gradients to the block's owner. [Liu, Zaharia and Abbeel, RingAttention](https://proceedings.iclr.cc/paper_files/paper/2024/hash/1119587863e78451f080da2a768c4935-Abstract-Conference.html).

**Overlap condition.** Each step moves one key-value block of $2(s/c)n_{\text{kv}}d_{\text{head}}$ elements and computes attention of $s/c$ queries against $s/c$ keys, about $4(s/c)^2ad_{\text{head}}$ FLOPs for $a$ query heads. Compute grows quadratically in the block length while communication grows linearly, so communication can be hidden once $s/c$ exceeds a threshold proportional to $F\thinspace n_{\text{kv}}/(\text{BW}\thinspace a)$. Grouped-query attention lowers the threshold by shrinking the key-value blocks.

**Causal load balance.** With a causal mask and contiguous chunks, device 0's queries attend to almost nothing while device $c-1$'s attend to everything, so the last rank has about $2c-1$ times the allowed query-key pairs of the first rank for long equal chunks; its work is less than twice the mean rank's. These two ratios describe different aspects of the imbalance. **Zigzag** (or striped) partitioning splits the sequence into $2c$ chunks and gives device $i$ chunks $i$ and $2c-1-i$, one early and one late, so every device has the same number of unmasked query-key pairs. Ring steps whose block lies entirely in the future of a device's queries can be skipped.

**All-to-all alternative.** DeepSpeed-Ulysses switches layouts. Before attention, an all-to-all converts sequence-sharded $Q$, $K$, and $V$ into head-sharded tensors over the full sequence. Each device runs ordinary attention on $a/c$ heads, and a second all-to-all switches back. The per-device communication volume is $O(sh/c)$ per all-to-all, which is independent of $c$ in total and favourable on fast all-to-all networks. However, the parallel degree is limited by the number of heads (by KV heads under GQA). Hybrid schemes combine Ulysses within a node with ring attention across nodes.

Context parallelism divides activation memory and attention compute per device by $c$, and it does not divide parameters (combine with FSDP for that). For decoding over very long contexts, the KV cache can be sharded by sequence and the partial attention outputs merged with the online-softmax combination, the distributed version of FlashDecoding.

## Expert parallelism

Mixture-of-experts layers (Chapter 20) replace the dense MLP with $E$ experts and a router that sends each token to its top-$`k`$ experts. Expert parallelism places $E/e$ experts on each of $e$ devices. In the forward pass, each device computes routing for its tokens, an **all-to-all dispatch** sends each token's hidden vector to the devices holding its chosen experts, the experts run as grouped GEMMs on the tokens they received, and an **all-to-all combine** returns the outputs, which are weighted by the router probabilities and summed. The backward pass repeats both all-to-alls in reverse. Each token's hidden vector crosses the network up to $k$ times in each direction (fewer when the chosen expert is local), so per-layer traffic is about $2k\cdot sbh$ elements forward and the same backward, which is substantial on inter-node links.

**Load and capacity.** All-to-all buffers and expert batches are sized by a capacity factor $C$: each expert accepts at most $C\cdot k\cdot T/E$ tokens per batch of $T$ tokens, and overflow tokens are dropped (passed through the residual) or rerouted. Imbalance hurts twice. Statistically, underused experts learn little. Computationally, the busiest device sets the pace. Auxiliary load-balancing losses, router z-loss, bias-based balancing without auxiliary losses (DeepSeek-V3), and dropless implementations with grouped GEMMs over variable-sized groups address it (Chapter 20). **Device-limited routing** restricts each token's experts to a few nodes, bounding inter-node traffic. Communication can be overlapped by processing two microbatches in alternation, one computing while the other communicates.

Expert parallelism composes with data parallelism: the experts' gradients are reduced only among the ranks holding replicas of the same expert. With tensor parallelism, large experts may themselves be tensor-parallel ("expert tensor parallelism"). Generic ZeRO-3 over expert weights is a poor substitute, since it would gather all experts on every rank although each token uses only $k$ of them.

## Composing the dimensions

The world of $W$ devices is factored as $W=d\cdot t\cdot p\cdot c$, with expert parallelism usually carved out of the data-parallel and context-parallel dimensions for MoE layers. Each device belongs to one group along each dimension. Placement follows communication intensity. Tensor parallelism, with frequent blocking all-reduces, goes innermost, on NVLink. Context and expert parallelism, with large but overlappable transfers, come next. Pipeline parallelism, with small point-to-point transfers, can span nodes. Data parallelism, with one gradient synchronization per step, goes outermost. A configuration is chosen by fitting memory first (states divided by $t\cdot p$ and the sharding degree, activations by $t\cdot c$ and checkpointing) and then maximizing throughput subject to the global batch size: $d\cdot m\cdot b_{\text{micro}}\cdot s=$ global batch in tokens, and the bubble $(p-1)/(vm)$ requires $m$ large.

**Example.** Llama 3 405B was trained on up to 16,384 H100 GPUs using tensor, pipeline, context, and fully sharded data parallelism ([Dubey et al., 2024, Section 3.3](https://arxiv.org/html/2407.21783v3)). For a design with $t=8$ and $p=16$ on that many GPUs, the identity gives $d=128$ at $c=1$ and $d=8$ at $c=16$. These are arithmetic examples; changing $c$ without changing another factor cannot preserve the world size. Reported utilization depends on the model and training phase and is not a prediction for an arbitrary factorization. The rationale follows the analysis above: tensor parallelism stays inside NVLink, pipelining spans nodes, and data parallelism with sharding uses the rest.

## Deriving and checking a parallel layout

A useful layout is more than a tuple of degrees. It is a statement about which rank owns a tensor, which ranks have a replica, and where each gradient must be summed. The following derivations make those statements explicit. All numerical examples here are analytic budgets or single-process simulations; none is a measured multi-GPU speedup.

### Tensor-parallel backward and replicated parameters

For the MLP $Y=\phi(XA)B$, write $A=[A_1,\ldots,A_t]$ and stack the matching row blocks $B_i$. Rank $i$ computes $U_i=XA_i$, $Z_i=\phi(U_i)$, and $Y_i=Z_iB_i$. With upstream derivative $G=\partial L/\partial Y$, the local derivatives are

```math
\nabla B_i=Z_i^\top G,\qquad
D_i=(GB_i^\top)\odot\phi'(U_i),\qquad
\nabla A_i=X^\top D_i,\qquad
\nabla X=\sum_iD_iA_i^\top.
```

The forward reduces the partial $Y_i$; the backward reduces the partial input gradients. Weight gradients already belong to the ranks that own the corresponding weights. The laboratory compares all three derivatives against the unpartitioned network, rather than checking only forward outputs. A correct forward can hide a missing reduction in backward.

Biases expose an ownership trap. A row-parallel output bias is added once after summing the partial products. Adding the full bias on every rank before a sum multiplies it by $t$. A column-parallel bias is partitioned with the output columns and is added locally before the activation. Replicated normalization parameters require gradients from all token shards when sequence parallelism is used. Whether a library sums those gradients automatically depends on its tensor layouts and autograd mappings; the shape of the parameter alone does not answer the question.

Randomness is part of the same contract. A replicated residual stream must not accidentally become different on each rank because dropout used inconsistent masks, while distinct local token rows need appropriately distinct random draws. Check equivalence first with dropout disabled, then introduce a parallel random-number scheme. When comparing losses, use the same global loss normalization and do not average again merely because an intermediate tensor was replicated.

### A consistent communication-to-compute budget

Take a standard dense Transformer block with a $4h$ MLP, ignore the sequence-quadratic attention products for this estimate, and let $n=sb$ be the microbatch's number of token rows. Its parameter-projection forward costs about $24nh^2$ FLOPs; including backward gives $72nh^2$. With tensor degree $t$, each rank performs approximately $72nh^2/t$ FLOPs. There are four all-reduces per training block, two in forward and two in backward. Each reduces a bf16 $n\times h$ tensor, so the ring traffic sent by one rank is

```math
4\times2\frac{t-1}{t}\times2nh
=16\frac{t-1}{t}nh\ \text{bytes}.
```

At achieved arithmetic throughput $F$ and link bandwidth $\mathrm{BW}$, the full-step communication-to-compute ratio is therefore

```math
R_{\mathrm{TP}}\approx
\frac{16(t-1)nh/(t\mathrm{BW})}{72nh^2/(tF)}
=\frac{2(t-1)F}{9h\mathrm{BW}}.
```

For $h=8192$, $t=8$, and $F=300$ TFLOP/s, this gives 0.127 at 450 GB/s and 1.139 at 50 GB/s. A forward-only calculation has half the communication and one third of the compute, giving 1.5 times this ratio. Mixing total-step traffic with forward-only compute gives the wrong factor of three. A bandwidth ratio also omits collective startup latency, which dominates for small decode batches, and assumes GEMMs retain the same achieved $F$ after partitioning. This is why a memory-feasible tensor degree can still be slow. Measure the intended local matrix shapes and communication buffers before extrapolating.

### Vocabulary-parallel loss and its gradient

For local vocabulary slices $V_r$, the stable loss uses a global maximum $m$, a global normalizer $Z=\sum_r\sum_{v\in V_r}\exp(z_v-m)$, and the target logit from its owner. Then $L=m+\log Z-z_y$. On each rank the gradient remains local:

```math
\frac{\partial L}{\partial z_v}
=\frac{\exp(z_v-m)}{Z}-\mathbf1[v=y],\qquad v\in V_r.
```

The maximum is a numerical shift, not an additional learning signal; the shift dependence cancels because softmax probabilities sum to one. Implementations can detach the stabilizing maximum and supply the analytic backward. Check extreme logits, targets on every vocabulary shard, and ignored target positions. For uniform label smoothing $\epsilon$, the target becomes $(1-\epsilon)\mathbf1[v=y]+\epsilon/V$, and the loss additionally needs the sum of log probabilities across vocabulary shards. Applying a local $V_r$-way smoothed target on every rank changes the objective.

This partition saves the full logits gather, but the output projection still has a backward reduction into its replicated or sequence-sharded hidden states. Saving communication at the loss does not remove the projection's gradient ownership requirements.

### Keep padding outside a vocabulary reduction

Take two vocabulary shards. Rank 0 owns tokens 0 and 1 and stores logits $\log 1,\log 2$. Rank 1 owns tokens 2 and 3 and stores $\log 3,\log 4$, followed by filler lanes for the kernel shape. For target token 2, the maximum among real tokens is $\log 4$. Subtract it before exponentiating; the sum is $(1+2+3+4)/4=2.5$. Only rank 1 contributes the target logit $\log 3$. The loss is $\log 4+\log 2.5-\log 3=\log(10/3)$. The local gradients are $(0.1,0.2)$ and $(-0.7,0.4)$. Do not include padded IDs in the maximum or the sum. Even a filler logit of zero would change the denominator, since its exponential is one. An ignored training row has no target owner, does not contribute to the supervised-token count and has zero gradient.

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

### Pipeline scheduling is constrained by memory and statistics

The balanced flush formula assumes identical stage times and no exposed transfers. In steady state the busiest stage determines the rate: if one stage costs 1.5 time units and the other three cost 1, useful aggregate work is 4.5 units per microbatch while available capacity over one steady-state interval is $4\times1.5=6$. Utilization cannot exceed 75% even with arbitrarily many microbatches. Increasing $m$ removes startup and drain effects, not this imbalance. Splitting layers equally is therefore insufficient when embeddings, output vocabulary projections, or different attention lengths concentrate work on one stage.

For fixed global batch $B$ sequences, data degree $d$, and microbatch size $b$, the count is $m=B/(db)$. Larger $d$ reduces the pipeline's supply of microbatches. If $B=512$, $d=16$, $b=2$, and $p=8$, then $m=16$ and the ideal idle fraction is $`7/23=30.4\%`$. Reducing $b$ to 1 doubles $m$ and reduces the idle fraction to $`7/39=17.9\%`$, but can make GEMMs less efficient. Increasing the global batch would also shrink the bubble, but changes the optimization experiment. The decision needs both the measured microbatch kernel efficiency and the statistical batch-size constraint of Chapter 41.

A synchronous flush holds a single optimizer version through all microbatches. Asynchronous scheduling without that guarantee changes which parameters generated the activations and gradients; weight stashing makes the two passes consistent with each other but does not remove staleness relative to the latest optimizer state. An interview answer should state which schedule and version semantics its formula assumes.

**Solve the ordered stage assignment.** For nonnegative per-layer costs, try a maximum allowed stage cost $C$. Scan in layer order and start a new stage when adding the next layer would exceed $C$. The greedy scan uses the fewest stages for that cap: its first stage ends as late as any feasible first stage. Repeating the argument on the remaining layers establishes the result. A larger cap cannot increase the number of stages needed, so binary search can find the smallest feasible cap for integer costs. With 32 unit-cost blocks, a cost of 0.3 for the embedding and 2.5 for the head, any cap below 5 leaves room for at most 4 blocks in the first stage, 2 in the last, and 4 in each of six middle stages. That accounts for at most 30 blocks. At cap 5, use counts $(4,4,4,4,4,5,5,2)$. They sum to 32 and each stage fits after adding the boundary costs. A stage report must distinguish Transformer blocks from the extra embedding and head items. The argument assumes additive costs. Profile the resulting split when transfers or activation limits depend on where cuts occur.

**Count a pipeline boundary once in each direction.** Suppose a microbatch has two sequences of 2,048 tokens and hidden width 8,192. An unsharded BF16 activation sent from one stage to the next has $2\cdot2{,}048\cdot8{,}192\cdot2=67{,}108{,}864$ bytes, or 64 MiB. The upstream stage sends that activation in forward and receives the corresponding 64 MiB gradient in backward. The downstream stage does the reverse. Across one boundary, 32 microbatches send 2 GiB forward and 2 GiB backward. If each boundary tensor is evenly partitioned across eight matching rank pairs, one pair transfers one eighth of each amount. If each rank holds a replica, dividing by eight is wrong. State which tensor axes are sharded at the boundary before converting bytes into time.

### Distributed attention is an associative reduction

The state of an attention computation for one query can be stored as a maximum $m$, an unnormalized mass $\ell$, and an unnormalized value vector $u$. For disjoint key blocks $A,B$, merge their states as

```math
m=\max(m_A,m_B),\qquad
\ell=e^{m_A-m}\ell_A+e^{m_B-m}\ell_B,\qquad
u=e^{m_A-m}u_A+e^{m_B-m}u_B.
```

The final attention output is $u/\ell$. In exact arithmetic this merge is associative because it represents the same sums of exponentials and exponential-weighted values regardless of grouping. A ring, tree, or local tiling can therefore use the same reduction algebra. Floating-point order changes rounding, so equality should be checked within tolerance, not bitwise.

A fully masked block has zero mass and must contribute zero. Representing it by $m=-\infty$, $\ell=0$, $u=0$ requires an explicit branch when both merged blocks are empty; blindly evaluating $e^{-\infty-(-\infty)}$ creates NaNs. The code below tests such empty blocks. In backward, a remote key or value receives contributions from every query shard that used it; circulating only the forward KV data and retaining local-query derivatives is insufficient, just as a detached gather is insufficient in Chapter 25.

The causal workload of a token at zero-based position $j$ is $j+1$ allowed keys. For a sequence of 128 tokens on four ranks, contiguous 32-token chunks have counts 528, 1,552, 2,576, and 3,600. Pairing early and late chunks gives 2,064 pairs per rank. This balances the exact unmasked work count, not necessarily wall time: kernels may compute masked tiles, and communication, tile shapes, and scheduling still matter. GQA reduces KV traffic but does not reduce the number of query heads whose score products must be computed.

![Attention states merge after rescaling to a common maximum. The final normalization produces the same mathematical output as attention over all key blocks.](../diagrams/attention-state-merge.pdf)

### Expert capacity, dropped assignments, and group ownership

With $T$ tokens, $E$ experts, and one independently uniform destination per token, the load of a fixed expert is $X\sim\mathrm{Binomial}(T,1/E)$. At capacity $C$, expected overflow assignments across all experts are

```math
E\thinspace\mathbb E[(X-C)_+]
=E\sum_{x=C+1}^T(x-C)\Pr(X=x).
```

For top-$`k`$ routing without replacement, a fixed expert instead has marginal inclusion probability $k/E$ under a uniform router, so its load is $\mathrm{Binomial}(T,k/E)$ even though loads of different experts are dependent. Real routers are not uniform, and capacity based on the mean does not guarantee that nothing is dropped. If overflow is rerouted, the new traffic and numerical objective differ from simply dropping an assignment; if a token retains only one of its two experts, whether its mixture weights are renormalized matters as well.

For a forward dispatch and combine, an ideal uniform router sends roughly $2kT(1-1/e)hb_{\mathrm{elem}}$ remote bytes globally, for expert degree $e$. Divide by $e$ for mean sent bytes per rank when tokens are evenly assigned to source ranks. This counts payload, excludes routing indices and padding, and assumes both directions carry the same precision. A skewed router makes the busiest receiver slower even when total bytes are unchanged. Dropless execution avoids the dropped-assignment objective but needs memory and compute for the actual busiest expert; it does not make imbalance free.

Finally distinguish the process groups. A dense parameter replicated over the expert dimension may need a reduction over that dimension, while an expert parameter is reduced only across replicas of that expert. Multiplying every parallel degree independently can create more ranks than the cluster contains: expert placement often reuses another group. Write one example rank coordinate and trace a token, its expert weights, and their gradients before accepting a proposed mesh.

### Laboratory: gradients, attention merging, and routing tails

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

## Schedules, overlap and placement in depth

The sections above derive each form of parallelism and its basic cost. An expert interview goes further: when two-dimensional tensor parallelism beats the one-dimensional kind, how tensor-parallel communication is hidden, how zero-bubble pipelines remove most of the bubble without more memory, how to balance stages, how the three context-parallel schemes compare in volume and in balance under document masks, when expert-parallel all-to-all can be hidden, how sharding decisions compose as placement algebra, and how a layout is chosen with an explicit cost model. The laboratory at the end checks each derivation in a single CPU process; none of its numbers is a multi-GPU measurement.

### Two-dimensional tensor parallelism

Megatron's tensor parallelism splits the weights along one dimension and keeps the activations replicated (or, with sequence parallelism, sharded only between the parallel regions), so every rank receives about $2\frac{t-1}t nh$ elements per column-and-row pair, a volume that does not shrink as $t$ grows. Two-dimensional schemes arrange the $t=q^2$ ranks in a $q\times q$ grid and partition both the activations and the weights into $q\times q$ blocks. In SUMMA-style multiplication of $X\in\mathbb R^{n\times h}$ by $W\in\mathbb R^{h\times h'}$, step $k$ broadcasts block column $k$ of $X$ along the grid's rows and block row $k$ of $W$ along its columns, and every rank adds the product of the two blocks it received to its output block. A rank receives $\frac{q-1}q(nh+hh')/q$ elements per product: both terms fall like $1/\sqrt t$, but the weights now move as well. The laboratory runs SUMMA on a $4\times4$ grid, checks the product, and counts exactly this volume (672 elements per rank in its small example). For an MLP pair with $n=h=8192$ and $h'=4h$, counting both products of the pair for 2D, a rank receives 100.7 million elements with 1D and 218.1 million with 2D at $t=4$, 125.8 against 163.6 million at $t=16$, and 132.1 against 95.4 million at $t=64$; with $n=h$ the two are equal near $t\approx30$. Two-dimensional and the 2.5D and 3D variants (Optimus by Xu et al., 2021; Tesseract by Wang et al., 2021; 3D tensor parallelism by Bian et al., 2021) therefore pay off only at tensor-parallel degrees well beyond one NVLink domain of 8, which is why 1D Megatron with sequence parallelism remains the default, and why these schemes regain interest with 72-GPU NVLink domains.

### Overlapping tensor-parallel communication with computation

Tensor-parallel collectives sit between dependent matrix products, so they cannot simply run in the background. They can be decomposed. With sequence parallelism, the column-parallel GEMM of a block needs the all-gather of the sequence-sharded input $X=[X_0;\dots;X_{t-1}]$. Instead of gathering first, rank $i$ multiplies the chunk it already holds by its weight shard, $X_iW_i$, while sending that chunk to its neighbour in a ring and receiving the next one; after $t$ steps it has computed all $t$ row blocks of $XW_i$. The reduce-scatter after the row-parallel GEMM decomposes the same way in reverse. If the whole GEMM takes $T_{\mathrm{comp}}$ and the all-gather $T_{\mathrm{comm}}$, step $k$ can start when chunk $k$ has arrived, after $k$ ring hops, so the total time is

```math
\max\Big(T_{\mathrm{comp}},\ T_{\mathrm{comm}}+\frac{T_{\mathrm{comp}}}t\Big),
```

against $T_{\mathrm{comp}}+T_{\mathrm{comm}}$ unoverlapped. The laboratory's step simulation with $t=8$ reproduces it: at the NVLink ratio of 0.13 from the cost model above, and at 0.5, the decomposed version takes exactly the compute time; at the inter-node ratio of 1.14 it takes 1.265 instead of 2.14. The method is known as collective matmul in XLA and as asynchronous tensor parallelism in PyTorch; its costs are smaller GEMMs (each chunk is $1/t$ of the rows, so tensor-core efficiency can drop), SMs and memory bandwidth used by the copies, and code complexity. Domino (Wang et al., 2024) instead splits the batch and the weights into independent slices, so that the communication of one slice overlaps the computation of another without decomposing a single GEMM.

### Zero-bubble pipelines and their memory

The backward pass of a linear layer consists of two products: the input gradient $B$, $\nabla X=\nabla Y\thinspace W^\top$, which the previous stage waits for, and the weight gradient $W$-pass, $\nabla W=X^\top\nabla Y$, which nothing waits for until the optimiser step. Let one microbatch's passes on one stage take $T_F$, $T_B$ and $T_W$. In 1F1B the backward runs $B$ and $W$ together, and the bubble per stage is $(p-1)(T_F+T_B+T_W)$. Qi et al.'s ZB-H1 schedule (2023) keeps 1F1B's order of $F$ and $B$ but lets stage $d$ (counted from 0) postpone its $W$ passes by $d$ microbatches. Each $B$ then reaches the previous stage earlier by the omitted $T_W$, the drain at the end is filled by the postponed $W$ passes, and the bubble falls to

```math
(p-1)(T_F+T_B-T_W),
```

a third of 1F1B's when the three times are equal. The memory does not grow. A microbatch whose $B$ is done but whose $W$ is pending keeps only the activations $W$ needs (the layer inputs and the output gradients, smaller than what $B$ needs), so stage $d$ holds $p-d$ microbatches at $B$'s cost and $d$ at $W$'s, never more than the $p$ full microbatches of 1F1B's first stage. ZB-H2 allows about $2p-1$ microbatches at $B$'s cost and removes the bubble almost entirely; a third ingredient bypasses the synchronisation of the optimiser step (global gradient-norm clipping and NaN checks) that would otherwise reintroduce a bubble at the end of every step. The paper also searches for schedules automatically under a memory limit, and its follow-up builds schedules from repeated building blocks whose lifespan sets peak memory, reaching half of 1F1B's activation memory at comparable throughput (Qi et al., 2024).

The laboratory simulates both schedules with their dependencies. For $p=4$ and $m=16$ with equal pass times the bubble fractions are 0.158 for 1F1B and 0.059 for ZB-H1, and for $p=8$, $m=32$ they are 0.179 and 0.068, exactly the formulas; with $T_F=1$, $T_B=1.2$ and $T_W=0.8$ (the paper's observation that $T_W< T_F< T_B$ with $T_B+T_W=2T_F$) ZB-H1 gives 0.093, again equal to the formula. The count of microbatches alive from $F$ to $W$ is $p-d$ on stage $d$ for 1F1B and $p$ on every stage for ZB-H1, the extra ones holding only $W$'s smaller activations. A greedy scheduler that runs a $W$ whenever a stage would otherwise idle does not reach these bubbles: it spends the $W$ passes early and has none left to fill the drain, which is why the handcrafted order matters.

DeepSeek-V3's DualPipe goes further for the communication-heavy case of cross-node expert parallelism. It splits each chunk into attention, all-to-all dispatch, MLP and all-to-all combine, and pairs a forward chunk of one microbatch with a backward chunk of another so that the computation of each hides the communication of the other; it feeds microbatches from both ends of the pipeline, which requires two copies of the parameters on some stages (affordable when expert parallelism has already divided the parameters). The report summarises its bubble and memory against 1F1B and ZB1P in a table, with fewer bubbles at a modest increase of peak activation memory.

### Balancing stages

The slowest stage sets the pipeline's rate, so stage boundaries are a partition problem: given per-layer costs $c_1,\dots,c_L$, split them into $p$ contiguous groups to minimise the largest group sum. With prefix sums $S_j$, the minimal bottleneck $B_k(j)$ for the first $j$ layers in $k$ stages satisfies

```math
B_k(j)=\min_{i< j}\max\big(B_{k-1}(i),\ S_j-S_i\big),
```

an $O(pL^2)$ dynamic program (binary search on the bottleneck with a greedy check is faster). For 32 identical layers of cost 1, an embedding of cost 0.3 and an output projection with its loss of cost 2.5 on 8 stages, equal layer counts give a largest stage of 6.5 and utilisation 0.669; the optimal partition (5, 4, 4, 4, 4, 5, 5 and 3 layers, with the loss's stage given fewer) gives 5.0 and 0.870 in the laboratory. Real costs must be measured per layer, include recomputation if a stage checkpoints, and include memory, since the first stage holds the most in-flight activations.

### Context parallelism: thresholds, volumes and balance

*Ring attention’s overlap threshold.* Let $L=s/c$ be the number of local tokens when $c$ ranks split a sequence of length $s$. In one ring step, count about $4L^2h$ FLOPs to score and aggregate a block pair, where $h$ is the total query head width. The received block holds $2Lh_{\mathrm{kv}}$ key and value elements, with $h_{\mathrm{kv}}$ the total width of the key–value heads. If each transmitted element takes $b$ bytes, the transfer moves $2bLh_{\mathrm{kv}}$ bytes. At achieved compute rate $F$ FLOP/s and link bandwidth $\mathrm{BW}$ bytes/s, the compute time can cover the transfer in steady state only if

```math
\frac{4L^2h}{F}\ge\alpha+\frac{2bLh_{\mathrm{kv}}}{\mathrm{BW}},
```

where $\alpha$ is the transfer startup time. Dropping $\alpha$ and dividing by positive $L$ yields the bandwidth-only threshold $L\ge F b h_{\mathrm{kv}}/(2\mathrm{BW}h)$.

For BF16, $b=2$. With eight query heads per key–value head, 400 TFLOP/s and a 50 GB/s link, that gives $L\ge1{,}000$ tokens per rank. If a step performs half the dense block’s useful work and sends the same data, the bandwidth-only threshold doubles. Check each rank’s schedule rather than using that factor blindly. This calculation covers transfer hiding in a steady-state forward step. The first transfer, the tail, causal imbalance, backward traffic and resource contention still matter for end-to-end time.

*All-gather and Ulysses.* Llama 3 used a simpler scheme: all-gather the keys and values of the whole sequence, then compute the local queries' attention against all of them (Llama 3 report, Section 3.3). Its volume per rank is the same as the ring's, $\frac{c-1}cs\cdot2h_{\mathrm{kv}}$ elements, it is not overlapped, but with grouped-query attention the keys and values are small relative to the attention computation, and the report chose it because it supports document masks more easily and its exposed latency is small. Llama 3 also used zigzag chunks for balance and kept FSDP's parameters gathered between forward and backward to avoid a second all-gather. DeepSpeed-Ulysses instead re-partitions by heads with all-to-alls of $Q$, $K$, $V$ and the output, receiving about $\frac{c-1}c\frac sc(2h+2h_{\mathrm{kv}})$ elements per rank. The ring's volume grows with $s$ and does not fall with $c$; Ulysses's falls with $c$. In the laboratory, at $s=131{,}072$ a rank receives 0.47 GB by ring or all-gather and 0.53 GB by Ulysses at $c=8$, but 0.52 against 0.15 GB at $c=32$; at a million tokens and $c=32$, 4.16 against 1.17 GB. Ulysses's degree is limited by the number of key–value heads (8 here), so $c=32$ requires replicating keys and values or combining it with a ring, as USP (Fang and Zhao, 2024) and LoongTrain (Gu et al., 2024) do, placing the head-parallel group inside a node and the ring across nodes.

*Balance under document masks.* Training on packed sequences with document masks makes the attention work of a token proportional to its position within its own document, not within the sequence, so neither contiguous chunks nor zigzag pairs balance it. In the laboratory, a 65,536-token sequence packed with 16 documents of random lengths on 8 ranks gives a ratio of the busiest rank's work to the mean of 2.28 with contiguous chunks and 1.70 with zigzag, while cutting the sequence where the cumulative work crosses multiples of $1/c$ of the total gives 1.00. That cut gives ranks unequal numbers of tokens, which unbalances the linear layers and the memory instead, so production systems balance a weighted combination of attention and token counts, or regroup sequences dynamically across data- and context-parallel ranks, as ByteScale does at 2-million-token contexts (Ge et al., 2025).

### Expert parallelism: load tails and the overlap condition

The busiest expert sets the time of an expert-parallel layer. With $Tk$ assignments spread uniformly over $E$ experts, each expert's load is approximately Poisson with mean $\mu=Tk/E$, and the expected maximum over $E$ experts is about $\mu+\sqrt{2\mu\ln E}$ for large $\mu$, the Gaussian extreme-value estimate. The laboratory finds a mean maximum of 295 against the estimate 302 for 64 experts with mean load 256 (1.15 times the mean), and 2,178 against 2,199 for 256 experts with mean load 2,048 (1.06 times). Even a perfectly balanced router therefore loses 6 to 15% to sampling fluctuations at these sizes, and capacity factors around 1.25 are sized to this tail plus the router's own imbalance (Chapter 20).

Whether the all-to-all can be hidden follows from a ratio. Per token and per selected expert, dispatch moves $h$ elements (in FP8 in DeepSeek-V3, one byte each) and combine moves $h$ back (in BF16, two bytes), while the expert's SwiGLU MLP of width $f_e$ performs $6hf_e$ FLOPs. With a fraction $\rho$ of the assignments remote, the ratio of all-to-all time to expert compute is

```math
\frac{T_{\mathrm{a2a}}}{T_{\mathrm{expert}}}=\frac{3h\rho/\mathrm{BW}}{6hf_e/F}=\frac{\rho F}{2f_e\mathrm{BW}}.
```

With $F=400$ TFLOP/s, DeepSeek-V3's expert width $f_e=2048$ and 50 GB/s per GPU across nodes, the laboratory gives 1.71 for $\rho=7/8$, 0.78 for $\rho=0.4$, and 0.21 at NVLink-class 400 GB/s. Fine-grained experts make the ratio worse, because $f_e$ is small. This is the arithmetic behind DeepSeek-V3's statement that cross-node expert parallelism gave a computation-to-communication ratio of about 1:1, and behind its remedies: node-limited routing, which caps the number of nodes per token and forwards within a node over NVLink (reducing $\rho$ on the slow links; Chapter 20 derives the expected number of nodes), FP8 dispatch, warp-specialised communication kernels on 20 SMs, and DualPipe's pairing of one microbatch's computation with another's communication. Comet (Zhang et al., 2025) overlaps at a finer granularity, splitting the expert GEMMs so that each tile's communication overlaps another tile's computation.

### Placements: shard, replicate, partial

Every layout above can be written as placement algebra on a device mesh, which is how GSPMD, DTensor and similar systems represent it (Chapter 47). On each mesh dimension a tensor is *replicated* (R), *sharded* along one of its dimensions (S0 for rows, S1 for columns), or *partial* (P): every rank holds a summand and the true value is their sum. For a product $Y=XW$ the rules follow from block matrix multiplication. R × S1 gives S1 with no communication (column parallelism); S0 × R gives S0 (data or sequence parallelism); S1 × S0 contracts a sharded dimension and gives P, which an all-reduce turns into R or a reduce-scatter into S0 (row parallelism, and the sequence-parallel variant); S0 × S1 shards two different rows and columns and requires gathering one operand first. Elementwise operations preserve S placements and must not be applied to P, which is the placement-algebra form of the rule that GELU cannot run before the all-reduce of a row-parallel product. The laboratory implements these rules and composes them into the Megatron MLP, R × S1 → S1, GELU, S1 × S0 → P, then all-reduce to R or reduce-scatter to S0, and checks both against the unsharded computation to $10^{-14}$. Sharding propagation in a compiler applies such rules to every operation and inserts the collectives the placements require; an automatic planner such as Alpa searches over placements with a cost model.

### Choosing a layout with a cost model

A layout search makes the rules of the composition section explicit. The laboratory enumerates tensor degree $t\in\lbrace1,2,4,8\rbrace$ (inside a node), pipeline degree $p\in\lbrace1,\dots,16\rbrace$, context degree $c\in\lbrace1,2\rbrace$, per-layer checkpointing on or off, and FSDP or ZeRO-1 over the data-parallel ranks, for a 70B dense model ($h=8192$, 80 layers, $h_{\mathrm{kv}}=1024$, $f=28{,}672$) on 1,024 GPUs with a global batch of 1,024 sequences of 8,192 tokens. Memory combines the model states of Chapter 40 divided by the sharding, and the modern-block activation formula of Chapter 40 divided by $t$ and $c$, times the layers per stage and the in-flight microbatches. Time combines the compute $6\Psi$ per token (plus a third with recomputation) at 400 TFLOP/s, the tensor-parallel ratio derived earlier, the pipeline bubble $(p-1)/(m+p-1)$, and data-parallel traffic over 50 GB/s exposed beyond the time available to hide it; context-parallel and pipeline transfers are assumed hidden, and attention FLOPs and the efficiency loss of smaller GEMMs are ignored. Of 160 candidates, 110 fit in 72 GB. The fastest are $t=4$ with FSDP over 256 ranks and no pipeline (9.30 s per step), $t=4$, $p=2$, $c=2$ with ZeRO-1 (9.88 s) and $t=8$ without a pipeline (10.13 s); small tensor degrees fail differently, for example $t=2$, $c=2$ with FSDP fits but exposes 8.3 s of data-parallel traffic per step. The ranking depends on every assumption, which is its point: the model shows which constraint binds for each candidate (memory, bubble, tensor-parallel communication or data-parallel traffic), and that is what an interviewer wants to hear before any measurement.

### Research state, 2024–2026

Frontier training runs combine all of these dimensions. Llama 3's 405B model used tensor, pipeline, context (all-gather) and fully sharded data parallelism on up to 16,384 GPUs; DeepSeek-V3 used 16-way pipeline parallelism with DualPipe, 64-way expert parallelism across 8 nodes and ZeRO-1 data parallelism, with no tensor parallelism. Research directions are zero-bubble and memory-controlled schedules (Qi et al., 2023, 2024), communication–computation overlap inside tensor and expert parallelism (Domino, Comet, asynchronous tensor parallelism in TorchTitan), hybrid head- and sequence-parallel attention for million-token contexts (USP, LoongTrain, ByteScale), and compiler-based placement (GSPMD, SimpleFSDP). The open problems are dynamic: variable sequence lengths, routing imbalance and failures all break the static meshes these methods assume.

### Laboratory: schedules, overlap, placement and layouts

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

## Implementation laboratory

The following single-process code checks the tensor-parallel MLP and attention against unsplit versions, implements the vocabulary-parallel cross-entropy, simulates GPipe, 1F1B, and interleaved schedules to measure bubble fractions and in-flight microbatches, checks ring attention with zigzag partitioning against full causal attention and measures its load balance, and simulates expert-parallel dispatch with a capacity factor.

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

**Measured results.** The tensor-parallel MLP and attention matched the unsplit computations to $10^{-13}$ in float64, while applying GELU to row-parallel partial products before summing them gave an error of 11, which shows why the pairing order matters. The vocabulary-parallel cross-entropy matched PyTorch's exactly. The schedule simulator (backward twice as long as forward) gave bubble fractions equal to $(p-1)/(m+p-1)$ for GPipe and 1F1B: 0.273 for $p=4,m=8$ and 0.179 for $p=8,m=32$. The maximum number of microbatches in flight at stage 0 was $m$ (8 and 32) for GPipe and $p$ (4 and 8) for 1F1B. The interleaved schedule with $v=2$ reduced the bubble to $(p-1)/(vm+p-1)$, 0.158 and 0.099. The simulator's interleaved order is a simplified GPipe-style order per group of $p$ microbatches, not Megatron's interleaved 1F1B, so its in-flight count (16 and 64 chunk-microbatches) overstates the memory of the production schedule. Ring attention with zigzag partitioning matched full causal attention to $7\times10^{-16}$, with 520 unmasked query-key pairs on every rank, against 136, 392, 648, and 904 for contiguous chunks. With a mildly skewed router, expert loads ranged from 483 to 1,748 assignments against a capacity of 1,280, so 658 of 8,192 assignments (8%) were dropped, and 75% of assignments crossed devices, as expected for 4 devices with random routing.

## Interview questions with model answers

**"Explain Megatron tensor parallelism for an MLP."** Split the first weight by columns and the second by rows. The GELU applies to column slices independently, so each device computes $\phi(XA_i)B_i$ with no communication, and one all-reduce sums them. Backward has one all-reduce for the input gradient. Attention is split by heads in the same way, so there are two all-reduces per layer in each direction.

**"Why is tensor parallelism kept within a node?"** It performs blocking all-reduces of the full activation twice per layer in each direction. The communication-to-compute ratio is about $2(t-1)F/(9h\thinspace \text{BW})$, which is small on NVLink but near or above one on inter-node networks.

**"What is the pipeline bubble, and how do you reduce it?"** It is the fraction $(p-1)/(m+p-1)$ of time that stages idle while the pipeline fills and drains. Reduce it with more microbatches, interleaved virtual stages (dividing it by $v$), or zero-bubble scheduling that fills it with deferred weight-gradient work. 1F1B does not reduce the bubble. It bounds activation memory to $p$ microbatches.

**"How does ring attention stay exact?"** Each device keeps per-query online-softmax statistics and an unnormalized output. Incoming key-value blocks are merged with the associative rescaling rule, so the final normalized output equals full attention regardless of block order.

**"Why zigzag partitioning?"** Under a causal mask, contiguous sequence chunks give later ranks far more work. Giving each rank one early and one late chunk equalizes the number of unmasked pairs.

**"What limits expert parallelism?"** All-to-all traffic of about $k$ hidden vectors per token in each direction, twice per layer and again in backward, combined with load imbalance, which makes the busiest device the bottleneck. Mitigations include capacity factors, balancing losses or biases, device-limited routing, and overlapping communication with computation of another microbatch.

**"How would you lay out 1,024 GPUs to train a 70B dense model?"** Use $t=8$ within each node. Choose $p$ so that states fit with FSDP across data-parallel ranks (perhaps $p=4$), use $d=32$ with sharding, and add context parallelism only for long sequences. Check that the global batch supports $m\gg p$ and enough tokens per data-parallel rank. Then measure MFU, and adjust microbatch size and checkpointing.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Model-parallelism questions ask for communication volumes, bubble fractions, and the reasons a particular dimension of parallelism goes on a particular network link.

**Q1 (math). "How much does tensor parallelism communicate per Transformer layer, and how long does it take?"** Megatron-style tensor parallelism needs two all-reduces of the activation tensor of shape $B\times S\times h$ in the forward pass (after the attention output projection and after the MLP's second matrix) and two in the backward pass (Chapter 42's main text). For $h=8192$, $S=4096$, and a micro-batch of one sequence in bfloat16, each tensor is $64$ MiB ($67$ MB). A ring all-reduce over $t=8$ GPUs moves $2\times\frac78\times67\approx117$ MB per GPU, about $0.26$ ms at 450 GB/s, so four of them cost about $1.0$ ms per layer. The layer's compute, forward and backward, is about $72BSh^2$ FLOPs (three times the forward pass's $24BSh^2$, ignoring the attention-score term); at 40% of $10^{15}$ FLOP/s, divided over 8 GPUs, that is about $6.2$ ms per GPU, so communication adds roughly 17% unless it is overlapped. The ratio of communication to computation is independent of the micro-batch size, so the overhead does not shrink with batching. Across nodes, at a ninth of the bandwidth, the same all-reduces would take several milliseconds and exceed the computation, which is why tensor parallelism stays within a node.

**Q2 (depth). "What does sequence parallelism add to tensor parallelism?"** In plain tensor parallelism, the LayerNorm, dropout, and residual operations between the parallel regions are replicated on all $t$ GPUs, each holding the full $B\times S\times h$ activations, which dominates activation memory at large $t$. Sequence parallelism (Korthikanti et al., 2022) splits these regions along the sequence dimension, so each GPU holds $S/t$ tokens' activations there. The all-reduce at the end of each tensor-parallel region is replaced by a reduce-scatter (which leaves each GPU with the summed result for its sequence slice) and the entry into the next tensor-parallel region by an all-gather. A reduce-scatter plus an all-gather moves the same data as one all-reduce, so communication is unchanged, while activation memory in those regions falls by a factor $t$. Combined with selective recomputation, this reduced activation memory enough to train large models without full checkpointing. Note that this "sequence parallelism" differs from context parallelism, which splits the sequence across attention as well (Q5).

**Q3 (math). "Give the pipeline bubble fraction for GPipe and 1F1B, and the effect of interleaving."** With $p$ pipeline stages and $m$ micro-batches per step, each stage is idle while the pipeline fills and drains, for $p-1$ micro-batch slots in each of the forward and backward phases. The bubble fraction is $(p-1)/(m+p-1)$ for both GPipe and the one-forward-one-backward (1F1B) schedule. With $p=8$ and $m=32$, it is $`7/39\approx18\%`$; with $m=128$, $`5.2\%`$. The difference between the two schedules is memory: GPipe runs all forward passes first and holds activations for all $m$ micro-batches, while 1F1B starts backward passes as early as possible and holds at most $p$ micro-batches' activations. The interleaved schedule assigns each GPU $v$ non-contiguous chunks of layers, which divides the bubble by $v$, to $(p-1)/(v\thinspace m+p-1)$ approximately, at the cost of $v$ times more point-to-point communication. Zero-bubble schedules (Qi et al., 2024) split the backward pass into the input-gradient and weight-gradient parts and use the weight-gradient computations, which have no dependencies on the next stage, to fill the bubble.

**Q4 (depth). "Ring attention or Ulysses for context parallelism?"** Ring attention keeps each GPU's queries fixed and passes key–value blocks around a ring of GPUs, combining partial results with the online-softmax merge of Chapter 39, Q1; communication of each KV block overlaps with computation on the previous one, so it scales to long sequences as long as the per-block compute exceeds the transfer time, and the number of GPUs is not limited by the model's structure. DeepSpeed-Ulysses instead uses an all-to-all to redistribute the activations from a sequence split to a head split before attention, computes full-sequence attention for a subset of heads on each GPU, and transposes back afterwards; its communication per GPU is constant as the number of GPUs grows with the sequence length, but the degree of parallelism is limited by the number of heads (and with grouped-query attention, by the number of KV heads, or it requires replication). Practical systems combine them, Ulysses within a node and rings across nodes, with load balancing for causal masks (zigzag partitioning, as the short questions above discuss).

**Q5 (math). "Show that splitting an MLP column-wise then row-wise across devices gives the same result as the unsplit MLP."** For $Y=\phi(XA)B$ with an elementwise $\phi$, write $A=[A_1,\dots,A_t]$ by columns and $B=[B_1;\dots;B_t]$ by rows with matching blocks. Then $XA=[XA_1,\dots,XA_t]$, $\phi$ acts on each block independently, so $\phi(XA)=[\phi(XA_1),\dots,\phi(XA_t)]$, and $\phi(XA)B=\sum_i\phi(XA_i)B_i$. Each device computes one term of the sum and a single all-reduce adds them. The identity fails if $\phi$ mixes columns, for example a softmax or a normalization over the hidden dimension in the middle of the MLP, which is why such operations cannot be placed inside a tensor-parallel region without extra communication; and for gated MLPs the gate and up projections must be split identically (Chapter 42's main text). The laboratory checks the identity numerically, including the failure of the row-first split.

**Q6 (debugging). "A 3D-parallel job hangs at the first step without an error. What are the likely causes?"** Collectives must be issued in the same order with matching shapes by every rank of each process group; a hang usually means one rank is waiting in a collective that others never call or call in a different order. Typical causes: a conditional that skips a collective on some ranks (for example logging or evaluation only on rank 0 that involves a collective); process groups created in different orders on different ranks; pipeline stages with mismatched send and receive shapes or dtypes; uneven numbers of micro-batches across data-parallel replicas (a data loader that gives one rank one more batch); and a mismatch in model configuration between ranks. Diagnose with `NCCL_DEBUG=INFO`, `TORCH_DISTRIBUTED_DEBUG=DETAIL`, PyTorch's flight recorder of recent collectives, and stack dumps of all ranks (py-spy), looking for the rank that is in a different place. Timeouts set too long hide the problem; set them so that hangs fail fast during debugging.

**Q7 (math). "Derive the bubble of zero-bubble pipeline schedules and explain why ZB-H1 needs no more memory than 1F1B."** Split each backward into $B$, the input gradient that the previous stage waits for, and $W$, the weight gradient that nothing waits for. In 1F1B the fused backward delays each upstream stage by $T_B+T_W$ per hop, giving a bubble of $(p-1)(T_F+T_B+T_W)$. ZB-H1 runs $B$ as soon as possible and lets stage $d$ postpone its $W$ passes by $d$ microbatches, so the backward wave moves upstream $T_W$ faster per hop and the postponed $W$ passes fill the drain: the bubble is $(p-1)(T_F+T_B-T_W)$, a third of 1F1B's when the passes take equal time. A microbatch whose $W$ is pending keeps only what $W$ needs (the layer inputs and output gradients), so stage $d$ holds $p-d$ microbatches at $B$'s cost and $d$ at $W$'s cost, never more than the $p$ full microbatches of 1F1B's first stage. The chapter's simulation reproduces both formulas exactly, including with unequal times. Follow-ups: ZB-H2 nearly removes the bubble with about twice the memory; the optimiser step's global synchronisation (clipping, NaN checks) must be bypassed or it reintroduces a bubble; and $T_W$ is not free, so zero bubble means filled time, not less work.

**Q8 (depth). "Your tensor-parallel all-gather is exposed between two GEMMs. How do you hide it, and what does it cost?"** Decompose it: with the input sharded by sequence, each rank multiplies the chunk it holds while passing chunks around a ring, so the GEMM proceeds chunk by chunk as data arrives, and the reduce-scatter after the row-parallel GEMM is decomposed the same way. The step time becomes $\max(T_{\mathrm{comp}},T_{\mathrm{comm}}+T_{\mathrm{comp}}/t)$ instead of the sum: in the chapter's simulation with $t=8$, a communication-to-compute ratio of 1.14 gives 1.265 instead of 2.14, and ratios up to about $1-1/t$ are hidden completely. The costs are $t$ smaller GEMMs (lower tensor-core efficiency for small chunks), SMs and memory bandwidth taken by the copy engine or communication kernels, and implementation complexity; the alternative is to overlap independent work, splitting the batch as Domino does.

**Q9 (math). "When does ring attention across nodes cost nothing, and when would you use all-gather or Ulysses instead?"** Each ring step computes $4(s/c)^2h$ FLOPs while transferring $2(s/c)h_{\mathrm{kv}}$ elements, so the transfer is hidden when $s/c\ge Fh_{\mathrm{kv}}/(\mathrm{BW}h)$, about 1,000 tokens per rank with 8:1 grouped-query attention at 400 TFLOP/s and 50 GB/s; causal masking doubles that unless the zigzag layout keeps every step full. All-gather of $K$ and $V$ moves the same volume without overlap, but is simpler, supports document masks directly and is cheap when $K$ and $V$ are small, which is why Llama 3 used it. Ulysses's volume falls with $c$ (0.15 GB against the ring's 0.52 GB per rank at 131,072 tokens and $c=32$ in the chapter's numbers) but its degree is limited by the number of key–value heads, so long-context systems combine head parallelism inside a node with a ring or all-gather across nodes.

**Q10 (math). "Will expert-parallel all-to-all be hidden behind expert computation on your cluster?"** Per token and selected expert, dispatch and combine move $h$ elements each way (one byte in FP8 and two in BF16), while the expert computes $6hf_e$ FLOPs, so the ratio is $\rho F/(2f_e\mathrm{BW})$ with $\rho$ the remote fraction. For fine-grained experts ($f_e=2048$) at 400 TFLOP/s over 50 GB/s with $\rho=7/8$ it is 1.71: communication exceeds computation, and no overlap can hide more than the smaller of the two. Remedies reduce $\rho$ on the slow links (node-limited routing with NVLink forwarding), the bytes (FP8 dispatch), or overlap another microbatch's computation (DualPipe); over NVLink-class bandwidth the ratio is 0.21 and overlap suffices. Load imbalance adds to this: even a uniform router's busiest expert exceeds the mean by about $\sqrt{2\mu\ln E}$, 15% for 64 experts with mean load 256.

**Q11 (depth). "Express Megatron tensor parallelism and sequence parallelism as placements, and say what a compiler must insert."** On the tensor-parallel mesh dimension, the input is replicated, the first weight is sharded by columns, so R × S1 gives S1 and the elementwise activation keeps S1; the second weight is sharded by rows, so S1 × S0 contracts the sharded dimension and gives a partial sum. A partial value must be reduced before any nonlinearity: an all-reduce makes it replicated (plain tensor parallelism), a reduce-scatter makes it sharded by rows of tokens (sequence parallelism), and the next block's all-gather turns it back into R. A sharding-propagation pass applies such rules operation by operation and inserts exactly these collectives; the chapter's laboratory composes them into the MLP and checks the result. The follow-up is the cost: the placement choice determines both the collective and its volume, which is what a planner optimises.

**Q12 (design). "Choose a layout for a 70B dense model on 1,024 GPUs with 8,192-token sequences."** Start from constraints, not from a favourite tuple. Tensor parallelism stays inside a node ($t\le8$). Memory must fit: model states divided by the sharding degree and activations divided by $t$ and $c$ (and by checkpointing). The data-parallel traffic must be hidden: FSDP over many ranks re-gathers parameters for every microbatch, which over 50 GB/s needs enough compute per microbatch per rank, so very small $t$ exposes it (8.3 s per step for $t=2$, $c=2$ in the chapter's cost model). The pipeline bubble needs $m\gg p$, which the global batch limits. Under the chapter's stated assumptions, $t=4$ with FSDP and no pipeline, or $t=4$, $p=2$, $c=2$ with ZeRO-1, come out fastest at about 9.3 to 9.9 s per step, with $t=8$ close behind. The answer should then name what the model ignores (efficiency of smaller GEMMs at larger $t$, attention FLOPs, network contention, failures) and propose measuring the two or three best candidates.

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

## Exercises

**Exercise 42.1.** With $p=16$ stages, how many microbatches give a bubble of at most 10% (GPipe or 1F1B)? With interleaving $v=4$?

*Solution.* $(p-1)/(m+p-1)\le0.1$ gives $m\ge9(p-1)=135$. With $v=4$, $(p-1)/(vm+p-1)\le0.1$ gives $m\ge34$.

**Exercise 42.2.** Compute the tensor-parallel communication per layer in the forward pass for $s=4096$, $b=1$, $h=8192$, $t=8$, BF16, using ring all-reduce.

*Solution.* Each all-reduce buffer is $sbh\cdot2=64$ MiB. Ring traffic per device is $2\cdot\frac78\cdot64=112$ MiB, and two all-reduces make 224 MiB per layer forward, the same again backward.

**Exercise 42.3.** Show that with the column-then-row pairing, the backward pass of the MLP needs exactly one all-reduce.

*Solution.* Backward through the row-parallel $B$ needs only the replicated $\nabla Y$, giving local $\nabla Z_i$. Backward through $\phi$ is elementwise and local. Backward through the column-parallel $A$ gives partial $\nabla X$ contributions $\nabla(XA_i)A_i^\top$, which must be summed by one all-reduce.

**Exercise 42.4.** For zigzag partitioning with $c$ ranks and $2c$ equal chunks of length $\ell$, show that each rank has the same number of unmasked pairs.

*Solution.* Up to within-chunk terms, the number of keys visible to queries in chunk $j$ is proportional to $j$ (plus a common half-chunk diagonal term). Rank $i$ has chunks $i$ and $2c-1-i$, whose indices sum to $2c-1$, the same for all ranks, and the diagonal terms are identical. So all ranks have the same total.

**Exercise 42.5.** An MoE layer with top-2 routing, $h=7168$, and 8,192 tokens per device in BF16 over 8 devices, with uniform routing: estimate the dispatch all-to-all volume per device.

*Solution.* Each token sends 2 copies of $h$ elements, of which a fraction $7/8$ is remote: $8192\cdot2\cdot\frac78\cdot7168\cdot2$ bytes $\approx205$ MB per device for dispatch, the same for combine, and twice that again in the backward pass.

**Exercise 42.6.** With $T_F=1$, $T_B=1.2$ and $T_W=0.8$, $p=8$ and $m=32$, compute the bubble fractions of 1F1B and ZB-H1.

*Solution.* Useful work per stage is $32\times3=96$. 1F1B idles $7\times3=21$, a fraction $21/117=0.179$; ZB-H1 idles $7\times(1+1.2-0.8)=9.8$, a fraction $9.8/105.8=0.093$, as the laboratory's simulation gives.

**Exercise 42.7.** For SUMMA on a $q\times q$ grid, compare the per-device volume of an MLP pair ($h\to4h\to h$) with 1D tensor parallelism's all-reduce, for $n=h$, and find the break-even degree.

*Solution.* The first product receives $\frac{q-1}q\frac{nh+4h^2}q$ elements and the second $\frac{q-1}q\frac{4nh+4h^2}q$, in total $13h^2(q-1)/q^2$ for $n=h$. 1D receives $2\frac{t-1}th^2=2h^2(q^2-1)/q^2$. They are equal when $13(q-1)=2(q-1)(q+1)$, that is $q=5.5$ or $t\approx30$; above it 2D is cheaper, which matches the laboratory (163.6 against 125.8 million elements at $t=16$, 95.4 against 132.1 million at $t=64$).

**Exercise 42.8.** Ring attention with $h=8192$, $h_{\mathrm{kv}}=1024$ runs on 32 ranks over 50 GB/s at 400 TFLOP/s. What is the smallest sequence for which the transfers are hidden, with and without the zigzag layout?

*Solution.* $s/c\ge1000$ gives $s\ge32{,}000$ tokens with zigzag (every step has full work). With contiguous causal chunks, half of each step's pairs are masked on average, so the threshold doubles to about 64,000 tokens.

**Exercise 42.9.** A mixture-of-experts layer has 128 experts and 16,384 top-8 assignments per step on each expert-parallel group. Estimate the busiest expert's load relative to the mean for a uniform router.

*Solution.* $\mu=16{,}384\times8/128=1024$. The maximum is about $1024+\sqrt{2\times1024\times\ln128}\approx1024+99=1123$, 1.10 times the mean, before any router imbalance.

## Fundamentals and follow-up

### Pipeline schedules

**Fundamentals.** Two serial stages each take one time unit per item. When can the first item finish both stages?

**Follow-up.** For four items, allow each stage to start the next item as soon as its current work finishes and enough buffer space exists. Find elapsed time and per-stage utilization.

### Worked solutions

**Fundamentals.** The first stage runs in the first unit and the second stage uses the next. The earliest completion is two time units after the start.

**Follow-up.** The first stage runs in intervals 1 through 4, and the second runs in 2 through 5. All work finishes in five units. Each stage does four units of work in that window, so utilization is $4/5$. The unused slots come from filling and draining the pipeline.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Shoeybi et al., "Megatron-LM" (2019), and Narayanan et al., "Efficient large-scale language model training on GPU clusters using Megatron-LM" (SC 2021), cover tensor and interleaved pipeline parallelism and their composition. Korthikanti et al. (2023) cover sequence parallelism and selective recomputation. Huang et al., "GPipe" (2019), and Narayanan et al., "PipeDream" (2019), cover pipelines, and Qi et al., "Zero bubble pipeline parallelism" (2024), covers zero-bubble schedules. Liu et al., "Ring attention with blockwise Transformers" (2023), Jacobs et al., "DeepSpeed Ulysses" (2023), and Brandon et al., "Striped attention" (2023), cover context parallelism. Lepikhin et al., "GShard" (2020), Fedus et al., "Switch Transformers" (2022), and the DeepSeek-V3 technical report (2024) cover expert parallelism and DualPipe. Dubey et al., "The Llama 3 herd of models" (2024), reports a production 4D layout. Chapter 20 covers the modelling side of mixture-of-experts.

For the in-depth sections: Wang et al., "Tesseract" ([arXiv:2105.14500](https://arxiv.org/abs/2105.14500)), with Xu et al. (2021, Optimus) and Bian et al. (2021, 3D tensor parallelism); van de Geijn and Watts, "SUMMA" (1997); Wang et al., "Domino" ([arXiv:2409.15241](https://arxiv.org/abs/2409.15241)); Qi et al., "Zero bubble pipeline parallelism" ([arXiv:2401.10241](https://arxiv.org/abs/2401.10241)) and "Pipeline parallelism with controllable memory" ([arXiv:2405.15362](https://arxiv.org/abs/2405.15362)); the DeepSeek-V3 report for DualPipe and its communication analysis ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)); the Llama 3 report, Section 3.3, for all-gather context parallelism ([arXiv:2407.21783](https://arxiv.org/abs/2407.21783)); Fang and Zhao, "USP" ([arXiv:2405.07719](https://arxiv.org/abs/2405.07719)); Gu et al., "LoongTrain" ([arXiv:2406.18485](https://arxiv.org/abs/2406.18485)); Ge et al., "ByteScale" ([arXiv:2502.21231](https://arxiv.org/abs/2502.21231)); Zhang et al., "Comet" ([arXiv:2502.19811](https://arxiv.org/abs/2502.19811)); Xu et al., "GSPMD" (2021) and Zheng et al., "Alpa" (OSDI 2022) for placement and automatic parallelisation.

The full-step budgets and gradient checks above use the conventions of [Megatron-LM](https://arxiv.org/abs/1909.08053), [sequence parallelism](https://arxiv.org/abs/2205.05198), and [Ring Attention](https://arxiv.org/abs/2310.01889).
