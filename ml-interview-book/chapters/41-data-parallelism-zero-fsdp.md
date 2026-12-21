# Data parallelism, ZeRO, and FSDP

Suppose four GPUs train copies of the same model on four different parts of a batch. To take the same optimizer step as one device using the whole batch, the copies must agree on the gradient. We will first calculate what each device should send and how the messages are combined. Then we will see how to avoid storing a full copy of the optimizer state on every GPU while keeping the same data-parallel training calculation.

## Distributed data parallel

### Gradient averaging

Each worker process has an identifier called its *rank*. Let $R$ be the number of ranks, $\mathcal B$ the global batch of $B$ examples, and $\mathcal B_r$ the examples assigned to rank $r$. Each example has a loss $\ell_i(\theta)$, where $\theta$ is the parameter vector. To see which gradients to exchange, write the mean over the global batch as a sum over its disjoint pieces. If every piece contains $B/R$ examples, the gradient is

```math
\begin{aligned}
\nabla\mathcal{L}(\theta)
&=\frac1B\sum_{i\in\mathcal B}\nabla\ell_i(\theta)\\
&=\frac1B\sum_{r=1}^{R}\sum_{i\in\mathcal B_r}\nabla\ell_i(\theta)\\
&=\frac1R\sum_{r=1}^{R}
   \underbrace{\frac{1}{B/R}\sum_{i\in\mathcal B_r}\nabla\ell_i(\theta)}_{\text{mean gradient on rank }r}.
\end{aligned}
```

The last line is what distributed data parallel (DDP) computes when each rank averages its own losses and the reducer averages the resulting gradients. Suppose all replicas start with the same parameters and optimizer state. Every replica then receives the same gradient and applies the same update rule. Its parameters and state agree with its peers at the end of the step, which gives the same starting point for the next one. This is why the usual step needs to exchange gradients only. Initial synchronization and broadcasts of registered buffers, such as running normalization statistics, are separate operations. [PyTorch DistributedDataParallel documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html).

Two assumptions in this argument are easy to miss. First, the losses assigned to the ranks must be the same losses that the single-device calculation would compute. A layer that normalizes across examples can change these losses when each rank uses different batch statistics. Second, equal weighting of the rank means uses the fact that their denominators are equal. When padding leaves different numbers of supervised tokens on each rank, use the actual counts.

Several details determine whether data parallelism reproduces the single-device calculation. Batch normalization uses local statistics unless synchronized. Dropout and augmentation need suitable rank-specific random streams. When dataset size is divisible by world size, `DistributedSampler` can partition the epoch without duplicates. Otherwise its default `drop_last=False` repeats indices to equalize shard lengths, while `drop_last=True` drops the remainder. With five examples, two ranks and no shuffle, the default extends the index sequence to $[0,1,2,3,4,0]$ before splitting it. An evaluation that counts every entry gives example 0 twice the weight. Use a partition that accounts for each example exactly once, or exclude sampler padding when aggregating evaluation metrics. Call `set_epoch` before iterating over training data to change its shared shuffle each epoch. Compute gradient clipping on the globally reduced gradient. Floating-point summation order can change with world size. [PyTorch sampler documentation](https://docs.pytorch.org/docs/main/data.html#torch.utils.data.distributed.DistributedSampler)

### Weight a rank by its supervised tokens

Suppose rank A observes one supervised token with loss gradient 4. Rank B observes three supervised tokens, each with gradient 0. Here the gradient is for a single parameter and all four token losses have equal weight in the intended objective. Averaging the two rank-local means would give $(4+0)/2=2$. Averaging over the four individual tokens gives $4/4=1$. The first calculation gives half of the total weight to the one token on rank A.

Let $n_r$ be the number of supervised tokens on rank $r$, $N=\sum_r n_r$ their global count, and $g_r$ the sum of their gradients. The derivative of the global mean is $\sum_r g_r/N$ because differentiation distributes over a finite sum and the count is constant with respect to the parameters. When the reducer averages across $R$ ranks, send a gradient of $R g_r/N$ from rank $r$. Averaging cancels the factor $R$ and recovers the desired derivative. If one rank has no tokens, it contributes a zero sum while still participating in the collective. When all ranks have zero tokens, the denominator vanishes and all ranks must agree to skip the update.

### Collective operations

A *collective* is a communication operation called by every member of a process group. Its name says what data each rank should have when the operation finishes. Take two ranks holding vectors $[1,2]$ and $[3,4]$.

- A **broadcast** from rank 0 leaves $[1,2]$ on both ranks. A **reduce** with a sum directed to rank 0 leaves the result $[4,6]$ there.
- A sum **all-reduce** leaves $[4,6]$ on both ranks. DDP can divide this sum by the number of participants to obtain the average.
- A sum **reduce-scatter** splits the result according to a shared layout. With two equal chunks, rank 0 keeps $[4]$ and rank 1 keeps $[6]$.
- An **all-gather** concatenates chunks in rank order. Starting from the preceding result, it restores $[4,6]$ on each rank.
- In an **all-to-all**, rank $i$ gives each destination its designated chunk. If rank 0 sends its 1 to rank 0 and its 2 to rank 1, and rank 1 sends its 3 to rank 0 and its 4 to rank 1, the outputs are $[1,3]$ and $[2,4]$. There is no addition in this operation.

The example shows the identity used to build a ring all-reduce and to distribute state in ZeRO.

```math
\text{all-reduce}=\text{reduce-scatter}\ \text{followed by}\ \text{all-gather},
```


GPU implementations often use NVIDIA's collective library, NCCL. The same operations can run on a CPU backend, as the chapter's lab shows.

### The $\alpha$–$`\beta`$ cost model and ring all-reduce

Let $N$ be the number of ranks and $n$ the gradient-buffer size in bytes on each rank. In the $\alpha$–$`\beta`$ cost model, a message of $m$ bytes takes $\alpha+m\beta$ seconds. The parameter $\alpha$ is the fixed time per message, in seconds, and $\beta$ is the time per byte at full link throughput.

In a ring all-reduce, arrange the ranks in a cycle and split each buffer into $N$ equal chunks. This description ignores alignment and padding when $n$ is not divisible by $N$.

- During reduce-scatter, in each round a rank sends one partial chunk to its next neighbor and receives one from its previous neighbor. It adds its own contribution for that chunk when the chunk visits. A chunk starts with one contribution and needs $N-1$ hops to collect the remaining contributions. After these rounds each rank holds one completed sum.
- During all-gather, each rank starts with a different completed chunk. Another $N-1$ rounds circulate those chunks so each rank obtains the entire reduced buffer.

Assume that simultaneous send and receive can proceed at the specified per-direction rate and that different ranks do not contend for a shared bottleneck. Each round then takes $\alpha+(n/N)\beta$ in the model. There are $2(N-1)$ rounds, giving

```math
T_{\mathrm{ring}}=2(N-1)\alpha+2\frac{N-1}{N}n\beta.
```

The second term counts bytes sent per rank times $\beta$. Each rank also receives the same volume. Counting total send plus receive bytes would double the traffic figure while leaving the wall time in this full-duplex model unchanged. The byte term approaches $2n\beta$ as $N$ grows. The round count still grows linearly, so the fixed time per message can dominate when the buffer is small. A tree can reduce the number of rounds for small messages. Its realized bandwidth depends on the algorithm and the network.

**Quick exercise.** Four ranks each have a 64 MiB gradient buffer. How much does each rank send in the ring, and how many rounds are required?

**Solution.** Each chunk is 16 MiB. Reduce-scatter uses three rounds and all-gather another three, so each rank sends $6\cdot16=96$ MiB and receives 96 MiB. The time estimate uses six startup times and 96 MiB divided by the per-direction bandwidth.

**Bus bandwidth.** Benchmarks such as `nccl-tests` report the "algorithm bandwidth" $n/T$ and the "bus bandwidth" $n/T\cdot2(N-1)/N$ for all-reduce. The latter is comparable with the hardware link bandwidth regardless of $N$. A measured bus bandwidth well below the link bandwidth points to a topology or configuration problem.

**Topology.** Inside a node, GPUs communicate over NVLink and NVSwitch, at hundreds of GB/s per GPU (600 GB/s total on A100, 900 GB/s on H100). Between nodes, they communicate over InfiniBand or RoCE NICs, typically 25 to 50 GB/s per GPU (200 to 400 Gb/s), with GPUDirect RDMA moving data from GPU memory to the NIC without staging through host memory. The inter-node links are an order of magnitude slower, so hierarchical all-reduce reduces within each node first, all-reduces across nodes (where each node now sends $1/G$ of the data per GPU if the $G$ GPUs of a node each handle a slice), then broadcasts within each node. Without NVLink, PCIe peer-to-peer traffic and CPU socket crossings can dominate.

### Overlapping communication with backward

Gradients become available during the backward pass in reverse layer order: the last layer's gradients first. DDP groups parameters into **buckets** (25 MB by default, in reverse registration order) and launches an asynchronous all-reduce for a bucket as soon as all its gradients are ready, while the backward pass continues on earlier layers. The last bucket often becomes ready near the end of backward, so less compute remains to cover its transfer. The exposed tail is the portion of the last collective that extends beyond the end of backward. Bucket size trades latency (many small all-reduces pay $\alpha$ each and use links poorly) against overlap (a huge bucket starts late and is exposed for longer). One unused parameter, or one parameter whose gradient is computed late, delays its whole bucket. DDP detects unused parameters only with `find_unused_parameters=True`, which costs a graph traversal per step, and static graphs can record bucket order once.

A timeline makes the overlap easier to estimate. Measure time from the start of backward. Suppose bucket $j$ is ready at time $r_j$, its transfer takes $c_j$, and the communication lane starts buckets in the listed order and runs only one at a time. If it completes at time $f_j$, then

```math
f_0=0,\qquad f_j=\max(r_j,f_{j-1})+c_j.
```

A bucket can start only after its gradients are ready and the previous transfer has finished. With $K$ buckets, backward duration $B$, and forward and optimizer durations $T_{\mathrm{fwd}}$ and $T_{\mathrm{opt}}$, the total in this idealization is $T_{\mathrm{fwd}}+\max(B,f_K)+T_{\mathrm{opt}}$. The exposed communication after backward is $\max(0,f_K-B)$. For example, with $B=12$ ms, a first bucket ready at $3$ ms taking $5$ ms and a second ready at $12$ ms taking $4$ ms, the first finishes at $8$ ms and the second at $16$ ms. Four milliseconds of communication extend the step. In a real run, communication and compute can compete for memory bandwidth or execution resources, so take timings from the same overlapped run when testing the model.

### When does data parallelism scale?

Per optimizer step, each rank processes $T_{\text{loc}}$ tokens and does about $6PT_{\text{loc}}$ FLOPs for a dense model with $P$ parameters (Chapter 12). It all-reduces $P$ gradients in BF16, $2P$ bytes, costing about $2\cdot2P\beta$ seconds in a ring. With achieved throughput $F$ FLOP/s per GPU, the communication cannot fit within the full compute budget unless

```math
\frac{6PT_{\text{loc}}}{F}\ \ge\ \frac{4P}{\text{BW}}\quad\Longleftrightarrow\quad T_{\text{loc}}\ \ge\ \frac{2F}{3\thinspace \text{BW}} .
```

The parameter count cancels. The condition is a minimum number of tokens per GPU per step, set by the ratio of compute to bandwidth. With $F=150$ TFLOP/s achieved and 25 GB/s of inter-node bandwidth per GPU, $T_{\text{loc}}\ge4{,}000$ tokens; over NVLink at 300 GB/s, about 330. Faster GPUs with the same network raise the threshold, which is why networking has to improve with each GPU generation. The global batch is $NT_{\text{loc}}$, and it cannot grow without bound: beyond the critical batch size (Chapter 12), larger batches stop reducing the number of steps proportionally. This limits how many data-parallel ranks are useful, and it is one reason the other forms of parallelism (Chapter 42) exist.

**Scaling efficiency.** Weak scaling keeps the per-GPU batch fixed as $N$ grows. Strong scaling keeps the global batch fixed, so per-GPU work shrinks and communication becomes relatively more expensive. Efficiency is $\text{throughput}(N)/(N\cdot\text{throughput}(1))$. Amdahl's law bounds the speedup by $1/(f+(1-f)/N)$ when a fraction $f$ of the work does not parallelize. Exposed communication, input pipeline stalls, stragglers (the slowest rank sets the pace at every collective), load imbalance from variable sequence lengths, and accidental synchronizations (calling `.item()` or printing a GPU tensor forces the host to wait) are the usual causes of poor scaling.

### Accumulation, compression, and local updates

With gradient accumulation, run both the forward pass and backward pass of each intermediate microbatch inside DDP's no-sync context. The first backward outside the context then synchronizes the accumulated gradients. Putting only backward inside the context can still trigger synchronization, because DDP configures its reducer during the forward call. Use the same synchronized step schedule on every rank. An empty rank in a nonempty global step must still join the collective with zero contribution. This technique reduces how often gradients are exchanged. It still needs the local parameter gradients to be stored. [PyTorch DistributedDataParallel documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html).

Gradient compression reduces communication volume. Options include communicating in BF16 or FP8, sparsification (top-$`k`$), quantization (1-bit Adam, 1-bit LAMB), and low-rank approximation (PowerSGD). Compression is biased in general, so error feedback (adding the compression residual to the next step's gradient) is needed for convergence guarantees. Compression helps when communication is exposed and hurts when it was already hidden, because it adds compute.

Local SGD and its modern variant DiLoCo let each rank (or each island of ranks) take $H$ optimizer steps independently and then average parameters or parameter deltas. DiLoCo uses an outer Nesterov optimizer on the averaged deltas. Communication falls by a factor of $H$, at the cost of changed optimization dynamics. This is attractive for poorly connected clusters.

**Practice counting traffic separately from step time.** A ring all-reduce on eight ranks reduces an 80 MB gradient buffer in two phases. Each rank sends seven chunks of size $80/8=10$ MB in the first phase and seven copies of that size again in the second, so it sends 140 MB and receives another 140 MB over the full operation. At 25 GB/s sustained sending bandwidth, this gives a 5.6 ms bandwidth term if the receive direction overlaps and neither direction is slower. There are also 14 round startups. On a shared network path, eight nominal link rates do not necessarily imply eight times the sustainable cluster throughput. Measure collective time under the proposed rank placement, then compare the transfer completion time with the end of backward to find how much delays the step.

### Memory: the cost of replication

Every DDP rank holds the full model states: 16 bytes per parameter with mixed-precision Adam (Chapter 40), plus DDP's gradient buckets (which can alias the gradients with `gradient_as_bucket_view=True`). A 7B model needs about 112 GB on every GPU, so plain DDP cannot train it on 80 GB devices, however many there are. The states are identical on all ranks, which is pure redundancy.

## ZeRO: removing the redundancy

The Zero Redundancy Optimizer (Rajbhandari et al., 2020) shards model states across the $N_d$ data-parallel ranks while keeping the data-parallel computation. Let $\Psi$ be the parameter count, and use the mixed-precision accounting of 2 bytes for 16-bit parameters, 2 for 16-bit gradients, and $K=12$ for optimizer states (FP32 master weights, $m$, and $v$).

**Stage 1 (optimizer-state sharding).** Each rank keeps the optimizer states and master weights for only its $1/N_d$ shard of the parameters. After the backward pass, a **reduce-scatter** of the gradients gives each rank the averaged gradient for its own shard. Each rank updates its shard of master weights. An **all-gather** of the updated 16-bit parameters then restores full parameters on every rank. Per rank, memory is $(2+2+K/N_d)\Psi$ bytes. Communication is one reduce-scatter and one all-gather of $\Psi$ elements, the same volume as DDP's all-reduce (which is itself a reduce-scatter plus an all-gather), so ZeRO-1 saves memory at no extra communication.

**Stage 2 (+ gradient sharding).** A rank needs averaged gradients only for its own shard. As buckets of gradients are reduce-scattered during the backward pass, the rank keeps only its shard and frees the rest. Memory is $(2+(2+K)/N_d)\Psi$, and communication is unchanged. ZeRO-2 does not reduce peak forward memory, since full parameters are still held.

**Stage 3 (+ parameter sharding).** Each rank persistently holds only $1/N_d$ of the 16-bit parameters. Before each layer (or group of layers) runs in the forward pass, an all-gather assembles its full parameters. They are freed after use, gathered again for the backward pass, and the gradients are reduce-scattered. Memory for model states is $(2+2+K)\Psi/N_d=16\Psi/N_d$, plus the gathered parameters of the layers in flight. Communication per step is two all-gathers and one reduce-scatter of $\Psi$, which is $1.5\times$ the volume of DDP.

| Scheme | Model-state bytes per rank | Communication per step (elements, ring, large $N_d$) |
|---|---|---|
| DDP | $16\Psi$ | all-reduce: $2\Psi$ |
| ZeRO-1 | $4\Psi+12\Psi/N_d$ | reduce-scatter + all-gather: $2\Psi$ |
| ZeRO-2 | $2\Psi+14\Psi/N_d$ | $2\Psi$ |
| ZeRO-3 / FSDP | $16\Psi/N_d$ + gathered layers | 2 all-gathers + reduce-scatter: $3\Psi$ |

**Example.** For $\Psi=7.5\times10^9$ and $N_d=64$, DDP needs 120 GB per rank, ZeRO-1 31.4 GB, ZeRO-2 16.6 GB, and ZeRO-3 1.9 GB plus gathered layers (Rajbhandari et al., 2020, Figure 1).

ZeRO-3 is still data parallelism. Each rank computes full layers on its own data, so the per-layer computation, the activation memory, and the batch-size requirement are those of DDP. It divides storage, not work. Tensor parallelism (Chapter 42) divides the work of each layer and its activations. After ZeRO-3, activations often become the binding constraint, which makes activation checkpointing more valuable.

**ZeRO-Offload and ZeRO-Infinity.** These move optimizer states, and optionally parameters, to CPU memory or NVMe, and run the optimizer step on the CPU. Offloading optimizer states works when PCIe bandwidth can carry the gradients and updated parameters each step ($4\Psi$ bytes or so). That is feasible for large per-GPU batches, where the step is long. Offloading parameters needs a transfer on every forward and backward pass and is much slower.

## Fully Sharded Data Parallel

Fully Sharded Data Parallel (FSDP) is PyTorch's implementation of this form of data parallelism. A rank keeps a fraction of each parameter between uses. When it reaches a layer, it gathers the pieces and uses the resulting weights to process its own examples. The group divides storage while each rank still computes the layer on its local data.

**Units and flat parameters.** The model is wrapped in FSDP units, typically one per Transformer block. In the original FSDP, each unit's parameters are flattened into one contiguous buffer, padded to a multiple of $N_d$, and sharded evenly, so a single all-gather assembles the unit. FSDP2 shards each parameter individually along dimension 0 as a DTensor. That simplifies interaction with other parallelisms, per-parameter settings, and state dictionaries, at the cost of some extra copies to and from the collective's buffers.

**Lifecycle.** Consider a layer with input $x$, weight matrix $W$ and output $y=Wx$. The backward pass receives the gradient $g_y$ of the loss with respect to the output. The gradient with respect to the input is $W^\top g_y$, because a change $\delta x$ changes the output by $W\delta x$, and $g_y^\top W\delta x=(W^\top g_y)^\top\delta x$. The backward pass therefore needs the full weights again whenever it computes this input gradient. The weight gradient on the rank is $g_yx^\top$. Between ranks, reducing their contributions can leave each trainer with only the weight-gradient shard it owns.

With `reshard_after_forward=True`, the unit gathers before forward, releases the full buffer afterward, then gathers again before backward. After backward, a reduce-scatter leaves each rank with the reduced gradient for its shard. The optimizer updates these shards. With `reshard_after_forward=False`, the unit keeps the assembled weights until backward, saving the second gather. Every unit that does this can hold a full buffer at the boundary between the two passes, so the memory cost depends on how many units retain their weights. [PyTorch FSDP2 documentation](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html).

**Prefetching and peak memory.** To overlap communication with compute, FSDP issues the all-gather for the next unit while the current one computes (forward prefetch, and backward prefetch in reverse order). Peak parameter memory is therefore the sharded states plus about two gathered units, and the gradients of the unit in flight. A whole-model unit may bring every parameter back onto each rank at once. Persistent optimizer state can still be sharded, but that large gathered buffer can dominate peak memory. If units are too small, many small collectives pay latency and use links poorly. A large embedding or output layer is often the largest unit and sets the peak.

**Practice.** Estimate the persistent state plus gathered parameter buffers for a 7-billion-parameter model sharded over eight ranks. Use 16 bytes of state per parameter before sharding, BF16 gathers, and a prefetch schedule that can hold two units of 400 million parameters each. The persistent budget under those assumptions is $7\cdot10^9\cdot16/8=14$ GB on each rank. Two gathered BF16 units add $2\cdot 400\cdot10^6\cdot2=1.6$ GB. The subtotal is $15.6$ GB. Activations, gradient-reduction workspaces, padding and allocator overhead still need a separate budget. If the parameters are kept gathered after forward, more than two units may stay resident.

### A memory peak between two layers

A training run uses eight ranks and three units, A, B and C, with 200, 350 and 150 million parameters. Assume 16 bytes of sharded state per parameter across the group. In this example, a gathered parameter and an unreduced gradient each occupy two bytes, and the full buffers are additional to the persistent shards. Forward prefetch holds the current unit and the next unit. During backward, suppose the current weights, the next unit's prefetched weights and the current unreduced gradient can all be live. Which point needs the most memory? Would a GPU with exactly 3 GB available for this part of training suffice?

The persistent subtotal per rank is $700\times10^6\times16/8=1.4$ GB. The gathered weights use 0.4 GB for A, 0.7 GB for B and 0.3 GB for C. In forward order A, B, C, the possible two-unit sums are $0.4+0.7=1.1$ GB and $0.7+0.3=1.0$ GB. Peak forward usage in the model is $1.4+1.1=2.5$ GB.

Backward runs C, B, A. At C the extra buffers consume $0.3+0.7+0.3=1.3$ GB. At B they consume $0.7+0.4+0.7=1.8$ GB. At A only A's weights and unreduced gradient remain, for $0.4+0.4=0.8$ GB. The backward peak is therefore $1.4+1.8=3.2$ GB at B. Three GB is too small even under this simplified budget. At the same point without prefetch, B would need $1.4+0.7+0.7=2.8$ GB, but the next gather could now delay backward. A real memory trace also has to account for activations, communication workspaces and the allocator.

As a follow-up, suppose all three units keep their weights after forward. The three full buffers alone add $0.4+0.7+0.3=1.4$ GB to the persistent subtotal at that boundary, where the model now occupies 2.8 GB. The saved gather brings $7/8$ of each full buffer across the rank's link under the equal-shard ring model, or $1.4\times 7/8=1.225$ GB of incoming traffic per rank across the three units. That byte saving cannot be turned into a step-time saving without knowing how much of the gather originally overlapped computation.

**Mixed precision.** FSDP stores sharded parameters in FP32 and casts them to BF16 for the all-gather (`param_dtype`). That halves all-gather volume. Gradients are reduced in BF16 or FP32 (`reduce_dtype`), trading volume against accumulation precision over many ranks.

**Hybrid sharding.** HSDP shards within a node (or another group of $N_s$ ranks with fast links) and replicates across groups, with an all-reduce of gradient shards between replicas. All-gathers then stay on NVLink, while inter-node traffic is only the gradient all-reduce over shards of size $\Psi/N_s$. Memory is $16\Psi/N_s$ instead of $16\Psi/N_d$. This is the usual choice when inter-node bandwidth is limited.

**Checkpoints.** Sharded checkpoints (`torch.distributed.checkpoint`) let each rank write its own shards in parallel and record metadata, so they can be loaded with a different number of ranks or a different sharding (resharding). Gathering a full state dictionary on rank 0 is simple but slow and memory-intensive for large models. Restoring training exactly also needs optimizer states, learning-rate scheduler state, random-number generator states per rank, and the data loader's position.

**Pitfalls.** Modifying parameter storage directly (for example, replacing `.data`) breaks FSDP's views into the flat buffers. Weight tying across units must keep the tied parameters in the same unit. Gradient accumulation without synchronization keeps unsharded gradients (more memory), while synchronizing on every microbatch costs communication. NaNs that appear only in distributed runs often come from uninitialized padding, mismatched random seeds, or a rank receiving an empty batch.

## Choosing among DDP, ZeRO, and FSDP

DDP is simplest and fastest when the model states and activations fit on one device with room for buckets. ZeRO-1 is a near-free improvement, since communication is unchanged, and suffices when optimizer states are the main excess. ZeRO-2 also removes the gradient replication. ZeRO-3 or FSDP is needed when the 16-bit parameters and gradients themselves do not fit, at 1.5× the communication. HSDP limits that communication to fast links. When the per-GPU batch becomes too small for the data-parallel scaling condition, or a single layer's activations do not fit, tensor, pipeline, context, or expert parallelism enters (Chapter 42), usually combined with FSDP in the data-parallel dimension.

## Mechanisms in depth: collective costs, batch size, numerics, and sharded memory

This section derives the quantitative claims above and adds the ones interviewers use to test whether a candidate can reason about a cluster rather than recite a configuration: when a tree all-reduce beats a ring, what hierarchical reduction saves, how the gradient noise scale determines the useful batch size, what summing gradients does to Adam, why local clipping differs from global clipping, how much accuracy a low-precision reduction loses, how many tokens per GPU FSDP needs to hide its communication, what FSDP's peak memory is, and how stragglers grow with the number of ranks. The code at the end of the section reproduces every number.

### Ring versus tree all-reduce

Under the $\alpha$–$`\beta`$ model of the earlier section, a ring all-reduce over $N$ ranks of an $n$-byte buffer costs $2(N-1)\alpha+2\frac{N-1}{N}n\beta$. A pipelined double binary tree, idealized as reaching full bandwidth, costs about $2\log_2N\cdot\alpha+2n\beta$: logarithmic latency, slightly more bandwidth time because it does not achieve the factor $(N-1)/N$. Equating the two, the ring is faster only for messages larger than

```math
n^\ast=\frac{N\alpha}{\beta}\big((N-1)-\log_2N\big),
```

which grows quadratically with $N$. With a latency $\alpha$ of 5 μs and 25 GB/s per GPU, the crossover is 4 MB at $N=8$, so the ring wins for typical gradient buckets, while at $N=1024$ it exceeds 100 GB and the tree wins for every realistic message: a 1 MB all-reduce takes 10.3 ms by ring and 0.18 ms by tree in this model. The model ignores contention, protocol overheads, and NCCL's use of several parallel channels, so it predicts the direction of the trade-off rather than the exact crossover; NCCL selects the algorithm and protocol from tuned tables of message size and topology, and its choice can be inspected with `NCCL_DEBUG=INFO` and overridden with `NCCL_ALGO` when benchmarking.

### What hierarchical reduction saves

Consider $M$ nodes of $G$ GPUs, intra-node bandwidth $1/\beta_{\text{in}}$ (NVLink) and one network interface per GPU with bandwidth $1/\beta_{\text{out}}$. A single ring through all $GM$ GPUs is paced by its slowest hops, the ones that cross nodes, so its time is about $2\frac{GM-1}{GM}n\beta_{\text{out}}$. A hierarchical all-reduce performs a reduce-scatter inside each node, so each GPU holds a reduced slice of $n/G$ bytes; then $G$ independent inter-node all-reduces run in parallel, one per GPU position, each on its own interface; then an all-gather inside each node:

```math
T_{\text{hier}}\approx2\frac{G-1}{G}n\beta_{\text{in}}+2\frac{M-1}{M}\frac nG\beta_{\text{out}}.
```

The inter-node volume per GPU falls by the factor $G$. For a 2 GB gradient (1 billion parameters in bf16) on 16 nodes of 8 GPUs with 300 GB/s NVLink and 25 GB/s per interface, the flat ring takes about 159 ms and the hierarchical scheme 30 ms. NCCL achieves much of this automatically with multiple rings arranged so that each interface carries a share of the traffic ("rail-optimized" topologies connect GPU $i$ of every node to the same switch). The derivation explains why the network's per-GPU bandwidth, not its total bandwidth, is the number to know, and why placing a job on fewer, fuller nodes can speed it up.

### The gradient noise scale and the useful batch size

Data parallelism multiplies the batch size, and whether a larger batch reduces the number of optimizer steps proportionally depends on gradient noise. McCandlish et al. (2018) analyse one SGD step on a locally quadratic loss with Hessian $H$, true gradient $g$, and per-example gradient covariance $\Sigma$. A batch of $B$ examples gives a gradient estimate with mean $g$ and covariance $\Sigma/B$, and a step $-\epsilon\hat g$ changes the loss in expectation by

```math
\mathbb{E}[\Delta L]=-\epsilon\vert g\vert^2+\frac{\epsilon^2}{2}\Big(g^\top Hg+\frac{\mathrm{tr}(H\Sigma)}{B}\Big).
```

Minimizing over $\epsilon$ gives the optimal step and the best expected decrease,

```math
\epsilon^\ast(B)=\frac{\vert g\vert^2}{g^\top Hg\thinspace(1+B_{\text{noise}}/B)},\qquad\Delta L^\ast(B)=\frac{\Delta L_{\max}}{1+B_{\text{noise}}/B},\qquad B_{\text{noise}}=\frac{\mathrm{tr}(H\Sigma)}{g^\top Hg},
```

where $\Delta L_{\max}=\vert g\vert^4/(2g^\top Hg)$ is the decrease achieved with the exact gradient. Below $B_{\text{noise}}$, doubling the batch nearly doubles the progress per step, so data parallelism converts directly into fewer steps; far above it, the progress per step saturates at $\Delta L_{\max}$, and extra ranks only add cost. In the laboratory, for linear regression in 20 dimensions with $B_{\text{noise}}=30.5$, the measured mean decrease at the optimal step is 0.122, 0.539, and 0.945 for $B=4$, 32, and 256, against predictions of 0.123, 0.542, and 0.946. Summed over training, the same argument gives McCandlish et al.'s trade-off between the number of steps $S$ and the number of examples $E$, $(S/S_{\min}-1)(E/E_{\min}-1)=1$, and the critical batch size $E_{\min}/S_{\min}$ is approximately the noise scale averaged over training. The noise scale grows as the loss falls, because $\vert g\vert$ shrinks faster than $\Sigma$, which is why larger batches become useful later in training and why batch-size warmup is sometimes used.

### What summing gradients does to Adam, and why clipping must be global

If the gradients are summed over $N$ ranks instead of averaged, SGD's update grows by $N$. Adam divides the first-moment estimate by the square root of the second, so a constant factor cancels except where $\epsilon$ matters: the update is $\hat m/(\sqrt{\hat v}+\epsilon)$, and scaling the gradient by $N$ is equivalent to dividing $\epsilon$ by $N$. In the laboratory, with gradient entries around $10^{-4}$, the first Adam step changes by a factor of 1.0009 when $\epsilon=10^{-8}$ and by 4.36 when $\epsilon=10^{-4}$. For a constant rescaling applied from the beginning, including consistently scaled moment states, Adam's normalized update is nearly unchanged at small $\epsilon$. Changing the reduction convention mid-run without rescaling its accumulated moments does not satisfy this argument; but it changes gradient-clipping thresholds, weight-decay balance in some implementations, and any logic that reads gradient norms.

Clipping is not linear, so it must be applied to the averaged gradient. With four ranks whose local gradients have norms near 1, 1, 1, and 50 and a threshold of 1, clipping the global average gives a vector of norm 1.000, while averaging locally clipped gradients gives norm 0.512 and a direction with cosine 0.584 to the correct one. DDP makes the correct order natural, since the gradients are already averaged when the optimizer runs; with FSDP, each rank holds only a shard, and the global norm is computed by summing squared shard norms across ranks with an all-reduce, which `clip_grad_norm_` on an FSDP module does.

### Numerical error of low-precision reduction

A ring reduce-scatter adds the $N$ contributions to each chunk one after another, rounding after each addition. In bf16, with 8 bits of significand precision (unit roundoff $2^{-8}\approx3.9\times10^{-3}$), rounding errors accumulate along this chain. In the laboratory, a sum over 64 ranks of positive values accumulated in bf16 has a median relative error of $5.1\times10^{-3}$, nearly four times the $1.4\times10^{-3}$ of rounding the exact sum to bf16 once, while fp32 accumulation gives $7.8\times10^{-8}$. This experiment measures one accumulation order and input distribution; it does not establish a universal error level relative to SGD noise. Cancellation can make relative errors much larger, and actual collectives can use different reduction trees or accumulation precision. This is why FSDP and DeepSpeed expose a separate reduction dtype, why many runs reduce in fp32 even when parameters are gathered in bf16, and why the order of summation, which differs between ring and tree algorithms and between world sizes, makes distributed runs bitwise non-reproducible across configurations.

### Hiding FSDP's communication

For one FSDP unit with $\Psi_u$ parameters and $T$ tokens per GPU per step, the forward pass computes $2\Psi_uT$ FLOPs and needs an all-gather of $2\Psi_u$ bytes of bf16 parameters, whose ring cost is about $2\Psi_u\beta$; the backward computes $4\Psi_uT$ FLOPs and needs another all-gather and a reduce-scatter, about $4\Psi_u\beta$. With throughput $F$ and bandwidth $\mathrm{BW}=1/\beta$, a bandwidth-only necessary condition for fitting each phase's communication inside its compute window is

```math
T\ \ge\ \frac{F}{\mathrm{BW}},
```

compared with $T\ge2F/(3\thinspace\mathrm{BW})$ for DDP. With 150 TFLOP/s and 25 GB/s, FSDP needs about 6,000 tokens per GPU per step, DDP about 4,000. The 1.5 times larger requirement is the communication volume ratio, and it explains the usual advice: FSDP is efficient when the per-GPU batch is large, HSDP keeps the all-gathers on NVLink when it is not, and FSDP adds communication relative to DDP when the model fits, though memory savings may permit a larger microbatch and improve realized throughput. Here $T$ must count the tokens in the compute window between gathers, usually one microbatch; accumulating many small microbatches does not amortize gathers that repeat for every microbatch. Latency, prefetch order, and the final exposed collectives can prevent complete overlap even above this threshold.

### FSDP's peak memory

Peak model-state memory under FSDP is the sharded states plus whatever is gathered at once. With prefetching, the rank holds about two gathered units of bf16 parameters and the unsharded gradients of the unit being processed in the backward pass, so

```math
M_{\text{peak}}\approx\frac{16\Psi}{N_d}+3\cdot2\Psi_u
```

bytes, with $\Psi_u$ the largest unit. For a 70B model with 80 blocks on 64 ranks, the sharded states are 17.5 GB, one gathered block is 1.75 GB, and the peak is about 22.8 GB, before activations, temporary buffers, and fragmentation. The largest unit dominates the second term: an untied embedding or output matrix with a large vocabulary can be bigger than a block, and wrapping the whole model as one unit makes $\Psi_u=\Psi$ and removes the benefit of sharding at the peak.

### Stragglers grow with the number of ranks

Every collective waits for the slowest participant, so the step time is the maximum over ranks of their individual times. If per-rank times are independent with mean $\mu$ and Gaussian jitter of standard deviation $\sigma$, the expected maximum grows like $\mu+\sigma\sqrt{2\ln N}$ for large $N$ (an asymptotic statement that overestimates at small $N$). With 5% jitter, the laboratory measures an expected slowest rank at 1.071, 1.117, and 1.162 times the mean for 8, 64, and 1,024 ranks. A variability that is negligible on one node therefore costs 16% at a thousand GPUs, before any rank is actually faulty. Sources of jitter include variable sequence lengths per batch, data-loading delays, thermal throttling, background processes, and network congestion; the remedies are to equalize work per rank (token-budget batching rather than a fixed number of sequences), to keep the host out of the critical path, and to detect persistently slow ranks from per-rank timing logs and exclude them.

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

## Collective algorithms and their limits

The ring and the tree are two points in a larger design space. An expert is expected to know the lower bounds that every all-reduce obeys, the classical algorithms that meet them in different regimes, what in-network reduction changes, and how to choose the bucket size that couples the collectives to the backward pass. The laboratory at the end of the next section simulates the algorithms with explicit messages and checks the cost formulas.

### Two lower bounds

Model $N$ ranks, each with a buffer of $n$ bytes. A rank can send and receive one message at a time, and sending $m$ bytes costs $\alpha+m\beta$. The bounds below assume pairwise endpoint communication and ordinary coordinatewise sums of fixed-width values. They exclude compression and reduction in the network.

*Latency.* Information spreads by messages, and in one round a rank can learn about at most as many inputs as it and its partner knew before. After $t$ rounds a rank's result can depend on at most $2^t$ inputs, and the sum depends on all $N$, so every algorithm needs at least $\lceil\log_2N\rceil$ rounds and $\lceil\log_2N\rceil\alpha$ time.

*Bandwidth.* Count the partial values in the system. Initially each of the $n$ byte positions has $N$ partial values, one per rank; a reduction must bring each position down to a single sum, removing $(N-1)n$ partial values in all. A received byte that the receiver adds into one of its own values removes at most one partial value, so the ranks together must receive at least $(N-1)n$ bytes during the reduction. If each position's final sum is formed at one rank, every other rank must then receive it: another $(N-1)n$ bytes. (Forming a sum at several ranks redundantly shifts bytes from the second count to the first without lowering the total; the cited proofs handle this case.) The total received is at least $2(N-1)n$, so some rank receives at least $2\frac{N-1}Nn$ bytes, and with one link per rank the time is at least $2\frac{N-1}Nn\beta$ (Patarasuk and Yuan, 2009; Chan et al., 2007). The ring attains the bandwidth bound with $2(N-1)$ rounds; a balanced tree takes at most twice the minimum round count. Its traffic depends on whether a rank is a leaf or forwards data to children.

### Follow the bytes across two nodes

Eight ranks all-reduce a 160 MB gradient buffer. Put ranks 0–3 on one node and 4–7 on the other. In a flat ring ordered by rank, each direction across the node boundary carries $2(7/8)\cdot160=280$ MB. This counts bytes sent and uses one link crossing in each direction. The two directions carry 560 MB in total.

A hierarchical schedule first reduce-scatters on each node. A **reduce-scatter** sums corresponding elements and leaves disjoint slices on the participating ranks. Each rank now holds a locally summed 40 MB slice. Each local rank exchanges its slice with the corresponding rank on the other node and adds the result. Across the node boundary there are four 40 MB sends per node, or 160 MB per direction. A local **all-gather** then distributes all four globally summed slices to every rank on that node. Each rank sends 120 MB in the local reduce-scatter and 120 MB in the local all-gather. The example saves inter-node bytes by doing more work within each node. Runtime still depends on contention, startup and on whether the links carry overlapping traffic.

Now suppose the backward pass ends at 9 ms. Three gradient buckets become ready at 2, 6 and 9 ms and occupy one communication stream for 5, 4 and 3 ms. The first finishes at 7 ms. The second can start only at 7 ms and finishes at 11 ms. The third, though ready at 9 ms, waits until 11 ms and finishes at 14 ms. Only 5 ms end up after backward. An overlap estimate that starts every collective at its ready time misses the communication queue.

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

### Algorithms between the bounds

*Recursive doubling* pairs rank $r$ with $r\oplus2^k$ in round $k$ and exchanges whole buffers: $\log_2N$ rounds, optimal latency, but $n\log_2N$ bytes per rank. It is the right choice for tiny messages. *Recursive halving and doubling* (Rabenseifner's algorithm; Thakur, Rabenseifner and Gropp, 2005) performs a reduce-scatter in which each round exchanges half of the current range with the partner $r\oplus2^k$, so the ranges halve while the partial sums are combined, followed by an all-gather that doubles them back: $2\log_2N$ rounds and $2\frac{N-1}Nn$ bytes, meeting both bounds within a factor of 2 in latency. The *double binary tree* (Sanders, Speck and Träff, 2009), which NCCL uses, pipelines the message through two complementary trees so that every rank is a leaf in one of them; its time is about $2\log_2N\alpha+2n\beta$ in the ideal pipelined limit. *Bruck's algorithm* (Bruck et al., 1997) does the same for all-to-all, the collective of expert parallelism (Chapter 42): after a local rotation, round $k$ forwards to rank $r+2^k$ every block whose destination offset has bit $k$ set, so all-to-all completes in $\lceil\log_2N\rceil$ rounds for any $N$, sending about $\frac N2\log_2N$ blocks per rank instead of the $N-1$ messages of a direct exchange: fewer messages, more bytes.

The laboratory evaluates the formulas with $\alpha=5$ µs and 25 GB/s. For 1 KB messages recursive doubling is best and meets the latency bound (0.050 ms at $N=1024$, where the ring needs 10.2 ms). For 1 MB at $N=64$ halving–doubling takes 0.139 ms, the double tree 0.140 ms and the ring 0.709 ms, against a lower bound of 0.079 ms. For 1 GB halving–doubling and the ring are within 1% of the bandwidth bound at $N=8$ and $N=64$, and the ring falls behind at $N=1024$ (90.2 against 80.0 ms) because of its latency term. The simulated halving–doubling all-reduce with 8 ranks produces the exact sum in 6 rounds and sends 14,000 elements per rank for 8,000-element buffers, the bandwidth-optimal $2(N-1)n/N$; the simulated Bruck all-to-all is correct for $N=8$, 6 and 13 in 3, 3 and 4 rounds, sending 12, 7 and 22 blocks per rank against 7, 5 and 12 for direct exchange. The model assumes a fully connected network without contention. On real topologies halving–doubling's long-distance partners share links, which is one reason NCCL relies on rings, trees and topology-aware variants and selects among them by tuned tables (Hu et al., 2025, analyse its algorithms and its Simple, LL and LL128 protocols).

### In-network reduction

The bandwidth bound assumed that ranks do the additions. If the switch adds, each rank sends its $n$ bytes once and receives the $n$ bytes of the result once, so the bandwidth term falls from $2\frac{N-1}Nn\beta$ to $n\beta$ on each link direction: 1.75 times smaller at $N=8$ and 1.97 times at $N=72$. InfiniBand switches with SHARP and NVSwitch with NVLink SHARP (exposed in NCCL as the CollNet and NVLS algorithms) provide this. It also changes the numerics, since the switch performs the reduction in its own arithmetic and order.

### Choosing the bucket size

DDP launches a bucket's all-reduce when all of its gradients are ready. Model the backward pass as producing $G$ bytes of gradient uniformly over time $T$, and each bucket of $b$ bytes as costing $\alpha_{\mathrm{eff}}+bc$ on one communication channel, where $c=2\frac{N-1}N\beta$ and $\alpha_{\mathrm{eff}}=2(N-1)\alpha$ for a ring. Buckets are produced every $bT/G$ seconds. If the channel finishes a bucket before the next is ready, $\alpha_{\mathrm{eff}}+bc\le bT/G$, nothing queues and only the last bucket is exposed after the backward pass, for $\alpha_{\mathrm{eff}}+bc$. Otherwise a backlog builds up and the exposed time grows with the number of buckets. This requires $c< T/G$, that is, total communication shorter than the backward pass, and then the best bucket is the smallest one for which the channel keeps up,

```math
b^\ast=\frac{\alpha_{\mathrm{eff}}}{T/G-c},\qquad T_{\mathrm{exposed}}\approx\alpha_{\mathrm{eff}}+b^\ast c .
```

For 2 GB of gradients over a 200 ms backward pass on 64 ranks at 25 GB/s with $\alpha=5$ µs ($\alpha_{\mathrm{eff}}=0.63$ ms, total communication 158 ms), the formula gives 29.6 MB and 3.0 ms; the laboratory's simulation finds its optimum at 31 MB with 3.1 ms exposed, against 1,218 ms with 1 MB buckets (the latency backlog) and 79 ms with 1 GB buckets (the exposed tail). PyTorch's default of 25 MB is near this optimum for these numbers, but the optimum depends on $\alpha_{\mathrm{eff}}$, which grows with the ring length, and on the ratio of communication to backward time. Overlap is never complete in practice, because the collectives use SMs and memory bandwidth that the backward kernels also need.

## Sharding, batch size and communication-efficient training, 2024–2026

### Hierarchical and quantised sharding: ZeRO++

ZeRO-3 moves three model-sized volumes per step across the cluster: the forward all-gather of weights, the backward all-gather and the gradient reduce-scatter. ZeRO++ (Wang et al., 2023) attacks each across node boundaries: the forward all-gather sends INT8 weights with block quantisation (0.5 of the BF16 volume), a secondary copy of the weights sharded within each node serves the backward all-gather over NVLink (no cross-node traffic, at the cost of memory), and the gradient reduce-scatter is replaced by a hierarchical all-to-all in INT4 that reduces within a node before crossing nodes (0.25). The cross-node volume falls from $3M$ to $0.75M$ for a model of size $M$, a factor of 4, and the paper reports up to 2.16 times higher throughput at 384 GPUs. The price is quantisation error in the weights used for the forward pass and in the gradients, which the paper reports as not affecting convergence in its experiments, and the memory of the secondary copy.

### Sharding matrix optimisers

Adam is elementwise, so ZeRO can cut its state anywhere. Muon and Shampoo (Chapter 5) transform each weight matrix as a whole, by Newton–Schulz orthogonalisation of the momentum or by Kronecker-factored preconditioners, so a rank that holds an arbitrary flat shard cannot compute its part of the update. Two designs follow. In the first, each matrix's gradient shards are gathered on one owner rank, which computes the update and scatters it back: correct, but one extra gather and scatter of the parameters per step, the communication of ZeRO-3. In the second, ownership is assigned by whole matrices, so the reduce-scatter and all-gather of ZeRO-1 run on matrix-aligned, unequal shards, and each rank orthogonalises only its own matrices: no extra communication, at the cost of load imbalance between ranks that own matrices of different sizes. The extra arithmetic is small. A quintic Newton–Schulz iteration on an $m\times n$ matrix ($m\le n$) costs about $2m^2n+2m^3+2m^2n$ FLOPs, so five iterations cost, relative to the $6mnT$ training FLOPs of the same matrix over $T$ tokens per step, about 0.5% for a $4096\times4096$ matrix and 0.4% for $4096\times14{,}336$ at 4 million tokens per step, and 0.2% for $8192\times28{,}672$ at 16 million, in the laboratory. Liu et al. (2025, [arXiv:2502.16982](https://arxiv.org/abs/2502.16982)) describe a distributed Muon of the first kind for large-scale training.

### What the critical batch size does in practice

The noise-scale derivation earlier in this chapter predicts that the useful batch grows as the loss falls. Two 2024–2025 studies measured it directly rather than through the noise scale. Zhang et al. (2024) defined the critical batch size operationally, from the trade-off between steps and data, trained models from 85 million to 1.2 billion parameters, and found that it scales mainly with the amount of training data rather than with model size, with a supporting analysis in infinite-width and least-squares limits. Merrill et al. (2025) measured it during the training of OLMo models of 1B and 7B parameters and found it near zero at initialisation, rising quickly and then levelling off, with the same shape at both sizes; they argue for batch-size warmup, starting with a small batch and enlarging it as the critical batch size grows. For data parallelism the consequence is that the number of useful ranks at a fixed per-rank batch is not fixed by the model: it grows early in training and with the size of the run, which is a reason to plan batch-size schedules together with the parallel layout.

### Communicating rarely: DiLoCo at scale

Local SGD and DiLoCo, derived in Chapter 150, synchronise every $H$ steps instead of every step, dividing the average communication by $H$. Charles et al. (2025) fitted scaling laws for DiLoCo and report that, well tuned, it scales predictably with model size and can outperform data-parallel training at a fixed token budget, with larger optimal batch sizes. Streaming DiLoCo (Douillard et al., 2025) addresses the remaining problem, peak bandwidth: a full synchronisation still moves the whole model at once. Synchronising the parameters in $P$ fragments in sequence divides the peak volume by $P$, letting the workers continue training while a fragment is in flight hides the transfer, and quantising the exchanged deltas reduces the volume further. DeMo (Peng et al., 2024) instead decouples momentum and communicates only a compressed fast-moving component. These methods change the optimisation algorithm, so the comparison that matters is loss at equal compute and equal wall-clock time, not communication volume alone.

### Implementations

PyTorch FSDP2 shards each parameter along its first dimension as a DTensor, which composes with tensor parallelism through device meshes (Chapter 47); SimpleFSDP (Zhang et al., 2024) expresses the same sharding with ordinary PyTorch operations so that the compiler can trace and reorder communication and computation; TorchTitan (Liang et al., 2024) combines these with tensor, pipeline and context parallelism and Float8 training in one reference trainer. MegaScale (Jiang et al., 2024) reports the engineering of a training system on more than 10,000 GPUs, including overlap, data-pipeline and fault-diagnosis work that Chapter 43 discusses.

### Laboratory: collective algorithms, buckets and sharded optimisers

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

## A real multi-process laboratory: objective, collective sequence, and state

How can you tell that two workers took the right step? Matching parameters tell you that the replicas agree. To test the update itself, compute the gradient independently over all the supervised tokens and compare the weight, bias and resulting step with that serial calculation. The program uses two CPU processes, PyTorch's Gloo backend, a file to exchange connection information and local loopback sockets. Run `python ml-interview-book/code/distributed_token_mean.py` from the repository root with PyTorch and Gloo installed. This tests reduction and update semantics on two ranks. GPU communication and overlap need separate measurements.

### Derive the denominator before writing backward

Let rank $r$ own $n_r$ valid tokens and a local **sum** of token losses $S_r(\theta)$. Padding and ignored labels contribute to neither $n_r$ nor $S_r$. The desired global objective is

```math
L(\theta)=\frac{\sum_r S_r(\theta)}{N},\qquad N=\sum_r n_r.
```

Suppose the wrapper averages parameter gradients across $R$ ranks. Backpropagating $S_r/N$ locally produces $\nabla L/R$, because the wrapper introduces one more division. The local backward scalar must instead be $R S_r/N$: averaging its derivatives gives exactly $\sum_r\nabla S_r/N$. Here counts are data-dependent constants, with no derivative through token selection. A different objective, such as averaging sequences equally regardless of length, needs a different denominator. Correct code for a token mean can be wrong for a sequence mean.

Take rank counts 3 and 1, and local derivative sums 9 and 5. The token mean derivative is $14/4=3.5$. Averaging local means gives $(9/3+5)/2=4$. Dividing each local sum by 4 and then letting DDP average gives 1.75. Backward scalars $2S_0/4$ and $2S_1/4$ give 3.5. The three values distinguish a statistical weighting mistake from an extra reduction division. Comparing only the two replicas would miss both errors: replicas can agree on the wrong update.

Gradient accumulation extends the denominator across the **whole optimizer window**. If a rank processes several microbatches, compute the total valid count for the intended window before backward, or accumulate gradient sums and apply the correct global normalization afterwards. Dividing each microbatch by its own count and averaging the resulting gradients gives every microbatch equal weight, even when they contain different token counts. Post-backward normalization must precede clipping and the optimizer step; with a loss scaler, account for unscaling as well. Do not normalize twice because both the data loader and loss helper advertise a mean.

The program includes a loader's final window of two microbatches when four were planned. The rank counts are $(1,2)$ on the first microstep and $(0,2)$ on the second. The denominator is $1+2+0+2=5$ valid tokens. Each backward contributes $2/5$ times its local sum, and the final DDP reduction divides the accumulated contributions by two. Rank 0 still runs the final forward and backward with an empty input. Its last microbatch adds zero, while its earlier gradient still participates in the reduction. Pick the synchronized call from the length of the actual window, so the partial window finishes with the same collective schedule on both ranks.

An empty local batch contributes a graph-connected zero loss and zero gradients while still following the collective schedule. In the program, an empty `Linear` output can be summed safely. This does not imply every model supports empty inputs: a normalization layer or custom kernel may reject them. If the **global** count is zero, all ranks agree to skip before the forward. Calling an optimizer with zero gradients may still change parameters through momentum, weight decay or optimizer state, so an all-empty window requires an explicit step policy. Skipping on only the empty rank while another rank backpropagates can strand its partner in a collective.

### Monitoring and ownership are separate contracts

A global training metric reduces two detached numbers: the local loss sum and the valid count. Divide the reduced sums once. Averaging displayed rank means repeats the weighting error even when backward is correct. Conversely, a correct dashboard does not prove a correct learning objective: the telemetry all-reduce and the gradient all-reduce are different operations. The program verifies each against an independently evaluated serial residual, then compares the actual parameters after SGD.

Norms depend on ownership. After ordinary DDP synchronization, every rank holds the same full gradient vector, so each can compute its full norm locally. Summing that squared norm across replicas overcounts by $R$. Under disjoint gradient sharding, each rank owns a different slice; then the full norm is the square root of the sum of the local squared norms. Hybrid sharding needs exactly one contribution per owned element. Neither a function name containing “global” nor an all-reduce alone establishes the right ownership rule.

The program also checks all-reduce, all-gather, broadcast, and a reduce-scatter followed by all-gather. Use nonconstant vectors for this identity: identical entries can hide a wrong shard order. These calls share a process group and compatible shapes and dtypes. Their outputs are then compared with the direct all-reduce result rather than with a hand-written expected shard from the same partitioning code.

### Diagnose a hang from the first divergent event

A collective sequence is part of the distributed program. If one rank calls all-reduce while its peer calls broadcast on the same group, matching tensor sizes do not repair the mismatch. If only a subgroup participates, use the intended subgroup consistently. Group creation also has ordering requirements; creating overlapping groups opportunistically from different branches is unsafe. Point-to-point sends and receives must have compatible peers, shapes, ordering and lifetime. Two blocking sends that each wait for the other's receive can deadlock.

A barrier cannot repair an already divergent schedule: it adds another collective for ranks to disagree about. On a hang, identify the earliest rank-specific exception, OOM, data-loader exhaustion, or control-flow divergence. Record rank, group, step, microbatch and collective sequence number. A worker that failed earlier can make surviving workers look like the origin of a communication problem. Use bounded timeouts and propagate failure to the whole job, rather than leaving surviving ranks updating against a changing accidental group.

An uneven number of iterations is distinct from an unequal number of tokens **within one synchronized iteration**. DDP's join facility can shadow its own communication for ranks that exhaust their input. It does not automatically shadow arbitrary extra count or metric collectives added by the application. Consult the installed version's join contract; a loop with these extra collectives needs coordinated termination or its documented early-termination behavior. The laboratory intentionally uses the same number of iterations on both ranks and varies the within-step token ownership instead.

### Complete executable program

{{include:code/distributed_token_mean.py|python}}

### Interview follow-ups with solutions

**Exercise 41.P1.** Four ranks contain 100, 100, 100 and 1 valid token. The first three ranks have local mean gradient 0 and the last has mean 30. What is wrong with averaging the four means?

**Solution.** It returns 7.5. The token-weighted result is $30/301\approx0.09967$. With DDP averaging, each rank backpropagates four times its loss sum divided by 301. Equal rank weighting would be correct only for a deliberately different objective that weights each rank equally; rank assignment is ordinarily an implementation detail, so changing a partition should not change the learning problem.

**Exercise 41.P2.** Eight DDP replicas each hold the same synchronized vector of norm 2. A helper sums local squared norms across the world, takes a square root, and clips at 1. What scale does it apply, and what should it apply?

**Solution.** It computes $\sqrt{8\times4}=\sqrt{32}$ and scales by $1/\sqrt{32}$ instead of $1/2$. The data are replicated, so use one full norm. For eight disjoint shards each of norm 2, the sum would be correct. Write the ownership statement before choosing the reduction.

**Exercise 41.P3.** One rank has exhausted its loader. The other has one step left, containing a custom all-reduce of token counts before the DDP forward. Does wrapping only the DDP loop in join establish safety?

**Solution.** No: the custom count operation requires a matching participant too. Join's shadowing of DDP operations is insufficient evidence for arbitrary application collectives. Arrange a common termination/padding protocol or use the documented early-termination behavior and recover coherently. Changing to a smaller world without rebuilding optimizer, data and normalization semantics is not an implicit recovery policy.


## Implementation laboratory

Multi-GPU hardware is not needed to check the algorithms. The following code simulates $N$ ranks as lists of tensors in one process. It implements ring reduce-scatter and all-gather by explicit chunk passing and counts the bytes each rank sends, then trains a small model with DDP, ZeRO-1, ZeRO-2, and ZeRO-3 semantics (sharded Adam states, sharded gradients, and parameters gathered just in time) and checks that all four produce the same parameters. It runs on the CPU. The measured timing of real collectives is outside its scope.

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

**Measured results.** The ring implementation reproduced the sum exactly to $10^{-5}$ and sent 14,000 elements per rank for $N=8$ and $n=8{,}000$, equal to $2(N-1)n/N$. In the training simulation, ZeRO-1 (which here also shards gradients, as in ZeRO-2, since each rank keeps only its reduce-scattered shard) and ZeRO-3 matched DDP's parameters after 30 Adam steps exactly (maximum difference 0, because the sharded optimizer performs the same elementwise operations on the same reduced gradients; with real NCCL collectives, different reduction orders would introduce rounding differences). Each rank held a quarter of DDP's optimizer elements. The communication volume per step was identical to DDP's, because an all-reduce is a reduce-scatter plus an all-gather. The simulation gathers parameters once per step for ZeRO-3 and does not model its second all-gather in the backward pass, which is accounted for analytically. The thresholds printed for hiding gradient communication were 4,000 tokens per GPU over 200 Gb/s links, 333 over NVLink, and 5,333 for a faster GPU on a 400 Gb/s network, illustrating that faster compute raises the requirement.

## Interview questions with model answers

**"Why doesn't DDP communicate parameters?"** All replicas start identical and apply the same averaged gradient with the same deterministic optimizer, so they remain identical. Only gradients need to be communicated, plus an initial broadcast.

**"What is the cost of a ring all-reduce, and why is it bandwidth-optimal?"** $2(N-1)\alpha+2\frac{N-1}N n\beta$. Each rank must receive the others' contributions to its chunk, then the reduced chunks it does not own, so no algorithm with one link per rank can do better than $2\frac{N-1}Nn\beta$.

**"How does DDP overlap communication with backward?"** Gradients are bucketed in reverse order and each bucket is all-reduced asynchronously as soon as it is ready. The last bucket is exposed. Bucket size trades per-message latency against overlap.

**"What do ZeRO stages 1, 2, and 3 shard, and what do they cost?"** Stage 1 shards optimizer states, stage 2 also shards gradients, and stage 3 also shards parameters. Stages 1 and 2 have DDP's communication volume. Stage 3 has 1.5× that volume, from two all-gathers and one reduce-scatter.

**"Is FSDP model parallelism?"** No. It is data parallelism with sharded storage. Each rank computes full layers on its own data after gathering parameters, so activations and per-layer work are not divided.

**"Training with FSDP OOMs despite 128-way sharding. Why?"** Possible causes include activations (unchanged by sharding), a huge wrapping unit (the embedding or the whole model) whose gathered parameters exceed memory, prefetching holding several gathered units, unsharded accumulated gradients, or fragmentation.

**"How large must the per-GPU batch be for data parallelism to scale?"** Large enough that $6PT_{\text{loc}}/F\ge4P/\text{BW}$, that is, $T_{\text{loc}}\ge2F/(3\text{BW})$, independent of model size. Thousands of tokens per GPU are needed over Ethernet or InfiniBand, hundreds over NVLink.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Data-parallel training questions are mostly quantitative: how long a collective takes, how much more ZeRO communicates, and what can be overlapped. Bandwidth figures are nominal and used only for arithmetic.

**Q1 (math). "How long does the gradient all-reduce of a 7B model take on 8 GPUs connected by NVLink, and on 64 nodes connected by InfiniBand?"** A ring all-reduce sends and receives $2(p-1)/p$ times the message size per GPU (a reduce-scatter followed by an all-gather). The bfloat16 gradients of 7 billion parameters are 14 GB. Within a node with about 450 GB/s of NVLink bandwidth per GPU per direction, the time is about $2\times\frac78\times14/450\approx54$ ms. Across 64 nodes with one 400 Gb/s (50 GB/s) InfiniBand link per GPU, a hierarchical all-reduce first reduces within each node over NVLink, then all-reduces across nodes, in which each GPU handles one eighth of the data: about $2\times\frac{63}{64}\times(14/8)/50\approx69$ ms, plus the intra-node steps and latency. If a training step takes one or two seconds, this can be largely overlapped with the backward pass (the short questions above), so data parallelism scales well for this model; it stops scaling when the per-GPU compute per step shrinks, through small per-GPU batches, until communication cannot be hidden.

**Q2 (math). "Compare a ring, recursive doubling and a tree for all-reduce."** Suppose a message costs its startup time $\alpha$ plus $\beta$ times its bytes, and there are $p$ ranks and an $n$-byte buffer. A ring uses $p-1$ reduce-scatter rounds and $p-1$ all-gather rounds. In each, a rank sends one $n/p$-byte chunk, so the model gives $2(p-1)\alpha+2(p-1)n\beta/p$. Recursive doubling on a power-of-two group takes $\log_2p$ rounds. In each round a rank swaps its full $n$-byte partial result with a different partner, so the model gives $\log_2p(\alpha+n\beta)$. A basic tree first reduces to a root and then broadcasts from it, giving two traversals of depth $\log_2p$ in a balanced binary tree. Pipelined trees change which transfers are on the critical path. For 1,024 ranks with $\alpha=5\thinspace\mu\mathrm{s}$, the startup terms are about 10.23 ms for a ring, 0.05 ms for recursive doubling and 0.1 ms for two depth-10 tree passes. For large buffers, the extra full-buffer transfers of recursive doubling can outweigh the lower startup cost.

**Q3 (math). "Why does ZeRO-3 communicate 1.5 times as much as DDP?"** With $\Psi$ parameters, DDP all-reduces the gradients once per step, which in a ring is equivalent to a reduce-scatter plus an all-gather, moving about $2\Psi$ elements per GPU. ZeRO-3 keeps only a shard of the parameters on each GPU, so it must all-gather each layer's parameters before the forward pass ($\Psi$), all-gather them again before the backward pass, because they were freed after the forward pass to save memory ($\Psi$), and reduce-scatter the gradients so each GPU receives the reduced shard it owns ($\Psi$): $3\Psi$ in total, 1.5 times DDP's. ZeRO-1 and ZeRO-2, which shard only optimizer states and gradients, communicate the same $2\Psi$ as DDP, because a reduce-scatter of gradients and an all-gather of updated parameters replace the all-reduce. Keeping parameters after the forward pass ("reshard after forward" disabled, ZeRO-2-like behaviour for parameters) saves one all-gather at the cost of memory.

**Q4 (depth). "What is hybrid sharding, and when do you use it?"** Full sharding across all GPUs minimizes memory but makes every all-gather span the whole cluster, including slow inter-node links. Hybrid sharding (HSDP in PyTorch, ZeRO++'s hierarchical partitioning) shards parameters within a group, typically one node or a few nodes connected by fast links, and replicates the sharded group across groups, with gradients all-reduced between replicas. Per-GPU memory is then the model state divided by the group size rather than by the total number of GPUs, and the frequent all-gathers stay on fast links, while only the gradient all-reduce crosses the slow network. It is the right choice when the model state fits when sharded within a node or a few nodes; when it does not, it is combined with tensor or pipeline parallelism. The arithmetic of Chapter 40, Q1 decides the group size.

**Q5 (depth). "How large should DDP's gradient buckets be?"** DDP groups gradients into buckets (25 MB by default in PyTorch) and launches an all-reduce for each bucket as soon as all its gradients are ready during the backward pass. Small buckets start communication earlier and overlap more of it with computation, but each collective has a fixed latency cost (Q2), so many tiny buckets waste time; large buckets amortize latency but delay the first collective and leave the last bucket's communication exposed after the backward pass ends. The optimum depends on the network's latency and bandwidth and on the model's layer sizes, and is found by profiling. Buckets are formed in reverse order of parameter registration, approximating the order in which gradients become ready; models whose execution order differs from registration order, or that have unused parameters (requiring `find_unused_parameters`, which adds a graph traversal), overlap less.

**Q6 (math). "How does gradient compression with error feedback work, and why is the feedback necessary?"** To reduce communication, each worker sends a compressed gradient, for example only its top-$`k`$ entries or a low-rank approximation (PowerSGD). Compression is biased: top-$`k`$ always drops the small coordinates, so directions with consistently small gradients would never be updated. Error feedback keeps the residual $e_t=g_t+e_{t-1}-C(g_t+e_{t-1})$, the part not sent, and adds it to the next step's gradient before compressing. Dropped information is therefore delayed, not lost, and over time every coordinate's accumulated gradient is eventually transmitted (in the laboratory, with top-1 compression and gradient noise on three coordinates, a fourth coordinate with a small consistent gradient stays at $0.98$ of its starting value after 5,000 steps without feedback and reaches $0.007$ with it); theory shows convergence at rates close to uncompressed SGD under suitable conditions (Stich et al., 2018; Karimireddy et al., 2019). Compression is rarely used within modern data centres because high-bandwidth interconnects and overlap make it unnecessary and because it interacts with Adam and mixed precision, but it matters for training across slow links, such as across data centres or in federated learning.

**Q7 (debugging). "With FSDP, step time is twice what you expected, and the profiler shows long gaps between kernels. What do you check?"** Likely causes: all-gathers that are not prefetched, so each layer waits for its parameters (enable forward and backward prefetching, which issue the next layer's all-gather while the current one computes); a wrapping policy that is too coarse (one huge FSDP unit means one huge all-gather that cannot overlap) or too fine (many small collectives with latency overhead), typically fixed by wrapping each Transformer block; CPU-bound launch overhead from many small operations, which torch.compile or CUDA graphs reduce; rate limiting that throttles all-gathers to bound memory; and synchronization points such as `.item()` calls or logging that stall the stream (Chapter 30's short questions about large-scale training discuss these). Mixed-precision settings also matter: all-gathering parameters in float32 instead of bfloat16 doubles the traffic.

**Q8 (math). "In the pairwise endpoint model, derive the total received-byte lower bound $2(N-1)n$ and the corresponding bound for the busiest rank. Which algorithms meet the latency bound?"** Count partial values: the $n$ positions start with $N$ partial values each and must end with one, and a received byte added into a local value removes at most one, so the reduction needs $(N-1)n$ received bytes in total; distributing the $n$ final sums to the $N-1$ ranks that did not form them needs another $(N-1)n$. Some rank therefore receives at least $2\frac{N-1}Nn$ bytes. Separately, after $t$ rounds of pairwise exchange a rank's value depends on at most $2^t$ inputs, so $\lceil\log_2N\rceil$ rounds are necessary. The ring meets the bandwidth bound with linear latency; recursive doubling meets the latency bound with $n\log_2N$ bytes; recursive halving followed by recursive doubling meets the bandwidth bound with $2\log_2N$ rounds, within a factor of two of both bounds; the pipelined double binary tree has logarithmic latency and about $2n$ bytes. The follow-ups are contention (halving–doubling's distant partners share links on real topologies) and in-network reduction, which beats the bound by moving the additions into the switch.

**Q9 (math). "Your all-to-all for expert parallelism uses 63 point-to-point messages per rank on 64 ranks. When would Bruck's algorithm be better?"** Direct exchange sends $N-1$ messages of $n/N$ bytes each: $(N-1)\alpha+\frac{N-1}Nn\beta$. Bruck's algorithm sends $\lceil\log_2N\rceil$ messages, each carrying about half of the data: $\lceil\log_2N\rceil\alpha+\frac n2\lceil\log_2N\rceil\beta$. It wins when the latency saved, $(N-1-\log_2N)\alpha=57\alpha$ at $N=64$, exceeds the extra bandwidth, $(\frac{\log_2N}2-\frac{N-1}N)n\beta\approx2n\beta$, that is, for messages below about $28\alpha/\beta$ bytes, 3.5 MB at $\alpha=5$ µs and 25 GB/s. Expert-parallel dispatch in training usually moves more than that per rank, so direct exchange (with many messages in flight at once, which the model's one-message-at-a-time assumption ignores) is the norm, while latency-bound decode-time dispatch favours fewer, larger messages.

**Q10 (math). "How would you choose DDP's bucket size from first principles?"** Let the backward pass produce $G$ bytes of gradients over $T$ seconds and a bucket of $b$ bytes cost $\alpha_{\mathrm{eff}}+bc$. If the channel finishes each bucket before the next is ready, only the last bucket is exposed; if not, a backlog accumulates. The best bucket is the smallest that keeps up, $b^\ast=\alpha_{\mathrm{eff}}/(T/G-c)$, which exists only if the total communication $Gc$ is shorter than $T$. For 2 GB over 200 ms on 64 ranks at 25 GB/s and 5 µs latency this gives 29.6 MB and 3.0 ms exposed, which the chapter's simulation confirms (31 MB, 3.1 ms), against more than a second with 1 MB buckets and 79 ms with 1 GB buckets. The answer should note that $\alpha_{\mathrm{eff}}$ grows with the ring length, that gradients are not produced uniformly (the embedding's gradient may arrive last), and that if $Gc>T$ no bucket size can hide the communication.

**Q11 (depth). "What does ZeRO++ change, and what does it cost?"** It reduces ZeRO-3's cross-node traffic per step from three model sizes to 0.75: the forward all-gather sends INT8 weights (0.5), a secondary weight shard inside each node serves the backward all-gather over NVLink (0), and the gradient reduce-scatter becomes a hierarchical INT4 all-to-all that reduces inside a node first (0.25). The costs are quantisation error in the forward weights and in the gradients, memory for the secondary copy, and quantisation kernels; the paper reports no convergence loss in its experiments and up to 2.16 times throughput at 384 GPUs. It helps when the per-GPU batch is small or the network slow, the regime in which FSDP's communication is exposed.

**Q12 (depth). "You switch from AdamW to Muon in an FSDP run. What breaks, and how do you shard it?"** Muon orthogonalises each weight matrix's momentum with Newton–Schulz iterations, which need the whole matrix, while FSDP or ZeRO gives each rank a flat or row shard. Either gather each matrix on an owner rank, update it there and scatter the result, which adds communication comparable to ZeRO-3's, or assign ownership by whole matrices so that the existing reduce-scatter and all-gather run on matrix-aligned shards and each rank updates only its own matrices, which adds no communication but needs load balancing because matrices differ in size. The arithmetic is not the obstacle: five quintic iterations cost well under 1% of the training FLOPs of the same matrix at millions of tokens per step (0.5% for a $4096\times4096$ matrix at 4 million tokens in the chapter's estimate). The follow-ups are what happens to the tensor-parallel shards of a matrix (they also need gathering or a sharded Newton–Schulz) and how the update's scale is matched to AdamW's when switching.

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

**Exercise 41.1.** Compute DDP, ZeRO-1, ZeRO-2, and ZeRO-3 model-state memory for a 13B model on 32 GPUs.

*Solution.* DDP: $16\times13=208$ GB. ZeRO-1: $4\times13+12\times13/32=52+4.9=56.9$ GB. ZeRO-2: $26+14\times13/32=26+5.7=31.7$ GB. ZeRO-3: $208/32=6.5$ GB plus gathered layers.

**Exercise 41.2.** A ring all-reduce of 1 GB over 64 ranks with $\alpha=10\ \mu\mathrm{s}$ and 25 GB/s links: estimate its time and the share due to latency.

*Solution.* The bandwidth term is $2\cdot\frac{63}{64}\cdot10^9/(25\times10^9)\approx78.8$ ms. The latency term is $126\times10\ \mu\text{s}=1.26$ ms, about 1.6% of the total. For a 1 MB message, the bandwidth term would be 0.079 ms and latency would dominate.

**Exercise 41.3.** Why does clipping each rank's local gradient before the all-reduce differ from clipping the global gradient?

*Solution.* Clipping is nonlinear. The average of clipped local gradients differs from the clipped average whenever any local norm exceeds the threshold, and the global norm can be below the threshold even when local norms are not, or vice versa.

**Exercise 41.4.** Show that ZeRO-1's reduce-scatter plus all-gather communicates the same volume as DDP's all-reduce.

*Solution.* A ring all-reduce is implemented as a reduce-scatter ($\frac{N-1}Nn$ per rank) followed by an all-gather ($\frac{N-1}Nn$). ZeRO-1 performs the same two collectives, except that the all-gather carries updated parameters instead of reduced gradients, and both have $n$ elements.

**Exercise 41.5.** HSDP with 8 GPUs per node and 16 nodes, 70B parameters: give the model-state memory per GPU and the inter-node traffic per step.

*Solution.* Memory is $16\times70/8=140$ GB, which does not fit on 80 GB GPUs. The sharding group must be larger (16 GPUs over two nodes gives 70 GB, which is still tight), or full sharding, offloading, or tensor parallelism must be used. Inter-node traffic is an all-reduce of each rank's $\Psi/8$ gradient shard across the 16 replicas.

**Exercise 41.6.** Show that recursive halving followed by recursive doubling sends exactly $2\frac{N-1}Nn$ elements per rank for $N=2^k$.

*Solution.* In the reduce-scatter half, round $i=1,\dots,k$ exchanges half of the current range, $n/2^i$ elements; the total is $n(1-2^{-k})=\frac{N-1}Nn$. The all-gather sends the same amounts in reverse order. The total is $2\frac{N-1}Nn$, and the laboratory's count for $N=8$, $n=8{,}000$ is 14,000.

**Exercise 41.7.** With $\alpha=5$ µs and 25 GB/s, at what message size does a ring all-reduce on 1,024 ranks become slower than the double binary tree?

*Solution.* Equate $2(N-1)\alpha+2\frac{N-1}Nn\beta$ with $2\log_2N\alpha+2n\beta$: $2(1023-10)\alpha=2n\beta/N$, so $n=1013N\alpha/\beta\approx1013\times1024\times5\times10^{-6}\times25\times10^9\approx1.3\times10^{11}$ bytes. The ring is slower for every message below about 130 GB, which is why trees dominate at this scale (the earlier section's crossover formula).

**Exercise 41.8.** A switch performs the reduction (SHARP). What is the all-reduce time of 1 GB on 64 ranks at 25 GB/s per link direction, and what new numerical question does it raise?

*Solution.* About $n\beta=40$ ms instead of 79 ms for the ring. The reduction now happens in the switch's arithmetic and in its order, so the reduction precision (for example whether BF16 gradients are summed in BF16 or FP32) and the reproducibility across runs depend on the switch, which should be checked before relying on it for low-precision gradients.

**Exercise 41.9.** Streaming DiLoCo synchronises the model in 8 fragments over an outer step of $H=100$ inner steps. By how much does it reduce the peak and the average bandwidth relative to DiLoCo and relative to data parallelism?

*Solution.* DiLoCo already divides the average volume by $H=100$ relative to data parallelism, but each synchronisation moves the whole model at once. Fragments divide the peak volume per synchronisation by 8 and spread the transfers over the outer step; the average is unchanged relative to DiLoCo (each fragment is still synchronised once per outer step) unless the deltas are also quantised.

## Fundamentals and follow-up

### Distributed loss normalization

**Fundamentals.** Two workers supervise 30 and 10 tokens. What fraction of the examples in a global token mean should come from the second worker?

**Follow-up.** The workers' local mean gradients are 2 and 6 for one parameter. Find the global token-mean gradient. If the framework averages two worker gradients, how should each local mean be scaled?

### Worked solutions

**Fundamentals.** Each supervised token counts once. The second worker supplies $10/(30+10)=1/4$ of the total.

**Follow-up.** The corresponding gradient sums are 60 and 60, and their global mean is $120/40=3$. Before a two-worker average, multiply local means by $2n_i/40$, where $n_i$ is the local token count. The scaled values are 3 and 3. The rescaling cancels the framework's factor of one half and weights each token equally.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Li et al., "PyTorch Distributed: experiences on accelerating data parallel training" (VLDB 2020), describes DDP's buckets and overlap. Rajbhandari et al., "ZeRO" (SC 2020), and Ren et al., "ZeRO-Offload" (2021). Zhao et al., "PyTorch FSDP" (VLDB 2023). Patarasuk and Yuan, "Bandwidth optimal all-reduce algorithms" (2009), and Thakur, Rabenseifner, and Gropp, "Optimization of collective communication operations in MPICH" (2005), cover the cost model. Vogels et al., "PowerSGD" (2019), and Douillard et al., "DiLoCo" (2023). Goyal et al., "Accurate, large minibatch SGD" (2017), covers learning-rate scaling. McCandlish et al., "An empirical model of large-batch training" (2018), covers the critical batch size. See [Patterns, Predictions, and Actions](source:B05) for the optimization background and Chapter 43 for launching and debugging these jobs.

For the collective-algorithm and 2024–2026 sections: Thakur, Rabenseifner and Gropp, "Optimization of collective communication operations in MPICH" (IJHPCA, 2005); Chan et al., "Collective communication: theory, practice, and experience" (CCPE, 2007); Sanders, Speck and Träff, "Two-tree algorithms for full bandwidth broadcast, reduction and scan" (Parallel Computing, 2009); Bruck et al., "Efficient algorithms for all-to-all communications in multiport message-passing systems" (IEEE TPDS, 1997); Hu et al., "Demystifying NCCL" ([arXiv:2507.04786](https://arxiv.org/abs/2507.04786)); Wang et al., "ZeRO++" ([arXiv:2306.10209](https://arxiv.org/abs/2306.10209)); Zhang et al., "How does critical batch size scale in pre-training?" ([arXiv:2410.21676](https://arxiv.org/abs/2410.21676)); Merrill et al., "Critical batch size revisited" ([arXiv:2505.23971](https://arxiv.org/abs/2505.23971)); Charles et al., "Scaling laws for DiLoCo" ([arXiv:2503.09799](https://arxiv.org/abs/2503.09799)); Douillard et al., "Streaming DiLoCo" ([arXiv:2501.18512](https://arxiv.org/abs/2501.18512)); Peng et al., "DeMo" ([arXiv:2411.19870](https://arxiv.org/abs/2411.19870)); Zhang et al., "SimpleFSDP" ([arXiv:2411.00284](https://arxiv.org/abs/2411.00284)); Liang et al., "TorchTitan" ([arXiv:2410.06511](https://arxiv.org/abs/2410.06511)); Jiang et al., "MegaScale" ([arXiv:2402.15627](https://arxiv.org/abs/2402.15627)).

The real-process laboratory follows the [PyTorch DDP reduction and join contracts](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) and [process-group ordering documentation](https://docs.pytorch.org/docs/stable/distributed.html), checked 3 November 2026. The installed execution version is recorded with the laboratory result.
