# Large-scale training: design, launch, benchmarking, and debugging

Before launching a large training run, you need to know whether the model fits, how long the run is likely to take, and how much progress you lose on a restart. Each answer depends on a different measurement. We will work through a concrete training budget, then turn its assumptions into small experiments that can expose faults before you commit the full cluster.

## A design exercise

**Problem.** Train a 70B-parameter dense decoder-only Transformer on 2 trillion tokens with 512 H100 GPUs (64 nodes of 8, NVLink within nodes, 400 Gb/s InfiniBand per GPU). Estimate the time, choose a parallel layout, and design the data pipeline.

**Compute budget.** Let $P$ be the parameter count and $D$ the number of training tokens. A dense weight used once per token contributes a multiplication and addition on the forward pass. Training a linear layer also computes gradients with respect to its weights and input, requiring two products comparable in size to the forward product. This yields about $6PD$ floating-point operations for the weight matrix products. Treating every parameter that way is an approximation, since embedding lookups and other operations have different costs. Here $6\cdot70\times10^9\cdot2\times10^{12}=8.4\times10^{23}$ operations.

The attention score and value products have a separate cost. For a full sequence of length $s$ and combined head width $h$, $QK^\top$ and $PV$ each cost about $2s^2h$ operations per layer in forward, where the head dimensions add up to $h$. Counting their backward products in the same way brings the total to $12s^2h$ per layer and sequence, or $12Lsh$ per training token over $L$ layers. With $L=80$, $h=8192$, and $s=4096$, this is $3.22\times10^{10}$ extra operations per token. This estimate uses full attention. An implementation that skips causal tiles does less work on these two products.

For this exercise, use $989$ TFLOP/s of BF16 peak per accelerator and assume the training run achieves $`40\%`$ of that peak under the same operation-count convention. The effective cluster rate is then $512\cdot0.40\cdot989\times10^{12}=2.03\times10^{17}$ FLOP/s. The work estimate including full attention is about $9.04\times10^{23}$ operations. Dividing by the effective rate gives $4.46\times10^6$ seconds, or roughly $52$ days. This is a throughput estimate with no allowance for failures, validation, or startup. A pilot run can replace the assumed $`40\%`$ with a measured rate.

**Memory.** A mixed-precision Adam recipe storing 2-byte weights, 2-byte gradients, and 12 bytes of master weights and optimizer moments uses 16 bytes per parameter. The unsharded state alone is $16\cdot70\times10^9=1.12\times10^{12}$ bytes, or $1.12$ TB. With one sequence per microbatch, the simplified fused-attention estimate of $32$ bytes per token per hidden coordinate per layer gives $32\cdot4096\cdot8192=2^{30}$ bytes, or one GiB, per layer. There are 80 layers, so this estimate adds 80 GiB of activations for a single unsharded microbatch with full activation storage. For an $80\times10^9$-byte budget, model states alone need at least a factor of $14$ reduction and leave no space at equality. Reserving half that byte budget for other allocations raises the target to a factor of $28$ before rounding to a feasible layout. Use the actual allocator's device capacity when choosing the layout.

### Place the model on the cluster

Start with tensor parallelism of degree $t=8$. Eight GPUs in one node each hold a slice of the large projection matrices. Keeping this group inside the node means its frequent reductions use the local high-bandwidth links. Split the network depth across $p=4$ pipeline stages. In the equal-size approximation each stage runs 20 of the 80 layers, and a model replica spans $8\cdot4=32$ GPUs. The cluster fits $d=512/32=16$ such replicas. In a real partition, the stages that handle embeddings or the output loss may need fewer transformer layers to balance their memory and compute.

The average rank owns $70\times10^9/32=2.1875\times10^9$ parameters. Under optimizer-state sharding, each rank keeps the two-byte weight and two-byte gradient for each of those parameters, but holds only $1/16$ of the 12 bytes of optimizer state for them. The modeled state per rank is therefore $2.1875\times10^9(4+12/16)\approx10.4$ GB. A sequence-parallel activation that would take one GiB on a full layer is about one eighth of that if its token rows are evenly sharded. With the 20-layer stage and at most four live microbatches in this idealized forward/backward schedule, these saved activations would take $4\cdot20\cdot1/8=10$ GiB. Norm scales, replicated buffers, gathered activations, pipeline transfers and kernel workspaces can push the actual peak higher. Inspect the first and last stages and change the microbatch size in a pilot to see which memory increases with it.

### Choose the optimizer batch

Take 1,024 sequences of 4,096 tokens, or 4,194,304 tokens per update before any ignored labels. Sixteen replicas each process 64 sequences. With one sequence per microbatch, there are $m=64$ microbatches on each replica. In the ideal noninterleaved pipeline with equal stages and no communication delays, the four stages have three fill and drain slots relative to 64 productive slots, giving an idle fraction $`3/(64+3)\approx4.5\%`$. Interleaving two model chunks per stage can reduce the ideal bubble overhead relative to useful work from $3/64$ to $3/(2\cdot64)$, at the price of more boundaries and transfers.

Corresponding ranks of the 16 replicas combine their gradients. Under the optimizer sharding recipe, a reduce-scatter delivers the averaged gradient shard each rank will update, and an all-gather distributes the updated weights. A rank's full local tensor is $2\cdot2.1875\times10^9=4.375$ GB in either of those BF16 collectives. On a ring each sends $15/16$ of that size per rank, so the two operations send about 8.20 GB per rank in total. At an ideal effective 50 GB/s per direction, that is about 164 ms of bandwidth time before startup. A reduction can overlap a backward pass if its bucket is ready early. The exchange of updated weights depends on the optimizer and must finish before those weights are used again. The estimate alone says little about how much time these operations add to the step. [Narayanan et al., Megatron-LM, §2–3](https://arxiv.org/abs/2104.04473).

### Feed the same data after a restart

Tokenize offline into sharded files and give each data-parallel replica a disjoint stream of training examples. The tensor and pipeline ranks within that replica share the stream assignment and the metadata needed to interpret it. The first stage needs token IDs, the last needs labels, and intermediate attention layers need the positions and mask information appropriate to their inputs.

Packing short documents into a fixed-length sequence can avoid large runs of padding. Suppose three documents contain 1,024, 1,024 and 2,048 tokens. In three separate 4,096-token padded inputs, the projection layers would process up to 12,288 positions if the kernel also projects the padding. One packed input can project 4,096 positions. Preserve each document's attention and target boundaries. Each query may see preceding tokens within its own document, and the target at the end of one document must not be the beginning of the next. If the attention kernel skips disallowed pairs, the number of allowed score pairs is $\sum_i\ell_i(\ell_i+1)/2=3{,}147{,}776$, where $\ell_i$ is document length. Treating the packed input as a single causal document would allow $4096\cdot4097/2=8{,}390{,}656$ pairs. A kernel that forms dense tiles before applying the mask may execute more work than the allowed-pair count suggests. Track projected positions, legal attention pairs, and supervised loss tokens separately.

At two bytes per ID, 4,194,304 token IDs occupy about 8.4 MB across the cluster per step. A wider vocabulary may need a larger integer type. At roughly nine seconds per step in this example, the raw token payload is modest, but opens, metadata reads, remote I/O and stalls on the slowest rank can still starve the devices. Save the dataset manifest, assigned order and committed data position alongside the optimizer. A checkpoint that restores the step number without restoring the input stream can repeat or skip examples.

**What would change the design?** A longer context ($s=128{,}000$) adds context parallelism. An MoE variant adds expert parallelism over the data-parallel dimension. A smaller cluster pushes toward FSDP with $t=8$ and no pipelining. Slower inter-node links favour HSDP or larger pipeline degrees over larger data-parallel degrees.

## Measuring efficiency

Model FLOPs utilization (MFU) asks how much of the available arithmetic rate advanced the stated training workload. If the model calculation takes $F_{\mathrm{model}}$ FLOPs per token, the run processes $q$ tokens per second, and $N$ accelerators each have peak rate $P_{\mathrm{peak}}$, then

```math
\mathrm{MFU}=\frac{qF_{\mathrm{model}}}{NP_{\mathrm{peak}}}.
```

The numerator and denominator both have units of FLOPs per second. Hardware FLOPs utilization (HFU) uses the arithmetic actually executed in the numerator, including repeated forward operations during activation checkpointing. For example, suppose a step advances 40 units of model arithmetic per second on hardware that can do 100, and recomputes 15 more units each second. Its MFU is 40% and its HFU is 55%. If recomputation is removed and the useful rate stays the same, MFU stays at 40% while HFU drops to 40%. Report how attention and padding enter the model count before comparing runs. Published values include 46.2% MFU and 57.8% HFU for PaLM 540B, and 38–43% MFU across the configurations reported for Llama 3 405B. [PaLM, §4.1 and Appendix B](https://jmlr.org/papers/v24/22-1144.html) · [Llama 3, §3.3 and Table 4](https://arxiv.org/html/2407.21783).

Several "utilization" metrics measure different things. `nvidia-smi`'s GPU utilization is the fraction of time in which at least one kernel was running, so a single tiny kernel running continuously reports 100%. SM activity (from DCGM or Nsight) is the fraction of SMs busy. Tensor-core activity is the fraction of cycles in which the tensor pipes are active. HBM bandwidth utilization is achieved bytes per second over peak. A job can show 100% GPU utilization and 10% tensor activity, for example when it is memory-bound or launch-bound. Higher GPU utilization with lower throughput can result from extra recomputation, synchronization spinning, or communication kernels occupying SMs. The useful quantity is tokens per second, or MFU, at fixed training semantics.

## Benchmarking methodology

A useful timing window begins after compilation, autotuning, allocator growth and communicator setup have settled. Accelerator launches are asynchronous. If you start a host timer, enqueue a kernel, and read the timer at once, you measure how long the host took to submit it. For elapsed training throughput, drain earlier work before the window, time several normal optimizer steps, then wait for the final accelerator work before stopping the host timer. Synchronizing between every kernel would change the overlap that the benchmark is supposed to measure. For a particular kernel or stream, use accelerator events on that stream and wait before reading the result.

Log the number of supervised tokens and the elapsed wall time across the whole job. In a synchronous run a late dependency on one rank can hold up work elsewhere. Inspect aligned rank traces and report step percentiles over repeated windows. Keep model, batch, sequence mix and precision fixed when measuring strong scaling. Record device and network topology, driver, runtime and collective settings so another reader can reproduce the comparison. When an optimization changes precision or batch semantics, also compare time to the same validation outcome.

**Strong and weak scaling.** Weak scaling increases the number of GPUs with a fixed per-GPU batch, so the global batch grows. Strong scaling fixes the global batch, so per-GPU work shrinks. Report incremental efficiency, $\frac{\text{throughput}(2N)}{2\thinspace \text{throughput}(N)}$, as the cluster grows, which locates where scaling breaks.

**Decomposition.** To find where time goes, compare: compute-only throughput on one GPU with the same per-GPU work; the isolated collective bandwidth from `nccl-tests` against the bandwidth achieved inside training; the overlap efficiency, $1-\frac{\text{exposed communication}}{\text{total communication}}$; the pipeline bubble against its theoretical value; and the data-loader time (replace the loader with synthetic data, and if the step time drops, the input pipeline was a bottleneck). A profiler timeline (PyTorch profiler or Nsight Systems) aligned across ranks shows the critical path. Optimizing kernels that are already hidden behind communication does not reduce the step time.

## Diagnosing poor scaling

A step classifies into one of five regimes, each with a signature. *Compute-bound*: high tensor activity, and long GEMM and attention kernels dominate. The remedies are kernel efficiency, larger tiles, FP8, or less recomputation. *HBM-bound*: high memory bandwidth with low tensor activity, dominated by elementwise and normalization kernels. The remedy is fusion (Chapter 39). *Communication-bound*: long NCCL kernels on the critical path and compute idle waiting for collectives. The remedies are better overlap, bucket tuning, smaller tensor-parallel degree across slow links, hierarchical collectives, or larger per-GPU batches. *Latency- or launch-bound*: many tiny kernels with gaps between them on the timeline and low GPU activity. The remedies are CUDA graphs, `torch.compile`, and larger microbatches. *Input-bound*: the GPU idles at the start of each step while the host waits for data. The remedies are more loader workers, pinned memory, prefetching, and offline preprocessing.

At scale, **stragglers** dominate. With thousands of ranks, the probability that at least one is slow at any step (thermal throttling, a failing link, a noisy neighbour, an uneven data shard) approaches one, and every synchronous collective waits for it. Identify stragglers from the per-rank distribution of time spent before collectives (the fast ranks wait inside the collective, so the straggler is the rank that waits least), and distinguish persistent stragglers (hardware, which should be cordoned) from random ones (load imbalance, such as variable sequence lengths when batches are formed by number of examples instead of by tokens). **Hidden synchronizations** such as `.item()`, `print(loss)`, a CPU-side `if torch.isnan(x).any()`, or a non-pinned host-to-device copy stall the host's launch queue and destroy overlap. Logging should accumulate metrics on the GPU and transfer them every $k$ steps.

## Launching distributed jobs

Launch one worker process per accelerator. The *global rank* identifies the process in the job and the *local rank* identifies the process on its own host. For example, under a fixed two-node launch with eight processes per node, global rank 11 can be local rank 3 on the second node. Use that local rank to select the visible GPU, then initialize the NCCL process group. A rendezvous gives the workers a common place to agree on membership. Launch the same `torchrun` command on both nodes, with a shared job-specific rendezvous ID and a host and port reachable from both.

```bash
torchrun --nnodes=2 --nproc-per-node=8 --rdzv-backend=c10d \
  --rdzv-id=training-run-42 --rdzv-endpoint=HOST:PORT train.py
```

Inside the program, use `torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))` before initializing the GPU process group and before allocating model state on that device. Under Slurm, one pattern starts a `torchrun` launcher on each node. A different pattern lets Slurm launch one worker per GPU and sets the process-group environment from the scheduler's global and local task identifiers, plus the job size and rendezvous endpoint. Choose one process launcher so that workers are not spawned twice. Confirm that the resolved host, device and network interfaces match the assumed topology. Use compatible versions across hosts and check CPU and NIC placement when cross-socket traffic is a bottleneck. [PyTorch elastic launch](https://docs.pytorch.org/docs/main/elastic/run.html) · [PyTorch train-script setup](https://docs.pytorch.org/docs/stable/elastic/train_script.html).

**Process groups.** Multi-dimensional parallelism creates subgroups (`new_group` or `DeviceMesh`) for the tensor, pipeline, and data dimensions. Every rank must create every group in the same order, even groups it does not belong to.

**When a run stops at a collective.** Every participant has to call compatible operations in the same order within the group. If one rank exhausts its loader and leaves before the next all-reduce, the ranks that entered the call wait until error handling or timeout intervenes. Find the first rank-specific error, then compare group membership, sequence number, operation and tensor shape. With the PyTorch NCCL flight recorder, a positive `TORCH_NCCL_TRACE_BUFFER_SIZE` keeps a history and `TORCH_NCCL_DUMP_ON_TIMEOUT=1` enables the timeout dump. NCCL topology logs and distributed consistency checks provide different evidence. Validate the rendezvous separately if no rank has entered training at all. [PyTorch NCCL environment variables](https://docs.pytorch.org/docs/stable/torch_nccl_environment_variables.html).

## Numerical instabilities and loss spikes

**Locate the first bad step.** A NaN loss at step 20,000 has a first cause, often much earlier. Log the global gradient norm, the update-to-weight ratio per layer, the loss scale (for FP16), the maximum attention logit, and the activation and parameter norms at every step, cheaply, on the GPU. Checkpoints must include optimizer state, random-number generator states, and data-loader position, so that a run can be resumed exactly at an earlier step and replayed to bisect the failure. Determine whether the failure is sudden (a bad batch, an overflow) or gradual (growing norms, a drifting loss scale, attention logits increasing over thousands of steps).

**Localize.** Check that the parameters are finite before the forward pass, then find the first module whose output is non-finite with forward hooks, then the first gradient with backward hooks. Forward hooks report where non-finite values first appear, which may be downstream of the cause (for example, a huge but finite activation that overflows later). Record distributions (maximum absolute values), not only finiteness flags. In data-parallel training, one rank's NaN gradient poisons all ranks after the all-reduce. A per-rank finite flag recorded before its tensor enters the reduction can localize the culprit, and a coordinated decision lets all ranks skip the optimizer step consistently. DDP may start reductions during backward, so an ordinary post-backward check cannot retroactively run before them; the instrumentation and ordering are developed below.

**Common causes and remedies.** *Learning rate too high*, or no warm-up: Adam's second moment is poorly estimated early on, so the first updates are too large (Chapter 5). Use warm-up and lower peak rates for larger models. *Data*: a corrupt or degenerate batch (all padding, a huge repeated sequence). Check token statistics of the offending batch, then skip or rewind past it. *FP16 overflow*: fix it with dynamic loss scaling and clip after unscaling (Chapter 40), or switch to BF16. *Attention logit growth*: the norms of $Q$ and $K$ grow until softmax saturates. QK-normalization (layer norm on queries and keys) or capping logits with $c\tanh(x/c)$ prevents it. *Output logit drift*: z-loss, $10^{-4}\log^2Z$, keeps the log-partition function near zero (Chapter 20). *Adam epsilon too small* for very small second moments in BF16 or FP32 can blow up updates. *Normalization bugs*: incorrect global token normalization (dividing by local instead of global token counts, double-scaling under accumulation) changes the effective learning rate. *Hardware*: silent data corruption on a faulty GPU produces errors on one rank that are not reproducible elsewhere, and is detected by replaying the step on other hardware.

**Loss spikes** that recover on their own are common in large-scale training. Remedies in reports include rewinding to a checkpoint before the spike and skipping the data batches around it (PaLM), lowering the learning rate, increasing $\epsilon$, and architectural stabilizers (QK-norm, z-loss, and removing biases). Clipping the global gradient norm (typically to 1.0) prevents single steps from moving parameters far. A rising clipping frequency is itself a warning sign.

## Fault tolerance and checkpointing

At scale, failures are routine. Over 54 days of Llama 3 405B pre-training on 16,384 GPUs, Meta reported 466 job interruptions, 419 of them unexpected, about 78% attributed to confirmed or suspected hardware issues. [Llama 3, §3.3.4 and Table 5](https://arxiv.org/html/2407.21783). With a mean time between failures $M$ for the whole job and a checkpoint cost $C$ (the time during which training is paused), checkpointing every $\tau$ seconds wastes $C/\tau$ of the time on saving and, on average, $\tau/2$ of recomputation per failure, so the expected waste fraction is

```math
w(\tau)\approx\frac{C}{\tau}+\frac{\tau}{2M},\qquad\frac{dw}{d\tau}=-\frac{C}{\tau^2}+\frac{1}{2M}=0\ \Longrightarrow\ \tau^\star=\sqrt{2CM},
```

which is Young's formula (Daly gives a higher-order correction), with waste $w(\tau^\star)=\sqrt{2C/M}$. For $C=60$ s and $M=3$ hours, $\tau^\star=\sqrt{2\cdot60\cdot10{,}800}\approx1{,}140$ s, about 19 minutes, with 10.5% waste. Restart time adds to the per-failure cost. Asynchronous checkpointing reduces $C$ to the time needed to copy states to host memory (the write to storage proceeds in the background), and in-memory checkpoints replicated on peer nodes reduce restart time. Sharded checkpoints (Chapter 41) let all ranks write in parallel. Elastic training (`torchrun` with `--max-restarts` and node-count ranges) restarts with the surviving nodes, which changes the data-parallel degree. Resharding all required state and keeping the global batch and objective normalization fixed preserve the intended optimizer objective; changed random streams, summation order, data assignment, or schedules can still change the trajectory.

A checkpoint can be cheap for the training stream and slow to become usable after a crash. Suppose training blocks for 3 seconds to copy a consistent snapshot into staging buffers. The writer then takes another 27 seconds to publish a new checkpoint. If a failure arrives 12 seconds after saving began, recovery still depends on the previous committed checkpoint. Record both **blocking time**, which interrupts training, and **time to durability**, which determines when the checkpoint can survive the failure model. For a sharded checkpoint, each worker writes its shard under a fresh checkpoint ID. Publish the completion record only after all required shards and the metadata are durable. A local atomic rename can hide partial writes from directory readers. It does not by itself establish durability across hosts or power loss. [PyTorch Distributed Checkpoint documentation](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)

## From a proposed configuration to evidence

Before spending a large compute budget, run a small case whose gradient you can calculate on one device. Then time the distributed step with its usual overlap and stop the pilot after a checkpoint. Comparing the recovery with uninterrupted training can expose a third kind of error even when the gradient and timing checks pass.

### Count work that advances training

Two runs each process 4,096 tensor positions per step. One spends 1,024 positions on padding and takes 100 ms. That run processes 40,960 positions per second but only 30,720 real tokens per second. The other packs documents so that 4,096 positions hold real tokens and takes 110 ms. It looks slower at about 37,236 positions per second, yet processes about 21 percent more real tokens each second. If either run also ignores labels at document boundaries, count supervised targets separately. Compare the times on the same document stream with the same masking and objective. Where packing changes the actual attention work, report the FLOP convention in addition to throughput. To compare time to quality, carry both runs to the same predeclared validation threshold and record time spent on checkpoints and evaluation.

### Unequal tokens and accumulation: derive the scalar loss

Suppose rank $r$ has $n_r$ valid supervised tokens across all its microbatches in one optimizer step. Let $S_r$ be their summed loss and $N=\sum_rn_r$ the global count. The desired objective is $L=\sum_rS_r/N$. DDP averages gradients over $d$ ranks. Each rank must therefore backpropagate

```math
L_r^{\mathrm{backward}}=\frac{d}{N}S_r,
\qquad
\frac1d\sum_r\nabla L_r^{\mathrm{backward}}
=\frac1N\sum_r\nabla S_r.
```

Counts can be collected before backward from the masks for the entire accumulation window. If a microbatch has $n_{rj}$ tokens, backpropagate $dS_{rj}/N$, not its mean divided by the number of accumulation steps. The latter weights short and long microbatches equally and changes the objective. With `no_sync`, place both the forward and backward of the nonsynchronizing microbatches inside the context; synchronizing only the last backward still produces the intended sum. Loss logging is separate: all-reduce detached summed losses and divide by $N$, without multiplying the reported loss by $d$.

The laboratory uses unequal counts 2, 5, and 11 and checks the gradient against a single concatenated batch. Averaging three local means fails that equality even though every rank reports a plausible scalar loss. If $N=0$, all ranks must agree to skip the update; dividing by a clamped count and updating Adam with zero gradients can still change parameters through momentum or weight decay. Empty local batches also require compatible graph participation or an explicitly supported uneven-input protocol, so a formula for weighting does not by itself prevent DDP hangs.

### Time the dependency graph, not the sum of timers

A training step is a dependency graph. Compute and communication can overlap, and an operation with a large inclusive duration need not be on the critical path. Consider 80 ms of backward compute with a 30 ms collective launched after 20 ms. It completes at 50 ms, so all 30 ms are hidden and the step still takes 80 ms. Launching the same collective after 70 ms makes the step take 100 ms. Reducing the collective to 10 ms saves zero time in the first case and 20 ms in the second. Adding the two durations would report 110 ms for both and lead to the wrong optimization.

In a trace, locate when the next dependent operation becomes runnable. Attribute exposed communication to that wait. A slow rank may arrive late at a collective while every other rank shows a long communication event; a low wait on one rank is a clue, not proof that it caused the delay. Compare preceding kernels, loader stalls, transport events, and synchronized timestamps. Inject a controlled delay into one rank in a small reproduction and confirm the expected trace signature before applying that diagnosis to the production trace.

An Amdahl calculation provides a ceiling. If 70% of a step is a kernel family and an optimization halves its time, maximum speedup with all else fixed is $1/(0.3+0.7/2)=1.538$. If that work was hidden behind a longer network transfer, the realized speedup can be zero. Report model FLOPs using a stated convention, and do not compare a causal triangular-attention FLOP count with a full-attention count as if a change in utilization were a hardware improvement.

![The same 30 ms transfer is hidden when launched early and adds 20 ms to the critical path when launched late. Durations alone do not identify exposed communication.](../diagrams/critical-path-overlap.pdf)

### Strong scaling and useful training progress

At fixed global batch, an elementary step model is $T(N)=A/N+C$, where $A$ is parallelizable one-device compute and $C$ is exposed overhead. Against a one-device baseline $A+C$, speedup is $(A+C)/(A/N+C)$ and efficiency is speedup divided by $N$. With $A=1$ s and $C=0.02$ s, efficiency falls from 88% at eight devices to 45% at 64, despite throughput increasing. Extra devices buy less time while consuming more device-seconds.

Weak scaling changes the global batch and therefore the number of optimizer steps needed to reach a target loss. Tokens per second alone is insufficient if larger batches require more tokens to match quality. Compare elapsed time and cost to the same held-out loss or downstream criterion, while reporting the batch, schedule in tokens, optimizer settings, and data order. A run that changes precision must also compare instability frequency and convergence; a faster successful step does not account for a later rewind. For MoE, report activated versus total parameters and the routing distribution so that a FLOP estimate is interpretable.

A useful benchmark has a warm-up phase, multiple measured windows, and an explicit boundary around the measured work. If checkpoint writes and validation are outside that boundary, report their share separately when predicting end-to-end training time. A median step time predicts ordinary operation; a long-run budget also needs the frequency and cost of interruptions and slow steps. These are different questions, so retain both measurements.

### Rank, group, and collective contracts

A global rank identifies a process, a local rank selects a device on its node, and a mesh coordinate identifies its role in a parallel layout. They need not have the same numeric ordering. Before training, log host, device, global rank, local rank, and subgroup membership once per process; compare the resulting map with the placement assumed by the bandwidth model. A rendezvous establishes membership and does not certify that the chosen network interface or GPU-to-NIC path has the intended bandwidth.

For a collective, the contract includes process group, operation order, tensor shape, dtype, and reduction operation. If rank 0 skips an operation after finding a local NaN while rank 1 enters it, a timeout is an expected result, not evidence of an unreliable interconnect. Establish a coordinated decision at a point all ranks reach. When autograd hooks launch reductions during backward, a post-backward check cannot prevent the already-launched communication; it can still prevent an optimizer update. To identify the first non-finite local tensor, instrument before that tensor enters the collective, or replay a reduced case with overlap disabled. Conditional diagnostics must themselves follow a consistent collective order.

Failures can also be outside the GPU path: one process exits on a data exception, another waits for a file, and the others appear hung inside NCCL. Read every rank's first exception, not just the final timeout on rank 0. Test a collective-only job at the failing message sizes, then add the model, accumulation, and loader in stages. This narrows the hypothesis without changing several suspected causes at once.

### A checkpoint is a transaction over training state

A checkpoint taken after an optimizer step must contain a mutually consistent parameter version, optimizer moments, scheduler position, precision/scaler state where applicable, and data progress. Random-number state and sampler state are needed to replay randomness; determinism additionally depends on kernels and configuration. Saving weights at step $k$ with moments from step $k-1$ creates a state that never existed, even if every tensor loads successfully.

For a sharded save, each rank writes its owned shards and metadata to a new checkpoint identifier. A manifest becomes recoverable only when all required writes are complete and validated. Readers ignore partial versions. On a filesystem this can use a final atomic manifest rename; object stores require their own completion protocol rather than an assumed filesystem rename. Record shapes, logical parameter names, sharding metadata, step, and integrity information. Loading with a new world size must reshard optimizer states as well as parameters. A small round-trip test should compare one further update after restore with the uninterrupted reference.

Asynchronous saving requires an immutable snapshot: a background writer holding views of tensors that the next optimizer step modifies can produce a mixture of versions. Copying to host consumes time, memory, and interconnect bandwidth, while background storage traffic can contend with training data. A completed host copy is not durable recovery until its write finishes. Never delete the last durable checkpoint merely because a new asynchronous save was launched. Also account for any validation or external data source that advances outside the checkpointed transaction.

### Deriving the recovery budget and its limits

For independent components with exponential failure times, rates add: if $N$ workers each have mean failure time $M_w$, the job's mean time to any failure is $M_w/N$. Shared power, storage, and fabric failures violate independence, so an observed job-level failure rate is preferable to multiplying a device reliability claim. Assuming a useful-compute interval $\tau$, a blocking save cost $C$, a job failure interval $M$, and restart time $R$, the small-waste approximation is

```math
w(\tau)\approx\frac C\tau+\frac{\tau/2+R}{M}.
```

The optimum remains $\sqrt{2CM}$ because a constant restart term does not depend on $\tau$. For $C=60$ s, $M=10{,}800$ s, and $R=300$ s, the optimum is 1,138 s, or 19.0 minutes. Saving and lost work contribute 10.54% waste, and restart adds 2.78%, for 13.32% in this first-order model. Predicting elapsed time as useful time divided by $1-w$ is also an approximation; failures during recovery, checkpoint duration, or nonstationary hazards need a renewal model or event simulation. A formally optimized interval longer than the tolerable data-loss window is not operationally acceptable.

This calculation identifies which intervention helps. Halving blocking save time reduces the optimized save/lost-work contribution by $\sqrt2$, while reducing restart time affects its separate term. Faster storage, less frequent saves, spare capacity, and faster job reformation solve different pieces of the budget. Measure each before deciding to change the checkpoint interval.

### Reconstruct a failure after resuming

A 512-GPU run saved step 19,900. The next checkpoint is written asynchronously, and the job dies while writing step 20,000. The last visible metric was a NaN after the model's learning rate changed. A dashboard plots a new loss spike after restart, although every file loaded. Which checkpoint would you load, and how would you tell whether the optimizer, sample stream or precision caused the failure?

Start from the last checkpoint whose commit marker establishes that every required shard was written and validated. Suppose that is step 19,900. Restore the optimizer and scheduler, establish whether this snapshot is before or after optimizer step 19,900, then record the next batch IDs, valid-token count and learning rate. Compare those values with the interrupted run. Identical weights at load time establish only the starting prediction. A changed optimizer moment or learning rate can change the next update, and the loader can silently start on a different batch.

For a reproducible spike, run a small two-by-two comparison. Use the same suspect batch at the failing state and at an earlier healthy state. At each state also run a nearby control batch. If the suspect batch fails at both states while the controls work, inspect its tokens, labels and masks. If both batches fail only at the later state, inspect the model and optimizer history first. Failure only for the suspect batch at the late state suggests an interaction. Replaying the same recorded inputs at a higher arithmetic precision can further localize overflow. If every local tensor is finite but a reduction's output is not, inspect the collective's dtype and scaling. For example, two finite FP16 values of 40,000 can exceed the largest finite FP16 value when summed before division, even though their mean is still 40,000.

The lab below stages a small checkpoint in a temporary directory, publishes it after writing, and leaves a second partial file unpublished. It checks losses and updates after restoration against an uninterrupted sequence, then changes one part of the restored state at a time. This tests deterministic replay and visibility of the completed snapshot in the example. It does not exercise power-loss durability, storage replication, or resharding across GPU counts. [PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/2.8/distributed.checkpoint.html).


### Laboratory: objective, critical path, scaling, and restore

```python
import numpy as np
import torch

torch.manual_seed(43)
xtrain = torch.randn(18, 4, dtype=torch.float64)
ytrain = torch.randn(18, dtype=torch.float64)
wtrain = torch.randn(4, dtype=torch.float64, requires_grad=True)
chunks = (slice(0, 2), slice(2, 7), slice(7, 18))
lossall = ((xtrain @ wtrain - ytrain) ** 2).mean()
gall, = torch.autograd.grad(lossall, wtrain)
sums = [((xtrain[s] @ wtrain - ytrain[s]) ** 2).sum() for s in chunks]
grads = [torch.autograd.grad(3 * loss / 18, wtrain, retain_graph=True)[0] for loss in sums]
correct = sum(grads) / 3
naive = sum(torch.autograd.grad(loss / (s.stop-s.start), wtrain)[0]
            for loss, s in zip(sums, chunks)) / 3
assert torch.allclose(correct, gall, atol=1e-12)
assert not torch.allclose(naive, gall)
print('Unequal-token DDP normalization agrees; mean-of-means gradient error:', (naive-gall).norm().item())
for launch in (20, 70):
    original = max(80, launch + 30)
    improved = max(80, launch + 10)
    print(f'Collective launch at {launch} ms: step {original} -> {improved} ms')
print('Amdahl ceiling:', 1 / (0.3 + 0.7/2))
for workers in (8, 64):
    stepsecs = 1/workers + 0.02
    efficiency = 1.02 / stepsecs / workers
    print(f'{workers} workers: step {stepsecs:.4f} s, strong-scaling efficiency {efficiency:.3%}')
Csave, Mjob, Rrestart = 60., 10800., 300.
interval = np.sqrt(2 * Csave * Mjob)
waste = Csave/interval + (interval/2 + Rrestart)/Mjob
assert waste < Csave/(interval/2) + (interval/4 + Rrestart)/Mjob
assert waste < Csave/(interval*2) + (interval + Rrestart)/Mjob
print(f'Checkpoint optimum {interval:.1f} s; save/lost work {np.sqrt(2*Csave/Mjob):.3%}; with restart {waste:.3%}')

# Checkpoint replay with a sampler cursor and random augmentation.
from pathlib import Path
from tempfile import TemporaryDirectory

order43 = torch.randperm(len(xtrain), generator=torch.Generator().manual_seed(7))

def make_run():
    model = torch.nn.Linear(4, 1).double()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    schedule = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
    rng = torch.Generator().manual_seed(43)
    return model, optimizer, schedule, rng

def take_step(run, cursor):
    model, optimizer, schedule, rng = run
    indices = order43[cursor:cursor + 3]
    inputs = xtrain[indices]
    noise = torch.randn(inputs.shape, dtype=inputs.dtype, generator=rng)
    optimizer.zero_grad()
    prediction = model(inputs + 0.1 * noise).squeeze(1)
    loss = (prediction - ytrain[indices]).square().mean()
    loss.backward()
    optimizer.step()
    schedule.step()
    return cursor + len(indices), loss.detach()

def restore_run(path):
    saved = torch.load(path, weights_only=True)
    model, optimizer, schedule, rng = run = make_run()
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    schedule.load_state_dict(saved["schedule"])
    rng.set_state(saved["rng"])
    return run, saved["cursor"]

original = make_run()
cursor = 0
for _ in range(3):
    cursor, _ = take_step(original, cursor)

with TemporaryDirectory() as directory:
    published = Path(directory) / "step-3.pt"
    pending = Path(directory) / "pending.pt"
    model, optimizer, schedule, rng = original
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(), "rng": rng.get_state(),
                "cursor": cursor}, pending)
    pending.replace(published)
    # A subsequent save stops before it can publish its snapshot.
    pending.write_bytes(b"partial write")
    replay, replay_cursor = restore_run(published)
    wrong_rng, wrong_cursor = restore_run(published)
    wrong_rng[3].manual_seed(43)
    weights_model = torch.nn.Linear(4, 1).double()
    weights_model.load_state_dict(replay[0].state_dict())
    weights_opt = torch.optim.AdamW(weights_model.parameters(),
                                    lr=optimizer.param_groups[0]["lr"])
    weights_schedule = torch.optim.lr_scheduler.ExponentialLR(weights_opt, gamma=0.9)
    weights_rng = torch.Generator().set_state(replay[3].get_state())
    weights_only = (weights_model, weights_opt, weights_schedule, weights_rng)

    for _ in range(2):
        cursor, uninterrupted_loss = take_step(original, cursor)
        replay_cursor, resumed_loss = take_step(replay, replay_cursor)
        assert replay_cursor == cursor
        torch.testing.assert_close(resumed_loss, uninterrupted_loss, rtol=0, atol=0)
        for actual, expected in zip(replay[0].parameters(), original[0].parameters()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual, expected in zip(replay[0].parameters(), original[0].parameters()):
            resumed_state = replay[1].state[actual]
            uninterrupted_state = original[1].state[expected]
            assert resumed_state.keys() == uninterrupted_state.keys()
            for key, value in resumed_state.items():
                torch.testing.assert_close(value, uninterrupted_state[key], rtol=0, atol=0)
        assert torch.equal(replay[3].get_state(), original[3].get_state())
        assert replay[2].get_last_lr() == original[2].get_last_lr()

    _, wrong_rng_loss = take_step(wrong_rng, wrong_cursor)
    _, weights_only_loss = take_step(weights_only, wrong_cursor)
    assert not torch.equal(wrong_rng_loss, weights_only_loss)
    weights_cursor, _ = take_step(weights_only, wrong_cursor + 3)
    assert weights_cursor == cursor
    assert any(not torch.equal(a, b) for a, b in
               zip(weights_model.parameters(), original[0].parameters()))
    wrong_order, _ = restore_run(published)
    _, first_wrong_batch_loss = take_step(wrong_order, 0)
    full_state, correct_cursor = restore_run(published)
    _, first_right_batch_loss = take_step(full_state, correct_cursor)
    assert not torch.equal(first_wrong_batch_loss, first_right_batch_loss)
print("Published checkpoint replays losses, parameters and schedule; partial save is ignored.")
```

## Theory in depth: why runs become unstable, how often they fail, and how to tell

The earlier sections list causes and remedies. An expert is expected to go further: to predict how large an update a bad batch can cause, why a lower $\beta_2$ or gradient clipping helps, why some spikes recover and others leave lasting damage, how much time failures will cost at a given scale, and how to detect a problem without drowning in false alarms. This section derives those quantities and tests each with a laboratory.

### Adam's response to a gradient jump

Consider one coordinate of Adam with bias corrections ignored (they are close to one after the first few thousand steps) and $\epsilon=0$. Suppose the coordinate has seen a constant small gradient $s$ for a long time, so that its first moment is $m=s$ and its second moment is $v=s^2$, and its normalized update $u=m/\sqrt v$ equals one. A single batch then produces gradient $G=rs$ with jump ratio $r>0$. The next moments are $m'=\beta_1s+(1-\beta_1)rs$ and $v'=\beta_2s^2+(1-\beta_2)r^2s^2$, so the update is

```math
u(r)=\frac{\beta_1+(1-\beta_1)r}{\sqrt{\beta_2+(1-\beta_2)r^2}}.
```

Two facts follow. As $r\to\infty$, $u\to(1-\beta_1)/\sqrt{1-\beta_2}$, which is $3.16$ for $\beta_1=0.9$, $\beta_2=0.999$ and $0.447$ for $\beta_2=0.95$. The update after an arbitrarily large jump is bounded and does not depend on $G$: Adam is invariant to the scale of a single outlier. Second, the bound over all $r$ follows from the Cauchy–Schwarz inequality applied to the vectors $(\beta_1/\sqrt{\beta_2},\ (1-\beta_1)/\sqrt{1-\beta_2})$ and $(\sqrt{\beta_2},\ \sqrt{1-\beta_2}\thinspace r)$:

```math
u(r)\le\sqrt{\frac{\beta_1^2}{\beta_2}+\frac{(1-\beta_1)^2}{1-\beta_2}},
```

with equality at $r^\star=(1-\beta_1)\beta_2/(\beta_1(1-\beta_2))$, which is 111 for the default constants, where the bound is 3.288. A moderate jump can therefore move a coordinate slightly further than an infinite one.

What happens next depends on the gradients that follow. If they return to zero, both moments decay geometrically, $m_k=\beta_1^km'$ and $v_k=\beta_2^kv'$, so $u_k=u(r)(\beta_1/\sqrt{\beta_2})^k$. The total displacement caused by the jump, in units of the learning rate, is

```math
D=\frac{u(r)}{1-\beta_1/\sqrt{\beta_2}},
```

which for large $r$ is about 32 for $\beta_2=0.999$ but only about 5.8 for $\beta_2=0.95$, because $\beta_1/\sqrt{\beta_2}$ is $0.9005$ in the first case and $0.923$ in the second, while the initial update differs by a factor of seven. If instead the small gradient $s$ resumes, the first moment recovers within $1/(1-\beta_1)$ steps but the inflated second moment keeps the update at $u_k\approx s/\sqrt{\beta_2^k(1-\beta_2)r^2s^2+s^2}$. The coordinate is effectively frozen until $\beta_2^k(1-\beta_2)r^2=1$, that is for

```math
k_{\mathrm{silent}}=\frac{\ln\big((1-\beta_2)r^2\big)}{\ln(1/\beta_2)}
```

steps, which for $r=1{,}000$ is 6,904 steps at $\beta_2=0.999$ and 211 steps at $\beta_2=0.95$. A single outlier batch therefore does two kinds of harm: it pushes each affected coordinate by up to about 32 learning-rate units in the direction of the bad gradient, and it then silences those coordinates for thousands of steps, so the damage cannot be undone by ordinary training. Both effects shrink sharply with $\beta_2$, which is the mechanism behind the common practice of using $\beta_2=0.95$ for large Transformers (Chapter 5 gives the general role of $\beta_2$).

Clipping the global gradient norm interacts with this argument through $r$ alone. If every gradient in a coordinate's history is multiplied by the same positive constant, Adam's first moment scales by that constant and its second moment by its square. They cancel in the update when the stabilizing epsilon is negligible. Clipping a single outlier changes its size relative to the preceding gradients, so this cancellation does not remove its effect. If the clipping threshold sits a few times above the typical gradient norm, an outlier batch is reduced to a jump ratio of the same order, where $u(r)$ is about 1.8 (at $r=10$) and $(1-\beta_2)r^2<1$, so there is no silencing at all. A threshold far above the typical norm does nothing. The $\epsilon$ term caps the update at $|m|/\epsilon$ and therefore matters only for coordinates whose $\sqrt v$ is comparable to $\epsilon$; a large $\epsilon$ damps outliers on quiet coordinates but also slows their learning, which is why the OLMo 2 team reports *lowering* $\epsilon$ from $10^{-5}$ to $10^{-8}$ with faster loss improvement (OLMo 2 report, Section 3.4.1, checked in the HTML version).

### The stability threshold of a preconditioned step

Spikes are not only caused by bad data. Freeze Adam's preconditioner $P=\mathrm{diag}(\sqrt{\hat v}+\epsilon)$ and consider a quadratic loss with Hessian $H$ near the current point. Along an eigenvector of the preconditioned Hessian $P^{-1}H$ with eigenvalue $\lambda$, Adam's step with exponential-average momentum is

```math
m_{t+1}=\beta_1m_t+(1-\beta_1)\lambda x_t,\qquad x_{t+1}=x_t-\eta m_{t+1}.
```

Substituting $m_{t+1}=(x_t-x_{t+1})/\eta$ eliminates the momentum and gives the second-order recurrence $x_{t+1}=(1+\beta_1-a)x_t-\beta_1x_{t-1}$ with $a=\eta(1-\beta_1)\lambda$. Its characteristic polynomial $z^2-(1+\beta_1-a)z+\beta_1$ has both roots inside the unit circle exactly when $0< a<2(1+\beta_1)$ (the Jury conditions for a quadratic with constant term $\beta_1<1$). Hence the step is stable if and only if

```math
\eta\thinspace\lambda_{\max}(P^{-1}H)< \frac{2(1+\beta_1)}{1-\beta_1},
```

which is $38/\eta$ for $\beta_1=0.9$. Cohen et al. (2022, checked at the abstract) observed that in full-batch and large-batch training the largest eigenvalue of the preconditioned Hessian rises to this value and hovers there, the "adaptive edge of stability", and that, unlike plain gradient descent, Adam can keep moving into sharper regions by enlarging $v$ to compensate.

This gives a mechanism for spikes that recover on their own. If the preconditioned sharpness crosses the threshold, because the curvature grows or because $\sqrt{\hat v}$ shrinks on coordinates that have been quiet, the iterate starts to oscillate with growing amplitude along the unstable direction and the loss rises. The resulting large gradients enter $v$ with weight $1-\beta_2$, which raises $P$ and lowers the preconditioned sharpness until the step is stable again. The loss falls back, and a spike is the visible trace of the preconditioner catching up with the curvature. The adaptation takes on the order of $1/(1-\beta_2)$ steps, so a smaller $\beta_2$ shortens and shrinks such spikes as well. Molybog et al. (2023, abstract) describe a related state in runs of 7B to 546B parameters, in which Adam's update has a large norm and is nearly uncorrelated with the descent direction, which they attribute to the time-correlation of gradient statistics in large-batch training. Takase et al. (2023, abstract) derive, from bounds on the spectral norms of sub-layer Jacobians, that stable pretraining needs small sub-layers and a large shortcut, which motivates small initialization of residual branches and embedding scaling. Growth of attention and output logits, and the devices that bound them (QK-norm, logit soft-capping, z-loss), are derived in Chapter 18.

The 2024–2025 large-run reports agree with these mechanisms without proving them. OLMo 2 attributes many of its gradient-norm and loss spikes to documents with long repeated n-grams and filters them, adopts QK-norm, reordered norms and z-loss, and removes weight decay from embeddings (Section 3, checked in the HTML version). DeepSeek-V3 reports that its full training run had no irrecoverable loss spikes and no rollbacks, and Kimi K2 reports zero loss spikes over 15.5 trillion tokens with the MuonClip optimizer, whose QK-clip rescales query and key projections when attention logits exceed a threshold (both from the abstracts). These are reports from single runs; they show the recipes are sufficient in those runs, not that each ingredient is necessary.

### Laboratory: one corrupted batch, four responses

The laboratory checks the jump formula, the displacement and the silencing time on a single coordinate, measures the stability threshold by bisection, and then trains a 64-dimensional linear regression with Adam (learning rate $3\times10^{-3}$, batches of 256) in which batch 800 has its features multiplied by 30 while its targets are left unchanged. It compares the held-out loss for $\beta_2=0.999$, $\beta_2=0.95$, clipping at norm 1.0, and skipping the batch when the robust z-score of its log gradient norm exceeds 6.

```python
# Instability mechanisms: Adam's response to a gradient jump, the preconditioned
# stability threshold, and a spike produced by one corrupted batch.
import numpy as np

def s43_adam_trace(grads, beta1, beta2, eps=0.0):
    m = v = 0.0; out = []
    for g in grads:
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        out.append(m / (np.sqrt(v) + eps))
    return np.array(out)

for s43_b2 in (0.999, 0.95):
    s43_r = 1e3                                             # jump ratio G/s after a long quiet period
    s43_quiet = np.full(20000, 1.0 / s43_r)
    s43_u = s43_adam_trace(np.concatenate([s43_quiet, [1.0], np.zeros(400)]), 0.9, s43_b2)
    s43_first = (0.9 + 0.1 * s43_r) / np.sqrt(s43_b2 + (1 - s43_b2) * s43_r ** 2)
    s43_bound = 0.1 / np.sqrt(1 - s43_b2); s43_ratio = 0.9 / np.sqrt(s43_b2)
    s43_disp = s43_u[20000:].sum()
    s43_pred = s43_first * (1 + s43_ratio / (1 - s43_ratio))   # first update, then geometric decay
    assert abs(s43_u[19999] - 1) < 1e-6 and abs(s43_u[20000] - s43_first) < 1e-6
    assert abs(s43_disp - s43_pred) / s43_pred < 0.01
    # With the quiet gradient resuming, the coordinate is silenced until beta2^k (1-beta2) r^2 = 1.
    s43_ub = s43_adam_trace(np.concatenate([s43_quiet, [1.0], np.full(20000, 1.0 / s43_r)]), 0.9, s43_b2)
    s43_tail = s43_ub[20001:]; s43_low = int(np.argmax(s43_tail < 0.5))      # skip the momentum transient
    s43_rec = s43_low + int(np.argmax(s43_tail[s43_low:] > 1 / np.sqrt(2))) + 1
    s43_recpred = np.log((1 - s43_b2) * s43_r ** 2) / np.log(1 / s43_b2)
    assert abs(s43_rec - s43_recpred) / s43_recpred < 0.02
    print(f"beta2={s43_b2}: update at jump {s43_u[20000]:.3f} (limit {s43_bound:.3f}); displacement from the jump "
          f"{s43_disp:.2f} steps (predicted {s43_pred:.2f}); silenced for {s43_rec} steps (predicted {s43_recpred:.0f})")
s43_rgrid = np.logspace(0, 5, 20001)
s43_first_r = (0.9 + 0.1 * s43_rgrid) / np.sqrt(0.999 + 0.001 * s43_rgrid ** 2)
s43_cs = np.sqrt(0.9 ** 2 / 0.999 + 0.1 ** 2 / 0.001)          # Cauchy-Schwarz bound
assert s43_first_r.max() <= s43_cs + 1e-12 and abs(s43_first_r.max() - s43_cs) < 1e-6
print(f"first update over jump ratios 1..1e5: max {s43_first_r.max():.4f} at r={s43_rgrid[s43_first_r.argmax()]:.0f}; "
      f"bound sqrt(b1^2/b2+(1-b1)^2/(1-b2)) = {s43_cs:.4f}; at r=10: {s43_first_r[np.searchsorted(s43_rgrid, 10)]:.3f}")

# Stability threshold of an EMA-momentum step on a quadratic with frozen preconditioner.
def s43_diverges(a, beta, steps=4000):
    x = 1.0; mom = 0.0
    for _ in range(steps):
        mom = beta * mom + (1 - beta) * a * x                 # a = eta * (preconditioned curvature)
        x = x - mom
        if abs(x) > 1e6: return True
    return False
s43_lo, s43_hi = 1.0, 100.0
for _ in range(50):
    s43_mid = 0.5 * (s43_lo + s43_hi)
    s43_lo, s43_hi = (s43_lo, s43_mid) if s43_diverges(s43_mid, 0.9) else (s43_mid, s43_hi)
print(f"critical eta*lambda for beta1=0.9: measured {s43_lo:.3f}, theory 2(1+beta)/(1-beta) = {2 * 1.9 / 0.1:.3f}")
assert abs(s43_lo - 38) < 0.05

# A loss spike from one corrupted batch: linear regression trained with Adam.
s43_rng = np.random.default_rng(4301)
s43_d, s43_n = 64, 256
s43_wtrue = s43_rng.normal(size=s43_d) / np.sqrt(s43_d)
s43_xval = s43_rng.normal(size=(4096, s43_d)); s43_yval = s43_xval @ s43_wtrue + 0.1 * s43_rng.normal(size=4096)
s43_batches = [s43_rng.normal(size=(s43_n, s43_d)) for _ in range(1600)]
s43_noise = [0.1 * s43_rng.normal(size=s43_n) for _ in range(1600)]
s43_bad = 800
def s43_run(beta2, clip=None, skip=False, eps=1e-8, lr=3e-3):
    w = np.zeros(s43_d); m = np.zeros(s43_d); v = np.zeros(s43_d); losses = []; gnorms = []; allnorms = []
    for t in range(1600):
        x = s43_batches[t]; y = x @ s43_wtrue + s43_noise[t]
        if t == s43_bad:
            x = x * 30.0                                      # corrupted batch: features scaled, targets not
        g = 2 * x.T @ (x @ w - y) / s43_n
        gn = np.linalg.norm(g); allnorms.append(gn)
        if skip and len(gnorms) > 50:                         # robust z-score of log gradient norm
            hist = np.log(gnorms[-200:]); med = np.median(hist); mad = 1.4826 * np.median(np.abs(hist - med))
            if (np.log(gn) - med) / mad > 6:
                losses.append(np.mean((s43_xval @ w - s43_yval) ** 2)); continue
        gnorms.append(gn)
        if clip is not None and gn > clip: g = g * clip / gn
        m = 0.9 * m + 0.1 * g; v = beta2 * v + (1 - beta2) * g * g
        mh = m / (1 - 0.9 ** (t + 1)); vh = v / (1 - beta2 ** (t + 1))
        w = w - lr * mh / (np.sqrt(vh) + eps)
        losses.append(np.mean((s43_xval @ w - s43_yval) ** 2))
    s43_run.norms = allnorms
    return np.array(losses)
s43_results = {}
for s43_name, s43_kw in (("beta2=0.999", dict(beta2=0.999)), ("beta2=0.95", dict(beta2=0.95)),
                         ("beta2=0.999 + clip 1.0", dict(beta2=0.999, clip=1.0)),
                         ("beta2=0.999 + skip", dict(beta2=0.999, skip=True))):
    s43_l = s43_run(**s43_kw)
    s43_base = s43_l[s43_bad - 1]
    s43_results[s43_name] = (s43_base, s43_l[s43_bad:s43_bad + 300].max(), s43_l[-1])
    print(f"{s43_name:24s}: val loss before {s43_base:.4f}, peak after bad batch {s43_results[s43_name][1]:.4f}, final {s43_l[-1]:.4f}")
s43_run(0.999)
print(f"gradient norm: median over the 100 steps before the bad batch {np.median(s43_run.norms[700:800]):.3f}, "
      f"bad batch {s43_run.norms[s43_bad]:.1f}")
assert s43_results["beta2=0.999"][1] > 10 * s43_results["beta2=0.999 + skip"][1]
assert s43_results["beta2=0.999"][2] > 5 * s43_results["beta2=0.95"][2]
```

**Measured results.** On the single coordinate with $r=1{,}000$, the update at the jump was 3.189 for $\beta_2=0.999$ (asymptotic limit 3.162) and 0.451 for $\beta_2=0.95$ (limit 0.447); the total displacement was 32.04 and 5.89 learning-rate units, equal to the geometric-series prediction; and the coordinate stayed silenced for 6,905 and 211 steps against predictions of 6,904 and 211. Over jump ratios from 1 to $10^5$, the largest first update was 3.2880 at $r=111$, equal to the Cauchy–Schwarz bound. Bisection placed the stability limit of the momentum step at $\eta\lambda=38.003$, against 38. In the regression, the median gradient norm over the 100 steps before the corrupted batch was 0.108 and the corrupted batch's norm was 1,911.6. With $\beta_2=0.999$ the held-out loss rose from 0.0101 to a peak of 0.3031 and was still 0.0769 at the end of training, 800 steps later: the silencing mechanism prevented recovery. With $\beta_2=0.95$ the peak was 0.0287 and the final loss 0.0106. Clipping at norm 1.0, about nine times the typical norm, limited the peak to 0.0123 with final loss 0.0105, and skipping the flagged batch kept the loss at 0.0104. One synthetic model and one kind of corruption do not establish the ranking of these remedies in large Transformers, where clipping thresholds, layer-wise statistics and the frequency of bad batches differ; they do show each mechanism the derivation predicts.

### Detecting anomalies at a stated false-alarm rate

A detector compares each new value of a monitored signal (log-loss, log gradient norm, maximum attention logit) with its recent history and raises an alarm when the standardized deviation exceeds a threshold $k$. With a trailing window, the centre and scale can be estimated by the mean and standard deviation, or robustly by the median and the median absolute deviation scaled by 1.4826 (which equals the standard deviation for Gaussian data). The robust pair has a 50% breakdown point: a spike inside the window shifts the mean and inflates the standard deviation, which can hide the next spike, whereas the median and MAD barely move.

The false-alarm rate is the tail probability of the standardized noise at $k$, multiplied by the number of steps. Under Gaussian noise, $P(Z>6)=9.9\times10^{-10}$ per step, so a run of $10^5$ steps would see $10^{-4}$ false alarms. Training-loss noise is not Gaussian: it is heavy-tailed because batch difficulty varies. For a Student-$`t`$ distribution with five degrees of freedom scaled to unit variance, the probability of exceeding six standard deviations is $2.9\times10^{-4}$, five orders of magnitude larger. The threshold must therefore be calibrated on the empirical tail of the run's own standardized residuals, for example by choosing $k$ so that the historical exceedance rate times the run length is below one, rather than taken from a Gaussian table. With several signals, the sum of their individual exceedance probabilities bounds the probability that any one alarms on a step. An alert on a finite outlier can record batch IDs and keep running while the cause is investigated. A confirmed nonfinite update needs a coordinated step policy across ranks.

### Failures as a renewal process

Young's formula comes from a first-order expansion. When failures are frequent relative to the checkpoint interval, the exact expected time matters. Let failures arrive as a Poisson process with mean time between failures $M$, let each segment consist of $\tau$ seconds of useful work followed by a blocking checkpoint of $C$ seconds, and let each failure cost a restart of $R$ seconds before work resumes from the last checkpoint. Failures can strike during work, during the checkpoint and during the restart. Write $W=\tau+C$ and let $X\sim\mathrm{Exp}(M)$ be the time to the next failure. A restart succeeds only if no failure arrives within $R$; by the memoryless property, the expected time to complete a restart is $E_R=\mathbb E[\min(X,R)]/P(X\ge R)=M(e^{R/M}-1)$. An attempt at the segment takes $\min(X,W)$ and fails with probability $1-e^{-W/M}$, after which a restart and a fresh attempt follow, so the expected segment time $E$ satisfies

```math
E=M\big(1-e^{-W/M}\big)+\big(1-e^{-W/M}\big)\big(E_R+E\big),
```

whose solution is

```math
E(\tau)=M\thinspace e^{R/M}\big(e^{(\tau+C)/M}-1\big).
```

To recover the simple waste estimate, start with $e^u-1=u+u^2/2+\cdots$ for $u=(\tau+C)/M$ and $e^{R/M}=1+R/M+\cdots$. If $C$ is small relative to $\tau$ and both $\tau$ and $R$ are small relative to $M$, then $E(\tau)/\tau$ is approximately $1+C/\tau+\tau/(2M)+R/M$. The leading terms give Young's optimum. The exact useful-work fraction in this model is $\tau/E(\tau)$.

For the exact optimum, differentiate $E(\tau)/\tau$. Its derivative has the sign of $\tau E'(\tau)-E(\tau)$. Substitute the expression above and cancel the positive restart factor $e^{R/M}$. Writing $x=\tau/M$ and $c=C/M$, the zero-derivative condition becomes

```math
(1-x)e^{x+c}=1.
```

For $c>0$, the left-hand side starts above 1 at $x=0$, drops strictly for $x>0$ (its derivative is $-xe^{x+c}$), and reaches zero at $x=1$. The root is unique and minimizes elapsed time per second of useful work. Write the condition as $c=-\log(1-x)-x$. Its expansion begins $c=x^2/2+x^3/3+x^4/4+\cdots$. Keeping the quadratic gives $\tau\approx\sqrt{2CM}$. Write $a=\sqrt{2c}$ and substitute $x=a+u a^2+v a^3$. The term $x^2/2$ contributes $a^2/2+u a^3+(v+u^2/2)a^4$. The cubic adds $a^3/3+u a^4$, and the quartic adds $a^4/4$. The left side is $c=a^2/2$, so $u+1/3=0$ and $v+u^2/2+u+1/4=0$. Hence $u=-1/3$ and $v=1/36$. This yields Daly's higher-order approximation

```math
\tau^\star\approx M\left(a-\frac{a^2}{3}+\frac{a^3}{36}\right),
\qquad a=\sqrt{2C/M}.
```

The model's constant restart factor changes lost time without moving its optimum. A different failure rate during recovery or a checkpoint policy that changes the cost of restart needs its own model. [Daly, 2006, §4 and Eq. 37](https://doi.org/10.1016/j.future.2004.11.016).

The model also predicts how waste grows with the size of the job. If GPUs fail independently with per-device mean time between failures $M_1$, a job on $N$ devices has $M=M_1/N$. Llama 3 reports 419 unexpected interruptions in 54 days on 16,384 GPUs (checked in the HTML version), which corresponds to $M_1\approx50{,}700$ GPU-hours if every interruption is charged to a device. At the first-order optimum, the waste is $\sqrt{2CN/M_1}+RN/M_1$: the checkpoint-and-lost-work term grows like $\sqrt N$ and the restart term linearly in $N$. Doubling a cluster at fixed checkpoint and restart costs therefore increases the fraction of lost time by between $\sqrt2$ and 2, and at some size the useful fraction collapses. The only remedies are to reduce $C$ (asynchronous or in-memory snapshots), to reduce $R$ (hot spares, persistent processes, fast collective re-initialization), or to make failures local (redundancy that lets the job continue on survivors, as in Oobleck and ReCycle). The per-device rate is an extrapolation: correlated failures (a switch, a power domain, shared storage) violate independence, and Kokolis et al. fit their own failure model to eleven months of data from two clusters rather than assuming it.

**Two-level checkpointing.** Suppose a cheap level-1 checkpoint (a copy to host memory replicated on a peer node, cost $C_1$) survives a fraction $p$ of failures, such as the loss of one node, and an expensive level-2 checkpoint to persistent storage (cost $C_2$) survives all of them. To first order, a failure recoverable at level 1 loses half a level-1 interval on average and the others lose half a level-2 interval, so

```math
w(\tau_1,\tau_2)\approx\frac{C_1}{\tau_1}+\frac{C_2}{\tau_2}+\frac{p\thinspace\tau_1}{2M}+\frac{(1-p)\tau_2}{2M},
```

which separates into two Young problems with optima $\tau_1^\star=\sqrt{2C_1M/p}$ and $\tau_2^\star=\sqrt{2C_2M/(1-p)}$ and total waste $\sqrt{2C_1p/M}+\sqrt{2C_2(1-p)/M}$. When $C_1\ll C_2$ and $p$ is close to one, the persistent level is used rarely and the waste approaches that of the cheap level. The model ignores the interaction of the two schedules (the level-2 save happens at a level-1 boundary) and the cost of copying the snapshot off the critical path, which the simulation includes only partly.

**Hot spares.** Failed nodes are repaired over hours or days. If nodes fail as a Poisson process with total rate $N_{\mathrm{nodes}}/M_{\mathrm{node}}$ and each repair takes a random time with mean $D$, the number of nodes in repair at a random time is Poisson with mean $N_{\mathrm{nodes}}D/M_{\mathrm{node}}$, whatever the repair-time distribution: this is the insensitivity property of the M/G/$`\infty`$ queue. A pool of $s$ spares keeps the job at full size with probability $P(\mathrm{Poisson}\le s)$, so the spare count is a quantile of a Poisson distribution, not the mean plus a guess.

### Silent data corruption

Silent data corruption is an error that no hardware check reports: a defective arithmetic unit that returns a wrong result for particular instructions or operands, or a memory error that escapes error-correcting codes. Dixit et al. (2021, abstract) report hundreds of affected CPUs found by running test scenarios across hundreds of thousands of machines and conclude that the problem is systemic across hardware generations; Llama 3 lists 6 of its 419 unexpected interruptions (1.4%) as silent data corruption, which counts only the cases that were detected and caused an interruption.

The effect of a corrupted value depends on which bit is wrong. In IEEE single precision, flipping a low mantissa bit changes a value by a relative amount near $2^{-20}$, which is invisible in the loss; flipping the top exponent bit turns a weight of order $10^{-2}$ into one of order $10^{36}$, which produces infinities at once. Loss and gradient monitoring catch the second kind and miss the first. The first kind matters because it is not bounded to one step: a wrong parameter on one data-parallel replica makes that replica's gradients slightly different, and if the reduction is deterministic the replicas no longer hold identical parameters. That gives a cheap, exact detector. In synchronous data parallelism with deterministic collectives, all replicas must hold bitwise-identical parameters after every optimizer step, so a hash of each replica's parameter shard, compared across replicas every $k$ steps, detects any divergence and identifies the odd replica. The check costs one pass over the parameters and one small collective; the detection delay is at most $k$ steps, and a detected corruption costs a rewind to the last checkpoint taken before the first mismatch. For sharded optimizers (ZeRO, FSDP), where replicas do not hold the same shards, the equivalent check compares a deterministic reduction recomputed on different hardware, or replays a step on another node; corruption in the gradient computation itself can only be found by such redundancy.

### Comparing two configurations with autocorrelated step times

A claim that configuration B is faster than A rests on a confidence interval for the ratio of mean step times. Step times are autocorrelated: thermal state, background traffic and data order change slowly, so neighbouring steps are similar. For a stationary series with lag-one correlation $\rho$ in an AR(1) model, the variance of the sample mean of $n$ steps is approximately $\frac{\sigma^2}{n}\frac{1+\rho}{1-\rho}$, so the effective sample size is $n(1-\rho)/(1+\rho)$; at $\rho=0.9$ that is one nineteenth of the nominal count. The textbook interval $\bar x\pm1.96s/\sqrt n$ is then far too narrow. The method of batch means divides the series into $b$ contiguous blocks long enough to be nearly independent and applies a $t$ interval to the block means. Run A and B alternately on the same nodes (or in interleaved blocks), so that slow drifts affect both, and form the interval for the log-ratio of their means. A difference smaller than the run-to-run variation measured by repeating the whole benchmark is not a result.

### Laboratory: detection, renewal model, spares, corruption and intervals

```python
# Anomaly detection, renewal checkpoint model, scaling of waste, two-level checkpoints,
# spare pools, silent-data-corruption checks and confidence intervals for step times.
import numpy as np, hashlib
from scipy import stats, optimize

# 1. Robust spike detection on a log-loss series: false alarms and detection.
s43b_rng = np.random.default_rng(4302)
s43b_T = 100_000
s43b_steps = np.arange(s43b_T)
s43b_trend = 2.0 + 1.5 * np.exp(-s43b_steps / 20_000)
s43b_noise = 0.02 * s43b_rng.standard_t(df=5, size=s43b_T) / np.sqrt(5 / 3)   # heavy-tailed, unit-variance-scaled
s43b_clean = s43b_trend + s43b_noise
s43b_spikes = s43b_rng.choice(np.arange(1000, s43b_T), 40, replace=False)
s43b_dirty = s43b_clean.copy(); s43b_dirty[s43b_spikes] += 0.3                # spikes of 15 noise sd
s43b_burst = 25_000 + 20 * np.arange(6)                                       # a burst of six spikes
s43b_dirty[s43b_burst] += 0.3
def s43b_detect(x, k, robust, window=200):
    alarms = []
    for t in range(window, len(x), 1):
        h = x[t - window:t]
        if robust:
            c = np.median(h); sc = 1.4826 * np.median(np.abs(h - c))
        else:
            c = h.mean(); sc = h.std()
        if (x[t] - c) / sc > k: alarms.append(t)
    return np.array(alarms, int)
s43b_sub = slice(0, 30_000)                                     # keep the loop short
s43b_clean_sub, s43b_dirty_sub = s43b_clean[s43b_sub], s43b_dirty[s43b_sub]
s43b_sp = s43b_spikes[s43b_spikes < 30_000]
for s43b_rob in (True, False):
    fa = s43b_detect(s43b_clean_sub, 6, s43b_rob)
    al = s43b_detect(s43b_dirty_sub, 6, s43b_rob)
    hits = np.isin(s43b_sp, al).mean(); bursthits = np.isin(s43b_burst, al).sum()
    print(f"{'median/MAD' if s43b_rob else 'mean/std  '} k=6: false alarms on clean series {len(fa)} in 29,800 steps; "
          f"detected {hits:.0%} of {len(s43b_sp)} isolated spikes and {bursthits} of {len(s43b_burst)} spikes in a burst")
print(f"Gaussian tail beyond 6 sd per step {stats.norm.sf(6):.1e}; Student-t(5) beyond 6 unit-variance sd {stats.t.sf(6 * np.sqrt(5 / 3), 5):.1e}")

# 2. Exact renewal model: E[segment] = M e^{R/M} (e^{(tau+C)/M} - 1), checked by simulation.
def s43b_expected(tau, C, R, M):
    return M * np.exp(R / M) * np.expm1((tau + C) / M)
def s43b_simulate(tau, C, R, M, segments, rng):
    total = 0.0
    for _ in range(segments):
        while True:
            x = rng.exponential(M)
            if x >= tau + C: total += tau + C; break
            total += x
            while True:                                       # restart, which can itself fail
                y = rng.exponential(M)
                if y >= R: total += R; break
                total += y
    return total / segments
s43b_C, s43b_R, s43b_M = 60.0, 300.0, 3 * 3600.0
s43b_tau = np.sqrt(2 * s43b_C * s43b_M)
s43b_sim = s43b_simulate(s43b_tau, s43b_C, s43b_R, s43b_M, 200_000, np.random.default_rng(4303))
s43b_exact = s43b_expected(s43b_tau, s43b_C, s43b_R, s43b_M)
assert abs(s43b_sim - s43b_exact) / s43b_exact < 0.01
print(f"segment time at Young's tau={s43b_tau:.0f} s: exact {s43b_exact:.1f} s, simulated {s43b_sim:.1f} s")
def s43b_ettr(tau, C, R, M): return tau / s43b_expected(tau, C, R, M)
def s43b_opt(C, R, M):
    res = optimize.minimize_scalar(lambda lt: -s43b_ettr(np.exp(lt), C, R, M), bounds=(np.log(1), np.log(50 * M)), method='bounded')
    return np.exp(res.x), s43b_ettr(np.exp(res.x), C, R, M)
s43b_topt, s43b_eopt = s43b_opt(s43b_C, s43b_R, s43b_M)
s43b_daly = np.sqrt(2 * s43b_C * s43b_M) * (1 + np.sqrt(s43b_C / (2 * s43b_M)) / 3 + (s43b_C / (2 * s43b_M)) / 9) - s43b_C
print(f"optimal interval: exact {s43b_topt:.0f} s, Young {s43b_tau:.0f} s, Daly {s43b_daly:.0f} s; "
      f"useful fraction exact {s43b_eopt:.4f}, at Young {s43b_ettr(s43b_tau, s43b_C, s43b_R, s43b_M):.4f}, first-order {1 - np.sqrt(2 * s43b_C / s43b_M) - s43b_R / s43b_M:.4f}")
assert abs(s43b_daly - s43b_topt) / s43b_topt < 0.01

# 3. Scaling with the number of GPUs: per-GPU MTBF from Llama 3's 419 unexpected interruptions.
s43b_gpu_mtbf = 54 * 24 * 3600 * 16384 / 419
print(f"implied per-GPU MTBF {s43b_gpu_mtbf / 3600:,.0f} h")
for s43b_N in (1024, 16384, 65536, 131072, 262144):
    M = s43b_gpu_mtbf / s43b_N
    row = []
    for C, R in ((60.0, 600.0), (5.0, 60.0)):
        t, e = s43b_opt(C, R, M); row.append(f"C={C:.0f}s R={R:.0f}s: tau* {t / 60:5.1f} min, useful {e:.3f}")
    print(f"N={s43b_N:7d} (job MTBF {M / 60:6.1f} min): " + " | ".join(row))

# 4. Two-level checkpointing: level 1 (in memory, survives a fraction p of failures), level 2 (storage).
s43b_C1, s43b_C2, s43b_p, s43b_M2 = 3.0, 60.0, 0.9, 3600.0
s43b_t1 = np.sqrt(2 * s43b_C1 * s43b_M2 / s43b_p); s43b_t2 = np.sqrt(2 * s43b_C2 * s43b_M2 / (1 - s43b_p))
s43b_w2 = np.sqrt(2 * s43b_C1 * s43b_p / s43b_M2) + np.sqrt(2 * s43b_C2 * (1 - s43b_p) / s43b_M2)
def s43b_two_level(t1, t2, horizon, rng):
    """Simulate: level-1 save every t1 of work, level-2 save every t2 (rounded to a multiple of t1)."""
    k = max(1, int(round(t2 / t1))); work = 0.0; clock = 0.0; last1 = 0.0; last2 = 0.0; nextfail = rng.exponential(s43b_M2)
    while work < horizon:
        seg = t1 + s43b_C1 + (s43b_C2 if (round(work / t1) + 1) % k == 0 else 0.0)
        if clock + seg <= nextfail:
            clock += seg; work += t1; last1 = work
            if round(work / t1) % k == 0: last2 = work
        else:
            clock = nextfail; nextfail = clock + rng.exponential(s43b_M2)
            work = last1 if rng.random() < s43b_p else last2
            last1 = work
    return 1 - horizon / clock
s43b_wsim = s43b_two_level(s43b_t1, s43b_t2, 3e7, np.random.default_rng(4304))
s43b_wone = np.sqrt(2 * s43b_C2 / s43b_M2)
print(f"two-level: tau1 {s43b_t1:.0f} s, tau2 {s43b_t2:.0f} s, predicted waste {s43b_w2:.4f}, simulated {s43b_wsim:.4f}; "
      f"storage-only waste {s43b_wone:.4f}")
assert abs(s43b_wsim - s43b_w2) / s43b_w2 < 0.15

# 5. Hot spares: nodes in repair form an M/G/infinity system, so their number is Poisson.
s43b_nodes, s43b_node_mtbf, s43b_repair = 2048, s43b_gpu_mtbf / 8, 48 * 3600.0
s43b_mean = s43b_nodes * s43b_repair / s43b_node_mtbf
s43b_spares = int(stats.poisson.ppf(0.999, s43b_mean))
s43b_rng5 = np.random.default_rng(4305)
s43b_horizon = 2e8
s43b_fail_times = np.cumsum(s43b_rng5.exponential(s43b_node_mtbf / s43b_nodes, int(s43b_horizon / (s43b_node_mtbf / s43b_nodes) * 1.1)))
s43b_fail_times = s43b_fail_times[s43b_fail_times < s43b_horizon]
s43b_repairs = s43b_rng5.lognormal(np.log(s43b_repair) - 0.5, 1.0, len(s43b_fail_times))   # mean 48 h, not exponential
s43b_probe = np.sort(s43b_rng5.uniform(1e7, s43b_horizon, 20000))
s43b_counts = np.array([np.sum((s43b_fail_times <= u) & (s43b_fail_times + s43b_repairs > u)) for u in s43b_probe])
print(f"spares: mean nodes in repair {s43b_mean:.1f} (simulated {s43b_counts.mean():.1f}, lognormal repairs); "
      f"99.9% Poisson quantile {s43b_spares}; simulated P(in repair > {s43b_spares}) = {(s43b_counts > s43b_spares).mean():.4f}")
assert abs(s43b_counts.mean() - s43b_mean) / s43b_mean < 0.05

# 6. Silent data corruption: a low mantissa bit flip changes nothing visible; a replica hash finds it.
s43b_rng6 = np.random.default_rng(4306)
s43b_w = s43b_rng6.normal(size=4096).astype(np.float32) * 0.02
s43b_x = s43b_rng6.normal(size=(512, 4096)).astype(np.float32)
s43b_y = s43b_x @ s43b_w
def s43b_flip(w, idx, bit):
    w = w.copy(); w.view(np.uint32)[idx] ^= np.uint32(1 << bit); return w
for s43b_bit in (3, 22, 30):
    wc = s43b_flip(s43b_w, 1234, s43b_bit)
    with np.errstate(over='ignore'):
        loss = float(np.mean((s43b_x @ wc - s43b_y) ** 2))
    same_hash = hashlib.sha256(wc.tobytes()).hexdigest() == hashlib.sha256(s43b_w.tobytes()).hexdigest()
    print(f"flip bit {s43b_bit:2d} of one weight ({s43b_w[1234]:+.5f} -> {wc[1234]:+.5g}): loss {loss:.3e}, replica hashes equal: {same_hash}")

# 7. Step times are autocorrelated: an i.i.d. confidence interval undercovers; batch means do not.
s43b_rng7 = np.random.default_rng(4307)
def s43b_ar1(n, rho, rng):
    e = rng.normal(size=n) * np.sqrt(1 - rho ** 2); x = np.empty(n); x[0] = rng.normal()
    for i in range(1, n): x[i] = rho * x[i - 1] + e[i]
    return 1.0 + 0.02 * x
s43b_cover_iid = s43b_cover_bm = 0
for _ in range(1000):
    xs = s43b_ar1(2000, 0.9, s43b_rng7)
    half = 1.96 * xs.std(ddof=1) / np.sqrt(len(xs)); s43b_cover_iid += abs(xs.mean() - 1) < half
    bm = xs.reshape(20, 100).mean(1); halfb = stats.t.ppf(0.975, 19) * bm.std(ddof=1) / np.sqrt(20)
    s43b_cover_bm += abs(xs.mean() - 1) < halfb
print(f"95% CI coverage for mean step time, AR(1) rho=0.9: i.i.d. formula {s43b_cover_iid / 1000:.3f}, "
      f"20 batch means {s43b_cover_bm / 1000:.3f}; variance inflation (1+rho)/(1-rho) = {1.9 / 0.1:.0f}")
```

**Measured results.** *Detection.* On 29,800 steps of a decaying loss with Student-$`t`$ noise and no spikes, the median/MAD detector at $k=6$ raised 16 false alarms and the mean/standard-deviation detector 7, against $3\times10^{-5}$ expected under a Gaussian model: the heavy tail, not the estimator, dominates the false-alarm rate, and the MAD-based scale is smaller than the standard deviation for this distribution, so it alarms more often. Both detected all 14 isolated spikes of 15 noise standard deviations; in a burst of six spikes 20 steps apart, the robust detector caught all six and the mean/standard-deviation detector five, because the first spike inflated its window's standard deviation. *Renewal model.* At Young's interval of 1,138 s ($C=60$ s, $R=300$ s, $M=3$ h), the exact expected segment time was 1,303.1 s and 200,000 simulated segments averaged 1,302.3 s. The exact optimum was 1,099 s, and Daly's higher-order formula also gave 1,099 s; the useful fraction was 0.8737 at the exact optimum, 0.8736 at Young's interval and 0.8668 by the first-order formula. Near the optimum the curve is flat, so Young's interval is good enough here; the first-order waste formula itself is less accurate than the interval it produces. *Scaling.* The Llama 3 counts imply a per-GPU MTBF of 50,677 hours. With a 60 s checkpoint and a 10-minute restart, the useful fraction is 0.971 at 1,024 GPUs, 0.853 at 16,384, 0.650 at 65,536, 0.477 at 131,072 and 0.270 at 262,144, with optimal intervals falling from 76.4 to 4.2 minutes. With a 5 s checkpoint and a one-minute restart, the same sizes give 0.992, 0.965, 0.921, 0.879 and 0.812. *Two-level.* With $C_1=3$ s, $C_2=60$ s, $p=0.9$ and $M=1$ h, the optimal intervals were 155 s and 2,078 s, the predicted waste 0.0965 and the simulated waste 0.0945, against 0.1826 for storage checkpoints alone. *Spares.* For 2,048 eight-GPU nodes and 48-hour repairs, the mean number of nodes in repair was 15.5 (simulated 15.6 with log-normal repair times, which tests insensitivity), the 99.9% Poisson quantile was 29 spares, and the simulated probability of exceeding 29 was 0.0001. *Corruption.* Flipping bit 3 of one weight changed it from 0.01975 to 0.019752 and the loss (zero before corruption) to $1.4\times10^{-15}$; flipping bit 22 gave 0.027565 and a loss of $6.6\times10^{-5}$; flipping bit 30 gave $6.7\times10^{36}$ and an infinite loss. The replica hash differed in all three cases. *Intervals.* For AR(1) step times with $\rho=0.9$, the nominal 95% interval covered the true mean in 35.1% of 1,000 trials and the 20-batch-means interval in 93.9%.

### Decisions from small-scale proxies

A large run is decided on evidence from much smaller ones, so the inference from proxy to target is part of the method. Three conditions make it sound. First, the hyperparameters that should be held fixed must actually transfer: under the standard parameterization the optimal learning rate drifts with width, while under µP it is approximately width-independent (Chapter 46 derives the scaling and gives a coordinate check), and depth, batch size and training duration need their own arguments. Second, comparisons are made between fitted curves, not single points. For each candidate, fit $L(C)=E+AC^{-\alpha}$ to a ladder of compute budgets and compare the fitted curves at the target compute; a candidate that wins at small scale with a smaller exponent will lose at large scale. Third, the uncertainty of the extrapolation is reported: refit on bootstrap resamples of the ladder (or with each rung left out in turn) and report the spread of the predicted loss at the target, which grows quickly with the distance of the extrapolation. Wortsman et al. (2023, abstract) apply the same idea to instability: they reproduce attention-logit growth and output-logit divergence in small models at high learning rates and measure how the sensitivity of final loss to the learning rate changes with scale and with interventions such as QK-norm and z-loss. A proxy predicts a failure only if the mechanism that causes it operates at the proxy scale; data-dependent spikes (the repeated n-grams of OLMo 2) and hardware failures do not.

### Research state, 2024–2026

The published reports of large runs now give quantitative operational data: Llama 3 (interruptions by cause, more than 90% effective training time with daily automated maintenance, a 1–2% diurnal throughput variation attributed to temperature), MegaScale (55.2% MFU on 12,288 GPUs for a 175B model, with diagnosis tools for stragglers and failures; abstract), ByteCheckpoint (a checkpointing system that reshards across parallel layouts; abstract) and Kokolis et al. (failure taxonomy, MTTF projections and effective training time ratio over 150 million A100 GPU-hours; abstract and metric definitions checked). On stability, OLMo 2, DeepSeek-V3 and Kimi K2 describe recipes that avoided spikes in their runs. What remains open is a predictive theory: none of these reports can say in advance which batch or which curvature event will cause a spike, the interaction of low-precision formats with the mechanisms above is measured mostly empirically (Chapter 40), and failure models assume independence that shared infrastructure violates.

## Implementation laboratory

The following code writes a small distributed program and runs it with `torchrun` as four CPU processes using the Gloo backend. The same program runs with NCCL on GPUs by changing the backend and device. It checks an all-reduce and a reduce-scatter, global token normalization with unequal token counts per rank, the equality of DDP with `no_sync` accumulation to single-process training on the concatenated batch, a distributed global gradient norm, and a per-rank finite flag that identifies a rank with an injected NaN. It then computes the MFU of the design example and the optimal checkpoint interval.

```python
import subprocess, tempfile, textwrap, os, sys, math

prog = textwrap.dedent('''
    import os, torch, torch.nn as nn, torch.nn.functional as F, torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    dist.init_process_group("gloo"); rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(0)
    # Collectives.
    x = torch.full((4,), float(rank + 1)); dist.all_reduce(x)
    out = torch.empty(1); dist.reduce_scatter_tensor(out, torch.arange(4.) * (rank + 1))
    assert torch.equal(x, torch.full((4,), 10.)) and out.item() == 10 * rank
    if rank == 0: print("all_reduce:", x.tolist(), "| reduce_scatter rank0:", out.item(), "(expected 0)")
    # Global token normalization: ranks hold different numbers of tokens.
    model = nn.Linear(8, 5); ref_model = nn.Linear(8, 5); ref_model.load_state_dict(model.state_dict())
    ddp = DDP(model)
    g = torch.Generator().manual_seed(123)
    sizes = [3, 17, 40, 9]
    data = [(torch.randn(n, 8, generator=g), torch.randint(0, 5, (n,), generator=g)) for n in sizes]
    micro = [data[rank], (data[rank][0][:2], data[rank][1][:2])]                 # two microbatches per rank
    ntok = torch.tensor(float(sum(len(m[1]) for m in micro))); dist.all_reduce(ntok)   # global token count
    with ddp.no_sync():                                                              # accumulate locally
        (F.cross_entropy(ddp(micro[0][0]), micro[0][1], reduction="sum") * world / ntok).backward()
    (F.cross_entropy(ddp(micro[1][0]), micro[1][1], reduction="sum") * world / ntok).backward()  # DDP averages over ranks: multiply by world
    # Reference: one process, all microbatches of all ranks concatenated, mean over tokens.
    allx = torch.cat([torch.cat([d[0], d[0][:2]]) for d in data]); ally = torch.cat([torch.cat([d[1], d[1][:2]]) for d in data])
    F.cross_entropy(ref_model(allx), ally).backward()
    err = max((p.grad - q.grad).abs().max().item() for p, q in zip(model.parameters(), ref_model.parameters()))
    errt = torch.tensor(err); dist.all_reduce(errt, op=dist.ReduceOp.MAX)
    assert errt.item() < 1e-6
    if rank == 0: print(f"DDP+no_sync with global token normalization vs single-process gradient: max error {errt.item():.1e}")
    # Distributed global gradient norm: each rank owns a shard (here: a slice of the flattened gradient).
    flat = torch.cat([p.grad.flatten() for p in model.parameters()]); shard = flat.chunk(world)[rank]
    sq = shard.pow(2).sum(); dist.all_reduce(sq)
    assert torch.allclose(sq.sqrt(), flat.norm(), atol=1e-6)
    if rank == 0: print(f"sharded global grad norm {sq.sqrt().item():.6f} vs full {flat.norm().item():.6f}")
    # Per-rank finite flag: rank 2 gets a NaN gradient; all ranks learn who and skip the step consistently.
    local = flat.clone()
    if rank == 2: local[0] = float("nan")
    bad = torch.zeros(world); bad[rank] = float(not torch.isfinite(local).all()); dist.all_reduce(bad)
    assert bad.tolist() == [0., 0., 1., 0.]
    if rank == 0: print("non-finite ranks:", [i for i in range(world) if bad[i] > 0], "-> every rank skips this step")
    dist.destroy_process_group()
''')
d = tempfile.mkdtemp(); path = os.path.join(d, "dist_lab.py"); open(path, "w").write(prog)
torchrun = os.path.join(os.path.dirname(sys.executable), "torchrun")
r = subprocess.run([torchrun, "--standalone", "--nnodes", "1", "--nproc-per-node", "4", path], capture_output=True, text=True, timeout=300)
print(r.stdout.strip() or r.stderr[-2000:])
r.check_returncode()  # A failed distributed subprocess must fail this laboratory.

# MFU and time-to-train for the design example.
P, D, L, h, s = 70e9, 2e12, 80, 8192, 4096
flops_per_token = 6 * P + 12 * L * h * s
total = flops_per_token * D
for mfu in (0.3, 0.4, 0.5):
    days = total / (512 * 989e12 * mfu) / 86400
    print(f"MFU {mfu:.0%}: {days:.0f} days (attention adds {12 * L * h * s / (6 * P):.1%} to 6P FLOPs per token)")

# Optimal checkpoint interval (Young): tau* = sqrt(2 C M); waste ~ C/tau + tau/(2M).
for C, M in ((60, 3 * 3600), (10, 3 * 3600), (60, 12 * 3600)):
    tau = math.sqrt(2 * C * M)
    print(f"C={C}s, MTBF={M / 3600:.0f}h: checkpoint every {tau / 60:.0f} min, expected waste {C / tau + tau / (2 * M):.1%}")
```

**Measured results.** The four Gloo processes printed an all-reduce result of 10 in every entry ($1+2+3+4$) and a reduce-scatter value of 0 on rank 0. DDP with `no_sync` accumulation and global token normalization matched the single-process gradient on the concatenated batch with maximum error $3.0\times10^{-8}$, which is float32 rounding. The sharded gradient norm equalled the full norm, and the flag identified rank 2 as the only non-finite rank. The token weighting needs care: DDP divides the summed gradient by the world size, so each rank's summed loss is multiplied by `world / ntok`. Forgetting either factor silently changes the effective learning rate. At 30%, 40%, and 50% MFU, the design example takes about 69, 52, and 41 days, with the attention term adding 7.7% to $6P$. The checkpoint intervals were 19 minutes (10.5% waste) for a 60 s checkpoint and a 3-hour MTBF, 8 minutes (4.3%) for a 10 s asynchronous checkpoint, and 38 minutes (5.3%) for a 12-hour MTBF.

## Interview questions with model answers

**"Estimate how long it takes to train a 70B model on 2T tokens with 512 H100s."** $6PD=8.4\times10^{23}$ FLOPs plus about 8% for attention. At 40% MFU of 989 TFLOP/s per GPU, that is about 52 days, plus failure overhead.

**"Your 8-node job scales at 60% efficiency. How do you investigate?"** Measure single-node compute-only throughput, run `nccl-tests` for the collective bandwidth, profile a step on several ranks aligned in time, quantify exposed communication, the pipeline bubble, and data-loader stalls, and look at the distribution of per-rank step times for stragglers. Then fix the dominant term: overlap, bucket size, layout, per-GPU batch, or the input pipeline.

**"GPU utilization is 100% but MFU is 15%. Explain."** `nvidia-smi` utilization counts time with any kernel active, not tensor-core work. Memory-bound kernels, communication kernels, recomputation, and small GEMMs keep the GPU "busy" while doing few useful FLOPs.

**"The loss became NaN at step 20,000. What do you do?"** Resume from the last checkpoint before the failure with optimizer and data state, and replay with diagnostics. Find the first non-finite tensor (forward hooks, then gradients, per rank), inspect the batch, and check the learning-rate schedule, loss scale, gradient norm history, and attention logit magnitude. Then fix the cause (data, clipping order, normalization, QK-norm, or epsilon) rather than only skipping.

**"How often should you checkpoint?"** About every $\sqrt{2CM}$ seconds, balancing checkpoint cost $C$ against expected lost work under mean time between failures $M$. Asynchronous and in-memory checkpoints reduce $C$ and move the optimum.

**"A distributed job hangs at step 1,000. Causes?"** A rank skipped or reordered a collective: uneven data, a data-dependent branch, or an exception on one rank. Other causes are a dead node or link, or a mismatched tensor shape. Use NCCL flight-recorder dumps, `TORCH_DISTRIBUTED_DEBUG=DETAIL`, `py-spy` stack dumps, and timeouts.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Questions about running large training jobs test operational judgment: measuring efficiency honestly, surviving failures, and making decisions from small-scale experiments.

**Q1 (math). "Your 6.7B model trains at 3,000 tokens per second per GPU on H100s. What is the MFU, and what would you report alongside it?"** Model FLOPs utilization is the model's useful FLOPs per second divided by the hardware's peak: $\mathrm{MFU}=\text{tokens/s}\times6N/\text{peak}$ (adding the attention term $6Ln_{\text{ctx}}d$ per token for long contexts; Chapter 16, Q2). With $N=6.7\times10^9$, $3{,}000\times6\times6.7\times10^9=1.2\times10^{14}$ FLOP/s, which against a dense bfloat16 peak of about $989$ TFLOP/s is about 12.2% under this model count. MFU deliberately excludes recomputation from activation checkpointing; hardware FLOPs utilization (HFU) includes it, so a run with full recomputation can have HFU about a third higher than its MFU. Report the peak used (dense, not sparse, and at the actual clock), the sequence length, whether attention FLOPs are counted, and tokens per second per GPU, since MFU numbers in the literature are often not comparable for these reasons.

**Q2 (stats). "How often do failures occur in a 16,000-GPU training job, and what does that imply?"** If each GPU-server component fails independently with a mean time between failures of, say, $50{,}000$ hours per GPU (including memory, links, and host issues), a job on $16{,}384$ GPUs sees a failure about every $50{,}000/16{,}384\approx3$ hours. Meta reported 419 unexpected interruptions during a 54-day period of Llama 3 405B pre-training on 16,384 H100s, about one every three hours, with GPU and HBM faults the largest categories (Llama 3 report, 2024). The implications: checkpointing must be fast and frequent (Q3), restarts must be automated, including detecting the failed node and replacing it with a spare; failures that do not crash the job, such as silent data corruption producing wrong numbers or a slow node, must be detected by monitoring (loss and gradient-norm anomalies, per-rank step-time distributions); and effective training time, not just MFU, must be tracked, since a job with high MFU but frequent long restarts trains slowly.

**Q3 (math). "What is the optimal checkpoint interval?"** If writing a checkpoint costs $C$ seconds of lost training and failures arrive as a Poisson process with mean time between failures $M$, the expected waste per unit time is about $C/\tau$ for checkpointing every $\tau$ seconds plus $\tau/(2M)$ for the average work lost per failure (half an interval). Minimizing $C/\tau+\tau/(2M)$ gives $\tau^\ast=\sqrt{2CM}$, the Young–Daly approximation, with waste fraction about $\sqrt{2C/M}$. With $C=60$ s and $M=3$ hours, the interval is about 19 minutes and the modeled waste is about 10.5%. If asynchronous writing gives an effective blocking cost of 5 s, the same model gives about 5.5 minutes and 3.0% waste. These estimates assume each snapshot becomes recoverable before the next and background writes add negligible cost after staging. Restart time (rescheduling, loading, warming up the data pipeline) adds to the cost of each failure and should be included in the lost work.

**Q4 (depth). "What must be true of the data pipeline for a resumed run to be equivalent to an uninterrupted one?"** The data order must be a deterministic function of a seed and the step number, so that after restarting from a checkpoint the job continues exactly where it left off, without repeating or skipping data; the data loader's state (positions in shards, shuffle buffers, random generators of every worker) must be checkpointed with the model, or derived from the step. Tokens should be counted exactly, since the learning-rate schedule and reported token budgets depend on it. Changing the number of data-parallel ranks on restart (elastic training) must re-partition the stream without overlaps. Mixtures of data sources must be sampled with fixed proportions per step, not by exhausting sources in order. The data sequence should be reproducible for diagnosis. Bitwise replay also requires deterministic kernels, a compatible operation order and the matching numerical configuration.

**Q5 (depth). "Your pre-training loss spikes and does not recover. What is the standard procedure?"** The PaLM report (Chowdhery et al., 2022) described restarting from a checkpoint about 100 steps before the spike and skipping roughly 200 to 500 data batches, which avoided the spike in their runs; they attributed spikes to particular combinations of data batches and model state rather than to bad data alone, since the same batches did not cause spikes at other points. Before rolling back, check the gradient norms per layer, the update-to-weight ratios, attention-logit magnitudes, and the output log-partition (Chapter 5, Q6), which indicate whether a known instability mechanism is responsible. If spikes recur, change the recipe: lower the learning rate, add QK-norm or z-loss, lower Adam's $\beta_2$, or increase $\epsilon$. Record every intervention, since the published logs of large runs (OPT's logbook, for example) show that undocumented interventions make results hard to interpret.

**Q6 (depth). "How do you make decisions about a large run from small experiments?"** Train a ladder of models at increasing sizes (for example from 100M to a few billion parameters) with the candidate choices, fit scaling curves of loss against compute for each choice, and compare the curves rather than single points: a change that helps at small scale but has a smaller exponent will lose at large scale, and vice versa. Hyperparameters must transfer across the ladder; with standard parametrization, optimal learning rates shift with width, so either retune at each size or use maximal-update parametrization (μP), under which the optimal learning rate is approximately constant across widths (Yang et al., 2022). Use loss on held-out data from several domains as the main metric, since downstream accuracies are noisy and discontinuous at small scales. Repeat key comparisons with several seeds to know the noise level (Chapter 62). Data-mixture choices can be optimized with small proxy models, for example DoReMi's distributionally robust reweighting, and checked on the ladder.

**Q7 (depth). "What is a warmup–stable–decay schedule, and why is it convenient?"** WSD (Hu et al., 2024, MiniCPM) warms up linearly, keeps the learning rate constant for most of training, and decays it quickly, over the last 10 to 20% of steps, to a low value. Unlike a cosine schedule, whose shape depends on the total number of steps, the stable phase does not need to know when training will end: one can branch decayed checkpoints off the stable run at several points, which gives models for several token budgets from one run, and supports scaling-law fits of loss against data without retraining. Continued training is also simpler, since one resumes from the stable phase. The loss drops sharply during the decay phase (as the short questions above discuss), with final losses comparable to or slightly better than cosine. Choosing the decay length and the decay shape still matters, and the final decay is often combined with a switch to higher-quality data ("annealing").

**Q8 (debugging). "Step time varies between 1.0 and 1.6 seconds across steps of a 512-GPU job. How do you find the cause?"** In synchronous training the slowest rank sets the step time, so variance usually comes from a few ranks. Collect per-rank timings of the forward pass, backward pass, optimizer step, and time spent waiting in collectives; the straggler is the rank that waits least while others wait for it. Distinguish persistent stragglers (a GPU with thermal throttling or lower clocks, a degraded link or NIC, a host with a busy CPU or memory errors), which should be cordoned and replaced, from variable work (variable sequence lengths or variable numbers of tokens per batch, uneven expert loads in MoE models, data loader stalls on some hosts), which should be balanced, for example by packing to fixed token counts. Periodic slow steps at regular intervals suggest checkpointing, logging, evaluation, or garbage collection in Python, which can be scheduled or disabled (`gc.freeze`, manual collection at fixed steps).


**Q9 (math). "One corrupted batch hit a run trained with Adam ($\beta_1=0.9$, $\beta_2=0.999$). How far can it have moved the parameters, and why did the loss not recover afterwards?"** For a coordinate that had a steady small gradient, a jump by a factor $r$ produces the update $(\beta_1+(1-\beta_1)r)/\sqrt{\beta_2+(1-\beta_2)r^2}$ in units of the learning rate, which is at most $\sqrt{\beta_1^2/\beta_2+(1-\beta_1)^2/(1-\beta_2)}=3.29$ by Cauchy–Schwarz and tends to $3.16$ for large $r$, whatever the size of the bad gradient. The following updates decay like $(\beta_1/\sqrt{\beta_2})^k$, so the total displacement is about $3.16/(1-0.9005)\approx32$ learning-rate units per affected coordinate. The lasting damage comes from the second moment: it was inflated by $(1-\beta_2)r^2$ relative to its history and decays only at rate $\beta_2$, so the coordinate's normal updates are suppressed for about $\ln((1-\beta_2)r^2)/\ln(1/\beta_2)$ steps, 6,904 for $r=1{,}000$. Training cannot undo the displacement while the coordinate is silenced, which is what the laboratory's run with $\beta_2=0.999$ shows (final held-out loss 0.0769 against 0.0101 before). With $\beta_2=0.95$ the displacement is about 5.8 units and the silence 211 steps. Remedies, in order of cost: skip a batch flagged by a calibrated detector, clip at a few times the typical norm so that the per-coordinate jump ratio stays small, lower $\beta_2$, and rewind if the damage is already done.

**Q10 (stats). "Your next run will use 64k GPUs instead of 16k with the same checkpointing system. What happens to effective training time, and what would you change first?"** If failures are independent per device, the job MTBF falls by four. Using the per-GPU rate implied by Llama 3 (about 50,700 GPU-hours), the job MTBF drops from about 3.1 hours to 46 minutes. With a 60 s blocking checkpoint and a 10-minute restart, Daly's exact model gives a useful fraction of 0.853 at 16,384 GPUs and 0.650 at 65,536; the checkpoint-and-lost-work part of the waste grows like $\sqrt N$ and the restart part linearly. Shortening the checkpoint to 5 s and the restart to one minute raises the 64k figure to 0.921. The first change is therefore restart time (hot spares sized by a Poisson quantile, processes that survive a node loss, fast communicator re-initialization), then asynchronous or in-memory checkpoints with a persistent level behind them. The per-device rate is an extrapolation: correlated failures of switches, power and storage must be measured on the target cluster.

**Q11 (depth). "How would you detect silent data corruption in a data-parallel training job?"** Loss and gradient-norm monitors catch only corruptions large enough to change the loss, such as an exponent-bit flip; a low-order mantissa error is invisible in the loss but persists. In synchronous data parallelism with deterministic reductions, every replica must hold bitwise-identical parameters after each step, so hashing each replica's parameters every $k$ steps and comparing the hashes detects any divergence and identifies the odd replica, at the cost of one pass over the parameters and a tiny collective; the delay is at most $k$ steps and recovery is a rewind to a checkpoint before the first mismatch. With sharded optimizer states replicas are not identical, so the check becomes redundant recomputation: replay a sampled step on different hardware and compare, or run periodic known-answer tests on each device. Nondeterministic kernels must be disabled for these comparisons to be exact. Reported rates (6 of Llama 3's 419 unexpected interruptions) count only detected cases, so the true rate is a lower bound.

```python
# Checks for the interview answers of this section.
import numpy as np

# Q1: MFU.
N = 6.7e9; tps = 3000; peak = 989e12
print(f"Q1 achieved {tps * 6 * N:.2e} FLOP/s, MFU {tps * 6 * N / peak:.1%}; tokens/s per GPU for 40% MFU: {0.4 * peak / (6 * N):.0f}")

# Q2: failure interval.
print(f"Q2 hours between failures for MTBF 50,000 h per GPU and 16,384 GPUs: {50_000 / 16_384:.2f}; Llama 3: {54 * 24 / 419:.2f} h per interruption")

# Q3: Young-Daly interval and waste, checked against a simulation of Poisson failures.
M = 3 * 3600
for C in (60.0, 5.0):
    tau = np.sqrt(2 * C * M); waste = C / tau + tau / (2 * M)
    rng = np.random.default_rng(0); T_total = 2e8; t = 0.0; lost = 0.0; ck = 0.0
    fails = np.cumsum(rng.exponential(M, 30000)); fails = fails[fails < T_total]
    n_ck = T_total / tau; ck_cost = n_ck * C; lost_work = np.sum(np.mod(fails, tau))
    print(f"Q3 C={C:.0f}s: tau* = {tau / 60:.1f} min, predicted waste {waste:.3f}, simulated {(ck_cost + lost_work) / T_total:.3f}")
```

## Exercises

**Exercise 43.1.** Compute the MFU of a 7B model training at 3,500 tokens per second per A100 (peak 312 TFLOP/s BF16), with $L=32$, $h=4096$, and $s=4096$.

*Solution.* FLOPs per token are $6\cdot7\times10^9+12\cdot32\cdot4096\cdot4096=4.2\times10^{10}+6.4\times10^9=4.84\times10^{10}$. Achieved: $3500\cdot4.84\times10^{10}=1.69\times10^{14}$, so MFU is $`1.69/3.12=54\%`$.

**Exercise 43.2.** Derive the optimal checkpoint interval and show that the waste at the optimum is $\sqrt{2C/M}$.

*Solution.* Minimizing $C/\tau+\tau/(2M)$ gives $\tau^\star=\sqrt{2CM}$. Substituting,

```math
\frac{C}{\sqrt{2CM}}+\frac{\sqrt{2CM}}{2M}=\sqrt{\frac{C}{2M}}+\sqrt{\frac{C}{2M}}=\sqrt{\frac{2C}{M}}.
```

**Exercise 43.3.** Why is it wrong to skip the optimizer step on a rank whose local loss is NaN without communicating?

*Solution.* The other ranks would call the gradient all-reduce while this rank does not, so the job hangs. Or, if gradients were already reduced, replicas would diverge because one rank skips an update the others apply. The decision to skip must be made collectively.

**Exercise 43.4.** In the design example, what changes if the inter-node network is 4× slower?

*Solution.* Tensor parallelism stays within the node and is unaffected. Pipeline point-to-point traffic is small and can be hidden. The data-parallel gradient reduce-scatter and all-gather take 4× longer and may no longer overlap with the last stage's backward pass. Remedies include a larger pipeline degree (fewer data-parallel replicas and less gradient data per rank), BF16 or compressed gradient communication, or a larger global batch if optimization allows.


**Exercise 43.5.** Prove that the first Adam update after a jump by factor $r$ from a steady gradient is at most $\sqrt{\beta_1^2/\beta_2+(1-\beta_1)^2/(1-\beta_2)}$ and find where the bound is attained.

*Solution.* Write the numerator as $(\beta_1/\sqrt{\beta_2})\sqrt{\beta_2}+((1-\beta_1)/\sqrt{1-\beta_2})\sqrt{1-\beta_2}\thinspace r$. By Cauchy–Schwarz it is at most $\sqrt{\beta_1^2/\beta_2+(1-\beta_1)^2/(1-\beta_2)}\sqrt{\beta_2+(1-\beta_2)r^2}$, and dividing by the denominator gives the bound. Equality holds when the two vectors are parallel, $\sqrt{1-\beta_2}\thinspace r/\sqrt{\beta_2}=((1-\beta_1)/\sqrt{1-\beta_2})/(\beta_1/\sqrt{\beta_2})$, that is $r^\star=(1-\beta_1)\beta_2/(\beta_1(1-\beta_2))$, which is 111 for $(0.9,0.999)$.

**Exercise 43.6.** Show that the expected time to complete a restart of length $R$ that starts over whenever a failure arrives (exponential failures with mean $M$) is $M(e^{R/M}-1)$.

*Solution.* Each attempt lasts $\min(X,R)$ with $\mathbb E[\min(X,R)]=M(1-e^{-R/M})$ and succeeds with probability $e^{-R/M}$. The number of attempts is geometric, so the expected total is $M(1-e^{-R/M})/e^{-R/M}=M(e^{R/M}-1)$. For $R\ll M$ this is about $R+R^2/(2M)$.

**Exercise 43.7.** Step times of configuration A have lag-one autocorrelation 0.8. How many steps must be timed to give the sample mean the precision of 500 independent steps?

*Solution.* The effective sample size is $n(1-\rho)/(1+\rho)=n/9$, so about 4,500 steps. Batch means with blocks much longer than $1/(1-\rho)=5$ steps give a valid interval from the data without assuming the AR(1) form.

## Fundamentals and follow-up

### Throughput and run accounting

**Fundamentals.** A run processes 4,800 tokens in 3 seconds. What is its throughput and what quantity must be stated when measuring on several workers?

**Follow-up.** A baseline processes 100 batches in 50 seconds. A new run processes the same 100 batches in 45 seconds with a larger batch that contains 20% padding. What comparison establishes useful throughput?

### Worked solutions

**Fundamentals.** The rate is 1,600 tokens per second. Specify whether the numerator is total useful tokens across workers or local tokens on one worker, and how padding counts.

**Follow-up.** Measure the number of unmasked tokens actually processed by each run and divide by comparable elapsed time intervals. Step rates alone are 2 versus about 2.22 per second, but useful token counts depend on the batch size and padding. Comparing final quality also requires a controlled data and optimization budget.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Narayanan et al. (SC 2021) give the Megatron-LM design methodology and MFU analysis. Chowdhery et al., "PaLM" (2022), Appendix B, gives the FLOP accounting and reports loss-spike handling. Dubey et al., "The Llama 3 herd of models" (2024), covers infrastructure, interruptions, and the parallelism layout. Wortsman et al., "Small-scale proxies for large-scale Transformer training instabilities" (ICLR 2024), covers attention logit growth and QK-norm. Young, "A first order approximation to the optimum checkpoint interval" (CACM 1974), and Daly (2006) give the checkpoint interval. See also the PyTorch distributed documentation (torchrun, DDP, FSDP, DeviceMesh, and Distributed Checkpoint) and the NCCL documentation on environment variables. Chapter 47 discusses the frameworks used for these systems.

For the theory sections: Daly, "A higher order estimate of the optimum checkpoint interval for restart dumps" (*Future Generation Computer Systems*, 2006); Cohen et al., "Adaptive gradient methods at the edge of stability" ([arXiv:2207.14484](https://arxiv.org/abs/2207.14484)); Molybog et al., "A theory on Adam instability in large-scale machine learning" ([2304.09871](https://arxiv.org/abs/2304.09871)); Takase et al., "Spike no more" ([2312.16903](https://arxiv.org/abs/2312.16903)); OLMo team, "2 OLMo 2 Furious" ([2501.00656](https://arxiv.org/abs/2501.00656)); Kokolis et al., "Revisiting reliability in large-scale machine learning research clusters" ([2410.21680](https://arxiv.org/abs/2410.21680)); Jiang et al., "MegaScale" ([2402.15627](https://arxiv.org/abs/2402.15627)); Wan et al., "ByteCheckpoint" ([2407.20143](https://arxiv.org/abs/2407.20143)); Dixit et al., "Silent data corruptions at scale" ([2102.11245](https://arxiv.org/abs/2102.11245)); Jang et al., "Oobleck" ([2309.08125](https://arxiv.org/abs/2309.08125)); Gandhi et al., "ReCycle" ([2405.14009](https://arxiv.org/abs/2405.14009)); DeepSeek-AI, "DeepSeek-V3 technical report" ([2412.19437](https://arxiv.org/abs/2412.19437)); Kimi team, "Kimi K2" ([2507.20534](https://arxiv.org/abs/2507.20534)). Harchol-Balter, *Performance Modeling and Design of Computer Systems* (2013), covers the M/G/$`\infty`$ insensitivity used for spares.

For implementation contracts, consult the versioned [PyTorch 2.8 DDP documentation](https://docs.pytorch.org/docs/2.8/generated/torch.nn.parallel.DistributedDataParallel.html) and [Distributed Checkpoint documentation](https://docs.pytorch.org/docs/2.8/distributed.checkpoint.html); the local examples use PyTorch 2.8.0 and do not validate a production cluster.
