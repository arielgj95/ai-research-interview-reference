# Accelerator, kernel, and network performance for system designers

A new accelerator has twice the advertised arithmetic throughput, but an existing model runs only slightly faster. The missing time might be spent reading weights, launching kernels, or waiting for the next machine. To choose a fix, identify the part of the workload that is on the path to completion.

Start by putting bytes, operations and time in consistent units. Then compare a hardware limit with what the profiler measures. A theoretical ceiling and an observed rate answer different questions.

## The roofline model

An operation reads and writes some number of bytes $Q$ from memory and performs $W$ floating-point operations. Its **arithmetic intensity** is $I=W/Q$ operations per byte. On hardware with peak compute $\Pi$ (FLOP/s) and memory bandwidth $\beta$ (bytes/s), the attainable performance is bounded by

```math
P\le\min\big(\Pi,\ I\thinspace\beta\big).
```

The **ridge point** $I^\star=\Pi/\beta$ separates **memory-bound** operations ($I< I^\star$, limited by bandwidth) from **compute-bound** ones ($I>I^\star$). For an H100 SXM with about 989 TFLOP/s of dense BF16 and 3.35 TB/s of HBM bandwidth, $I^\star\approx295$ FLOP/byte: an operation must perform about 300 operations per byte it moves to use the tensor cores fully. Most operations in a neural network fall far below that.

**Matrix multiplication** of an $m\times k$ by a $k\times n$ matrix performs $2mkn$ operations and, in the best case, moves each operand once: $b(mk+kn+mn)$ bytes for $b$ bytes per element. For square matrices of size $N$ in BF16, $I=2N^3/(6N^2)=N/3$, so matrices larger than about 900 are compute-bound on an H100, while small ones are not. **Matrix–vector products**, such as decoding one token through a weight matrix ($m=1$), have $I\approx2kn/(2kn)=1$ FLOP per byte: three hundred times below the ridge, which is why autoregressive decoding is memory-bound and batching (raising $m$) is so effective (Chapter 89). **Elementwise operations and normalizations** (activations, residual additions, LayerNorm, softmax) perform a few operations per element read and written, $I$ around 1, so they are always memory-bound and their cost is the time to move their tensors. **Embedding lookups** gather rows from large tables with almost no arithmetic: pure memory traffic, often with poor locality. **Attention** over sequence length $s$ with head dimension $d$ performs about $4s^2d$ operations per head; naive implementations materialize the $s\times s$ score matrix in memory, making attention memory-bound, while fused implementations such as FlashAttention keep tiles in on-chip memory and become compute-bound (Chapter 39). The laboratory computes the roofline for these operations and measures matrix-multiply throughput as a function of size on a CPU.

### Practice matching the roofline units

One kernel performs $80$ billion floating-point operations and transfers $40$ GB between the accelerator and its main device memory. Its arithmetic intensity is $80/40=2$ operations per byte. If the device can sustain $1.5$ TB/s from that memory level and $120$ TFLOP/s for the chosen datatype, the bandwidth limit is $2\cdot1.5=3$ TFLOP/s. The roofline estimate puts throughput at most at the smaller of 3 and 120 TFLOP/s. Equivalently, the compute-only time is $80/120{,}000\approx0.67$ ms, while the transfer-only time is $40/1500\approx26.7$ ms. Even if compute and transfer overlap perfectly, the larger of those times is a lower bound. If they cannot overlap, the model needs to account for both paths.

Suppose fusion removes 20 GB of intermediate reads and writes without changing the operation count. The transfer bound falls to $20/1500\approx13.3$ ms. Compare with the real device trace to see whether the saved memory traffic reached that level. Some of the original traffic might have stayed in cache, while a fused kernel could also change occupancy.

## Kernel launch overhead, fusion, and compilation

Each GPU kernel launch costs several microseconds of CPU and driver overhead. A transformer layer implemented as dozens of small kernels (each elementwise operation separately) spends much of its time launching kernels and moving intermediate tensors through HBM. **Fusion** combines several operations into one kernel that reads inputs once, keeps intermediates in registers or shared memory, and writes outputs once: bias, activation and dropout fused into the matrix-multiply epilogue; normalization fused with the residual addition; attention fused end to end. Fusion reduces both launch overhead and memory traffic. **Compilers** (XLA, `torch.compile` with Triton code generation, TensorRT) fuse automatically for many patterns. **CUDA graphs** record a sequence of launches and replay it with a single launch, eliminating CPU overhead for small, repeated workloads such as decoding steps at small batch sizes, where the CPU otherwise becomes the bottleneck. **Shapes** matter: dimensions that are multiples of the hardware tile sizes (multiples of 64 or 128) use tensor cores efficiently, while odd sizes waste part of each tile, and dynamic shapes defeat compiled graphs (Chapter 76).

### Decide which kernel optimization can change the total time

A profiler shows two kernels executed in sequence for one request. The first takes 4 ms and reads a large intermediate from device memory. The second takes 6 ms and spends most of its time doing arithmetic. The request also spends 2 ms in setup and synchronization that both alternatives leave in place. The measured total is $4+6+2=12$ ms.

Suppose fusing the first kernel with its producer removes half the measured time on that segment. The new estimate is $2+6+2=10$ ms, a speedup of $12/10=1.2$. A different optimization reduces the second segment from 6 to 4 ms. That also gives 10 ms. If both changes apply independently, the predicted time is $2+4+2=8$ ms. Each change saves 2 ms from the same starting request, so the combined speedup is $12/8=1.5$.

Before implementing both, test the overlap and dependencies in the real trace. Fusion can affect when the next operation becomes ready or change memory pressure enough to reduce batch size. A larger arithmetic peak only helps the second segment if it is limited by arithmetic at the chosen precision and shape. A roofline plot compares that ceiling with the limit from memory traffic. The measured schedule tells you which segment limits the whole request. [Williams, Waterman and Patterson, Roofline](https://digicoll.lib.berkeley.edu/record/136692)

```python
from fractions import Fraction

baseline = 4 + 6 + 2
assert Fraction(baseline, 2 + 6 + 2) == Fraction(6, 5)
assert Fraction(baseline, 4 + 4 + 2) == Fraction(6, 5)
assert Fraction(baseline, 2 + 4 + 2) == Fraction(3, 2)
```

## The memory hierarchy

An accelerator has registers and on-chip shared memory or SRAM (tens of megabytes in total, tens of terabytes per second), a large last-level cache, high-bandwidth memory (tens to a couple of hundred gigabytes, a few terabytes per second), and host memory over PCIe or a chip-to-chip link (tens to hundreds of gigabytes per second). Performance engineering is largely the management of this hierarchy: tiling computations so that data is reused from fast memory (the basis of efficient matrix multiplication and FlashAttention), avoiding round trips to HBM between fused operations, and avoiding host–device transfers on the critical path (pinned memory and asynchronous copies for input pipelines, Chapter 75). **Memory capacity** is a separate constraint from bandwidth: model weights, optimizer states, activations and KV caches must fit (Chapters 40 and 69), and techniques that trade compute for memory (activation recomputation) or bandwidth for capacity (offloading to host memory) are chosen by which resource binds.

## Collective communication

Distributed training and serving exchange data through **collectives**: all-reduce (sum across ranks, result on all), reduce-scatter (sum, each rank gets a slice), all-gather (each rank contributes a slice, all get the whole), broadcast, and all-to-all (each rank sends a distinct piece to every other, used for expert parallelism). Their cost is captured by the **α–β model**: sending a message of $S$ bytes over one link costs $\alpha+S/\beta$, with latency $\alpha$ (microseconds) and bandwidth $\beta$. A **ring** all-reduce over $p$ ranks takes $2(p-1)$ steps, each moving $S/p$ bytes per rank, so

```math
T_{\text{ring}}\approx2(p-1)\thinspace\alpha+2\thinspace\frac{p-1}{p}\thinspace\frac{S}{\beta},
```

which is bandwidth-optimal (each rank sends and receives about $2S$ bytes regardless of $p$) but has latency growing linearly with $p$. **Tree** and recursive-halving algorithms have latency growing with $\log p$ and are better for small messages; libraries such as NCCL choose algorithms by message size and topology. Small messages are therefore **latency-bound** (dominated by $\alpha$) and large ones **bandwidth-bound**; gradient bucketing in data parallelism exists to turn many small all-reduces into a few large ones (Chapter 75). **Hierarchical** collectives exploit topology: reduce within each server over NVLink first, then across servers over the network, then broadcast within servers, so the slow network carries only one copy per server. **All-to-all** for mixture-of-experts sends $S(p-1)/p$ bytes per rank to many destinations, stresses the network's bisection bandwidth, and is sensitive to load imbalance across experts. The laboratory evaluates these formulas across message sizes and scales.

## Interconnects and topology

Within a server, GPUs connect through **NVLink and NVSwitch** (several hundred gigabytes per second per GPU in the H100 generation, all-to-all within the server); larger NVLink domains (whole racks in newer systems) extend this high-bandwidth domain to dozens of GPUs. Between servers, **InfiniBand** or **RoCE** (RDMA over Ethernet) networks provide 200–800 Gb/s per GPU through network interface cards, with **GPUDirect RDMA** moving data between GPU memory and the network without staging through host memory. Large clusters use multi-tier **fat-tree** or **rail-optimized** topologies: in a rail-optimized design, GPU $i$ of every server connects to the same leaf switch ("rail" $i$), so collectives among corresponding GPUs across servers cross only one switch. **Oversubscription** at upper tiers (less uplink bandwidth than downlink) makes traffic that crosses many switches slower than traffic within a pod.

These facts determine **placement**. Communication-heavy parallel dimensions go on the fastest links: tensor parallelism within the NVLink domain, pipeline parallelism across neighbouring servers, data parallelism across the widest scope, which tolerates the slowest links because its communication overlaps computation (Chapter 75). Schedulers place each job's ranks to minimize the number of switch hops for its heaviest collectives, and keep jobs within pods when possible. Contention from other jobs sharing network links causes variable collective times, one source of stragglers.

## Fat trees, rails and equal-cost paths

**Fat-tree arithmetic.** A three-tier fat tree built from identical $k$-port switches (Al-Fares et al., 2008) has $k$ pods, each with $k/2$ edge and $k/2$ aggregation switches, and $(k/2)^2$ core switches; each edge switch serves $k/2$ hosts, so the network connects $k^3/4$ hosts with $5k^2/4$ switches, and every bisection of the hosts is crossed by $k^3/8$ host-links of capacity, which is full bisection bandwidth. Sixty-four-port switches give 65,536 hosts. Real clusters reduce cost by **oversubscribing** upper tiers (fewer uplinks than downlinks), so traffic within a pod runs at full rate and traffic between pods at a fraction of it, and by **rail-optimized** designs that connect GPU $i$ of every server to leaf switch $i$, so the collectives of parallel groups formed by corresponding GPUs stay within one rail. Rail-only designs (Wang et al., 2023) remove the spine entirely and route the rare cross-rail traffic through the servers' internal NVLink fabric, on the argument that training traffic is almost all within rails.

**Equal-cost multipath and elephant flows.** A fat tree offers many equal-cost paths between two leaves, and switches spread flows over them by hashing each flow's header (ECMP). For the many small flows of web traffic, hashing balances load well. Collective communication produces the opposite traffic: a few long, large flows (elephants) that start together, and a collective finishes only when its slowest flow does. If $n$ flows are hashed independently onto $n$ paths, the expected fraction of paths used is $`1-(1-1/n)^n\to1-1/e\approx63.2\%`$, and the busiest path carries about $\ln n/\ln\ln n$ flows, so the collective takes several times the time it would with perfect balance. Remedies are deterministic path assignment that knows the collective's pattern, packet spraying with reordering in the network card, adaptive routing on congestion, and larger numbers of queue pairs per connection so that each collective is many smaller flows; the RoCE network described by Meta (Gangidi et al., 2024) and Alibaba's HPN (Qian et al., 2024) are documented examples of these choices.

```python
import numpy as np

# Lab 98.B: fat-tree arithmetic, and elephant flows hashed onto equal-cost paths.
for r98b_k in (32, 64, 128):
    print(f"three-tier fat tree of {r98b_k}-port switches: {r98b_k**3//4:7d} hosts, {5*r98b_k**2//4:6d} switches, "
          f"full bisection {r98b_k**3//8:6d} host-links")

r98b_rng = np.random.default_rng(9811)
for r98b_n in (8, 64, 512):
    loads = np.array([np.bincount(r98b_rng.integers(0, r98b_n, r98b_n), minlength=r98b_n) for _ in range(2000)])
    used = (loads > 0).mean()
    mx = loads.max(axis=1).mean()
    print(f"{r98b_n:3d} flows on {r98b_n:3d} paths by hashing: {100*used:4.1f}% of paths used (limit 63.2%), "
          f"mean busiest path carries {mx:.2f} flows -> collective takes {mx:.2f}x the ideal time; "
          f"spraying or adaptive routing approach 1.00x")
```

Hashing 64 flows onto 64 paths leaves 36% of the paths idle and puts on average 3.96 flows on the busiest path, so a collective that needs all of them takes almost four times the ideal; with 512 flows the factor is 5.15. The fat-tree counts are exact.

## Storage, host, and other bottlenecks

Accelerators can be starved by components around them. **Storage** bandwidth limits data loading for large-sample workloads (video, images) and checkpoint writes (Chapters 75 and 90); parallel file systems and object stores deliver high aggregate bandwidth only with large sequential reads from many clients. **Host CPUs** handle data decoding and augmentation, Python orchestration, kernel launches and tokenization; too few cores or inefficient preprocessing leave accelerators idle. **PCIe** bandwidth between host and device limits transfers of inputs and offloaded states. **Power and thermal limits** cause accelerators to reduce clock speeds under sustained load or poor cooling, and power caps at the data-centre level constrain how many accelerators can run at full speed; a straggler GPU in a synchronous job is often a thermally throttled one. **Failures** (Chapter 75) and **silent data corruption** reduce effective throughput at scale.

## Power, clocks and the cost of a unit of work

An accelerator's dynamic power is roughly proportional to $fV^2$, the clock frequency times the square of the supply voltage, and in the range where voltage scales with frequency it grows roughly as $f^3$, on top of a static and uncore part. A power cap therefore lowers the clock by much less than it lowers power: in a model with 100 W static power and 700 W at full clock, a 400 W cap leaves 79% of the clock. What a lower clock costs depends on the roofline position of the work. **Compute-bound** work (prefill, large training matrix multiplications) slows in proportion to the clock. **Memory-bound** work (decode, normalization, embedding lookups) is limited by memory bandwidth, which does not depend on the compute clock, and loses nothing until the clock falls so far that compute becomes the bottleneck. Two consequences follow for system design. When **facility power** rather than hardware is the binding constraint, as it increasingly is, capping power and installing more accelerators raises total throughput, strongly for memory-bound work and less for compute-bound work, which is the basis of power oversubscription in inference clusters (POLCA; Patel et al., 2023). When **hardware** is the binding cost, running at full power is cheaper per unit of work for compute-bound jobs, because amortized capital cost dominates the energy bill. The **cost per unit of work** is $(c_{\text{capital}}+P\cdot\mathrm{PUE}\cdot c_{\text{energy}})/\text{speed}$, the formula behind tokens per dollar comparisons of accelerators, and it should be evaluated at the workload's roofline position and at the latency objective, not at peak specifications.

```python
# Lab 98.C: power caps. Dynamic power ~ f^3 (voltage tracks frequency); compute-bound work slows with f, memory-bound barely.
R98C_PMAX, R98C_PSTATIC = 700.0, 100.0            # watts at full clock; static and uncore power
def r98c_clock(cap):                                # relative clock at a power cap, clamped to [0.4, 1]
    return float(np.clip(((cap - R98C_PSTATIC)/(R98C_PMAX - R98C_PSTATIC))**(1/3), 0.4, 1.0))
def r98c_speed(cap, kind):
    f = r98c_clock(cap)
    if kind == 'compute-bound': return f
    t_mem, t_comp = 1.0, 0.35/f                     # memory-bound: compute is 35% of memory time at full clock
    return 1.0/max(t_mem, t_comp)

R98C_FACILITY = 10e6                                 # watts available for accelerators
R98C_CAPEX, R98C_PRICE, R98C_PUE = 1.30, 0.08, 1.3  # $/GPU-hour (amortized hardware and network), $/kWh, PUE
for r98c_kind in ('compute-bound', 'memory-bound'):
    print(r98c_kind)
    for r98c_cap in (700, 550, 400, 300):
        sp = r98c_speed(r98c_cap, r98c_kind)
        n = int(R98C_FACILITY/r98c_cap)
        cost = (R98C_CAPEX + r98c_cap/1000*R98C_PUE*R98C_PRICE)/sp
        print(f"  cap {r98c_cap} W: clock {r98c_clock(r98c_cap):.2f}, speed {sp:.2f}; {n:6d} GPUs in 10 MW give "
              f"{n*sp/1000:6.2f}k GPU-equivalents; cost per unit of work ${cost:.3f} per GPU-hour-equivalent")
```

For compute-bound work, a 400 W cap leaves a speed of 0.79, so 10 MW of accelerators deliver 19.84 thousand full-speed equivalents instead of 14.29, but each unit of work costs 1.690 instead of 1.373 dollars because the capital is used less productively. For memory-bound work the same cap costs nothing in speed, 10 MW deliver 25.00 thousand equivalents, and the cost per unit of work falls slightly (1.342 dollars). The model is deliberately simple (a cubic power law, a fixed memory-bound fraction, no thermal effects), but the asymmetry between the two kinds of work is what measurements of power-capped inference report.

## Measurement discipline

Performance reasoning must be confirmed by measurement. **Profilers** (Nsight Systems for timelines of kernels, memory copies and communication; Nsight Compute for individual kernels' achieved bandwidth and occupancy; the PyTorch profiler and XLA tools for framework-level views) show where time goes. **Microbenchmarks** measure achievable matrix-multiply throughput, memory bandwidth, and collective performance (NCCL tests) on the actual hardware and network, which often fall short of datasheet peaks. **Model FLOPs utilization** (Chapter 75) summarizes training efficiency; **step-time decomposition** into compute, exposed communication, data loading, synchronization waits and idle time explains it. Measurements should be taken at the real scale and shapes, repeated to estimate variance, and compared with the roofline and α–β predictions; a large gap between prediction and measurement indicates something to investigate (an unfused kernel, a non-overlapped collective, a misconfigured network). Changes are evaluated one at a time, with before-and-after profiles.

## Accelerator choice and cost

Different accelerators (GPU generations, TPUs, other custom chips) differ in peak compute at each precision, memory capacity and bandwidth, interconnect, software ecosystem, availability and price. The right choice depends on the workload's position on the roofline and its scale: memory-bound decoding benefits from bandwidth and capacity per dollar, large-scale training from compute and interconnect, and small-model serving perhaps from CPUs. Comparisons should use measured throughput on the actual workload (tokens per second per dollar, at the latency target) rather than peak specifications, and include software maturity and engineering cost. Lower-precision formats can increase the supported theoretical rate, but realized gains depend on architecture, supported shapes, scaling and conversion overhead, the binding resource and the model's quality constraints. Halving precision does not universally double throughput.

## When communication hides, and why scaling collapses

The worked diagnosis below lists mechanisms; one of them can be reduced to a condition that predicts the collapse. Consider data-parallel training with gradients in BF16 (2 bytes per parameter), tensor parallelism $t$ inside a server, and $n$ data-parallel replicas sharing a fixed global batch of $B$ tokens, so each replica processes $b=B/n$ tokens per step. Per GPU, the compute is $6Pb/t$ FLOPs, of which the backward pass is about two thirds, and a ring all-reduce of the GPU's gradient shard moves about $2\times2P/t$ bytes. At effective compute rate $F$ and network bandwidth $\beta$ per GPU, the all-reduce fits behind the backward pass when

```math
\frac{4P/t}{\beta}\le\frac23\cdot\frac{6Pb/t}{F}\iff b\ge\frac{F}{\beta}.
```

The model size and the tensor-parallel degree cancel: **each replica must process at least $F/\beta$ tokens per step**, the ratio of the GPU's FLOP rate to its network bytes per second. For an effective $4\times10^{14}$ FLOP/s and 50 GB/s, that is 8,000 tokens; behind a 3:1 oversubscribed tier it is 24,000. Fully sharded data parallelism moves about one and a half times the gradient volume per step (parameters gathered in the forward and backward passes, gradients reduce-scattered) and raises the threshold accordingly, and per-layer collectives add a latency term proportional to the number of layers. At fixed global batch, adding GPUs divides $b$; once $b$ falls below the threshold, communication is exposed and the step time stops falling. The remedies follow from the formula: raise $b$ (a larger global batch, if it stays below the critical batch size), raise $\beta$ (keep heavy collectives inside full-bandwidth domains, which is what hybrid sharding does by sharding inside a pod and only all-reducing gradients across pods), or lower the bytes (lower-precision gradients, compression, less frequent synchronization as in DiLoCo, ML Chapter 41).

**Laboratory.** A 200-billion-parameter model with tensor parallelism 8, an effective 400 TFLOP/s per GPU, 50 GB/s per GPU inside 256-GPU pods and one third of that across pods, a fixed global batch of one million tokens, 10 μs per message, and 2% per-GPU jitter in a synchronous step.

```python
# Lab 98.A: when data-parallel communication hides behind compute, and the 64 -> 1,024 GPU scaling collapse.
R98A_P, R98A_L, R98A_TP = 2.0e11, 100, 8          # parameters, layers, tensor parallelism inside a node
R98A_F = 4.0e14                                   # effective FLOP/s per GPU
R98A_BW, R98A_POD, R98A_OVERSUB = 50e9, 256, 3.0  # per-GPU network bytes/s, GPUs per full-bandwidth pod, upper-tier oversubscription
R98A_ALPHA = 10e-6                                # per-message latency (s)

def r98a_step(n_gpus, batch_tokens, mode='fsdp', jitter=0.02):
    n_dp = n_gpus//R98A_TP
    t_comp = 6*R98A_P*batch_tokens/(n_gpus*R98A_F)
    shard_bytes = 2*R98A_P/R98A_TP                # BF16 parameters (or gradients) held per tensor-parallel rank
    bw = R98A_BW if n_gpus <= R98A_POD else R98A_BW/R98A_OVERSUB
    if mode == 'fsdp':        # all-gather (forward), all-gather (backward), reduce-scatter: 3 passes over the shard
        volume, msgs = 3*shard_bytes*(n_dp - 1)/n_dp, 3*R98A_L
        t_comm = volume/bw + msgs*2*np.log2(max(n_dp, 2))*R98A_ALPHA
    else:                     # hybrid sharding: shard inside a pod at full bandwidth, all-reduce gradients across pods
        n_in = min(n_dp, R98A_POD//R98A_TP); n_out = max(n_dp//n_in, 1)
        t_in = 3*shard_bytes*(n_in - 1)/n_in/R98A_BW
        t_out = 2*(shard_bytes/n_in)*(n_out - 1)/n_out/bw if n_out > 1 else 0.0
        t_comm = t_in + t_out + 3*R98A_L*2*np.log2(max(n_in, 2))*R98A_ALPHA
    exposed = max(0.0, t_comm - t_comp)            # communication overlapped with compute where possible
    straggle = t_comp*jitter*np.sqrt(2*np.log(n_gpus))   # expected maximum of per-GPU jitter in a synchronous step
    return t_comp + exposed + straggle, t_comp, t_comm

R98A_B = 1_000_000                                # fixed global batch (tokens)
r98a_base = R98A_B/r98a_step(64, R98A_B)[0]
for r98a_mode, r98a_batch in (('fsdp', R98A_B), ('hybrid', R98A_B), ('hybrid', 4*R98A_B)):
    r98a_ref = r98a_batch/r98a_step(64, r98a_batch, r98a_mode)[0]
    print(f"{r98a_mode:6s}, global batch {r98a_batch/1e6:.0f}M tokens")
    for r98a_n in (64, 256, 1024):
        r98a_t, r98a_c, r98a_m = r98a_step(r98a_n, r98a_batch, r98a_mode)
        print(f"  {r98a_n:5d} GPUs: compute {r98a_c:6.2f} s, communication {r98a_m:6.2f} s, step {r98a_t:6.2f} s, "
              f"throughput x{r98a_batch/r98a_t/r98a_base:5.2f} vs 64 GPUs at 1M (ideal x{r98a_n/64*1:.0f}), "
              f"tokens per replica {r98a_batch/(r98a_n//R98A_TP):8.0f}")
print(f"overlap condition for a ring all-reduce of BF16 gradients: tokens per replica >= F/BW = {R98A_F/R98A_BW:.0f} "
      f"(full bandwidth) or {R98A_F/(R98A_BW/R98A_OVERSUB):.0f} (oversubscribed)")
```

With full sharding across the whole job, going from 64 to 1,024 GPUs gives 5.39 times the throughput instead of 16: each replica's share falls to 7,812 tokens, below the 24,000 needed across oversubscribed links, and communication (8.97 s) exceeds compute (2.93 s). Hybrid sharding, which keeps the parameter traffic inside pods, gives 15.05 times at the same batch; a four-times larger batch with hybrid sharding gives 15.75. The model is coarse (perfect overlap up to the compute time, a fixed latency term, jitter from the Gaussian maximum), but the threshold $b\ge F/\beta$ and the role of oversubscription are the reasoning the worked diagnosis needs.

## Research state, 2023–2026

Read at the level of abstracts and published descriptions: Meta's description of RoCE networks for training at scale (Gangidi et al., SIGCOMM 2024) and Alibaba's HPN (Qian et al., SIGCOMM 2024) document rail-optimized topologies, dual-plane designs and load-balancing choices for collective traffic; Wang et al. (2023) proposed rail-only networks; Hu et al. (2025) analysed NCCL's protocols and algorithms; POLCA (Patel et al., 2023) quantified power oversubscription for language-model inference. Rack-scale NVLink domains (72 GPUs in one domain in the Blackwell generation) and TPU pods with optical circuit switching changed the size of the full-bandwidth domain that layouts can assume, and the Ultra Ethernet specification (2025) targets the transport problems of AI collectives on Ethernet. Open problems are congestion control for synchronized collectives sharing a fabric, multi-datacentre training under power limits, and measuring the effective bandwidth a job actually gets in a shared cluster.

## Worked diagnosis: a 200-billion-parameter model that scales 2.5 times from 64 to 1,024 GPUs

*Situation.* Training runs correctly on 64 GPUs; on 1,024 GPUs, throughput is only 2.5 times higher instead of 16.

*Reasoning.* Decompose step time per rank at both scales. Several mechanisms predict the observed collapse. **Shrinking work per GPU**: with a fixed global batch, each GPU at 1,024 processes one-sixteenth of the tokens it processed at 64, so its compute time per step falls sixteenfold while data-parallel gradient communication per GPU stays the same (a ring all-reduce moves about twice the gradient size per rank regardless of $p$); communication that was hidden behind the backward pass becomes exposed. **Topology**: at 64 GPUs the job may fit in one pod with full bandwidth; at 1,024 it spans oversubscribed upper network tiers, so collectives slow down; if parameters are sharded across all 1,024 GPUs (ZeRO-3), every layer's all-gather crosses the slowest links. **Latency-bound collectives**: per-layer collectives that were bandwidth-bound become latency-bound as messages shrink and $p$ grows. **Stragglers**: with 16 times more GPUs, the probability that some GPU is slow (thermal throttling, a degraded link, a noisy neighbour) in any step rises, and synchronous steps wait for it. **Pipeline bubbles**: if pipeline parallelism was added to fit the model and micro-batches per pipeline fell, the bubble grows. **Data loading**: more readers may saturate storage.

*Measurements.* Per-rank traces of compute, collective entry and exit times (distinguishing ranks that arrive late from collectives that run slowly), NCCL microbenchmarks at the job's scale and placement, per-GPU clock and temperature telemetry, and data-loader wait times.

*Redesign.* Use tensor parallelism within servers and pipeline parallelism across a few servers so that data parallelism, and therefore gradient communication per step, involves fewer, larger messages; shard optimizer states within groups (hybrid sharding) rather than across all ranks; place the job topology-aware, keeping each data-parallel group's ring within pods where possible and using hierarchical collectives; increase the global batch if below the critical batch size, so each GPU has enough work to hide communication; tune bucket sizes; replace or exclude straggling nodes found by per-rank telemetry; and validate with scaling tests at intermediate sizes. The goal is to restore enough computation per GPU and route communication through the fastest links.

## From a profiler trace to a defensible optimization

A roofline is a bound, not a diagnosis. Let useful work be $F$ FLOPs and unavoidable traffic at a selected memory boundary be $Q$ bytes. With sustainable compute rate $P$ and bandwidth $B$, time is at least $\max(F/P,Q/B)$ under that model. The arithmetic intensity $F/Q$ must refer to the *same boundary* as $B$: HBM traffic, shared-memory traffic and network traffic are different quantities. Cache reuse can change HBM traffic without changing source-level array accesses. An instruction counter can include redundant work excluded from the useful-FLOP definition. State these choices before comparing an observed utilization with the bound.

### Separate service time, exposed time and end-to-end time

Suppose a training step has 40 ms of compute and a 15 ms collective. A timeline may show all 15 ms of communication overlapping compute, with no collective on the critical path; adding the two yields an incorrect 55 ms prediction. Conversely, a collective apparently hidden in the trace may slow concurrent kernels through shared network, memory or execution resources. Overlap is not guaranteed free. Compare the complete step before and after enabling overlap, including resource contention and synchronization.

For a dependency graph with task durations $t_v$, the unlimited-resource lower bound is the longest dependency-path sum. Finite GPU resources add scheduling constraints. A kernel speedup affects end-to-end time only if it shortens a binding path or releases a binding resource. If a 10 ms stage contributes only 2 ms of exposed time after overlap, cutting its service time in half cannot automatically save 5 ms from the step. Reconstruct dependencies with events and timestamps rather than subtracting all “communication time” from all “compute time.”

### A numerical kernel trade-off

Consider a fused normalization kernel over 4,096 rows of width 1,024, with float32 inputs and outputs. Ignoring scale/bias and cache effects, the minimum input read and output write is $4096\cdot1024\cdot8=33{,}554{,}432$ bytes, or 32 MiB. If sustainable bandwidth is a hypothetical 800 GB/s, this alone costs at least about 41.9 microseconds. A measured 90-microsecond time is not proof that the arithmetic is inefficient: examine extra passes, launch overhead, low occupancy, strides, spills, and actual cache behavior. The bandwidth number is an illustrative input, not a claim about a particular device.

A fused residual-add and normalization can avoid an intermediate write and read, but also needs the second input and may retain a residual output for backward. Compute the before-and-after byte counts from the actual output contract. If fusion raises per-thread register use enough to spill, local-memory traffic can erase the savings. Tuning a larger tile can lower the number of blocks so far that the device is underfilled. Occupancy is a means of hiding latency, not an objective to maximize regardless of reuse or instruction-level parallelism.

### Communication formulas need a direction convention

In a ring all-reduce on $p$ ranks with payload $S$, each rank sends $2(p-1)S/p$ bytes and receives the same amount. If a quoted bandwidth is one-direction effective payload bandwidth, use the sent-byte expression in the time estimate. If a monitoring dashboard sums transmit and receive bytes, its reported traffic is twice that expression. Confusing the two introduces a factor-of-two error without changing any code. Collective algorithm selection, topology, protocol and overlap determine how closely the model matches the actual trace.

At fixed global batch, increasing data-parallel ranks shrinks per-rank compute while leaving dense gradient payload largely unchanged. At fixed local batch, it increases the global batch and changes optimization. These are different scaling experiments. Report time-to-target-quality when comparing training policies; a larger tokens-per-second number can conceal a worse sample-efficiency or convergence trajectory.

### A measurement protocol with explicit exclusions

Warm up the specific shapes and precision paths, record compilation separately, synchronize around device timings when using host clocks, and use device events to time queued device work under stated stream dependencies. Repeat measurements and inspect the distribution. Reset or retain caches deliberately. Include graph capture, input loading, optimizer steps, communication and checkpointing when the performance claim is about the full training system. Exclude them only when the claim is explicitly about the isolated kernel.

A microbenchmark with one matrix shape, one batch and warm resident weights does not establish production performance across ragged requests, cold starts and tenant contention. For serving, report throughput subject to latency constraints and request mix. A saturated benchmark that drops the hardest requests can look faster while completing less useful work. Cost should be per successful request, valid training token or completed experiment under a stated definition.

Precision is also part of the contract. Lower-bit storage can reduce traffic, but dequantization, scales, unsupported shapes, accumulation precision and fallback kernels can remove the expected speedup. Halving bit width does not universally double realized throughput. Validate model quality and numerical stability at the selected format before estimating a fleet reduction.

**Exercise 98.R1 (bandwidth bound).** A kernel must move 80 MB at a sustainable 400 GB/s. What is its modeled minimum traffic time? **Solution.** Decimal units give $.08/400$ seconds, or 200 microseconds. This ignores launch and dependencies. A faster measured result means the assumed traffic or bandwidth boundary needs inspection, such as cache reuse or an incorrect byte count.

**Exercise 98.R2 (Amdahl with a limit).** A stage accounts for 30% of a serial runtime. A rewrite halves that stage. What is the ideal overall speedup? **Solution.** New normalized runtime is $.7+.3/2=.85$, giving about 1.176 times speedup. This assumes stage fractions remain fixed and no new bottleneck or overhead appears. An overlapping execution graph requires critical-path analysis instead of this serial formula.

**Exercise 98.R3 (precision promise).** An INT8 benchmark is twice as fast as float16, but end-to-end serving improves by only 10%. Give three checkable hypotheses. **Solution.** GEMM may be a small runtime fraction; quantization/dequantization and scales may add overhead; or production shapes may fall back to slower kernels. Also inspect memory-bound decode and communication. Profile both implementations with the same request distribution and quality target rather than assuming the benchmark ratio should transfer.


## Implementation laboratory

The laboratory computes the roofline for common operations, measures matrix-multiply throughput on the CPU as a function of size, and evaluates the α–β model for collectives.

```python
import numpy as np, time

# 1. Roofline for an H100-class accelerator (dense BF16 peak, HBM bandwidth).
peak, bw = 989e12, 3.35e12
ridge = peak / bw
def roofline(name, flops, bytes_):
    I = flops / bytes_
    attain = min(peak, I * bw)
    print(f"{name:42s} intensity {I:8.1f} FLOP/B -> {attain / 1e12:6.1f} TFLOP/s "
          f"({'compute' if I >= ridge else 'memory'}-bound)")
print(f"ridge point {ridge:.0f} FLOP/byte")
b = 2
for N in [128, 512, 1024, 8192]:
    roofline(f"GEMM {N}x{N}x{N}", 2 * N ** 3, b * 3 * N * N)
roofline("decode GEMV 1 x 8192 x 8192 (batch 1)", 2 * 8192 * 8192, b * (8192 * 8192 + 2 * 8192))
roofline("decode GEMM 64 x 8192 x 8192 (batch 64)", 2 * 64 * 8192 * 8192, b * (8192 * 8192 + 2 * 64 * 8192))
roofline("LayerNorm on 4096 x 8192 activations", 8 * 4096 * 8192, b * 2 * 4096 * 8192)
s, d = 8192, 128
roofline("naive attention scores, seq 8192, one head", 4 * s * s * d, b * (3 * s * d + 2 * s * s))
roofline("fused attention (no score matrix in HBM)", 4 * s * s * d, b * 4 * s * d)
```

```python
# 2. Measured matrix-multiply throughput on this machine's CPU as a function of size.
rates = {}
for N in [32, 128, 512, 1024, 2048]:
    A = np.random.rand(N, N).astype(np.float32); B = np.random.rand(N, N).astype(np.float32)
    reps = max(1, int(2e9 / (2 * N ** 3)))
    A @ B
    t = time.perf_counter()
    for _ in range(reps): A @ B
    dt = (time.perf_counter() - t) / reps
    rates[N] = 2 * N ** 3 / dt / 1e9
    print(f"N={N:5d}: {rates[N]:8.1f} GFLOP/s")
print(f"large/small throughput ratio: {rates[2048] / rates[32]:.0f}x (small matrices are overhead- and memory-bound)")
```

```python
# 3. alpha-beta model: ring vs tree all-reduce time across message sizes and ranks.
alpha, beta = 5e-6, 50e9                                     # 5 us latency, 50 GB/s per rank (400 Gb/s)
def ring(S, p): return 2 * (p - 1) * alpha + 2 * (p - 1) / p * S / beta
def tree(S, p): return 2 * np.log2(p) * alpha + 2 * np.log2(p) * S / beta   # simple binary tree, not bandwidth-optimal
for S in [64e3, 4e6, 256e6, 10e9]:
    for p in [64, 1024]:
        r, t = ring(S, p), tree(S, p)
        print(f"S={S/1e6:8.3f} MB, p={p:5d}: ring {r*1e3:9.3f} ms, tree {t*1e3:9.3f} ms -> {'ring' if r < t else 'tree'}")
# Hierarchical all-reduce: 8 GPUs per node on NVLink (450 GB/s), then a ring over nodes.
S, nodes = 10e9, 128
flat = ring(S, nodes * 8)
hier = 2 * (7 / 8) * S / 450e9 + ring(S / 8, nodes) + 2 * (7 / 8) * S / 450e9   # reduce-scatter in node, ring of shards, all-gather in node
print(f"10 GB over 1,024 GPUs: flat ring {flat:.2f} s, hierarchical {hier:.2f} s")
```

The roofline block shows matrix–vector decoding (1 FLOP per byte), normalizations (2) and naive attention (125) below the ridge point of about 295, small matrix multiplications below it, and large ones and fused attention above it. Batching decoding to 64 sequences raises its intensity sixtyfold, to 63, which is still memory-bound: batching helps in proportion to batch size until KV caches and latency limit it. These numbers are the quantitative reason for batching, fusion and FlashAttention. The CPU measurement shows the same pattern on real hardware: throughput rises 27-fold from $32\times32$ to $2048\times2048$ matrices. The α–β block shows trees winning for small messages and for medium messages at large scale, and rings for large messages, and a hierarchical all-reduce that moves most traffic over NVLink taking about 0.13 s for 10 GB on 1,024 GPUs against 0.41 s for a flat ring over the slower network.

## Interview questions with model answers

**"Is decoding compute-bound or memory-bound, and why does it matter?"** Memory-bound: a batch-1 matrix–vector product performs about one operation per byte, hundreds of times below the ridge point; batching, quantization and KV-cache efficiency are therefore the levers.

**"Why does FlashAttention speed up training?"** It avoids writing and reading the $s\times s$ score matrix to HBM by computing attention in tiles held in on-chip memory, turning a memory-bound operation into a compute-bound one and reducing activation memory.

**"How long does an all-reduce of 10 GB take on 1,024 GPUs with 50 GB/s per GPU?"** A ring moves about $2S$ bytes per rank: about 0.4 s in the bandwidth term, plus latency; hierarchical algorithms that use NVLink within servers cut it substantially.

**"Why keep tensor parallelism within a server?"** Its collectives are on the critical path of every layer and need NVLink-class bandwidth; across servers they would dominate step time.

**"GPU utilization is 100% but MFU is 25%. Explain."** Utilization reports that a kernel was running, not that tensor cores were busy; memory-bound kernels, small shapes, unfused operations and launch overhead keep utilization high while useful FLOPs stay low.

## Hard interview questions with worked answers

**Q1 (roofline). "A model's MLP layers run at 70% of peak but the whole step at 35% MFU. Where is the rest?"** In memory-bound and overhead-bound operations: normalizations, activations, residual additions, attention (if not fused), embedding lookups, optimizer steps, and kernel launches, plus exposed communication and data loading. Profile the timeline; fuse elementwise operations, use fused attention and optimizers, compile, overlap communication, and check that tensor shapes are tile-aligned.

**Q2 (MoE). "A mixture-of-experts model's step time is dominated by all-to-all. What do you do?"** Measure load balance across experts (hot experts make some ranks send and receive more); improve balance with load-balancing losses and capacity factors; place expert-parallel groups within high-bandwidth domains (within servers or racks); overlap all-to-all with computation of shared layers; reduce message sizes (lower precision for dispatched activations); and consider fewer, larger experts or expert parallelism of smaller degree.

**Q3 (stragglers). "Step time varies from 1.0 to 1.6 seconds with no change in the workload. Diagnose."** Variable step times in synchronous training usually mean that some rank is occasionally slow. Compare per-rank compute times and collective arrival times: a rank that arrives late indicates local slowness (thermal throttling, a noisy neighbour on shared hosts, data-loader stalls, garbage collection); collectives that are slow for everyone indicate network contention from other jobs or a degraded link. Use GPU telemetry (clocks, temperatures, error counters), NCCL tests on the job's nodes, and placement changes to localize it.

**Q4 (scaling). "How many tokens per data-parallel replica do I need to hide gradient communication?"** At least $F/\beta$: the backward pass takes two thirds of $6Pb/t$ FLOPs at rate $F$, a ring all-reduce of BF16 gradients moves $4P/t$ bytes at $\beta$ per GPU, and $P$ and $t$ cancel. At 400 TFLOP/s effective and 50 GB/s that is 8,000 tokens; behind a 3:1 oversubscribed tier, 24,000; with full sharding about 1.5 times more. In the laboratory, a 200B model on 1,024 GPUs with 7,800 tokens per replica scaled 5.4 times instead of 16 with full sharding and 15 times with hybrid sharding.

**Q5 (network). "All-reduce bandwidth is half of what nccl-tests shows on an idle cluster. What do you check?"** Path imbalance first: collectives are a few large flows, and hashing $n$ flows onto $n$ equal-cost paths leaves about 37% of paths idle and puts several flows on the busiest one, so the collective runs at a fraction of the fabric's capacity; check flow placement, the number of queue pairs, adaptive routing and spraying. Then contention from other jobs crossing the same spine, oversubscription between pods, and rail misplacement.

**Q6 (power). "The datacentre has a fixed power budget. Should we cap GPU power?"** For memory-bound serving (decode), yes: bandwidth does not depend on the compute clock, so a lower cap costs little speed and allows more GPUs in the same power; in the model a 400 W cap kept full decode speed and raised the fleet's throughput by 75% at slightly lower cost per unit of work. For compute-bound training, capping raises total throughput only if more hardware is available and costs more per unit of work, since capital dominates the energy bill.

## Exercises

**Exercise 98.1.** What is the arithmetic intensity of a BF16 matrix multiplication of $4{,}096\times4{,}096$ by $4{,}096\times128$, and is it compute-bound on an H100?

*Solution.* FLOPs $2\times4{,}096\times4{,}096\times128\approx4.3\times10^9$; bytes $2(4{,}096^2+2\times4{,}096\times128)\approx3.6\times10^7$; intensity about 120, below the ridge of about 295, so memory-bound.

**Exercise 98.2.** With $\alpha=10\thinspace\mu\mathrm{s}$ and $\beta=25$ GB/s, at what message size does the bandwidth term of a ring all-reduce over 256 ranks equal its latency term?

*Solution.* $2\times255\times10^{-5}=5.1$ ms equals $2\times(255/256)\times S/(25\times10^9)$, so $S\approx64$ MB.

**Exercise 98.3.** Decoding a 70-billion-parameter model in BF16 at batch size 1 on hardware with 3.35 TB/s: what is the upper bound on tokens per second per device holding all weights, and what batch size reaches the ridge point?

*Solution.* 140 GB per token read gives about 24 tokens per second; batch about 295 would reach the ridge (ignoring KV reads), far beyond what memory allows for long contexts.

**Exercise 98.4.** Why are gradient all-reduces bucketed?

*Solution.* Many small all-reduces are latency-bound and each has fixed overhead; combining them into buckets of tens of megabytes makes them bandwidth-bound and allows overlap with the backward pass.

**Exercise 98.5.** A GPU sustains 800 TFLOP/s on a training workload and has 100 GB/s of network bandwidth. How many tokens per data-parallel replica hide a ring all-reduce of BF16 gradients?

*Solution.* $F/\beta=8\times10^{14}/10^{11}=8{,}000$ tokens; faster GPUs need proportionally faster networks or larger per-replica batches.

**Exercise 98.6.** How many hosts does a three-tier fat tree of 48-port switches connect, and how many switches does it use?

*Solution.* $48^3/4=27{,}648$ hosts and $5\times48^2/4=2{,}880$ switches.

**Exercise 98.7.** Under the model $P=P_s+(P_{\max}-P_s)f^3$ with $P_s=100$ W and $P_{\max}=700$ W, what clock does a 550 W cap allow?

*Solution.* $f=(450/600)^{1/3}\approx0.91$ of full clock, for 79% of full power.

## Fundamentals and follow-up

### Device and network bottlenecks

**Fundamentals.** Workers each send 1 GB of data over links with usable throughput 10 GB/s. What lower bound does link transfer alone give for each worker?

**Follow-up.** Compute takes 180 ms and communication takes 100 ms. Give the possible combined times for complete overlap and no overlap. How would you measure actual overlap?

### Worked solutions

**Fundamentals.** It takes at least $1/10=0.1$ seconds if the rate is sustained and independent of other traffic.

**Follow-up.** With complete overlap, the critical duration is $\max(180,100)=180$ ms. Serial execution takes 280 ms. Collect a synchronized timeline of kernel and communication events on each worker. Measure where dependencies delay computation and inspect shared network links for contention.

## Further reading

Samuel Williams, Andrew Waterman and David Patterson, "Roofline: an insightful visual performance model for multicore architectures" (CACM 2009). Tri Dao et al., "FlashAttention" (NeurIPS 2022) and "FlashAttention-2" (2023). Rajeev Thakur, Rolf Rabenseifner and William Gropp, "Optimization of collective communication operations in MPICH" (2005), for the α–β analysis. NVIDIA, NCCL documentation and NCCL tests; H100 and DGX system architecture documents. Jacob Austin et al., "How to scale your model" (Google DeepMind, 2025), a systems view of TPU and GPU scaling. Deepak Narayanan et al. (2021) on Megatron-LM placement. Chapters 38–39, 42 and 46 develop GPU programming, parallelism and hardware-aware design.

*Added for the theory sections (November 2026):* Al-Fares, Loukissas and Vahdat, "A scalable, commodity data center network architecture" (SIGCOMM 2008); Hopps, RFC 2992 (2000), equal-cost multipath; Gangidi et al., "RDMA over Ethernet for distributed training at Meta scale" (SIGCOMM 2024); Qian et al., "Alibaba HPN: a data center network for large language model training" (SIGCOMM 2024); Wang et al., "Rail-only" (2023, arXiv:2307.12169); Hu et al., "Demystifying NCCL" (2025, arXiv:2507.04786); Patel et al., "POLCA: power oversubscription in LLM cloud providers" (2023, arXiv:2308.12908); Barroso, Hölzle and Ranganathan, *The Datacenter as a Computer* (3rd edition, 2018).

**Primary course material (Appendix E).** [D02: Machine Learning Systems, Volume II: Scaling Machine Learning Systems (preview)](source:D02); [D04: CMU 10-414/714 Deep Learning Systems: Algorithms and Implementation, Fall 2026 slides](source:D04); [D05: MIT 6.5940 TinyML and Efficient Deep Learning Computing, Fall 2024 slides](source:D05); [D10: Large-model training systems](source:D10).
