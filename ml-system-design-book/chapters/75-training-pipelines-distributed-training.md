# Training pipelines and distributed training systems

Suppose a training run stops halfway through the night. You have the model weights, a partially written checkpoint and an input worker that read several batches ahead. Which update can you safely run next? Your answer depends on what the checkpoint committed and which records actually contributed to an optimizer update.

The same accounting helps before a failure. Count the memory each worker must hold, the work it performs, and the data or gradients it exchanges. A design for continuous retraining and one for a large pretraining job use many of the same tools, but they make different demands on recovery time and capacity.

## The continuous-training pipeline

A production model is not trained once. It is retrained as data accumulates and the world changes, by a pipeline that runs without manual steps (Figure 75.1). The stages are: **data validation** of the new training snapshot (volume, schema, label prevalence, feature distributions, Chapter 72); **training**, from scratch or warm-started from the previous model; **offline evaluation** against fixed gold sets and recent held-out data, compared with the current production model and with guardrail metrics by slice; **registration** of the artifact with its lineage (data snapshot, code version, configuration, metrics); and **release** through shadow, canary and ramp (Chapter 76). Each stage can stop the pipeline. A training job that silently consumes a broken dataset and publishes a broken model is the worst outcome, and the gates exist to make it impossible.

![Figure 75.1. A continuous-training pipeline. Every stage can stop the pipeline; registration records lineage; release is a separate, gated process. Production logs feed the next snapshot.](../diagrams/sd-continuous-training.pdf)

**Retraining cadence** is chosen from four quantities: how fast the data distribution drifts (measured by the decay of a fixed model's quality over time on later data), how quickly labels mature (a model cannot be fresher than its labels, Chapter 72), how much a retraining costs, and how risky each release is. Plotting the online or offline quality of a frozen model against its age gives the decay curve; if quality falls by 1% per week, weekly retraining loses at most about 1% relative to continuous retraining, and the cost of more frequent retraining can be compared with that loss. Typical cadences are daily or more frequent for recommendation and ads, where content and behaviour change quickly; weekly to monthly for fraud and risk models, where labels mature slowly; and rarely for perception models, whose input distribution is stable.

### The optimal retraining interval

The cadence trade-off has the same structure as the checkpoint interval derived later in this chapter, and the same square-root answer. Suppose a frozen model's excess loss grows linearly with its age at rate $g$ per day (measured from the decay curve), labels mature $D$ days after the events they describe, and each retraining costs $C$, expressed in the same units as excess loss summed over a day (compute, review time and release risk converted to loss-equivalents). A model retrained every $T$ days is deployed already $D$ days behind its data and then ages uniformly over $[0,T)$, so its average excess loss is $g\thinspace(D+T/2)$ plus a constant for the error it has even when fresh. The cost per day is

```math
\frac CT+g\Big(D+\frac T2\Big),\qquad T^\star=\sqrt{\frac{2C}{g}} ,
```

at which the two variable terms are equal. The label delay $D$ adds a cost that no cadence removes, which is why fast adaptation must come from features and state (Chapter 68). The formula also says how the cadence should change: four times faster drift halves the optimal interval; a retraining that becomes four times cheaper (through warm starts or smaller incremental updates) also halves it. Linear decay is the first-order model; when the decay curve bends (fast initial decay from seasonality, slow drift afterwards) the same marginal argument applies to the measured curve: retrain when the loss accumulated since the last retraining exceeds the cost of retraining.

The laboratory makes the weights of a 20-feature linear model drift as a random walk with step 0.02 per day, so the theory predicts an excess error that grows by $d s^2=0.0080$ per day; averaged over 20 trained models, the measured growth is 0.0084 per day. With a retraining cost of 0.1, the optimal interval is $\sqrt{2\times0.1/0.008}=5.0$ days. Simulating 360 days for each cadence gives total costs of 0.1482, 0.0905, 0.0853, 0.0884, 0.1100 and 0.1634 per day for retraining every 1, 3, 5, 7, 14 and 28 days, with the minimum at five days.

```python
import numpy as np, math
# Retraining cadence. The true weights of a linear model drift as a random walk, so a model's excess
# squared error grows linearly with its age. Retraining every T days costs C (in the same units, per
# retraining); labels mature D = 2 days after the events. Average cost per day ~ C/T + g (D + T/2 + const).
rc_rng = np.random.default_rng(7501)
d, s, days, per_day, window, D = 20, 0.02, 400, 500, 7, 2
W = np.cumsum(rc_rng.normal(0, s, (days, d)), axis=0) + rc_rng.normal(0, 1, d)
X = rc_rng.normal(size=(days, per_day, d)); Y = np.einsum('tnd,td->tn', X, W) + rc_rng.normal(0, 1, (days, per_day))
def rc_fit(t):                                            # train on the last `window` days with mature labels
    lo = max(0, t - D - window); Xs = X[lo:t - D].reshape(-1, d); Ys = Y[lo:t - D].reshape(-1)
    return np.linalg.lstsq(Xs, Ys, rcond=None)[0]
def rc_excess(T, start=40):
    out, w = [], None
    for t in range(start, days):
        if (t - start) % T == 0: w = rc_fit(t)
        out.append(np.sum((w - W[t]) ** 2))               # excess squared error for unit-variance features
    return np.mean(out)
ages = np.arange(0, 30, 5)
curve = np.mean([[np.sum((rc_fit(t) - W[t + a]) ** 2) for a in ages] for t in range(50, 350, 15)], axis=0)
print("excess error by model age, averaged over 20 models:", ", ".join(f"{a} d: {v:.3f}" for a, v in zip(ages, curve)),
      f"; fitted slope {np.polyfit(ages, curve, 1)[0]:.4f} per day")
g = d * s ** 2                                            # predicted growth per day: E||W_t+a - W_t||^2 = d s^2 a
C = 0.1                                                   # cost of one retraining, in excess-error-days
print(f"predicted growth g = d s^2 = {g:.4f} per day; optimal interval sqrt(2C/g) = {math.sqrt(2 * C / g):.1f} days")
for T in [1, 3, 5, 7, 14, 28]:
    e = rc_excess(T)
    print(f"retrain every {T:2d} days: mean excess error {e:.4f}, plus retraining cost {C / T:.4f}, total {e + C / T:.4f}")
```

### Release gates are statistical tests

Each automatic gate (a metric must not regress by more than a margin on an evaluation set) is a hypothesis test with a false-alarm rate and a power, and a pipeline with many gates inherits their combined error. If $k$ independent gates each block a model that is truly fine with probability $\alpha$, the pipeline blocks it with probability $1-(1-\alpha)^k$: 0.05 for one gate, 0.23 for five and 0.64 for twenty at $\alpha=0.05$. A Bonferroni threshold of $\alpha/k$ per gate keeps the family-wise rate near $\alpha$ (0.049 for five or twenty gates in the laboratory below), at the cost of power; gates on correlated metrics block less often than the independent formula predicts. The power side sets the size of each evaluation set: to detect a regression $\delta$ in a metric whose per-example paired difference has standard deviation $\sigma$, with one-sided level $\alpha$ and power $1-\beta$, the gate needs about $n\approx(z_{1-\alpha}+z_{1-\beta})^2\sigma^2/\delta^2$ examples (Chapter 74 shows why the paired $\sigma$ is the relevant one). A pipeline that retrains daily and blocks good models a quarter of the time trains people to override its gates, so the false-block rate is an operational requirement, not a statistical nicety.

**Warm starting versus training from scratch.** Warm-starting from the previous model's weights and training on recent data is cheap and keeps the model close to its predecessor, which reduces release risk, but errors accumulate across generations and the model can drift away from what a fresh training run would produce. Periodic from-scratch training on a long window resets accumulated drift and validates that the full pipeline still works. **Incremental or online training** updates a recommender continuously from the event stream, sometimes within minutes, with the parameter updates published to serving periodically; it adapts quickly (new items' embeddings become useful within minutes) but must handle delayed labels, the instability of training on a non-stationary stream, and feedback loops, and it requires strong guards: validation of each update on recent data, rollback, and limits on how far parameters can move. Systems such as ByteDance's Monolith combine online training of embeddings with collisionless hash tables and periodic parameter synchronization to serving. **Catastrophic forgetting** under continual training is mitigated by mixing replayed older data with new data (Chapter 72).

**Reproducibility** requires recording everything that determines a model: data snapshot identifiers, feature definitions, code and dependency versions, configuration, random seeds, hardware type and the number of workers. Exact bitwise reproducibility of distributed training is often impractical, because floating-point addition is not associative and reduction order varies with the number of workers and with non-deterministic kernels, so the practical goal is statistical reproducibility: a rerun lands within the run-to-run variance, which should itself be measured by training with several seeds. **Experiment tracking** stores configurations, metrics over time, and artifacts for every run, so that results can be compared and audited.

**Hyperparameter tuning** is a service in its own right for large organizations: it schedules many trials, uses Bayesian optimization or successive halving (Hyperband) to stop poor trials early, and records results. At large scale, tuning every model from scratch is unaffordable, so teams rely on hyperparameters that transfer across scales (with parameterizations such as μP designed for this) and tune on small proxies.

## Memory: what must fit

Training a model with $P$ parameters using Adam in mixed precision stores 16-bit parameters and gradients (2 bytes each), plus a 32-bit master copy of the parameters and two 32-bit optimizer moments (12 bytes): about **16 bytes per parameter** of model state, before activations. A 100-billion-parameter model needs 1.6 TB of model state, twenty 80 GB accelerators' worth, before a single activation is stored. **Activations** saved for the backward pass grow with batch size, sequence length, hidden size and depth; for a transformer layer with hidden size $h$, sequence length $s$, micro-batch $b$ and $a$ heads, they take roughly $sbh(34+5as/h)$ bytes in 16-bit precision without recomputation (Korthikanti et al., 2022), the second term being the attention scores, which FlashAttention avoids storing (Chapter 39). **Activation checkpointing** stores only some activations and recomputes the rest during the backward pass, trading about a third more computation for a large memory reduction. Temporary buffers, communication buffers and allocator fragmentation consume the remainder; a job that fits on paper often runs out of memory in practice because of fragmentation and peak transient allocations, which is why memory planning keeps headroom.

### Practice budgeting sharded state and a live peak

A training run has 1.6 TB of persistent weights, gradients and optimizer state in decimal units. Ideal sharding across 64 devices gives 25 GB per device. The device does not run with only those persistent bytes. Suppose its largest live gather adds 14 GB, activations take 40 GB, and kernels and communication need another 5 GB of temporary storage while those tensors overlap. The estimated peak is 84 GB, so the configuration exceeds an 80 GB budget despite its small persistent share. If a design gathers two layers in advance, include both when they overlap. Compare after changing one policy, such as limiting prefetch depth or recomputing activations, and measure the resulting step time.

A profiler trace records 50 ms for forward computation, 100 ms for backward, and 80 ms for communication. If all three run serially the step takes 230 ms. If communication can overlap entirely with backward computation, the lower bound is $50+\max(100,80)=150$ ms in this simple schedule. If gradient buckets are ready only late in the backward pass, some communication remains exposed. Place the actual bucket start and finish times on the same timeline before using the 150 ms figure.

## Choosing a parallelism strategy

The decision follows a sequence of questions, each answered by memory and communication arithmetic.

**Does the model state fit on one accelerator with a useful micro-batch?** If so, use **data parallelism** (DDP): every worker holds a full replica, processes a different slice of the batch, and gradients are averaged by an all-reduce after the backward pass. Data parallelism is mathematically equivalent to large-batch training on one device (up to floating-point reduction order), simple, and efficient when the gradient all-reduce can be overlapped with the backward computation.

The all-reduce is implemented as a **ring** (or tree) so that no worker is a bottleneck. In a ring all-reduce of $S$ bytes over $N$ workers, implemented as a reduce-scatter followed by an all-gather, each worker sends and receives $2\frac{N-1}{N}S$ bytes, so the time is approximately

```math
T_{\text{all-reduce}}\approx 2\thinspace\frac{N-1}{N}\thinspace\frac{S}{B}+2(N-1)\thinspace\alpha,
```

with per-worker bandwidth $B$ and per-step latency $\alpha$. The bandwidth term is nearly independent of $N$, which is why data parallelism scales; the latency term grows with $N$, which is why small messages are bucketed into large ones and why tree or hierarchical algorithms are used at large scale. Gradients are grouped into **buckets** and each bucket's all-reduce starts as soon as its gradients are ready during the backward pass, so communication overlaps with the remaining computation; if the backward pass takes longer than the communication, the communication is hidden.

**Does model state not fit, but each layer does?** Shard the model state across data-parallel workers with **ZeRO** or **FSDP** (Chapter 41). ZeRO stage 1 shards optimizer states, stage 2 also gradients, stage 3 also parameters; FSDP is the PyTorch implementation of the stage-3 idea. Parameters are all-gathered layer by layer just before use and discarded after, and gradients are reduce-scattered, so model-state memory per worker falls to about $16P/N$ while communication rises to about 1.5 times that of DDP. Sharding over all workers of a very large job makes every all-gather span the whole cluster, so in practice sharding is done within groups (hybrid sharding) and replicated across groups.

**Does a single layer, or the activations of one micro-batch, not fit, or is the per-worker batch too small to use data parallelism efficiently?** Use **tensor parallelism** (Chapter 42), which splits the matrices of each layer across devices: column-parallel then row-parallel linear layers need one all-reduce of activations per block in the forward pass and one in the backward pass. Because these communications happen inside every layer and cannot be easily overlapped, tensor parallelism needs the highest bandwidth available and is kept within a server's NVLink domain, typically 8 devices.

**Is the model too deep to fit even with tensor parallelism within a server?** Use **pipeline parallelism**, which assigns consecutive groups of layers to different devices and passes activations between them. A naive pipeline leaves most devices idle; splitting the batch into $m$ micro-batches and scheduling them (GPipe, 1F1B, interleaved schedules) fills the pipeline except for a **bubble**, whose fraction for $p$ stages is

```math
\frac{p-1}{m+p-1}.
```

With $p=8$ stages and $m=32$ micro-batches, the bubble is $`7/39\approx18\%`$; interleaving virtual stages reduces it further. Pipeline communication is point-to-point and small (one activation tensor per micro-batch per stage boundary), so pipeline stages can span servers over slower networks. Stages must be balanced, since the slowest stage sets the pace.

**Are sequences so long that activations for one sequence do not fit?** Use **context (sequence) parallelism**, which splits the sequence dimension across devices and exchanges keys and values (ring attention) or redistributes heads (all-to-all, as in Ulysses). **Is the model a mixture of experts?** Use **expert parallelism**, placing different experts on different devices and routing tokens with all-to-all exchanges (Chapter 20).

These dimensions compose into **3D or 4D parallelism**: tensor parallelism within a server, pipeline parallelism across servers, data parallelism (often sharded) across pipeline replicas, plus context or expert parallelism as needed. The product of the degrees equals the number of devices. The layout is chosen so that the most communication-intensive dimension uses the fastest links, and checked by computing per-device memory and the fraction of step time spent communicating.

## Sparse recommendation training

Recommendation models invert the shape of language models: their dense layers are small, while their **embedding tables** hold billions of rows and terabytes of parameters. Each example touches only a few rows, so the tables are model-parallel and the dense layers data-parallel (**hybrid parallelism**, as in DLRM). Tables are sharded **table-wise** (whole tables on different devices, simple but unbalanced), **row-wise** (rows of one table split across devices, balancing large tables), or **column-wise** (embedding dimensions split, balancing lookups at the cost of an extra gather). In each step, workers send the IDs in their batches to the devices that own the rows (an all-to-all), receive the embeddings, run the dense layers, and send gradients back in another all-to-all. **Hot rows** (popular items, common feature values) concentrate lookups on a few devices; caching hot rows on every device, or replicating them, balances load. Sharding planners search over placements using cost models of lookup volume and memory.

**Balancing the placement.** Placing tables on devices is a makespan problem: assign items with loads (lookups per step, or bytes) to $m$ devices to minimize the largest device load. It is NP-hard in general, but the greedy **longest-processing-time** rule (sort tables by load and give each to the currently least-loaded device) is within a factor $4/3-1/(3m)$ of the optimum (Graham, 1969). The bound has a precondition that matters for embedding tables: if one table's load exceeds the average device load, no assignment of whole tables can be balanced, and the table must be split row-wise (or column-wise) before placement. Popularity within a table adds a second lever: lookups follow a heavy-tailed distribution over rows, so caching the hottest rows on every device absorbs a large share of lookups with little memory. The laboratory draws 64 tables with Pareto-distributed loads for 8 devices; the largest table carries 2.46 times the average device load. Random placement gives a maximum device load 3.17 times the mean; greedy placement 2.46, set by the largest table; greedy placement after splitting every table above half the average device load 1.007. With lookups following a Zipf law with exponent 1.05 over ten million rows, caching the hottest 0.1%, 1% and 10% of rows serves 68.4%, 80.1% and 90.6% of lookups.

```python
# Placing 64 embedding tables on 8 devices. Table loads (lookups per step) are heavy-tailed.
# Greedy LPT: sort tables by load and give each to the least-loaded device; its makespan is at most
# (4/3 - 1/(3m)) times the optimum. A table larger than the average device load must be split row-wise.
ep_rng = np.random.default_rng(7503)
loads = np.sort(ep_rng.pareto(1.2, 64) + 1)[::-1] * 100
m = 8; avg = loads.sum() / m
def ep_random():
    dev = ep_rng.integers(0, m, len(loads)); return np.bincount(dev, loads, m).max() / avg
def ep_lpt(items):
    dev = np.zeros(m)
    for x in sorted(items, reverse=True): dev[np.argmin(dev)] += x
    return dev.max() / avg
split = []
for x in loads:                                          # row-wise split tables above half a device's average load
    k = int(np.ceil(x / (avg / 2))); split += [x / k] * k
print(f"largest table {loads[0] / avg:.2f} x the average device load; random placement max/mean "
      f"{np.mean([ep_random() for _ in range(200)]):.2f}; LPT {ep_lpt(loads):.2f}; LPT after row-wise splits {ep_lpt(split):.3f}")
# Caching hot rows: lookups follow Zipf(1.05) over 10 million rows; a per-device cache of the C hottest rows
# absorbs the share sum_{i<=C} i^-s / sum_{i<=N} i^-s of lookups.
N = 10_000_000; zipf_w = np.arange(1, N + 1, dtype=float) ** -1.05; total = zipf_w.sum()
for C in [10_000, 100_000, 1_000_000]:
    print(f"cache of the {C:>9,} hottest rows ({C / N:.1%} of the table) serves {zipf_w[:C].sum() / total:.1%} of lookups")
```

Historically, such models were trained with **parameter servers**: workers pull the parameters they need and push sparse gradient updates, often **asynchronously**, so that slow workers do not stall the others. Asynchronous training tolerates stragglers and heterogeneous hardware, but gradients are computed from stale parameters, which slows convergence and can destabilize training; staleness bounds and learning-rate adjustments mitigate this. Modern accelerator clusters favour synchronous training with collectives for the dense parts, while embedding updates may remain partly asynchronous in very large systems.

**How much staleness a learning rate tolerates.** The cost of stale gradients can be derived on the simplest possible model. On a quadratic with curvature $h$, synchronous gradient descent $x_{t+1}=x_t-\eta hx_t$ converges if and only if $\eta h<2$. If each update uses a gradient computed $\tau$ steps earlier, $x_{t+1}=x_t-\eta h\thinspace x_{t-\tau}$, a linear recurrence with characteristic polynomial $z^{\tau+1}-z^\tau+\eta h$. It is stable while all roots lie inside the unit circle, and the boundary is reached when a root $z=e^{i\omega}$ satisfies $\eta h=z^\tau(1-z)$. Taking the modulus gives $\eta h=\lvert1-e^{i\omega}\rvert=2\sin(\omega/2)$; requiring the right side to be real and positive gives $\tau\omega+(\omega-\pi)/2=0$, so $\omega=\pi/(2\tau+1)$ and

```math
\eta h<2\sin\frac{\pi}{2(2\tau+1)}\approx\frac{\pi}{2\tau+1}\quad\text{for large }\tau .
```

A staleness of one step halves the largest stable step size (from 2 to 1), and in general the stable step size falls like $1/\tau$. With $N$ asynchronous workers the typical staleness is about $N-1$ updates, so the learning rate must shrink roughly in proportion to the number of workers, which cancels much of the parallel speed-up for the dense parameters; this is the mechanism behind the convergence results that degrade with the delay (for example, Agarwal and Duchi, 2011) and behind the practice of keeping dense layers synchronous. Sparse embedding rows are touched rarely by any one worker, so their effective staleness per row is small, which is why asynchronous updates survive for embeddings. The laboratory finds the largest stable $\eta h$ by bisection on the roots of the characteristic polynomial: 2.0000, 1.0000, 0.6180, 0.3473, 0.1845 and 0.0952 for staleness 0, 1, 2, 4, 8 and 16, equal to the formula in every case.

```python
# Gradient descent with a gradient that is tau steps stale, on a quadratic with curvature h:
# x_{t+1} = x_t - eta h x_{t-tau}. Stable iff eta h < 2 sin(pi / (2 (2 tau + 1))).
def ds_stable(eta_h, tau):
    c = np.zeros(tau + 2); c[0] = 1.0; c[1] -= 1.0; c[-1] += eta_h      # z^{tau+1} - z^tau + eta h = 0
    return np.max(np.abs(np.roots(c))) < 1 - 1e-12
for tau in [0, 1, 2, 4, 8, 16]:
    lo, hi = 0.0, 4.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ds_stable(mid, tau) else (lo, mid)
    print(f"staleness {tau:2d}: largest stable eta*h {lo:.4f}, formula {2 * math.sin(math.pi / (2 * (2 * tau + 1))):.4f}")
```

## The input pipeline

An accelerator that waits for data is wasted. The input pipeline reads training data from storage, decodes and transforms it, batches it, and transfers it to the device, and its throughput must exceed the accelerators' consumption. **Sharding** assigns disjoint portions of the dataset to workers; **deterministic shuffling** with a seed per epoch makes order reproducible and avoids two workers reading the same examples; **prefetching** prepares the next batches while the current one trains; **pinned host memory** enables asynchronous copies to the device. For language models, documents of different lengths are **packed** into fixed-length sequences to avoid padding waste, with attention masks or position resets so that packed documents do not attend to each other (Chapter 18). For variable-length inputs that cannot be packed, bucketing by length reduces padding. Data loading bottlenecks show up as accelerators idling at the start of each step; profiling the time between steps finds them. Streaming datasets from object storage at scale requires large sequential reads, many parallel readers, and local caching; random access to small files is slow on object storage.

**Sizing the prefetch buffer.** The input pipeline and the accelerator form a producer–consumer pair with a finite buffer, and two regimes follow. If the loader is slower on average than a training step, no buffer helps: the accelerator idles at least a fraction $1-T_{\text{step}}/\mathbb E[T_{\text{load}}]$ of the time, and the fix is more loader throughput (more workers, cheaper decoding, caching preprocessed data). If the loader is faster on average, stalls come only from its variability, and a buffer of a few batches absorbs fluctuations: the stall fraction falls quickly with buffer depth, faster when the loader's mean is well below the step time. The laboratory uses a step time of 1.0 and log-normal loading times with a coefficient of variation of 0.5. With a mean loading time of 0.80, the stall fraction is 0.079 without prefetching, 0.013 with one batch, 0.003 with two and zero with four. With a mean of 0.95 it is 0.137, 0.051, 0.026, 0.010 and 0.002 for buffers of 0, 1, 2, 4 and 8 batches. With a mean of 1.05 it falls only to 0.048 with eight batches, the throughput bound $1-1/1.05=0.048$.

```python
# The input pipeline as a producer-consumer queue. The accelerator consumes one batch per 1.0 time unit;
# the loader produces batches with log-normal times. With a prefetch buffer of k batches, the accelerator
# stalls only when the buffer is empty.
ip_rng = np.random.default_rng(7504)
def ip_stall(mean_prod, k, cv=0.5, n=100_000):
    sig = math.sqrt(math.log(1 + cv ** 2)); prod = ip_rng.lognormal(math.log(mean_prod) - sig ** 2 / 2, sig, n)
    ready = np.empty(n); consume_start = np.empty(n); t_prod = 0.0
    for i in range(n):
        # the loader may run ahead by at most k + 1 batches (k in the buffer, one being consumed)
        start = t_prod if i <= k else max(t_prod, consume_start[i - k - 1])
        t_prod = start + prod[i]; ready[i] = t_prod
        consume_start[i] = max(ready[i], consume_start[i - 1] + 1.0 if i else ready[i])
    total = consume_start[-1] + 1.0 - consume_start[0]
    return 1 - n / total
for mean_prod in [0.8, 0.95, 1.05]:
    print(f"loader mean {mean_prod:.2f} per batch: stall fraction with prefetch 0, 1, 2, 4, 8 = " +
          ", ".join(f"{ip_stall(mean_prod, k):.3f}" for k in [0, 1, 2, 4, 8]))
# Release gates as tests: k independent gates, each with a 5% chance of blocking a good model.
for k in [1, 5, 20]:
    print(f"{k:2d} gates at 5% each: probability of blocking a model that is truly fine {1 - 0.95 ** k:.2f}; "
          f"with Bonferroni (5%/{k} per gate) {1 - (1 - 0.05 / k) ** k:.3f}")
```

## Measuring efficiency

**Model FLOPs utilization** (MFU) is the ratio of the useful floating-point operations per second the model performs (counting only the FLOPs the model mathematically requires, about $6P$ per token for a dense transformer plus attention) to the hardware's peak. **Hardware FLOPs utilization** (HFU) counts all executed FLOPs, including recomputation from activation checkpointing, and is therefore higher. Well-tuned large-scale dense transformer training reaches MFU of roughly 35–55% on current accelerators. "GPU utilization" as reported by monitoring tools only measures whether a kernel was running, not whether the tensor cores were busy, so a GPU can show 100% utilization while doing little useful work, and memory can be full while compute is idle.

**Step-time decomposition** is the main diagnostic. For each step, measure time spent in forward and backward computation, exposed communication (not overlapped), optimizer step, data loading, pipeline bubbles, and synchronization waiting for the slowest rank. Amdahl's law (Chapter 69) then bounds what each optimization can achieve. **Throughput** in tokens or examples per second, multiplied by the hours of a run and the cost per accelerator-hour, gives the cost of training, to which must be added failed runs, evaluation, data processing and the debugging time of engineers.

## Failures and checkpointing at scale

Large jobs fail frequently because a synchronous job fails when any of its components fails. If a component fails independently with mean time between failures $M_1$, a job using $N$ components has mean time between failures about $M_1/N$. Meta reported 419 unexpected interruptions during a 54-day period of Llama 3 pretraining on 16,384 GPUs, about one every three hours, most attributed to hardware (GPUs, memory, network). At that rate, a job that loses all progress since its last checkpoint at each failure must checkpoint often, and must restart quickly.

The trade-off between checkpointing too often (time spent writing) and too rarely (work lost at each failure) has a classic answer. If writing a checkpoint takes $\delta$ seconds and failures arrive at rate $1/M$, checkpointing every $\tau$ seconds wastes a fraction of time of approximately

```math
\frac{\delta}{\tau}+\frac{\tau}{2M}
```

(the checkpoint overhead plus, on average, half an interval of lost work per failure, ignoring restart time). Minimizing over $\tau$ gives the **Young–Daly** interval

```math
\tau^\star\approx\sqrt{2\thinspace\delta\thinspace M},
```

with total waste about $\sqrt{2\delta/M}$. With $\delta=60$ s and $M=3$ hours, $\tau^\star\approx\sqrt{2\times60\times10{,}800}\approx1{,}140$ s, about 19 minutes, and the waste is about 10%; restart time adds to it. Reducing $\delta$ is therefore valuable: **asynchronous checkpointing** copies state to host memory quickly and writes it to storage in the background, so the training-visible cost is the copy, not the write. **Sharded checkpoints** have each worker write its own shard in parallel, which uses the aggregate bandwidth of the storage system. Checkpoints must include optimizer state (Adam's moments), learning-rate scheduler and data-loader state, and random-number-generator states, or the resumed run will not continue the original trajectory. **Resharding** converts a checkpoint saved with one parallel layout to another, which is needed when a job restarts with a different number of devices. **Training and inference checkpoints** differ: inference needs only the weights, possibly converted to another precision and layout.

The first-order formula above ignores restart time, failures during checkpointing and recovery, and the fact that the failure rate grows with the number of devices. Chapter 43 derives Daly's exact expected completion time for exponential failures with restart, shows how lost time scales with cluster size, derives the optimum for two-level checkpointing (fast in-memory snapshots plus slower persistent ones) and sizes hot-spare pools as a Poisson tail; those derivations should be used for any design above a few hundred accelerators. The quantity they optimize is **goodput**: the fraction of allocated accelerator time that produces training progress that is kept, after subtracting checkpoint overhead, lost work since the last checkpoint, restart and rescheduling time, and stalls. Kokolis et al. (2024) call the training-time part of it the effective training time ratio, fit a failure model to eleven months of data from two large research clusters (four million jobs) to project mean time to failure at larger scales, and use it to estimate how software mitigations change the ratio (from the paper's abstract).

### Practice with an interrupted checkpoint

A 100-billion-parameter model saves BF16 weights and two FP32 Adam moment arrays. The runtime also keeps a separate FP32 master weight copy. The weight shard total is $100\cdot10^9\cdot2=200$ GB. The moments add $2\cdot100\cdot10^9\cdot4=800$ GB. If the restart format also saves master weights, the payload becomes $1.4$ TB before metadata and any other state. A format saving just the FP32 master weights plus moments totals $1.2$ TB and can regenerate the BF16 copies. A BF16 inference export is about 200 GB before format overhead. At a sustained aggregate write rate of 20 GB/s, the 1.4 TB training payload takes at least 70 seconds of storage transfer. Copying it to host memory asynchronously can hide some of that interval, but cannot make the persistent checkpoint available before the writes finish.

Suppose two of four rank shards have been written when a node dies. Keep the previous complete checkpoint as the recovery point. Publish a manifest for the new step only after every shard and its metadata are durable and verified. Readers load a manifest for one step and reject missing or mismatched shards. Include the optimizer step, scheduler, random-number state and committed input position. To test, interrupt a tiny training run during shard writing and compare the resumed updates and example IDs with an uninterrupted reference under the same runtime and layout. If changing the rank count changes the input order or reductions, compare against the intended restart contract instead of promising identical bits.

Beyond checkpointing, large jobs reduce the cost of failures with **hot spares** (idle nodes that replace failed ones without rescheduling), **fast failure detection** (health checks, collective-operation timeouts, and per-rank heartbeats that distinguish a dead rank from a slow one), **automated restarts**, and **elastic training**, which continues with fewer workers. Silent data corruption, an accelerator that computes wrong results without crashing, is the most insidious failure at scale; detecting it requires checks such as comparing redundant computations or monitoring for anomalous gradient norms per rank.

### Resume after prefetching has run ahead

A training run updates its parameters once for each pair of batches. At its last complete update it had consumed batches 0 through 5. An input worker has already fetched batches 6 and 7 into a queue, but their gradients have not contributed to any update. The checkpoint must resume with batch 6. Saving the next fetch position, 8, would skip two batches. Starting from the previous optimizer boundary, 4, would apply batches 4 and 5 twice.

One simple checkpoint contract saves only at an optimizer boundary. Record the model and optimizer states after the update, the learning-rate schedule position, random state, and the input position for the next unconsumed batch. Commit a manifest only after the referenced state files are complete. On resume, discard uncommitted prefetched work and reconstruct the same next batches from the saved sampler state. With multiple workers, record the logical positions needed to reproduce their combined input. If you also allow checkpoints during accumulation, you must preserve the partial gradients or replay that accumulation window from its beginning with the same states.

```python
def run_updates(batches, position, state):
    while position + 1 < len(batches):
        gradient = sum(batches[position:position + 2])
        momentum, parameter = state
        momentum = momentum / 2 + gradient
        state = (momentum, parameter - momentum)
        position += 2
    return state

batches = list(range(10))
initial = (0, 0)
saved = run_updates(batches[:6], 0, initial)
uninterrupted = run_updates(batches, 0, initial)
assert run_updates(batches, 6, saved) == uninterrupted
assert run_updates(batches, 8, saved) != uninterrupted
assert run_updates(batches, 4, saved) != uninterrupted
```

The scalar example preserves an optimizer state that depends on previous batches, then checks the result against uninterrupted execution. A distributed replay test should also compare batch identities and, where determinism is supported, optimizer step counts and parameter values. [PyTorch Distributed Checkpoint documentation](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)

## Numerical stability

**Mixed precision** computes in 16-bit formats and keeps a 32-bit master copy of the weights (Chapter 40). **BF16** has the exponent range of FP32 and little precision, so it rarely overflows and needs no loss scaling; **FP16** has more precision and a narrow range, so gradients can underflow and **loss scaling** (multiplying the loss by a large factor before the backward pass and dividing gradients by it after, adjusted dynamically when overflows occur) is required. Reductions and normalization statistics are kept in 32-bit precision. FP8 training, supported by recent hardware, adds per-tensor scaling and is used for matrix multiplications in some large runs.

**Loss spikes and divergence** are common in large runs. Causes include bad data batches, learning rates too high for the current state, attention logits growing large, and numerical overflow. Defences include **gradient clipping** by global norm, monitoring gradient norms per layer, learning-rate warmup, normalization choices (pre-normalization, QK-normalization), skipping batches with anomalous loss, and rewinding to an earlier checkpoint while skipping the offending data. **NaN debugging** starts by reproducing on a single worker with the same data and checkpoint, then bisecting by layer with anomaly detection to find the first non-finite value. A subtle class of bugs comes from **loss normalization**: averaging per-micro-batch mean losses gives each micro-batch equal weight regardless of how many tokens it contains, which over-weights tokens in short batches when sequence lengths vary; the correct objective sums token losses and divides by the total token count across all micro-batches and workers. The laboratory shows the difference. **Numerical equivalence tests** compare a distributed configuration with a single-device reference on a small model (losses and gradients should agree to floating-point tolerance), and are the best protection against parallelism bugs such as a missing gradient all-reduce for a replicated parameter.

## Orchestration

Distributed jobs run one process per accelerator. Each process has a global **rank**; processes find each other through a **rendezvous** (a coordination store or the scheduler's environment) and form communication groups for each parallel dimension. Launchers such as `torchrun` start processes on each node; cluster schedulers such as Slurm or Kubernetes with gang-scheduling extensions allocate whole jobs, place them with topology awareness, and restart them on failure (Chapter 71). One process per device is preferred over one process controlling several devices because it avoids the Python interpreter becoming a bottleneck and isolates failures. **Collective timeouts** guard against deadlocks, but a timeout does not necessarily mean a network failure: a rank may be stuck in a slow data load, a different code path, or a mismatched collective call (for example, one rank skipping a collective because of a data-dependent branch), so debugging starts by checking what each rank was doing.

Before a full-scale run, **canary runs** at small scale verify the configuration, **scale-up tests** at intermediate sizes verify scaling efficiency and catch problems that appear only with more nodes, and the throughput and loss curves are compared with expectations from previous runs.

## Diagnosing poor scaling

"The job scales well to 64 GPUs but gets only 2.5 times more throughput at 1,024 instead of 16 times" is a classic interview diagnostic. The procedure is to decompose step time at both scales, per rank. If **exposed communication** grew, check whether the per-device batch shrank (with a fixed global batch, more devices mean less computation per device to hide the same all-reduce behind), whether collectives now cross the slower inter-rack network or an oversubscribed switch, whether sharding groups span the whole cluster, and whether bucket sizes suit the larger collective. If **waiting for the slowest rank** grew, look for stragglers: a faulty node, thermal throttling, a slow data loader on some nodes, or load imbalance (variable sequence lengths, uneven pipeline stages, hot experts in MoE). If **data loading** grew, the storage system may be saturated by many more readers. If the **pipeline bubble** grew because micro-batches per pipeline fell, increase micro-batches or interleave. A useful distinction is whether ranks arrive late to collectives (computation imbalance, stragglers) or the collective itself is slow (network), which per-rank timing of collective entry and exit reveals. The fixes follow: topology-aware placement, hierarchical collectives, sharding within groups, larger global batch with appropriate learning-rate scaling if statistically acceptable, replacing faulty nodes, and balancing load.

Large global batches have a statistical limit: beyond the **critical batch size**, increasing the batch no longer reduces the number of steps proportionally, so additional data parallelism stops reducing time to a given loss (McCandlish et al., 2018). Distributed scaling is ultimately limited by how much statistically useful parallel work exists.

### Research on reliability and stragglers at scale

Operational reports and trace studies from 2024–2026 have made failure and straggler behaviour of large training jobs quantitative. The Llama 3 report gives the interruption counts quoted above (Grattafiori et al., 2024); Kokolis et al. (2024) model failure rates and effective training time across two large clusters; and Lin et al. (2025) study five months of traces from a ByteDance LLM training cluster with a what-if analysis that replays each job without stragglers, asking how often stragglers affect jobs, whether they have temporal or spatial patterns, and what causes them, and report that stragglers are not always caused by hardware failures. These are cited from their abstracts, except the Llama 3 counts, which Chapter 43 checked in the paper. They support the diagnostic order of this section: decompose step time per rank before attributing slowness to the network or the hardware.

## Worked design: a 100-billion-parameter dense transformer on 1,024 GPUs

Model state at 16 bytes per parameter is 1.6 TB. The cluster has 128 servers with 8 GPUs of 80 GB, NVLink within a server and 400 Gb/s InfiniBand per GPU between servers. Pure FSDP over 1,024 GPUs would shard model state to 1.6 GB per GPU, but would all-gather every layer's parameters across all 1,024 GPUs over the slower network on every micro-batch, and the activations of a long sequence for one layer of a 100B model would still be large. Tensor parallelism across all GPUs would put per-layer all-reduces on the inter-server network, which is far too slow. Pipeline parallelism alone would need very many stages, each with too little work, and a large bubble.

A reasonable plan is tensor parallelism of degree 8 within each server, pipeline parallelism of degree 8 across servers (each stage holding a contiguous block of layers, about 12 of 96), and data parallelism of degree 16 across the resulting pipeline replicas, with ZeRO stage 1 sharding the optimizer state over the data-parallel group. Per GPU, parameters and gradients take $100\times10^9\times4/64\approx6.3$ GB, and the FP32 master weights and Adam moments $100\times10^9\times12/(64\times16)\approx1.2$ GB, leaving most memory for activations, which are controlled with selective activation checkpointing and micro-batch size. With a global batch of 1,024 sequences, each pipeline replica processes 64 sequences per step in micro-batches of 1–2, giving 32–64 micro-batches and a bubble of 10–18%, reduced by interleaving. The data-parallel all-reduce of each stage's gradients (a sixty-fourth of the model per GPU) overlaps with the backward pass. Checkpoints are sharded and asynchronous, every 15–30 minutes according to the Young–Daly calculation with measured failure rates. Before the full run, the plan is validated by measuring memory and step-time decomposition at smaller scale and checking numerical equivalence of the parallel layout.

## Worked design: continuous retraining for a recommender

A feed ranker is retrained daily and its embeddings are updated hourly. Each night, a pipeline builds the previous day's training partition from logged impressions and matured labels, validates it, warm-starts from the current model, trains on the new partition plus a replay sample of older data, and evaluates on the most recent held-out hour and on fixed slices; gates compare with the production model on calibration by segment, NDCG, and guardrails. The hourly path trains only the embeddings of new and active items on recent events and publishes them to the online store after a sanity check (norm ranges, nearest-neighbour stability, and a small-sample offline metric). Weekly, a from-scratch training on 90 days of data verifies that the warm-started lineage has not drifted. Every artifact is registered with its data snapshot, and rollback restores the previous model and the matching embedding version together.

## Implementation laboratory

The laboratory computes training memory per device for a layout, a communication model of data parallelism with overlap, the Young–Daly checkpoint interval by simulation, the pipeline bubble, and the loss-normalization bug.

```python
import numpy as np
rng = np.random.default_rng(7)

# 1. Model-state memory per GPU for a 100B model under TP x PP x DP with ZeRO-1.
P, tp, pp, dp = 100e9, 8, 8, 16
params_and_grads = P * (2 + 2) / (tp * pp)                 # bf16 weights + grads, sharded by TP x PP
master_and_adam = P * (4 + 4 + 4) / (tp * pp * dp)          # fp32 master + two moments, also sharded by DP
print(f"per GPU: weights+grads {params_and_grads/1e9:.2f} GB, optimizer state {master_and_adam/1e9:.2f} GB")
print(f"without any sharding: {16 * P / 1e12:.1f} TB of model state")

# 2. Data-parallel step time: ring all-reduce of gradients, overlapped with backward.
def step_time(params, n_gpus, tokens_per_gpu, flops_per_s=0.4e15, bw=50e9, alpha=10e-6):
    compute = 6 * params * tokens_per_gpu / flops_per_s
    backward = compute * 2 / 3
    grad_bytes = 2 * params
    comm = 2 * (n_gpus - 1) / n_gpus * grad_bytes / bw + 2 * (n_gpus - 1) * alpha * 0.01   # latency amortized by buckets
    exposed = max(0.0, comm - backward)
    return compute + exposed, compute, comm

for tokens in [65_536, 16_384, 4_096]:
    t, c, m = step_time(7e9, 512, tokens)
    print(f"7B model, 512 GPUs, {tokens:6d} tokens/GPU: compute {c:5.2f} s, all-reduce {m:4.2f} s, "
          f"efficiency {c / t:.2f}")
```

```python
# 3. Young-Daly checkpoint interval: simulate wasted time for several intervals.
def simulate(tau, delta, mtbf, restart=300.0, work=30 * 86400.0):
    t, done, last_ckpt = 0.0, 0.0, 0.0
    next_fail = rng.exponential(mtbf)
    while done < work:
        segment = min(tau, work - done)
        if t + segment + delta < next_fail:       # finish the segment and its checkpoint
            t += segment + delta; done += segment
        else:                                      # failure: lose progress since the checkpoint
            t = next_fail + restart; next_fail = t + rng.exponential(mtbf)
    return t / work - 1

delta, mtbf = 60.0, 3 * 3600.0
tau_star = np.sqrt(2 * delta * mtbf)
print(f"Young-Daly interval {tau_star/60:.1f} min, predicted waste (excluding restarts) {np.sqrt(2*delta/mtbf):.3f}")
for tau in [300, 600, tau_star, 2400, 4800]:
    waste = np.mean([simulate(tau, delta, mtbf) for _ in range(20)])
    print(f"interval {tau/60:5.1f} min: overhead {waste:.3f}")

# 4. Pipeline bubble fraction (p-1)/(m+p-1).
for p, m in [(4, 8), (8, 8), (8, 32), (8, 64), (16, 64)]:
    print(f"stages {p:2d}, micro-batches {m:2d}: bubble {(p - 1) / (m + p - 1):.3f}")
```

```python
# 5. Loss normalization with variable token counts: mean of per-micro-batch means vs token-weighted mean.
token_losses = [rng.exponential(1.0 + 0.5 * (n < 200), n) for n in rng.integers(20, 2000, 64)]
per_batch_mean = np.mean([l.mean() for l in token_losses])
token_weighted = np.concatenate(token_losses).mean()
short_share_tokens = sum(len(l) for l in token_losses if len(l) < 200) / sum(len(l) for l in token_losses)
short_share_weight = np.mean([len(l) < 200 for l in token_losses])
print(f"mean of micro-batch means {per_batch_mean:.4f} vs token-weighted mean {token_weighted:.4f}")
print(f"short micro-batches hold {short_share_tokens:.1%} of tokens but get {short_share_weight:.1%} of the weight")
```

The memory block confirms the worked design: about 6.3 GB of weights and gradients and 1.2 GB of optimizer state per GPU, against 1.6 TB unsharded. The data-parallel block shows the effect of shrinking per-GPU work at a fixed global batch: with 65,536 tokens per GPU the all-reduce is fully hidden behind the backward pass, while with 4,096 tokens it is exposed and efficiency falls, which is the mechanism behind many scaling collapses. The checkpoint simulation shows overheads lowest near the Young–Daly interval of about 19 minutes and rising on both sides; the measured overhead exceeds the formula's prediction because the simulation includes five-minute restarts. The bubble falls from 47% with 8 stages and 8 micro-batches to 10% with 64 micro-batches. The last block shows that averaging micro-batch means gives short micro-batches a share of the objective far beyond their share of tokens, which changes the effective loss.

## Interview questions with model answers

**"How much memory does training a 7B model with Adam need?"** About 16 bytes per parameter of model state in mixed precision, so 112 GB, plus activations that depend on batch and sequence length. It does not fit on one 80 GB GPU without sharding (ZeRO or FSDP) or offloading.

**"DDP or FSDP?"** DDP when the model state fits per device with a useful micro-batch: simplest and fastest. FSDP when it does not, at about 1.5 times the communication; shard within groups at large scale.

**"Why keep tensor parallelism within a node?"** It communicates activations inside every layer, on the critical path, so it needs NVLink bandwidth; across the inter-node network it would dominate step time.

**"How often should a large job checkpoint?"** Around $\sqrt{2\delta M}$ for checkpoint cost $\delta$ and job mean time between failures $M$; then reduce $\delta$ with asynchronous, sharded checkpoints.

**"How do you decide how often to retrain a production model?"** Measure how quickly a frozen model's quality decays on later data, the label maturity delay, retraining cost and release risk; retrain when the expected quality loss exceeds the cost.

**"GPU utilization is 40% and memory is nearly full. What do you check?"** Step-time decomposition: data loading stalls, exposed communication, small kernels and launch overhead, synchronization with stragglers, and CPU-side bottlenecks. Full memory says nothing about compute use; it may reflect large activations, caching allocator reservations or fragmentation.

## Hard interview questions with worked answers

**Q1 (scaling). "A 200B model trains correctly on 64 GPUs but 1,024 GPUs give only 2.5 times the throughput. Diagnose and redesign."** At 16 times the GPUs with a fixed global batch, each data-parallel replica processes a sixteenth of the work, so computation per step shrinks while the gradient all-reduce does not, and it is no longer hidden. If FSDP shards over all 1,024 GPUs, every layer's all-gather spans racks over the slower network. Stragglers matter more with more ranks. Measure per-rank compute, exposed communication, and wait time. Redesign: tensor parallelism within servers and pipeline parallelism across a few servers to cut per-GPU model state and data-parallel communication, hybrid sharding within groups, topology-aware placement so each parallel group sits under one switch, larger global batch only if below the critical batch size, and replacement of slow nodes found by per-rank timing.

**Q2 (checkpointing). "A 4,000-GPU job has a measured mean time between interruptions of 2 hours; a synchronous checkpoint takes 8 minutes; restart takes 15 minutes. What fraction of time is wasted, and what would you change first?"** With $\delta=480$ s and $M=7{,}200$ s, $\tau^\star=\sqrt{2\times480\times7{,}200}\approx2{,}630$ s, about 44 minutes. Waste from checkpointing and lost work is about $`\sqrt{2\delta/M}\approx37\%`$, and restarts add $`900/7{,}200\approx12.5\%`$, so roughly half of the time is wasted. The first change is to reduce $\delta$ with asynchronous checkpointing to host memory (seconds of training-visible cost), which lowers the first term to a few percent; the second is to reduce restart time with hot spares and pre-staged images; the third is to reduce the interruption rate by screening hardware and detecting failing components early.

**Q3 (numerics). "Loss spikes every few thousand steps in a large run, then recovers. What do you investigate?"** Correlate spikes with data (specific shards or documents, long sequences, repeated or corrupted text), with gradient norms per layer (often attention or output layers first), with attention-logit magnitudes, and with learning rate. Remedies include data filtering, gradient clipping, QK-normalization or logit soft-capping, lower learning rate or longer warmup, and rewinding with the offending batches skipped. Confirm that loss normalization across variable-length micro-batches is correct and that loss scaling is not overflowing in FP16.

**Q4 (pipeline design). "Design the retraining pipeline for a fraud model whose labels mature in 60 days."** Retraining cannot use labels younger than 60 days, so freshness must come from features (velocity counters, device and graph signals) and from fast proxy labels (customer-reported fraud, issuer alerts) used in an auxiliary model or delayed-feedback likelihood. Retrain weekly on matured data with recency weighting, validate on the most recent matured period with cost-weighted metrics and calibration by merchant segment, compare with production on the same data, register with lineage, and release with a shadow period where decisions are compared before they take effect. Exploration slices provide labels for transactions the model would decline (Chapter 72).

**Q5 (cadence). "Our ranker is retrained daily. Leadership asks for hourly retraining. How do you decide?"** Measure the decay curve: freeze a model and evaluate it on successive later days (or hours) of data to estimate how fast its loss grows with age. If the excess loss grows at $g$ per day and a retraining costs $C$ (compute, validation and release risk, expressed in the same loss-equivalent units), the optimal interval is about $\sqrt{2C/g}$, and the gain from going from daily to hourly is roughly $g\times$ half a day of age, minus 23 extra retraining costs. Then account for label maturity: if conversions take days to arrive, hourly retraining sees mostly immature labels and either needs the censoring corrections of Chapter 72 or gains little. Usually the better answer for hourly freshness is to update features, embeddings of new items and calibration hourly, and keep full retraining on a slower gated cadence.

**Q6 (asynchrony). "Moving from synchronous to asynchronous data parallelism on 64 workers made training diverge. Why?"** With $N$ asynchronous workers, each update uses a gradient computed against parameters about $N-1$ updates old. On a quadratic, the largest stable step size with staleness $\tau$ is $\eta h<2\sin(\pi/(2(2\tau+1)))\approx\pi/(2\tau+1)$, so at $\tau\approx63$ it is about 0.025, eighty times smaller than the synchronous limit of 2. The learning rate that worked synchronously is far beyond the stable range. Either scale the learning rate down by roughly the staleness (losing much of the speed-up), bound staleness (stale-synchronous parallelism), or keep the dense parameters synchronous and allow asynchrony only for sparse embedding rows, which are each touched rarely and therefore see little effective staleness.

## Exercises

**Exercise 75.1.** Estimate the per-worker communication volume of a ring all-reduce of 14 GB of gradients over 256 workers, and its time at 50 GB/s.

*Solution.* $2\times255/256\times14\approx27.9$ GB, about 0.56 s.

**Exercise 75.2.** A pipeline has 12 stages. How many micro-batches keep the bubble below 10%?

*Solution.* $(p-1)/(m+p-1)<0.1$ gives $11<0.1(m+11)$, so $m>99$; 100 micro-batches.

**Exercise 75.3.** A job has a mean time between failures of 6 hours and a checkpoint cost of 30 seconds. What is the Young–Daly interval and the approximate waste?

*Solution.* $\sqrt{2\times30\times21{,}600}\approx1{,}138$ s, about 19 minutes; waste $`\sqrt{60/21{,}600}\approx5.3\%`$ plus restarts.

**Exercise 75.4.** A frozen model loses 0.5% of relative quality per day. Retraining costs the equivalent of 0.2% of a day's value. How often should it be retrained, approximately?

*Solution.* Retraining every $T$ days loses on average $`0.5\%\times T/2`$ per day and costs $`0.2\%/T`$ per day. Minimizing $0.25T+0.2/T$ gives $T=\sqrt{0.8}\approx0.9$ days: daily retraining.

**Exercise 75.5.** Why does a model that trains correctly with DDP produce different results with FSDP in bitwise terms, and is that a bug?

*Solution.* Reductions occur in different orders and possibly in different precisions (reduce-scatter versus all-reduce, different bucketing), so floating-point sums differ slightly. It is not a bug if losses and gradients agree within tolerance on equivalence tests and training curves agree within run-to-run variance.

**Exercise 75.6.** A model's excess loss grows by 0.002 per day and a retraining costs the equivalent of 0.016 loss-days. What is the optimal retraining interval, and what is the daily cost at the optimum, excluding label delay?

*Solution.* $T^\star=\sqrt{2\times0.016/0.002}=4$ days. The cost per day is $C/T+gT/2=0.004+0.004=0.008$.

**Exercise 75.7.** What is the largest stable $\eta h$ for gradient descent with a staleness of three steps?

*Solution.* $2\sin(\pi/14)\approx2\times0.2225=0.445$.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "Training Architecture and Distributed ML Systems" contained 33 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**What Actually Exists in Memory During Training?** Suppose a model contains: P parameters. A common beginner calculation is:

```math
\text{memory}=P\times\text{bytes per parameter}
```

That is only the model-weight memory. During training, we usually need substantially more. At various points we may hold model parameters, gradients, optimizer states, activations saved for backward, temporary tensors created by kernels, communication buffers, framework/runtime allocations, and sometimes multiple numerical representations of the parameters. Conceptually:

```math
M_{\text{GPU}} = M_{\text{params}} + M_{\text{grads}} + M_{\text{optimizer}} + M_{\text{activations}} + M_{\text{temporary}} + M_{\text{communication}} + M_{\text{runtime}}
```

This equation should become automatic in your head. When an interviewer asks: “Will this model fit?” you should not look only at parameter memory.

**The Common “16 Bytes Per Parameter” Approximation.** A useful interview approximation for mixed-precision Adam training is 2 B for BF16/FP16 model weights, plus perhaps 4 B for FP32 master weights, plus: 4 B for gradients, plus: 8 B for Adam moments. That gives 18 bytes/parameter. Other implementations may use approximately 16 bytes/parameter because gradients or master weights are represented differently. Therefore you should not treat “16 bytes per parameter” as a law. A better interview response is: “For mixed-precision Adam, I would budget roughly 16–18 bytes per parameter for persistent model, gradient, and optimizer state before activations and temporary buffers. The exact number depends on whether master weights and gradients are FP32 or lower precision.” That is precise without pretending every training stack is identical.

**Sequence Length Can Be Much Worse.** For a Transformer, increasing sequence length affects both activation storage and attention computation. Standard self-attention uses $\mathrm{QK}^\top$ where $Q,K\in\mathbb R^{L\times d}$. The attention score matrix has shape: $L\times L$. Thus naïve attention memory and compute contain: $O(L^2)$. Doubling sequence length from L to 2L can make attention-related compute approximately $4\times$ larger. This is one reason long-context training becomes extremely expensive. Modern kernels such as FlashAttention reduce memory traffic and avoid materializing the full attention matrix in HBM, but the fundamental arithmetic complexity of dense attention remains quadratic in sequence length.

**Why DDP Is Still So Useful.** If the model fits comfortably on a single GPU, DDP is usually excellent. It is conceptually simple. Communication is mostly gradient synchronization. Every GPU performs useful model computation on independent samples. There are relatively few model-partitioning complications. This is why the default hierarchy should generally be:

**Use data parallelism first if the model fits.**

Only add more complex model-parallel approaches when needed.

**Why Not Send Everything to One Master GPU?** A naïve design could send all gradients to GPU 0. GPU 0 sums them and broadcasts the result. This creates a bottleneck. GPU 0 receives: O(NP) communication. A distributed all-reduce shares communication among workers. Algorithms such as ring all-reduce allow bandwidth-efficient collective reduction without a central parameter server bottleneck.

**Why Large Models Can Scale Better Than Small Ones.** This sounds counterintuitive. Suppose a model performs very large matrix multiplications per parameter synchronization. There is enough computation to hide communication. A tiny model may finish local computation very quickly, then spend a large fraction of time communicating gradients. Therefore larger arithmetic intensity can improve distributed scaling efficiency. You should never assume more GPUs ⇒ proportional speedup. 

**What Gradient Accumulation Actually Does.** For accumulation step a, compute $g_a$. Accumulate: $g = \sum_{a=1}^{A}g_a$. Then apply one optimizer update using the accumulated gradient, typically appropriately averaged. The key point:

**gradient accumulation simulates a larger batch without storing all activations simultaneously.**

This reduces activation-memory requirements relative to increasing physical microbatch size.

**When DDP Stops Being Enough.** DDP requires every GPU to hold:

```math
\text{full parameters} + \text{full gradients} + \text{full optimizer state}
```

Suppose this exceeds GPU memory. We now need to shard some of these states. This leads to ZeRO and FSDP.

**Approximate Memory Scaling Under ZeRO-3.** Suppose total persistent training state is 1.6 TB. Across: $N=64$ GPUs: $\frac{1.6\mathrm{TB}}{64} = 25\mathrm{GB}$ per GPU, before activations and buffers. Now the model can potentially fit on 80 GB devices. But this is not free. The full parameter tensors needed by the current layer must temporarily exist during computation. Communication becomes substantial.

**Why Sharding Model State Still May Not Be Enough.** Suppose ZeRO-3 reduces persistent state to 20 GB/GPU. But activations require 70GB. You still OOM on an 80 GB GPU. Then possible changes include reducing microbatch, reducing sequence length, using activation checkpointing, sequence/context parallelism, more memory-efficient kernels, or mixed/low precision activations. Model-state sharding does not address every memory component.

**Why Tensor Parallelism Usually Stays Within Nodes.** Tensor parallelism involves communication nearly every Transformer layer. Suppose there are 96 layers. If every layer requires collectives across nodes, network traffic becomes enormous. Keeping TP within an NVLink domain reduces latency and bandwidth cost. Data parallel communication occurs less frequently and often in larger tensors, making it more suitable across nodes. This is a standard topology-aware design heuristic.

**Mean Time Between Failures at Cluster Scale.** Suppose one GPU has a very low hourly failure probability. Across: 10,000 GPUs, some component failure becomes much more frequent. If individual devices have independent exponential failure rate $\lambda$, cluster failure rate roughly grows as $N\lambda$. Therefore large-scale training should assume failures are normal, not exceptional. This changes infrastructure design fundamentally.

**NaNs During Training.** Suppose training runs normally for 20,000 steps then produces NaNs. Potential causes include learning-rate instability, exploding activations, exploding gradients, invalid input data, division by zero, FP16 overflow, unstable custom kernels, corrupted checkpoints, optimizer-state corruption, or attention softmax issues. You need systematic isolation rather than random parameter changes.

**NaN Debugging Strategy.** First determine the earliest tensor that becomes non-finite. Check: inputs then forward activations then loss then gradients then optimizer state. Track:

```math
\min, \max, \mathrm{mean}, \mathrm{std}, \|\cdot\|, \text{fraction finite}
```

If the loss is finite but gradients become NaN, problem occurs in backward. If activations become Inf before loss, problem is forward. Binary-search layers or steps where necessary.

**Reproduce Before Changing Everything.** If NaN occurs at a deterministic step, reload the preceding checkpoint and reproduce with additional instrumentation. If it is nondeterministic, inspect hardware, communication, data order, and precision. Avoid simultaneously changing learning rate, precision, optimizer, and dataset, because then root cause becomes impossible to isolate. Interviewers value disciplined debugging methodology.

**Why Not One Process Controlling Eight GPUs?** It is possible in some designs, but one-process-per-GPU has become the standard for DDP because Python process isolation, NCCL integration, device ownership, and scalability are simpler. Legacy DataParallel uses one process and multiple GPUs but generally performs worse and scales poorly across nodes. You should prefer DDP-style process architecture.

**Why Accumulation Can Reduce Throughput per Sample.** Suppose microbatch size becomes very small: $b=1$. GPU matrix multiplications may have poor utilization. Even though memory fits, arithmetic efficiency drops. A larger physical microbatch often uses hardware more efficiently. Therefore if memory allows: $b=8,A=4$ may outperform: $b=1,A=32$ for the same effective batch. Memory optimization and compute efficiency must be balanced.

**Prefetch Distance.** Suppose current layer is $L_k$. You might prefetch: $L_{k+1}$ parameters. That reduces wait time. But if you prefetch: $L_{k+1},L_{k+2},L_{k+3}$ you may consume too much memory. Distributed runtime scheduling must balance memory headroom and communication hiding.

**Diagnosing “Scales Poorly After 64 GPUs”.** This is a classic interview problem. You should decompose it systematically. First measure: $`E_N = \frac{T_N}{\mathrm{NT}_1}`$. Determine where efficiency begins to collapse. Then profile step time. If communication increases sharply after crossing one-node or one-rack boundary, inspect network topology and collectives. If local batch becomes too small, you may be in a strong-scaling limit. If dataloading becomes a bottleneck, inspect storage and CPU pipelines. If all-reduce becomes exposed, increase gradient accumulation, improve bucketing, overlap, or change parallelism. If stragglers appear, inspect rank-level timing. If model-parallel communication crosses slow links, remap topology. The response should be a diagnostic tree, not a single guess.

**Example Scaling Calculation.** Suppose 32 GPUs: 30K samples/s 64 GPUs: 55K 128 GPUs: 70K. From 32 to 64, ideal would be 60K. Efficiency: $`\frac{55}{60} \approx91.7\%`$. From 64 to 128, ideal relative to 64 would be 110K. Actual: 70K. Incremental efficiency: $`\frac{70}{110} \approx63.6\%`$. Something changes around the 64-GPU boundary. Maybe 64 GPUs fit inside one network island, and 128 crosses racks. That is a useful clue.

**Communication Compression Is Not Automatically Free.** If compressing a gradient requires:

```math
T_{\text{encode}}+T_{\text{decode}}
```

that exceeds saved network time, performance worsens. Also, lossy compression can alter optimization. Again: bytes saved ≠ wall-clock speedup. Benchmark end-to-end.

**Why GPU Memory Can Be Full but Tensor Cores Idle.** A giant model may sit in HBM, occupying nearly all capacity. But if the current operation is waiting for network communication or CPU data, the tensor cores are idle. Capacity is not throughput. This distinction should be instinctive during system-design debugging.

**Fault Domain Awareness.** Suppose all replicas or checkpoint writers reside in the same rack. A rack failure can take everything down. Critical distributed services and checkpoint replicas should account for failure domains such as host, rack, availability zone, or region depending on requirements. For temporary training state, some risks may be acceptable. For durable model artifacts, stronger durability is needed.

**Scale-Up Testing.** A sensible progression might be:

```math
1\text{ GPU} \rightarrow 8\text{ GPUs} \rightarrow 1\text{ node} \rightarrow 16\text{ nodes} \rightarrow \mathrm{full} \mathrm{cluster}
```

At each stage validate correctness and throughput. The exact sequence depends on the system. This is similar to deployment canaries in online systems.

**DeepMind-Style Design Prompt: 100B Dense Transformer.** Suppose interviewer says: “Design the training system for a 100-billion-parameter dense Transformer.” You should first establish model shape, sequence length, token budget, hardware, GPU memory, interconnect, target training time, and fault-tolerance requirements. Then calculate memory. Using roughly 16 bytes/parameter for persistent training state: 1.6TB. A single 80 GB GPU clearly cannot hold it. Even 20 GPUs would only barely accommodate persistent state: $20\times80\mathrm{GB}=1.6\mathrm{TB}$ with zero activation or buffer room, therefore impossible. You need sharding.

**Why Not Simply Use FSDP Across 1024 GPUs?** Because parameter all-gathers and gradient reduce-scatters across 1024 GPUs for every wrapped module may create substantial communication and synchronization overhead. A hierarchical strategy is often better. For example tensor/model parallelism within local high-bandwidth groups and data/FSDP parallelism across groups. Very large global groups can also increase sensitivity to stragglers and failures. Parallelism group size should be chosen deliberately.

**Amazon-Style Distributed Question.** Suppose interviewer asks: “Training scales well to 64 GPUs but poorly to 128. What do you inspect?” A strong answer begins with measurement rather than assuming the cause. Compare per-step compute, communication, data-loading, and idle time between 64 and 128. Determine whether 128 crosses a topology boundary. Check local batch size and whether strong-scaling limits have been reached. Inspect all-reduce bandwidth and whether communication is still overlapped. Check per-rank stragglers. Inspect storage throughput, CPU saturation, and network contention. Verify NCCL topology and rank placement. Then experiment with larger gradient accumulation, different bucket sizes, hierarchical collectives, different DP/TP layout, and improved placement depending on observed bottleneck. That is much stronger than saying: “The network is probably slow.”

**Why “Add More GPUs” Can Fail to Fix OOM.** With DDP, every GPU holds the same complete model. Adding GPUs does not reduce per-GPU memory. With FSDP or tensor parallelism, adding GPUs can reduce per-GPU state. Therefore whether more GPUs help depends on parallelism strategy. This is a common interview trap.

**Why “Reduce Batch Size” Can Fail to Fix OOM.** If persistent model+optimizer memory is 78GB on an 80 GB GPU, reducing microbatch from 8 to 1 may still leave too little headroom. Batch reduction attacks activation memory. It does not solve replicated optimizer state. Again, diagnose memory categories first.

**The Central Parallelism Design Question.** The real question is:

**Which tensor dimension should be partitioned where, given memory, communication frequency, and physical topology?**

This is much more useful than memorizing names. Every partition reduces some local memory or computation but introduces communication. Distributed training is fundamentally a communication-placement problem.

**The Most Important Distributed Training Formula.** There is no single perfect formula, but this mental model is extremely useful:

```math
T_{\text{step}} \approx \max( T_{\text{compute}}, T_{\text{overlappable communication}} ) + T_{\text{unhidden communication}} + T_{\text{pipeline bubbles}} + T_{\text{data stalls}} + T_{\text{other overhead}}.
```

The optimization goal is not to eliminate all communication. That is impossible. It is to keep communication efficient and hide as much of it as possible behind useful computation.

**The Most Important Memory Formula.** Likewise:

```math
M_{\text{peak}} = M_{\text{persistent state}} + M_{\text{activations}} + M_{\text{gathered/sharded transients}} + M_{\text{communication buffers}} + M_{\text{kernel workspace}} + M_{\text{runtime reserve}}.
```

Whenever an interviewer gives you a memory problem, classify every byte into one of these groups. That prevents hand-waving.

**What an Excellent Candidate Sounds Like.** For example: “The first constraint I would quantify is memory. A 100B dense model in BF16 needs about 200 GB just for weights, while mixed-precision Adam training can require roughly 1.6–1.8 TB of persistent model, gradient, and optimizer state globally before activations. Therefore plain DDP is impossible. I would shard persistent state using FSDP/ZeRO-3 and likely use tensor parallelism within the high-bandwidth NVLink domain if individual layers or gathered FSDP units remain too large. If the model depth or activation footprint still requires additional partitioning, I would introduce pipeline or context parallelism.” Then continue: “I would keep tensor-parallel groups aligned with the fastest interconnect because TP communicates inside essentially every layer, while data-parallel groups can span nodes. I would choose microbatch size from activation memory and hardware efficiency, then use gradient accumulation to reach the desired global batch and reduce synchronization frequency. I would profile whether gradient communication is hidden behind backward computation rather than assuming theoretical scaling.” Then: “Operationally, I would use sharded checkpoints, asynchronous durable writes where possible, deterministic dataset sharding, per-rank timing, gradient-norm and non-finite monitoring, and staged scale-up tests. If scaling collapses at a node-count boundary, I would inspect network topology, exposed collectives, local batch size, and stragglers before changing the model.” That is a strong distributed ML system-design response.

## Fundamentals and follow-up

### Distributed training recovery

**Fundamentals.** A training job saves checkpoints every 500 steps and fails after completing step 1,240. The last durable checkpoint is at step 1,000. How many completed steps must be replayed?

**Follow-up.** A restored run diverges although it loads the same parameter values. What else can determine the next update, and how would you test recovery?

### Worked solutions

**Fundamentals.** The difference is 240 steps. The durable checkpoint must contain the state required to resume at step 1,001.

**Follow-up.** Restore optimizer moments, scheduler counters, random-number state, data cursor and any precision or accumulation state used by training. Kill and resume a small run at a known step. Compare the next batches, learning rates, losses and updated weights to an uninterrupted run under the applicable numerical tolerance.

## Further reading

Samyam Rajbhandari et al., "ZeRO: memory optimizations toward training trillion parameter models" (SC 2020); Deepak Narayanan et al., "Efficient large-scale language model training on GPU clusters using Megatron-LM" (SC 2021); Vijay Korthikanti et al., "Reducing activation recomputation in large transformer models" (2022); Yanping Huang et al., "GPipe" (NeurIPS 2019). Sam McCandlish et al., "An empirical model of large-batch training" (2018), introduces the critical batch size. Llama Team, "The Llama 3 herd of models" (2024), reports failure statistics and infrastructure lessons from a 16,384-GPU run. John Daly, "A higher order estimate of the optimum checkpoint interval for restart dumps" (2006), refines Young's 1974 result. Maxim Naumov et al. (2019) on DLRM and Dheevatsa Mudigere et al., "Software-hardware co-design for fast and scalable training of deep learning recommendation models" (ISCA 2022), cover sparse training. Zhuoran Liu et al., "Monolith: real time recommendation system with collisionless embedding table" (2022), describes online training. Chapters 40–43 derive the mechanics summarized here. For the theory added in this edition: Ronald Graham, "Bounds on multiprocessing timing anomalies" (SIAM Journal on Applied Mathematics, 1969), for the greedy placement bound; Alekh Agarwal and John Duchi, "Distributed delayed stochastic optimization" ([arXiv:1104.5525](https://arxiv.org/abs/1104.5525)); Apostolos Kokolis et al., "Revisiting reliability in large-scale machine learning research clusters" ([arXiv:2410.21680](https://arxiv.org/abs/2410.21680)); and Jinkun Lin et al., "Understanding stragglers in large model training using what-if analysis" ([arXiv:2505.05713](https://arxiv.org/abs/2505.05713)).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D02: Machine Learning Systems, Volume II: Scaling Machine Learning Systems (preview)](source:D02); [D04: CMU 10-414/714 Deep Learning Systems: Algorithms and Implementation, Fall 2026 slides](source:D04); [D10: Large-model training systems](source:D10).
