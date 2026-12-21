# Large-model inference platforms

Two prompts ask for answers of the same length. One contains a few lines and the other contains a long document. The long prompt takes more work before the model can produce its first token. Both requests then occupy memory while the model generates their answers.

A serving platform must plan for those two phases separately. We will count input and output work, the memory kept for attention, and the capacity needed when traffic arrives faster than new replicas can open.

## Workload and objectives

Characterize the workload before designing. **Request classes** differ: interactive chat (short to medium prompts, streamed output, latency-sensitive), retrieval-augmented and long-document requests (very long prompts, short outputs), coding and agentic sessions (long, growing contexts with many turns and tool calls, Chapter 92), batch jobs (summarizing a corpus, generating training data or evaluations, Chapter 95) with deadlines of hours, and embedding requests. **Length distributions** are heavy-tailed: most prompts are short, a few are hundreds of thousands of tokens; most outputs are a few hundred tokens, some many thousands. Means hide the tail that determines memory and latency.

**Service objectives** separate the phases. **Time to first token** (TTFT) covers queueing, prompt processing (prefill) and the first decode step; it determines perceived responsiveness. **Time per output token** (TPOT, or inter-token latency) determines reading pace; a target of 20–50 ms per token (20–50 tokens per second) is typical for interactive use. **End-to-end latency** matters for non-streamed and agentic calls. Objectives are set per class and percentile (for example, p95 TTFT under 1 s for prompts under 8,000 tokens). **Throughput** is measured in tokens per second, separately for input and output tokens, and **goodput**, the throughput of requests that meet their objectives, is the quantity to maximize.

## The performance model for capacity planning

A transformer with $P$ parameters performs about $2P$ floating-point operations per token in the forward pass. **Prefill** processes all prompt tokens together, so its cost is about $2P\thinspace n_{\text{prompt}}$ operations plus attention, and on long enough prompts it is compute-bound: an accelerator sustaining $F$ effective operations per second processes about $F/(2P)$ prompt tokens per second. **Decode** generates one token per sequence per step; each step must read all weights from memory, plus each sequence's KV cache, and performs little arithmetic per byte at small batch sizes. For a batch of $B$ sequences with average context length $\bar\ell$, the step time is approximately

```math
t_{\text{step}}(B)\approx\max\negthinspace\left(\frac{W+B\thinspace\bar\ell\thinspace m_{\text{KV}}}{\text{BW}},\ \frac{2P\thinspace B}{F}\right),
```

where $W$ is the bytes of weights read per step, $m_{\text{KV}}$ the KV-cache bytes per token (Chapter 69: $2Ln_{kv}d_hb$), and BW the aggregate memory bandwidth of the devices holding the model. At small $B$, the weight term dominates and step time is nearly constant, so throughput $B/t_{\text{step}}$ grows almost linearly with $B$; as $B$ grows, KV reads and eventually compute raise the step time, which is the TPOT, so latency rises. The operating point is the largest batch whose step time meets the TPOT objective and whose KV caches fit in memory. The laboratory computes this curve.

**Memory** bounds the batch. With $M$ bytes of accelerator memory per replica, the KV capacity is $M-W-M_{\text{activations}}-M_{\text{reserve}}$, and the number of concurrent tokens of context is that capacity divided by $m_{\text{KV}}$. Concurrent sequences times their average context length cannot exceed it. Long contexts consume capacity quickly: a single 128,000-token context of a model with 320 KiB per token occupies 40 GB.

## Serving-engine mechanisms

**Continuous batching.** Static batching waits for a batch to fill and runs it until every sequence finishes, so short requests wait for long ones and slots sit idle. **Iteration-level scheduling** (Orca) admits new sequences and retires finished ones at every decode step, keeping the batch full; it raises throughput several-fold on realistic length distributions, as the laboratory shows.

**Paged KV memory.** Allocating each sequence a contiguous KV buffer sized for its maximum length wastes most of the memory, since actual lengths are unknown and usually much shorter. **PagedAttention** (vLLM) allocates the cache in fixed-size blocks (for example 16 tokens) mapped through a block table, like virtual memory, which nearly eliminates fragmentation, allows sharing blocks between sequences (common prefixes, parallel samples), and supports preemption by swapping or freeing blocks.

**Chunked prefill.** A long prompt processed in one prefill step stalls every decoding sequence in the batch for the duration, causing TPOT spikes. Splitting prefill into chunks of a few thousand tokens and interleaving them with decode steps bounds the interference, trading slightly higher TTFT for the long request against stable TPOT for everyone else.

**Prefix caching.** Many requests share prefixes: system prompts, tool definitions, few-shot examples, a long document asked about repeatedly, the earlier turns of a conversation. Caching the KV blocks of prefixes (organized as a radix tree keyed by token sequences, as in SGLang's RadixAttention) lets later requests skip prefill for the shared part, cutting TTFT and compute. Hit rates depend on routing (requests sharing a prefix must reach the replica holding it) and eviction policy; prompts are structured with stable content first. Prefix caches must not cross isolation boundaries for private content (Chapter 88).

**Speculative decoding.** Decode is memory-bound, so verifying several proposed tokens in one forward pass costs little more than generating one. A cheap **draft** (a small model, extra prediction heads as in Medusa, or $n$-gram lookup in the prompt) proposes $k$ tokens; the target model scores them in one pass and accepts the longest prefix consistent with its own distribution, using a rejection-sampling rule that preserves the target's output distribution exactly (Chapter 44). If each draft token is accepted with probability $\alpha$ independently, the expected number of tokens produced per target pass is

```math
\frac{1-\alpha^{k+1}}{1-\alpha},
```

which for $\alpha=0.8$ and $k=4$ is about 3.4. The speed-up is smaller than this because drafting and verification cost something, and it falls as batch size grows, since large batches are already less memory-bound; speculation helps most for latency-sensitive, small-batch serving.

**Quantization** of weights (8-bit or 4-bit) shrinks $W$, which directly speeds memory-bound decode and frees memory for KV caches; FP8 weights and activations speed compute-bound prefill on hardware that supports it; **KV-cache quantization** (8-bit or lower) doubles or quadruples concurrency for long contexts. Each must be validated for quality on the target workload, including long-context and reasoning tasks, which are often more sensitive (Chapter 45).

## Parallelism and the size of a replica

A replica is the set of devices that hold one copy of the model. **Tensor parallelism** within a server splits each layer across devices, adding their memory and bandwidth (so step time falls) at the cost of all-reduces in every layer; it is the standard way to fit and speed up a large dense model within an NVLink domain. **Pipeline parallelism** across servers fits models larger than one server, adding a stage's latency per hop and needing many in-flight micro-batches to keep stages busy. **Expert parallelism** for mixture-of-experts models places experts on different devices and routes tokens with all-to-all exchanges; it needs large batches so that each expert receives enough tokens, which favours high-throughput serving (Chapter 20). The choice of replica size trades latency against throughput and availability: larger tensor-parallel degrees lower TPOT per sequence but add communication and make each replica a larger failure unit; more, smaller replicas raise total throughput and spread failures. The rule of thumb is the minimum parallelism that fits the model with adequate KV capacity and meets the latency objective, replicated for throughput.

## Disaggregated prefill and decode

Prefill and decode have different bottlenecks, so running them on the same devices forces a compromise: prefill bursts disturb decode latency, and the hardware configuration cannot be optimal for both. **Disaggregation** runs prefill on one pool and decode on another (DistServe, Splitwise, Mooncake): a request's prompt is processed on a prefill instance, its KV cache is transferred to a decode instance, and generation continues there. Each pool is sized and configured for its phase (prefill favours compute and larger tensor parallelism; decode favours memory capacity and bandwidth), and decode latency is insulated from prefill bursts. The cost is the **KV transfer**: a 10,000-token prompt of a model with 320 KiB per token produces 3.2 GB of cache, which takes about 64 ms over a 50 GB/s link, comparable to many prefill times, so disaggregation needs fast interconnects and pipelined transfer layer by layer. It pays off when prompts are long and latency objectives strict; with short prompts, colocated serving with chunked prefill is simpler and often as good.

## Where KV state should live: pool ratio, transfer bandwidth and tiered caches

Disaggregation and prefix caching both move KV state, and three quantities decide whether moving it pays.

**The pool ratio.** With fleet input and output token rates $\Lambda_{\text{in}}$ and $\Lambda_{\text{out}}$, and per-replica prefill and decode rates $r_p$ and $r_d$ measured at the latency objectives, a disaggregated fleet needs $\Lambda_{\text{in}}/r_p$ prefill and $\Lambda_{\text{out}}/r_d$ decode replicas. The ratio is a property of the workload and must be re-derived when the mix changes: a shift toward long documents and short answers moves capacity from decode to prefill, which is why disaggregated systems either resize pools dynamically or let some instances switch roles.

**The transfer bandwidth.** Every prompt token prefilled creates $m_{\text{KV}}$ bytes that must reach a decode instance, so the fleet moves $\Lambda_{\text{in}}m_{\text{KV}}$ bytes per second, and one prefill replica emits KV at

```math
r_p\thinspace m_{\text{KV}}=\frac{F\thinspace m_{\text{KV}}}{2P}
```

bytes per second (ignoring attention FLOPs, which lower $r_p$ for long prompts). For the worked design this is 3.15 GB/s per prefill replica and 393 GB/s for the fleet at peak: small per link, large for the network as a whole, and bursty, since a 10,000-token prompt emits about 4 GB at once. Transfers are therefore pipelined layer by layer (decode can start as soon as the last layer arrives) and scheduled to avoid congesting the links that tensor-parallel and other traffic use.

**When reading a cached prefix beats recomputing it.** A prefix of $\ell$ tokens held in a slower tier (host memory, local SSD, a distributed KV store, as in Mooncake) can be loaded in $\ell m_{\text{KV}}/B$ seconds at tier bandwidth $B$, or recomputed in $2P\ell/F$ seconds. Loading wins when

```math
B>\frac{F\thinspace m_{\text{KV}}}{2P},
```

the same quantity as a prefill replica's KV emission rate, and independent of $\ell$: **a tier is worth reading from if it can deliver KV at least as fast as prefill can produce it.** Attention makes prefill cost grow faster than linearly in $\ell$, so the condition is conservative for long prefixes. For the worked design the break-even is 3.15 GB/s per replica. Host memory over PCIe (about 200 GB/s for four links) loads a 10,000-token prefix in 19.7 ms against 1,250 ms to recompute it; four local NVMe drives take 163.8 ms; a remote store behind a 100 Gb/s network interface takes 314.6 ms; behind a 25 Gb/s interface it takes 1,268 ms and is no better than recomputing. The ratio $m_{\text{KV}}/P$ is what architectures change: grouped-query attention, latent attention and KV quantization shrink $m_{\text{KV}}$ by factors of 4 to 60, which is why KV offloading and cross-request caching became practical for those models. A cache hit is only valuable if the hit rate is high enough to pay for the capacity; ML Chapter 44 derives hit rates under LRU and the routing that raises them.

```python
# Lab 89.C: where KV state should live, for the worked design (100B dense, 393 KB of KV per token).
R89C_P, R89C_MKV = 1e11, 2*96*8*128*2          # parameters; KV bytes per token
R89C_F = 1.6e15                                 # effective FLOP/s of one 4-GPU replica in prefill
R89C_IN, R89C_OUT = 1.0e6, 3.0e5                # fleet input and output tokens per second at peak
R89C_PREFILL_RATE = R89C_F/(2*R89C_P)           # prompt tokens/s per replica
R89C_DECODE_RATE = 3100.0                       # output tokens/s per replica at the TPOT objective
r89c_np, r89c_nd = R89C_IN/R89C_PREFILL_RATE, R89C_OUT/R89C_DECODE_RATE
print(f"prefill replicas {r89c_np:.0f}, decode replicas {r89c_nd:.0f}, ratio {r89c_np/r89c_nd:.2f}")
print(f"KV produced by the fleet {R89C_IN*R89C_MKV/1e9:.0f} GB/s; per prefill replica {R89C_PREFILL_RATE*R89C_MKV/1e9:.2f} GB/s")
# Reading a cached prefix of l tokens from a tier with bandwidth B beats recomputing it when
# l*m_KV/B < 2*P*l/F, i.e. B > F*m_KV/(2P); the prefix length cancels (attention FLOPs ignored).
r89c_breakeven = R89C_F*R89C_MKV/(2*R89C_P)
print(f"break-even tier bandwidth per replica {r89c_breakeven/1e9:.2f} GB/s")
for r89c_name, r89c_bw in (('host DRAM over PCIe 5 x4', 4*50e9), ('local NVMe x4', 4*6e9), ('remote store, 100 Gb/s NIC', 12.5e9),
                           ('remote store, 25 Gb/s NIC', 3.1e9)):
    r89c_load = 10_000*R89C_MKV/r89c_bw
    r89c_recompute = 10_000/R89C_PREFILL_RATE
    print(f"  {r89c_name:28s} load 10k-token prefix {1e3*r89c_load:7.1f} ms vs recompute {1e3*r89c_recompute:6.0f} ms")
```

The fleet needs 125 prefill and 97 decode replicas at peak (a ratio of 1.29), matching the worked design below.

### Calculate what a shared prefix saves

A model serves 100 active requests. Each starts with the same 1,024-token prefix, then uses 256 private prompt tokens. Each request has also generated 128 tokens. Suppose its attention cache stores 128 KiB per token, and every count is aligned to the cache block size. The attention cache contains the keys and values the model will need when it generates the next token.

Without sharing, all requests together hold $100(1024+256+128)=140800$ token positions. With read-only sharing of the common prefix, the cache holds one copy of its 1,024 positions and 100 copies of the 384 private positions. That gives $1024+100(384)=39424$ token positions. Multiply by 128 KiB per position. The totals are 17,600 MiB and 4,928 MiB, saving 12,672 MiB for this set of requests. The prefix still takes memory and each continuing sequence still has to read the relevant attention state while it generates. Sharing can avoid processing a cached prompt prefix again, but the memory saving does not directly tell you the generation rate. [vLLM documentation on automatic prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)

```python
requests, shared, private = 100, 1024, 256 + 128
kib_per_token = 128
independent_mib = requests * (shared + private) * kib_per_token // 1024
shared_mib = (shared + requests * private) * kib_per_token // 1024
assert (independent_mib, shared_mib) == (17600, 4928)
```

The example assumes one compatible model and a shareable prefix. Count partial blocks, replication and inactive retained blocks in a fleet budget. Measure cache hits and first-token latency separately from the time between generated tokens.

## Scheduling, admission, preemption, and fairness

The scheduler decides, at every step, which sequences run, which wait, and which prefill chunks to include. **Admission control** keeps KV memory below a high-water mark, admitting a request only if its prompt and a reserve for its output fit; since output length is unknown, the scheduler reserves a budget (possibly the requested maximum, or a predicted length) and handles overflow by **preemption**: a running sequence is paused, and its KV blocks are either swapped to host memory (fast to resume, costs bandwidth) or discarded and recomputed later (costs compute). Preemption storms, many sequences repeatedly preempted under memory pressure, destroy throughput and are a common cause of p99 latency spikes.

**Priorities** separate interactive traffic from batch, and paid tiers from free; batch work fills idle capacity and is preempted first. **Fairness** across tenants prevents one customer's burst from starving others: per-tenant token-rate limits at admission (Chapter 71), weighted fair queuing in the scheduler, and per-tenant concurrency caps. **Length-aware scheduling** helps tail latency: predicting output length (from the request type or a small model) allows shortest-job-first ordering for latency classes and better memory reservations. **Maximum output limits** and stop conditions bound runaway generations. **Priority inversion**, where a low-priority long request holds memory that a high-priority request needs, is handled by preempting the low-priority sequence.

## Reserving KV memory: overcommitment, overflow and preemption

The admission rule of the previous section hides a choice that determines both throughput and tail latency: how much memory to set aside for tokens a sequence has not generated yet. Every running sequence grows by one KV entry per decode step until it stops, and its final length is unknown at admission. Three policies are in use. **Reserve the maximum**: admit a request only if its prompt plus the enforced output limit $M$ fits, so memory can never overflow. **Reserve a quantile**: set aside $r< M$ tokens of growth per sequence and accept that a sequence may outgrow its reservation. **Grow on demand**: count only the tokens already resident (the policy of a paged allocator that hands out blocks as they are needed) and resolve overflow by preemption.

**Why reserving the maximum wastes memory.** Let the output lengths of $B$ concurrently admitted sequences be independent with mean $\mu$ and standard deviation $\sigma$, capped at $M$. Reserving the maximum sets aside $BM$ tokens of growth. What is actually needed, with probability $1-\varepsilon$, is the $(1-\varepsilon)$ quantile of the sum, which by the central limit theorem is approximately

```math
B\mu+z_{1-\varepsilon}\sqrt B\thinspace\sigma .
```

The ratio of the two, $(\mu+z\sigma/\sqrt B)/M$, falls toward $\mu/M$ as $B$ grows: the pooled requirement grows linearly in $B$ with slope $\mu$, the worst case with slope $M$, and the safety term only as $\sqrt B$. This is **statistical multiplexing**, the same argument that lets a network link carry many bursty flows. With lognormal output lengths of median 400 tokens and log-standard deviation 1 capped at 2,048 (mean about 600), the laboratory finds that 60 sequences need 49,076 tokens of growth at the 0.999 quantile against 122,880 for the worst case; for 200 sequences the figures are 142,273 against 409,600. The normal approximation (48,269 and 141,555) is close because the cap bounds the tail; for uncapped heavy-tailed lengths the sum is dominated by its largest term and the approximation fails, which is one reason an enforced maximum output length is part of the admission contract.

**Why growing on demand can thrash.** Pooling is safe only if the scheduler stops admitting before memory is full. A policy that admits until the resident tokens fill memory guarantees that the next decode step overflows, since every running sequence grows; the scheduler then preempts the most recently admitted sequence, which frees memory, which lets the queue admit another sequence, which overflows again. Each preemption that discards KV state must later recompute it. The cure is a **watermark**: stop admission when resident tokens exceed $(1-w)$ of capacity, leaving $wK$ tokens of headroom for growth. A watermark is a pooled reservation in disguise: $wK$ plays the role of $z\sqrt B\sigma$ plus the expected growth until some sequences finish.

**Swap or recompute.** A preempted sequence with $\ell$ cached tokens can be resumed by copying its KV blocks to host memory and back, costing $2\ell m_{\text{KV}}/B_{\text{host}}$ seconds of transfer, or by discarding them and re-running prefill on the prompt plus the tokens generated so far, costing about $2P\ell/F$ seconds of compute (more for long contexts, where attention adds to the prefill cost). Swapping is cheaper in time when

```math
\frac{2\ell m_{\text{KV}}}{B_{\text{host}}}< \frac{2P\ell}{F}\iff B_{\text{host}}>\frac{F\thinspace m_{\text{KV}}}{P},
```

a condition on the hardware and the model, not on the length. For the 100-billion-parameter replica of the worked design ($F=1.6\times10^{15}$ FLOP/s, $m_{\text{KV}}=393$ KB, four PCIe 5 links of about 50 GB/s) the threshold is about 6.3 GB/s, far below the 200 GB/s of the links, and the round trip of a swap is about thirty times faster per token than recomputing (3.9 μs against 125 μs). Recompute is nevertheless the default in several engines, because swapping consumes host memory and PCIe bandwidth that other transfers need, complicates block accounting, and is unnecessary if preemption is rare; the expensive case is the one the watermark exists to prevent. Models with compressed KV (multi-head latent attention, KV quantization) lower $m_{\text{KV}}$ and make swapping and offloading cheaper still.

**Laboratory.** The simulation runs one replica with 250,000 tokens of KV memory, a decode step time of 15 ms plus 29 ns per cached token (the weight and KV reads of the worked design) and prefill at 8,000 tokens per second. Requests arrive as a Poisson process with lognormal prompts (median 300) and outputs (median 400, cap 2,048); preemption evicts the most recently admitted sequence and recomputes it later.

```python
import numpy as np

# Lab 89.A: KV reservation policies, overcommitment and preemption on one replica.
r89a_rng = np.random.default_rng(8901)
R89A_K = 250_000                 # KV capacity in tokens (worked design: about 100 GB at 393 KB/token)
R89A_MAX_OUT = 2048              # enforced maximum output length
R89A_T_WEIGHTS = 0.015           # s per decode step to stream the weights
R89A_T_KV = 393e3/13.4e12        # s per cached token read per step
R89A_T_PREFILL = 1/8000          # s per prompt token (compute-bound prefill)

def r89a_lengths(n, rng):
    p = np.minimum(np.round(rng.lognormal(np.log(300), 0.8, n)), 8000).astype(int)
    o = np.minimum(np.round(rng.lognormal(np.log(400), 1.0, n)), R89A_MAX_OUT).astype(int)
    return p, np.maximum(o, 1)

# Statistical multiplexing: pooled reservation for B sequences versus B worst cases.
r89a_draw = r89a_lengths(400_000, r89a_rng)[1]
r89a_mu, r89a_sd = r89a_draw.mean(), r89a_draw.std()
for r89a_B in (10, 60, 200):
    r89a_sums = r89a_rng.choice(r89a_draw, size=(20_000, r89a_B)).sum(axis=1)
    r89a_gauss = r89a_B*r89a_mu + 3.09*np.sqrt(r89a_B)*r89a_sd
    print(f"B={r89a_B:3d}: worst case {r89a_B*R89A_MAX_OUT:7d}, pooled 0.999 quantile {np.quantile(r89a_sums, .999):8.0f}, "
          f"normal approximation {r89a_gauss:8.0f} output tokens")

def r89a_run(reserve, horizon=300.0, lam=10.0, seed=8902, watermark=0.0):
    rng = np.random.default_rng(seed)
    n = int(lam*horizon*1.3)
    P, O = r89a_lengths(n, rng)
    arrivals = np.cumsum(rng.exponential(1/lam, n))
    queue, run = [], []          # run entries: [id, cached tokens, generated, target, reservation]
    nxt, clock, out_tokens, prefill_tokens, recompute_tokens = 0, 0.0, 0, 0, 0
    preempt, done, first = 0, 0, {}
    while clock < horizon:
        while nxt < n and arrivals[nxt] <= clock:
            queue.append([nxt, P[nxt], 0]); nxt += 1        # [id, tokens to prefill, generated so far]
        held = sum(max(r[1], r[4]) for r in run)
        step_prefill = 0
        while queue:
            rid, pre, gen = queue[0]
            res = max(P[rid] + reserve, pre)
            if held + res + len(run) + 1 > (1 - watermark)*R89A_K:
                break
            queue.pop(0); held += res
            run.append([rid, pre, gen, O[rid], res])
            step_prefill += pre
            if gen > 0: recompute_tokens += pre
            if rid not in first: first[rid] = clock
        # Growth by one token each; preempt the most recently admitted while memory overflows.
        while run and sum(r[1] for r in run) + len(run) > R89A_K:
            v = run.pop(); preempt += 1
            queue.insert(0, [v[0], v[1], v[2]])
        ctx = sum(r[1] for r in run)
        clock += R89A_T_WEIGHTS + ctx*R89A_T_KV + step_prefill*R89A_T_PREFILL
        prefill_tokens += step_prefill
        still = []
        for r in run:
            r[1] += 1; r[2] += 1; out_tokens += 1
            if r[2] >= r[3]: done += 1
            else: still.append(r)
        run = still
    lat = np.array([first[i] - arrivals[i] for i in first])
    return dict(tok_s=out_tokens/clock, done=done, preempt_per_k=1000*preempt/max(done, 1),
                recompute=recompute_tokens/max(prefill_tokens, 1), wait_p99=np.quantile(lat, .99), backlog=len(queue))

for r89a_lam in (10.0, 8.0):
    print(f"arrival rate {r89a_lam} requests/s")
    for r89a_name, r89a_res, r89a_wm in (('reserve maximum (2,048)', R89A_MAX_OUT, 0.0), ('reserve 600 tokens', 600, 0.0),
                                         ('reserve 0, no watermark', 0, 0.0), ('reserve 0, 10% watermark', 0, 0.1)):
        r89a_m = r89a_run(r89a_res, lam=r89a_lam, watermark=r89a_wm)
        print(f"  {r89a_name:26s} {r89a_m['tok_s']:6.0f} output tok/s, {r89a_m['done']:5d} done, "
              f"{r89a_m['preempt_per_k']:6.1f} preemptions/1000, recompute share {r89a_m['recompute']:.3f}, "
              f"p99 wait {r89a_m['wait_p99']:5.2f} s, backlog {r89a_m['backlog']}")
```

At 10 requests per second the replica is saturated under every policy, so the comparison is of capacity. Reserving the maximum delivers 3,710 output tokens per second; reserving 600 tokens of growth delivers 5,162 with no preemptions, because overruns by some sequences are absorbed by others that finish early; growing on demand without a watermark thrashes, with 525.6 preemptions per thousand completed requests and a third of all prefill work spent recomputing evicted state (recompute share 0.330), for 4,264 tokens per second; the same policy with a 10% watermark delivers the most (5,316) with no preemptions. At 8 requests per second the three pooled policies keep up (p99 admission wait 0.28–0.58 s), while reserving the maximum cannot: it holds a backlog of 402 requests at the end of the run and a p99 wait of 53.77 s. Reserving the worst case therefore costs about 30% of the replica's capacity on this workload. The numbers depend on the length distributions and the model of step time; the ordering, and the failure of on-demand growth without headroom, are general.

## Fair sharing measured in tokens

Weighted fair queueing is the right idea for a shared inference fleet, but its classical form shares a link's bytes among flows whose packets have known sizes. A language-model request's cost is not known at admission (its output length is not), and its unit of work is a token that occupies a batch slot for one step. Two naive policies fail in opposite ways. **First come, first served** lets a tenant that floods the queue push every other tenant's requests behind its own backlog. **Round robin by request** gives each tenant the same number of admissions, so a tenant whose requests are long receives most of the tokens.

The **virtual token counter** (Sheng et al., 2024) applies fair queueing to tokens. Each tenant $u$ has a counter $c_u$ that is charged $w_{\text{in}}$ per prompt token at admission and $w_{\text{out}}$ per output token as it is generated, so charges are made for work actually done rather than predicted. When a batch slot frees, the scheduler admits the queued request of the backlogged tenant with the smallest counter. A tenant that was idle and becomes active has its counter **lifted** to the smallest counter among active tenants, $c_u\leftarrow\max(c_u,\min_{v\text{ active}}c_v)$, so idleness does not bank credit that could later be spent starving others. The resulting guarantee has the form of fair queueing's: over any interval in which two tenants are continuously backlogged, the difference between the service they receive is bounded by a constant that depends on the largest charge one request can accumulate and on the batch capacity, not on the length of the interval; a tenant that asks for less than its share is served at its demand. Weights $w_{\text{in}}< w_{\text{out}}$ express that a prompt token is cheaper than a generated one in batched decode, and per-tenant weights express contracted shares.

Counters measure service, not latency. A tenant within its share can still wait behind a full batch of long requests from others, so fair admission is combined with the per-class latency objectives and with preemption of batch-class work. Counters can also be gamed by a tenant that splits a long request into short ones only if charges depend on request count; charging tokens closes that gap.

**Laboratory.** Three tenants share 64 batch slots: A and B are each backlogged at 0.6 requests per step, A with 400-token outputs and B with 40-token outputs; C is light, at 0.02 requests per step with 40-token outputs. Each slot produces one output token per step; counters charge 0.5 per prompt token and 1 per output token.

```python
# Lab 89.B: sharing a batched server among tenants: FCFS, request round robin and a virtual token counter.
R89B_SLOTS = 64                   # concurrent sequences per replica
R89B_TENANTS = {                  # name: (requests per step, prompt tokens, output tokens)
    'A': (0.60, 200, 400),        # backlogged, long outputs
    'B': (0.60, 200, 40),         # backlogged, short outputs
    'C': (0.02, 200, 40),         # light tenant, well under any fair share
}
R89B_W_IN, R89B_W_OUT = 0.5, 1.0  # counter charge per input and output token

def r89b_run(policy, steps=40_000, seed=8911):
    rng = np.random.default_rng(seed)
    names = list(R89B_TENANTS)
    queues = {u: [] for u in names}
    counter = {u: 0.0 for u in names}
    served = {u: 0.0 for u in names}
    waits = {u: [] for u in names}
    running, rr, fifo = [], 0, []
    gap = []
    for step in range(steps):
        for u in names:
            for _ in range(rng.poisson(R89B_TENANTS[u][0])):
                if policy == 'vtc' and not queues[u] and not any(r[0] == u for r in running):
                    active = [counter[v] for v in names if queues[v] or any(r[0] == v for r in running)]
                    if active:
                        counter[u] = max(counter[u], min(active))   # counter lift: no credit for idleness
                queues[u].append(step); fifo.append((step, u))
        while len(running) < R89B_SLOTS and any(queues.values()):
            if policy == 'fcfs':
                t, u = fifo.pop(0); queues[u].remove(t)
            else:
                if policy == 'rr':
                    order = names[rr:] + names[:rr]; rr = (rr + 1) % len(names)
                    u = next(v for v in order if queues[v])
                else:
                    u = min((v for v in names if queues[v]), key=lambda v: counter[v])
                t = queues[u].pop(0)
                fifo.remove((t, u))
            waits[u].append(step - t)
            running.append([u, R89B_TENANTS[u][2]])
            counter[u] += R89B_W_IN*R89B_TENANTS[u][1]; served[u] += R89B_W_IN*R89B_TENANTS[u][1]
        still = []
        for r in running:
            counter[r[0]] += R89B_W_OUT; served[r[0]] += R89B_W_OUT
            r[1] -= 1
            if r[1] > 0: still.append(r)
        running = still
        if step > steps//4:
            gap.append(served['A'] - served['B'])
    return served, waits, np.array(gap)

for r89b_pol in ('fcfs', 'rr', 'vtc'):
    r89b_s, r89b_w, r89b_gap = r89b_run(r89b_pol)
    r89b_tot = sum(r89b_s.values())
    print(f"{r89b_pol:4s}: service share A {r89b_s['A']/r89b_tot:.3f}, B {r89b_s['B']/r89b_tot:.3f}, C {r89b_s['C']/40_000:.2f} units/step; "
          f"C mean wait {np.mean(r89b_w['C']):7.1f} steps, p99 {np.quantile(r89b_w['C'], .99):7.0f}; "
          f"A-B service gap range over time {r89b_gap.min():9.0f} .. {r89b_gap.max():9.0f}")
```

Under FCFS the light tenant C waits 14,356.6 steps on average, because its requests join the end of a backlog that grows without bound, and receives 0.69 of the 2.88 service units per step it asks for. Round robin by request serves C quickly (mean wait 8.5 steps) but divides the slots between the two heavy tenants by request count, so A, whose requests are ten times longer, receives a 0.834 share of service against B's 0.134, and the A–B gap grows to 2.5 million units. Token counters serve C at its full demand with a mean wait of 1.4 steps (p99 5) and give A and B equal shares (0.488 each), with the A–B gap confined between −277 and 210 units over 30,000 steps: bounded, as the theory says, while under the other policies it grows with time.

## Routing

Routing operates at several levels. A **global** layer directs requests to a region by latency, capacity, data residency and health. Within a region, a **cluster** router balances among serving clusters, and a **replica** router chooses the replica. Replica routing balances load (least outstanding tokens, not requests, since requests differ in cost) against **cache affinity**: routing a conversation or a shared-prefix request to the replica that already holds its prefix in cache saves prefill, while strict affinity concentrates load. Consistent hashing on a prefix or session identifier with bounded load (spill to another replica when the preferred one is overloaded) balances the two. **Model routing** chooses which model serves a request (Chapter 88): smaller models for easy requests, larger ones for hard ones, specialized models for code or long context. **Request classes** may be routed to separate pools: long-context requests to replicas configured with large KV capacity, latency-critical requests to lightly loaded pools.

## Serving many models and adapters on one fleet

A platform rarely serves one model. Customers fine-tune adapters, product teams use several sizes, and long-tail models receive little traffic. Dedicating replicas to each wastes accelerators on idle models; the alternatives trade isolation and latency for utilization. **Batched adapter serving** (S-LoRA, Punica) keeps one copy of the base weights and many low-rank adapters, stores adapters in a paged pool in accelerator and host memory alongside the KV cache, and computes a batch whose sequences use different adapters with a gathered matrix multiplication: the base model's $xW$ is shared, and each row adds its own $xA_iB_i$. Since a rank-$`r`$ adapter on a $d\times d$ matrix costs $2r/d$ of the base computation, hundreds of adapters can share a batch at a few percent overhead, and the adapter becomes part of the cache key (a KV entry computed under one adapter is invalid under another). **Model multiplexing** loads and unloads whole models on demand, which is only attractive when loading is fast (host-memory caches of weights, fast checkpoints) and requests can wait for it; the scheduler then trades swap time against idle reservation, a caching problem with very large objects. Low-traffic models are commonly served from a shared pool with a latency objective looser than the main models', and the routing layer (Chapter 88) states which models share a failure domain.

## Capacity planning and autoscaling

Capacity is planned in tokens. For each request class, estimate peak input and output tokens per second; measure each replica configuration's goodput (tokens per second at the latency objectives under the real length distribution); and compute replicas as peak load divided by goodput, plus headroom and failure reserve. Prefill and decode capacity are planned separately, even when colocated, because their costs differ.

Traffic often varies tenfold between daily peak and trough, and accelerators are expensive, so idle capacity matters. **Autoscaling** of large-model replicas is slow, since loading hundreds of gigabytes of weights and warming up takes minutes, so it is **predictive** (following forecast daily curves) with a warm reserve for unexpected spikes. Troughs are filled with **batch inference** (an asynchronous API at a discount, with deadlines of hours), evaluation runs, data generation and, where infrastructure permits, training or fine-tuning jobs that can be preempted. Heterogeneous hardware (several accelerator generations) is assigned by fit: older devices for smaller models or batch work. **Weight distribution** for new replicas uses local caches and peer-to-peer transfer (Chapter 76).

## Headroom for a fleet that starts slowly

A replica of a large model takes minutes to become ready: allocating accelerators, loading hundreds of gigabytes of weights, compiling and warming kernels and caches. Let the lead time be $\tau$. Capacity at time $t$ was decided at $t-\tau$, so a policy must provision for the load it will face $\tau$ later. Three terms set the headroom.

**The ramp.** If the load $\lambda(t)$ is a daily curve, the most it can grow during one lead time is $\tau\max_t\lambda'(t)$. For $\lambda(t)=\bar\lambda+A\sin(2\pi t/T)$ that is $2\pi A\tau/T$; with a peak of 300,000 output tokens per second, an amplitude of 135,000, $T=24$ h and $\tau=10$ min, the load can rise by 589 tokens per second each minute, about 2% of peak in one lead time. A **reactive** autoscaler, which scales to the load it has just observed, is always short by this ramp on the rising side, while a **predictive** autoscaler that follows a forecast curve is not, provided it scales for the larger of the current and the forecast load (scaling down for the future before the present has passed is a common bug).

**Forecast error.** The realized load is the forecast times a noise factor. If minute-level noise is lognormal with log-standard deviation $s$, a headroom $h$ is exceeded with probability $1-\Phi(\ln(1+h)/s)$: with $s=0.05$, a 10% headroom is exceeded in 2.83% of minutes and 30% almost never. Noise is not independent from minute to minute in practice; correlated bursts (a product launch, a viral prompt) are what a **warm reserve** absorbs, since no forecast predicts them and no cold start is fast enough.

**The cost.** Headroom is paid continuously; shortfall is paid in shed or degraded requests. A static fleet sized for the peak avoids both scaling risks at the cost of idling most of the day. Troughs are filled with batch inference, evaluation and preemptible training (the batch work must tolerate being evicted when the interactive load returns).

**Losing a region.** With $R$ regions sharing a peak load $\Lambda$, a region normally carries $\Lambda/R$. To survive the loss of one region while shedding a fraction $d$ of the load (batch, free tier, capped outputs), each survivor must carry $\Lambda(1-d)/(R-1)$, so the fleet must be

```math
R\max\Big(\frac{\Lambda}{R},\ \frac{\Lambda(1-d)}{R-1}\Big)=\Lambda\max\Big(1,\ \frac{R(1-d)}{R-1}\Big).
```

With three regions and no shedding the fleet is 1.5 times the peak load; shedding a quarter of the load lowers it to 1.125 times; shedding a third makes the failure reserve unnecessary. This is the arithmetic behind "failover relies partly on degradation" in the worked design: the degradation fraction is a design parameter as much as the reserve.

**Laboratory.** Three days of load at one-minute resolution: a daily sinusoid from 30,000 to 300,000 output tokens per second, 5% lognormal noise per minute, and one unforecast 40-minute burst of 25% on the third day. A replica serves 3,100 tokens per second within the latency objective and becomes ready 10 minutes after launch; scaling down is immediate.

```python
# Lab 89.D: replicas for a diurnal load when a new replica takes tau minutes to become ready.
r89d_rng = np.random.default_rng(8931)
R89D_MU = 3100.0                       # output tokens/s per replica at the latency objective
R89D_TAU = 10                          # minutes from the scale-up decision to a serving replica
r89d_t = np.arange(3*1440)             # three days, one-minute resolution
r89d_mean = 300_000*(0.55 + 0.45*np.sin(2*np.pi*(r89d_t - 360)/1440))     # peak 300k tok/s, trough 30k
r89d_noise = np.exp(r89d_rng.normal(0, 0.05, r89d_t.size))
r89d_burst = np.ones(r89d_t.size); r89d_burst[2*1440+600:2*1440+640] = 1.25   # one 40-minute 25% burst
r89d_load = r89d_mean*r89d_noise*r89d_burst

def r89d_policy(kind, headroom):
    target = np.empty_like(r89d_load)
    for i in range(r89d_t.size):
        if kind == 'reactive':                 # last observed minute
            base = r89d_load[max(i - 1, 0)]
        else:                                  # forecast mean now and tau minutes ahead (covers both)
            base = max(r89d_mean[i], r89d_mean[min(i + R89D_TAU, r89d_t.size - 1)])
        target[i] = np.ceil(base*(1 + headroom)/R89D_MU)
    ready, pending, n = np.empty_like(target), [], 0      # pending: minutes at which launched replicas become ready
    for i in range(r89d_t.size):
        n += sum(1 for p in pending if p == i); pending = [p for p in pending if p > i]
        if target[i] > n + len(pending):
            pending += [i + R89D_TAU]*int(target[i] - n - len(pending))
        elif target[i] < n + len(pending):
            excess = int(n + len(pending) - target[i])
            cancel = min(excess, len(pending)); pending = pending[:len(pending) - cancel]
            n -= excess - cancel                          # scale-down is immediate
        ready[i] = n
    short = np.maximum(r89d_load - ready*R89D_MU, 0)
    return ready.sum()/60, (short > 0).mean()*100, short.sum()/r89d_load.sum()*100

# The ramp in one lead time and the noise give the headroom a predictive policy needs.
r89d_slope = 300_000*0.45*2*np.pi/1440
print(f"max ramp {r89d_slope:.0f} tok/s per minute: {100*r89d_slope*R89D_TAU/300_000:.1f}% of peak in {R89D_TAU} min")
print(f"static peak fleet: {np.ceil(r89d_load.max()/R89D_MU):.0f} replicas, {np.ceil(r89d_load.max()/R89D_MU)*r89d_t.size/60:.0f} replica-hours")
for r89d_kind, r89d_h in (('reactive', 0.0), ('reactive', 0.10), ('predictive', 0.0), ('predictive', 0.10), ('predictive', 0.30)):
    r89d_hours, r89d_min, r89d_lost = r89d_policy(r89d_kind, r89d_h)
    print(f"{r89d_kind:10s} headroom {r89d_h:.2f}: {r89d_hours:6.0f} replica-hours, short in {r89d_min:5.2f}% of minutes, "
          f"{r89d_lost:.3f}% of tokens over capacity")
from math import erf, log, sqrt
for r89d_h in (0.10, 0.30):
    print(f"P(noise exceeds headroom {r89d_h:.2f}) = {0.5*(1 - erf(log(1 + r89d_h)/0.05/sqrt(2))):.4f}")
for r89d_d in (0.0, 0.25, 1/3):
    print(f"three regions, shed {r89d_d:.2f} of load in failover: fleet = {max(1, 3*(1 - r89d_d)/2):.3f} x peak")
```

A static fleet sized for the observed peak needs 132 replicas, 9,504 replica-hours over three days. Predictive scaling with 10% headroom uses 4,249 replica-hours (45% of the static fleet), is short in 3.03% of minutes (close to the 2.83% the noise model predicts, plus the burst) and leaves 0.334% of tokens above capacity; with 30% headroom it uses 5,014 replica-hours and leaves 0.052% (the burst). Reactive scaling with the same 10% headroom is cheaper (3,943 replica-hours) because it lags the load, and correspondingly worse: short in 32.50% of minutes, 1.556% of tokens over capacity. Without headroom, both policies are short much of the time (2.157% and 7.312% of tokens). The lesson for an interview is that headroom must be derived from the lead time, the ramp and the error of the forecast, and that what is not covered by headroom must be covered by an explicit degradation policy.

## Reliability and multi-region operation

Accelerator failures are frequent at fleet scale: memory errors, link failures, devices that hang. A tensor-parallel replica fails if any of its devices fails, so health checks detect failing devices, the replica is drained (no new requests; in-flight requests finish or are migrated), and the device is replaced. A **straggler** device in a tensor-parallel group slows every step of its replica, so per-device latency is monitored. In-flight sequences on a failed replica lose their KV caches; the request can be resumed elsewhere by re-running prefill on the prompt plus the tokens generated so far, which the serving layer keeps.

Across regions, the principle is that **the conversation transcript is durable state and the KV cache is an expendable acceleration structure**. Transcripts and request state are replicated; KV caches are regional and rebuilt by prefill after failover. Surviving the loss of a region requires spare capacity elsewhere (Chapter 76: with three regions, each must absorb half of a lost region's load), which is expensive for accelerator fleets, so platforms combine partial reserves with **graceful degradation** during failover: shedding batch and free-tier traffic, routing some requests to smaller models, and capping maximum output lengths. **Data residency** constrains failover for customers whose data must stay in a jurisdiction. Streaming responses need reconnection support (clients resume from the last received token with a request identifier) and idempotent request handling so that retries do not double-bill or double-execute tool calls.

## Observability and debugging

Per-request traces record queue time, prefill time, TTFT, the TPOT distribution, tokens in and out, cache hits, preemptions and the replica and model version. Per-replica metrics include batch size, KV-cache utilization, prefill and decode throughput, preemption rate, prefix-cache hit rate, speculative acceptance rate, and per-device step time. **Diagnosing latency** follows the decomposition of Chapter 77: if TTFT spikes and TPOT is stable, look at queueing, long-prompt bursts and prefix-cache misses; if TPOT spikes, look at batch growth, KV pressure and preemption, chunked-prefill settings, stragglers and kernel fallbacks. Generated length per request class is a key system metric, because a model update that makes outputs 30% longer raises cost and latency by about as much. **Quality** monitoring (Chapter 95) runs alongside: canary prompts with known good outputs detect numerical problems from new kernels or quantization.

## Cost

Cost per million tokens is the platform's unit economics. For decode throughput measured in tokens per second, cost per token is the replica's hourly cost divided by `3,600 × tokens_per_second`. Raising batch size within the latency objective can be a large lever; memory efficiency reduces cost when it increases useful throughput or reduces the required fleet. Prefill parallelism and valid prefix reuse can reduce work, but the relative input/output unit cost depends on workload, hardware and implementation. Provider pricing is a separate, changing commercial choice. Cost attribution per tenant and request class, and per feature (long context, tool use, reasoning tokens), informs pricing and engineering priorities. Reasoning models that generate long hidden chains of thought shift cost toward decode and make output-length control and budgets important.

## Safety checks in the serving path

Production platforms run classifiers on inputs and outputs: policy classifiers for prompts, output moderation, detection of prompt injection in tool results, and personal-data detection (Chapter 97). These add latency and cost. Input checks can run in parallel with prefill and cancel the request if they fail; output checks on streamed text run on chunks as they are generated, with the ability to stop generation and retract, trading a small delay (buffering a sentence) for the ability to intercept. Checks are themselves models served by the platform, sized and monitored like any other workload.

## Research state, 2023–2026

The engine-level mechanisms of this chapter are documented in primary papers: iteration-level scheduling (Orca, OSDI 2022), paged KV memory (Kwon et al., 2023), radix-tree prefix caching and structured programs (SGLang; Zheng et al., 2023), chunked prefill with stall-free batching (Sarathi-Serve; Agrawal et al., 2024), and disaggregated prefill and decode (DistServe, Zhong et al., 2024; Splitwise, Patel et al., 2023), extended by Mooncake (Qin et al., 2024) into a KV-cache-centric design with a distributed store of reusable prefixes and by Llumnix (Sun et al., 2024) into live migration of requests between instances for load balancing and defragmentation. Fairness measured in tokens was introduced by Sheng et al. (2024), quality of experience for streamed text by Andes (Liu et al., 2024), multi-adapter serving by S-LoRA and Punica (2023), fast model loading for serverless inference by ServerlessLLM (Fu et al., 2024), serving on preemptible instances by SpotServe (Miao et al., 2023), and energy-aware cluster configuration by DynamoLLM (Stojkovic et al., 2024). The DeepSeek-V3 report (2024) describes serving a large mixture-of-experts model with disaggregated prefill and decode and large expert-parallel groups, a design in which all-to-all communication, not weight reads, sets decode cost. These are read here at the level of their abstracts and published descriptions; the quantitative claims in this chapter are derived or simulated, not taken from them. Open problems include scheduling under unknown output lengths with provable tail guarantees, sizing KV tiers whose hit rates depend on routing, and serving reasoning models whose output lengths are long and highly variable.

## Worked design: a global platform for a 100-billion-parameter model

*Workload.* A dense 100-billion-parameter model with 96 layers, 8 KV heads of dimension 128, and BF16 weights and caches. Peak traffic of 1 million input tokens per second and 300,000 output tokens per second, varying tenfold over the day; interactive objectives of p95 TTFT under 1.5 s for prompts up to 16,000 tokens and p95 TPOT under 40 ms; batch API traffic with 24-hour deadlines; three regions.

*Sizing a replica.* Weights take 200 GB; on 80 GB accelerators, tensor parallelism of 4 leaves about 30 GB per device after weights, roughly 100 GB per replica for KV caches after activations and reserve. The KV cache costs $2\times96\times8\times128\times2\approx393$ KB per token, so a replica holds about 250,000 tokens of context, for example 60 sequences of 4,000 tokens. A decode step reads 200 GB of weights over $4\times3.35$ TB/s, about 15 ms, plus KV reads (60 sequences of 2,000 average tokens is 47 GB, about 3.5 ms), so about 19 ms per step: 60 sequences at about 52 tokens per second each, roughly 3,100 output tokens per second per replica, within the TPOT objective. Prefill at about 40% of peak compute ($4\times10^{14}$ effective FLOP/s per device, $1.6\times10^{15}$ per replica) processes about $1.6\times10^{15}/(2\times10^{11})=8{,}000$ prompt tokens per second per replica.

*Fleet.* Decode needs $300{,}000/3{,}100\approx97$ replicas and prefill $10^6/8{,}000=125$ replica-equivalents at peak. Disaggregating them (prefill pools with higher compute utilization, decode pools sized for KV) or colocating with chunked prefill are both viable; with colocation, about 220 replicas (880 accelerators) at peak plus 25% headroom gives about 1,100 accelerators, and surviving the loss of one of three regions raises the requirement toward 1,650, which is why failover relies partly on degradation (shedding batch and free traffic, capping outputs) rather than full reserve.

*Mechanisms.* Continuous batching with paged KV memory, chunked prefill of 2,048 tokens, prefix caching with session-affinity routing under bounded load, speculative decoding for the latency tier at small batch, FP8 weights where validated (halving weight reads and nearly doubling decode throughput), and 8-bit KV caches for long-context traffic.

*Operations.* Predictive autoscaling on forecast curves with warm reserves; troughs filled with batch API work; per-tenant token limits and weighted fair scheduling; health checks, draining and per-device straggler detection; transcripts replicated across regions, KV caches rebuilt by prefill after failover; traces and per-replica metrics with alerts on TTFT, TPOT, preemption rate and generated length.

## A complete interview: an inference platform with a tail-latency contract

**Prompt.** Design a multi-tenant language-model inference service. It handles ten million requests daily, with a four-times-average peak. Median input is 1,000 tokens, median output is 200, p99 time to first token must be below 1.2 seconds, and accepted interactive requests should receive at least 30 output tokens per second. Tenants require isolation and some prompts contain private retrieved documents. All hardware numbers below are hypothetical sizing inputs.

### Establish the unit and admission contract

Ten million daily requests imply an average of about 115.7 requests/s and the assumed peak about 463/s. Medians do not determine aggregate token demand or tails. Ask for the joint distribution of input and output lengths, burstiness, maximum context, cancellation rates and tenant mix. Long inputs and long outputs can be correlated. A sizing calculation based on median lengths can understate both work and memory dramatically.

Distinguish time to first token, time between subsequent tokens and total completion time. For a request with 200 output tokens at 30 tokens/s, the generation phase takes about 6.67 seconds before first-token and other overheads. Little's law would imply thousands of concurrent active requests near the peak if that were representative. It does not establish p99. A service that returns the first token quickly but then starves the request can satisfy one metric while failing the intended experience.

Specify what acceptance promises. At admission, bound prompt length, reserved output tokens, queue work and KV demand. If requests may generate an unbounded number of tokens, no finite memory reservation can provide an unconditional completion guarantee. Enforce a maximum or define an explicit preemption/continuation policy. Queue rejection is part of the service contract; silently accepting all work and allowing deadlines to expire merely moves rejection later and wastes computation.

### Separate three capacities: arithmetic, memory and latency

Use a hypothetical 10-billion-parameter model with two-byte weights, about 20 billion bytes before quantization scales and runtime overhead. Its model size in decimal bytes is not 20 GiB. Suppose each serving instance has an accelerator budget of 80 GiB, and profiling reserves 20 GiB for weights, 8 GiB for workspaces/activations and 4 GiB for allocator/runtime margin. The remaining 48 GiB is a modeled KV pool. The weight reservation is a rounded design budget, not an exact equality with two-byte parameter storage.

With 32 layers, eight KV heads, head dimension 128 and two-byte cache values, each cached token requires

```math
2\cdot32\cdot8\cdot128\cdot2=131{,}072\ \text{bytes}=128\ \text{KiB}.
```

The pool fits 393,216 unique token slots before block metadata and other excluded overhead. If each admitted request reserves 4,096 prompt tokens plus 512 output tokens, that is 4,608 slots, allowing at most 85 such reservations in this simplified memory model. Actual resident tokens can be lower than reserved tokens, but counting only current residence overcommits future growth unless the scheduler has a valid reclamation or preemption plan.

This is a memory ceiling, not a measured safe batch size. Decode step duration grows with active sequences, context lengths and tensor-parallel communication. A batch of 85 that fits memory can fail the 33.3 ms/token pacing implied by 30 tokens/s. Measure the feasible operating region over active sequence count and total context, and admit against both memory and latency budgets. Prefill has a different arithmetic profile and can stall decode if scheduled as an unbounded operation on the same devices.

**Interviewer.** Can prefix sharing multiply the batch limit?

**Candidate.** It reduces unique cache storage for identical reusable prefixes, subject to model, tokenization, positions and attention semantics. It does not eliminate per-request decode state or compute. Private prefixes require a cache namespace and authorization contract that prevents cross-tenant data exposure. A global text hash alone is not an adequate permission key. Reserve a conservative unshared case or a policy that handles loss of expected sharing; otherwise cache misses can violate the original admission promise.

### The scheduler chooses a constrained workload each iteration

For continuous batching, each iteration selects decode tokens for active requests and bounded prefill chunks for waiting requests. Keep an absolute deadline or service-class budget, current cache ownership, token reservations, arrival time and progress state per request. Release finished or cancelled blocks after device work has stopped using them. A cancellation bit on the API server is not proof that a queued kernel no longer refers to the block.

A simple starting policy reserves decode pacing and spends remaining step budget on prefill chunks. Chunking helps prevent one long prompt from blocking every decode sequence, but chunks have overhead and can reduce prefill efficiency. The feasible policy depends on measured kernel times by shape. Budgeting a fixed number of tokens without considering context and operation type can still violate the time budget: 1,000 new prefill tokens and 1,000 decode tokens do different work.

Fairness also needs a denominator. Round robin by request can give a tenant with thousands of requests most of the fleet. Weighted fair admission across tenants, then scheduling within a tenant by deadlines or age, better expresses tenant service shares. A cost estimate can charge for predicted accelerator work rather than only request count; calibrate it against measured service times. Aging or a minimum service share protects long jobs from starvation when a shortest-job preference is used. A priority mechanism must not allow every tenant to label all work urgent.

The platform needs bounded queues and backpressure at gateway, tokenizer, retrieval, prefill, decode, postprocessing and streaming layers. Bounding only the GPU queue leaves upstream memory unbounded. Client disconnects need cancellation propagation. A retry must carry idempotency semantics: a timeout after the model completed can otherwise duplicate work, charges or downstream tool effects. Tool invocation has a stronger side-effect contract than generating another token.

### Cache correctness is a model-state contract

A cache entry must be tied to model weights, adapter, tokenizer, prompt template, position IDs, relevant attention rules and permitted tenant/document context. Two prefixes with identical visible strings but different tokenization or adapter state do not share identical KV tensors. A model rollout and a prefix-cache rollout must therefore be version compatible. Keep old cache state only while the old bundle is eligible, and treat incompatible cache entries as misses rather than attempting to reuse their shape-compatible bytes.

Retrieved documents introduce revisions and deletions. A ten-minute TTL bounds time since cache insertion, not the age or authorization validity of the content when it was inserted. The retrieval/prompt bundle should carry document versions and current access decisions. Invalidation streams, versioned keys and rechecking authoritative permissions can support the intended policy; choose a bounded failure behavior if they are unavailable. A stale cache hit with the wrong private context is a correctness incident even if it improves latency.

Speculative decoding adds another state machine. Draft tokens are proposals. Target verification accepts a prefix under the specified sampling algorithm, then rejects or resamples according to the correction. Cache allocation and emitted stream state must agree with that accepted prefix. Rejected draft tokens must not remain visible as committed user output or contaminate the target's next-step cache. Measure accepted tokens per verification step and the draft/verification overhead on the actual request mix; a high token-acceptance fraction alone is not a speedup proof.

### Disaggregation and capacity planning

Separate prefill and decode fleets can reduce interference, but KV state must move. At 128 KiB per token, transferring 4,096 cached tokens moves 512 MiB before protocol and metadata. A hypothetical effective 25 GB/s link needs at least about 21.5 ms of payload time for that request's cache. Multiple simultaneous transfers share links and memory resources; per-link peak bandwidth is not an aggregate fleet guarantee. Placement, routing and network contention can make a nominally helpful separation a new bottleneck.

The data-plane protocol must specify whether the receiving decode worker has the compatible model bundle and the exact ownership/version of each cache block. If prefill succeeds but the transfer or decode worker fails, decide whether to retry transfer from retained state, rerun prefill, or reject. Keeping every prefill result forever for recovery would consume unbounded memory. A durable request record with bounded retention and explicit retry state is more defensible.

Fleet sizing uses measured service capacity at the required SLO, not maximum saturated tokens/s. If a server achieves its advertised throughput only when decode pacing falls to five tokens/s, it does not meet this interactive contract. Provision failure reserve and burst absorption separately. Autoscaling can lag traffic because models and caches take time to load; admission and a warm reserve are required during that lag. Region-failure capacity also depends on where private state and permitted documents can be served, not simply on spare accelerators elsewhere.

### Evaluation and a 10-minute incident follow-up

Before rollout, replay a representative workload with its length distribution, burst structure, tenant skew and cancellations. Record time to first token and inter-token gaps at request level, completed useful requests, rejected/degraded requests, memory-reservation violations, cache validity and versioned quality. Averages over emitted tokens can hide requests receiving no tokens at all. Test long-context and mixed-model cases, cold starts, one-worker failure and a slowed KV link.

**Interviewer.** p99 time to first token doubles after enabling prefix caching, while average GPU utilization improves. What do you inspect?

**Candidate.** Compare hit/miss paths, cache lookup contention, metadata locks, authorization checks, eviction pauses, memory fragmentation and changed admission behavior. Caching may have enabled larger batches that now interfere with prefill or introduced shared-state serialization. Separate useful compute from waiting and measure the critical path by request class. Compare exact bundle and cache-key versions. A cache can reduce arithmetic but increase the request's wait; utilization is not the objective.

**Interviewer.** Can we drop the slowest 1% of requests to satisfy p99?

**Candidate.** Only if the public contract explicitly counts those as rejected or failed requests and the availability/completion metrics report them. Removing them from the latency denominator after observing their delay hides a service failure. The eligible-request population and rejection policy must be fixed before evaluating the SLO. If long-context requests have another service class, declare and measure it rather than silently excluding them.

### Implementation checks for capacity and state compatibility

```python
import math

p89_kv_bytes = 2*32*8*128*2
p89_pool = 48*(1 << 30)
p89_slots = p89_pool//p89_kv_bytes
p89_reserved_per_request = 4096+512
assert p89_kv_bytes == 128*(1 << 10)
assert p89_slots == 393216
assert p89_slots//p89_reserved_per_request == 85
p89_transfer_bytes = 4096*p89_kv_bytes
assert p89_transfer_bytes == 512*(1 << 20)
assert math.isclose(p89_transfer_bytes/25e9, .02147483648)
assert math.isclose(10_000_000/86400*4, 462.962962962963)


def p89_can_admit(reservations, prompt_tokens, output_limit, capacity):
    if prompt_tokens < 0 or output_limit < 0:
        raise ValueError('negative token count')
    return sum(reservations)+prompt_tokens+output_limit <= capacity

p89_reservations = []
for p89_i in range(85):
    assert p89_can_admit(p89_reservations, 4096, 512, p89_slots)
    p89_reservations.append(4608)
assert not p89_can_admit(p89_reservations, 4096, 512, p89_slots)
# Two same-length cache entries can be semantically incompatible.
p89_key1 = ('tenant-a', 'model-v1', 'adapter-a', 'tokenizer-v1', 'document-rev3')
p89_key2 = ('tenant-b', 'model-v1', 'adapter-a', 'tokenizer-v1', 'document-rev3')
assert p89_key1 != p89_key2
print('Inference reservation bound, KV transfer arithmetic and tenant namespace: pass')
```

**Exercise 89.P1 (a mean is insufficient).** Two request populations have the same mean prompt length. Must their p99 first-token latency match? **Solution.** No. Their tail lengths, burstiness, correlations, batching compatibility and scheduling behavior may differ. Mean work does not determine a queue's tail distribution. Preserve request-level workload structure when benchmarking.

**Exercise 89.P2 (cache admission).** Why can an admission policy based only on currently allocated KV blocks fail near the end of generation? **Solution.** Every admitted sequence can still grow. If their future token demand was not reserved or controlled by a valid preemption policy, simultaneous growth can exhaust the pool. State what happens to accepted requests when memory becomes scarce.

**Exercise 89.P3 (rank partitioning).** Does tensor parallelism over four accelerators divide total KV memory by exactly four for every architecture? **Solution.** Not universally. KV-head count, replication, grouped-query layouts and implementation choices determine the local cache. A small number of KV heads may force replication. Derive the actual placement and include metadata/workspace rather than dividing every memory component by rank count.


## Execute a scheduling trade-off on an arrival trace

A throughput-only batching toy cannot establish a time-to-first-token (TTFT) contract. Introduce arrival times, prefill, decoding, tenant ownership and a clock. The following deliberately small CPU event model has one service resource, no overlapping operations and deterministic synthetic costs. A long prompt needs 200 ms of prefill, a short prompt 1 ms, and each output token after the first needs 1 ms of decode work. Finishing prefill produces the first token; it does not require an extra full decode pass merely to read the first next-token distribution. These are service assumptions for reasoning, not measurements of a GPU engine.

Three requests arrive: A-long at time zero for tenant A, B-short at time one for tenant B, and B-next at time two for tenant B. The long request generates five tokens and each short request two. All have already passed an assumed memory admission check. Compare two explicit policies. FIFO selects the oldest admitted request and runs it to completion. Chunked tenant round-robin permits at most 10 ms of prefill per turn and one decode token per turn, alternates nonempty tenants, and uses FIFO within each tenant. Newly arrived work becomes visible only at scheduling boundaries, so a request arriving during a chunk cannot preempt that chunk.

Under FIFO, A's first token arrives at 200 ms and it completes at 204. B-short then receives its first token at 205, a TTFT of 204 ms. B-next receives its first token at 207, a TTFT of 205 ms. Under the chunked policy, A's first chunk ends at ten; B-short prefills by eleven and receives its first token, giving TTFT ten. Its remaining decode finishes at 22. B-next prefills by 33 and has TTFT 31. A's prefill and first token finish at 204, four milliseconds later than FIFO, because the two short requests consumed four milliseconds of service. Both policies finish all work at 208 ms. Thus equal total work and equal makespan conceal radically different latency distributions and tenant outcomes.

If the short-request TTFT deadline is 40 ms and the long-request deadline 220 ms in this fixture, FIFO misses both short deadlines while chunked scheduling meets all three. Three examples do not estimate a production p99. The result establishes one concrete scheduling mechanism: a long nonpreemptive prefill can block newly arriving short work, and chunking exposes scheduling opportunities. Real prefill/decode service is nonlinear, batching changes costs, GPU kernels have their own nonpreemptive durations, and KV movement or communication can dominate. Calibrate a larger simulator against measured service curves before using it for capacity decisions.

```python
from copy import deepcopy

p89_trace = [dict(name='A-long', tenant='A', arrival=0., prefill=200., tokens=5, deadline=220.),
             dict(name='B-short', tenant='B', arrival=1., prefill=1., tokens=2, deadline=40.),
             dict(name='B-next', tenant='B', arrival=2., prefill=1., tokens=2, deadline=40.)]

def p89_schedule_trace(tenant_round_robin):
    requests = deepcopy(p89_trace)
    for request in requests:
        request.update(remaining=request['tokens'], first=None, done=None)
    queues = {'A': [], 'B': []}
    tenants = list(queues)
    now, pending, cursor = 0., 0, 0
    events = []
    while pending < len(requests) or any(queues.values()):
        while pending < len(requests) and requests[pending]['arrival'] <= now:
            request = requests[pending]
            queues[request['tenant']].append(request)
            pending += 1
        if not any(queues.values()):
            now = requests[pending]['arrival']
            continue
        if tenant_round_robin:
            for offset in range(len(tenants)):
                selected = (cursor+offset) % len(tenants)
                if queues[tenants[selected]]:
                    tenant = tenants[selected]
                    cursor = (selected+1) % len(tenants)
                    break
        else:
            tenant = min((q[0] for q in queues.values() if q),
                         key=lambda request: request['arrival'])['tenant']
        request = queues[tenant][0]
        start = now
        if request['prefill'] > 0:
            service = min(10., request['prefill']) if tenant_round_robin else request['prefill']
            request['prefill'] -= service
            now += service
            phase = 'prefill'
            if request['prefill'] == 0:
                request['first'] = now
                request['remaining'] -= 1
        else:
            now += 1.
            request['remaining'] -= 1
            phase = 'decode'
        events.append((start, now, request['name'], phase))
        if request['remaining'] == 0:
            request['done'] = now
            queues[tenant].pop(0)
    metrics = {r['name']:dict(ttft=r['first']-r['arrival'],
                             completion=r['done']-r['arrival'],
                             deadline_missed=r['first']-r['arrival'] > r['deadline'])
               for r in requests}
    return metrics, events, now

p89_fifo, p89_fifo_events, p89_fifo_end = p89_schedule_trace(False)
p89_fair, p89_fair_events, p89_fair_end = p89_schedule_trace(True)
assert p89_fifo_end == p89_fair_end == 208.
assert [p89_fifo[name]['ttft'] for name in ['A-long', 'B-short', 'B-next']] == [200., 204., 205.]
assert [p89_fair[name]['ttft'] for name in ['A-long', 'B-short', 'B-next']] == [204., 10., 31.]
assert sum(m['deadline_missed'] for m in p89_fifo.values()) == 2
assert not any(m['deadline_missed'] for m in p89_fair.values())
print('FIFO', p89_fifo)
print('Chunked tenant round-robin', p89_fair)
print('First chunked service events', p89_fair_events[:8])
```

Fairness is also a contract. FIFO inside tenant B means B-next waits behind B-short; per-request round-robin or earliest-deadline scheduling would produce another trace. Equal tenant turns are not equal GPU time when operation costs vary, hence the explicit prefill quantum and decode cost here. Weighted virtual service can implement unequal shares. An unbounded queue inside one tenant can still make its own customers arbitrarily late, and no fair scheduler satisfies deadlines when admitted work exceeds capacity. Bound admitted work using the earlier token/memory model, distinguish paid capacity from opportunistic spare capacity, and reject or queue requests before promising an impossible latency.

The model assumes no cancellations, retries, prefix hits or failures. Adding them requires explicit state transitions: who releases a KV reservation, whether a retry re-enters the same tenant queue, and how stale completion events are discarded. Extending the simulator should preserve those ownership invariants rather than hiding them inside a lower average service time. Production comparison should report TTFT and inter-token/completion latency by tenant and workload class, accepted/rejected traffic, deadline failures and useful completed work under the same arrival trace and quality policy.

**Exercise 89.S1.** The two policies have equal makespan. Does that show neither improves service? **Solution.** No. The short tenants' TTFT changes from over 200 ms to 10 and 31 ms, while the long request pays four additional milliseconds. A scalar aggregate throughput misses the allocation and latency trade-off.

**Exercise 89.S2.** Can the 10 ms quantum alone guarantee a 40 ms TTFT for every short request? **Solution.** No. It bounds one nonpreemptive prefill turn in this model, not total work ahead of every request. Queue length, tenant share, prompt work, decoding competition and admission determine the end-to-end delay. The three-request fixture satisfies the deadline; arbitrary overload does not.


## Implementation laboratory

The laboratory computes the decode throughput–latency curve, compares static and continuous batching, checks the speculative-decoding formula by simulation, and sizes KV capacity.

```python
import numpy as np
rng = np.random.default_rng(21)

# 1. Decode step time and throughput vs batch size for a 100B model on 4 accelerators (BF16).
P, layers, kv_heads, head_dim, bytes_ = 100e9, 96, 8, 128, 2
W = P * bytes_; bw = 4 * 3.35e12; flops = 4 * 0.4e15
kv_per_token = 2 * layers * kv_heads * head_dim * bytes_
context = 2_000
for B in [1, 8, 32, 64, 128, 256]:
    mem_time = (W + B * context * kv_per_token) / bw
    compute_time = 2 * P * B / flops
    step = max(mem_time, compute_time)
    print(f"batch {B:3d}: step {1e3*step:6.1f} ms ({'memory' if mem_time >= compute_time else 'compute'}-bound), "
          f"throughput {B / step:7.0f} tokens/s, per-sequence {1 / step:5.1f} tokens/s")
kv_capacity = 4 * 80e9 - W - 4 * 5e9
print(f"KV per token {kv_per_token / 1e3:.0f} KB; capacity {kv_capacity / 1e9:.0f} GB = {kv_capacity / kv_per_token:,.0f} tokens of context")
```

```python
# 2. Static vs continuous batching: 8 slots, output lengths heavy-tailed; one decode step per time unit.
lengths = np.clip(rng.lognormal(5, 1.0, 2_000).astype(int), 5, 4_000)
def static(slots=8):
    t, latencies = 0, []
    for i in range(0, len(lengths), slots):
        batch = lengths[i:i + slots]; t += batch.max(); latencies += [t] * len(batch)  # all wait for the longest
    return lengths.sum() / t, t
def continuous(slots=8):
    t, queue, running, done = 0, list(lengths), [], 0
    while queue or running:
        while queue and len(running) < slots: running.append(queue.pop(0))
        running = [r - 1 for r in running]; t += 1
        done += sum(r == 0 for r in running); running = [r for r in running if r > 0]
    return lengths.sum() / t, t
for name, fn in [("static", static), ("continuous", continuous)]:
    thr, total = fn()
    print(f"{name:10s} batching: {thr:.2f} tokens per step (max 8), total steps {total:,}")
```

```python
# 3. Speculative decoding: expected tokens per target pass (1 - a^(k+1)) / (1 - a), checked by simulation.
def simulate(alpha, k, passes=200_000):
    accepted = rng.random((passes, k)) < alpha
    run = np.argmin(np.c_[accepted, np.zeros(passes, bool)], axis=1)   # first rejection position
    values = run + 1  # accepted drafts plus one target token
    return values.mean(), values.std(ddof=1)/np.sqrt(passes)
import itertools
for alpha, k in [(0.6, 4), (0.8, 4), (0.8, 8), (0.9, 4)]:
    formula = (1-alpha**(k+1))/(1-alpha)
    exact = 0.
    for pattern in itertools.product((False, True), repeat=k):
        successes = sum(pattern)
        probability = alpha**successes * (1-alpha)**(k-successes)
        payoff = next((i for i, yes in enumerate(pattern) if not yes), k) + 1
        exact += probability*payoff
    estimate, standard_error = simulate(alpha, k)
    assert np.isclose(exact, formula, atol=1e-12)
    assert abs(estimate-formula) < 6*standard_error
    print(f"alpha {alpha}, k {k}: exact {exact:.6f}, MC {estimate:.6f}, "
          f"MC standard error {standard_error:.6f}")

# 4. Prefix caching: share of prefill saved when requests share a 3,000-token system prompt.
prompt_user = rng.integers(50, 2_000, 10_000)
for hit_rate in [0.0, 0.5, 0.9]:
    saved = hit_rate * 3_000 * len(prompt_user) / ((3_000 + prompt_user).sum())
    print(f"prefix-cache hit rate {hit_rate:.1f}: prefill tokens saved {saved:.1%}")
```

The first block reproduces the worked design: the step time grows only from 15 ms at batch 1 to 19 ms at batch 64, so throughput rises from 67 to about 3,400 tokens per second while per-sequence speed falls from 67 to 54 tokens per second. KV capacity (about 254,000 tokens) caps the batch near 125 sequences of 2,000 tokens, so the batch-256 row, where the step finally becomes compute-bound, is not reachable on this replica without KV quantization or shorter contexts; in practice the batch is set by the TPOT objective and KV capacity together. With 8 slots and heavy-tailed output lengths, static batching produces 2.7 tokens per step because slots wait for the longest sequence of each batch, while continuous batching produces 7.9, nearly the maximum of 8, a 2.9-fold gain. The speculative-decoding simulation agrees with the closed form within its Monte Carlo uncertainty; matching three printed decimals is not expected from a finite random sample. Prefix caching of a 3,000-token shared system prompt saves 37% of prefill tokens at a 50% hit rate and 67% at 90%, which is why routing for cache affinity matters.

## Interview questions with model answers

**"Why is LLM decode memory-bound, and what follows?"** Each step reads all weights and each sequence's KV cache to produce one token per sequence, so arithmetic per byte is low; batching reuses weight reads across sequences, so throughput grows with batch size until KV memory or the TPOT objective binds, and anything that reduces bytes (quantization, KV compression, grouped-query attention) raises throughput.

**"What does continuous batching solve?"** Static batches run until their longest sequence finishes, leaving slots idle and delaying short requests; iteration-level scheduling admits and retires sequences every step, keeping the batch full.

**"When does prefill/decode disaggregation help?"** With long prompts and strict latency objectives, where prefill bursts disturb decode and the phases benefit from different hardware configurations; it requires fast KV transfer. With short prompts, chunked prefill on colocated replicas is simpler.

**"How do you route requests to exploit prefix caching without overloading replicas?"** Consistent hashing on the session or prefix with bounded load: route to the replica that holds the prefix unless it is above a load threshold, then spill to the next.

**"Why plan capacity in tokens rather than requests?"** Request costs vary by orders of magnitude with prompt and output lengths; prefill and decode costs scale with input and output tokens respectively.

**"A region fails. What happens to in-flight conversations?"** Their transcripts are durable and replicated; requests are retried in another region, which rebuilds the KV cache by prefill; the platform sheds lower-priority traffic if the remaining capacity is insufficient.

## Hard interview questions with worked answers

**Q1 (p99). "After a model update, p99 TPOT doubled while p50 is unchanged. Diagnose."** A p99-only regression points to interference or pressure: the new model may generate longer outputs (more concurrent sequences and KV usage, more preemptions), have a different KV size (more layers or KV heads), or trigger slower kernels for some shapes. Check generated-length distributions, KV utilization and preemption rates before and after; check whether chunked-prefill settings still bound prefill interference; look for straggler devices in replicas that received the update. Fixes: tune the batch cap to the new KV footprint, adjust chunk sizes, set output limits per class, or add capacity.

**Q2 (capacity). "Traffic varies 10x daily. How do you avoid paying for idle accelerators at night without hurting daytime latency?"** Predictive autoscaling on forecast daily curves with warm reserves (since loading takes minutes), filling troughs with discounted batch inference, evaluation and data-generation jobs that are preemptible, and using older hardware for batch work. Keep enough warm capacity for unforecast spikes, and shed or degrade low-priority traffic rather than letting interactive latency suffer.

**Q3 (speculation). "Speculative decoding gave 2.5x speed-up in benchmarks but only 1.1x in production. Why?"** Benchmarks ran at small batch sizes where decode is strongly memory-bound; production runs large batches, where verification is closer to compute-bound and the extra draft and verification work is not free. Acceptance rates may also be lower on production traffic (different domains, sampling temperature). Use speculation adaptively: enable it for latency-critical, small-batch traffic, tune $k$ by observed acceptance, and disable it when batches are large.

**Q4 (fairness). "One enterprise customer's batch job saturates a shared cluster and interactive users of other customers see TTFT of 20 seconds. Fix it."** Enforce per-tenant token-rate limits and concurrency caps at admission, schedule with priority classes (interactive above batch) and weighted fair queuing across tenants, route batch traffic to a separate pool or the asynchronous batch API, and preempt batch sequences when interactive requests need memory.

**Q5 (memory policy). "Our engine admits requests until KV memory is full and preempts when it overflows. Under load, throughput falls and p99 rises. Explain and fix."** Each admitted sequence grows by one token per step, so admitting until memory is full guarantees overflow on the next step; preemption frees memory, the queue refills it, and the cycle repeats, wasting compute on recomputing evicted state. In the laboratory this thrashing spent a third of prefill work on recomputation and cut throughput from 5,316 to 4,264 tokens per second. The fix is a pooled reservation: stop admitting at a watermark sized from the expected growth and its fluctuation ($B\mu+z\sqrt B\sigma$ over the batch), enforce a maximum output length so the tail is bounded, and prefer swapping to host memory when $B_{\text{host}}>Fm_{\text{KV}}/P$. Reserving each request's worst case instead is safe but cost about 30% of capacity in the same experiment.

**Q6 (fairness). "Two enterprise tenants both saturate the fleet; one sends long generations, the other short ones. With round robin by request they complain about fairness. What do you change?"** Round robin gives each the same number of admissions, so the tenant with ten-times-longer requests gets about ten times the tokens. Share tokens instead: a virtual token counter per tenant charged for prompt and output tokens actually processed, admission from the tenant with the smallest counter, and counter lifting for tenants that become active so idleness does not bank credit. The service gap between two backlogged tenants is then bounded by a constant rather than growing with time; contracted shares become weights. Fair admission does not by itself meet latency objectives, so keep priority classes and preemption of batch work.

**Q7 (autoscaling). "Replicas take ten minutes to start. How much headroom do you keep, and what covers what headroom cannot?"** Headroom must cover the load increase during one lead time ($\tau\max\lambda'$, about 2% of peak for a daily curve with a ten-minute start) plus forecast error at the chosen exceedance probability (10% headroom against 5% noise is exceeded in about 3% of minutes), so scale predictively for the larger of the current and forecast load. Unforecast bursts are covered by a warm reserve and a degradation policy (shed batch and free traffic, cap outputs), and the loss of a region by $\Lambda\max(1,R(1-d)/(R-1))$ of capacity, which shedding a fraction $d$ reduces.

## Exercises

**Exercise 89.1.** A model has 80 layers, 8 KV heads of dimension 128, and FP8 KV caches. How much KV memory does a 32,000-token context take?

*Solution.* $2\times80\times8\times128\times1=163{,}840$ bytes per token; 5.2 GB per 32,000-token context.

**Exercise 89.2.** Speculative decoding with acceptance probability 0.7 and 5 draft tokens: expected tokens per target pass?

*Solution.* Count the accepted draft prefix plus the one target token emitted at the first rejection or after all five accept. Assume there is no end-of-sequence token in the block and the conditional chance of accepting the next draft is 0.7 given that all earlier drafts were accepted. The probability of accepting a prefix of length at least $j$ is $0.7^j$. The expectation is therefore $1+\sum_{j=1}^5 0.7^j=(1-0.7^6)/(1-0.7)\approx2.94$ committed tokens per target pass. A fleet speed estimate must also include the time taken by the draft and verification passes. [Leviathan et al., Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html).

**Exercise 89.3.** A decode step reads 140 GB of weights from 3 accelerators with 3.35 TB/s each. What is the minimum step time, and the maximum tokens per second for one sequence?

*Solution.* $140/10.05\approx13.9$ ms, about 72 tokens per second.

**Exercise 89.4.** Transferring a 20,000-token KV cache at 393 KB per token over a 100 GB/s link takes how long?

*Solution.* 7.9 GB at 100 GB/s is about 79 ms.

**Exercise 89.5.** A replica produces 3,000 output tokens per second and costs 12 USD per hour. What is the decode cost per million output tokens?

*Solution.* $3{,}000\times3{,}600=1.08\times10^7$ tokens per hour; 12 USD per $1.08\times10^7$ is about 1.11 USD per million.

**Exercise 89.6.** Output lengths have mean 600 and standard deviation 500, capped at 2,048. How much growth should be reserved for 100 concurrent sequences at a 0.999 overflow probability under the normal approximation, and how does it compare with the worst case?

*Solution.* $100\times600+3.09\times10\times500\approx75{,}450$ tokens against $204{,}800$: about 37% of the worst case. The approximation needs the cap; without it, a heavy tail makes the sum's quantile dominated by its largest term.

**Exercise 89.7.** A model with 8 KV heads of dimension 128 in 64 layers stores KV in FP8 (128 KiB per token) and has $3\times10^{10}$ parameters; a replica sustains $10^{15}$ FLOP/s in prefill. Above what tier bandwidth is loading a cached prefix faster than recomputing it?

*Solution.* $Fm_{\text{KV}}/(2P)=10^{15}\times131{,}072/(6\times10^{10})\approx2.2$ GB/s, attention ignored. Even a 25 Gb/s network path (about 3 GB/s) beats recomputation for this model.

**Exercise 89.8.** Four regions share a peak load. What fraction of load must be shed during the loss of one region for the fleet to need no failure reserve?

*Solution.* $R(1-d)/(R-1)\le1$ gives $d\ge1/R=0.25$.

### Practice with cache pages and an admission limit

A model stores one key and one value per token in each layer. With 80 layers, eight key/value heads of width 128, and one byte per element, each token needs $2\cdot80\cdot8\cdot128=163{,}840$ bytes. A 32,000-token context uses 5.24288 GB in decimal units before metadata and allocation waste, about 4.88 GiB. If the allocator uses pages of 16 token slots, a 32,001-token sequence needs $\lceil32{,}001/16\rceil=2{,}001$ pages. With 2,100 pages free and no sharing, accepting it leaves 99 pages, enough for at most 1,584 additional token slots to be reserved. Actual per-device usage depends on how the cache is sharded and replicated.

Capacity also needs a time budget. A replica may admit a request into free memory and still fail its inter-token latency goal when many users decode at once. Under load, replay short and long requests across tenants and record prefill tokens, decode tokens, the rate at which they finish, and latency per tenant. Repeat while canceling streams and verify that private pages are returned only after pending device work completes.

### Practice calculating capacity without mixing GB and GiB

A fleet replica has eight devices, each with a decimal 80 GB of memory. Suppose its weights consume 200 GB and other fixed usage is 40 GB across the replica, leaving $8\cdot80-200-40=400$ decimal GB. A sequence takes 12 GiB of cache. Since $`1~\mathrm{GiB}=2^{30}`$ bytes, the largest integer count that fits in the aggregate is

```math
\left\lfloor \frac{400\cdot10^9}{12\cdot2^{30}}\right\rfloor=31.
```

Dividing 400 by 12 without converting gives 33, which would be correct if the cache quantity were 12 decimal GB. The aggregate count is still an upper bound. A hot shard, blocked allocator pages or additional workspace can make per-device memory tighter than the total suggests. Repeat the check with the actual layout and reserve.

## Worked incident: twice as many replicas, almost no throughput gain

“Add accelerators” is a hypothesis about the bottleneck, not a throughput law. Consider a deliberately simplified closed population of 128 active decoding sequences, evenly spread over R replicas. Each replica processes B = 128/R sequences and produces one token for each sequence per step. Let step time be `15 + 0.05B` milliseconds, representing a fixed weight-read/launch component plus per-sequence work. Four replicas have B = 32 and aggregate rate `128/.0166 ≈ 7,711` tokens/s. Eight have B = 16 and rate `128/.0158 ≈ 8,101` tokens/s. Throughput grows only about 5.1%; modeled replica cost per token rises by about 90.4%. The fixed population is spread more thinly and each replica amortizes its fixed cost over fewer sequences.

This is a mechanism example, not a fitted engine benchmark. An open queue with enough arriving work, different sequence lengths or a latency constraint can behave differently. Do two controlled comparisons: vary replica count at fixed model/TP/runtime and workload; separately vary tensor parallelism while recording communication and total accelerator cost. Measure per-replica batch occupancy, KV occupancy, prefix hit rate, collective waits, CPU gaps and queue time. Warm compatible prefixes before attributing a cold-cache transition to batch dilution. More TP can create smaller local matrix operations and more communication even when the extra memory is useful.

A related pushback is “the allocator reports free memory, yet this request fails.” Distinguish live weights, KV blocks, graph/runtime pools, reserved-but-unusable space and temporary workspace for the selected shape. Total free bytes do not establish that a particular allocation can be satisfied in the correct pool with its alignment, lifetime and capture constraints. Paged KV management and attention-kernel IO optimization solve different problems; one does not guarantee workspace availability for the other. Record the failed allocation size, pool, shape and peak live state, not just a global HBM percentage.

```python
from math import isclose

active = 128
rates = {}
for replicas in [4, 8]:
    batch = active/replicas
    step_seconds = (15+.05*batch)/1000
    rates[replicas] = active/step_seconds
relative_rate = rates[8]/rates[4]
relative_cost_per_token = (8/rates[8])/(4/rates[4])
assert isclose(relative_rate, 16.6/15.8)
assert isclose(relative_cost_per_token, 2/relative_rate)
assert .05 < relative_rate-1 < .052
assert .90 < relative_cost_per_token-1 < .91
print("Closed-population rates:", rates, "relative cost/token:", relative_cost_per_token)
```

**Exercise 89.R1.** A scale-out reduced queue delay but not token throughput. Did it fail? **Solution.** Not necessarily. A latency target may justify the extra cost. Compare completed useful work, TTFT/TPOT by workload and cost per successful request under the same admitted population. Conversely, higher aggregate utilization can hide worse tail latency or starved tenants. Choose the objective before judging the change.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "Large-Model Inference" contained 54 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Decode Latency Lower Bound From Bandwidth.** Suppose model weights are 140GB. Assume serving group provides effective aggregate memory bandwidth: $B_{\mathrm{mem}}=4\mathrm{TB}/s$. Ignoring everything else, reading weights once takes: $T \geq \frac{140\mathrm{GB}}{4000\mathrm{GB}/s} = 35\mathrm{ms}$. That gives an approximate upper limit: $\frac1{0.035} \approx28.6$ tokens/s for batch 1. This is only a rough lower bound because actual kernels, communication, KV reads, and inefficiencies add overhead. But it explains a key serving phenomenon:

**decode speed can be limited by how fast weights move, not how many FLOPs the GPU advertises.**

**Why Batching Helps Decode So Much.** Suppose batch size: $B=1$. Read model weights once to generate one token. Now suppose $B=32$. The same weight matrix can be used for 32 tokens from 32 sequences. The weight-read cost is amortized across 32 tokens. Arithmetic performed per byte of weight increases. This raises arithmetic intensity: $\mathrm{AI} \uparrow$ and improves accelerator utilization. Therefore continuous batching is particularly valuable for autoregressive decode.

**Deriving Attention FLOPs.** For one layer with hidden dimension H, sequence length S: Queries: $`Q=\mathrm{XW}_Q`$. Keys: $`K=\mathrm{XW}_K`$. Values: $`V=\mathrm{XW}_V`$. Projection cost is largely included in parameter FLOPs. Attention score: $\mathrm{QK}^\top$. Each head approximately costs: $2S^2d_h$. Across: $N_q$ query heads: $2S^2N_qd_h = 2S^2H$. Then multiplying attention probabilities by V: $2S^2H$. So attention interaction math is approximately $4S^2H$ FLOPs per layer. Across L layers:

```math
F_{\text{attention interaction}} \approx 4\mathrm{LS}^2H.
```

This is a useful estimate.

**Why Query Heads Do Not Determine KV Cache in GQA.** In grouped-query attention: $N_q>N_{\mathrm{kv}}$. Multiple query heads share a KV head. KV cache stores only keys and values. Therefore memory depends on: $N_{\mathrm{kv}}$, not: $N_q$. That is a central serving advantage of GQA.

**KV Cache Across Tensor Parallel GPUs.** If attention heads are tensor-parallel sharded, KV cache can also be distributed. Suppose $\mathrm{TP}=8$ and KV heads distribute evenly. Per-GPU KV memory:

```math
M_{\mathrm{KV},\mathrm{GPU}} \approx \frac{M_{\mathrm{KV}}}{\mathrm{TP}}
```

for that partitioning. But the model replica as a whole still consumes the full aggregate KV memory. Increasing TP can therefore increase per-replica KV capacity by adding aggregate HBM. This can be one reason higher TP is useful even when weights technically fit at lower TP.

**Weight Memory Under INT8.** 70B INT8: 70GB. This can theoretically fit on one 80 GB accelerator. But remaining: 10GB is small for KV, runtime, and workspaces. So one-GPU serving may still be constrained. TP=2 with INT8 gives much more KV headroom. Again, “model fits” is not equivalent to “good serving configuration.”

**Why INT4 Can Improve Decode Speed.** Suppose BF16 model requires reading: 140GB weights/token-step. INT4 roughly 35GB. If memory bandwidth is the limiting factor, theoretical weight-transfer time falls approximately 4×. Real speedup is lower because dequantization, scales, activations, attention, communication, and kernel inefficiencies remain. But the direction is clear:

**weight quantization directly attacks decode's bandwidth bottleneck.**

**Why Quantization Can Help Less During Prefill.** Prefill is often compute-bound. If the hardware's low-precision kernels are not proportionally faster, reducing weight bandwidth may not yield equivalent speedup. Thus quantization can produce much larger relative gains in decode than prefill. Again, prefill and decode need separate performance analysis.

**Why Contiguous KV Allocation Is Bad.** Suppose maximum context: $S_{\max }=32K$. Traditional system reserves KV buffer for 32K per request. Request actually uses 2K. About 94% of reserved memory is wasted. With many variable-length requests, this destroys concurrency. Exact contiguous allocations also fragment memory.

**Prefix Sharing Across Concurrent Requests.** Suppose 100 concurrent requests share the same 8K system prefix. Without sharing: $100\times M_{\mathrm{KV}}(8K)$. With immutable shared pages: $1\times M_{\mathrm{KV}}(8K)$ plus per-request suffixes. This can save huge amounts of HBM. Prefix sharing is both a compute and memory optimization.

**MoE Serving Bottleneck.** Router imbalance. Suppose one expert receives: $4\times$ average token count. That GPU becomes bottleneck. Other experts idle. Throughput drops. Load balancing during model training has direct serving consequences.

**MoE Batch Benefits.** With larger batches, token routing has more opportunities to balance experts. At batch 1 with one active sequence, few tokens exist per step. MoE hardware utilization can be poor. This is another reason serving very sparse models at low concurrency is difficult.

**Shortest-Remaining-Processing-Time Intuition.** If goal is minimize average latency, prioritize short jobs. But estimating output length is difficult. Prompt length is known. Generated length is uncertain. You can use requested max tokens, historical task type, or predicted length. This creates another ML scheduling opportunity.

**Why KV Quantization Becomes More Important at Long Context.** Weights remain fixed. KV memory grows with S. At 128K or 1M contexts, KV may dominate available memory. Weight quantization alone may no longer be enough. Therefore long-context serving increasingly motivates KV compression.

**State-Space/Recurrent Alternatives.** Architectures with recurrent or state-space memory can have per-token state not scaling linearly with context in the same way as Transformer KV cache. This can improve long-sequence inference. But quality, training ecosystem, and parallelism differ. In an interview, acknowledge alternatives only if relevant. Do not assume Transformer KV architecture is the only possible sequence model.

**Medusa/Multiple Prediction Heads Principle.** Another idea predicts multiple future tokens from one hidden representation using additional heads. Then verify/use them. This resembles multi-token prediction at inference. The common theme is breaking strict one-target-forward-per-token sequentiality.

**Why Autoregression Is the Fundamental Bottleneck.** Generation factorization: $P(y) = \prod_tP(y_t\mid y_{< t})$ creates dependency: $y_t \rightarrow y_{t+1}$. You cannot compute exact next-token sequence completely in parallel. Most decoding optimizations seek to predict or verify multiple future positions despite this dependency. This is why output generation is fundamentally harder to parallelize than prefill.

**Beam Search Costs.** Beam width: B. Maintain B hypotheses. This increases KV state and compute roughly with beam count, though prefix sharing helps. For open-ended chat, beam search often provides poor cost-quality trade-off. For translation or structured sequence generation, it may still be useful. Serving architecture should reflect decoding algorithm.

**Detokenization and Streaming.** Tokens must be converted back to text incrementally. Unicode/subword boundaries can delay display of some token fragments. Streaming infrastructure also needs network backpressure. At massive scale, connection handling itself can become substantial. LLM serving is not just GPU kernels.

**Heterogeneous Request Classes.** Short chat: $S_{\mathrm{in}}=500, S_{\mathrm{out}}=200$. Long document: $S_{\mathrm{in}}=100K, S_{\mathrm{out}}=1000$. These should perhaps not share one queue. The long request can destroy short-request TTFT. Separate pools or class-aware scheduler may improve both.

**But Compute May Limit Earlier.** Suppose TP=4 replica supports only 32 active sequences before: TPOT>50ms. Then effective concurrency is $\min(64,32)=32$. Memory capacity is not necessarily serving capacity. Use:

```math
C= \min( C_{\mathrm{memory}}, C_{\mathrm{compute}}, C_{\mathrm{latency}}, C_{\mathrm{network}} )
```

**Long Prompts Can Flip Bottleneck.** Suppose average prompt becomes 20K instead of 4K. Input rate becomes 300K/s. Now prefill requires 15 replicas at same benchmark. The dominant capacity axis changes entirely. This is why model fleet planning requires real request-length distributions.

**Service-Level Throughput Curve.** Benchmark: $\mathrm{batch} \rightarrow (\mathrm{tokens}/s,\mathrm{TPOT})$. Example $`B=8: 400~\mathrm{tokens}/s,~20\mathrm{ms}`$ $`B=32: 1200,~27\mathrm{ms}`$ $`B=64: 1800,~36\mathrm{ms}`$ $`B=128: 2200,~58\mathrm{ms}`$.
If SLO: TPOT<50ms, batch 64 may be optimum. Batch 128 has higher throughput but violates SLO. This is exactly how configuration should be selected.

**Scheduler Should Operate Against SLO.** Do not maximize: GPU utilization. Maximize useful throughput subject to TTFT, TPOT, memory, fairness. A GPU at 100% utilization while users wait 20 seconds is not a successful system. Hardware utilization is a means, not objective.

**Weight Sharing Across Replicas?** GPU replicas generally need their own weight copies. If one node hosts multiple replicas on separate GPUs, each GPU stores relevant weights. Large model serving therefore consumes huge aggregate HBM. This is why quantization can translate directly into fleet size reductions.

**Speculative Small-to-Large Cascade.** Small model can both answer easy requests and serve as draft for large model on hard requests. This can reuse infrastructure conceptually. But routing and speculative decoding are different functions. A model good at answering simple tasks is not necessarily optimal as draft distribution approximator.

**Long-Context Quantization Testing.** Quantization errors can accumulate differently at long sequences. KV quantization especially should be tested at 8K, 32K, 128K or actual context range. Short benchmark alone may miss degradation.

**Example: Choosing GQA Heads.** Suppose $N_q=64$. Options: $N_{\mathrm{kv}}=64$ MHA, 8 GQA, 1 MQA. Serving memory ratio: 64:8:1. Quality may not follow same ratio. Architecture search therefore includes inference-efficiency objectives. This is not a post-training optimization only.

**Quantizing Weights Frees KV Space.** Same 100B model INT8: 100GB. Now available: 500GB rather than 400 in this simplified example. Memory concurrency rises: $500/12\approx41$. If quantization also accelerates decode, both compute and memory capacity improve. This can have multiplicative fleet benefits.

**Quantizing KV Has Larger Long-Context Effect.** If KV goes BF16: 12GiB to approximately INT8: 6GiB, memory concurrency doubles from 33 to roughly 66 in the same 400GB pool. For long-context services, KV quantization can be more impactful than additional weight compression once weights already occupy a minority of HBM.

**Load-Testing Matrix.** For example test: $S_{\mathrm{in}}\in\lbrace 512,4K,32K,128K\rbrace$ $S_{\mathrm{out}}\in\lbrace 64,512,2K\rbrace$
and multiple concurrency levels. Collect: TTFT, TPOT, throughput, HBM, OOM, queueing. Then build capacity model. This is how you avoid guessing.

**Bursty Traffic.** Suppose average: 10QPS but traffic arrives in bursts of 100 requests within one second. Average capacity looks fine. Queueing SLO fails. Autoscaling cannot react instantly. Need warm headroom or admission control. Arrival process matters.

**Conversation Summarization as Inference Optimization.** Summarizing old turns reduces context: $S\downarrow$. That reduces: prefill, KV, attention. So conversation-memory design directly affects serving cost. Quality and infrastructure are coupled. This links Step 12 to Step 13.

**Speculation Plus Short Outputs.** Speculative decoding is less useful if outputs are only 5 tokens. Setup/draft overhead dominates. It is more useful for longer generation where per-token savings accumulate. Again, workload distribution matters.

**Prefix Cache Plus Long Shared Prompts.** Prefix caching is most useful when prefix is both: long and frequently reused. If every system prompt is unique per request, little benefit. Cache optimizations should be selected based on reuse structure.

**Why Smaller Models Can Be Much More Than Proportionally Cheaper.** Smaller model means fewer weight bytes. May fit on one GPU instead of TP group. Removes communication. Leaves more KV memory. Supports more replicas per node. Cold-start faster. So moving 70B to 8B can reduce cost far more than the raw parameter ratio suggests. Serving topology changes discontinuously.

**Frontier Serving Failure: TPOT Spikes Only on Long Prompts.** Likely causes include large KV cache, attention bandwidth, prefill interference, or memory pressure causing scheduler/preemption effects. Check: TPOT vs context length, HBM bandwidth, KV occupancy, prefill overlap. If only long contexts degrade, weight compute may not be the issue.

**Failure: TTFT Good, TPOT Bad.** Prefill capacity is healthy. Decode is bottleneck. Possible fixes:

```math
\mathrm{larger}/\mathrm{continuous} \mathrm{batch}, \mathrm{weight} \mathrm{quantization}, \mathrm{lower} \mathrm{TP} \mathrm{communication}, \mathrm{more} \mathrm{decode} \mathrm{replicas}, \mathrm{speculative} \mathrm{decoding}
```

If disaggregated, scale decode pool. This diagnosis should be immediate.

**Failure: TTFT Bad, TPOT Good.** Decode is healthy. Prefill/queueing is bottleneck. Possible fixes:

```math
\mathrm{more} \mathrm{prefill} \mathrm{capacity}, \mathrm{prefix} \mathrm{cache}, \mathrm{shorter} \mathrm{context}, \mathrm{query}/\mathrm{context} \mathrm{compression}, \mathrm{chunked} \mathrm{prefill}, \mathrm{separate} \mathrm{prefill} \mathrm{pool}
```

Do not optimize decode.

**Failure: GPU Utilization Low, TPOT High.** Maybe memory-bandwidth-bound. Compute utilization metric can be low while HBM bandwidth near peak. Check roofline. If bandwidth-bound, increasing compute capability will not help much. Weight quantization or batching is more relevant.

**Failure: Increasing Batch Does Not Improve Throughput.** Possible causes:

```math
\mathrm{already}~\mathrm{compute}\text{-}\mathrm{bound}, \mathrm{KV}~\mathrm{bandwidth}~\mathrm{bottleneck}, \mathrm{communication}, \mathrm{scheduler}, \mathrm{memory}~\mathrm{pressure}
```

Maybe batch size crossed regime where per-step cost grows proportionally. Use roofline and kernel profile. Do not assume batching always helps indefinitely.

**Failure: New Quantized Model Uses Less Memory but Is Not Faster.** Possible because kernel dequantization overhead, compute-bound prefill, unsupported low-bit hardware, communication dominating, or batch already high enough that weight bandwidth was not the bottleneck. Memory reduction and speedup are different.

**Failure: Prefix Cache Hit Rate High but TTFT Barely Improves.** Maybe prefix was short. Maybe queueing dominates. Maybe user-specific suffix remains huge. Maybe cache stored on CPU and transfer cost high. Always compare saved prefill compute against total critical path.

**Failure: Speculative Decoding Is Slower.** Draft model too expensive. Acceptance rate too low. Batch regime already efficient. Verification kernel poor. Extra scheduling overhead. Measure: draft cost, acceptance, target iterations. Speculation is not guaranteed win.

**DeepMind-Style Prompt: “Serve a 100B Model at 50 Tokens/s”.** You should immediately convert: 50tokens/s to $\mathrm{TPOT}=20\mathrm{ms}$. Then estimate weights. BF16: 200GB. So likely multi-GPU. Suppose TP=4. Ask whether 20 ms/token is realistic given aggregate memory bandwidth and communication. Use bandwidth lower bound:

```math
T_{\text{weights}} \gtrsim \frac{200\mathrm{GB}} {B_{\text{aggregate}}}
```

If aggregate effective HBM bandwidth: 12TB/s, ideal weight read: 16.7ms. There is almost no room for KV reads, attention, collectives, or inefficiency. So 50 tokens/s batch-1 may be extremely challenging in BF16. Quantization or speculative decoding likely required. That is a strong first-principles answer.

**DeepMind-Style Prompt: “Support 128K Context”.** Do not only say: “Use RoPE scaling.” System answer should include:

```math
\mathrm{KV}~\mathrm{memory}, \mathrm{prefill}~\mathrm{FLOPs}, \mathrm{attention}~\mathrm{complexity}, \mathrm{TTFT}, \mathrm{scheduler}, \mathrm{admission}~\mathrm{control}
```

Calculate KV. Ask whether architecture uses GQA. Consider FlashAttention/context parallelism. Potentially KV quantization. Separate long-context traffic pool. Context-window support is both a modeling and serving problem.

**DeepMind-Style Prompt: “Why Is Decode Slow?”.** Strong answer: “I would determine whether we're in the low-batch memory-bandwidth regime. For a dense model, one decode token requires roughly 2P FLOPs but also reads a large fraction of the weights. At batch one, arithmetic intensity is approximately one FLOP per byte in BF16, so decode can be bandwidth-bound well below peak tensor-core throughput. I would inspect HBM bandwidth, batch size, TP collective time, and KV traffic before changing kernels.” That is the correct level.

**DeepMind-Style Prompt: “How Would You Increase Throughput?”.** First determine bottleneck. If low-batch decode: continuous batching, quantization. If prefill compute-bound: better kernels, lower precision, more compute. If TP communication: reduce TP, improve topology. If KV memory: GQA/KV quantization/paging. If mixed prefill/decode interference: disaggregate or schedule. No single universal answer.

**Amazon-Style Prompt: “Design an Enterprise LLM Endpoint”.** You should translate product requirements into serving architecture. Suppose p95 TTFT<2s, p95 TPOT<60ms, 20QPS, private data isolation. Estimate prompt/output token distributions. Choose model size and precision. Determine TP degree. Calculate replicas from token capacity. Reserve failure headroom. Use bounded batching. Admission-control long contexts. Possibly dedicate tenant capacity if isolation demands it. Monitor per-tenant SLO and cost. This links business and hardware reasoning.

**Example Complete Capacity Calculation.** Assume 70B INT8. Weights: 70GB. Choose TP=2 across two 80 GB GPUs: 160GB aggregate. Suppose runtime reserve: 20GB. KV pool: 70GB. Assume GQA cache: 0.3MB/token. Active-token memory capacity: $\frac{70\mathrm{GB}}{0.3\mathrm{MB}} \approx233K$ tokens. Suppose average active sequence length: 6K. Memory supports: $\approx38$ sequences. Benchmark shows TPOT SLO allows only 24 concurrent. So compute limit: 24. At that concurrency replica outputs: 900tokens/s. Traffic requires 7000tokens/s. Minimum replicas: $7000/900 \approx7.8 \Rightarrow8$. At 60% target utilization: $8/0.6 \approx13.3$. Provision roughly 14 replicas, then consider zone/node failure requirement. Each replica uses 2 GPUs: 28GPUs. This is the style of calculation expected.

**The Five Fundamental Bottlenecks.** For large-model inference, classify problems into:

**compute**

**HBM bandwidth**

**HBM capacity**

**interconnect**

**scheduler/queueing.**

Most advanced performance questions reduce to identifying which one is dominant.

**The Five Most Important Equations.** Model weight memory:

```math
M_W=P\thinspace b_w
```

Approximate dense forward compute:

```math
F\approx2P\times \mathrm{tokens}
```

KV cache:

```math
M_{\mathrm{KV}} = 2\mathrm{LSN}_{\mathrm{kv}}d_hb
```

Queue/concurrency:

```math
N_{\text{in flight}}\approx\lambda W
```

Roofline:

```math
\mathrm{Perf} \leq \min(F_{\mathrm{peak}},\mathrm{AI}\thinspace B_{\mathrm{mem}})
```

If these are automatic for you, you can reason through a large fraction of inference-system questions from first principles.

**The Most Important Architectural Distinctions.** You should now be able to distinguish: prefill ≠ decode. weight memory ≠ KV memory. memory capacity ≠ memory bandwidth.

```math
\text{per-user token speed} \neq \text{aggregate token throughput}
```

model fits ≠ model serves well. more tensor parallelism ≠ more throughput.

```math
\text{quantization reduces memory} \neq \text{quantization always reduces latency}
```

```math
\text{long context support} \neq \text{long context is economically practical}
```

Those distinctions are more important than memorizing any serving framework.

**What a Frontier-Level Answer Sounds Like.** For: “Design serving for a 100B model with interactive latency.” A strong response would sound like: “I would first separate the prefill and decode workload because their bottlenecks differ. BF16 weights alone are about 200 GB, so one GPU is impossible and even three 80 GB devices leave almost no KV headroom; I would likely begin with TP=4 or a lower-precision representation. The minimum TP should be chosen not only from weight memory but also from target KV concurrency.” Then: “For decode, I would reason from memory bandwidth rather than peak FLOPs. At low batch, a dense model has arithmetic intensity on the order of one FLOP per byte for BF16 weights, so decode can be HBM-bandwidth-bound. Continuous batching improves weight reuse; weight quantization attacks the bandwidth bottleneck directly. I would choose the largest active decode batch that still meets the TPOT SLO.” Then: “For prefill, long prompts produce large GEMMs and are more compute-heavy. I would use FlashAttention and potentially context parallelism for extreme sequence lengths. If long prefills interfere with ongoing decodes, I would evaluate chunked prefill or prefill/decode disaggregation, but only if KV-transfer cost is acceptable.” Then: “Memory would be managed with paged KV allocation, prefix sharing where system prompts repeat, and token-based admission control. I would benchmark TTFT and TPOT over the real prompt/output-length distribution, because QPS alone is not a meaningful capacity metric for generative serving.” That is the level of reasoning expected in a serious frontier-system discussion.

## Fundamentals and follow-up

### Inference admission and queues

**Fundamentals.** One worker can complete 50 equal requests per second. Requests arrive at 60 per second continuously. What is the average backlog increase if all requests are admitted?

**Follow-up.** An LLM worker sees short and long requests with variable token counts. Give a more robust admission policy than a fixed count of in-flight requests.

### Worked solutions

**Fundamentals.** It grows by approximately $60-50=10$ requests per second after any start-up transients, because arrivals outpace completions.

**Follow-up.** Track queued prefill work, estimated decode tokens and reserved KV memory. Admit when predicted delay and memory remain inside their budgets, with request estimates bounded by declared output limits. Measure deadline misses and rejection rates across length strata so the policy's capacity trade-off is visible.

## Further reading

Gyeong-In Yu et al., "Orca: a distributed serving system for transformer-based generative models" (OSDI 2022). Woosuk Kwon et al., "Efficient memory management for large language model serving with PagedAttention" (SOSP 2023). Amey Agrawal et al., "Taming throughput-latency tradeoff in LLM inference with Sarathi-Serve" (OSDI 2024), on chunked prefill. Yinmin Zhong et al., "DistServe" (OSDI 2024); Pratyush Patel et al., "Splitwise" (ISCA 2024); Ruoyu Qin et al., "Mooncake" (2024). Lianmin Zheng et al., "SGLang: efficient execution of structured language model programs" (2024). Yaniv Leviathan, Matan Kalman and Yossi Matias, "Fast inference from transformers via speculative decoding" (ICML 2023); Tianle Cai et al., "Medusa" (2024). Reiner Pope et al., "Efficiently scaling transformer inference" (MLSys 2023). Chapter 44 derives the performance model, Chapter 42 parallelism, and Chapter 45 quantization.

*Added for the theory sections (November 2026):* Sheng et al., "Fairness in serving large language models" (OSDI 2024, arXiv:2401.00588); Zheng et al., "SGLang" (2023, arXiv:2312.07104); Qin et al., "Mooncake" (2024, arXiv:2407.00079); Sun et al., "Llumnix" (OSDI 2024, arXiv:2406.03243); Sheng et al., "S-LoRA" (2023, arXiv:2311.03285); Chen et al., "Punica" (2023, arXiv:2310.18547); Fu et al., "ServerlessLLM" (OSDI 2024, arXiv:2401.14351); Miao et al., "SpotServe" (2023, arXiv:2311.15566); Liu et al., "Andes" (2024, arXiv:2404.16283); Stojkovic et al., "DynamoLLM" (2024, arXiv:2408.00741); DeepSeek-AI, "DeepSeek-V3 technical report" (2024, arXiv:2412.19437); Demers, Keshav and Shenker, "Analysis and simulation of a fair queueing algorithm" (SIGCOMM 1989).

**Primary course material (Appendix E).** [D02: Machine Learning Systems, Volume II: Scaling Machine Learning Systems (preview)](source:D02); [D04: CMU 10-414/714 Deep Learning Systems: Algorithms and Implementation, Fall 2026 slides](source:D04); [D05: MIT 6.5940 TinyML and Efficient Deep Learning Computing, Fall 2024 slides](source:D05); [D11: Large-model inference and serving systems](source:D11).
