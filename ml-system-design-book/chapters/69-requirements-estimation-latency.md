# Requirements, metrics, estimation, and latency budgets

Suppose the recommendation page has 120 milliseconds to respond. Finding candidate items takes 25 milliseconds, and ranking them takes 55 milliseconds. If one must finish before the other starts, that leaves 40 milliseconds for network calls, eligibility checks, and any time spent waiting for a worker. If three feature requests can run concurrently, their contribution is the time until the last required response. The budget depends on which operations have to wait for each other.

The numbers above are useful as a sketch. Before promising a latency target, ask how it is measured, what traffic level it must tolerate, and what the service can do when one dependency is slow. An estimate should support a decision about the design and tell you which measurement could change that decision.

## Functional and non-functional requirements

**Functional requirements** describe what the system does: given a user and a context, return 50 ranked products; given a transaction, return approve, challenge or decline; given a conversation and documents, return an answer with citations. They define inputs, outputs and the decision. They are usually stated in the prompt, though often loosely.

**Non-functional requirements** describe how well the system must do it, and they shape the architecture far more than the functional ones. They include **latency** (often as a percentile, such as p99 under 100 ms), **throughput** (peak requests or tokens per second), **availability** (the fraction of time or of requests served correctly), **freshness** (how quickly new information must influence decisions), **consistency** (whether all replicas must agree), **durability** (what data must never be lost), **cost**, **privacy and compliance** (what data may be stored, where, for how long), **safety** (which actions must never be taken), and **explainability or auditability**. Two systems with the same functional requirement, "recommend items", may have entirely different architectures because one must respond in 30 ms on a mobile feed and the other can precompute an email digest overnight.

The questions that elicit requirements are few, and they should be asked in the first minutes. Who uses the system, and how many of them? How many requests per day, and how peaky is the traffic? What latency is acceptable, at which percentile, measured where? How fresh must the information be? What happens if the system is unavailable: is there a fallback? What labels or feedback exist, and when do they arrive? Are there regulatory, privacy or safety constraints? What does a mistake cost, and are the costs asymmetric? When the interviewer leaves a number open, propose one and state it as an assumption: "I'll assume about 100 million daily users and a peak of 100,000 requests per second; the design changes if that's off by an order of magnitude, and I'll point out where." Repeatedly asking for every number signals an inability to move forward under uncertainty.

## Numbers worth remembering

Estimates need anchors. The following values are orders of magnitude, adequate for design reasoning; current hardware specifications should be checked when precision matters, and actual performance should be benchmarked.

| Quantity | Approximate value |
|---|---|
| Seconds per day | 86,400, about $10^5$ |
| Main-memory reference | about 100 ns |
| Random read from an NVMe SSD | tens of microseconds |
| Sequential read from an NVMe SSD | several GB/s per drive |
| Round trip within a datacenter | 0.1–0.5 ms |
| Round trip between continents | 70–150 ms |
| Ethernet or InfiniBand link | 100–400 Gb/s, that is 12.5–50 GB/s |
| NVLink between GPUs in one server (H100 generation) | about 900 GB/s per GPU, aggregate bidirectional |
| HBM bandwidth of one H100 SXM GPU | about 3.35 TB/s |
| HBM capacity of one H100 | 80 GB |
| Dense BF16 throughput of one H100 SXM | about $10^{15}$ FLOP/s (989 TFLOP/s) |
| Bytes per parameter | 4 (FP32), 2 (BF16/FP16), 1 (FP8/INT8), 0.5 (INT4) |
| Forward-pass cost of a dense transformer | about $2P$ FLOPs per token for $P$ parameters |
| Training cost of a dense transformer | about $6P$ FLOPs per token |

A few ratios are worth deriving rather than memorizing. The H100's ratio of compute to memory bandwidth is about $989\times10^{12}/3.35\times10^{12}\approx300$ floating-point operations per byte. A computation that performs fewer operations per byte loaded from memory is limited by bandwidth, not by arithmetic; this is the **roofline** argument (Chapters 38 and 98). Autoregressive decoding of a language model at batch size one performs about two operations per parameter, that is, one per byte of 16-bit weights, so it is limited by memory bandwidth by a factor of hundreds. Batching $b$ sequences reuses each loaded weight $b$ times and raises the intensity to about $b$ operations per byte, which is why serving engines batch aggressively (Chapter 89).

## A pattern for back-of-the-envelope estimates

Most first-pass estimates follow one pattern: a population, multiplied by a rate per member, multiplied by a size per event. From it:

```math
\text{QPS}_{\text{avg}} = \frac{\text{events per day}}{86{,}400},\qquad
\text{QPS}_{\text{peak}} = \alpha\thinspace\text{QPS}_{\text{avg}},
```

where the peak factor $\alpha$ is typically 2–5 for consumer traffic with a daily cycle and larger for event-driven spikes (a product launch, a sports final). Storage over a retention period $T$ is

```math
S = N_{\text{events/day}}\times s_{\text{event}}\times T\times r,
```

with replication factor $r$ (often 3 for durable storage). Bandwidth is requests per second times bytes per request. The number of serving machines is

```math
N_{\text{machines}} = \frac{\text{QPS}_{\text{peak}}}{\text{QPS}_{\text{machine}}\times U_{\text{target}}},
```

where $`\text{QPS}_{\text{machine}}`$ is the measured throughput of one machine at the required latency percentile and $U_{\text{target}}<1$ is the target utilization, which leaves headroom for bursts, failures and deployments. The next section explains why $U_{\text{target}}$ is usually 0.5–0.7 rather than 0.95. Redundancy across failure domains adds more: if the service must survive the loss of one of three zones, each zone needs capacity for half the load, so total provisioned capacity is 1.5 times the peak.

Be honest about which inputs are measured. "How many requests per second can one GPU handle?" has no answer without the model, the sequence lengths, the batch policy, the hardware and the latency target. The right answer is: "I would benchmark it under the expected request distribution; for planning, if one server sustains 2,000 requests per second at the required p99, then 200,000 at peak needs about 100 servers before headroom and redundancy." The interviewer is checking that you know which numbers are assumptions.

### How uncertain is an estimate?

A back-of-the-envelope estimate is a product of uncertain factors, and its uncertainty can be propagated with one line of algebra. If the estimate is $E=\prod_kX_k$ and each factor is known only to within a range, a convenient model is that each $X_k$ is log-normal: $\ln X_k\sim\mathcal N(\mu_k,s_k^2)$. A stated 90% range $[\ell_k,h_k]$ then fixes $\mu_k=\tfrac12(\ln\ell_k+\ln h_k)$ and $s_k=(\ln h_k-\ln\ell_k)/(2\times1.645)$. Because logarithms of independent factors add,

```math
\ln E\sim\mathcal N\Big(\sum_k\mu_k,\ \sum_ks_k^2\Big),
```

The median is the product of the factors’ geometric midpoints. The central 90% interval is $\exp(\sum_k\mu_k\pm1.645\sqrt{\sum_k s_k^2})$. Multiplying all the interval endpoints treats the log-widths as if their extremes occurred together. Under independent log-normal factors the log standard deviations combine in quadrature. The contribution $s_k^2/\sum_j s_j^2$ shows where better measurement can most reduce the modeled uncertainty.

For correlated factors, suppose their logarithms are **jointly** normal. The variance of the log product is $\sum_k s_k^2+2\sum_{i< j}\mathop{\mathrm{Cov}}\nolimits (\log X_i,\log X_j)$. Positive covariance widens the interval and negative covariance can narrow it. For example, if the number of users and uploads per user both rise during popular events, begin by measuring their joint variation at a common time resolution. Independent estimates made on mismatched periods can miss the shared peak.

The laboratory estimates one year of photo storage from five factors: 20–100 million daily users, 0.5–4 uploads per user per day, 1–5 MB per upload, 365 days, and a replication factor of 2–3. The median is 126 PB with an analytic 90% interval of 27 to 599 PB; a Monte Carlo simulation gives 27 to 596 PB. Multiplying the range ends gives 7 to 2,190 PB, more than three times wider on each side. The number of uploads per user carries 45% of the log-variance, the user count and the upload size 27% each, and replication 2%, so the first question to ask is how often people upload.

```python
import numpy as np, math
# Estimate = product of uncertain factors, each given as a 90% range [lo, hi] and modelled as log-normal.
eu_rng = np.random.default_rng(6901)
eu_factors = {                       # storage for a photo service, one year
    'daily users':        (2e7, 1e8),
    'uploads per user':   (0.5, 4.0),
    'MB per upload':      (1.0, 5.0),
    'days retained':      (365, 365),
    'replication':        (2.0, 3.0),
}
z90 = 1.6449                         # a 90% interval spans +/- 1.645 standard deviations
mu = {k: (math.log(lo) + math.log(hi)) / 2 for k, (lo, hi) in eu_factors.items()}
sd = {k: (math.log(hi) - math.log(lo)) / (2 * z90) for k, (lo, hi) in eu_factors.items()}
m, s = sum(mu.values()), math.sqrt(sum(v ** 2 for v in sd.values()))
to_pb = 1e-9                         # MB -> PB
print(f"median {math.exp(m)*to_pb:.0f} PB, analytic 90% interval [{math.exp(m - z90*s)*to_pb:.0f}, {math.exp(m + z90*s)*to_pb:.0f}] PB")
draws = np.exp(sum(eu_rng.normal(mu[k], sd[k], 200_000) for k in eu_factors))
lo, hi = np.quantile(draws, [0.05, 0.95])
print(f"Monte Carlo 90% interval [{lo*to_pb:.0f}, {hi*to_pb:.0f}] PB; product of range ends [{np.prod([v[0] for v in eu_factors.values()])*to_pb:.0f}, {np.prod([v[1] for v in eu_factors.values()])*to_pb:.0f}] PB")
for k in eu_factors:
    print(f"  share of log-variance from {k:16s} {sd[k]**2 / s**2:.2f}")
```

## Queueing: why utilization and latency trade off

Throughput and latency are linked by queueing, and three results cover most interview needs.

**Little's law.** In any stable system, the average number of requests in the system $L$ equals the arrival rate $\lambda$ times the average time a request spends in the system $W$:

```math
L = \lambda W.
```

It holds regardless of arrival or service distributions. It converts between concurrency and latency: a service receiving 10,000 requests per second with a mean latency of 50 ms has on average 500 requests in flight, which determines connection pools, thread counts, and, for language models, the number of concurrent sequences whose key–value caches must fit in memory.

**The M/M/1 queue.** Suppose requests arrive as a Poisson process with rate $\lambda$ and a single server processes them one at a time with exponentially distributed service times of rate $\mu$ (mean service time $1/\mu$). The utilization is $\rho=\lambda/\mu$, and the system is stable only if $\rho<1$. The number of requests in the system is geometrically distributed, $P(n)=(1-\rho)\rho^n$, so its mean is $L=\rho/(1-\rho)$, and by Little's law the mean time in the system is

```math
W = \frac{L}{\lambda} = \frac{1}{\mu-\lambda} = \frac{1/\mu}{1-\rho}.
```

For first-come-first-served service, the time in the system is itself exponential with rate $\mu-\lambda$, so its $q$-quantile is $t_q=-\ln(1-q)/(\mu-\lambda)$, and the 99th percentile is $\ln 100/(\mu-\lambda)\approx4.6\thinspace W$. With a service time of 1 ms ($\mu=1000$ per second), the mean latency is 2 ms at $\rho=0.5$, 10 ms at $\rho=0.9$, and 100 ms at $\rho=0.99$; the p99 is 9 ms, 46 ms and 460 ms. Latency grows like $1/(1-\rho)$: the last few percent of utilization are bought with an explosion of delay. This is why services are provisioned to run at 50–70% utilization at peak, and why "the machines are only 60% busy" is not evidence of waste.

Real services have several servers and less variable service times. For $c$ parallel servers (the M/M/c queue), the probability that an arriving request must wait is given by the Erlang C formula, and pooling helps: $c$ servers sharing one queue achieve much lower waiting time at the same utilization than $c$ separate queues, because a request never waits behind a busy server while another is idle. This is the argument for a shared load balancer with a single queue over random assignment to independent queues. For general service-time distributions with one server (M/G/1), the Pollaczek–Khinchine formula gives the mean waiting time $W_q=\lambda\thinspace\mathbb E[S^2]/\big(2(1-\rho)\big)$, which grows with the second moment of the service time: highly variable requests (a mix of short and very long prompts, say) produce much longer queues than uniform ones at the same utilization. Separating requests by size, or bounding their size, reduces queueing.

**Load balancing.** Assigning each request to a uniformly random server leads to imbalance; assigning it to the shortest queue is better but requires global state. A classic result (Mitzenmacher, "the power of two choices") shows that sampling two servers at random and choosing the less loaded reduces the maximum queue length exponentially compared with one random choice. Many production load balancers use this idea, or least-outstanding-requests routing.

### The power of two choices, derived

The single-server formulas above extend to pools, and two results carry most of the reasoning. For a single queue with general service times, the Pollaczek–Khinchine formula and Kingman's approximation for general arrivals, and for $c$ servers sharing one queue, the Erlang C formula with square-root staffing, are derived and checked by simulation in Chapter 44; this section derives the result for the opposite architecture, $N$ servers with separate queues and a router that sees only a few of them.

Consider $N$ servers, each serving one job at a time in first-come order with exponential service of rate 1, and Poisson arrivals of total rate $\lambda N$ with $\lambda<1$. Each arrival samples $d$ servers uniformly at random and joins the one with the fewest jobs. Let $s_i$ be the fraction of servers with at least $i$ jobs, so $s_0=1$ and $s_1=\lambda$ (the fraction busy equals the load). In the limit of many servers the fractions evolve deterministically (a mean-field limit, proved by Mitzenmacher and by Vvedenskaya, Dobrushin and Karpelevich). The number of servers with at least $i$ jobs grows when an arrival joins a server that has exactly $i-1$ jobs. That happens when the least loaded of the $d$ sampled servers has exactly $i-1$ jobs, that is, when all $d$ samples have at least $i-1$ jobs but not all have at least $i$, which has probability $s_{i-1}^d-s_i^d$. It falls when a server with exactly $i$ jobs completes one, at rate $s_i-s_{i+1}$ per server. Hence

```math
\frac{ds_i}{dt}=\lambda\big(s_{i-1}^d-s_i^d\big)-\big(s_i-s_{i+1}\big),
```

and summing the stationary equations from $i$ upward (the terms telescope, and $s_j\to0$) gives $s_i=\lambda s_{i-1}^d$, so

```math
s_i=\lambda^{\frac{d^i-1}{d-1}}\quad(d\ge2),\qquad s_i=\lambda^i\quad(d=1).
```

With one random choice the queue lengths decay geometrically, as for independent M/M/1 queues. With two choices they decay **doubly exponentially**: at $\lambda=0.9$, the fraction of servers with at least four jobs is $0.9^{15}\approx0.21$ instead of $0.9^4\approx0.66$. By Little's law the mean response time is $\frac1\lambda\sum_{i\ge1}s_i$, which at $\lambda=0.9$ is 10 for random routing and 2.61 for two choices. Most of the gain comes from the second sample; a third helps much less. The result explains why load balancers that probe two backends, or route by least outstanding requests among a few, are close to the ideal of joining the shortest queue at a fraction of the coordination cost, and why purely random or round-robin routing behaves like independent queues. Two cautions apply: the information must be fresh, since routing on stale queue lengths makes every router pick the same server (herding), and with highly variable job sizes the number of jobs is a poor proxy for the work queued.

The laboratory simulates 100 servers at load 0.9. Random routing gives a mean response time of 10.34 (theory 10.00; heavy load converges slowly) and a p99 of 44.46; two choices give 2.67 (mean-field 2.61) and a p99 of 8.96; three choices 2.09 (2.03) and 7.57; joining the shortest of all 100 queues gives 1.07 and 4.91. The measured fractions of servers holding at least two, three and four jobs are 0.731, 0.485 and 0.2235 for two choices against the mean-field 0.729, 0.478 and 0.2059. The deeper tail deviates more at $d=3$ (0.0328 measured against 0.0148), because 100 servers is far from the infinite-server limit for events that rare.

```python
import heapq
from collections import deque
# N FCFS servers with exponential service (rate 1) and Poisson arrivals at rate lam*N.
# Routing: one random server (d=1), the shortest of d random servers, or the shortest of all (d=N).
pd_rng = np.random.default_rng(6902)
def pd_simulate(N, lam, d, n_jobs=150_000, levels=6):
    q = np.zeros(N, dtype=np.int64); queues = [deque() for _ in range(N)]
    at_least = np.zeros(levels + 2, dtype=np.int64)       # number of servers with >= i jobs
    occupancy = np.zeros(levels + 2); departures = []; resp = []
    t = last = 0.0; done = 0; warm = n_jobs // 10
    next_arr = pd_rng.exponential(1 / (lam * N))
    while done < n_jobs:
        is_arrival = not departures or next_arr < departures[0][0]
        t = next_arr if is_arrival else departures[0][0]
        if done > warm:
            occupancy += at_least * (t - last)
        last = t
        if is_arrival:
            if d >= N:
                m = q.min(); s = int(pd_rng.choice(np.flatnonzero(q == m)))
            else:
                cand = pd_rng.integers(0, N, d); s = int(cand[np.argmin(q[cand])])
            queues[s].append(t); q[s] += 1
            if q[s] <= levels + 1: at_least[q[s]] += 1
            if q[s] == 1: heapq.heappush(departures, (t + pd_rng.exponential(1.0), s))
            next_arr = t + pd_rng.exponential(1 / (lam * N))
        else:
            _, s = heapq.heappop(departures)
            a = queues[s].popleft()
            if q[s] <= levels + 1: at_least[q[s]] -= 1
            q[s] -= 1; done += 1
            if done > warm: resp.append(t - a)
            if q[s] > 0: heapq.heappush(departures, (t + pd_rng.exponential(1.0), s))
    frac = occupancy / occupancy[1] * lam                  # time-average fraction of servers with >= i jobs
    return np.mean(resp), np.quantile(resp, 0.99), frac
pd_lam, pd_N = 0.9, 100
for d in [1, 2, 3, pd_N]:
    mean, p99, frac = pd_simulate(pd_N, pd_lam, d)
    if d < pd_N:
        s_i = [pd_lam ** i if d == 1 else pd_lam ** ((d ** i - 1) / (d - 1)) for i in range(1, 400)]
        mf = f"(mean-field {s_i[1]:.3f} {s_i[2]:.3f} {s_i[3]:.4f}; mean response {sum(s_i) / pd_lam:.2f})"
    else:
        mf = "(join the shortest queue)"
    print(f"d={d:3d}: mean response {mean:5.2f}, p99 {p99:5.2f}; servers with >= 2, 3, 4 jobs "
          f"{frac[2]:.3f} {frac[3]:.3f} {frac[4]:.4f} {mf}")
```

## Tail latency and fan-out

Users experience the slow requests, and systems that fan out to many backends amplify slowness. Suppose a request is served by calling $n$ backends in parallel and waiting for all of them, and each backend independently exceeds latency $t$ with probability $p$. The request exceeds $t$ unless all backends are fast:

```math
P(\text{request} > t) = 1-(1-p)^n.
```

With $p=0.01$ (each backend's p99) and $n=100$ shards, $1-0.99^{100}\approx0.63$: almost two-thirds of requests wait for at least one backend's 99th-percentile response. To keep the request's p99 at a target, each backend must meet a much stricter percentile, here about its 99.99th. This is the "tail at scale" problem (Dean and Barroso, 2013), and it matters for sharded indexes, feature fan-outs and distributed inference.

Remedies follow from the formula. **Reduce fan-out**: fewer, larger shards, or route each request to the subset of shards likely to matter. **Hedged requests**: send a request to one replica and, if it has not answered by, say, the 95th-percentile latency, send a second copy to another replica and use whichever answers first; this cuts the tail at the cost of a few percent extra load. **Tied requests**: send to two replicas at once and cancel the slower when one starts. **Partial results**: for ranking and retrieval, return results from the shards that answered within the deadline, accepting a small loss of recall rather than waiting for stragglers. **Reduce variance at the source**: avoid garbage-collection pauses, background compactions and noisy neighbours on the serving path.

### Order statistics, shared slowness and percentiles of sums

The fan-out formula is a statement about the maximum of $n$ latencies. If the backends are independent with distribution function $F$, the request latency $M=\max_iT_i$ has $P(M\le t)=F(t)^n$, so the request's $q$-quantile is the backends' $q^{1/n}$-quantile:

```math
t_q(M)=F^{-1}\big(q^{1/n}\big).
```

For a request p99 with fan-out 100, each backend must meet its $0.99^{1/100}=0.9999$ quantile, its p99.99. Independence is the pessimistic case for the median and typical requests. Real slowness is often **shared**: a garbage-collection pause on a host serving several shards, a hot rack, a slow network path, a burst of load that slows every backend at once. If a common factor multiplies all backends' latencies for some requests, those requests are slow everywhere and the others are fast everywhere, so the maximum is much less inflated for most requests, while the slow requests remain slow. The tail is then governed by how often the shared event happens, not by $1-(1-p)^n$. The laboratory gives each of 100 backends a log-normal latency and a 2% chance of a threefold slowdown, either independently per backend or shared by all backends of a request. The backends' own p99 is 15 ms in both cases. With independent slowdowns 63.2% of requests exceed it and the request median is 16.8 ms; with a shared slowdown only 3.0% exceed it and the median is 10.5 ms, while the request p99 is similar (32.6 and 31.7 ms). Measuring whether slowness is independent or shared tells you which remedy helps: hedging and replication help against independent stragglers and do little against a shared cause.

For sequential stages, let $T_j$ be the time spent in stage $j$ for the same request. The total is $\sum_j T_j$. The sum of the individual p99 values need not bound the p99 of that total, even if the stages are independent. Suppose two stages each take 10 ms most of the time and 110 ms with probability $0.006$. Each p99 is 10 ms because 99.4 percent of its requests finish in 10 ms. Yet the total is 20 ms only if neither has a slowdown. Under independence that happens with probability $0.994^2\approx0.988$. The total p99 is 120 ms, much larger than the sum of the stage p99s.

For a conservative bound that does not require independence, choose a budget $b_j$ for each stage and a failure allowance $\alpha_j$ such that $P(T_j>b_j)\le\alpha_j$. If the total exceeds $\sum_j b_j$, at least one stage must exceed its budget. The probability of that union is at most $\sum_j\alpha_j$. To make the total miss probability at most one percent, choose allowances that sum to at most $0.01$. For two stages, using a p99.5 budget for each is one possibility. This gives a guarantee under the measured or assumed stage distributions. It may be conservative because multiple stages can exceed their budgets on the same request. Measuring the total per request is the direct way to learn its actual distribution.

In the laboratory's four independent log-normal stages, the measured sum of individual p99s is 240.4 ms and the p99 of the total is 159.7 ms. The two examples give opposite orderings. Knowing that the stages are independent does not establish a general inequality between these quantities.

```python
# Fan-out order statistics: the request waits for the slowest of n backends.
fo_rng = np.random.default_rng(6903)
fo_n, fo_req = 100, 20_000
fo_target_q = 0.99
print(f"backend percentile needed for a request p99 with fan-out {fo_n}: {fo_target_q ** (1 / fo_n):.5f}")
# Independent backends versus backends that share a common slowdown (a GC pause, a hot rack):
# latency = 5 ms * lognormal(0, 0.3) * common, where common = 3 with probability 2% per request.
indiv = 5 * fo_rng.lognormal(0, 0.3, (fo_req, fo_n))
common = np.where(fo_rng.random((fo_req, 1)) < 0.02, 3.0, 1.0)
indep_slow = np.where(fo_rng.random((fo_req, fo_n)) < 0.02, 3.0, 1.0)
for name, lat in [("independent slowdowns", indiv * indep_slow), ("shared slowdown", indiv * common)]:
    per_backend_p99 = np.quantile(lat, 0.99)
    req = lat.max(axis=1)
    print(f"{name:22s}: backend p99 {per_backend_p99:5.1f} ms, request p50 {np.median(req):5.1f} ms, "
          f"request p99 {np.quantile(req, 0.99):5.1f} ms, P(request > backend p99) {np.mean(req > per_backend_p99):.3f}")
# Percentiles of a sum: four sequential stages with lognormal latencies.
stages = [fo_rng.lognormal(np.log(m), 0.5, 200_000) for m in (10, 20, 15, 30)]
total = sum(stages)
print(f"sum of stage p99s {sum(np.quantile(s, 0.99) for s in stages):.1f} ms, p99 of the sum {np.quantile(total, 0.99):.1f} ms")
```

### What hedging buys, and what it costs under load

A hedged request sends a second copy to another replica if the first has not answered after a delay $h$, and uses whichever answers first. If the two copies' latencies $T_1,T_2$ are independent with survival function $\bar F(t)=P(T>t)$, the hedged latency $T_h$ satisfies

```math
P(T_h>t)=\begin{cases}\bar F(t), & t< h,\\[2pt] \bar F(t)\thinspace\bar F(t-h), & t\ge h,\end{cases}
```

so beyond the hedge delay the tail is squared, shifted by $h$. The cost is the extra work: a fraction $\bar F(h)$ of requests is sent twice. Choosing $h$ at the p95 adds about 5% load and, when the slow tail is caused by independent stragglers, removes most of it; this is the result Dean and Barroso (2013) reported for the tail at scale, and it is what the laboratory at the end of the chapter shows without queueing.

The formula ignores that the extra copies are themselves load. In a pool at utilization $\rho$, uncancelled copies raise utilization to about $\rho\big(1+\bar F(h)\big)$, which raises queueing delay, which raises $\bar F(h)$, which sends more copies. Hedging therefore has a feedback loop with the same structure as retries (Chapter 70): at low load the loop is weak and hedging pays; near saturation the loop can push the pool past capacity. Remedies are to cancel the slower copy when the first starts (tied requests) or finishes, to cap hedges to a small fraction of traffic (a hedge budget), and to disable hedging when the pool is busy.

The laboratory simulates 20 servers with random routing, each request taking 1 ms with probability 0.98 and 20 ms otherwise, and hedges after the unhedged p95 without cancelling the slower copy. At utilization 0.3 the p99 falls from 20.83 to 18.28 ms with 5.9% extra copies; at 0.5 from 32.90 to 24.46 ms with 6.1%. At 0.7 the extra copies rise to 14.3% and the p99 rises from 64.72 to 162.79 ms; at 0.8 the pool is overloaded, with 61.3% extra copies and a p99 of 1,735 ms. A fixed 2 ms delay at utilization 0.5, shorter than ordinary queueing delays, duplicates 82% of requests and raises the p99 to 92 ms. Hedging is a tool for a lightly loaded pool with independent stragglers, and its delay should follow the measured latency distribution, not a constant.

```python
import heapq
# Hedging in a pool of FCFS servers with random routing. Service time: 1 ms with probability 0.98,
# 20 ms with probability 0.02 (a pause or a slow request). A hedge is a second copy sent to another
# random server after delay h if the first has not finished; the slower copy is not cancelled.
hg_rng = np.random.default_rng(6904)
def hg_service():
    return 1.0 if hg_rng.random() < 0.98 else 20.0
def hg_run(util, h, N=20, n=60_000):
    mean_s = 0.98 * 1.0 + 0.02 * 20.0
    lam = util * N / mean_s                      # requests per ms for the primary traffic
    free = np.zeros(N); events = []; t = 0.0
    for i in range(n):
        t += hg_rng.exponential(1 / lam); heapq.heappush(events, (t, 0, i))
    first_done = {}; arrival = {}; resp = np.empty(n); hedges = 0
    while events:
        now, kind, i = heapq.heappop(events)
        if kind == 0: arrival[i] = now
        elif first_done[i] <= now:               # primary already finished: no hedge needed
            continue
        s = int(hg_rng.integers(N)); start = max(now, free[s]); fin = start + hg_service(); free[s] = fin
        if kind == 0:
            first_done[i] = fin; resp[i] = fin - now
            if h is not None and fin - now > h:
                heapq.heappush(events, (now + h, 1, i))
        else:
            hedges += 1; resp[i] = min(resp[i], fin - arrival[i])
    r = resp[n // 10:]
    return np.quantile(r, 0.5), np.quantile(r, 0.95), np.quantile(r, 0.99), hedges / n
for util in [0.3, 0.5, 0.7, 0.8]:
    p50, p95, p99, _ = hg_run(util, None)
    h50, _, h99, extra = hg_run(util, p95)
    print(f"utilization {util:.1f}: no hedge p50 {p50:5.2f} p99 {p99:6.2f} ms | hedge after the p95 ({p95:5.2f} ms) "
          f"p50 {h50:6.2f} p99 {h99:7.2f} ms, extra copies {extra:.1%}")
_, _, f99, fextra = hg_run(0.5, 2.0)
print(f"utilization 0.5, hedge after a fixed 2 ms: p99 {f99:.0f} ms, extra copies {fextra:.0%}")
```

A latency **budget** allocates the end-to-end target among stages. Sequential stages add; parallel stages contribute their maximum. A ranking request with a 150 ms p99 target might allocate 10 ms to query understanding, 30 ms to parallel retrieval from several sources, 20 ms to candidate merging and feature fetching, 15 ms to a pre-ranker, 40 ms to the main ranker, 10 ms to re-ranking and 25 ms to network and serialization overhead. Two cautions apply. Percentiles do not add. Treat the displayed allocations as time budgets and use a joint measurement or a stated total failure allowance to decide whether they support a p99 target. And the budget must include everything on the critical path, including network hops, serialization, and authentication, which are often larger than the model.

**Amdahl's law** limits what optimizing one stage can achieve. If a fraction $f$ of latency is accelerated by a factor $s$, the overall speedup is

```math
S=\frac{1}{(1-f)+f/s}\le\frac{1}{1-f}.
```

If model inference is 20% of request latency, even an infinitely fast model gives at most a speedup of 1.25. The first step in any latency discussion is therefore to find the dominant term.

## Batching: throughput against latency

Batching lets several requests share work such as launching kernels or loading weights. Suppose running a batch of $b$ requests takes time $t(b)=t_0+kb$. Here $t_0$ is the fixed setup time, and $k$ is the extra compute time for each request. When batches are full, one worker completes $b$ requests in $t(b)$ units of time, so its capacity is $b/(t_0+kb)$ requests per unit time. Larger batches reduce the setup cost per request, but waiting for a full batch can make an individual request slower.

Take $t_0=4$ ms and $k=0.25$ ms per request. A batch of four takes 5 ms, giving capacity $4/(0.005\text{ s})=800$ requests per second. A batch of 16 takes 8 ms, giving 2,000 requests per second under the same model. If arrivals average 2,000 per second, the latter capacity offers no room for bursts or variability. The throughput calculation also leaves out queueing and other work.

For a separate fill-time estimate, assume consecutive requests arrive on average every $1/\lambda$ seconds. The first request waits for $b-1$ more arrivals, the second waits for $b-2$, and the last waits for none. Averaging over positions gives $(b-1)/(2\lambda)$ seconds of fill delay, assuming batches fill before dispatch and ignoring competing work. For a batch of 16 and $\lambda=2{,}000$ per second, that is 3.75 ms averaged over the requests. The first request's mean fill delay is 7.5 ms. Neither mean gives a latency percentile.

A dynamic batcher dispatches when it reaches the size limit or when the oldest queued request reaches the batching timeout. At low traffic it can send a smaller batch. A batching timeout bounds the wait for more requests when a worker can take the batch at dispatch. A busy worker or an upstream queue can still add waiting time. For a model that generates a sequence one token at a time, continuous batching can refill active slots between decoding steps. It can reuse a slot when its current sequence completes.

## Measuring latency correctly

Every latency number in a design is eventually measured, and three errors of measurement are common enough that interviewers ask about them.

### When the sample cannot give a finite upper limit

Say you measured $n$ independent requests from a continuous latency distribution and want a confidence interval for the true $q$-quantile $\xi_q$. Sort the observations from smallest to largest, and write $X_{(j)}$ for observation number $j$. Let $B$ be the number of observations below $\xi_q$. Each request falls below it with probability $q$, so $B$ has a binomial distribution with $n$ trials and probability $q$.

An interval with observed endpoints $[X_{(\ell)},X_{(u)}]$ covers $\xi_q$ when $\ell\le B< u$. If $B< \ell$, even the lower endpoint exceeds the quantile. If $B\ge u$, the upper endpoint falls below it. To get at least 95% coverage, choose the largest lower index $\ell$ with $P(B< \ell)\le0.025$ and the smallest upper index $u$ with $P(B\ge u)\le0.025$. Use an unbounded endpoint if no observed endpoint meets the corresponding condition. The binomial probabilities change in discrete steps, so actual coverage can exceed 95%.

For $n=1{,}000$ and $q=0.999$, even the sample maximum is below the true p99.9 whenever all requests fall below it. That happens with probability $0.999^{1000}\approx0.368$. The equal-tail interval needs an unbounded upper end. Substituting the sample maximum for infinity would lose about 37% coverage at that end alone. In this example, a sample maximum first qualifies when $0.999^n\le0.025$, which requires at least 3,688 independent observations. A finite bound can still be wide. Its usefulness depends on how quickly the latency distribution rises near the quantile and on whether the requests represent the traffic you want to measure.

**Percentiles do not average.** The p99 of a fleet is not the mean of the hosts' p99s. If one host of ten is overloaded, it supplies most of the fleet's slow requests, and the fleet p99 is set by that host. In the laboratory nine hosts with exponential latencies of mean 10 ms and one with mean 60 ms have a mean per-host p99 of 69 ms and a fleet p99 of 138 ms. Monitoring systems must therefore store **mergeable** summaries, histograms or quantile sketches whose union is the summary of the union, and compute percentiles from the merged summary. Fixed histograms with logarithmically spaced buckets give a bounded relative error; Chapter 71 derives the guarantee of one such sketch.

**Closed-loop load generators hide stalls (coordinated omission).** A load generator that sends a request, waits for the reply and only then sends the next is a closed system: when the server stalls, the generator stops sending, so the stall delays one recorded request instead of every request that real users would have sent during it. Real traffic is open: users arrive whether or not the server is slow (Schroeder, Wierman and Harchol-Balter, 2006, contrast the two). The bias is not small. The laboratory uses a server that answers in 1 ms but stalls for 2 s once every 10 s. A closed-loop client with 9 ms think time records 48,000 samples whose p99 is 1.0 ms (only its p99.9 reveals the stall); an open-loop schedule of one request every 10 ms records 60,000 samples with a p99 of 1,901 ms and a mean of 202 ms instead of 3.5 ms. Load tests must schedule requests by intended send time and record latency from that time, and benchmarks reported as "requests per second at p99" should state whether the generator was open or closed.

```python
import math
# (1) A distribution-free confidence interval for a quantile from order statistics: with n samples,
# the k-th smallest lies below the q-quantile with probability P(Binomial(n, q) >= k).
def ms_quantile_ci(n, q, level=0.95):
    k = np.arange(n + 1)
    logpmf = np.array([math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) for j in k]) \
        + k * math.log(q) + (n - k) * math.log1p(-q)
    cdf = np.cumsum(np.exp(logpmf - logpmf.max())); cdf /= cdf[-1]
    a = (1 - level) / 2
    lo = int(np.searchsorted(cdf, a, side='right'))       # largest l with P(Bin <= l-1) <= a
    hi = int(np.searchsorted(cdf, 1 - a)) + 1             # smallest u with P(Bin <= u-1) >= 1-a
    return lo, hi
ms_rng = np.random.default_rng(6905)
for n in [1000, 10_000, 100_000]:
    lo, hi = ms_quantile_ci(n, 0.999)
    x = np.sort(ms_rng.lognormal(0, 1, n))
    lower = x[lo - 1] if lo > 0 else -math.inf
    upper = x[hi - 1] if hi <= n else math.inf
    print(f"n={n:6d}: p99.9 estimate {x[int(0.999 * n) - 1]:6.2f}, 95% CI from order statistics "
          f"[{lower:6.2f}, {upper:6.2f}] (true {np.exp(3.0902):.2f})")

assert ms_quantile_ci(1000, 0.999)[1] == 1001
assert ms_quantile_ci(3687, 0.999)[1] == 3688
assert ms_quantile_ci(3688, 0.999)[1] == 3688
assert ms_quantile_ci(100, 0.001)[0] == 0
# (2) Averaging per-host percentiles is not a percentile: 9 lightly loaded hosts and 1 overloaded host.
hosts = [ms_rng.exponential(10, 50_000) for _ in range(9)] + [ms_rng.exponential(60, 50_000)]
print(f"mean of per-host p99s {np.mean([np.quantile(h, 0.99) for h in hosts]):.0f} ms; "
      f"p99 of all requests {np.quantile(np.concatenate(hosts), 0.99):.0f} ms")
# (3) Coordinated omission. A server answers in 1 ms but stalls for 2 s once every 10 s.
# Closed loop: one client sends the next request only after the previous returns.
# Open loop: requests are scheduled every 10 ms whatever happens, as real users would arrive.
def co_latency(send_time):
    phase = send_time % 10_000.0                       # ms within each 10 s period; stall in [0, 2000)
    return (2000.0 - phase if phase < 2000.0 else 0.0) + 1.0
T = 600_000.0                                          # ten minutes, in ms
closed, t = [], 0.0
while t < T:
    l = co_latency(t); closed.append(l); t += l + 9.0   # 9 ms think time, so 10 ms per request when fast
open_ = [co_latency(s) for s in np.arange(0, T, 10.0)]
for name, lat in [("closed-loop generator", closed), ("open-loop generator", open_)]:
    lat = np.array(lat)
    print(f"{name}: {len(lat)} samples, p50 {np.median(lat):7.1f} ms, p99 {np.quantile(lat, 0.99):7.1f} ms, "
          f"p99.9 {np.quantile(lat, 0.999):7.1f} ms, mean {lat.mean():6.1f} ms")
```

## Worked estimates

The following estimates show how the numbers point to the hard part of each design.

**A recommendation service.** With 100 million daily users making 20 requests each, the system receives $2\times10^9$ requests per day, about 23,000 per second on average. With a peak factor of 5, the peak is about 115,000 per second. Provisioning for 60% utilization requires capacity for about 190,000 per second; if one ranking server sustains 1,500 per second at the latency target, about 130 servers are needed, before redundancy across zones. If each request scores 500 candidates, the ranker performs $5.75\times10^7$ candidate evaluations per second at peak, and feature fetches multiply that by the number of candidate-side features read per candidate, which is why candidate features are batched and cached.

**A language-model service.** One million requests per day averages about 11.6 requests per second. At 1,000 generated tokens per request on average, that is about 11,600 output tokens per second. A fivefold peak with the same length mix takes about 57,900 output tokens per second. If an accelerator sustains 1,000 output tokens per second at the required streaming latency and every accelerator contributes equally, 58 is a decoding capacity estimate before headroom. It does not include prompt processing or failover.

Prefill reads the prompt and builds the state used for decoding. It processes many prompt positions in parallel and can be compute-bound. Decode produces one token at a time for each active sequence and often spends much of its time moving weights and cached state. Large batches or long contexts can change those bottlenecks. Measure input-token demand and output-token demand separately at the intended request mix.

For a response of $N_{\rm out}\ge1$ tokens, let TTFT be the time from the request boundary to delivery of the first token. Let $g_i$ be the time from token $i$ to token $i+1$. The last token arrives at

```math
T_{\rm last}=\mathrm{TTFT}+\sum_{i=1}^{N_{\rm out}-1}g_i.
```

If the gaps are roughly equal, use their mean times $N_{\rm out}-1$. State the measurement boundary, since a client timing can include network transit and a server timing may stop at emission. Track availability separately and say how timeouts and canceled requests enter the latency report.

The key–value cache usually limits concurrency. A transformer with $L$ layers, $n_{kv}$ key–value heads of dimension $d_h$, and $b$ bytes per element stores

```math
M_{\text{KV}} = 2\thinspace L\thinspace n_{kv}\thinspace d_h\thinspace b \quad\text{bytes per token}
```

(the factor 2 for keys and values). For $L=80$, $n_{kv}=8$, $d_h=128$ and BF16 ($b=2$), that is 327,680 bytes, about 320 KiB per token, so a single 8,000-token context occupies 2.6 GB. With 140 GB of weights for a 70-billion-parameter model on four 80 GB accelerators, about 180 GB remain for caches and activations, enough for roughly 70 such contexts. Grouped-query attention, which shares each key–value head among several query heads, is what makes this feasible: with 64 key–value heads instead of 8, the cache would be eight times larger. Chapter 44 derives these quantities, and Chapter 89 designs the serving system around them.

**An embedding index.** One billion documents with 768-dimensional FP16 embeddings occupy $10^9\times768\times2\approx1.5$ TB, and three replicas 4.6 TB. If the index must be in memory on machines with 256 GB usable, at least 18 machines are needed, more with index overhead. Compressing vectors with product quantization to 64 bytes each reduces the raw size to 64 GB per replica, which changes the design from a sharded cluster to a few machines, at a cost in recall that must be measured (Chapter 82).

**A training-data pipeline.** If the product logs $5\times10^9$ events per day of 500 bytes each, it produces 2.5 TB per day; 180 days of retention with three-fold replication is 1.35 PB, and derived datasets multiply that. The pipeline needs distributed batch processing and columnar storage, and incremental computation becomes important.

**An evaluation platform.** If research teams produce 10,000 checkpoints per month, each evaluated on 200 tasks of 10,000 examples, the platform performs $2\times10^{10}$ model evaluations per month. At 500 generated tokens each, that is $10^{13}$ tokens per month, about $3.9\times10^6$ tokens per second on average. Evaluation is then a major consumer of accelerators, and the design must include scheduling, caching of results by checkpoint and dataset version, deduplication, and prioritization (Chapter 95).

**A fraud system.** With 50 million transactions per day, the average load is about 580 per second and a tenfold peak is under 6,000 per second, modest by internet standards. The estimate shows that throughput is not the hard part. The difficulty lies in the 50 ms decision latency with real-time features, the highly asymmetric error costs, delayed and censored labels, and adversaries who adapt. The scale profile tells you which parts of the design deserve the most time.

**Training compute.** A dense transformer with $P$ parameters trained on $T$ tokens costs about $6PT$ floating-point operations. For $P=7\times10^{10}$ and $T=1.5\times10^{13}$, that is $6.3\times10^{24}$. An H100 sustaining 40% of its $10^{15}$ FLOP/s peak delivers $4\times10^{14}$, so the run needs about $1.6\times10^{10}$ GPU-seconds, or $4.4\times10^6$ GPU-hours: 22 days on 8,192 GPUs. At that scale, failures occur daily, and checkpointing and restart time become first-order design concerns (Chapters 43 and 90).

## Metrics: business, model, and system

A design has three layers of metrics, and a strong answer names all three and explains how they connect. **Business or product metrics** measure the outcome the organization cares about: revenue, retention, purchases net of returns, fraud losses, task completion, customer satisfaction. **Model metrics** measure predictive quality offline: log loss, AUC, precision and recall at an operating point, NDCG, recall at $K$, calibration error, pinball loss for quantiles. **System metrics** measure the service: latency percentiles, throughput, error rate, availability, freshness, cost per request. Model metrics are used to select models before launch; business metrics, measured in online experiments, decide whether to launch; system metrics are guardrails and service-level objectives. A model metric is useful to the extent that it predicts the business metric, and that correlation must be checked, not assumed.

**Accuracy is usually a poor metric.** With a fraud rate of 0.2%, a model that approves everything is 99.8% accurate and useless. For imbalanced problems, use precision and recall at a chosen operating point, the precision–recall curve and its area, or, better, the expected cost of decisions. Accuracy also hides the asymmetry between errors, which is often the most important property of the problem.

**Cost-sensitive thresholds.** Let $p$ be the conditional probability of a positive case. Acting costs $C_{FP}$ only if the case is negative, so its expected cost is $(1-p)C_{FP}$. Declining costs $C_{FN}$ only if the case is positive, so its expected cost is $pC_{FN}$. Acting is cheaper when the first expression is smaller. With positive total cost $C_{FP}+C_{FN}$, rearranging gives $p>C_{FP}/(C_{FP}+C_{FN})$. At equality the two decisions have equal expected cost under this model. When probabilities are not calibrated, or the costs are uncertain, choose the threshold on a validation set by minimizing empirical cost, or by meeting a constraint such as "precision at least 90%" or "review queue at most 5,000 cases per day". Thresholds should be chosen on data that reflect deployment, and revisited when the base rate changes.

**Ranking and retrieval metrics.** For retrieval stages, **recall at $K$** (the fraction of relevant items in the top $K$) is the primary metric, since later stages cannot recover missing items. For ranking, metrics weight positions: the discounted cumulative gain of a ranked list with graded relevance $r_i$ at position $i$ is $\text{DCG@}K=\sum_{i=1}^K(2^{r_i}-1)/\log_2(i+1)$, normalized by the ideal ordering's DCG to give **NDCG**. **Mean reciprocal rank** averages $1/\text{rank}$ of the first relevant item, appropriate when one answer suffices. **Mean average precision** averages precision at each relevant position. Offline ranking metrics computed on logged data inherit the logging policy's biases (Chapter 78).

**Calibration.** A model is calibrated if, among cases where it predicts probability $p$, the event occurs with frequency $p$. The **expected calibration error** bins predictions and averages the absolute gap between predicted and observed frequencies; reliability diagrams plot them. Log loss and the Brier score are proper scoring rules that reward calibration and discrimination together (Chapter 11). Calibration matters whenever probabilities are consumed as probabilities: in thresholds derived from costs, in auctions where bids are multiplied by predicted click rates, in expected-value combinations of several models, and in forecasts used for inventory.

**Online metrics and guardrails.** Online experiments (Chapter 96) measure the primary metric over a duration long enough to capture novelty effects and delayed outcomes, plus guardrails: latency, errors, complaints, unsubscribes, and metrics for groups that might be harmed. A launch usually requires a significant improvement in the primary metric and no significant degradation of any guardrail.

**Multiple objectives.** Most systems trade off several objectives: engagement and satisfaction, revenue and user experience, quality and cost. Three approaches are common. **Scalarization** combines objectives into one, $\sum_k w_k m_k$, with weights tuned by online experiments; it is simple but the weights encode value judgments that must be revisited. **Constrained optimization** maximizes the primary objective subject to bounds on the others, for example maximize revenue subject to user satisfaction above a floor; Lagrange multipliers then act as learned weights. **Pareto analysis** presents the frontier of non-dominated options for a human decision. In ranking, the value function $\sum_k w_k\hat p_k$ over several predicted engagement types is a scalarization, and its weights are among the most consequential parameters in the system.

## Availability, service-level objectives, and error budgets

**Availability** is the fraction of time, or of requests, for which the service works correctly. Its "nines" translate into downtime:

| Availability | Downtime per year | Downtime per 30 days |
|---|---|---|
| 99% | 3.65 days | 7.2 hours |
| 99.9% | 8.76 hours | 43.2 minutes |
| 99.99% | 52.6 minutes | 4.3 minutes |
| 99.999% | 5.3 minutes | 26 seconds |

Components compose. If a request requires $n$ components in series, each independently available with probability $A_i$, the request succeeds with probability $\prod_iA_i$: ten dependencies at 99.9% each give 99.0%. Redundant replicas in parallel, any one of which suffices, fail only if all fail, giving availability $1-\prod_i(1-A_i)$: two independent replicas at 99% give 99.99%. Independence is the critical assumption, and correlated failures (a shared power supply, a bad configuration pushed everywhere, a dependency common to all replicas) break it. This arithmetic explains two design rules: reduce the number of hard dependencies on the critical path, and make dependencies soft, so that a failure degrades the response rather than failing it.

### Availability from failure and repair, redundancy, and common-mode failures

Availability is a consequence of how often things fail and how fast they are repaired. If a component alternates between up periods with mean $\mathrm{MTTF}$ and down periods with mean $\mathrm{MTTR}$, the renewal-reward theorem gives the long-run fraction of time it is up as

```math
A=\frac{\mathrm{MTTF}}{\mathrm{MTTF}+\mathrm{MTTR}},
```

whatever the distributions of the two periods. Unavailability is approximately $\mathrm{MTTR}/\mathrm{MTTF}$ when repairs are short, so halving the time to detect and repair is worth as much as halving the failure rate, and is usually cheaper. One failure a month with two hours to repair gives $A=0.99723$; halving the repair time gives 0.99861.

**Redundancy of the N+k kind.** A service that needs $m$ healthy replicas and runs $n=m+k$, each independently unavailable with probability $u$, is available when at most $k$ are down:

```math
A_{n}=\sum_{j=0}^{k}\binom{n}{j}u^j(1-u)^{n-j}.
```

With $u=0.00277$ (the replica above) and $m=8$, the laboratory finds 0.978 with no spare, 0.99973 with one, 0.9999975 with two and 0.99999998 with three. Each added spare multiplies the unavailability by roughly $(n+1)u/(k+2)$, a factor of about $10^{-2}$ here, which is why one or two spares per failure domain are usually enough, provided failures are independent.

**Common-mode failures.** They are not independent. A configuration push, a shared dependency, a bad model release or a region-wide network event takes out every replica at once. The simplest model that captures this, the beta-factor model from reliability engineering, attributes a fraction $\beta$ of each replica's unavailability to causes shared by all replicas. For two replicas either of which suffices, the unavailability is then

```math
1-A\approx\beta u+(1-\beta)^2u^2 .
```

When $u$ is small, the shared term dominates as soon as $\beta$ exceeds about $u$: with $u=0.00277$, independence predicts $7.67\times10^{-6}$, while $\beta=0.01$ gives $3.52\times10^{-5}$ and $\beta=0.1$ gives $2.83\times10^{-4}$, close to the simulated $3.26\times10^{-5}$ and $2.84\times10^{-4}$. In practice the achievable availability of a replicated service is set by its common-mode failures, so the levers are those that reduce $\beta$: staged rollouts of configuration and models across failure domains (Chapter 76), independent dependencies per region, and fallbacks that do not share the failed component.

```python
# Availability from failure and repair: A = MTTF / (MTTF + MTTR).
av_mttf, av_mttr = 30 * 24.0, 2.0                        # hours: one failure a month, two hours to repair
av_A = av_mttf / (av_mttf + av_mttr)
print(f"one replica: A = {av_A:.5f}; halving MTTR gives {av_mttf / (av_mttf + av_mttr / 2):.5f}")
# N+k: a service needs 8 healthy replicas out of n; replicas fail independently with unavailability u.
from math import comb
u = 1 - av_A
for n in [8, 9, 10, 11]:
    A_n = sum(comb(n, j) * u ** j * (1 - u) ** (n - j) for j in range(n - 8 + 1))
    print(f"n={n:2d} replicas for 8 needed: availability {A_n:.8f}")
# Common-mode failures (beta-factor model): a fraction beta of each replica's unavailability comes from
# causes shared by all replicas (a bad config push, a shared dependency).
av_rng = np.random.default_rng(6906)
for beta in [0.0, 0.01, 0.1]:
    pair = (1 - beta) ** 2 * u ** 2 + beta * u          # two replicas, either suffices
    hours = 10_000_000
    shared = av_rng.random(hours) < beta * u
    own = av_rng.random((hours, 2)) < (1 - beta) * u
    sim = np.mean(shared | own.all(axis=1))
    print(f"beta={beta:4.2f}: two-replica unavailability {pair:.2e} (simulated {sim:.2e}); independence predicts {u**2:.2e}")
```

A **service-level indicator** (SLI) is a measured quantity, such as the fraction of requests answered successfully within 200 ms. A **service-level objective** (SLO) is a target for an SLI over a window, such as 99.9% over 30 days. A **service-level agreement** (SLA) is a contractual commitment, usually looser than the internal SLO, with consequences if missed. The complement of the SLO is the **error budget**: a 99.9% SLO over 30 days permits 43 minutes of full outage, or 0.1% of requests failing. The budget turns reliability into a resource that can be spent deliberately. While budget remains, teams can ship changes and run risky experiments; when it is exhausted, they slow releases and prioritize reliability. For machine-learning systems, SLIs should include model-specific signals beyond uptime: the fraction of requests served by the primary model rather than a fallback, feature freshness, and prediction-distribution stability, because a system can be available and silently wrong.

**Graceful degradation** defines what the service does when parts fail. A ranking service whose feature store is down can rank with default feature values or a simpler model trained without those features; if the ranker is down, it can serve cached or popularity-based results; if everything fails, it can return a static list. Each fallback should be designed, tested, and monitored, because a fallback that has never run in production will not work when needed. Under overload, **load shedding** (rejecting low-priority requests early) protects the latency of the rest, and **backpressure** (bounded queues that push back on producers) prevents queues from growing without bound.

## Freshness and consistency

Freshness has several meanings, and confusing them leads to wrong designs. **Feature freshness** is the delay between an event and its effect on features used at serving time; real-time counters may be seconds fresh, batch aggregates a day old. **Model freshness** is the age of the weights; a ranker may be retrained daily while its features update in seconds. **Data freshness for training** is the delay before events are available in training datasets. **Label delay** is the time until the outcome is known: a click is known in seconds, a purchase in hours, a return in weeks, a fraud chargeback in up to months. A model cannot be fresher than its labels allow, which is why fast adaptation must come through features and state.

**Consistency** in distributed storage describes what readers may observe after writes (Chapter 70). Machine-learning systems tolerate inconsistency in some places and not others. A feature counter that is a few seconds stale or slightly different between replicas usually changes predictions negligibly, so eventually consistent stores are fine. A permission revocation, a budget that must not be overspent, an inventory reservation, or a deletion request must be applied exactly, so those paths need strong consistency or transactional guarantees. Read and write availability also differ: a recommendation service can keep reading a slightly stale replica while writes are failing, but an ad-budget service cannot keep accepting spend if it cannot record it. The design choice is made per data item, according to the cost of acting on stale data.

## Estimating cost

Cost is a requirement, and interviewers increasingly ask for it. The basic unit is the price of compute per hour. If an accelerator costs 3 USD per hour (an assumption; market prices vary widely) and serves 2,000 output tokens per second at the required latency, it produces $7.2\times10^6$ tokens per hour, so generation costs about 0.42 USD per million tokens before overheads. Doubling throughput through larger batches halves cost per token but may raise per-token latency, so cost and latency must be optimized together. For a recommender, cost per thousand requests follows from servers needed at peak times hours per month, divided by requests per month. Storage costs follow from bytes stored, replication and tier. A useful habit is to state the cost of the dominant component and to compare it with the value per request: a ranking model that costs 0.0001 USD per request is cheap for a store whose average order is worth tens of dollars, and expensive for a feed that earns a fraction of a cent per impression.

## Choosing between alternatives

Several recurring choices can be decided with the numbers above.

**Latency against accuracy.** A larger model may improve quality and miss the latency budget. Compare the marginal quality gain, measured online, with the latency cost, which itself has a measurable effect on engagement in most products. Alternatives that relax the trade-off include distillation into a smaller model, applying the large model only to the top candidates, caching its outputs, or computing it asynchronously.

**Batch against streaming.** Batch processing is simpler, cheaper per record, and easier to make correct; streaming provides freshness. Use streaming for features whose value decays within the batch interval (session activity, fraud velocity counters, inventory), and batch for everything else. Many systems use both, with a streaming path that updates recent aggregates and a batch path that recomputes the full history and corrects the stream.

**CPU against GPU serving.** Small models (gradient-boosted trees, logistic regression, small multilayer perceptrons) often serve efficiently on CPUs, avoiding the batching latency and operational cost of accelerators. Large neural models, especially transformers, need accelerators. Embedding-heavy recommendation models are often limited by memory capacity and bandwidth for lookups rather than by arithmetic, and may run their embeddings on CPU memory and their dense layers on accelerators.

**Precompute against compute on request.** Precomputing is attractive when the input space is bounded and slowly changing: item embeddings, popular-query results, daily candidate sets for each user. Computing on request is necessary when inputs are unbounded or fresh: a free-text query, the current session, a new conversation. The common hybrid precomputes the expensive request-independent parts (embeddings, candidate pools) and computes a cheap request-dependent part online.

## Implementation laboratory

The laboratory checks the queueing results by simulation and computes the effects of fan-out, hedging, batching and availability composition.

```python
import numpy as np, math
rng = np.random.default_rng(1)

# 1. M/M/1: simulate a FCFS queue and compare mean and p99 latency with 1/(mu-lambda)
# and ln(100)/(mu-lambda).
def simulate_mm1(lam, mu, n=400_000):
    arrivals = np.cumsum(rng.exponential(1/lam, n))
    service = rng.exponential(1/mu, n)
    finish = np.empty(n); t = 0.0
    for i in range(n):                      # Lindley recursion
        t = max(t, arrivals[i]) + service[i]
        finish[i] = t
    sojourn = (finish - arrivals)[n//10:]   # drop warm-up
    return sojourn.mean(), np.quantile(sojourn, 0.99)

mu = 1000.0
for rho in [0.5, 0.8, 0.9, 0.95]:
    lam = rho * mu
    m, p99 = simulate_mm1(lam, mu)
    print(f"rho={rho:.2f}: mean {1e3*m:6.2f} ms (theory {1e3/(mu-lam):6.2f}),"
          f" p99 {1e3*p99:6.2f} ms (theory {1e3*math.log(100)/(mu-lam):6.2f})")
    assert abs(m - 1/(mu-lam)) / (1/(mu-lam)) < 0.12
```

```python
# 2. Fan-out: probability that a request waits for at least one slow backend, and hedging.
for n in [1, 10, 100, 1000]:
    print(f"fan-out {n:5d}: P(request sees a backend p99) = {1 - 0.99**n:.3f}")

# Backend latencies: lognormal body plus 1% stragglers at 10x. Compare the request p99 of
# waiting for all of 100 backends with and without hedging after each backend's p95.
def backend(size):
    lat = rng.lognormal(math.log(5), 0.3, size)               # ms
    slow = rng.random(size) < 0.01
    return np.where(slow, lat * 10, lat)
n_req, fan = 20_000, 100
plain = backend((n_req, fan)).max(axis=1)
p95 = np.quantile(backend(1_000_000), 0.95)
first = backend((n_req, fan)); second = backend((n_req, fan)) + p95
hedged = np.where(first > p95, np.minimum(first, second), first).max(axis=1)
extra = (first > p95).mean()
print(f"request p99 without hedging {np.quantile(plain, .99):.1f} ms, with hedging "
      f"{np.quantile(hedged, .99):.1f} ms, extra backend calls {extra:.1%}")
assert np.quantile(hedged, .99) < np.quantile(plain, .99)
```

```python
# 3. Dynamic batching: throughput and latency for t(b) = t0 + k*b.
t0, k, lam = 4.0, 0.25, 2000.0      # ms, ms per item, requests per second
for b in [1, 4, 16, 64]:
    t = t0 + k * b                                  # batch compute time, ms
    capacity = b / t * 1000                         # requests per second
    fill = (b - 1) / 2 / lam * 1000                 # mean wait for the batch to fill, ms
    print(f"batch {b:3d}: capacity {capacity:7.0f}/s, compute {t:5.1f} ms, "
          f"mean fill wait {fill:5.2f} ms, stable={capacity > lam}")

# 4. Availability composition.
series = 0.999 ** 10
parallel = 1 - (1 - 0.99) ** 2
print(f"ten 99.9% dependencies in series: {series:.4f}; two 99% replicas: {parallel:.4f}")
minutes = 30 * 24 * 60
for slo in [0.99, 0.999, 0.9999]:
    print(f"SLO {slo}: error budget {minutes * (1 - slo):.1f} minutes per 30 days")
```

The simulation reproduces the M/M/1 means within sampling error (the heavy-load cases converge slowly) and shows the p99 tracking $\ln100/(\mu-\lambda)$, rising from about 9 ms at half load to about 100 ms at 95% load. With fan-out 100, 63% of requests encounter at least one backend's 99th percentile; hedging slow backend calls after the 95th percentile cut the request p99 from about 100 ms to about 23 ms for 5% additional backend calls. The batching block shows the trade a dynamic batcher manages: at 2,000 requests per second a batch of one has a capacity of only 235 per second, a batch of 16 has a capacity of exactly 2,000 and would therefore queue without bound, and a batch of 64 has headroom (3,200 per second) at the price of about 16 ms of mean fill delay plus 20 ms of compute. A batcher with both a size limit and a timeout moves between these regimes as traffic changes.

## Interview questions with model answers

**"How do you estimate the number of servers for a service?"** Peak QPS divided by per-server throughput at the latency target, divided by target utilization, plus redundancy for failure domains. Per-server throughput is a benchmark under the real request distribution, not a constant. Target utilization is well below one because queueing delay grows like $1/(1-\rho)$.

**"Why does the p99 matter more than the mean?"** Users experience the slow requests, many requests fan out so that the request's latency is the maximum of many backend latencies, and the tail is where overload and stragglers appear first. The mean hides all of this.

**"Your service calls 50 microservices in parallel. How do you keep its p99 under 100 ms?"** Each dependency must meet a much stricter percentile, roughly its 99.98th, at the 100 ms mark. Reduce fan-out, set per-call deadlines, hedge slow calls, return partial results where acceptable, make non-critical dependencies optional, and remove variance sources such as pauses and compactions on the serving path.

**"What is an error budget and how does it change behaviour?"** The complement of the SLO over a window. While it lasts, teams may spend it on releases and experiments; when exhausted, releases slow and reliability work takes priority. It replaces arguments about risk with a shared, measured quantity.

**"How would you size the memory for serving a 70B model with 8k contexts?"** Weights take 140 GB in BF16. The KV cache per token is $2Ln_{kv}d_hb$; with 80 layers, 8 KV heads of 128 dimensions and BF16, 320 KiB per token, 2.6 GB per 8k context. On four 80 GB GPUs, about 180 GB remain after weights, minus activations and fragmentation, so roughly 60–70 concurrent full-length contexts; paged allocation, quantized caches, and shorter real contexts raise that.

**"Which matters more, feature freshness or model freshness?"** Usually feature freshness, because state can change in seconds while weights change only as fast as labels arrive and validation permits. Fast-changing facts should enter through features and retrieval.

## Hard interview questions with worked answers

**Q1 (queueing). "A model server has a mean service time of 8 ms with exponential service. At 100 requests per second, what are its mean and p99 latency? Traffic grows 15%. What happens, and what do you do?"** $\mu=125$ per second, $\lambda=100$, $\rho=0.8$, so $W=1/(\mu-\lambda)=40$ ms and p99 $\approx4.6\times40=184$ ms. At $\lambda=115$, $\rho=0.92$, $W=100$ ms and p99 about 460 ms: a 15% traffic increase multiplies latency by 2.5. Adding a second server with a shared queue (M/M/2) at $\lambda=115$ gives $\rho=0.46$ per server, and the mean waiting time drops to a few milliseconds above the service time. The lesson is to provision for peak at moderate utilization and to autoscale on queue length or latency, not on CPU averages, because by the time average utilization looks high, latency has already exploded.

**Q2 (fan-out). "A search request queries 200 index shards and waits for all. Each shard's latency has p99 20 ms and p99.9 60 ms. Estimate the request's p99 and propose two fixes with their costs."** The request exceeds 20 ms unless all 200 shards are under 20 ms, which happens with probability $0.99^{200}\approx0.13$, so 87% of requests exceed 20 ms. It exceeds 60 ms with probability $1-0.999^{200}\approx0.18$, so the request p99 is well above 60 ms, determined by the shards' 99.995th percentile. Fix one: hedge each shard request after its p95; the extra load is about 5% of shard calls, and the tail is cut to near the p95-plus-p95 level. Fix two: return results from shards that answer within a deadline of, say, 30 ms, and measure the recall loss, which is small when relevant documents are spread across shards and large when a few shards hold most relevant results. A structural fix is fewer, larger shards with replicas, trading memory for fan-out.

**Q3 (availability). "Your recommendation endpoint depends on a feature store, an embedding service, a ranking model service and a policy service, each 99.9% available. The product wants 99.95%. What do you change?"** In series, availability is $0.999^4\approx0.996$, below target. Make dependencies soft: if the feature store fails, rank with defaults or a model trained without those features; if the embedding service fails, use cached candidate lists; if the ranker fails, serve popularity or cached results. Then the endpoint fails only if the fallback path also fails, and the measured "full-quality" rate becomes a separate SLI. Replicate stateless services across zones so their failures are less correlated. The policy service, which enforces hard constraints, should not be skipped; make it highly available and simple, or embed its rules in the serving process with a fail-closed default.

**Q4 (cost). "Serving a 70B model costs too much. Estimate cost per million output tokens and list the levers in order of expected impact."** With four accelerators at 3 USD per hour each and a sustained 3,000 output tokens per second for the group, cost is 12 USD per hour for $1.08\times10^7$ tokens, about 1.1 USD per million. Levers: larger effective batches through continuous batching and paged KV memory (often several-fold); quantization of weights and KV cache to 8 or 4 bits, which reduces memory traffic and raises concurrency; speculative decoding, which reduces sequential steps; prefix caching for shared system prompts; routing easy requests to a smaller model; and output-length controls. Each must be validated for quality, and the first two usually dominate because decoding is bound by memory bandwidth (Chapter 89).

**Q5 (hedging). "Tail latency of our feature service is bad, so we added hedged requests after 5 ms. During the evening peak the service fell over. Why, and what do you change?"** Hedged copies are extra load. If the slower copy is not cancelled, utilization rises to about $\rho(1+\bar F(h))$, where $\bar F(h)$ is the fraction of requests slower than the hedge delay. At the peak, queueing delay rises, more requests exceed 5 ms, more copies are sent, and the loop can push the pool beyond capacity, the same positive feedback that makes retry storms. A fixed delay also stops meaning "the slowest 5%" when the latency distribution shifts. Change three things: set the delay from the live latency distribution (for example its p95), cap hedges with a budget (at most a few percent of requests) and disable them above a utilization threshold, and cancel the losing copy when the first one starts or finishes. Then check whether the tail comes from independent stragglers, which hedging fixes, or from shared slowness such as garbage-collection pauses on a host, which it does not.

**Q6 (measurement). "A load test shows p99 of 3 ms at 5,000 requests per second, but production p99 at the same rate is 400 ms. What would you check first?"** Whether the load generator is closed-loop. A generator that waits for each reply before sending the next request slows down when the server stalls, so stalls appear as one slow sample instead of hundreds (coordinated omission); production traffic is open and keeps arriving. Re-run with an open-loop schedule and record latency from the intended send time. Then check the other usual differences: whether the percentile was computed from merged histograms or by averaging per-host values, whether the test's request mix (sizes, cache hit rates, fan-out) matches production, and whether there were enough samples beyond p99 for the estimate to be stable.

### Practice when a requirement changes the fleet size

A service receives two billion requests per day. The planned peak is five times the daily mean, so it must serve $5\cdot 2\cdot 10^9/86{,}400\approx115{,}741$ requests per second. A server can sustain 1,500 requests per second in a load test. If the plan uses at most 60% of that rate, count only 900 requests per second from each server. Keeping full precision until the final ceiling, the fleet needs $\lceil115{,}740.74/900\rceil=129$ servers before any failover allowance.

The initial fleet is split among three equal regions. Now require service to continue at that peak after any region disappears, with an even share of traffic on the remaining two. Under the same per-server limit, each region needs at least $\lceil115{,}740.74/(2\cdot900)\rceil=65$ servers, or 195 installed in all three regions. Recalculate if traffic is not movable or one region must handle a different workload. Also verify the assumed server rate at the relevant request-size mix, because a benchmark with shorter requests can overstate capacity.

## Exercises

**Exercise 69.1.** A photo app has 50 million daily users who each upload 2 photos of 3 MB. How much storage is needed per year with three replicas, and what is the average upload bandwidth?

*Solution.* $5\times10^7\times2\times3$ MB $=3\times10^8$ MB $=300$ TB per day; per year $1.1\times10^{5}$ TB, about 110 PB, times three replicas is about 330 PB. The average upload rate is $300\text{ TB}/86{,}400\text{ s}\approx3.5$ GB/s, about 28 Gb/s, with peaks several times higher.

**Exercise 69.2.** Use Little's law: a service handles 4,000 requests per second with a mean latency of 120 ms. How many requests are in flight on average? If each needs a 2 MB buffer, how much memory is that?

*Solution.* $L=\lambda W=4000\times0.12=480$ requests, about 960 MB of buffers on average; provision for peaks above the mean.

**Exercise 69.3.** For an M/M/1 queue with service time 5 ms, find the largest arrival rate for which the p99 latency stays under 50 ms.

*Solution.* p99 $=\ln100/(\mu-\lambda)\le0.05$ s gives $\mu-\lambda\ge92.1$ per second; with $\mu=200$, $\lambda\le107.9$ per second, a utilization of 54%.

**Exercise 69.4.** A 13-billion-parameter model is served in FP16 on one 80 GB GPU. It has 40 layers, 40 attention heads (no grouped-query attention) of dimension 128. How many 4,096-token sequences fit in the KV cache, ignoring activations?

*Solution.* Weights take 26 GB, leaving 54 GB. The cache per token is $2\times40\times40\times128\times2=819{,}200$ bytes, so a 4,096-token sequence takes 3.36 GB, and 16 sequences fit (53.7 GB). Grouped-query attention with 8 KV heads would allow 80.

**Exercise 69.5.** A request needs five services in sequence. Each is available $`99.95\%`$ of the time. One service has an equally available hot standby. Assume instantaneous failover and independent availability across all six instances. What is the end-to-end availability?

*Solution.* An instance has unavailability $q=0.0005$. The replicated service fails only when both of its instances are down, with probability $q^2=0.00000025$. Each of the other four services must also be up, so the end-to-end availability is $(1-q)^4(1-q^2)\approx0.998001$. Over 30 days this corresponds to expected downtime of $30\cdot24\cdot60\cdot(1-0.998001)\approx86.4$ minutes. If a shared outage takes services down together, these marginal availabilities alone do not identify their joint availability.

**Exercise 69.6.** A ranking stage costs 30 ms of a 100 ms request. An optimization makes it 3 times faster. What is the overall speedup? What if it were 50 ms?

*Solution.* $f=0.3$, $s=3$: $S=1/(0.7+0.1)=1.25$. With $f=0.5$: $S=1/(0.5+0.167)=1.5$.

**Exercise 69.7.** An embedding table holds 2 billion user IDs with 64-dimensional FP32 vectors, trained with Adam. How much memory do parameters and optimizer state take?

*Solution.* Parameters: $2\times10^9\times64\times4=512$ GB. Adam keeps two moments of the same size, 1 TB more, so 1.5 TB in total, before gradients. Row-wise Adagrad (one scalar per row) needs only 8 GB of state, one reason it is preferred for embedding tables.

**Exercise 69.8.** An estimate multiplies three factors with 90% ranges of 10 to 40, 2 to 8 and 100 to 100. What are the median and the 90% interval of the product when the log factors are independent and normal, and how do they compare with multiplying the range ends?

*Solution.* The log-widths are $\ln4$, $\ln4$ and 0, so each of the first two has $s=\ln4/3.29\approx0.421$ and the product has $s=0.421\sqrt2\approx0.596$. The median is $20\times4\times100=8{,}000$ and the interval is $8{,}000\thinspace e^{\pm1.645\times0.596}$, about 3,000 to 21,300. The range ends give 2,000 to 32,000.

**Exercise 69.9.** With two random choices at load 0.95, what fraction of servers holds at least three jobs, and what is it with random routing?

*Solution.* With two choices $s_3=\lambda^{(2^3-1)/(2-1)}=0.95^7\approx0.70$; with one choice $s_3=0.95^3\approx0.86$. At four jobs the gap widens: $0.95^{15}\approx0.46$ against $0.95^4\approx0.81$.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "Requirements, Metrics, Capacity, and Latency Budgets" contained 13 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Latency: Mean Is Usually Not Enough.** One common interview mistake is saying: “The latency is around 50 ms.” That statement is ambiguous. Production systems care about latency distributions. We usually describe latency through percentiles. If p50 latency is 20 ms, this means half of requests complete within approximately 20 ms. If p95 latency is 80 ms, approximately 95% of requests complete within 80 ms. If p99 latency is 150 ms, approximately 99% complete within 150 ms. Formally, if T is request latency, then the q-quantile $t_q$ satisfies approximately $P(T \leq t_q)=q$. So: $P(T\leq t_{0.99})=0.99$. Why do we care so much about p99? Because users do not experience the average request. A system could have $\text{mean latency}=20\text{ ms}$ while a significant fraction of requests take hundreds of milliseconds or several seconds. In distributed systems, tail latency is especially important because a request may depend on multiple downstream services. Suppose your request calls ten services in parallel. If each individual service has a 1% probability of being slow, then the chance that at least one of them is slow is approximately $1-(0.99)^{10}$. Let's calculate: $(0.99)^{10}\approx0.904$. Therefore: 1-0.904=0.096. So almost 9.6% of user requests might experience at least one slow downstream dependency. This is why large distributed systems obsess over tail latency.

**Estimating the Number of Serving Machines.** Suppose a single inference server handles: 2,000 QPS at the required latency. Peak traffic is 300,000 QPS. Ignoring redundancy: $N = \frac{300,000}{2,000} = 150$ servers. If we want 30% additional headroom: $N \approx 150\times1.3 = 195$. We might round to approximately 200 servers. Now suppose each GPU server costs USD 3 per hour. Then hourly serving cost is $200\times3=\mathrm{USD} 600/\text{hour}$. Daily: $600\times24=\mathrm{USD} 14,400$. Annualized: 14,400×365 ≈ USD 5.26 million. Now imagine another model gives 0.2% better NDCG but requires twice as many GPUs. The interviewer may ask: “Is it worth it?” You cannot answer using ML metrics alone. The decision becomes economic. If the improved ranking generates USD 50 million of additional annual profit, yes. If it generates USD 100,000, probably not. The system objective is not: $\max \text{NDCG}$. The real objective is closer to:

```math
\max \left( \text{business value} - \text{compute cost} - \text{operational risk} \right)
```

That way of thinking is particularly important in Amazon-style interviews.

**Why Accuracy Is Often a Bad Metric.** Suppose you are detecting fraudulent transactions. Fraud rate is 0.1%. Out of one million transactions: 1,000 are fraudulent. A trivial classifier predicts not fraud for every transaction. It gets: 999,000 correct. Accuracy: $`\frac{999,000}{1,000,000} = 99.9\%`$. This model is completely useless. Therefore class imbalance can make accuracy meaningless. Instead we care about quantities such as precision and recall. Precision:

```math
\text{Precision} = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}}
```

Recall: $\text{Recall} = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}$. Suppose the system catches 800 fraud cases: $\mathrm{TP}=800$. It incorrectly flags 2,000 legitimate transactions: $\mathrm{FP}=2,000$. Then precision is $`\frac{800}{2800} \approx28.6\%`$. Recall is $`\frac{800}{1000} = 80\%`$. Whether this is good depends on business cost.

**Choosing the Correct Primary Metric.** Suppose an interviewer says: “Design a video recommendation system. What metric would you optimize?” Saying “CTR” is often too simplistic. CTR rewards clicks. It does not necessarily reward satisfaction. A sensational thumbnail may get many clicks but lead to immediate abandonment. Perhaps a better metric is watch time or P(watch>30 sec). But watch time itself can also be problematic. Very long videos may dominate. Then perhaps use fraction watched or a multi-objective function. You could model:

```math
U = \alpha \cdot P(\text{click}) + \beta\cdot E[\text{watch time}] + \gamma\cdot P(\text{like}) - \delta\cdot P(\text{negative feedback})
```

The exact function would be learned or tuned based on product objectives. The system-design skill is recognizing that a proxy metric can be gamed or misaligned.

**Availability Versus Consistency in an ML Context.** Suppose your online feature store is temporarily unavailable. What should the recommendation service do? Option A is fail the request. Option B is use cached or stale features. Option C is fall back to a non-personalized model. For recommendations, graceful degradation is usually sensible. For a high-risk financial decision, stale features might be unacceptable. Therefore failure policy should be domain-specific. This is an important interview question: “What happens when the ML model or feature service is unavailable?” You should always have a fallback strategy.

**Do Not Pretend Unknown Numbers Are Known.** If an interviewer asks: “How many QPS does one GPU handle?” you generally cannot know without context. It depends on model architecture, sequence lengths, batching, hardware, quantization, kernels and latency target. A bad answer is: “One GPU handles 5,000 QPS.” A better answer is: “I would benchmark it under the expected request distribution. For capacity planning, if we assume provisionally that one server sustains 2,000 QPS at the required p99, then at 200k peak QPS we need roughly 100 servers before redundancy. I would treat that number as a benchmark-dependent input rather than a model-independent constant.” This distinction is important. Interviewers care about reasoning, not invented certainty.

**Back-of-the-Envelope Calculation Pattern.** For almost every scale calculation, use:

```math
\text{population} \times \text{events/population} \times \text{size/event}
```

For traffic:

```math
\mathrm{QPS} = \frac{\text{events/day}}{86,400}
```

Then apply a peak factor:

```math
\mathrm{QPS}_{\text{peak}} = \alpha \mathrm{QPS}_{\text{avg}}
```

For storage:

```math
S = N_{\text{events}} \times S_{\text{event}} \times T_{\text{retention}}
```

For inference servers:

```math
N = \frac{\mathrm{QPS}_{\text{peak}}} {\mathrm{QPS}_{\text{machine}}\times U_{\text{target}}}
```

where $0< U_{\text{target}}<1$. For bandwidth:

```math
\mathrm{BW} = \mathrm{QPS}\times\text{bytes/request}
```

These few formulas solve a surprisingly large fraction of first-pass system capacity questions.

**A Common Interview Trap: Solving the Wrong Bottleneck.** Suppose a system processes: 1,000 QPS. A candidate spends ten minutes discussing extreme horizontal scaling. But the actual model takes: 3 seconds/request and must respond within: 100 ms. The bottleneck is model latency, not distributed traffic. Or suppose the model responds in: 5 ms but the feature store takes: 300 ms. Optimizing the model to 3 ms is nearly useless. A strong candidate identifies the dominant term. If:

```math
T_{\text{total}} = T_1+T_2+\cdots+T_n
```

improving a component that contributes only 1% of latency has limited impact. This resembles Amdahl's law. If fraction p of runtime can be accelerated by factor s, speedup is $S = \frac{1} {(1-p)+\frac{p}{s}}$. Suppose inference accounts for only 20% of total request latency. Even infinitely accelerating inference gives maximum speedup: $S_{\max} = \frac{1}{0.8} = 1.25$. Only 25% total speedup. That is a useful systems intuition.

**What to Say When the Interviewer Gives No Numbers.** Sometimes the interviewer intentionally leaves scale unspecified. You should make reasonable assumptions rather than freezing. You might say: “I’ll assume this is an internet-scale recommendation service with roughly 100 million active users, tens of requests per user per day, and around 100k peak QPS. The exact values are adjustable, but that puts us in a regime where candidate retrieval and online feature serving need to be distributed.” This is better than repeatedly asking for every number. Good system design requires moving forward under uncertainty.

**“Which Is Better?” — CPU Versus GPU Serving.** A GPU provides high throughput for highly parallel dense computation. But GPUs can be inefficient for tiny models or low-QPS services. Suppose your model is a small logistic regression or shallow tree ensemble. CPU inference might be cheaper and simpler. Suppose your model is a large Transformer. GPU or specialized accelerator inference is generally necessary. The correct comparison includes: latency, throughput, batchability, model size, cost/request, operational complexity.
Do not answer: “GPU is faster.” That is too simplistic.

**The Mental Checklist for Requirements.** Do not memorize this as a rigid interrogation script. Instead, mentally inspect whether you know the following quantities. You should know what the system predicts, for whom, at what scale, with what latency, how frequently predictions must update, where the data comes from, how labels arrive, what the primary success metric is, what errors are most expensive, what availability is required, what privacy constraints exist, whether traffic is global, and what happens when the model is unavailable. If those are known, architecture usually becomes much easier.

**How to Speak Through This in an Interview.** Suppose the interviewer says: “Design a personalized product ranking system.” A strong opening might sound approximately like this: “I’ll first clarify the product objective and serving constraints because they determine the architecture. I’ll assume we are ranking products for an interactive user-facing page, optimizing purchases or long-term customer value rather than CTR alone. Let’s say we have around 100 million daily active users, roughly 20 recommendation requests per user per day, giving about 23k average QPS and perhaps around 100–120k peak QPS. I’ll assume a p99 recommendation latency budget of roughly 100 ms and that session behavior should affect recommendations within seconds. Given those constraints, I would expect a multi-stage retrieval and ranking architecture rather than scoring the entire catalog with one expensive model.” Notice what has happened. Before mentioning a neural network, you have already justified: distributed serving online features multi-stage ranking. The architecture is emerging from requirements. That is exactly what we want.

**What You Need to Be Able to Do Without Hesitation.** By the end of this preparation, you should be able to convert: 100M users/day into QPS in seconds. You should be able to estimate storage, bandwidth, model memory, GPU count, concurrency, and cost. You should immediately distinguish: business metrics from ML metrics from system metrics. And you should never say that one architecture is “better” without stating what objective and constraint make it better. That last point is particularly important. Step 3

We will go deeply into event logging, positive and negative labels, weak supervision, delayed labels, hard-negative mining, sampling bias, selection bias, exposure bias, position bias, class imbalance, leakage, temporal splits, train/validation/test construction, point-in-time correctness, deduplication, missing data, schema evolution, feature freshness, training-serving skew, data quality monitoring, versioning, lineage, batch versus streaming pipelines, backfills, and exactly how you would architect the corresponding distributed data platform. That step is especially important because interviewers can turn an apparently straightforward recommendation or fraud problem into a difficult one simply by asking: “Where exactly does your training data come from, and why should I trust it?”

## Estimating what a fan-out deadline buys

A product-search request sends the same query to four shards and returns after all four reply. Give each shard a fixed 80 ms deadline within the search service. For $i=1,\ldots,4$, let $A_i$ be the event that shard $i$ replies by 80 ms. The fan-out phase meets its deadline exactly when all four events occur. If they are independent and each occurs with probability 0.99, then the joint probability is $P(A_1\cap A_2\cap A_3\cap A_4)=0.99^4\approx0.961$. In this example about 39 of every 1,000 fan-outs miss the deadline.

If the four shards always slow down together and have the same 1% miss probability, then all four succeed with probability 0.99. Both examples have identical per-shard deadline metrics. Measure the slowest shard on each request to retain and quantify the dependence. Also record incomplete responses when some shards fail or the service stops waiting at the deadline. Scoring only completed requests can exclude the requests that make the service unreliable.

## Fundamentals and follow-up

### Load and latency budgets

**Fundamentals.** A service receives 1,000 requests per second, of which 70% use a cache. How many requests per second reach the uncached service on average?

**Follow-up.** A product team wants end-to-end latency below 100 ms for 99% of requests. The two serial stages each meet this threshold separately. What should you measure and why?

### Worked solutions

**Fundamentals.** The uncached fraction is 30%, so the average rate is $1000\cdot0.3=300$ requests per second.

**Follow-up.** Measure the sum of stage latencies on each request, including queuing and network overhead, and take its empirical 99th percentile. A request can spend 60 ms in each stage and exceed 100 ms even though both stages meet that threshold. Percentiles of separate stages also omit the dependence between their delays.

## Further reading

Jeffrey Dean and Luiz André Barroso, "The tail at scale" (Communications of the ACM, 2013), is the essential paper on fan-out and hedging. Mor Harchol-Balter, *Performance Modeling and Design of Computer Systems: Queueing Theory in Action* (Cambridge, 2013), develops the queueing results used here with systems examples. Michael Mitzenmacher, "The power of two choices in randomized load balancing" (IEEE TPDS, 2001), proves the two-choice result. Betsy Beyer et al., *Site Reliability Engineering* (O'Reilly, 2016, free online), introduces SLIs, SLOs and error budgets. Luiz André Barroso, Urs Hölzle and Parthasarathy Ranganathan, *The Datacenter as a Computer* (third edition, 2018), covers warehouse-scale hardware and its numbers. NVIDIA's H100 datasheet gives current accelerator specifications. Chapter 11 derives classification, ranking and calibration metrics, Chapter 44 the inference performance model, and Chapter 98 the roofline analysis used throughout this part. For the theory added in this edition: Nikita Vvedenskaya, Roland Dobrushin and Fridrikh Karpelevich (1996) and Mitzenmacher (2001) derive the mean-field limit of the supermarket model; Bianca Schroeder, Adam Wierman and Mor Harchol-Balter, "Open versus closed: a cautionary tale" (NSDI 2006), explain why closed-loop load generators mislead; the order-statistic confidence interval for a quantile is standard (for example, David and Nagaraja, *Order Statistics*, 2003); and the beta-factor model of common-cause failures is standard in reliability engineering (for example, the IEC 61508 standard). The chapter's laboratory checks these formulas by simulation.

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D03: StaffML: machine-learning systems interview preparation (paper)](source:D03).
