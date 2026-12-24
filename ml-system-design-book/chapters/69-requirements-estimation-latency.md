# Requirements, metrics, estimation, and latency budgets

Suppose the recommendation page has 120 milliseconds to respond. Finding candidate items takes 25 milliseconds, and ranking them takes 55 milliseconds. If one must finish before the other starts, that leaves 40 milliseconds for network calls, eligibility checks, and any time spent waiting for a worker. If three feature requests can run concurrently, their contribution is the time until the last required response. The budget depends on which operations have to wait for each other.

The numbers above are useful as a sketch. Before promising a latency target, ask how it is measured, what traffic level it must tolerate, and what the service can do when one dependency is slow. An estimate should support a decision about the design and tell you which measurement could change that decision.

## Functional and non-functional requirements

**Functional requirements** describe what the system does: given a user and a context, return 50 ranked products; given a transaction, return approve, challenge or decline; given a conversation and documents, return an answer with citations. They define inputs, outputs and the decision. They are usually stated in the prompt, though often loosely.

**Non-functional requirements** describe how well the system must do it. They shape the architecture far more than the functional ones. The most common are these.

| Requirement | The question it answers |
|---|---|
| Latency | How long may one request take? Often a percentile: "p99 under 100 ms" means that 99% of the requests take less than 100 ms |
| Throughput | How many requests or tokens per second must be handled at the busiest time? |
| Availability | What fraction of the time, or of the requests, must be served correctly? |
| Freshness | How quickly must new information influence the answer? |
| Consistency | May two copies of the data disagree for a moment? |
| Durability | Which data must never be lost? |
| Cost | How much may one request, or one month, cost? |
| Privacy and compliance | Which data may be stored, where, and for how long? |
| Safety | Which actions must never be taken? |
| Auditability | Must we be able to explain a decision later? |

Two systems can have the same functional requirement, "recommend items", and look entirely different inside. One must answer in 30 ms on a mobile phone. The other writes an email that can be prepared overnight.

The questions that bring out the requirements are few. Ask them in the first minutes. Who uses the system, and how many people are they? How many requests come per day, and how uneven is the traffic? What latency is acceptable, at which percentile, and measured where? How fresh must the information be? What happens if the system is down: is there a fallback? Which labels or feedback exist, and when do they arrive? Are there legal, privacy or safety limits? What does a mistake cost, and is one kind of mistake worse than the other?

When the interviewer leaves a number open, propose one and call it an assumption: "I'll assume about 100 million daily users and a peak of 100,000 requests per second. The design changes if that is wrong by a factor of ten, and I'll point out where." Asking the interviewer for every number suggests that you cannot continue without certainty.

It helps to connect each answer to a design choice, because a question whose answer changes nothing is not worth asking.

| Question | If the answer is … | … the design moves towards | If instead … | … it moves towards |
|---|---|---|---|---|
| How fast must the answer come? | 50 ms | small models and precomputed features | next morning | a nightly batch job |
| How fresh must inputs be? | seconds | a stream-processing path | a day | a daily table |
| What if it is down? | show a default list | simple redundancy and a fallback | nothing may pass unchecked | a design that refuses safely |
| When do labels arrive? | in seconds | frequent retraining | in months | early substitute signals |
| What does an error cost? | a wasted impression | automatic decisions | a person's account | thresholds plus human review |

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

One ratio is worth deriving instead of memorizing. An H100 can compute $989\times10^{12}$ operations per second, and it can load $3.35\times10^{12}$ bytes per second from its memory. So in the time in which it loads one byte, it can compute

```math
\frac{989\times10^{12}}{3.35\times10^{12}}\approx300\ \text{operations}.
```

Compare this with what a program needs. If the program performs only one operation for each byte it loads, the arithmetic units are finished long before the next byte arrives, and they wait. Its speed is limited by the memory. If it performs 1,000 operations per byte, the memory waits and the arithmetic is the limit. The border is at about 300. This way of reasoning is called the **roofline** argument (Chapters 38 and 98).

A language model that writes one token at a time, for one user, is far on the memory side. For each token it uses every weight once, with one multiplication and one addition. A 16-bit weight has two bytes, so this is about one operation per byte, 300 times less than the chip could do. If $b$ sequences are processed together, each loaded weight is used $b$ times, which gives about $b$ operations per byte. The memory traffic for the weights stays the same, and $b$ times as many tokens come out. This is why serving engines process many sequences in one batch (Chapter 89).

A small calculation shows what this ratio means. Take a model with 8 billion parameters stored in 16 bits, that is 16 GB. To produce one token for one user, every weight must be read once. Reading takes $16/3350\approx0.0048$ s, or 4.8 ms. The arithmetic needs $2\times8\times10^9=1.6\times10^{10}$ operations and takes $1.6\times10^{10}/10^{15}=0.016$ ms. The arithmetic units therefore wait for memory about 300 times longer than they work. This also gives a quick upper limit for one user on one such GPU: $1/0.0048\approx210$ tokens per second, no matter how fast the arithmetic is. With 32 users in one batch, the weights are still read once per step, so the 4.8 ms are shared by 32 tokens instead of one. Real systems are slower than these limits, because they also read the cache and do other work.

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

The sentence about zones deserves its own small picture. Let the peak need 60 machines, and put the service in three zones. If one zone disappears, the remaining two must carry all 60, so each needs 30. All three zones are built alike, so 90 machines are installed: $90/60=1.5$. With only two zones, each must carry everything alone, and the total is 120. More zones make the reserve cheaper: with $z$ zones the factor is $z/(z-1)$.

### One estimate from start to finish

Here is the whole pattern for one product, with the units written at every step. A photo application has 60 million daily users. Each user opens the feed 10 times a day, and each time the ranking service scores 500 photos.

**Requests.** Users times openings gives $60\times10^6\times10=6\times10^8$ requests per day. A day has 86,400 seconds, so the average is $6\times10^8/86{,}400\approx6{,}900$ requests per second. In the head, use $10^5$ seconds instead: $6\times10^8/10^5=6{,}000$. This is 14% too low, which does not matter when the number of users is itself uncertain.

**Peak.** With a peak factor of 4, the service must handle about 27,800 requests per second.

**Machines.** Suppose a benchmark shows that one machine sustains 800 requests per second within the latency target. We plan to use 60% of that, so each machine counts for 480. The fleet needs $27{,}800/480\approx58$ machines before any reserve for the loss of a zone, and about 87 with three zones.

**Network.** Suppose each photo is described by 768 numbers of 4 bytes, and the ranking machines fetch these vectors from a remote store for every request. One vector has $768\times4=3{,}072$ bytes. One request needs $500\times3{,}072\approx1.54$ MB. At the peak this is $27{,}800\times1.54\text{ MB}\approx42.7$ GB per second. Network links are sold in bits, and a byte has 8 bits, so this is about 340 Gb/s, more than three links of 100 Gb/s.

The last line is the most useful one. Nothing in the prompt suggested that moving vectors would be the hard part. The estimate shows it in one minute and also points to the repairs: keep the vectors in the memory of the ranking machines, use fewer or smaller numbers, or rank fewer photos. In 8 bits per number the traffic falls by a factor of four, and with vectors stored locally it falls to almost nothing.

Three habits prevent most mistakes. Write the unit beside every number, because GB and Gb differ by a factor of 8. Round early and say so, but do not round up at every step, because five steps of "a bit more" can double the result. At the end, compare the answer with something known. If an estimate says that a chat product needs more accelerators than exist, look for a slipped factor of a thousand before drawing conclusions.

Be honest about which inputs are measured. "How many requests per second can one GPU handle?" has no answer without the model, the sequence lengths, the batch policy, the hardware and the latency target. The right answer is: "I would benchmark it under the expected request distribution; for planning, if one server sustains 2,000 requests per second at the required p99, then 200,000 at peak needs about 100 servers before headroom and redundancy." The interviewer is checking that you know which numbers are assumptions.

### How uncertain is an estimate?

How much should we trust such a product? Start with two factors. The number of daily users is somewhere between 10 and 40 million, and each makes between 2 and 8 requests. The smallest product is 20 million and the largest is 320 million, a range of a factor of 16. But both factors must be at their extreme together to reach the ends, which is unlikely if they are unrelated. The realistic range is narrower, and we want to know by how much.

Products are awkward, but logarithms turn them into sums, and for sums of independent quantities the variances add. That is the whole idea. The number in the middle of a range from 10 to 40, for a quantity that varies by factors, is the **geometric midpoint** $\sqrt{10\times40}=20$: it is twice the low end and half the high end. On the logarithmic scale it is the ordinary midpoint.

In general, write the estimate as $E=\prod_kX_k$, with each factor known only to within a range. A convenient model is that each $X_k$ is **log-normal**, which means that its logarithm has a normal distribution: $\ln X_k\sim\mathcal N(\mu_k,s_k^2)$. A stated 90% range $[\ell_k,h_k]$ then fixes both parameters. The mean of the logarithm is the midpoint, $\mu_k=\tfrac12(\ln\ell_k+\ln h_k)$. A normal variable stays within 1.645 standard deviations of its mean with probability 90%, so the range on the logarithmic scale is $2\times1.645$ standard deviations wide, and $s_k=(\ln h_k-\ln\ell_k)/(2\times1.645)$. Because logarithms of independent factors add,

```math
\ln E\sim\mathcal N\Big(\sum_k\mu_k,\ \sum_ks_k^2\Big),
```

The median is the product of the geometric midpoints, and the central 90% interval is $\exp(\sum_k\mu_k\pm1.645\sqrt{\sum_k s_k^2})$. The standard deviations combine like the sides of a right triangle: square, add, take the root.

Apply this to the two factors above. The midpoints are 20 million and 4, so the median is 80 million requests. Each range spans a factor of 4, so each logarithmic range has width $\ln4\approx1.386$ and half-width 0.693. The half-widths combine to $\sqrt{0.693^2+0.693^2}\approx0.980$, and $e^{0.980}\approx2.67$. The 90% interval therefore goes from $80/2.67\approx30$ to $80\times2.67\approx213$ million. Multiplying the ends gave 20 to 320 million. That calculation adds the half-widths directly, $0.693+0.693=1.386$, as if both extremes always occurred together.

The share $s_k^2/\sum_j s_j^2$ says how much of the total uncertainty comes from factor $k$. In our example each factor contributes half. If the number of users were known exactly, all the uncertainty would come from the requests per user, and that is what you should ask about. The squares make this rule strong: a factor with twice the logarithmic width contributes four times as much.

For correlated factors, suppose their logarithms are **jointly** normal. The variance of the log product is $\sum_k s_k^2+2\sum_{i< j}\mathop{\mathrm{Cov}}\nolimits (\log X_i,\log X_j)$. Positive covariance widens the interval and negative covariance can narrow it. For example, if the number of users and uploads per user both rise during popular events, begin by measuring their joint variation at a common time resolution. Independent estimates made on mismatched periods can miss the shared peak.

The laboratory estimates one year of photo storage. It multiplies five factors:

| Factor | Range | Share of the uncertainty |
|---|---|---:|
| Daily users | 20–100 million | 27% |
| Uploads per user per day | 0.5–4 | 45% |
| Size of an upload | 1–5 MB | 27% |
| Days | 365 | 0% |
| Copies kept | 2–3 | 2% |

The median is 126 PB. The formula gives a 90% interval from 27 to 599 PB, and a simulation with random factors gives 27 to 596 PB. Multiplying all the lower ends and all the upper ends would give 7 to 2,190 PB. This range is more than three times too wide on each side, because it is very unlikely that all factors are extreme in the same direction. The last column says what to ask first: how often do people upload?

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

It holds for any arrival pattern and any distribution of service times, as long as the queue does not grow forever. To see why, watch a small system for 10 seconds. Four requests arrive, and they stay 1, 2, 2 and 3 seconds. Count the total time spent in the system in two ways. By request, it is $1+2+2+3=8$ seconds. By clock, it is the number of requests present at each moment, added up over the 10 seconds, so it equals $10L$. Both count the same thing, so $10L=8$ and $L=0.8$. Meanwhile $\lambda=4/10=0.4$ per second and $W=8/4=2$ seconds, and $0.4\times2=0.8$. The general argument is the same count over a long period, when the requests cut by the start and end of the period no longer matter.

The law converts between concurrency and latency. A service receiving 10,000 requests per second with a mean latency of 50 ms has on average $10{,}000\times0.05=500$ requests in flight. This number determines connection pools, thread counts and, for language models, how many sequences must keep their key–value caches in memory. It also gives a warning: if a dependency slows down and latency rises from 50 to 500 ms, the same traffic needs 5,000 places instead of 500, and a pool of 1,000 connections is exhausted although no more users have arrived.

**The M/M/1 queue.** This is the simplest model of waiting. One server handles one request at a time. Requests arrive at random moments, independently of each other, at an average rate $\lambda$; this is called a **Poisson process**. Service times are random too, with mean $1/\mu$, and follow the exponential distribution. Its special property is that the remaining time does not depend on how long the service has already lasted. The two letters M stand for this memoryless property, and the 1 for one server. The **utilization** is $\rho=\lambda/\mu$, the fraction of time the server is busy. The system is stable only if $\rho<1$.

Let $P(n)$ be the long-run fraction of time with exactly $n$ requests present. In the long run, the system goes up from $n$ to $n+1$ as often as it comes down from $n+1$ to $n$, because it cannot go up twice without coming down in between. Going up happens at rate $\lambda$ while there are $n$ requests, and coming down at rate $\mu$ while there are $n+1$. So $\lambda P(n)=\mu P(n+1)$, which means $P(n+1)=\rho\thinspace P(n)$: each extra request is less likely by the same factor. Starting from $P(0)$ this gives $P(n)=\rho^nP(0)$. The probabilities add to one, and $1+\rho+\rho^2+\cdots=1/(1-\rho)$, so $P(0)=1-\rho$ and

```math
P(n)=(1-\rho)\rho^n .
```

For the mean number $L$, note that at least $n$ requests are present with probability $\rho^n$, and the mean of a count is the sum of these probabilities: $L=\rho+\rho^2+\rho^3+\cdots=\rho/(1-\rho)$. By Little's law the mean time in the system is

```math
W = \frac{L}{\lambda} = \frac{1}{\mu-\lambda} = \frac{1/\mu}{1-\rho}.
```

For first-come-first-served service, it can be shown that the time in the system is itself exponential, with rate $\mu-\lambda$. So the chance of staying longer than $t$ is $e^{-(\mu-\lambda)t}$. For the 99th percentile set this chance to 0.01 and take logarithms: $(\mu-\lambda)t=\ln100\approx4.6$. The 99th percentile is therefore $4.6\thinspace W$. With a service time of 1 ms, that is $\mu=1000$ per second:

| Utilization $\rho$ | Mean number present | Mean time | 99th percentile |
|---:|---:|---:|---:|
| 0.50 | 1 | 2 ms | 9.2 ms |
| 0.80 | 4 | 5 ms | 23 ms |
| 0.90 | 9 | 10 ms | 46 ms |
| 0.99 | 99 | 100 ms | 461 ms |

Look at the last two rows. Traffic grew by 10%, and the delay became ten times longer. Latency grows like $1/(1-\rho)$: what matters is the free share of the server, not the busy share, and going from 90% to 99% busy divides the free share by ten. This is why services are planned to run at 50–70% utilization at the peak, and why "the machines are only 60% busy" is not evidence of waste.

Real services have several servers. For $c$ parallel servers that share one queue (the M/M/c queue), the probability that an arriving request must wait is given by the Erlang C formula, derived in Chapter 44. Sharing helps, and two servers show why. Let each serve 125 requests per second, a mean of 8 ms, and let 115 requests arrive per second. If a router sends each request to one of two separate queues at random, each queue is an M/M/1 with $\lambda=57.5$ and has mean time $1/(125-57.5)\approx14.8$ ms. If both servers take work from one queue, the mean time is $8/(1-0.46^2)\approx10.1$ ms, by the formula $(1/\mu)/(1-\rho^2)$ for two servers with $\rho=115/250=0.46$. The machines and the traffic are the same. The difference is that with separate queues a request can wait behind one server while the other is idle.

The variation of service times matters as much as their mean. For one server with any distribution of service time $S$ (the M/G/1 queue), the Pollaczek–Khinchine formula gives the mean waiting time before service starts:

```math
W_q=\frac{\lambda\thinspace\mathbb E[S^2]}{2(1-\rho)} .
```

Compare two services, both with mean service time 10 ms and arrivals of 0.08 per ms, so $\rho=0.8$. In the first, every request takes exactly 10 ms, so $\mathbb E[S^2]=100$ and $W_q=0.08\times100/0.4=20$ ms. In the second, 90% of requests take 1 ms and 10% take 91 ms. The mean is $0.9+9.1=10$ ms again, but $\mathbb E[S^2]=0.9\times1+0.1\times8281=829$, and $W_q\approx166$ ms. The waiting time is eight times longer at the same utilization, because many short requests are stuck behind a long one. A mixture of short and very long prompts behaves in this way. Separating requests by size, or limiting their size, reduces the queue without adding a machine.

**Load balancing.** With several servers, something must decide which server gets the next request. Choosing at random is simple, but by chance some servers get several requests while others have none. Choosing the server with the fewest waiting requests is better, but the router must then know the state of all servers at every moment. There is a good middle way: look at **two** servers chosen at random, and send the request to the less busy one. This makes long queues extremely rare compared with one random choice. The next section shows why. Many load balancers use this idea, or a related one: they send the request to the server with the fewest unanswered requests that they know of.

### The power of two choices, derived

There are two ways to use $N$ servers. All requests can wait in one common queue, and a server takes the next request when it is free. Chapter 44 treats this case. Or each server can have its own queue, and a router sends each request to one of them. This section studies the second case, with a router that looks at only a few servers.

We need a few assumptions. There are $N$ servers, and each works on one request at a time, in the order of arrival. The mean service time is our unit of time, so a busy server finishes on average one request per unit of time. Service times are exponential, and requests arrive independently of each other (a Poisson process), on average $\lambda N$ per unit of time. This means $\lambda$ per server, with $\lambda<1$; otherwise the servers could not keep up. For each request the router looks at $d$ servers chosen at random and takes the one with the fewest requests.

We do not follow each server. We follow only the fractions

```math
s_i=\text{fraction of servers that have at least }i\text{ requests}.
```

So $s_0=1$, because every server has at least zero. And $s_1$ is the fraction of busy servers. In the long run, the work that is done must equal the work that arrives, so $s_1=\lambda$. The fraction with *exactly* $i$ requests is $s_i-s_{i+1}$.

How does $s_i$ change?

**It goes up** when a request joins a server that has exactly $i-1$ requests, because this server then has $i$. When does the router choose such a server? The least busy of the $d$ servers must have exactly $i-1$. This means that all $d$ have at least $i-1$, but not all have at least $i$. The probability that all have at least $i-1$ is $s_{i-1}^d$, and the probability that all have at least $i$ is $s_i^d$. The difference, $s_{i-1}^d-s_i^d$, is what we want. Requests arrive at rate $\lambda$ per server, so the upward rate is $\lambda(s_{i-1}^d-s_i^d)$.

**It goes down** when a server with exactly $i$ requests finishes one. There is a fraction $s_i-s_{i+1}$ of such servers, and each finishes at rate 1.

For a very large number of servers the random fluctuations cancel, and the fractions follow the average rates. (Mitzenmacher, and Vvedenskaya, Dobrushin and Karpelevich, proved this step; we use it without proof.) So

```math
\frac{ds_i}{dt}=\lambda\big(s_{i-1}^d-s_i^d\big)-\big(s_i-s_{i+1}\big),
```

Read the first bracket for $d=2$: both samples have at least $i-1$ jobs with probability $s_{i-1}^2$, and both have at least $i$ with probability $s_i^2$. The difference is the chance that the better of the two has exactly $i-1$.

In the long run nothing changes, so the right side is zero for every $i$: $\lambda(s_{j-1}^d-s_j^d)=s_j-s_{j+1}$. Write this equation for $j=i,i+1,i+2,\ldots$ and add all of them. On the left, $-s_i^d$ from the first equation cancels $+s_i^d$ from the second, and so on, so only $\lambda s_{i-1}^d$ remains. On the right only $s_i$ remains, because $s_j\to0$. Hence $s_i=\lambda s_{i-1}^d$. For $d=2$, start from $s_0=1$ and apply it repeatedly: $s_1=\lambda$, then $s_2=\lambda\cdot\lambda^2=\lambda^3$, then $s_3=\lambda\cdot(\lambda^3)^2=\lambda^7$. The exponents 1, 3, 7, 15 are $2^i-1$. For general $d$ they are the sums $1+d+d^2+\cdots$, so

```math
s_i=\lambda^{\frac{d^i-1}{d-1}}\quad(d\ge2),\qquad s_i=\lambda^i\quad(d=1).
```

The table shows the difference at load $\lambda=0.9$.

| At least this many jobs | One random choice, $0.9^i$ | Two choices, $0.9^{2^i-1}$ |
|---:|---:|---:|
| 1 | 0.900 | 0.900 |
| 2 | 0.810 | 0.729 |
| 3 | 0.729 | 0.478 |
| 4 | 0.656 | 0.206 |
| 5 | 0.590 | 0.038 |

With one random choice the fractions decrease by the same factor at each step. With two choices the exponent doubles at each step, so long queues almost disappear; this is called **doubly exponential** decay. The sum of a column is the mean number of jobs per server, and Little's law turns it into the mean response time $\frac1\lambda\sum_{i\ge1}s_i$: 10 for random routing and 2.61 for two choices.

Most of the gain comes from the second sample, and a third helps much less. Load balancers that compare two servers, or a few, therefore come close to choosing the shortest queue of all, without knowing the state of every server. Two cautions apply. The information must be fresh: if many routers see the same old queue lengths, they all send work to the same server, which is called herding. And when jobs differ greatly in size, the number of jobs says little about the amount of work waiting.

The laboratory simulates 100 servers at load 0.9. Times are in units of the mean service time.

| Policy | Mean time | Theory | p99 |
|---|---:|---:|---:|
| One random server | 10.34 | 10.00 | 44.46 |
| Better of two | 2.67 | 2.61 | 8.96 |
| Best of three | 2.09 | 2.03 | 7.57 |
| Best of all 100 | 1.07 | – | 4.91 |

Looking at two servers instead of one reduces the p99 from 44 to 9. The fractions for two choices also agree with the formula:

| At least this many requests | 2 | 3 | 4 |
|---|---:|---:|---:|
| Measured | 0.731 | 0.485 | 0.2235 |
| Formula | 0.729 | 0.478 | 0.2059 |

For very long queues the agreement is worse. With three choices, 0.0328 is measured where the formula says 0.0148. The formula is for infinitely many servers, and 100 servers are too few for such rare events.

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

One user request is often answered by many machines. A search index, for example, may be divided into 100 parts, called **shards**, and each query must ask all of them. This is called **fan-out**. The request is complete only when the last answer has arrived, so one slow machine is enough to make it slow.

Let a request ask $n$ machines at the same time, and let each be slower than $t$ with probability $p$, independently of the others. The request is fast only if all $n$ are fast, which has probability $(1-p)^n$. Therefore

```math
P(\text{request} > t) = 1-(1-p)^n.
```

Take $p=0.01$ and let $t$ be the p99 of one machine. With $n=100$ shards, $1-0.99^{100}\approx0.63$. Almost two thirds of the requests wait for an answer that is as slow as the slowest 1% of one machine.

Turn the question around: how good must each machine be, so that only 1% of the *requests* are slow? We need $(1-p)^{100}=0.99$, which gives $p\approx0.0001$. Each machine must meet the target in 99.99% of its answers. This is the problem of "the tail at scale" (Dean and Barroso, 2013). It appears in divided indexes, in features read from many stores, and in models that run on many machines.

The same formula for smaller fan-outs shows how early the problem starts. With 10 backends, $0.99^{10}\approx0.904$, so 9.6% of requests meet at least one slow answer. With 50 backends it is 39.5%. For small $np$ a good shortcut is $np$ itself: 10 backends at 1% give about 10%. The shortcut overstates the result as $np$ grows, and at $n=100$ it would say 100%.

The formula also shows what can be done.

**Ask fewer machines.** Use fewer and larger shards, or send each request only to the shards that probably matter.

**Hedged requests.** Send the request to one machine. If it has not answered after some time, for example its p95, send a second copy to another machine that has the same data, and use the first answer. Only about 5% of the requests are sent twice.

**Tied requests.** Send two copies at once, and let the machine that starts first cancel the other copy.

**Partial results.** For search and ranking, answer with what has arrived before the deadline. Losing one shard out of 100 costs a little recall, which is often better than a late answer.

**Remove the causes.** Avoid pauses for memory cleaning (garbage collection), heavy background work, and other programs that share the machine.

### Order statistics, shared slowness and percentiles of sums

We can ask a more general question: which percentile of one machine decides a percentile of the request? Let $T_1,\ldots,T_n$ be the times of the $n$ machines, and let $F(t)=P(T_i\le t)$ be the probability that one machine answers within $t$. The function $F$ is called the **distribution function**. The $q$-**quantile** is the time $t$ with $F(t)=q$; for $q=0.99$ it is the p99. We write it as $F^{-1}(q)$.

The request takes the time of the slowest machine, $M=\max_iT_i$. It is at most $t$ exactly when all machines are, so for independent machines $P(M\le t)=F(t)^n$. We want this to equal $q$. Taking the $n$-th root gives $F(t)=q^{1/n}$, and so

```math
t_q(M)=F^{-1}\big(q^{1/n}\big).
```

For the p99 of a request and $n=100$, $q^{1/n}=0.99^{1/100}\approx0.9999$. This is again the p99.99 of one machine.

All of this assumes that the machines are slow **independently** of each other. In practice, slowness is often **shared**. A host that contains several shards pauses, a network connection is overloaded, or a burst of traffic slows every machine at once. Then the slow answers arrive together, in the same few requests, and all other requests are fast.

The laboratory compares the two cases with 100 machines. Each answer is three times slower with probability 2%. In the first case, this is decided separately for every machine. In the second, it is decided once per request, for all machines together. One machine alone looks the same in both cases: its p99 is 15 ms.

| | Requests slower than 15 ms | Median request | p99 of the request |
|---|---:|---:|---:|
| Independent slowness | 63.2% | 16.8 ms | 32.6 ms |
| Shared slowness | 3.0% | 10.5 ms | 31.7 ms |

So the measurements of one machine cannot tell you which case you have. You must look at the machines of the same request together. It matters, because the remedies differ. A second copy on another machine helps if one machine was slow by bad luck. It does not help if all are slow for the same reason.

Stages that follow one another raise a different question. Let $T_j$ be the time in stage $j$, so the request takes $\sum_jT_j$. May we add the p99 values of the stages to get a safe upper limit for the p99 of the total? Surprisingly, no, not even if the stages are independent.

Here is a counterexample. Each of two stages takes 10 ms with probability 0.994, and 110 ms with probability 0.006. The p99 of each stage is 10 ms, since more than 99% of its requests need only 10 ms. The sum of the two p99 values is 20 ms. But the total is 20 ms only if *both* stages are fast, which has probability $0.994^2\approx0.988$. This is less than 0.99. So more than 1% of the requests take at least 120 ms, and the p99 of the total is 120 ms, six times the sum.

There is a safe way, which does not even need independence. Give each stage $j$ a time limit $b_j$, and let $\alpha_j$ be the probability that the stage exceeds it. If the total is above $\sum_jb_j$, at least one stage must have exceeded its limit. The probability that at least one of several events happens is at most the sum of their probabilities (the **union bound**). Hence

```math
P\Big(\sum_jT_j>\sum_jb_j\Big)\le\sum_j\alpha_j .
```

For a p99 target, the allowances $\alpha_j$ must add up to at most 0.01. With two stages we can use 0.005 for each, that is, the p99.5 of each stage. The limits $b_1$ and $b_2$ may then be added. The result is safe but often too careful, because one request that is slow in both stages is counted twice. The direct way is to measure the total of each request.

In the laboratory there are four independent stages with a more ordinary distribution. The sum of their p99 values is 240.4 ms, and the p99 of the total is only 159.7 ms. Here the sum is too large; in the example with two stages it was too small. So the sum of the p99 values is neither an upper nor a lower limit in general.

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

Let us compute what a hedged request gains. The first copy is sent at time 0. If there is no answer after the delay $h$, a second copy goes to another machine, and we use whichever answer comes first. Let $T_1$ and $T_2$ be the times that the two copies need, independent of each other, and let $\bar F(t)=P(T>t)$ be the probability that one copy needs longer than $t$.

When is the hedged request still not answered at time $t$? Before $h$ there is only one copy, so the probability is $\bar F(t)$. After $h$, both copies must be late. The first has needed longer than $t$. The second started $h$ later, so it has needed longer than $t-h$. The two are independent, so we multiply. With $T_h$ for the time of the hedged request,

```math
P(T_h>t)=\begin{cases}\bar F(t), & t< h,\\[2pt] \bar F(t)\thinspace\bar F(t-h), & t\ge h,\end{cases}
```

After the delay, a small probability is multiplied by another small probability, and slow requests become very rare. The price is extra work: a second copy is sent for the fraction $\bar F(h)$ of the requests. If $h$ is the p95, this is 5%. Dean and Barroso (2013) reported large gains from this method, and the laboratory at the end of the chapter shows them for a system without queues.

Small numbers make the two lines concrete. A request takes 10 ms with probability 0.98 and 100 ms with probability 0.02. Send a second copy after 12 ms. In 98% of cases the first copy has already answered. In the other 2%, the second copy answers at $12+10=22$ ms with probability 0.98. Only if both copies are slow, with probability $0.02\times0.02=0.0004$, does the user wait 100 ms. The 99th percentile falls from 100 to 22 ms, and the extra load is 2% of the requests. The whole gain depends on the two copies being slow independently. If both go to machines that wait for the same overloaded disk, the second copy is slow too.

The formula leaves something out: the second copies are themselves work for the servers. Let $\rho$ be the utilization, the fraction of the time that a server is busy. If the slower copy is not cancelled, the utilization rises to about $\rho(1+\bar F(h))$. Queues get longer, so more requests are late at time $h$, so more second copies are sent, and so on. The loop is harmless when the servers have much free time. Near full load it can push them beyond their capacity. Retries have the same danger (Chapter 70).

Three measures keep the loop under control. Cancel the other copy as soon as one of them starts or finishes. Allow second copies only for a small fixed share of the traffic, a **hedge budget**. And switch hedging off when the servers are busy.

The laboratory simulates 20 servers with random routing. A request takes 1 ms with probability 0.98 and 20 ms otherwise. The second copy is sent after the p95 of the system without hedging, and nothing is cancelled.

| Utilization | p99 without hedging | p99 with hedging | Second copies |
|---:|---:|---:|---:|
| 0.3 | 20.83 ms | 18.28 ms | 5.9% |
| 0.5 | 32.90 ms | 24.46 ms | 6.1% |
| 0.7 | 64.72 ms | 162.79 ms | 14.3% |
| 0.8 | – | 1,735 ms | 61.3% |

At low load hedging helps. At 0.7 it makes the p99 more than twice as long, and at 0.8 the servers are overloaded. The delay matters too. With a fixed delay of 2 ms at utilization 0.5, which is shorter than the usual waiting time in the queue, 82% of the requests are sent twice and the p99 rises to 92 ms. So use hedging when the servers have free capacity and when machines are slow independently of each other, and take the delay from measured latencies.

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

### Dividing a latency budget

A latency **budget** divides the time allowed for a request among its stages. Times of stages that follow one another add up. Of stages that run at the same time, only the longest counts. A ranking request with a target of 150 ms could be divided like this:

| Stage | Budget |
|---|---:|
| Understand the query | 10 ms |
| Retrieve from several sources in parallel | 30 ms |
| Merge candidates and fetch features | 20 ms |
| First, cheap ranking | 15 ms |
| Main ranking | 40 ms |
| Final ordering | 10 ms |
| Network and data conversion | 25 ms |
| **Total** | **150 ms** |

Two warnings. First, these are time limits, not percentiles, and we have just seen that p99 values cannot be added. If the target is a p99, either measure the total or divide the allowed 1% among the stages. Second, the budget must contain everything the request waits for. Network, data conversion and access checks together often take longer than the model.

When some steps run in parallel, the total is the longest chain of steps that must wait for each other. This chain is called the **critical path**. Take the following request.

| Step | Duration | Must wait for |
|---|---:|---|
| A. Check user and parse request | 5 ms | nothing |
| B. Retrieve candidates | 25 ms | A |
| C. Read user features | 15 ms | A |
| D. Read candidate features | 12 ms | B |
| E. Rank | 40 ms | C and D |
| F. Apply rules and send | 8 ms | E |

A finishes at 5, B at 30, C at 20 and D at 42. Ranking needs both C and D, so it starts at 42 and ends at 82. The response leaves at 90 ms. Adding all the rows gives 105, which is too much, because C runs beside B. The critical path is A, B, D, E, F. Making C faster gains nothing: it already finishes 22 ms before anyone needs it. This spare time is called **slack**. Making B 10 ms faster gains the full 10 ms. The advice "optimize the slowest step" is therefore incomplete. Optimize a step on the critical path, and after each change look again, because another chain may have become the longest.

**Amdahl's law** limits what optimizing one stage can achieve. If a fraction $f$ of latency is accelerated by a factor $s$, the overall speedup is

```math
S=\frac{1}{(1-f)+f/s}\le\frac{1}{1-f}.
```

If model inference is 20% of request latency, even an infinitely fast model gives at most a speedup of 1.25. The first step in any latency discussion is therefore to find the dominant term.

The derivation is one line. Call the old time 1. The untouched part still takes $1-f$, and the accelerated part takes $f/s$, so the new time is $(1-f)+f/s$ and the speedup is old time divided by new time. In milliseconds: a request of 100 ms contains 20 ms of inference. Making inference ten times faster leaves $80+2=82$ ms, a speedup of 1.22. If instead the 60 ms spent waiting for features are halved, 70 ms remain, a speedup of 1.43. A modest gain on the large part beats a spectacular gain on the small one.

## Batching: throughput against latency

Batching lets several requests share work such as launching kernels or loading weights. Suppose running a batch of $b$ requests takes time $t(b)=t_0+kb$. Here $t_0$ is the fixed setup time, and $k$ is the extra compute time for each request. When batches are full, one worker completes $b$ requests in $t(b)$ units of time, so its capacity is $b/(t_0+kb)$ requests per unit time. Larger batches reduce the setup cost per request, but waiting for a full batch can make an individual request slower.

Take $t_0=4$ ms and $k=0.25$ ms per request. A batch of four takes 5 ms, giving capacity $4/(0.005\text{ s})=800$ requests per second. A batch of 16 takes 8 ms, giving 2,000 requests per second under the same model. If arrivals average 2,000 per second, the latter capacity offers no room for bursts or variability. The throughput calculation also leaves out queueing and other work.

How large must the batch be to keep up with the arrivals? The capacity must be at least the arrival rate, $b/(t_0+kb)\ge\lambda$. Multiply by the denominator: $b\ge\lambda t_0+\lambda kb$. Collect the terms with $b$: $b(1-\lambda k)\ge\lambda t_0$. If $\lambda k<1$, divide to get

```math
b\ \ge\ \frac{\lambda t_0}{1-\lambda k} .
```

Here $\lambda=2$ requests per ms, so $\lambda t_0=8$, $\lambda k=0.5$ and $b\ge16$. The case $\lambda k\ge1$ has a clear meaning too: even without any setup time, one worker needs $k$ ms per request, so it can never exceed $1/k=4$ requests per ms. Beyond this limit no batch size helps, and more workers are needed.

How long does a request wait until its batch is full? Requests arrive on average every $1/\lambda$ seconds. In a batch of $b$, the first request must wait for $b-1$ others, the second for $b-2$, and the last for none. The average of $0,1,\ldots,b-1$ is $(b-1)/2$, so the average waiting time is

```math
\frac{b-1}{2\lambda} .
```

For $b=16$ and 2,000 requests per second, this is $15/4000$ s, or 3.75 ms. The first request of a batch waits twice as long on average, 7.5 ms. This counts only the time to fill the batch, not the time until a worker is free. Both numbers are averages and say nothing about a percentile.

At night few requests come, and a batch of 16 might never fill. A **dynamic batcher** therefore has two rules: it sends the batch when it is full, *or* when the oldest request has waited for a fixed time, the **timeout**. The timeout limits the waiting for other requests. It does not limit the waiting for a busy worker.

Models that write one token at a time allow something better. The sequences in a batch end at different times. **Continuous batching** puts a new request into the free place after any decoding step, and does not wait until the whole batch is finished.

## Measuring latency correctly

Every latency number in a design is eventually measured, and three errors of measurement are common enough that interviewers ask about them.

### When the sample cannot give a finite upper limit

Say you measured $n$ independent requests from a continuous latency distribution and want a confidence interval for the true $q$-quantile $\xi_q$. Sort the observations from smallest to largest, and write $X_{(j)}$ for observation number $j$. Let $B$ be the number of observations below $\xi_q$. Each request falls below it with probability $q$, so $B$ has a binomial distribution with $n$ trials and probability $q$.

An interval with observed endpoints $[X_{(\ell)},X_{(u)}]$ covers $\xi_q$ when $\ell\le B< u$. If $B< \ell$, even the lower endpoint exceeds the quantile. If $B\ge u$, the upper endpoint falls below it. To get at least 95% coverage, choose the largest lower index $\ell$ with $P(B< \ell)\le0.025$ and the smallest upper index $u$ with $P(B\ge u)\le0.025$. Use an unbounded endpoint if no observed endpoint meets the corresponding condition. The binomial probabilities change in discrete steps, so actual coverage can exceed 95%.

Try it with $n=10$ measurements and the median, $q=0.5$. Each measurement falls below the true median like a fair coin toss. The chance of at most one such result among ten is $(1+10)/1024\approx0.011$, and the chance of at most two is $(1+10+45)/1024\approx0.055$. The first is below 0.025 and the second is not, so the lower endpoint is the second smallest value. By symmetry the upper endpoint is the ninth. The interval from the second to the ninth value covers the true median with probability $1-2\times0.0107\approx0.979$. No assumption about the shape of the latency distribution was needed. We only counted how many values fall on each side.

Now take $n=1{,}000$ measurements and ask for the p99.9, so $q=0.999$. How likely is it that *all* measurements lie below the true p99.9? The probability is $0.999^{1000}\approx0.368$. In more than a third of all such experiments, even the largest measurement is too small. So no observed value can serve as a reliable upper end, and the honest interval has no upper limit.

How many measurements are needed until the largest one can be used? For a 95% interval, each end may fail with probability 0.025. So we need $0.999^n\le0.025$. Taking logarithms gives $n\ge\ln0.025/\ln0.999$, which is 3,688 measurements. They must be independent, and they must come from the traffic you are interested in. Even then the interval can be wide, because latencies near the p99.9 are often far apart.

**Percentiles do not average.** Suppose that ten servers each report their own p99. The mean of these ten numbers is not the p99 of all requests. In the laboratory, nine servers have a mean latency of 10 ms and one overloaded server has 60 ms. The mean of the ten p99 values is 69 ms. The true p99 of all requests together is 138 ms, since most of the slow requests come from the one bad server.

The correct way is to combine the *counts*. Each server counts how many requests fell into each range of latencies, such as 10–11 ms and 11–12 ms. Such a table is a **histogram**. Histograms of several servers can be added range by range, and the percentile is then computed from the sum. If each range is a fixed percentage wider than the one before, the relative error is limited; Chapter 71 derives this.

**Some load tests hide pauses (coordinated omission).** Imagine a test program that sends a request, waits for the answer, and only then sends the next one. This is a **closed loop**. Now the server pauses for two seconds. The program waits, and records *one* slow request. Real users would have continued to arrive, and all of them would have waited. The test does not see them, because it stopped sending. An **open** test sends requests at planned times, whether or not the earlier ones were answered (Schroeder, Wierman and Harchol-Balter, 2006, compare the two).

The laboratory uses a server that answers in 1 ms, but pauses for 2 s in every 10 s:

| Test | Requests recorded | Mean | p99 |
|---|---:|---:|---:|
| Closed: wait for the answer, then 9 ms pause | 48,000 | 3.5 ms | 1.0 ms |
| Open: one request every 10 ms | 60,000 | 202 ms | 1,901 ms |

It is the same server. The closed test shows the problem only at the p99.9. A rough check of the open result: one fifth of the requests arrive during a pause, and they wait 1 s on average, so the mean is about $0.2\times1000=200$ ms.

So plan the sending times in advance, and measure each latency from the *planned* time. When you read a benchmark, ask whether its test was open or closed.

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

**A recommendation service.** There are 100 million daily users, and each makes 20 requests. That is $2\times10^9$ requests per day, or about 23,000 per second. With a peak factor of 5, the peak is about 115,000 per second. The servers should be at most 60% busy, so we need capacity for $115{,}000/0.6\approx190{,}000$ per second. If one ranking server handles 1,500 per second, that is about 130 servers, before we add reserves for a failed zone.

Now look inside a request. If each scores 500 candidates, the peak is $115{,}000\times500\approx5.75\times10^7$ scored candidates per second. Each candidate needs its features. This is why the features of candidates are read in groups and kept in a cache.

**A language-model service.** One million requests per day averages about 11.6 requests per second. At 1,000 generated tokens per request on average, that is about 11,600 output tokens per second. A fivefold peak with the same length mix takes about 57,900 output tokens per second. If an accelerator sustains 1,000 output tokens per second at the required streaming latency and every accelerator contributes equally, 58 is a decoding capacity estimate before headroom. It does not include prompt processing or failover.

A language model works in two phases. **Prefill** reads the prompt. All its tokens are known, so they are processed together, and the arithmetic is usually the limit. **Decode** writes the answer, one token after another. As we saw above, its limit is usually the speed at which weights and stored state can be loaded from memory. Large batches and long contexts can change this. So estimate the input tokens and the output tokens separately.

The two demands can be very different. Suppose the million daily requests above have prompts of 3,000 tokens and answers of 1,000. The average input rate is then about 34,700 tokens per second, three times the output rate. If the same accelerator can read 10,000 input tokens per second, reading needs $34{,}700\times5/10{,}000\approx17$ accelerators at the peak, in addition to the 58 for generation. A plan that counts only the output is too small by almost a third. If half of each prompt is a common introduction whose state can be reused, the reading demand is halved.

For a response of $N_{\rm out}\ge1$ tokens, let TTFT be the time from the request boundary to delivery of the first token. Let $g_i$ be the time from token $i$ to token $i+1$. The last token arrives at

```math
T_{\rm last}=\mathrm{TTFT}+\sum_{i=1}^{N_{\rm out}-1}g_i.
```

If the gaps are roughly equal, use their mean times $N_{\rm out}-1$. State the measurement boundary, since a client timing can include network transit and a server timing may stop at emission. Track availability separately and say how timeouts and canceled requests enter the latency report.

For example, with a TTFT of 0.5 s, gaps of 20 ms and 300 tokens, the last token arrives after $0.5+299\times0.02=6.48$ s. The user begins to read after half a second, so the first number decides whether the service feels responsive, while the gap only has to be shorter than reading speed. Reducing the gap to 10 ms saves 3 s in total. Reducing TTFT to 0.25 s saves only 0.25 s in total, but halves the time during which the screen is empty.

How many users can one machine serve at the same time? The limit is usually memory. For each token that it has read or written, the model keeps two lists of numbers, a **key** and a **value**, in every layer. It needs them when it writes later tokens, and storing them is cheaper than computing them again. This store is the **key–value cache**. Let the model have $L$ layers. In each layer there are $n_{kv}$ parts, called key–value heads, and each has vectors of $d_h$ numbers. One number takes $b$ bytes. Then the cache needs

```math
M_{\text{KV}} = 2\thinspace L\thinspace n_{kv}\thinspace d_h\thinspace b \quad\text{bytes per token}
```

where the factor 2 stands for one key and one value. Take $L=80$, $n_{kv}=8$, $d_h=128$ and $b=2$ bytes:

```math
2\times80\times8\times128\times2=327{,}680\ \text{bytes per token}.
```

A conversation with 8,000 tokens needs 8,000 times as much, 2.6 GB. Now the machine: four accelerators with 80 GB each have 320 GB. A model with 70 billion parameters of 2 bytes takes 140 GB. About 180 GB remain, and $180/2.6\approx70$. So about 70 such conversations fit, a little fewer in practice because other temporary data need space too.

In this model, 64 heads that ask share only 8 key–value heads (**grouped-query attention**). Without sharing there would be 64 key–value heads, a cache eight times larger, and room for only 8 conversations. Chapter 44 derives these quantities, and Chapter 89 designs the serving system around them.

**An embedding index.** One billion documents with 768-dimensional FP16 embeddings occupy $10^9\times768\times2\approx1.5$ TB, and three replicas 4.6 TB. If the index must be in memory on machines with 256 GB usable, at least 18 machines are needed, more with index overhead. Compressing vectors with product quantization to 64 bytes each reduces the raw size to 64 GB per replica, which changes the design from a sharded cluster to a few machines, at a cost in recall that must be measured (Chapter 82).

**A training-data pipeline.** If the product logs $5\times10^9$ events per day of 500 bytes each, it produces 2.5 TB per day; 180 days of retention with three-fold replication is 1.35 PB, and derived datasets multiply that. The pipeline needs distributed batch processing and columnar storage, and incremental computation becomes important.

**An evaluation platform.** Research teams produce 10,000 model versions per month. Each is tested on 200 tasks with 10,000 examples. That is $10^4\times200\times10^4=2\times10^{10}$ answers per month. With 500 tokens per answer, it is $10^{13}$ tokens per month. A month has about $2.6\times10^6$ seconds, so this is about $3.9\times10^6$ tokens per second, all the time. Evaluation is therefore a large user of accelerators. The design needs a queue with priorities, must recognize tests that were already run, and must store results together with the versions of model and data (Chapter 95).

**A fraud system.** With 50 million transactions per day, the average load is about 580 per second and a tenfold peak is under 6,000 per second, modest by internet standards. The estimate shows that throughput is not the hard part. The difficulty lies in the 50 ms decision latency with real-time features, the highly asymmetric error costs, delayed and censored labels, and adversaries who adapt. The scale profile tells you which parts of the design deserve the most time.

**Training compute.** Training a dense transformer with $P$ parameters on $T$ tokens costs about $6PT$ operations. For $P=7\times10^{10}$ and $T=1.5\times10^{13}$ this is $6.3\times10^{24}$. An H100 can do $10^{15}$ operations per second. Suppose that it reaches 40% of this in practice, $4\times10^{14}$. Then

```math
\frac{6.3\times10^{24}}{4\times10^{14}}\approx1.6\times10^{10}\ \text{seconds on one GPU},
```

or $4.4\times10^6$ GPU-hours. Divided among 8,192 GPUs, that is about 530 hours, or 22 days. With so many machines something fails nearly every day. How often the state is saved, and how quickly the run starts again, then become important questions (Chapters 43 and 90).

The factor 6 comes from counting. In the forward pass each parameter is used in one multiplication and one addition per token, which gives 2. The backward pass does two computations of the same size, one for the gradient with respect to the inputs of each layer and one for the gradient with respect to its weights, which gives 4 more. The count leaves out attention between positions and smaller terms, so it is a first estimate. Then divide step by step: $6.3\times10^{24}/(4\times10^{14})\approx1.6\times10^{10}$ seconds on one GPU, divided by 3,600 gives $4.4\times10^6$ hours, divided by 8,192 GPUs gives 534 hours, and divided by 24 gives 22 days.

## Metrics: business, model, and system

A design has three layers of metrics. A strong answer names all three and says how they are connected.

| Layer | What it measures | Examples | What it is used for |
|---|---|---|---|
| Business | What the organization wants | Revenue, users who return, fraud losses, tasks completed | Decides in an online experiment whether to launch |
| Model | Quality of the predictions, on stored data | Log loss, AUC, precision and recall, NDCG, calibration error | Selects a model before the experiment |
| System | The service itself | Latency percentiles, errors, availability, freshness, cost | Limits that must not be exceeded |

A model metric is useful only if a better value also gives a better business result. Do not assume this. Compare the two over several past launches.

**Accuracy is usually a poor metric.** With a fraud rate of 0.1%, a million payments contain 1,000 fraudulent ones. A model that approves everything is right 999,000 times. Its accuracy is 99.9%, and it is useless. Use instead the two questions that the product asks. Of the payments we flagged, how many were fraud? This is **precision**, $\mathrm{TP}/(\mathrm{TP}+\mathrm{FP})$, where TP counts the correct alarms and FP the false ones. Of the fraud that happened, how much did we catch? This is **recall**, $\mathrm{TP}/(\mathrm{TP}+\mathrm{FN})$, where FN counts the missed cases. Suppose the model flags 2,800 payments, of which 800 are fraud. Precision is $800/2800\approx0.286$, and recall is $800/1000=0.8$. Whether this is good depends on costs. If a flagged payment only triggers a confirmation on the phone, 2.5 false alarms per caught fraud may be fine. If it blocks the card, it may not be. Notice that the accuracy of this model is $(1{,}000{,}000-2{,}000-200)/1{,}000{,}000=0.9978$, lower than that of the useless one. When the costs are known, the expected cost of the decisions is better than any of these numbers. To compare models before a threshold is chosen, draw precision against recall for all thresholds; the area under this curve summarizes it.

**Thresholds from costs.** Let $p$ be the probability that a case is positive, for example that a payment is fraudulent. We can act on it, for example by blocking it, or leave it. If we act and the case is negative, this false alarm costs $C_{FP}$. On average, acting costs $(1-p)C_{FP}$. If we leave it and the case is positive, the miss costs $C_{FN}$. On average, leaving it costs $pC_{FN}$. Acting is better when

```math
(1-p)C_{FP}< pC_{FN}\quad\Longleftrightarrow\quad C_{FP}< p(C_{FP}+C_{FN})\quad\Longleftrightarrow\quad p>\frac{C_{FP}}{C_{FP}+C_{FN}} .
```

This needs true probabilities and known costs. If one of them is missing, try several thresholds on a validation set and take the one with the lowest measured cost, or one that satisfies a rule such as "precision at least 90%" or "at most 5,000 cases per day for the reviewers". The validation data must resemble the real traffic. Check the threshold again when the share of positive cases changes.

**Ranking and retrieval metrics.** For the first stage, use **recall at $`K`$**: the fraction of all relevant items that appear among the first $K$. A missing item cannot be brought back later.

For the final list, the order matters. Let $r_i$ be a grade of relevance for the result at position $i$, for example from 0 (useless) to 3 (perfect). The **discounted cumulative gain** adds a value for each result and gives lower positions less weight:

```math
\text{DCG@}K=\sum_{i=1}^K\frac{2^{r_i}-1}{\log_2(i+1)} .
```

The numerator is the value of the result: 0, 1, 3 or 7 for the grades 0 to 3. The denominator is the discount: 1 at the first position, 1.58 at the second, 2 at the third. The size of DCG depends on how many good results exist for this query. We therefore divide it by the DCG of the best possible order. The quotient is **NDCG**, and it is 1 for a perfect list.

Two others are common. The **mean reciprocal rank** takes $1/\text{rank}$ of the first relevant result and averages it over the queries. It fits when one good answer is enough. **Mean average precision** computes, for each query, the precision at the position of every relevant result, averages these values, and then averages over the queries.

All of them depend on which results were judged. If the judgments come from clicks, results that the old system never showed have no chance (Chapter 78).

A list of three results shows how these are computed. The first result is very relevant (grade 3), the second is irrelevant (0) and the third is relevant (2). The gains $2^r-1$ are 7, 0 and 3. The discounts $\log_2(i+1)$ for positions 1, 2 and 3 are 1, 1.585 and 2. So DCG is $7/1+0/1.585+3/2=8.5$. The best possible order is 3, 2, 0, with DCG $7+3/1.585\approx8.89$. Therefore NDCG is $8.5/8.89\approx0.956$. For the metrics with yes-or-no relevance, results 1 and 3 are relevant. The reciprocal rank is $1/1=1$, because the first result is relevant. The average precision takes the precision at each relevant position, $1/1$ and $2/3$, and averages them: 0.833. If there were a third relevant document that the system did not return, average precision would divide by 3 instead of 2 and give 0.556, while the reciprocal rank would not notice.

**Calibration.** A model is calibrated if its probabilities can be taken literally: among all cases with the prediction 0.2, about 20% are positive. To check it, sort the predictions into groups, for example 0–0.1, 0.1–0.2 and so on. In each group compare the mean prediction with the observed frequency. The average gap, with each group weighted by its size, is the **expected calibration error**. A **reliability diagram** plots the same comparison. The log loss and the Brier score also react to poor calibration, but they measure at the same time how well the model separates the cases (Chapter 11).

Calibration matters whenever the probability enters a calculation: in thresholds from costs, in auctions where a bid is multiplied by a click probability, when several predictions are combined, and in forecasts for the stock of a shop. If you only sort by the score, it does not matter.

**Online metrics and guardrails.** Online experiments (Chapter 96) measure the primary metric over a duration long enough to capture novelty effects and delayed outcomes, plus guardrails: latency, errors, complaints, unsubscribes, and metrics for groups that might be harmed. A launch usually requires a significant improvement in the primary metric and no significant degradation of any guardrail.

**Choosing the primary metric.** Consider the common question "design a video recommendation system; what would you optimize?" The click rate rewards attractive thumbnails, even when people leave after three seconds. Watch time repairs this, but favours long videos: 5 minutes of a one-hour video count more than a complete 3-minute video. The watched fraction favours very short ones. No single signal is right, which is why ranking systems combine several predictions, for example

```math
U=\alpha\thinspace P(\text{click})+\beta\thinspace\mathbb E[\text{watch time}]+\gamma\thinspace P(\text{like})-\delta\thinspace P(\text{negative feedback}) .
```

The weights $\alpha,\beta,\gamma,\delta$ express what the product values, and online experiments on a slower outcome, such as whether users return after a month, decide between settings. In an interview, name the signal, say how it can be won without helping the user, and say what you would measure to notice.

**Several objectives.** Most systems want several things at once: engagement and satisfaction, revenue and a pleasant experience, quality and low cost. Let $m_k$ be the measured value of objective $k$. There are three common approaches.

The first is a **weighted sum**, $\sum_kw_km_k$. It is simple. The weights $w_k$ say how much of one objective we give up for another. That is a decision about values, not a technical detail, and it should be reviewed from time to time. A ranker that adds several predicted probabilities, such as click, purchase and complaint, uses exactly this approach.

The second is a **constraint**: maximize revenue, but keep satisfaction above a fixed level. This is easier to discuss with the people responsible, since a limit is easier to understand than a weight.

The third is to show the **Pareto frontier**. An option is on it if no other option is better in one objective without being worse in another. All other options can be discarded, and people choose among those that remain.

## Availability, service-level objectives, and error budgets

**Availability** is the fraction of time, or of requests, for which the service works correctly. Its "nines" translate into downtime:

| Availability | Downtime per year | Downtime per 30 days |
|---|---|---|
| 99% | 3.65 days | 7.2 hours |
| 99.9% | 8.76 hours | 43.2 minutes |
| 99.99% | 52.6 minutes | 4.3 minutes |
| 99.999% | 5.3 minutes | 26 seconds |

What is the availability of a system that is built from parts? Let part $i$ work with probability $A_i$, independently of the others. There are two basic cases.

If the request needs **all** $n$ parts, the probabilities are multiplied:

```math
A_{\text{all needed}}=\prod_{i=1}^nA_i .
```

Ten parts with 99.9% each give $0.999^{10}\approx0.990$. The system is down ten times as much as a single part.

If **any one** of the parts is enough, the system fails only when all of them fail:

```math
A_{\text{one enough}}=1-\prod_{i=1}^n(1-A_i) .
```

Two copies with 99% each give $1-0.01^2=0.9999$.

The weak point is the word "independently". A shared power supply, or a wrong setting that is sent to all copies at once, makes them fail together, and the second formula is then far too optimistic. Still, the formulas teach two rules. Let a request depend on as few parts as possible. And make parts optional where you can, so that a failure gives a weaker answer and not an error.

The value of a soft dependency can be computed. Four services in series at 99.9% each succeed together in $0.999^4\approx0.996$ of requests, so 4 in 1,000 fail. Now add a fallback that shows a stored popular list and works 99% of the time, independently of the main path. A request fails only if both fail: $0.004\times0.01=0.00004$, or 4 in 100,000. A simple fallback of modest quality did more than making any single service excellent. The users in those 0.4% of cases receive a poorer page, so count them separately.

### Availability from failure and repair, redundancy, and common-mode failures

Availability has two causes: how rarely something fails, and how quickly it is repaired. Imagine a component that works for some time, fails, is repaired, works again, and so on. Let $\mathrm{MTTF}$, the *mean time to failure*, be the average length of a working period, and $\mathrm{MTTR}$, the *mean time to repair*, the average length of an outage. One cycle consists of one of each. On average it lasts $\mathrm{MTTF}+\mathrm{MTTR}$, and the component works during $\mathrm{MTTF}$ of it. Over many cycles, the fraction of time in which it works is therefore

```math
A=\frac{\mathrm{MTTF}}{\mathrm{MTTF}+\mathrm{MTTR}},
```

Only the averages matter, not how the lengths vary. If repairs are short compared with the working periods, the fraction of time *not* working is about $\mathrm{MTTR}/\mathrm{MTTF}$. So halving the repair time helps as much as halving the number of failures, and it is usually cheaper.

For example, one failure in 30 days, that is in 720 hours, with two hours of repair gives $720/722=0.99723$. With one hour of repair it is $720/721=0.99861$. The outage time is halved.

**Redundancy of the N+k kind.** A service that needs $m$ healthy replicas and runs $n=m+k$, each independently unavailable with probability $u$, is available when at most $k$ are down:

```math
A_{n}=\sum_{j=0}^{k}\binom{n}{j}u^j(1-u)^{n-j}.
```

The formula adds the probabilities of exactly 0, 1, up to $k$ replicas being down. A small case can be checked by hand. Two replicas are needed, each is down 10% of the time, and there is one spare, so $n=3$. All three are up with probability $0.9^3=0.729$. Exactly one is down with probability $3\times0.1\times0.9^2=0.243$. The service works in both cases: 0.972. Without the spare it would be $0.9^2=0.81$.

With $u=0.00277$ (the replica above) and $m=8$, the laboratory finds 0.978 with no spare, 0.99973 with one, 0.9999975 with two and 0.99999998 with three. Each added spare multiplies the unavailability by roughly $(n+1)u/(k+2)$, a factor of about $10^{-2}$ here. This is why one or two spares per failure domain are usually enough, provided failures are independent.

**Common failures.** The formula assumed that replicas fail independently. Often they do not. A wrong setting, a bad model version, a service that all replicas need, or a failure of the whole region stops all of them at once.

A simple model, called the **beta-factor model**, describes this. A single replica is unavailable a fraction $u$ of the time. A part $\beta$ of this has causes that hit all replicas together, and the rest has causes that hit only this replica. Take two replicas, one of which is enough. The service is down if the common cause is present, with probability $\beta u$, or if both replicas fail separately, with probability $((1-\beta)u)^2$. Added together,

```math
1-A\approx\beta u+(1-\beta)^2u^2 .
```

Compare the two terms for $u=0.00277$. The second is at most $u^2$, about $7.7\times10^{-6}$. The first is $\beta u$, which is larger than that as soon as $\beta>u$, so already when 0.3% of the failures are common.

| Common part $\beta$ | Unavailability, formula | Simulation |
|---:|---:|---:|
| 0 | $7.67\times10^{-6}$ | – |
| 0.01 | $3.52\times10^{-5}$ | $3.26\times10^{-5}$ |
| 0.1 | $2.83\times10^{-4}$ | $2.84\times10^{-4}$ |

If one failure in ten is common, the second replica gives an unavailability 37 times worse than the independent calculation promises. More replicas would not help, since the common part does not become smaller. What helps is reducing $\beta$: send new settings and models to a few places first (Chapter 76), let regions use separate services, and use a fallback that does not need the part that failed.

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

Three terms are used when a team promises reliability. A **service-level indicator** (SLI) is something you measure, such as the fraction of requests answered correctly within 200 ms. A **service-level objective** (SLO) is your target for it, such as 99.9% over 30 days. A **service-level agreement** (SLA) is a contract with a customer. It is usually less strict than the internal target, and breaking it has a price.

What the objective still permits is the **error budget**. With 99.9%, 0.1% of the requests may fail. Over 30 days this corresponds to a complete outage of 43 minutes. The budget helps to decide how much risk to take. If much of it is left, the team can release changes and try experiments. If it is used up, the team stops risky changes and works on reliability.

For machine learning, uptime is not enough, because a system can answer every request and still give poor answers. Add indicators for this: how many requests were answered by the main model and not by a fallback, how old the features are, and whether the distribution of the predictions has changed.

The speed at which the budget is used is called the **burn rate**. With a 99.9% objective, an error rate of 0.1% uses the budget exactly over the 30 days, a burn rate of 1. If a bad release causes 1% errors, the burn rate is 10 and the whole month is spent in 3 days. If everything fails, the rate is 1,000 and the budget lasts 43 minutes. Alerts are therefore set on the burn rate over a time window instead of on single failures: a fast burn wakes somebody up, and a slow one opens a ticket. Chapter 77 designs such alerts.

**Graceful degradation** means that a failure makes the answer weaker instead of making it disappear. Consider a ranking service. If the feature store fails, rank with default values, or with a simpler model that was trained without these features. If the ranker fails, show stored results or popular items. If everything fails, show a fixed list. Each of these fallbacks must be built, tested and monitored. A fallback that has never run in production will probably not work on the day you need it.

Too much traffic is another kind of failure. **Load shedding** rejects unimportant requests early, so that the others stay fast. **Backpressure** limits the length of each queue and tells the sender to slow down when the queue is full. Without a limit, a queue can become so long that every answer arrives too late to be useful.

## Freshness and consistency

The word "fresh" has several meanings, and mixing them leads to wrong designs.

| Kind | What it measures | Typical size |
|---|---|---|
| Feature freshness | From an event to its effect on the features | Seconds for live counters, a day for nightly tables |
| Model freshness | Age of the weights | Hours to weeks |
| Training-data freshness | From an event until it can be used for training | Hours to a day |
| Label delay | Until the true outcome is known | Seconds for a click, weeks for a return, months for a disputed payment |

The last row limits the second. If it takes two months to learn which payments were fraudulent, training every hour does not teach the model about this morning's fraud. A quick reaction must come from the features, which can change within seconds.

**Consistency** describes what a reader may see after someone has written new data (Chapter 70). If the data are kept in several copies, one copy may still have the old value for a moment. With **eventual consistency** this is allowed, and the copies agree after some time. With **strong consistency** every reader sees the latest value, but writing is slower and can become impossible during a failure.

Choose for each kind of data separately, by asking what happens if an old value is used. A counter of views that is three seconds old changes a prediction by almost nothing, so eventual consistency is fine. A withdrawn permission, an advertising budget that must not be exceeded, the last piece in stock, or a request to delete data must be respected at once, so these need strong consistency.

The same question decides what to do when writing fails. A recommender can continue with old data. An advertising system must stop showing an advertisement if it cannot record what has been spent.

## Estimating cost

Cost is a requirement too, and interviewers ask about it more and more often. Start from the price of one machine for one hour. Suppose that an accelerator costs 3 USD per hour (an assumption, since prices vary widely) and writes 2,000 tokens per second. In an hour it writes $2{,}000\times3{,}600=7.2$ million tokens, so a million tokens cost $3/7.2\approx0.42$ USD. This assumes that it is always busy. At 50% utilization, the cost is twice as high.

Larger batches produce more tokens per second and so reduce this cost, but each user then waits longer for a token. Cost and latency must be decided together.

For a recommender, multiply the number of servers by their price per hour and by the hours of a month, and divide by the number of requests in a month. For storage, multiply bytes, copies and price per byte.

Finally, compare the cost with the value of a request. A model that costs 0.0001 USD per request is cheap for a shop where an order brings tens of dollars. It is expensive for a feed that earns a small part of a cent per item shown.

Compare the cost of a better model with its value. A ranking service needs 200 servers at 3 USD per hour. That is 600 USD per hour, 14,400 per day and about 5.26 million USD per year. A new model improves NDCG by 0.2% and needs twice as many servers. Is it worth it? The metric cannot answer. The question is whether 0.2% of NDCG brings more than 5.26 million USD per year. If an online experiment shows that profit rises by 0.1% on a business with 10 billion USD of yearly profit, the answer is clearly yes, 10 million against 5.26. With 100 million USD of yearly profit the same relative gain is worth 0.1 million, and the answer is no. The same model can be right for one company and wrong for another. The experiment must also be able to detect an effect of this size, which Chapter 96 discusses.

## Choosing between alternatives

Several recurring choices can be decided with the numbers above.

**Latency against accuracy.** A larger model may be better but too slow. Compare the gain in quality, measured online, with the loss from slower answers, which can be measured online as well. Often you can avoid the choice. Train a small model to imitate the large one (**distillation**). Use the large model only for the best candidates. Store its results. Or compute them before the request arrives.

Applying the large model only to the top candidates often settles the question. Suppose the small model scores 500 candidates in 10 ms, and the large one needs 0.4 ms per candidate. Scoring all 500 with the large model takes 200 ms, too slow for a budget of 60 ms. Scoring the best 100 of the small model takes $10+40=50$ ms. The price is that an excellent candidate which the small model places below rank 100 is lost. Measure how often the large model's favourite items are outside this set before choosing the cut.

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

**Queues.** The simulation agrees with the M/M/1 formulas within its random error; at heavy load, the averages settle slowly. The p99 follows $\ln100/(\mu-\lambda)$. It rises from about 9 ms at half load to about 100 ms at 95% load.

**Fan-out and hedging.** With 100 parallel calls, 63% of the requests meet at least one answer beyond the p99 of a single call. Sending a second copy after the p95 reduces the p99 of the request from about 100 ms to about 23 ms, for 5% more calls. This simulation has no queues, so it does not show the danger under heavy load.

**Batching.** At 2,000 requests per second:

| Batch size | Capacity per second | Result |
|---:|---:|---|
| 1 | 235 | Far too slow |
| 16 | 2,000 | Exactly the arrival rate, so the queue grows without limit |
| 64 | 3,200 | Enough, with about 16 ms of mean filling time and 20 ms of computing |

A batcher with a size limit and a timeout moves between such cases by itself when the traffic changes.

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

This section collects practical advice for the first ten minutes of an interview, when requirements and numbers are discussed.

**When somebody says "the latency is 50 ms".** Ask which latency. A **percentile** answers precisely: a p95 of 80 ms means that 95% of requests finish within 80 ms. The mean hides the slow requests. If 98 requests take 10 ms and 2 take 510, the mean is 20 ms, which describes nobody's experience. Users who send many requests meet the slow ones often: a person who loads 100 pages meets, on average, one that is slower than the p99.

**Do not present unknown numbers as known.** To the question "how many requests per second can one GPU serve?" a fixed number is a wrong answer, because it depends on the model, the input length, the batching, the precision and the latency limit. A good answer names the missing measurement and then continues: "I would benchmark it with our real mixture of requests. To plan, I assume 2,000 per second per server at the required p99. Then 200,000 at the peak need 100 servers before headroom. If the benchmark gives 1,000, this doubles, and the rest of the design stays the same."

**When the interviewer gives no numbers.** Make assumptions and keep moving. "I assume 100 million daily users and about 20 requests each. That is roughly 23,000 requests per second on average and 100,000 at the peak, so retrieval and features must be spread over many machines. If it were a tool for 5,000 employees, one machine and a spare would do, and I would design something much simpler." Naming the point at which the design would change shows that the number was used for a purpose.

**Find the limiting step first.** A system receives 1,000 requests per second, and the model needs 3 seconds per request while the limit is 100 ms. Discussing how to spread traffic over regions misses the problem: no number of machines makes a single request faster. In another system the model takes 5 ms and the feature store 300 ms. Reducing the model to 3 ms saves less than 1%. Before proposing any optimization, write down where the time goes.

**When a feature service is unavailable.** There are three possible reactions: fail the request, continue with old or default values, or use a simpler model that does not need the features. For recommendations, continuing is nearly always better than an empty page. For approving a large loan, old values may be unacceptable, and the request should wait or go to a person. The rule is to compare the cost of a wrong decision with the cost of no decision. State the choice for each dependency, and count how often each fallback is used.

**CPU or GPU.** A GPU computes many similar operations at once. It pays off when the model is large and enough requests arrive to fill batches. For a small tree model with 50 requests per second, a CPU server answers in under a millisecond of computing, costs less and is simpler to operate. "The GPU is faster" is therefore not an answer. Compare cost per request at the required latency.

**What to know before drawing anything.** In your head, check that you can say what is predicted and for whom; at what scale and with what latency; how often the prediction must change; where the data and labels come from and when they arrive; which metric decides success; which error is most expensive; how much downtime is acceptable; what privacy rules apply; and what happens when the model is unavailable. Do not read this list aloud. Ask only about the gaps that would change the design, and assume the rest openly.

**A spoken opening.** For "design a personalized product ranking system", one minute could sound like this. "I will first fix the goal and the limits, because they decide the architecture. I assume an interactive page that should increase purchases net of returns, not only clicks. With 100 million daily users and 20 requests each, we have about 23,000 requests per second, and I plan for 115,000 at the peak. I assume 100 ms at the 99th percentile, and that what the user did a few seconds ago should influence the result. The catalogue is too large to score every product with an expensive model in that time. I would therefore use a fast retrieval step followed by a stronger ranking step, with recent actions read from an online store." No model has been named, yet three parts of the design already follow from stated numbers.

## Estimating what a fan-out deadline buys

A product-search request sends the same query to four shards and returns after all four reply. Give each shard a fixed 80 ms deadline within the search service. For $i=1,\ldots,4$, let $A_i$ be the event that shard $i$ replies by 80 ms. The fan-out phase meets its deadline exactly when all four events occur. If they are independent and each occurs with probability 0.99, then the joint probability is $P(A_1\cap A_2\cap A_3\cap A_4)=0.99^4\approx0.961$. In this example about 39 of every 1,000 fan-outs miss the deadline.

If the four shards always slow down together and have the same 1% miss probability, then all four succeed with probability 0.99. Both examples have identical per-shard deadline metrics. Measure the slowest shard on each request to retain and quantify the dependence. Also record incomplete responses when some shards fail or the service stops waiting at the deadline. Scoring only completed requests can exclude the requests that make the service unreliable.

## Graded practice: estimates, queues and budgets

The first exercises need only the definitions and a pencil. The later ones are at interview level. Their themes are common in published question collections, but no company is named because we have not confirmed where a given question was asked. Try each estimate first with rounded numbers in your head, then exactly.

### Warm-up

**Exercise 69.10.** A service receives 6 billion requests per day. What are the average rate and the rate at a peak of four times the average? Do it once with $10^5$ seconds per day and once exactly.

*Solution.* Rounded: $6\times10^9/10^5=60{,}000$ on average and 240,000 at the peak. Exactly: $6\times10^9/86{,}400\approx69{,}444$ and about 277,800. The rounded value is 14% too low, always by the same factor, so you can add 15% at the end.

**Exercise 69.11.** Each of 400 million events per day has 2 kB. How much is stored in 90 days with three copies? What is the average network rate, in MB/s and in Mb/s?

*Solution.* One day is $4\times10^8\times2\text{ kB}=800$ GB. Ninety days are 72 TB, and three copies are 216 TB. The average rate is $800\text{ GB}/86{,}400\text{ s}\approx9.3$ MB/s, or about 74 Mb/s. The rate is tiny and the storage is moderate, so neither shapes the design.

**Exercise 69.12.** A worker pool has 200 threads, and each request occupies one thread for 80 ms. What is the largest possible throughput? A dependency becomes slow and requests take 400 ms. What happens?

*Solution.* Little's law with all threads busy: $\lambda=L/W=200/0.08=2{,}500$ requests per second. At 400 ms the limit is 500 per second. If traffic stays at, say, 1,500 per second, the queue grows without bound, although the machines are almost idle because the threads only wait. The remedy is a short timeout on the dependency, a separate limited pool for it, and a fallback.

**Exercise 69.13.** Three reads take 8, 20 and 12 ms. A model that needs all three takes 30 ms, and a final step takes 5 ms. What is the response time if the reads run one after another, and if they run together? Which read is worth optimizing in each case?

*Solution.* One after another: $8+20+12+30+5=75$ ms, and every saved millisecond counts in full. Together: $20+30+5=55$ ms. Now only the 20 ms read matters, and only until it reaches 12 ms, because then the third read becomes the longest.

**Exercise 69.14.** A ranked list has relevance grades 0, 2, 1. Compute DCG and NDCG. Then compute the reciprocal rank and average precision, treating every grade above 0 as relevant.

*Solution.* The gains are 0, 3 and 1. DCG is $0+3/1.585+1/2\approx2.393$. The best order 2, 1, 0 gives $3+1/1.585\approx3.631$, so NDCG is about 0.659. The first relevant result is at position 2, so the reciprocal rank is 0.5. The precisions at the relevant positions are $1/2$ and $2/3$, with average 0.583.

**Exercise 69.15.** The objective is 99.5% successful requests over 30 days. How many minutes of full outage does this allow? A release makes 2% of requests fail. After how many days is the budget gone?

*Solution.* The month has 43,200 minutes, and 0.5% is 216 minutes. The burn rate is $2/0.5=4$, so the budget lasts $30/4=7.5$ days.

### Interview level

**Exercise 69.16 (coding).** Given the duration of each step and the steps it must wait for, compute the total response time, the critical path, and the slack of every step.

*Solution.* Visit the steps in an order in which every step comes after those it waits for. The earliest start of a step is the latest finish among them. Then go backwards: the latest allowed finish of a step is the smallest latest start among the steps that wait for it, or the total time if there are none. The difference between the latest and the earliest finish is the slack. Steps with zero slack form the critical path (or several, if there are ties). The work is proportional to the number of steps plus dependencies.

```python
def g69_critical_path(duration, needs):
    order, state = [], {}
    def visit(x):
        if state.get(x) == "open":
            raise ValueError("dependencies form a cycle")
        if x not in state:
            state[x] = "open"
            for y in needs.get(x, []):
                visit(y)
            state[x] = "done"
            order.append(x)
    for x in duration:
        visit(x)
    finish = {}
    for x in order:
        finish[x] = duration[x] + max((finish[y] for y in needs.get(x, [])), default=0)
    total = max(finish.values())
    latest = {x: total for x in duration}
    for x in reversed(order):
        for y in needs.get(x, []):
            latest[y] = min(latest[y], latest[x] - duration[x])
    return total, {x: latest[x] - finish[x] for x in duration}

g69_dur = {"A": 5, "B": 25, "C": 15, "D": 12, "E": 40, "F": 8}
g69_need = {"B": "A", "C": "A", "D": "B", "E": "CD", "F": "E"}
g69_total, g69_slack = g69_critical_path(g69_dur, g69_need)
print(g69_total, g69_slack)
assert g69_total == 90 and g69_slack == {"A": 0, "B": 0, "C": 22, "D": 0, "E": 0, "F": 0}
# meaning of slack: a step can become that much slower for free, and one millisecond more is felt
for g69_x, g69_s in g69_slack.items():
    for extra, want in ((g69_s, 90), (g69_s + 1, 91)):
        assert g69_critical_path({**g69_dur, g69_x: g69_dur[g69_x] + extra}, g69_need)[0] == want
```

**Exercise 69.17 (coding).** Write a function that returns the number of machines to install in each zone, given the peak rate, the rate of one machine, the target utilization, the number of zones and the number of zones that may fail at once. Which roundings matter?

*Solution.* After $f$ failures, $z-f$ zones share the peak, and each needs that share divided by the usable rate of a machine, rounded up. Round once, at the end and per zone: a zone cannot have half a machine. Rounding the total first and then dividing it can give a zone too few or too many.

```python
def g69_fleet(peak, per_machine, util, zones, may_fail):
    if not 0 < util < 1 or not 0 <= may_fail < zones:
        raise ValueError("bad utilization or zone numbers")
    return math.ceil(peak / (zones - may_fail) / (per_machine * util) - 1e-9)

g69_peak = 5 * 2e9 / 86400
assert g69_fleet(g69_peak, 1500, 0.6, 3, 0) == 43 and g69_fleet(g69_peak, 1500, 0.6, 3, 1) == 65
for _z, _f in ((2, 1), (3, 1), (4, 1), (5, 2)):          # after _f failures no machine is above target
    per_zone = g69_fleet(g69_peak, 1500, 0.6, _z, _f)
    assert g69_peak / ((_z - _f) * per_zone) <= 1500 * 0.6 + 1e-6
    print(f"{_z} zones, {_f} may fail: {per_zone} per zone, {_z * per_zone} in total")
```

**Exercise 69.18 (debugging).** A dashboard shows one latency for the whole fleet. Its code is below. On a day when one of ten hosts was overloaded, the dashboard stayed green while users complained. Explain, and repair it.

```python
# fragment
host_p99 = [percentile(host.latencies, 99) for host in hosts]
fleet_p99 = mean(host_p99)
```

*Solution.* A percentile of a union is not the mean of the percentiles. Suppose nine hosts always answer in 10 ms and the tenth always in 500 ms, with equal traffic. The mean of the p99 values is $(9\times10+500)/10=59$ ms, which looks harmless, but 10% of all requests take 500 ms, so the true fleet p99 is 500 ms. The mean can also err in the other direction, and it ignores that hosts receive different amounts of traffic.

Each host must send something that can be combined correctly. A histogram with fixed bucket limits works: add the counts of all hosts, then find the bucket that contains the 99th percentile. The answer is exact up to the width of a bucket. Buckets whose limits grow by a constant factor keep the relative error constant.

```python
def g69_bucket(x, growth=1.05):
    return math.ceil(math.log(x) / math.log(growth))
def g69_merged_quantile(histograms, q, growth=1.05):
    merged = {}
    for h in histograms:
        for b, c in h.items():
            merged[b] = merged.get(b, 0) + c
    need, seen = q * sum(merged.values()), 0
    for b in sorted(merged):
        seen += merged[b]
        if seen >= need:
            return growth ** b                       # upper limit of the bucket

_g69rng = np.random.default_rng(6918)
g69_hosts = [_g69rng.exponential(10, 4000) for _ in range(9)] + [_g69rng.exponential(60, 4000)]
g69_hists = []
for lat in g69_hosts:
    h = {}
    for x in lat:
        h[g69_bucket(x)] = h.get(g69_bucket(x), 0) + 1
    g69_hists.append(h)
g69_true = np.sort(np.concatenate(g69_hosts))[math.ceil(0.99 * 40_000) - 1]
g69_est = g69_merged_quantile(g69_hists, 0.99)
g69_mean = np.mean([np.quantile(x, 0.99) for x in g69_hosts])
print(f"true {g69_true:.0f} ms, merged histogram {g69_est:.0f} ms, mean of host p99s {g69_mean:.0f} ms")
assert g69_true <= g69_est <= g69_true * 1.05 * (1 + 1e-9) and g69_mean < 0.7 * g69_true
```

**Exercise 69.19 (coding).** For the batch model $t(b)=t_0+kb$, find the smallest batch size that keeps up with an arrival rate $\lambda$ while leaving a fraction of the capacity free. Return "impossible" when no batch size works. Check against a direct search.

*Solution.* With target utilization $U$ the condition is $\lambda\le U\thinspace b/(t_0+kb)$. This is the inequality of the chapter with $\lambda$ replaced by $\lambda/U$, so $b\ge(\lambda/U)t_0/(1-(\lambda/U)k)$ when $(\lambda/U)k<1$. We want the smallest such batch, because a larger one makes each request wait longer.

```python
def g69_min_batch(lam, t0, k, util=1.0):
    r = lam / util
    if r * k >= 1:
        return None
    return max(1, math.ceil(r * t0 / (1 - r * k) - 1e-9))

assert g69_min_batch(2, 4, 0.25) == 16 and g69_min_batch(2, 4, 0.25, 0.7) == 40 and g69_min_batch(4, 4, 0.25) is None
for _ in range(300):
    lam, t0, k, u = _g69rng.uniform(0.1, 3), _g69rng.uniform(0.5, 6), _g69rng.uniform(0.05, 0.6), _g69rng.uniform(0.4, 1)
    direct = next((b for b in range(1, 20_000) if u * b / (t0 + k * b) >= lam), None)
    got = g69_min_batch(lam, t0, k, u)
    assert got == direct or (direct is None and (got is None or got >= 20_000))
print("smallest batch agrees with direct search")
```

**Exercise 69.20.** A candidate presents this plan. Find the errors. "We have 100,000 requests per second, each with 500 candidates and a 768-number vector per candidate. In 32-bit precision a vector is 768 bytes, so we fetch 38 GB/s. One 100 Gb/s link carries 100 GB/s, so one link is enough. Each of our 20 servers handles 5,000 requests per second, so we are exactly at capacity."

*Solution.* There are three errors. A 32-bit number has 4 bytes, so the vector has 3,072 bytes and the traffic is $10^5\times500\times3{,}072\approx153.6$ GB/s. A 100 Gb/s link carries at most 12.5 GB/s, so at least 13 fully loaded links are needed, not one. Finally, "exactly at capacity" means a utilization of 1, where the queue grows without bound. At 60% use, 34 servers are needed. The first two errors multiply: the plan underestimates the network by a factor of about 32. The design should change so that the vectors are not fetched at all, for example by storing them on the ranking servers.

**Exercise 69.21.** Model B is better than model A offline, but takes 90 ms instead of 30 for the 400 candidates of a request. The stage has 45 ms. The product team insists on B. What do you propose?

*Solution.* First ask where the 90 ms go, because the options differ. If the time grows with the number of candidates, B needs about 0.22 ms per candidate. Let A score all 400 in 30 ms, then B may score about 60 candidates in the remaining 15 ms. Measure how often B's best items lie outside A's top 60. If the loss is too large, train a smaller copy of B that imitates its scores, move the parts of B that do not depend on the request into a daily job, or split the candidates over two machines, which shortens the time at twice the number of machines.

Then question the premise. An offline gain is a hope until an experiment confirms it, and slower pages have their own cost. Test A against the A-then-B combination online at equal latency. If the gain is real, compute whether it pays for the machines.

**Exercise 69.22.** Traffic grows by 15%, and the mean latency grows from 40 to 100 ms. The service time is 8 ms. A manager suspects a bug, because "15% more traffic cannot cause 150% more latency". Respond with a calculation.

*Solution.* It can. With $\mu=125$ requests per second, 40 ms means $\mu-\lambda=25$, so $\lambda=100$ and the utilization was already 0.8. After growth, $\lambda=115$ and $\mu-\lambda=10$, so the mean is 100 ms. The free capacity fell from 25 to 10, a factor of 2.5, and that is the factor in the latency. This shows that no bug is needed, not that there is none; check that the service time itself has not changed. The remedy is capacity: two such servers with a shared queue bring the mean to about 10 ms. Set the alarm on the remaining capacity or the queue length, not on average use, which only rose from 80 to 92%.

**Exercise 69.23.** Size a chat service: 2 million requests per day, prompts of 2,000 tokens and answers of 500 on average, a peak of 4 times the average. One accelerator reads 8,000 prompt tokens per second or generates 1,500 tokens per second at the required speed. An answer takes 12 seconds in total. The cache needs 0.3 MB per token. How many accelerators are needed for reading and generating, and how much cache memory at the peak?

*Solution.* The average rate is $2\times10^6/86{,}400\approx23.1$ requests per second, and the peak is 92.6. Reading: $92.6\times2{,}000\approx185{,}000$ tokens per second, or 23.1 accelerators. Generating: $92.6\times500\approx46{,}300$ tokens per second, or 30.9. Together this is 54, and at 70% use 78.

For memory, Little's law gives the number of conversations in progress: $92.6\times12\approx1{,}111$. If each holds up to 2,500 tokens, the cache takes $1{,}111\times2{,}500\times0.3\text{ MB}\approx833$ GB. Spread over 78 accelerators this is about 11 GB each, on top of the weights, which is possible for a model that leaves this much free. If the prompts grew to 20,000 tokens, the cache would grow about eightfold, and memory would decide the size of the fleet instead of computing speed. The estimate therefore tells you which question to ask next: how long are the longest prompts?

**Exercise 69.24.** Your service has a p99 of 180 ms and the target is 100. A colleague proposes to rewrite the model server in a faster language. What do you ask for first, and what would convince you?

*Solution.* Ask for a trace of slow requests, not of average ones: for requests above 150 ms, how long did each step take, including the time spent waiting before each step began? Three patterns lead to three different repairs. If the model step computes for 20 ms in fast and slow requests alike and the slow ones wait in a queue, the problem is load or variation, and more capacity, a better router or smaller batches help. If one of many parallel reads is slow in each slow request, the problem is fan-out, and a deadline or a second copy helps. If the model step itself is slow for long inputs, limit or separate them. A faster language helps only if much of the time on the critical path is spent in that code. By Amdahl's law, to go from 180 to 100 the replaced part must account for at least 80 of the 180 ms, even if the new code took no time at all.

**Exercise 69.25 (design).** A company with 50,000 employees wants an assistant that answers questions from 10 million internal documents. Establish requirements and numbers in five minutes, and say which part of the design deserves the most time.

*Solution.* The goal is that employees find correct answers faster, with a link to the source. An invented answer is worse than "I did not find this", and showing a document to someone without the right to read it is not acceptable at any rate.

*Traffic.* If 40% use it daily with 5 questions, there are 100,000 questions a day. Office hours concentrate them into about 8 hours, so the average during work is $100{,}000/28{,}800\approx3.5$ per second, and perhaps 15 at the busiest moments. This is small.

*Index.* If each document gives 8 passages, there are 80 million vectors. With 768 numbers of 2 bytes, they take $80\times10^6\times1{,}536\approx123$ GB. One large-memory machine holds them, and a second and third provide redundancy. No complicated distribution is needed.

*Generation.* With 4,000 prompt tokens (question and passages) and 300 answer tokens at 15 questions per second, the service reads 60,000 and writes 4,500 tokens per second. That is a handful of accelerators, and the reading side is the larger one.

*Freshness.* Documents change during the day. If 1% change daily, 100,000 documents must be processed again, about one per second. Text can be an hour old. A withdrawn permission cannot: check access rights at question time, against the live permission system, before any passage reaches the model.

The numbers show that scale is not the difficulty. The time should go to access rights, to the quality of retrieval and to the evaluation of answers against sources. A candidate who spends the interview on splitting the index over 100 machines has solved a problem that this company does not have.

**Exercise 69.26.** An interviewer changes one assumption after another in a feed design. For each, say what changes first: (a) the latency limit moves from 200 to 50 ms; (b) users grow 100-fold; (c) the catalogue grows 100-fold; (d) labels arrive after 60 days instead of one; (e) availability must rise from 99.9% to 99.99%.

*Solution.* (a) Work moves out of the request: precomputed candidates, features stored beside the model, a smaller model. (b) Machines without state are multiplied, stores are divided by user, and cost becomes the main topic; the model can stay. (c) Retrieval changes: the index must be divided or compressed, and new items without history become common. (d) Training and evaluation change: early signals replace the final label, and monitoring watches inputs and predictions; serving can stay. (e) 4.3 minutes of outage per month leave no time for a person to react, so recovery must be automatic: several zones, tested fallbacks, gradual releases with automatic return to the previous version. Each change has its own first victim. Naming it quickly shows that you know which number supports which part of the design.

The next block recomputes the small examples of this chapter, so that a wrong digit in the text would stop it.

```python
def g69_check_examples():
    close = lambda a, b, tol: abs(a - b) <= tol
    day = 86400
    # hardware ratio and the full estimate
    assert close(16 / 3350 * 1000, 4.8, 0.03) and close(3350 / 16, 210, 1)
    rate = 6e8 / day
    assert close(rate, 6900, 60) and close(4 * rate, 27_800, 30) and math.ceil(4 * rate / 480) == 58
    assert close(500 * 3072 / 1e6, 1.54, 0.005) and close(4 * rate * 500 * 3072 / 1e9, 42.7, 0.05)
    # uncertainty of a product
    half = math.log(4) / 2 * math.sqrt(2)
    assert close(half, 0.980, 5e-4) and close(math.exp(half), 2.67, 0.005)
    assert close(80 / math.exp(half), 30, 0.1) and close(80 * math.exp(half), 213, 0.5)
    # queues
    for rho, mean, p99 in ((0.5, 2, 9.2), (0.8, 5, 23), (0.9, 10, 46), (0.99, 100, 461)):
        assert close(1 / (1 - rho), mean, 1e-6) and close(math.log(100) / (1 - rho), p99, 0.6)
    assert close(1000 / 67.5, 14.8, 0.02) and close(8 / (1 - 0.46 ** 2), 10.1, 0.06)
    assert close(0.08 * 829 / 0.4, 166, 0.3) and close(0.9 + 0.1 * 91 ** 2, 829, 1e-6)
    assert [round(0.9 ** (2 ** i - 1), 3) for i in range(1, 6)] == [0.9, 0.729, 0.478, 0.206, 0.038]
    assert [round(0.9 ** i, 3) for i in range(1, 6)] == [0.9, 0.81, 0.729, 0.656, 0.59]
    # tails, order statistics, Amdahl
    assert close(1 - 0.99 ** 10, 0.096, 5e-4) and close(1 - 0.99 ** 50, 0.395, 5e-4)
    assert close(11 / 1024, 0.0107, 5e-5) and close(56 / 1024, 0.055, 5e-4) and close(1 - 22 / 1024, 0.979, 5e-4)
    assert close(100 / 82, 1.22, 0.005) and close(100 / 70, 1.43, 0.005)
    # language-model service
    assert close(1e6 * 3000 / day, 34_700, 30) and close(1e6 * 3000 / day * 5 / 10_000, 17, 0.4)
    assert close(0.5 + 299 * 0.02, 6.48, 1e-9) and close(6.3e24 / 4e14 / 3600 / 8192 / 24, 22, 0.4)
    # metrics
    dcg = lambda g: sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(g))
    assert close(dcg([3, 0, 2]), 8.5, 1e-9) and close(dcg([3, 0, 2]) / dcg([3, 2, 0]), 0.956, 5e-4)
    assert close(dcg([0, 2, 1]), 2.393, 5e-4) and close(dcg([0, 2, 1]) / dcg([2, 1, 0]), 0.659, 5e-4)
    assert close((1 + 2 / 3) / 3, 0.556, 5e-4) and close((1 / 2 + 2 / 3) / 2, 0.583, 5e-4)
    # availability and cost
    assert close(0.9 ** 3 + 3 * 0.1 * 0.81, 0.972, 1e-9) and close(200 * 3 * 24 * 365, 5.26e6, 5e3)
    # exercises
    assert close(6e9 / day, 69_444, 1) and close(4 * 6e9 / day, 277_800, 30) and close(800e3 / day, 9.3, 0.05)
    assert close(1e5 * 500 * 3072 / 1e9, 153.6, 1e-6) and math.ceil(153.6 / 12.5) == 13 and math.ceil(1e5 / 3000) == 34
    peak = 4 * 2e6 / day
    read, write = peak * 2000 / 8000, peak * 500 / 1500
    assert close(peak, 92.6, 0.05) and close(read, 23.1, 0.1) and close(write, 30.9, 0.1) and math.ceil((read + write) / 0.7) == 78
    assert close(peak * 12, 1111, 1) and close(peak * 12 * 2500 * 0.3 / 1000, 833, 1)
    assert close(80e6 * 1536 / 1e9, 123, 0.2) and close(1e5 / 28_800, 3.5, 0.05)
    # repaired passages
    assert close(989 / 3.35, 300, 6) and close(0.994 ** 2, 0.988, 1e-4)
    assert close(1 - 0.99 ** 100, 0.634, 1e-3) and close(1 - 0.99 ** (1 / 100), 1e-4, 1e-6)
    assert math.ceil(math.log(0.025) / math.log(0.999)) == 3688 and close(0.999 ** 1000, 0.368, 5e-4)
    assert 10 + 30 + 20 + 15 + 40 + 10 + 25 == 150 and close(15 / (2 * 2000) * 1000, 3.75, 1e-9)
    assert 2 * 80 * 8 * 128 * 2 == 327_680 and close(327_680 * 8000 / 1e9, 2.6, 0.03) and close(180 / 2.62, 69, 0.5)
    assert close(180 / (8 * 2.62), 8.6, 0.05)
    assert close(1e13 / (30 * day) / 1e6, 3.9, 0.05) and close(6.3e24 / 4e14 / 3600 / 8192 / 24, 22, 0.4)
    assert close(720 / 722, 0.99723, 1e-5) and close(720 / 721, 0.99861, 1e-5)
    u = 2 / 722
    for beta, un in ((0, 7.67e-6), (0.01, 3.52e-5), (0.1, 2.83e-4)):
        assert close(beta * u + ((1 - beta) * u) ** 2, un, 0.01 * un)
    assert close(2.83e-4 / 7.67e-6, 37, 0.2) and close(3 / 7.2, 0.42, 0.004)
    assert close(1 / (0.004 + 0.00025), 235, 1) and close(64 / 0.020, 3200, 1e-6)
    return "small examples confirmed"
print(g69_check_examples())
```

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
