# Serving, inference architecture, and deployment

An inference request arrives while a new model is rolling out. One replica is warm, another is still loading weights, and a third is serving requests with the previous version. The load balancer must decide where new requests can go. The service must also decide what to do with requests already in progress.

The design starts with what the caller needs and when. A nightly prediction job can wait for a batch. An interactive request needs a deadline, an admission policy and a compatible fallback. We'll follow those choices from the request queue to the model and through a release.

## Serving modes

**Batch inference** computes predictions for a known set of inputs on a schedule and stores them for lookup: nightly recommendations per user, weekly churn scores, embeddings for every item. It is the cheapest per prediction, because it runs at full utilization with large batches on spare capacity, and the serving path becomes a key–value read. It wastes work on inputs that are never requested, and its predictions are as stale as the last run. **Online (synchronous) inference** computes a prediction when a request arrives and returns it in the response; it can use the current context and must meet the latency budget at peak. **Asynchronous inference** accepts a request, returns immediately, and delivers the result later through a callback, queue or polling; it suits work that takes seconds to minutes (document processing, video analysis, long generation) and decouples the caller from the model's latency. **Streaming or nearline inference** consumes events from a log and updates predictions or features within seconds (fraud risk per account, trending scores), between batch and online. **On-device inference** runs on the user's phone, car, or robot, eliminating network latency and keeping data local, constrained by memory, power and model updates (Chapter 87).

The choice follows from freshness, latency and cost (Chapter 69). A common pattern combines them: batch computation of request-independent parts (item embeddings, candidate pools), streaming updates of fast-changing state, and a light online model that combines them with the request.

## Anatomy of a model server

A request to an online model passes through several stages inside the serving process: request parsing and validation; **feature assembly** (fetching features from the online store and computing request-time features, Chapter 73); **preprocessing** (normalization, tokenization, image decoding), which must be identical to training; **batching**, in which requests wait briefly in a queue to be grouped; **inference** in a runtime (PyTorch, TensorRT, ONNX Runtime, XLA, a specialized engine for language models); **postprocessing** (calibration, thresholding, business rules, formatting); and logging. In many systems the model itself is a minority of the latency; feature fetching and preprocessing dominate. Measuring each stage is the first step of any optimization.

**Batching** is the main lever for accelerator efficiency (Chapter 69). **Static batching** waits for a fixed number of requests; **dynamic batching** dispatches when the batch is full or a timeout expires, whichever comes first; per-request latency includes the wait. Queueing theory explains **queueing collapse**: when arrivals approach the server's capacity, queues and latency grow without bound, so a server that is fine at 70% load can time out every request at 105%. Admission control and load shedding prevent collapse from spreading.

**CPU or GPU.** CPUs serve small models (trees, linear models, small MLPs) with low latency, no batching delay, simple operations, and cheap horizontal scaling. Accelerators serve large neural networks efficiently only with batches and well-shaped tensors. **Hybrid** serving runs preprocessing, feature assembly and embedding lookups on CPUs and dense computation on accelerators. Heterogeneous fleets (several accelerator generations) need routing that accounts for different throughput per replica.

**Compilation and runtime optimizations** reduce latency without changing the model's function: graph compilers (TensorRT, XLA, `torch.compile`) fuse operations and choose efficient kernels; **CUDA graphs** capture a sequence of kernel launches and replay it, eliminating launch overhead, which matters for small batches; **shape bucketing** pads inputs to a few fixed shapes so that compiled graphs can be reused, trading padding waste for avoiding recompilation of dynamic shapes. Python overhead, serialization (JSON encoding of large feature vectors), and garbage collection pauses are frequent hidden costs in model servers.

**Quantization** reduces numerical precision (Chapter 45). **Weight-only quantization** stores weights in 8 or 4 bits and dequantizes them during computation, which mainly helps memory-bound workloads (small-batch decoding) by reducing bytes moved. **Weight-and-activation quantization** computes in low precision (INT8, FP8) and speeds up compute-bound workloads on hardware that supports it. **Post-training quantization** calibrates scales on sample data; **quantization-aware training** simulates quantization during training for better accuracy at low bit widths. **Per-channel** scales preserve accuracy better than per-tensor scales. Quantization is not automatically faster: if the hardware lacks fast low-precision kernels for the operation, or the workload is bound by something else, dequantization overhead can make it slower. It must be benchmarked and its quality impact measured on the target distribution, including rare slices.

## Scaling

**Replication** is the basic scaling mechanism for stateless model servers: identical replicas behind a load balancer. Capacity planning follows Chapter 69:

```math
N_{\text{replicas}}=\left\lceil\frac{\text{QPS}_{\text{peak}}}{\text{QPS}_{\text{replica}}\times U_{\text{target}}}\right\rceil+N_{\text{failure}},
```

where $`\text{QPS}_{\text{replica}}`$ is measured at the latency target and $N_{\text{failure}}$ covers the loss of a fault domain (a zone, a rack) and deployments in progress (**N+1** or more).

**Load balancing** for model servers should use load information rather than round robin, because request costs vary (a request with 1,000 candidates costs ten times one with 100). Least-outstanding-requests and power-of-two-choices routing (Chapter 69) work well. **Sticky routing** sends a user's requests to the same replica, which enables per-replica caching of user state or, for language models, reuse of the cached prefix of a conversation (Chapter 89), at the cost of load imbalance.

**Autoscaling** adjusts replicas to traffic. **Reactive** scaling responds to measured load: CPU utilization (misleading for accelerator workloads), accelerator utilization, queue depth, or latency. Queue depth and latency are the most direct signals of overload. **Predictive** scaling provisions ahead of forecast traffic (daily cycles, scheduled events), which matters when replicas take minutes to start: loading a large model's weights from storage, initializing the runtime, compiling, and **warming up** (running representative requests so that caches, compiled graphs and memory pools are ready before taking traffic). A replica that takes five minutes to become ready cannot absorb a spike that arrives in one. Scaling policies need **hysteresis** and cooldowns to avoid **oscillation** (adding replicas, load dropping, removing them, load rising again). **Scale-up** (larger machines) helps when a model needs more memory per replica; **scale-out** (more replicas) helps throughput. **Cost-aware** scaling uses cheaper capacity (preemptible instances, off-peak batch jobs) for elastic, interruptible work.

**How much headroom an autoscaler needs.** Reactive scaling sizes capacity for the load it measured, and the capacity arrives a provisioning delay $D$ later. If the scaler targets utilization $u$, the capacity in place at time $t$ was sized for $\lambda(t-D)/u$, so the utilization actually reached is

```math
\rho(t)=u\thinspace\frac{\lambda(t)}{\lambda(t-D)}\approx u\Big(1+\frac{rD}{\lambda(t-D)}\Big)
```

during a ramp of slope $r$. Overload ($\rho>1$) is avoided only if $u< \lambda/(\lambda+rD)$: the target utilization must leave headroom equal to the load growth over one provisioning delay. This turns the folklore into a calculation. A service whose traffic can grow 40% within a provisioning delay cannot run a reactive scaler above about 70% target utilization; shortening the delay (pre-warmed replicas, smaller artifacts, faster model loading) buys utilization directly, and predictive scaling replaces $\lambda(t-D)$ by a forecast of $\lambda(t)$, leaving only the forecast error to be covered by headroom. Hysteresis and cooldowns keep the controller from oscillating when its measurements are noisy, at the price of reacting later, which the same formula charges as a longer effective delay.

The laboratory ramps traffic from 1,000 to 3,400 requests per second at 40 requests per second per minute against replicas of 100 requests per second. A target of 0.6 with a five-minute delay peaks at a utilization of 0.71 (predicted 0.72); 0.8 with five minutes peaks at 0.95 (0.96). A target of 0.8 with a ten-minute delay peaks at 1.11 (1.12) and is overloaded for 14 minutes, and 0.9 with five minutes peaks at 1.07 (1.08), overloaded for 8 minutes.

```python
import numpy as np, math
# Autoscaling with a provisioning delay. Traffic ramps linearly; every minute the scaler sets the replica count
# for the current load at target utilization u, but new replicas serve only D minutes later.
# Utilization at time t is about u * lambda(t) / lambda(t - D) = u (1 + r D / lambda(t - D)) during a ramp of slope r.
cap = 100.0                                                      # requests/s per replica
minutes = np.arange(0, 120)
lam = np.where(minutes < 30, 1000.0, np.minimum(1000.0 + 40.0 * (minutes - 30), 3400.0))   # ramp of 40 req/s per minute
for u, D in [(0.6, 5), (0.8, 5), (0.8, 10), (0.9, 5)]:
    want = np.ceil(lam / (cap * u))
    have = np.concatenate([np.full(D, want[0]), want[:-D]])     # decisions take D minutes to take effect
    util = lam / (have * cap)
    pred = (u * lam[D:] / lam[:-D]).max()
    print(f"target u={u:.1f}, delay {D:2d} min: peak utilization {util.max():.2f} (predicted {pred:.2f}), "
          f"minutes above 100% {int((util > 1).sum())}")
```

**Sharding for inference.** A model too large for one device is split with **tensor parallelism** (each layer split across devices, communication inside every layer, kept within a server) or **pipeline parallelism** (layers across devices; adds per-request latency proportional to the number of stages, but little communication). A multi-device replica fails if any of its devices fails, so larger replicas have lower availability, and capacity planning must account for losing whole replicas. Given enough memory, more replicas with less model parallelism usually give more throughput, while larger tensor-parallel degrees reduce per-request latency; the choice depends on the latency target (Chapter 89).

## Caching

Caching avoids recomputation (Chapter 70). **Prediction caching** stores model outputs keyed by the input (or a canonical form of it): repeated search queries, popular items' scores for anonymous users, exact repeated prompts. It is effective when inputs repeat and outputs do not depend on fast-changing state; it must include the model version in the key, and a time to live bounded by how fast the inputs' meaning changes. **Feature caching** stores inputs (item features, user profiles) and is useful even when predictions cannot be cached. **Embedding caching** stores precomputed vectors, which is a form of serving compression: an expensive encoder runs once per item offline instead of once per request. **Request coalescing** merges concurrent identical requests into one computation, protecting against bursts on hot keys. Cache hit rate depends on the popularity distribution; personalization reduces hit rates, because each user's input is different.

## Resilience

The patterns of Chapter 70 apply with some specifics. **Deadlines** should propagate end to end: a ranking service with 20 ms remaining should not call a feature store with a 50 ms timeout; independent timeouts at each layer waste work on requests that the caller has already abandoned. **Retries** of failed inference calls must be bounded, because retry storms multiply load on an overloaded model fleet exactly when it is least able to absorb it. **Hedged requests** reduce tail latency for idempotent calls at the cost of extra load. **Circuit breakers** stop calling a failing model and switch to a fallback. **Bulkheads** separate resources for different callers or priority classes so that a flood of batch traffic cannot starve interactive requests.

**Graceful degradation** defines a ladder of fallbacks (Chapter 69): the full model with all features; the model with default values for missing optional features; a smaller or older model; cached or precomputed results; a popularity or rule-based default. **Load shedding** under overload rejects low-priority requests early (with priority set by request class, user tier, or the value of the request) to keep latency acceptable for the rest. Each rung should be tested regularly, because untested fallbacks fail when needed. The fraction of traffic served by each rung is an important service-level indicator, since a system can be "available" while serving mostly fallbacks.

**Health checks** distinguish **liveness** (the process is running; restart it if not) from **readiness** (it can serve: model loaded, warm, dependencies reachable; route traffic only if so). Readiness for model servers includes having loaded the right model version. **Fault domains** (zones, racks, power domains) bound correlated failures, and replicas are spread across them. **Regional serving** places replicas near users for latency and within jurisdictions for **data residency**; each region needs the model artifacts, features and indexes it uses, and capacity to absorb a failed region's traffic if failover is required.

## Releasing models

A model release is a software release with additional risks: the new model may be correct as code and wrong as a predictor. The release process (Figure 76.1) is built to catch both kinds of failure progressively, with each stage exposing more traffic only after the previous one passes.

![Figure 76.1. Progressive release of a model bundle. Offline gates qualify the artifact; shadow traffic tests mechanics and prediction differences without user impact; a canary exposes a small fraction of users with automated comparison; the experiment measures product impact; ramp-up and rollback are configuration changes, not deployments.](../diagrams/sd-release-pipeline.pdf)

**The registry and the release unit.** The model registry stores artifacts with their lineage, evaluation results and approvals (Chapter 75). The unit that is released is a **compatible bundle**: model weights, preprocessing and tokenizer versions, feature definitions and their versions, embedding indexes built by the matching encoder, calibration maps, thresholds and policy configuration (Chapter 68). Deploying a model without its matching tokenizer, or a query encoder without its index, produces silent failures. Bundles are immutable and identified by version; the serving system loads a bundle and reports which bundle answered each request.

**Artifact distribution** is a real cost for large models: rolling out 400 GB of weights to a thousand replicas moves 400 TB, which takes time even on fast networks, so artifacts are distributed through hierarchical or peer-to-peer replication, pre-staged on hosts before the switch, and loaded from local storage.

**Shadow deployment** sends a copy of production traffic to the new model, whose outputs are logged but not used. It validates mechanics (the model loads, latency and memory are within budget, no errors) and measures how its predictions differ from the production model's, which identifies slices where behaviour changes. Shadowing cannot measure the effect on users, because users never see the shadow's outputs; it validates mechanics, not causal product impact.

**Canary deployment** routes a small fraction of real traffic (1–5%) to the new version and compares its system and model metrics with the baseline: error rate, latency, fallback rate, prediction distribution, and early business metrics. **Automated canary analysis** compares canary and baseline (ideally a baseline group of the same size started at the same time, to avoid comparing new processes with warmed old ones) with statistical tests and halts the rollout if a metric degrades significantly. Rare regressions need enough traffic to detect: detecting an increase in error rate from 0.1% to 0.2% at a one-sided 5% level with 80% power requires about 18,500 requests per group, as the laboratory computes, which a large service collects in seconds and a small one in minutes to hours.

### Canary statistics and the exposure of a bad release

**Watching a canary continuously requires a sequential test.** A canary is watched continuously, and a fixed-sample test applied repeatedly as data accumulate does not keep its error rate: every look is another chance for noise to cross the threshold. Checking a one-sided 5% test every 1,000 requests up to 40,000, with no regression at all, raises a false alarm in 29.2% of canaries in the laboratory below. Wald's **sequential probability ratio test** is designed for continuous monitoring. For a Bernoulli error indicator with baseline rate $p_0$ and a regression of interest $p_1$, it accumulates the log-likelihood ratio

```math
\Lambda_n=\sum_{i=1}^n\Big[x_i\ln\frac{p_1}{p_0}+(1-x_i)\ln\frac{1-p_1}{1-p_0}\Big]
```

and stops, declaring a regression, when $\Lambda_n\ge\ln\frac{1-\beta}{\alpha}$, or declares the release fine when $\Lambda_n\le\ln\frac{\beta}{1-\alpha}$. Wald's inequalities bound the false-alarm rate by about $\alpha$ and the miss rate by about $\beta$, whatever the stopping time, and the expected sample size is smaller than the fixed-horizon test's under both hypotheses. When the baseline rate is itself estimated from a control group of the same size, the test is applied to the comparison of the two groups, and always-valid p-values (Johari et al., 2015; Chapter 96) generalize the idea to arbitrary effect sizes and allow monitoring without a pre-specified $p_1$.

For a baseline error rate of 0.1% and a regression to 0.2%, a fixed-horizon test against the known baseline needs 8,027 requests for a one-sided 5% level and 80% power. The SPRT raises a false alarm in 3.7% of canaries with no regression and decides after 4,424 requests on average, and it detects 81.2% of bad releases after 5,401 requests on average.

**What a canary actually limits.** It is tempting to think that a smaller canary exposes fewer users to a bad release, and it does, but not for the statistical reason. Detecting a regression of a given size needs a roughly fixed number $n$ of requests on the new version, whatever fraction $f$ of traffic it receives; the fraction only sets how long it takes, $n/(f\lambda)$. What $f$ limits is the exposure that accrues **after** the evidence is in, during the monitoring delay $L$ (aggregation windows, alert evaluation, a human looking) and the rollback time $R$:

```math
\text{bad-version requests}\approx n+f\thinspace\lambda\thinspace(L+R),\qquad\text{time to rollback}\approx\frac{n}{f\lambda}+L+R .
```

At 10,000 requests per minute with ten minutes of monitoring delay and five of rollback, the laboratory finds that deploying to everyone exposes 155,401 requests and rolls back after 15.5 minutes; a 25% canary exposes 42,901 in 17.2 minutes; 5% exposes 12,901 in 25.8 minutes; and 1% exposes 6,901 in 69.0 minutes. Once $f\lambda(L+R)$ is small compared with $n$, a smaller canary only slows the release. The same formula shows what else reduces harm: faster detection ($L$), faster rollback ($R$), and tests that need fewer samples. It also shows what a canary cannot do: a regression too small for $n$ requests to detect, or one that appears only at full load or in a rare segment, passes the canary and is exposed to everyone, which is why staged rollouts continue to monitor at each step and why region-by-region ramps bound the blast radius of what canaries miss.

```python
# Canary analysis for an error rate. Baseline 0.1%; a bad release has 0.2%. The canary receives 1,000
# requests per minute. (1) Peeking at a fixed-horizon test every 1,000 requests inflates false alarms.
# (2) Wald's sequential probability ratio test keeps them near alpha and stops early under a real regression.
cn_rng = np.random.default_rng(7602)
p0, p1, alpha, beta = 0.001, 0.002, 0.05, 0.2
n_fixed = int(math.ceil(((1.6449 * math.sqrt(p0 * (1 - p0)) + 0.8416 * math.sqrt(p1 * (1 - p1))) / (p1 - p0)) ** 2))
def cn_peek(p, looks=40, step=1000):
    errs = np.cumsum(cn_rng.random(looks * step) < p)[step - 1::step]
    n = np.arange(1, looks + 1) * step
    z = (errs / n - p0) / np.sqrt(p0 * (1 - p0) / n)
    return (z > 1.6449).any()
a_hi, a_lo = math.log((1 - beta) / alpha), math.log(beta / (1 - alpha))
inc1, inc0 = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))
def cn_sprt(p, max_n=50_000):
    x = cn_rng.random(max_n) < p
    llr = np.cumsum(np.where(x, inc1, inc0))
    hit = np.flatnonzero((llr >= a_hi) | (llr <= a_lo))
    if hit.size == 0: return None, max_n
    return bool(llr[hit[0]] >= a_hi), hit[0] + 1
print(f"fixed-horizon sample size per arm (one-sided 5%, power 80%): {n_fixed:,} requests")
print(f"peeking every 1,000 requests up to 40,000 with no regression: false alarm rate "
      f"{np.mean([cn_peek(p0) for _ in range(2000)]):.3f} (nominal {alpha})")
for name, p in [("no regression", p0), ("bad release", p1)]:
    res = [cn_sprt(p) for _ in range(1500)]
    alarm = np.mean([r[0] is True for r in res]); n_used = np.mean([r[1] for r in res])
    undecided = np.mean([r[0] is None for r in res])
    print(f"SPRT, {name:13s}: alarm rate {alarm:.3f}, mean requests to a decision {n_used:,.0f}, undecided after 50,000 {undecided:.3f}")
# Exposure of a bad release by canary fraction f: the canary needs about n requests to detect it (mean SPRT
# sample under the regression), and after detection f * lam * (L + R) more requests reach the bad version,
# where L is the monitoring delay and R the rollback time.
n_detect = np.mean([r[1] for r in res])                 # from the 'bad release' runs above
lam, L, R = 10_000, 10, 5                                # requests per minute; minutes
for f in [1.0, 0.25, 0.05, 0.01]:
    exposed = n_detect + f * lam * (L + R)
    print(f"canary fraction {f:4.2f}: requests served by the bad version {exposed:9,.0f}, "
          f"minutes from launch to rollback {n_detect / (f * lam) + L + R:6.1f}")
```

**Blue–green deployment** keeps two complete environments, switches traffic from the old (blue) to the new (green) at once, and switches back if problems appear; it gives instant rollback at the cost of double capacity during the switch. **Rolling deployment** replaces replicas gradually, which needs no extra capacity but mixes versions during the rollout, so requests from the same user may hit different versions; for models whose outputs must be consistent within a session, routing must be version-aware.

**Online experiments** (A/B tests) measure the effect on product metrics with randomized assignment, sufficient duration, and guardrails (Chapter 96). For ranking, **interleaving** (merging the rankings of two models into one list and attributing clicks to the model that contributed each item) detects preference differences with far fewer users than A/B tests, though it measures preference rather than business outcomes.

**Rollback** must be fast and practised. If the previous bundle is still loaded or quickly loadable and traffic routing is configuration, rollback takes seconds. Rollback is harder when the new model wrote state that the old one cannot read (new feature formats, new embedding spaces in caches), which is why releases keep backward compatibility and why caches are keyed by version. **Regional rollouts** release to one region at a time, which limits the blast radius of a bad release and provides a natural comparison.

**Rollback-safe changes to state: expand, migrate, contract.** A release is reversible only if the previous version can still read everything the new version wrote. The standard protocol enforces this as an invariant across three releases. **Expand**: add the new field, table, feature version or embedding namespace alongside the old one, and make readers tolerate both; writers keep writing the old form. **Migrate**: switch writers to write both forms (or the new form with a translation), backfill historical state, and move readers to the new form behind a flag; at every point both versions of the code can run against the stored state. **Contract**: only after the old version can no longer be rolled back to (its bundle retired, its caches expired), stop writing and then delete the old form. Each step is independently reversible, and the step that destroys information comes last. For model systems the "state" includes feature definitions, embedding indexes, cache entries keyed by model version, online-learned parameters, and the decision logs that the next training run will read, so a model release that changes any of them follows the same sequence.

### Roll back without mixing model, features and cache

Consider a ranker release that replaces weights W1 with W2 and changes the feature transformation from F1 to F2. Both transformations produce vectors of length 32. A shape check therefore cannot catch an accidental combination of W1 and F2. The release also caches feature vectors. A cache keyed only by user ID can return an F2 vector to a W1 request immediately after rollback.

Publish a bundle containing the weights, feature version and cache namespace. A request reads the active bundle once and keeps using it until completion. A rollback changes the bundle for newly admitted requests. A request already admitted under W2 either finishes with W2 and F2 or is explicitly cancelled under the service's policy. Keep the old bundle warm until you have tested rollback under load. Otherwise a working pointer flip can still cause timeouts while replicas reload the old weights.

```python
bundles = {"old": ("W1", "F1"), "new": ("W2", "F2")}
vectors = {("F1", "shopper"): (1, 2), ("F2", "shopper"): (2, 1)}

def ranker_inputs(frozen_bundle, shopper):
    weights, feature_version = bundles[frozen_bundle]
    return weights, vectors[(feature_version, shopper)]

active = "new"
in_flight = active
active = "old"  # Rollback changes the next admission.
assert ranker_inputs(in_flight, "shopper") == ("W2", (2, 1))
assert ranker_inputs(active, "shopper") == ("W1", (1, 2))
```

In production, the namespace also needs any context required for a safe cache hit, including tenant and applicable feature freshness. Log bundle IDs with the request so you can explain a mixed-version result if one occurs.

## Multi-model and multi-tenant serving

Large organizations serve hundreds or thousands of models. Dedicating replicas to each wastes resources when most models receive little traffic. **Multi-model servers** load several models per replica and route by model identifier, with a **model cache** that loads and evicts models by demand; the first request after eviction pays the load time, so frequently used models are pinned. **Multi-tenancy** across teams or customers requires isolation: per-tenant quotas, separate queues, and assurance that one tenant's inputs, outputs and cached results never reach another, which matters especially for caches keyed by content (Chapter 88). Isolation trades against utilization: dedicated hardware is safest and least efficient.

**Fair queueing between tenants.** Isolation on shared replicas is a scheduling property. With a single first-in-first-out queue, a tenant that floods the server fills the queue, and every other tenant's requests wait behind its backlog: latency is shared even when capacity is reserved on paper. **Fair queueing** keeps a queue per tenant and serves them in turn. Deficit round robin (Shreedhar and Varghese, 1996) gives each tenant a quantum of work per round, carries unused quantum forward as a deficit, and serves a request when the tenant's deficit covers its cost; it approximates weighted max-min fairness with constant work per request, and its bound is what makes it useful: a tenant whose arrival rate is below its fair share sees a delay bounded by roughly one round of the other tenants' quanta, independent of how much the others send. Weights express tiers, and costs measured in tokens or accelerator time rather than requests make the fairness meaningful for language models, where requests differ by orders of magnitude in cost (Chapter 89 develops token-based fairness counters). The laboratory runs a server of 100 requests per second shared by tenant A at 30 requests per second and tenant B flooding at 200. Under FIFO, tenant A's p99 latency is 5,010 ms and it completes only 13.2 requests per second, with 943 dropped; under deficit round robin its p99 is 116 ms and it completes 29.9 requests per second with none dropped, while B receives the remaining 70.1.

```python
from collections import deque
# Two tenants share a model server that completes 100 requests per second (10 ms each). Tenant A sends
# 30 requests/s; tenant B floods at 200 requests/s. FIFO lets B's backlog delay A; deficit round robin
# (per-tenant queues served in turn, quantum of one request) gives each backlogged tenant half the capacity.
fq_rng = np.random.default_rng(7603)
T = 60.0
arr = sorted([(t, 'A') for t in np.cumsum(fq_rng.exponential(1 / 30, 3000)) if t < T] +
             [(t, 'B') for t in np.cumsum(fq_rng.exponential(1 / 200, 20000)) if t < T])
def fq_run(policy, service=0.01, max_queue=500):
    queues = {'A': deque(), 'B': deque()}; fifo = deque(); lat = {'A': [], 'B': []}; dropped = {'A': 0, 'B': 0}
    t, i, turn = 0.0, 0, 0
    while t < T:
        while i < len(arr) and arr[i][0] <= t:                    # admit arrivals up to now
            at, who = arr[i]; i += 1
            q = fifo if policy == 'fifo' else queues[who]
            if len(q) < max_queue: q.append((at, who))
            else: dropped[who] += 1
        if policy == 'fifo':
            job = fifo.popleft() if fifo else None
        else:
            order = ['A', 'B'] if turn == 0 else ['B', 'A']; job = None
            for who in order:
                if queues[who]: job = queues[who].popleft(); turn = 1 - turn; break
        if job is None:
            t = arr[i][0] if i < len(arr) else T; continue
        t += service; lat[job[1]].append(t - job[0])
    return {k: (np.percentile(v, 99) * 1000, len(v) / T, dropped[k]) for k, v in lat.items()}
for policy in ['fifo', 'drr']:
    r = fq_run(policy)
    print(f"{policy:4s}: tenant A p99 {r['A'][0]:7.1f} ms, throughput {r['A'][1]:5.1f}/s, dropped {r['A'][2]:5d} | "
          f"tenant B p99 {r['B'][0]:7.1f} ms, throughput {r['B'][1]:5.1f}/s, dropped {r['B'][2]:5d}")
```

**Adapter serving** handles many fine-tuned variants of one large base model. With low-rank adapters (LoRA), each variant adds a small matrix pair; the base weights are shared, and requests for different adapters can be batched together, with the adapter computations performed per request (as in systems such as S-LoRA and Punica). This turns thousands of fine-tuned models into one deployment, at the cost of more complex kernels and scheduling. **Version explosion**, many slightly different models in production, multiplies testing, monitoring and capacity costs; dominated versions should be retired deliberately.

## Cascades and routing at serving time

Not every request needs the most expensive model. **Cascades** apply a cheap model first and escalate to an expensive one only when needed. **Confidence routing** escalates when the cheap model's prediction is uncertain (its probability is near the decision threshold, or an ensemble disagrees). **Early exit** lets inputs leave a deep network at an intermediate layer when an auxiliary classifier there is confident. **Small-versus-large routing** for language models sends easy prompts to a small model and hard ones to a large one, using a learned router that predicts the large model's advantage per request (Chapter 89). **Human escalation** routes the most uncertain or highest-stakes cases to reviewers (Chapter 74). The savings depend on the fraction of traffic the cheap path handles at acceptable quality, and the router's errors must be measured: a router that sends hard requests to the small model saves money and loses quality where it matters most.

## Validation and consistency

**Input validation** rejects or flags requests with missing required fields, out-of-range values, or unexpected types, rather than letting the model produce confident nonsense. **Output validation** checks predictions for sanity: probabilities within range, scores without NaNs, generated text that parses as the required format. **Preprocessing consistency** between training and serving is a top source of silent errors (Chapter 73): image resizing with different interpolation, text normalization with different Unicode handling, tokenizers of different versions. Tokenizer and preprocessing versions belong in the release bundle and are checked at load time.

**Deterministic versus stochastic inference.** Most predictive models are deterministic given inputs, up to floating-point non-determinism from batching (results can differ slightly depending on which requests share a batch, because kernels choose different reduction orders for different shapes). Generative models sample: temperature, top-$`k`$ and nucleus (top-$`p`$) sampling control randomness; beam search finds high-probability sequences for tasks such as translation; **constrained decoding** restricts tokens to those consistent with a grammar or schema, which guarantees well-formed structured outputs at some cost in latency (Chapter 33). Reproducibility for audits requires logging seeds and sampling parameters.

## Observability

Serving observability has system and model layers (Chapter 77). The system layer covers latency percentiles per stage, throughput, errors, queue depths, saturation of each resource, and fallback rates, with **distributed traces** that show where a slow request spent its time. The model layer covers distributions of inputs and predictions, compared with training and with recent history, and, when labels arrive, quality. **Inference logging** records requests, features, predictions and versions; at high volume, logs are **sampled**, but sampling must preserve rare events of interest (log all high-risk fraud decisions, a random sample of the rest, with known sampling rates so that estimates can be reweighted). **Cost attribution** per model, tenant and request class makes cost visible to the teams that create it.

## Performance testing

Serving performance must be measured under realistic conditions. **Benchmarks** should use the production distribution of request sizes (number of candidates, sequence lengths, prompt and output lengths), because averages hide the expensive tail. The **performance envelope** is the curve of latency percentiles against throughput; the operating point is chosen below the knee where latency begins to rise sharply. **Load tests** drive the system at and above expected peak; **saturation tests** find the breaking point and verify that the system degrades gracefully (sheds load, does not collapse); **soak tests** run for hours to find memory leaks and fragmentation. **Chaos tests** kill replicas, slow dependencies, and partition networks in a controlled way to verify fallbacks and failover. "Maximum theoretical QPS" from FLOPs and peak bandwidth is not a capacity number; measured throughput at the latency target is.

## Domain shapes

**Recommendation and search serving** is a scatter–gather over retrieval sources and index shards, followed by feature assembly and ranking of hundreds of candidates per request. Its specific trade-offs are the number of candidates (more improves recall and costs ranking compute and feature fetches), the fan-out to shards (tail latency, Chapter 69), batching of candidate scoring within a request, and locality of candidate features. Ranking all candidates of a request in one batched forward pass is natural; scoring them by separate calls is a common performance mistake.

**Real-time fraud inference** sits in the payment path with a budget of tens of milliseconds and must never block a payment indefinitely: if the model times out, a deterministic fallback policy decides (approve below an amount, challenge above). Its features include streaming velocity counters, which must be read with strict deadlines, and its decisions must be logged with full context for later labels and audits (Chapter 81).

**Robotics inference** distinguishes **hard real-time** loops (motor control at hundreds of hertz, where a missed deadline is a failure and computation must have bounded worst-case latency) from **soft real-time** perception and planning (tens of hertz, where occasional delays are tolerated). Learned policies run onboard for latency and connectivity reasons, with safety controllers that can override them; cloud models may provide slower, higher-level reasoning (Chapter 94).

**Language-model serving** differs from all of these. A request's cost depends on its prompt and output lengths; generation is sequential, one token at a time; and each in-flight sequence holds a key–value cache whose memory, $2Ln_{kv}d_hb$ bytes per token (Chapter 69), limits concurrency. Prefill (processing the prompt) is compute-bound, decode (generating tokens) is memory-bandwidth-bound, and they interfere when batched together. Serving engines use **continuous batching** (sequences join and leave the running batch at every step), **paged KV memory** (allocating the cache in fixed-size blocks to avoid fragmentation), **prefix caching** (reusing the cache of shared prompt prefixes), **speculative decoding**, and sometimes **disaggregation** of prefill and decode onto separate pools. Capacity is planned in tokens per second and KV memory, and the metrics are time to first token, time per output token, and cost per million tokens. Chapter 89 designs such a platform.

### Research on deployment and autoscaling

Two lines of 2024–2026 work extend this chapter. Autoscaling for language-model serving has moved from request counts and accelerator utilization, which lag the load, to leading indicators measured in tokens: TokenScale (Lai et al., 2025) scales disaggregated prefill and decode pools on a metric it calls token velocity, the rate of work across prefill, network and decode, and lets decode accelerators run prefill during bursts so that capacity is available before new replicas finish starting; it reports raising the attainment of latency objectives from 50–88% to 80–96% on production traces (from the paper's abstract). This is the headroom argument above with a shorter effective delay. On release safety, always-valid sequential inference (Johari et al., 2015) lets experiments and canaries be monitored continuously without inflating false alarms. Both rest on the two calculations of this chapter: headroom equal to the load growth over the provisioning delay, and exposure set by the detection sample plus the monitoring and rollback delays.

## A worked interview answer: a product-ranking service

The prompt is "Design the serving system for a product-ranking model at 100,000 requests per second with a p99 of 100 ms." A strong answer first allocates the budget: about 25 ms for parallel retrieval from several sources, 15 ms for feature assembly, 30 ms for scoring 500 candidates, 10 ms for re-ranking and business rules, and the rest for network and serialization. It then sizes the scorer: if one accelerator replica scores a batch of 500 candidates in 10 ms and processes requests in parallel streams, measured throughput might be 400 requests per second per replica at the p99 target; at 60% target utilization and 100,000 requests per second, about 420 replicas are needed, plus one zone's worth for failure tolerance across three zones (about 630 in total, since each zone must carry half the load if one fails). It describes the feature path (co-located per-entity rows, batched multi-gets, in-process caches for hot items, defaults for misses), the fallbacks (light ranker if the heavy one is unavailable; cached popular results if ranking fails), autoscaling on queue depth with predictive scaling for daily peaks and warm-up before taking traffic, and the release process (bundle with feature definitions, shadow comparison, 2% canary with automated analysis, A/B test, regional ramp, one-step rollback). It ends with observability: per-stage latency, fallback rates, prediction distributions, and cost per thousand requests.

Interviewers often probe with tempting shortcuts, each of which has a precise answer. "Just add more replicas" fails if the bottleneck is a shared dependency, such as the feature store or an index shard. "Batch more" raises throughput but adds queueing delay and may break the latency target. "Quantize it" helps only if the workload is bound by what quantization reduces and the hardware has fast kernels, and it must be validated for quality. "Cache it" fails for personalized, fresh outputs and must be versioned. "Use GPUs" may be slower and costlier for small tree models. "Average latency is 30 ms" says nothing about the p99. The right order of optimization is to measure the stage breakdown, fix the dominant stage, remove unnecessary work (fewer candidates, cheaper features, precomputation), then improve efficiency (batching, compilation, quantization), and only then add hardware.

## Implementation laboratory

The laboratory simulates reactive and predictive autoscaling with slow model loading, computes the traffic needed for a canary to detect an error-rate regression, and measures padding waste under shape bucketing.

```python
import numpy as np
from scipy.stats import norm
rng = np.random.default_rng(8)

# 1. Autoscaling with a 5-minute replica start time: reactive vs predictive.
minutes = np.arange(24 * 60)
traffic = 20_000 + 15_000 * np.sin((minutes / 1440) * 2 * np.pi - np.pi / 2) ** 2   # daily cycle, req/s
traffic = traffic + np.where((minutes > 720) & (minutes < 760), 25_000, 0)          # a sudden 40-minute event spike
traffic = traffic * rng.normal(1, 0.03, len(minutes))
per_replica, target_util, startup = 400.0, 0.6, 5

def run(policy):
    ready = np.zeros(len(minutes)); pending = []   # (ready_time, count)
    replicas = int(traffic[0] / (per_replica * target_util)) + 1
    overload_minutes, replica_minutes = 0, 0
    for t in minutes:
        replicas += sum(c for rt, c in pending if rt == t); pending = [(rt, c) for rt, c in pending if rt > t]
        load = traffic[t] / (replicas * per_replica)
        overload_minutes += load > 0.9
        replica_minutes += replicas
        if policy == "reactive":
            desired = int(np.ceil(traffic[t] / (per_replica * target_util)))
        else:   # predictive: provision for the forecast load startup minutes ahead (forecast knows the daily cycle and the scheduled event)
            future = min(t + startup, len(minutes) - 1)
            desired = int(np.ceil(1.05 * traffic[future] / (per_replica * target_util)))
        in_flight = sum(c for _, c in pending)
        if desired > replicas + in_flight:
            pending.append((t + startup, desired - replicas - in_flight))
        elif desired < replicas - 5:
            replicas -= min(replicas - desired, 3)     # scale down slowly (hysteresis)
    return overload_minutes, replica_minutes / len(minutes)

for policy in ["reactive", "predictive"]:
    over, mean_replicas = run(policy)
    print(f"{policy:10s}: minutes above 90% load {over:4d}, mean replicas {mean_replicas:6.1f}")
```

```python
# 2. Canary sizing: requests per group to detect an error-rate increase p0 -> p1
# with a one-sided test at level alpha and power 1 - beta.
def n_per_group(p0, p1, alpha=0.05, power=0.8):
    za, zb = norm.ppf(1 - alpha), norm.ppf(power)
    pbar = (p0 + p1) / 2
    num = (za * np.sqrt(2 * pbar * (1 - pbar)) + zb * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2
    return int(np.ceil(num / (p1 - p0) ** 2))

for p0, p1 in [(0.001, 0.002), (0.001, 0.0015), (0.01, 0.012), (0.05, 0.055)]:
    n = n_per_group(p0, p1)
    print(f"error rate {p0:.4f} -> {p1:.4f}: {n:8d} requests per group "
          f"({n / (0.02 * 100_000):6.0f} s at 2% of 100k req/s, {n / (0.02 * 5_000) / 60:5.1f} min at 2% of 5k req/s)")

# Check by simulation for the first case.
n = n_per_group(0.001, 0.002); hits = 0
for _ in range(2000):
    a, b = rng.binomial(n, 0.001), rng.binomial(n, 0.002)
    p = (a + b) / (2 * n); se = np.sqrt(2 * p * (1 - p) / n)
    hits += (b - a) / n / se > norm.ppf(0.95)
print(f"simulated power: {hits / 2000:.2f}")
```

```python
# 3. Shape bucketing: padding waste for sequence lengths under different bucket sets.
lengths = np.clip(rng.lognormal(5, 0.8, 100_000).astype(int), 1, 4096)
for buckets in [[4096], [512, 1024, 2048, 4096], [64, 128, 256, 512, 1024, 2048, 4096],
                list(range(64, 4097, 64))]:
    padded = np.array(buckets)[np.searchsorted(buckets, lengths)]
    print(f"{len(buckets):3d} buckets: padding waste {1 - lengths.sum() / padded.sum():.3f}")
```

The autoscaling simulation shows that reactive scaling with a five-minute start time absorbs the gradual daily cycle (the 60% utilization target is the headroom) but leaves the fleet above 90% load for the first five minutes of the sudden event spike, until the replicas it requested become ready, while predictive scaling that provisions for the load five minutes ahead avoids any overload at the cost of about 5% more replicas on average. The canary calculation shows why rare regressions are hard to catch: detecting an error rate doubling from 0.1% to 0.2% needs about 18,500 requests per group, which a 2% canary of a 100,000 request-per-second service collects in nine seconds and of a 5,000 request-per-second service in three minutes; a 50% increase needs more than three times as many, and the simulated power (0.81) confirms the formula. Bucketing shows the trade between the number of compiled shapes and padding waste: a single 4,096 bucket wastes 95% of the computation on these heavy-tailed lengths, seven power-of-two buckets waste about 31%, and 64 buckets of width 64 about 13%.

## Interview questions with model answers

**"Batch or online inference for daily product recommendations emailed to users?"** Batch: inputs are known in advance, freshness of a day suffices, and batch is far cheaper. Online would add cost and complexity for no benefit.

**"How do you roll out a new model safely?"** Release a versioned bundle; qualify offline; shadow to check mechanics and prediction differences; canary to a small fraction with automated comparison against a same-age baseline; A/B test for product impact; ramp region by region; keep the previous bundle loaded for instant rollback.

**"What does shadow testing not tell you?"** The causal effect on users, because users never see the shadow's outputs and their behaviour is driven by the production model.

**"How do you autoscale a GPU model server whose replicas take ten minutes to start?"** Scale on queue depth or latency rather than utilization, provision ahead of forecast demand, keep warm spare capacity for unexpected spikes, shed low-priority load during the gap, and reduce start time by pre-staging weights and snapshots.

**"How do you serve 2,000 fine-tuned variants of one 7B model?"** Share the base weights and serve variants as low-rank adapters, batching requests for different adapters together; load adapters on demand into a cache; isolate tenants' data and caches.

**"Your model's p99 latency doubled after a release, with no model change. Where do you look?"** Per-stage traces: feature fetch (a new feature with a slow source), preprocessing (a library change), serialization, batching configuration, a dependency's latency, garbage collection, or a change in request mix. Compare canary and baseline breakdowns.

## Hard interview questions with worked answers

**Q1 (capacity under failure). "A service needs 300 replicas at peak, spread across three zones, and must survive the loss of one zone. How many replicas do you provision, and how does a two-zone design compare?"** With three zones, losing one leaves two that must carry the full load, so each zone needs 150 replicas: 450 in total, 1.5 times the need. With two zones, each must carry the full load alone: 600, twice the need. More, smaller fault domains reduce overprovisioning, at the cost of more operational units, and cross-zone traffic costs must be considered.

**Q2 (release). "A new ranker passed offline gates and shadow testing, then on the 5% canary the click rate was unchanged but the fraction of requests using fallbacks rose from 0.5% to 3%. Do you proceed?"** No. Rising fallbacks mean the new bundle fails or times out more often, and the click rate looks unchanged partly because fallback results are reasonable. Find the cause: a new feature with a slow or unavailable source, larger model latency at the tail, memory pressure, or a missing artifact in some replicas. The canary analysis should treat fallback rate as a guardrail with automatic halt; the click rate on non-fallback requests should also be compared, since mixing them hides the model's true effect.

**Q3 (caching personalized models). "Product wants to cache ranking results to cut cost by 50%. Under what conditions does this work?"** Caching pays when identical inputs recur within the time for which outputs remain valid. Personalized rankings depend on the user's state, which changes with every action, so per-user caches have low hit rates and staleness that users notice. Options: cache the request-independent parts (candidate pools per segment, item scores from a non-personalized model, item features and embeddings) and personalize cheaply on top; cache results for anonymous or cold-start traffic, where inputs repeat; cache per user for a short time for repeated page loads. Measure hit rate and quality impact; include model and feature versions in keys.

**Q4 (shape and batching). "A transformer classifier serves requests with lengths from 10 to 2,000 tokens. Throughput is poor. What do you change?"** Padding every batch to the longest sequence wastes most of the compute when lengths are heavy-tailed. Bucket requests by length and batch within buckets, or use a runtime that supports packed variable-length batches (attention with sequence offsets, no padding). Cap or truncate excessively long inputs if quality permits, and route very long requests to a separate pool so that they do not delay short ones. Compile graphs for the bucket shapes to avoid recompilation.

**Q5 (canary design). "We canary every model release on 1% of traffic for an hour. Is that safe and is it efficient?"** Compute what it can detect: at your traffic, an hour at 1% gives $n$ requests on the new version, and a sequential test on the error rate (or on a quality metric with known variance) detects regressions above a size set by $n$; anything smaller passes. If the hour is the binding constraint, the canary is too small to detect the regressions you care about, and the release proceeds on no evidence. The exposure a canary limits is the traffic that reaches a bad version during the monitoring and rollback delays, $f\lambda(L+R)$, plus the roughly fixed $n$ needed to detect; at 1%, the first term is often already small, so a larger canary (5%) with the same sequential test detects five times faster at a modest increase in exposure. Monitor continuously with an SPRT or always-valid p-values rather than repeated fixed-sample tests, which inflate false alarms, and keep watching through the ramp for regressions that only appear at full load or in rare segments.

**Q6 (autoscaling). "We autoscale on GPU utilization with a target of 85%, and every morning ramp violates our latency objective for twenty minutes. Fix it."** Two things are wrong. Utilization lags the load, and new replicas take minutes to load weights and warm up; with a provisioning delay $D$ and a ramp of slope $r$, utilization during the ramp reaches about $u(1+rD/\lambda)$, so an 85% target overloads whenever the load grows by more than about 18% within one delay. Lower the target during predictable ramps or, better, scale predictively from the daily pattern so that capacity for $\lambda(t+D)$ is requested at $t$; shorten $D$ with pre-staged artifacts and warm pools; and scale on leading signals of queueing (queue depth, prefill tokens waiting, time to first token) rather than on utilization, which for accelerators can stay high whether the queue is healthy or growing.

## Exercises

**Exercise 76.1.** A replica sustains 250 requests per second at the latency target. Peak traffic is 40,000 per second, target utilization 65%, and two of ten fault domains may fail simultaneously. How many replicas are needed?

*Solution.* $40{,}000/(250\times0.65)\approx246$ replicas must survive the loss of 20% of domains, so provision $246/0.8\approx308$.

**Exercise 76.2.** How many requests per group does a canary need to detect an error rate rising from 1% to 1.2% at one-sided 5% level and 80% power?

*Solution.* With $\bar p=0.011$: $n\approx(1.645\sqrt{2\times0.011\times0.989}+0.842\sqrt{0.0099+0.011856})^2/0.002^2\approx(0.2427+0.1242)^2/(4\times10^{-6})\approx33{,}600$ per group, as the laboratory's function returns.

**Exercise 76.3.** A 100 GB model is rolled out to 500 hosts from a single storage service with 20 GB/s of egress. How long does distribution take, and how can it be reduced?

*Solution.* 50 TB at 20 GB/s takes 2,500 s, about 42 minutes. Peer-to-peer or tree distribution lets hosts that have the weights serve others, reducing the time to roughly a logarithmic number of rounds of per-host transfer; pre-staging before the switch removes it from the release critical path.

**Exercise 76.4.** A cascade sends 80% of traffic to a small model costing 1 unit and escalates 20% to a large model costing 10 units, which also runs the small model first. What is the average cost, compared with always using the large model?

*Solution.* $1+0.2\times10=3$ units on average, against 10, a 70% reduction, provided quality on the 80% handled by the small model is acceptable.

**Exercise 76.5.** Traffic grows by 30 requests per second every minute from a base of 2,000, and new replicas take 8 minutes to serve. What is the highest target utilization that avoids overload during the ramp?

*Solution.* Overload is avoided if $u< \lambda/(\lambda+rD)=2000/(2000+240)\approx0.89$ at the start of the ramp, where the relative growth over the delay is largest; later, as $\lambda$ grows, the constraint relaxes.

**Exercise 76.6.** A canary needs 6,000 requests to detect a regression. Traffic is 20,000 requests per minute, monitoring delay 5 minutes, rollback 3 minutes. Compare a 10% and a 2% canary.

*Solution.* At 10%: $6{,}000+0.1\times20{,}000\times8=22{,}000$ bad-version requests, rollback after $3+8=11$ minutes. At 2%: $6{,}000+3{,}200=9{,}200$ requests, after $15+8=23$ minutes.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "ML Serving and Inference Architecture" contained 41 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**The Basic Online Inference Path.** Suppose a request arrives at an ML service. Conceptually, the critical path may be:

```text
client
  |
  v
load balancer / gateway
  |
  v
request validation
  |
  v
feature retrieval / preprocessing
  |
  v
model inference
  |
  v
postprocessing
  |
  v
response
```

Therefore:

```math
T_{\text{request}} = T_{\text{queue}} + T_{\text{preprocess}} + T_{\text{features}} + T_{\text{inference}} + T_{\text{postprocess}} + T_{\text{network}}
```

The model itself may account for only a fraction of end-to-end latency. If the model executes in 5 ms but feature retrieval takes 60 ms, optimizing the model to 3 ms accomplishes very little. That is one of the first things you should establish when debugging inference performance.

**Example of Queueing Collapse.** Suppose one server can process: 1000 requests/s. At $\lambda=500$, utilization is $\rho=0.5$. At $\lambda=950$, utilization is 0.95. At $\lambda=990$, utilization is 0.99. The last 4% increase in load can cause much more than a 4% increase in latency because queue depth grows. This is why capacity planning focuses on headroom rather than theoretical peak throughput.

**CPU Serving Advantages.** CPU infrastructure is often easier to scale and more widely available. For small models, CPUs can provide excellent single-request latency without requiring batching. CPU memory is relatively large and inexpensive. Tree ensembles, linear models, lightweight neural networks, and many feature transformations often run very effectively on CPU. For low-QPS models, GPUs may remain mostly idle and therefore cost more per request.

**GPU Serving Advantages.** GPUs excel at large matrix operations and highly parallel workloads. They are particularly attractive for Transformers, large embedding models, convolutional networks, and large batched inference. The important quantity is often throughput per dollar under the actual request distribution, not peak theoretical FLOPs. A GPU can be economically attractive when batching keeps it busy. At tiny traffic volumes, that may not happen.

**Hybrid CPU-GPU Serving.** Not every part of a request needs to run on GPU. A pipeline may use CPU for request parsing, feature retrieval, tokenization, filtering, business rules, and orchestration. GPU handles the expensive neural inference. For example: CPU: request parsing feature lookup candidate filtering

```text
tokenization
        |
        v
GPU:
large model inference
        |
        v
CPU:
```

postprocessing policy rules response serialization A strong design minimizes unnecessary host-device transfers because those transfers add latency and bandwidth pressure.

**KV-Cache Memory Formula.** For a decoder-only model, a rough KV-cache size per sequence is:

```math
M_{\mathrm{KV}} = 2 \times L_{\text{layers}} \times S \times H_{\mathrm{KV}} \times d_h \times b
```

Here: 2 accounts for keys and values.

S is cached sequence length. $H_{\mathrm{KV}}$ is number of KV heads. $d_h$ is head dimension. b is bytes per stored element.

This memory grows linearly with context length and number of concurrent sequences.

**Prefix Caching Memory Trade-Off.** Cached prefixes consume GPU or host memory. If there are millions of unique prefixes, storing all is impossible. You need eviction based on frequency, size, and recomputation cost. A long frequently reused prefix is more valuable than a tiny rare prefix. This becomes another cache-admission problem.

**Tensor Parallelism and LLM Decode.** During every generated token, all TP GPUs participate. Communication happens at every layer. This makes decode latency sensitive to interconnect quality. Suppose the model fits with $\mathrm{TP}=2$ but you choose: $\mathrm{TP}=8$. Each GPU holds less weight, but communication frequency and synchronization increase. More TP is not automatically faster. There is an optimal range based on model size and hardware.

**Memory and Compute Can Impose Different Capacity Limits.** Suppose compute supports: 300 active sequences at desired TPOT. But KV memory supports only 150. Then memory is the bottleneck. Suppose memory supports 300 but compute can serve only 80 before TPOT violates SLO. Then compute is the bottleneck. Capacity is:

```math
C = \min(C_{\text{memory}},C_{\text{compute}},C_{\text{latency}},C_{\text{network}})
```

This general minimum-bottleneck view is useful.

**Asynchronous Feature Fetch.** If independent feature groups are required, fetch them concurrently. Suppose group A: 8ms, B: 12ms, C: 10ms. Sequential: 30ms. Parallel critical path approximately 12ms plus overhead. But fan-out can increase tail latency and backend load. Concurrency should be used deliberately.

**DeepMind-Style Hybrid Robotics Architecture.** A plausible design could use a local low-latency policy for 50 Hz control. A larger multimodal planner runs at 1 Hz or when task state changes. The planner outputs goals. The local policy executes them. This separates: slow high-level intelligence from fast control loop. It is exactly the kind of decomposition that demonstrates system thinking.

**Model Version Rollout Across Regions.** A new model may be deployed region by region. This limits blast radius. But now different users can temporarily see different model versions. Logs must record exact model version per request. Otherwise offline analysis becomes ambiguous. Deployment state is part of data lineage.

**Model Shard Hotspots.** For massive embedding tables, popular IDs may concentrate on one shard. That shard becomes a bottleneck. Possible mitigations include replicating hot rows, caching, adaptive repartitioning, or using frequency-aware sharding. This is similar to the training hotspot problem, but now it affects tail latency.

**Model Sparsity at Inference.** MoE models activate only selected experts. This reduces FLOPs relative to dense parameter count. But experts may reside on different devices. Token routing can cause all-to-all communication. For low-latency inference, communication overhead may erode theoretical compute savings. MoE serving must optimize expert placement and batching.

**A Full Amazon-Style Serving Answer.** Suppose the interviewer asks: “Design the online serving architecture for product recommendations.” You might say: “I would separate retrieval from ranking because scoring the full catalog online is infeasible. Stable item embeddings would be precomputed and stored in a replicated ANN index. The request path would fetch the user's long-term representation plus fresh session features, compute a query/user embedding, retrieve perhaps 1,000 candidates, batch-fetch candidate features, rank them, and apply eligibility and diversity constraints.” Then add: “I would assign an explicit latency budget to each stage and keep feature access batched to avoid network fan-out. The serving fleet would be horizontally replicated and autoscaled using QPS, queue depth, and p99. A simpler retrieval-score or cached recommendation path would act as fallback if the ranker or noncritical feature service is unavailable.” Then: “I would canary new model/index bundles because query encoder and ANN index versions must remain compatible. Monitoring would include stage-level p99, candidate recall, ranking score distributions, feature missingness, fallback rate, and business metrics from A/B tests.” That is a complete serving answer.

**A Full DeepMind-Style LLM Serving Answer.** Suppose the interviewer asks: “Design inference for a 100B-parameter model serving interactive users.” A strong response would start by calculating weight memory and deciding the minimum model-parallel group. At BF16: $100B\times2 = 200\mathrm{GB}$ just for weights. Therefore one 80 GB GPU is impossible. Perhaps use $\mathrm{TP}=4$ or more depending on runtime and KV-cache requirements, preferably within a high-bandwidth interconnect domain. Then distinguish prefill and decode. You might say: “I would optimize TTFT and TPOT separately. Prefill is compute-heavy and scales with prompt length; decode is frequently memory-bandwidth and KV-cache constrained. I would use continuous batching with paged KV cache so short requests can leave and new requests can join without waiting for the longest sequence.” Then: “Capacity would be planned using both tokens/s and KV memory rather than request QPS alone. I would enforce context/output limits and admission control so a few extreme prompts cannot exhaust the fleet. Prefix caching would reduce repeated system-prompt prefill, and quantization could reduce weight bandwidth if quality remains acceptable.” Then: “At sufficiently large scale I would evaluate prefill/decode disaggregation because their resource profiles differ. Scheduling should be token- and memory-aware, not simple round-robin. I would monitor TTFT, TPOT, KV utilization, active tokens, queue depth, prefill/decode throughput, cancellations, OOMs, and model-parallel communication.” That is the level of answer expected for a serious frontier inference discussion.

**A Common Interview Trap: “Just Add More Replicas”.** Suppose one request requires $\mathrm{TP}=8$. You have only 8 GPUs. Adding “replicas” is impossible without more hardware. If you add more nodes with slower interconnect but keep one huge TP group, latency may worsen. Replica scaling and model-parallel scaling are different. First determine: GPUs per replica then number of replicas. 

**Another Trap: “Batch More”.** Batching can improve throughput. But if current problem is p99=400ms and SLO is 100 ms, larger batches may worsen it. Batching is not a universal optimization. It is a throughput optimization constrained by queueing and latency.

**Another Trap: “Quantize It”.** Quantization can help memory and bandwidth. But if the service is dominated by feature retrieval or network communication, quantizing model weights may have negligible impact. Likewise, if low-precision kernels are poor, speed may not improve. Always identify the dominant resource.

**Another Trap: “Use GPU”.** A 1 KB logistic-regression model at 10 QPS should probably not occupy a GPU. Hardware should match computational intensity. Strong candidates treat GPU usage as a cost decision, not a prestige decision.

**Another Trap: Average Latency.** Suppose average latency is 50ms. The interviewer asks whether SLO is satisfied. You cannot answer without the percentile target. If p99 is 600ms, average 50 ms is irrelevant to the tail requirement. Always ask or state whether the objective is p95, p99, or another percentile.

**Another Trap: Maximum Theoretical QPS.** Suppose one GPU benchmarks: 5000 QPS under saturated batches. Can we plan fleet capacity using this number? Not necessarily. At the required p99 latency, perhaps it supports only 2500 QPS. Capacity should be based on throughput under the target SLO and realistic input distribution. Theoretical saturated throughput can be misleading.

**Chaos Testing for ML Serving.** Kill replicas. Introduce feature-store latency. Drop network connections. Corrupt one optional feature. Exhaust one GPU. Observe whether fallback and autoscaling work. This is conventional resilience engineering applied to ML systems. For high-scale services, such testing can expose issues before actual incidents.

**Safety Filtering Around Generative Models.** A production generative service may contain input filtering, model inference, output filtering, and possibly policy classifiers. These add latency. Some filters can run in parallel. Some must run sequentially. If safety requirements are strict, reserve explicit latency budget. Do not pretend policy systems are free.

**Service Decomposition Versus Monolith.** One model-serving pipeline can be one process or many microservices. Microservices provide independent scaling and ownership. But every RPC adds latency, failure modes, serialization, and network traffic. For latency-sensitive ML pipelines, excessive microservice decomposition can be harmful. Colocating tightly coupled components can improve performance. System design should not assume “more services” means better architecture.

**Colocating Feature and Model Serving.** Suppose a model requires hot user embedding and item metadata. If these can be cached locally with the model, remote feature latency disappears. But local replicas must keep data synchronized. You trade distributed reads for replication complexity. At very high QPS, this may be worthwhile.

**Model Server as a Stateful or Stateless Service.** Classical prediction APIs are often stateless. Any request can go to any replica. This simplifies load balancing. LLM serving becomes partly stateful because active sequences own KV cache. During one generation, subsequent token steps must remain associated with the same model-parallel replica unless state is migrated. Statefulness complicates failover.

**Rolling Deployment Bandwidth.** Suppose 100 replicas each need 200GB. Total artifact transfer: 20TB. At 10GB/s aggregate storage bandwidth, minimum transfer time is 2000s ≈33 minutes. Without caching, rollout speed may be storage-bound. This should be planned.

**SLA for Enterprise LLM Systems.** A regulated enterprise may care about data isolation, maximum retention, audit logs, availability, regional deployment, encryption, predictable latency, and deterministic model/version selection. Multi-tenant public serving may not satisfy these. Dedicated VPC or isolated compute pools may be required. This is where generic LLM-serving architecture must adapt to enterprise constraints.

**Capacity Planning Formula for Normal Inference.** A simple first estimate:

```math
N_{\text{replicas}} = \frac{\mathrm{QPS}_{\text{peak}}} {\mathrm{QPS}_{\text{replica}}\times U_{\text{target}}}
```

Then adjust for failure tolerance. Suppose $`\mathrm{QPS}_{\text{peak}}=120K`$, $`\mathrm{QPS}_{\text{replica}}=3000`$, $U=0.6$. Then $N = \frac{120000}{1800} \approx67$. If losing one of three zones must be tolerated, provision more.

**Capacity Planning Formula for LLMs.** For LLMs, one simple QPS number is insufficient. Estimate at least:

```math
R_{\text{in}} = \mathrm{QPS}\times E[T_{\text{input}}]
```

```math
R_{\text{out}} = \mathrm{QPS}\times E[T_{\text{output}}]
```

Then compare against measured prefill and decode token capacities. Also verify KV-cache capacity:

```math
N_{\text{active}} \times E[M_{\mathrm{KV}}] \leq M_{\mathrm{KV},\text{available}}
```

The fleet must satisfy both compute and memory constraints.

**Capacity for a mixed inference workload.** At 20 requests per second, an average prompt length of 4,000 and average answer length of 500 imply 80,000 prompt tokens and 10,000 output tokens per second. A replica measured on prefill alone sustains 10,000 prompt tokens per second at the first-token target. A replica measured on decode alone sustains 1,500 output tokens per second at the streaming target.

With separate pools, these measurements suggest at least eight prefill replicas and seven decode replicas before headroom and cache transfer. With a colocated pool, eight replicas is a lower bound, because even a fleet devoted entirely to prefill would require eight. It is not necessarily sufficient. For example, if the two kinds of work cannot overlap at all and the measured rates hold during time sharing, they use $80{,}000/10{,}000+10{,}000/1{,}500\approx14.67$ replica-seconds per second. That calls for at least 15 colocated replicas under this model. Real batching and overlap can change the rates, so load-test the combined mix and check both latency targets. Also size KV memory for the active length distribution and check the effect of losing a replica or a region.

**Observability During Deployment.** When canarying a new model, compare not only output quality but resource profile. Perhaps new model uses 30% more KV cache. Or has longer generated outputs. Or changes batch efficiency. A small architecture change can alter fleet capacity dramatically. Serving capacity must be revalidated for every meaningful model change.

**Batch Size and Energy Efficiency.** Larger batches often improve accelerator utilization and energy efficiency per prediction. But latency worsens. Thus power efficiency introduces yet another reason to maximize batching within SLO constraints. The optimal batch is usually the largest batch that still satisfies latency and memory requirements.

**The Correct Serving Optimization Order.** Do not immediately reach for advanced kernels. First identify whether bottleneck is queueing, feature access, model compute, memory bandwidth, communication, serialization, or network. Then optimize that dominant component. For example, if 70% of request latency is ANN retrieval, quantizing the ranker is unlikely to matter much. System performance optimization should follow measurement.

**A Useful Serving Equation.** A general capacity model is:

```math
\text{effective capacity} = \min( C_{\text{compute}}, C_{\text{memory}}, C_{\text{network}}, C_{\text{latency SLO}}, C_{\text{dependency}} ).
```

Whichever resource reaches its limit first defines the system bottleneck. This is more useful than thinking only in GPUs or QPS.

**A Useful LLM Serving Equation.** For one request:

```math
T_{\text{response}} = T_{\text{queue}} + T_{\text{prefill}} + \sum_{t=1}^{N_{\text{out}}} T_{\text{decode},t}.
```

With streaming, perceived latency separates into TTFT and TPOT. Capacity simultaneously obeys:

```math
N_{\text{active}} E[M_{\mathrm{KV}}] \leq M_{\text{KV pool}}
```

These equations capture most of the first-order serving constraints.

**How to Approach a Serving Question in an Interview.** Start by clarifying request type, QPS or token rate, latency SLO, model size, input/output distribution, consistency requirements, and hardware. Then determine whether the model fits on one device. If yes, favor independent replicas. If no, choose the smallest feasible model-parallel group. Estimate capacity per replica under the SLO. Decide batching policy. Add caches where reuse exists. Add autoscaling and admission control. Add fallbacks and failure-domain redundancy. Then define observability and rollout strategy. For generative models, additionally reason explicitly about prefill, decode, KV cache, continuous batching, and request-length variability. That gives you a stable interview framework.

**What a Weak Answer Sounds Like.** A weak answer says: “I would deploy the model on Kubernetes with GPUs and autoscaling.” That tells the interviewer almost nothing. Why GPUs? How many? What is the batch policy? What scales the system? What if the model does not fit? What is the latency budget? What determines queue capacity? What happens during OOM? What happens when one GPU fails? What if context length is 10× larger? What if traffic spikes? System design begins when those questions are answered.

**What a Strong Answer Sounds Like.** A strong answer might say: “Given a 100 ms p99 requirement, I would first benchmark model throughput under that SLO rather than at maximum saturated throughput. If one replica sustains 2,000 QPS at 60% target utilization and peak traffic is 100k QPS, I need roughly 84 replicas before failure-domain redundancy. I would use dynamic batching with a bounded queueing delay, because larger static batches improve throughput but would violate tail latency at low traffic.” For an LLM: “Because the model is 70B, BF16 weights alone are roughly 140 GB, so I need at least a multi-GPU serving group unless quantization reduces that enough. I would choose the smallest tensor-parallel degree that gives sufficient weight and KV-cache headroom, because increasing TP increases per-layer communication. Capacity planning would use input/output token rates and KV-cache occupancy, not just QPS. Continuous batching and paged KV cache are essential for variable-length requests.” This is the level you should aim for.

**The Main Distinctions You Should Now Be Able to Make.** You should not confuse throughput with latency. You should not confuse request QPS with token throughput. You should not assume batching always helps. You should not assume more GPUs always reduce latency. You should not assume quantization automatically makes a model faster. You should not assume cache hit rate is high. You should not treat prefill and decode as the same workload. You should not treat model replicas as stateless once autoregressive KV cache is involved. You should not optimize average latency when the requirement is p99. You should not design capacity from theoretical GPU peak rather than measured throughput under the actual SLO. And for LLMs especially:

**weights consume static memory,**

while:

**KV cache consumes dynamic memory proportional to active tokens.**

This distinction is foundational.

> **Part orientation.** These chapters show how the common primitives combine into high-scale product systems. The recurring pattern is a decision cascade under feedback: retrieve broadly, rank precisely, enforce constraints, log exposures and outcomes, and measure the policy rather than only the model.

### What happens when a generation request is canceled?

A user disconnects after the first token of a response. The streaming connection can close immediately, but the worker may already have this sequence in a device batch. Mark the request canceled and prevent it from being scheduled in later iterations. Keep its private cache pages pinned until any device work that reads them has finished. Once that operation completes, release their references and return pages whose reference counts reached zero to the allocator. Shared prefix pages still in use by another request remain allocated. Treat a repeated cancellation as a no-op on an already canceled request.

To test the design, submit two requests that share a cached prefix. Cancel one while a decode iteration is in flight. The other should continue with the same logits as a run without cancellation. Confirm that the canceled sequence’s private pages become reusable after the device operation and that its shared prefix remains valid until the surviving request releases it. Track time from cancellation to reclaimed memory separately from time to first token and inter-token latency. Unreleased pages cause capacity loss even if canceled requests disappear from the frontend metrics.

## Fundamentals and follow-up

### Deployment and canaries

**Fundamentals.** A canary receives 5% of 20,000 incoming requests during a window. How many requests does it receive on average?

**Follow-up.** A canary is slower only after a spike in long requests. How do you distinguish a model-runtime regression from a traffic-mix artifact?

### Worked solutions

**Fundamentals.** The expected count is $0.05\cdot20000=1000$ if traffic is assigned with that probability.

**Follow-up.** Compare canary and control within comparable length, model version and load strata. Break latency into queueing, preprocessing and model execution. Replay a shared recorded request trace under matched capacity if feasible. Check tail latency by length and guardrails before widening the deployment.

## Further reading

Daniel Crankshaw et al., "Clipper: a low-latency online prediction serving system" (NSDI 2017), and Christopher Olston et al., "TensorFlow-Serving" (2017), describe general model-serving architectures. Woosuk Kwon et al., "Efficient memory management for large language model serving with PagedAttention" (SOSP 2023), introduces paged KV memory, and Gyeong-In Yu et al., "Orca" (OSDI 2022), iteration-level scheduling. Ying Sheng et al., "S-LoRA: serving thousands of concurrent LoRA adapters" (2023), covers adapter serving. Ron Kohavi, Diane Tang and Ya Xu, *Trustworthy Online Controlled Experiments* (Cambridge, 2020), covers experiments and canary analysis; Olivier Chapelle et al., "Large-scale validation and analysis of interleaved search evaluation" (TOIS 2012), covers interleaving. Betsy Beyer et al., *Site Reliability Engineering* (2016), covers release engineering and load shedding. Chapter 44 derives the inference performance model, Chapter 45 compression, and Chapter 89 the language-model serving platform. For the theory added in this edition: Abraham Wald, *Sequential Analysis* (1947); Ramesh Johari et al., "Always valid inference" ([arXiv:1512.04922](https://arxiv.org/abs/1512.04922)); M. Shreedhar and George Varghese, "Efficient fair queuing using deficit round robin" (SIGCOMM 1995, IEEE/ACM Transactions on Networking 1996); and Ruiqi Lai et al., "TokenScale" ([arXiv:2512.03416](https://arxiv.org/abs/2512.03416)).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D06: Production ML engineering: technical debt and readiness](source:D06); [D11: Large-model inference and serving systems](source:D11).
