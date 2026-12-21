# Feature systems, embeddings, and representation platforms

At noon, a recommendation model asks how many products a shopper clicked in the past hour. The online service must answer from the events it has received by noon. Weeks later, the training pipeline must reconstruct that same answer, even if its log now contains additional events from that hour.

This chapter follows features from the event or record that supplies them to the model that uses them. Along the way we will decide what to cache, how to represent a category or a sequence of actions, and how to tell when the training and serving paths disagree.

## Feature classes by time scale

The most useful classification of features is by how fast they change, because that determines how they are computed and stored. **Static** features change rarely: a product's category, a user's country, an account's creation date. **Slow** features change over days and are computed by batch jobs: a user's long-term category preferences, a seller's 90-day return rate, a precomputed user embedding. **Fast** features change within seconds to minutes and are computed by stream processors: a user's clicks in the current session, an item's views in the last hour, the number of cards used from a device in the last ten minutes. **Request-time** features exist only during the request: the query text, the current time of day, the device, the position on the page, and **cross features** between the request and a candidate (the similarity between the query and the product title, the distance between the user and a restaurant), which cannot be precomputed because they depend on both.

Each class has its own computation path and its own failure modes. Staleness is feature-specific: a seven-day aggregate that is an hour old is fine, a session feature that is an hour old is useless, and a fraud velocity counter that is a minute old may let an attack through. Each feature should therefore have an explicit **freshness requirement** and, in the online store, a **time to live** after which it is treated as missing rather than silently served stale.

### How much staleness costs

A freshness requirement can be derived rather than guessed. Suppose the quantity behind a feature (a user's current interest in a category, an item's current popularity) varies over time like a stationary first-order autoregressive process with unit variance and per-minute coefficient $\phi$, so that its correlation across $a$ minutes is $\phi^a$ and its correlation time is $-1/\ln\phi$ minutes. Serving a value that is $a$ minutes old instead of the current one adds a squared error of

```math
\mathbb E\big[(x_t-x_{t-a})^2\big]=2\big(1-\phi^{a}\big),
```

which is near zero for ages much shorter than the correlation time and approaches 2, twice the variance, for ages much longer. A stale value is therefore worse than no value at all (predicting the mean costs 1) once $\phi^a<1/2$; the best use of a stale value is to shrink it toward the mean by $\phi^a$, with error $1-\phi^{2a}$, which is what a model does implicitly when it is trained on features of the same age it sees in serving. The age itself is a design variable. A batch pipeline that runs every $T$ minutes with a processing lag of $L$ serves values whose age is $L$ plus a phase uniform on $[0,T)$, with mean $L+T/2$; a streaming pipeline serves ages near its lag. Averaging $2(1-\phi^{a})$ over the age distribution gives the expected cost of each design, to be compared with what the faster pipeline costs to build and run. The same computation says that a feature whose signal changes over days gains nothing from streaming, and one whose signal changes over minutes is useless from a daily batch.

The laboratory simulates 400 entities for a week with a six-hour correlation time. A daily batch with a two-hour pipeline serves values 856.9 minutes old on average, with an excess squared error of 1.6531 (theory 1.6690), worse than serving the mean; an hourly batch with a 15-minute pipeline, 44.5 minutes old, costs 0.2319 (0.2304); a stream with one minute of lag costs 0.0055 (0.0055).

```python
import numpy as np, math
# Staleness of a feature whose underlying value drifts as a stationary AR(1) process per minute,
# x_t = phi x_{t-1} + noise, Var(x) = 1, with phi chosen for a 6-hour correlation time.
fr_rng = np.random.default_rng(7303)
phi = math.exp(-1 / 360.0)                                     # per minute
def fr_mse(age_minutes):                                       # E[(x_t - x_{t-a})^2] = 2 (1 - phi^a)
    return np.mean(2 * (1 - phi ** np.asarray(age_minutes)))
minutes = 7 * 24 * 60; n_ent = 400
x = np.empty((minutes, n_ent)); x[0] = fr_rng.normal(size=n_ent)
eps = fr_rng.normal(0, math.sqrt(1 - phi ** 2), (minutes, n_ent))
for t in range(1, minutes): x[t] = phi * x[t - 1] + eps[t]
for name, period, lag in [("daily batch, 2 h pipeline", 1440, 120), ("hourly batch, 15 min pipeline", 60, 15),
                          ("stream, 1 min lag", 1, 1)]:
    t = np.arange(2000, minutes)
    snapshot = ((t - lag) // period) * period                 # time of the data the serving value reflects
    age = t - snapshot
    sim = np.mean((x[t] - x[snapshot]) ** 2)
    print(f"{name:30s}: mean age {age.mean():6.1f} min, excess squared error {sim:.4f} (theory {fr_mse(age):.4f})")
```

## Numerical features

Raw numerical values are often poor inputs. **Heavy-tailed** quantities (counts, prices, durations, follower counts) span orders of magnitude, so a few large values dominate gradients and splits. A logarithmic transform, $\log(1+x)$, compresses them; **quantile bucketization** maps a value to its quantile bin, which is robust to outliers and to scale changes, at the cost of resolution; standardization with statistics frozen from training data keeps neural network inputs well conditioned. Tree models are invariant to monotone transforms, neural networks are not, which is one reason gradient-boosted trees remain strong on raw tabular features.

**Counts and recency** are the backbone of behavioural features: how many times the user viewed this category, how long since their last purchase. Using **multiple time horizons** (one hour, one day, seven days, thirty days) lets the model separate short-term intent from long-term preference, and the ratio of a short-window to a long-window count is itself a useful trend feature.

**Exponentially decayed counters** summarize a history with a single number per entity, updated incrementally. With decay rate $\lambda$, the decayed count at time $t$ of events at times $t_i\le t$ is $c(t)=\sum_ie^{-\lambda(t-t_i)}$. Because $c(t)=e^{-\lambda(t-t')}c(t')$ for any $t'\le t$ with no events in between, the counter is maintained with two stored numbers, the value and the time of the last update:

```math
c\leftarrow c\thinspace e^{-\lambda(t-t_{\text{last}})}+1,\qquad t_{\text{last}}\leftarrow t,
```

and read at time $t$ as $c\thinspace e^{-\lambda(t-t_{\text{last}})}$. The half-life is $\ln2/\lambda$. Decayed counters avoid the storage of sliding windows and the cliff effects of fixed windows, where an event's contribution disappears abruptly when it leaves the window.

**Windowed aggregates in a stream.** Sliding-window features (the count, sum or maximum over the last hour or the last $W$ events) are cheap when the aggregate is **invertible**: a sum or count is updated by adding the arriving value and subtracting the one that leaves, in constant time with the window's contents kept in a buffer. A maximum or minimum is not invertible, because removing the current maximum requires knowing the next largest. A **monotone deque** solves it in amortized constant time: keep indices in decreasing order of value, pop from the back every value smaller than the arriving one (it can never again be the maximum while the new value is in the window), pop from the front the index that leaves the window, and read the maximum at the front. Each index is pushed and popped at most once, so the total work is linear. General non-invertible aggregates use two stacks or a tree of partial aggregates over fixed panes (sub-windows), which is how stream processors implement sliding windows: the window is a sum of panes, and only the panes are updated. The laboratory checks both structures against recomputation over 100,000 values with $W=1{,}000$: both agree, and the deque does 0.999 pops per event against 1,000 reads per event for recomputation.

```python
from collections import deque
# Sliding-window aggregates over the last W events. A sum is invertible (subtract what leaves); a maximum
# is not, and a monotone deque keeps it in amortized O(1) per event instead of O(W).
sw_rng = np.random.default_rng(7304)
vals = sw_rng.exponential(1.0, 100_000); W = 1000
dq, out_max, s, out_sum, ops = deque(), [], 0.0, [], 0
for i, v in enumerate(vals):
    while dq and vals[dq[-1]] <= v: dq.pop(); ops += 1      # drop values that can never be the maximum
    dq.append(i)
    if dq[0] <= i - W: dq.popleft()
    s += v - (vals[i - W] if i >= W else 0.0)
    out_max.append(vals[dq[0]]); out_sum.append(s)
ref_max = [vals[max(0, i - W + 1):i + 1].max() for i in range(0, len(vals), 997)]
ref_sum = [vals[max(0, i - W + 1):i + 1].sum() for i in range(0, len(vals), 997)]
print(f"window max matches recomputation: {np.allclose(out_max[::997], ref_max)}; window sum matches: "
      f"{np.allclose(out_sum[::997], ref_sum)}; deque pops per event {ops / len(vals):.3f} (recomputation: {W} reads per event)")
```

**Ratios** such as click-through rate, conversion rate or return rate are among the strongest features and the noisiest. An item with 1 click in 2 impressions has an observed CTR of 50%, which says almost nothing; an item with 5,000 clicks in 100,000 impressions has a reliable 5%. **Bayesian smoothing** shrinks small-sample ratios toward a prior. If the rate of each item is drawn from a Beta distribution with parameters $\alpha$ and $\beta$, and the item has $k$ clicks in $n$ impressions, the posterior mean is

```math
\hat r=\frac{k+\alpha}{n+\alpha+\beta},
```

which equals the prior mean $\alpha/(\alpha+\beta)$ when $n=0$ and approaches $k/n$ as $n$ grows; $\alpha+\beta$ acts as a number of pseudo-impressions. The prior can be fitted by **empirical Bayes**, matching the mean and variance of observed rates across items (subtracting the binomial sampling variance) or by maximizing the beta-binomial likelihood. The prior can also be hierarchical: shrink an item's rate toward its category's rate rather than the global one. Supplying the smoothed rate together with the count $n$ lets the model learn how much to trust it. The laboratory shows that ranking by smoothed rates beats ranking by raw rates when many items have few impressions.

## Categorical features, embeddings, and hashing

Low-cardinality categories (device type, country) are one-hot encoded or embedded. High-cardinality categories (user ID, item ID, query, seller, merchant) are represented by **embedding tables**: a learned vector per value, looked up by index. Embedding tables are **sparse parameters**: each example touches only a few rows, so their gradients are sparse, they are trained with optimizers that update only touched rows (row-wise Adagrad keeps one accumulator per row, which matters when tables have billions of rows, Chapter 69), and they are sharded across machines while dense layers are replicated (Chapter 54). The embedding dimension trades capacity against memory; common heuristics scale it slowly with cardinality (for example, proportional to a fourth root), and frequent values benefit from more dimensions than rare ones, which motivates mixed-dimension embeddings.

Not every categorical variable needs an embedding. Rare values receive few gradient updates and their embeddings remain close to initialization, so a value seen five times is better represented by its category, its content, or a shared "rare" bucket. ID embeddings memorize: they capture item-specific effects that features cannot explain, which is valuable for popular items, and they do not generalize to new items, which is why ID embeddings are combined with content features.

The **hashing trick** maps values into a fixed number of buckets with a hash function, so the vocabulary need not be maintained and new values automatically receive a bucket. Collisions make unrelated values share an embedding: with $n$ distinct values and $m$ buckets, the expected fraction of values that collide with at least one other is about $1-e^{-n/m}$, which is 63% when $m=n$ and about 10% when $m=10n$. Collisions between two frequent values are the costly ones, as the paragraph below derives. Remedies are multiple hash functions whose embeddings are summed (two colliding values rarely collide under both), an explicit vocabulary for frequent values with hashing only for the tail, and compositional embeddings built from quotient and remainder of the index. An explicit vocabulary is exact but must be maintained, versioned with the model, and extended for new values.

**How collisions damage a hashed embedding.** A value avoids sharing its bucket with any of the other $n-1$ values with probability $(1-1/m)^{n-1}\approx e^{-n/m}$, which gives the collision fraction above. What a collision costs depends on frequencies. A shared embedding is trained on the pooled gradients of all values in its bucket, so it moves toward the frequency-weighted mixture of their individual optima. A value with frequency $f_v$ in a bucket whose other members have total frequency $g$ receives an embedding pulled toward the others by roughly the fraction $g/(f_v+g)$. A frequent value colliding with rare ones barely moves; a rare value colliding with a frequent one inherits the frequent value's embedding, which is often no worse than its own noisy estimate; the costly collisions are between two frequent values, which both lose a large share of their signal. This is why the standard remedy keeps an explicit vocabulary for the frequent head of the distribution and hashes only the tail, and why using two hash functions helps: two values that collide under one function rarely collide under both, so the summed embedding retains information that separates them.

**Feature crosses** represent interactions explicitly: (country, category), (hour, device), (query term, product brand). Linear models need crosses to express interactions; Wide and Deep models combine a wide linear part with crosses, which memorizes specific co-occurrences, with a deep part that generalizes through embeddings. Deep cross networks and factorization machines learn crosses implicitly (Chapter 54). Explicit crosses of high-cardinality features explode in size and are hashed.

## Target encoding and its leakage trap

**Target encoding** replaces a categorical value by a statistic of the target for that value, typically the smoothed mean label: a merchant's historical fraud rate, a query's historical CTR. It is compact and powerful for high-cardinality categories, and it is the most common source of leakage in tabular modelling. If an example's own label is included in the statistic used as its feature, the feature partly encodes the answer: a merchant that appears once has a target encoding equal to that transaction's label. The model learns to trust the feature excessively, and the trust fails in production, where the current example's label is not yet known.

Two leakage-safe constructions exist. **Out-of-fold encoding** computes each training example's encoding from folds that exclude it, which is appropriate for data without time order. **Time-ordered encoding**, the right choice for production systems, computes each example's encoding only from examples before its timestamp (or, more strictly, from labels known before it), exactly as serving would. In both, smoothing toward a prior protects rare categories. The laboratory shows a naive target encoding producing an inflated training AUC that collapses on later data.

## Sequences of behaviour

A user's recent actions are often the most predictive information, and representing them as aggregates loses their order and content. **Sequence features** feed the last $L$ interactions (item IDs, actions, timestamps, contexts) to the model, which pools them, attends over them with the candidate as query (as in Deep Interest Network), or encodes them with a transformer (Chapter 54). Choices include the **sequence length**, a trade-off between information and the cost of storing, fetching and processing long histories; **recency encoding**, representing each event's age (bucketed time since the event, or relative position) so the model can weight recent events; and **filtering**, keeping only actions of certain types or within the candidate's category. Very long histories (thousands of events) are handled by retrieving the subset relevant to the candidate (search-based interest models) or by precomputing a long-term user embedding offline and combining it with a short real-time sequence online.

Raw sequences versus aggregates is a recurring interview question. Sequences preserve information and let the model discover patterns, but cost storage, bandwidth and model computation and are harder to compute point-in-time for training. Aggregates are cheap, interpretable and easy to serve, but fix the summary in advance. Production systems usually use both: aggregates for long horizons and sequences for the recent past.

## Text, image, and multimodal features

Pretrained encoders turn unstructured content into dense vectors: text encoders for titles, descriptions, queries and reviews; image encoders for product photos and thumbnails; multimodal encoders (CLIP-style) that map images and text into one space. These **content embeddings** give new items a representation before they have any interactions, which is the main tool against item cold start, and they transfer knowledge from pretraining.

Three decisions recur. **Frozen or fine-tuned**: a frozen encoder's embeddings can be precomputed once per item and shared by many models, but are not tailored to the task; fine-tuning improves task quality but makes the embedding model-specific, requires recomputing all item embeddings when the encoder changes, and couples teams. Partial fine-tuning (only top layers, or lightweight adapters) is a middle ground. **Precomputed or on-the-fly**: item content changes rarely, so its embeddings are computed offline in batch when the item is created or edited; query embeddings depend on the request and are computed online, which adds an encoder to the latency budget, so query encoders are kept small or distilled from larger ones. **Compression**: storing a 1,024-dimensional float vector for a billion items takes 4 TB; reducing dimension, quantizing to 8 bits, or product quantization (Chapter 82) shrinks this at a measurable cost in quality.

Learned embeddings encode whatever correlations their training data contain, including social biases and spurious associations; they also leak information about the data they were trained on (Chapter 97). When embeddings are used as features for sensitive decisions, their effect on groups must be measured like any other feature's.

## Choosing features: value, cost, and risk

Every feature has a value (its contribution to the objective), a cost (computation, storage, fetch latency, engineering and maintenance), and risks (leakage, staleness, privacy, fairness, fragility). The decision to include a feature compares them.

**Value** is measured by **ablation**: train with and without the feature (or feature group) and compare on temporally held-out data, and ideally online. Model-internal **importance** measures mislead. Split-count importance in trees favours high-cardinality features. Permutation importance understates features that are correlated with others, since the model can recover the information from the correlate, and it evaluates the model on unrealistic inputs (breaking correlations). Attribution methods such as SHAP explain a model's use of a feature, not the feature's causal value. **Suspiciously excellent features** should be treated as leakage until proven otherwise: a single feature with an AUC of 0.99 for a hard problem is usually derived from the label.

**Cost** includes the latency of fetching the feature online and its computation in streaming or batch pipelines. A feature that requires a remote call per candidate (500 calls per request) is far more expensive than a per-request feature, and a feature that requires a new streaming job may cost more in engineering than it returns in quality. **Cost attribution**, recording the compute and storage each feature consumes, makes these trade-offs visible and allows pruning: features whose ablation shows no value should be removed, because every feature is a dependency that can break.

**Risk** includes **sensitive attributes** (race, religion, health) and **proxies** for them (postal code, name), which may be legally prohibited for some decisions and can produce discriminatory outcomes even when the sensitive attribute itself is excluded (Chapter 59); **privacy** constraints on what may be stored and for how long; and **robustness**: features that adversaries can manipulate cheaply (self-reported fields, easily changed device attributes) are weaker in adversarial settings than features that are costly to fake (account age, payment history).

**Should user demographics be used?** In an interview, the answer weighs predictive value (often small once behaviour is known), legal and ethical constraints (prohibited for credit, housing and employment decisions in many jurisdictions; sensitive elsewhere), the quality of the data (self-reported, often missing or false), and the alternative of letting behaviour speak. Usually behavioural features dominate, and demographics are used, if at all, for cold start with fairness monitoring.

## The feature store

A **feature store** is the system that defines, computes, stores and serves features consistently for training and serving (Figure 73.1). It exists because, without it, every team writes its features twice, once in batch SQL for training and once in service code for serving, and the two implementations drift apart.

![Figure 73.1. A feature store. Definitions in the registry drive batch and streaming materialization into an offline store, which keeps full history with timestamps for point-in-time training retrieval, and an online store, which keeps the latest values for low-latency serving. Logged serving values close the loop for skew checks.](../diagrams/sd-feature-store.pdf)

Its components are the following. The **registry** holds feature definitions: the entity they describe (user, item, user–item pair), the source, the transformation, the time window, the type, the owner, the freshness requirement, and the version. **Materialization** jobs compute features from sources on a schedule (batch) or continuously (streaming) and write them to both stores. The **offline store** keeps the full history of feature values with their timestamps, in columnar tables, and supports **point-in-time retrieval**: given a set of (entity, timestamp) pairs, return each feature's value as it was available at each timestamp (Chapter 72). The **online store** keeps only the latest value per entity in a low-latency key–value store and serves batched lookups for live requests. **On-demand transformations** compute request-time features, ideally from the same code used to compute them for training. **Monitoring** tracks freshness, missingness and distributions per feature.

A feature store is not a general database: it is specialized for entity-keyed, timestamped values with point-in-time semantics. It is not a vector database: it serves values by key, not by similarity, although it may store embeddings as features, and a separate approximate nearest-neighbour index serves similarity search (Chapter 82). Whether to adopt one depends on scale: a single team with a handful of models may do well with direct database access and logged features; an organization with hundreds of models sharing features benefits from shared definitions, reuse and governance. Sharing has a cost too: a shared feature cannot be changed without coordinating with every consumer, so features are versioned and changes create new versions rather than altering old ones.

### Point-in-time retrieval on availability time, and keeping the stores consistent

Point-in-time retrieval is an **as-of join**: for each training example (entity $k$, decision time $t$), find the feature value of $k$ with the largest timestamp not after $t$, or, for a windowed aggregate, the events of $k$ inside $(t-W,t]$. Sorting events once by (entity, timestamp) and answering each example with two binary searches costs $O\big((E+Q)\log E\big)$ for $E$ events and $Q$ examples; distributed engines do the same by partitioning on the entity and sort-merging. The subtle part is **which timestamp**. Serving at time $t$ saw an event only if it had been ingested by $t$, so the condition is on **availability time**, not event time (the two clocks of Chapter 65): an as-of join on event time includes events that happened before $t$ but arrived after it, which no online request could have used. The difference is largest exactly where delays are long, for mobile clients that batch events while offline and for third-party data that arrives in daily files. Offline stores therefore keep both timestamps for each row, a bitemporal record, and point-in-time retrieval filters on both.

The laboratory computes a 24-hour event count for 50,000 training examples over 200,000 events, 10% of which arrive with long delays (a mean of 12 hours). Joining on event time gives a different value from what serving saw on 14.5% of examples, an average excess of 0.157 events on a mean of 3.17.

Consistency between the offline and online stores is the same problem seen from the write side. If a materialization job writes to both stores separately (a dual write), a failure between the two writes leaves them disagreeing silently, and replays can apply updates in different orders. The robust design writes each feature update once to a durable log keyed by entity, and derives both stores from the log: the online store as the latest value per key, the offline store as the full timestamped history. Both are then functions of the same ordered input, a replay rebuilds either, and the availability time of each row is the log's append time.

```python
import numpy as np, math
# Point-in-time features on availability time. Each event has an event time and an availability time
# (when the feature pipeline ingested it): usually minutes later, sometimes hours (mobile clients offline).
pt_rng = np.random.default_rng(7301)
n_ent, n_ev, n_ex = 2000, 200_000, 50_000
ev_ent = pt_rng.integers(0, n_ent, n_ev); ev_time = pt_rng.uniform(0, 30 * 24, n_ev)          # hours
lag = np.where(pt_rng.random(n_ev) < 0.9, pt_rng.exponential(0.1, n_ev), pt_rng.exponential(12.0, n_ev))
ev_avail = ev_time + lag
ex_ent = pt_rng.integers(0, n_ent, n_ex); ex_time = pt_rng.uniform(24, 30 * 24, n_ex)
def as_of_count(ent_ev, t_ev, ent_q, t_q, window=24.0):
    """Number of events of the same entity with timestamp in (t_q - window, t_q]: sort once by (entity, time),
    then two binary searches per query; O((E + Q) log E)."""
    order = np.lexsort((t_ev, ent_ev)); key = ent_ev[order] * 1e6 + t_ev[order]
    hi = np.searchsorted(key, ent_q * 1e6 + t_q, side='right')
    lo = np.searchsorted(key, ent_q * 1e6 + t_q - window, side='right')
    return hi - lo
by_event = as_of_count(ev_ent, ev_time, ex_ent, ex_time)
# What serving saw: events in the window by event time that had ALSO been ingested by the decision time.
order = np.lexsort((ev_time, ev_ent)); key = ev_ent[order] * 1e6 + ev_time[order]; av = ev_avail[order]
hi = np.searchsorted(key, ex_ent * 1e6 + ex_time, side='right'); lo = np.searchsorted(key, ex_ent * 1e6 + ex_time - 24.0, side='right')
served = np.array([(av[a:b] <= t).sum() for a, b, t in zip(lo, hi, ex_time)])
print(f"24-hour count feature: event-time join differs from what serving saw on {np.mean(by_event != served):.1%} of "
      f"examples (mean excess {np.mean(by_event - served):.3f} events, serving mean {served.mean():.2f})")
```

## Training–serving skew

**Training–serving skew** is any difference between the features a model saw in training and those it sees in serving. It is the most common reason a model that looks good offline disappoints online, and it is silent: nothing errors, the predictions are just worse. Its sources include different code paths for training and serving that disagree on edge cases (null handling, tokenization, rounding, time zones); different time semantics (training uses event time, serving uses whatever is in the store, which may lag); different data freshness (training joins values that were complete in hindsight, serving reads values that were still being updated); default values that differ; and joins that silently drop or duplicate rows in one path.

Three defences are standard. **One definition, two execution modes**: a feature is defined once (in a declarative specification or a shared library) and executed by both the batch and the online paths, with tests that the two agree on sample inputs. **Log and wait**: log the feature values actually used at serving time with each request, and build training data from those logs (Chapter 72). This eliminates skew for logged features by construction, at the cost of storage and of waiting to accumulate data for new features, which must still be backfilled. **Parity tests**: periodically recompute features offline for a sample of logged requests and compare with the logged online values; report mismatch rates and distribution distances per feature, and alert on regressions. The laboratory computes such a parity report.

A subtle variant is **leakage through current snapshots**: building training features by joining against the *current* snapshot of a dimension table (a seller's current rating, an item's current category) instead of its historical value. Slowly changing dimensions need history (a validity interval per value) so that point-in-time joins can retrieve the value as it was.

### What skew costs, to first and second order

The cost of skew can be predicted from the model. Let a logistic model have logit $z=w^\top x$ and let serving perturb one feature by $\delta$, so the logit moves by $w_j\delta$. Expanding the expected log loss to second order in the perturbation,

```math
\Delta\mathbb E[\ell]\approx w_j\thinspace\mathbb E\big[(p-y)\thinspace\delta\big]+\tfrac12w_j^2\thinspace\mathbb E\big[p(1-p)\thinspace\delta^2\big].
```

For a calibrated model $\mathbb E[p-y\mid x]=0$, so the first term vanishes whenever $\delta$ depends only on $x$, and the loss rises with the **second moment** of the perturbation: random noise and a constant shift of the same root-mean-square size cost about the same log loss. They differ in what else they break. Zero-mean noise blurs the ranking and lowers AUC while leaving the average prediction nearly unchanged. A constant shift moves every logit by the same amount, which leaves the ranking, and therefore AUC, exactly unchanged, but moves every probability in the same direction, so it is a **calibration** failure that matters wherever probabilities are consumed (Chapter 68). Large, rare perturbations, such as a unit change on a fraction of traffic, are outside the second-order regime and dominate the loss through confidently wrong predictions. A skew monitor should therefore track at least three things per feature: the mismatch rate and size from parity checks, the mean prediction (for systematic shifts), and the rank correlation of predictions with and without the logged value (for noise).

The laboratory trains a logistic model on four features (log loss 0.3773, AUC 0.8015, mean prediction 0.1808 against a label mean of 0.1800) and perturbs the most important feature in serving. Gaussian noise with standard deviation 0.5 raises log loss by 0.0148 and lowers AUC to 0.7831 with the mean prediction nearly unchanged (0.1870); a constant shift of 0.5 raises log loss by a similar 0.0162, leaves AUC at 0.8015, and moves the mean prediction to 0.2461. Substituting a default of zero on 30% of requests costs 0.0176 and lowers AUC to 0.7739. Multiplying the feature by 100 on 5% of requests, a units bug, raises log loss by 0.4573.

```python
# What training-serving skew costs. Train a logistic model on four standardized features, then serve it
# with one feature perturbed in different ways and measure log loss, AUC and the mean prediction.
sk_rng = np.random.default_rng(7302)
def sk_data(n):
    X = sk_rng.normal(size=(n, 4))
    p = 1 / (1 + np.exp(-(-2.0 + X @ np.array([1.0, 0.7, -0.5, 0.3]))))
    return X, (sk_rng.random(n) < p).astype(float)
Xtr, ytr = sk_data(200_000); Xte, yte = sk_data(200_000)
A = np.c_[np.ones(len(Xtr)), Xtr]; w = np.zeros(5)
for _ in range(30):
    q = 1 / (1 + np.exp(-A @ w)); w += np.linalg.solve(A.T @ (A * (q * (1 - q))[:, None]), A.T @ (ytr - q))
def sk_eval(X):
    p = np.clip(1 / (1 + np.exp(-(np.c_[np.ones(len(X)), X] @ w))), 1e-12, 1 - 1e-12)
    ll = -np.mean(yte * np.log(p) + (1 - yte) * np.log(1 - p))
    r = np.argsort(np.argsort(p)); pos = yte == 1
    auc = (r[pos].mean() - (pos.sum() - 1) / 2) / (~pos).sum()
    return ll, auc, p.mean()
base = sk_eval(Xte)
print(f"no skew: log loss {base[0]:.4f}, AUC {base[1]:.4f}, mean prediction {base[2]:.4f} (label mean {yte.mean():.4f})")
def perturbed(kind):
    X = Xte.copy()
    if kind == 'noise, sd 0.5': X[:, 0] += sk_rng.normal(0, 0.5, len(X))
    if kind == 'constant shift +0.5': X[:, 0] += 0.5
    if kind == 'default 0 on 30% of requests': X[sk_rng.random(len(X)) < 0.3, 0] = 0.0
    if kind == 'units x100 on 5% of requests': X[sk_rng.random(len(X)) < 0.05, 0] *= 100
    return X
for kind in ['noise, sd 0.5', 'constant shift +0.5', 'default 0 on 30% of requests', 'units x100 on 5% of requests']:
    ll, auc, m = sk_eval(perturbed(kind))
    print(f"{kind:30s}: log loss {ll:.4f} ({ll - base[0]:+.4f}), AUC {auc:.4f}, mean prediction {m:.4f}")
```

### Find the first place the two feature values disagree

A pricing model received 1,299 cents for a product at 10:00. A training job rebuilt the price as 9.99 dollars. The price changed from 1,299 to 999 cents at 09:59, but the new record only reached the serving store at 10:01. Both changes matter. If training selects by event time alone, it sees the new price early. If it also converts cents to dollars before comparing to the raw serving log, the difference mixes time and units.

First compare record identities and timestamps. For a prediction at 10:00, the latest available price is 1,299 cents. Then compare values in the unit the model consumed. If the feature contract is dollars, apply the same conversion to both paths, giving 12.99 dollars. At 10:01, when the new price becomes available, both paths should return 9.99 dollars assuming versions use that cutoff inclusively. A cache entry can still be within its time to live while holding an older source version. Log both the source's availability time and the record the model actually read.

```python
from decimal import Decimal

prices = [(958, 958, 1299), (959, 1001, 999)]

def price_at_prediction(records, cutoff):
    # The tuple is (event clock, availability clock, price in cents).
    _, _, cents = max(row for row in records if row[0] <= cutoff and row[1] <= cutoff)
    return Decimal(cents) / Decimal(100)

assert price_at_prediction(prices, 1000) == Decimal("12.99")
assert price_at_prediction(prices, 1001) == Decimal("9.99")
```

The example assumes a price was already available and uses clock labels only for ordering. For a new product, define the missing-price behavior separately and test it on both paths. For several changes with the same event time, use a unique revision number to break ties.

## Serving features online

A ranking request fetches features for one user, one context and hundreds of candidates, within a budget of perhaps 10–20 ms. **Fan-out** is the main cost: per-candidate features multiply lookups by the number of candidates. Lookups are **batched** into multi-get requests per shard, executed in parallel, and bounded by deadlines; features of the same entity are **co-located** in one row so that one lookup returns all of them. **Caching** helps for hot items (popular items are requested by many users, so their features are cached in the ranking service's memory) and for the user's own features within a session.

Because any lookup can fail or time out, every feature needs a **default value** and the model must have been trained to handle it. **Feature dropout**, randomly replacing features with their default during training, teaches the model to degrade gracefully when they are missing at serving time. For important optional feature groups, a **fallback model** trained without them can be used when they are unavailable. The policy for missing features depends on stakes: a recommendation can be served with defaults; a fraud decision missing its velocity features might fail closed or route to a more conservative policy. Missingness itself should be monitored, because a feature that is silently defaulted for 30% of requests is a production incident.

**Feature SLAs** make these expectations explicit per feature: maximum staleness, availability, latency, and the owner on call. Regional deployments raise a further question: global features (an item's worldwide popularity) must be replicated to every region, while personal features may be confined to a region by privacy rules.

## Embeddings in production: versions, compatibility, and drift

Embeddings are features with a special property: their meaning is defined only relative to the model that produced them. Two embeddings from different model versions live in different spaces, so mixing them is meaningless. This creates **compatibility constraints**. A two-tower retriever's query tower and item index must come from the same model version; a ranker that consumes a user embedding must be trained on embeddings from the version it will see in serving. Upgrading the item tower therefore requires **reindexing** the entire catalogue (a billion items may take hours of accelerator time), building the new index alongside the old one, and switching query encoder and index **atomically**, with rollback to the old pair. Systems that cannot afford full reindexing use **backward-compatible training**, which constrains the new embedding space to remain compatible with the old one, at some cost in quality.

### Why embedding versions are incompatible, and how to align them

The incompatibility is a property of the training objective, not of carelessness. A dot-product model scores $u^\top v$; for any invertible matrix $A$, the embeddings $uA$ and $vA^{-\top}$ give identical scores, so the objective determines the spaces only up to such a transformation, and with the usual regularization (or normalization) only up to a rotation. Two trainings, from different random seeds, data samples or architectures, therefore land in spaces related by an unknown, approximately orthogonal map, plus genuine differences in what they learned. Querying an index built by one version with query embeddings from another compares coordinates in unrelated bases, and retrieval collapses to chance without any error being raised.

Suppose the two embedding versions differ mainly by a shared orthogonal map $R$. This map preserves dot products when applied to both queries and items, since $RR^\top=I$. Embed the same anchor items with both versions and stack their vectors as rows of $V_{\rm old}$ and $V_{\rm new}$. Fit $R$ by minimizing $\Vert V_{\rm old}R-V_{\rm new}\Vert_F^2$. Expanding the square leaves $-2\mathop{\mathrm{tr}}\nolimits (R^\top V_{\rm old}^\top V_{\rm new})$ as the only term involving $R$, because right multiplication by an orthogonal matrix preserves each row’s length. Take a singular value decomposition $V_{\rm old}^\top V_{\rm new}=P\Sigma Q^\top$. By cyclicity of trace, the maximized term is $\mathop{\mathrm{tr}}\nolimits ((P^\top RQ)^\top\Sigma)$. Each diagonal entry of the orthogonal matrix $P^\top RQ$ is at most one, so the trace is at most the sum of the singular values. Choosing $R=PQ^\top$ attains that bound.

**Practice.** In two dimensions, all calibration anchors are multiples of $(1,0)$ and the new embedding agrees with the old on those anchors. Both the identity and the reflection that flips the second coordinate fit perfectly. They give different scores for an item pointing in the second direction when paired with new queries. More anchors help only if they add information about the unobserved directions. Check the singular values of the anchor cross-product and evaluate retrieval on held-out anchors and real queries.

Applying $R$ to every old item vector may require rebuilding or updating the index. Under the orthogonal approximation you can also map a query into the old space as $q_{\rm new}R^\top$, since its dot product with an old item equals the dot product of the original query with that item rotated into the new space. Either way, check the matched encoder and index versions together. If training changed the geometry beyond a common rotation, re-encode the corpus or train the new encoder against the older item embeddings during migration.

Backward-compatible training can support a rolling migration. For example, freeze the old item vectors and give the new query encoder an auxiliary ranking loss evaluated against those frozen vectors. Train it on its ordinary new-space objective as well. This teaches the query encoder to retrieve from the old index during the migration. Measure recall and latency for the intended version pair. Good recall with the new encoder and new index gives little evidence about how the new encoder ranks old item vectors.

The laboratory factorizes two noisy samples of the same 1,200 by 2,000 affinity matrix with 24 dimensions, each up to an arbitrary rotation, as a stand-in for two training runs. Matched query and index give recall@10 of 0.788 against the true top items; new queries against the old index give 0.014. Aligning the old index by Procrustes on 50 anchor items restores 0.742, and on 500 anchors 0.778.

```python
# Embedding versions. Two trainings of a factorization model on different samples of the same interactions
# give item and user spaces that agree only up to an (almost) orthogonal transformation. Querying the old
# index with new user vectors fails; aligning the old index by orthogonal Procrustes on anchor items restores it.
ev_rng = np.random.default_rng(7305)
n_u, n_i, d = 1200, 2000, 24
U0 = ev_rng.normal(size=(n_u, d)); V0 = ev_rng.normal(size=(n_i, d))
S = U0 @ V0.T / math.sqrt(d)                                     # true affinities
def ev_train(seed):
    r = np.random.default_rng(seed)
    obs = S + r.normal(0, 1.0, S.shape)                          # a different noisy sample of interactions
    u, s, vt = np.linalg.svd(obs, full_matrices=False)
    Q = np.linalg.qr(r.normal(size=(d, d)))[0]                   # training is identified only up to rotation
    return (u[:, :d] * np.sqrt(s[:d])) @ Q, (vt[:d].T * np.sqrt(s[:d])) @ Q
Uold, Vold = ev_train(1); Unew, Vnew = ev_train(2)
truth_top = np.argsort(-S, axis=1)[:, :10]
def recall10(Uq, Vidx, users=np.arange(0, n_u, 10)):
    top = np.argsort(-(Uq[users] @ Vidx.T), axis=1)[:, :10]
    return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(top, truth_top[users])])
print(f"new users against new index (matched bundle): recall@10 {recall10(Unew, Vnew):.3f}")
print(f"new users against old index (mixed versions): recall@10 {recall10(Unew, Vold):.3f}")
for anchors in [50, 500]:
    idx = ev_rng.choice(n_i, anchors, replace=False)
    a, _, bt = np.linalg.svd(Vold[idx].T @ Vnew[idx])          # R = argmin ||Vold[idx] R - Vnew[idx]|| over rotations
    R = a @ bt
    print(f"old index aligned by Procrustes on {anchors:3d} anchor items: recall@10 {recall10(Unew, Vold @ R):.3f}")
```

### Research on feature and embedding platforms

Feature platforms have moved toward log-based materialization with point-in-time semantics built in (the Feast and Tecton documentation describe this design), and toward pipelines in which pretrained embeddings are the features; Orr et al. (2021) describe the new problems this creates (managing embedding training data, measuring embedding quality, monitoring downstream models) and note that standard feature stores largely do not address them. Monolith (Liu et al., 2022) trains recommendation embeddings online with collision-free hash tables and synchronizes parameters to serving within minutes. Backward-compatible representation learning (Shen et al., 2020) and its successors make embedding upgrades possible without reindexing at once. These are cited from their abstracts.

**Online and offline embeddings.** Item embeddings are usually computed offline and refreshed periodically. User embeddings can be computed offline daily (cheap, stale) or online from the latest history at request time (fresh, costs a model call per request); a common hybrid combines a daily long-term embedding with a real-time sequence model. Should a user's embedding be updated after every click? Only if the updated representation measurably improves the next request's ranking enough to justify the cost; usually it is cheaper to feed the recent clicks as sequence features to the ranker, which updates the user's effective representation without recomputing an embedding.

**Embedding drift** is monitored by tracking distribution statistics (norms, mean vectors, the similarity between successive versions for the same item) and the stability of nearest neighbours. Norms often encode popularity in dot-product models; normalizing embeddings to unit length makes the score a cosine similarity and removes this effect, which may or may not be desired.

## Online learning versus online features

Online features and online learning are different mechanisms for freshness. **Online features** keep the model fixed and update its inputs in real time: the model already knows how to use "items viewed in the last ten minutes", and the value changes with every click. **Online learning** updates the model's parameters continuously from the stream of labelled examples. Online features are safer: they change in seconds without changing the function, and a bad input affects one request. Online learning adapts to genuinely new patterns (a new item's embedding, a shifted calibration) but must handle delayed and noisy labels, feedback loops, and instability, and a bad update affects every request. The usual order of preference (Chapter 68) is online features first, frequent incremental updates of selected parameters (new-item embeddings, bias terms, calibration) second, and full retraining on a gated schedule third (Chapter 75).

## Hand-engineered features and learned representations

Deep learning has not removed feature engineering; it has changed it. Neural models learn interactions and representations from raw IDs and sequences, which reduces manual crossing. But the information the model can use is still decided by what is fed to it: whether the item's real-time popularity is available, whether the user's history includes add-to-cart events, whether the query–title similarity from a strong encoder is supplied. **Gradient-boosted trees** are often better for small-to-medium tabular datasets with heterogeneous, heavy-tailed, missing-value-ridden features, train quickly, and are robust to scaling; **neural networks** are better with very large data, high-cardinality IDs, sequences, text and images, and multi-task objectives, and they integrate embeddings naturally (Chapter 74). Combinations are common: tree outputs as features for a neural model, or neural embeddings as features for trees.

For foundation models, the analogous design choices are tokenization (how text is segmented into units the model can represent, Chapter 33) and the construction of the context (what retrieved information, tools and history enter the prompt, Chapter 88). These are representation decisions in the same sense: they decide what information is available and in what form.

## A worked interview answer: features for product recommendations

Asked "what features would you use?" for an e-commerce recommender, a strong answer is organized by entity and time scale rather than as a list. For the **user**: long-term category and brand affinities from purchases (batch, daily), a long-term embedding (batch), session activity (viewed, searched and carted items in the last 30 minutes, streaming) as a sequence, recency of last purchase per category, and price sensitivity estimated from history. For the **item**: content embeddings from title and images (computed at creation), category and attributes, price and discount (fresh), stock (fresh, critical), smoothed CTR and conversion rates over several horizons (streaming and batch), return rate (batch, slow), and an ID embedding for popular items. For the **context**: surface, device, time, locale. For **user–item crosses**: similarity between the item and the session's items, whether the user viewed or bought the item or its category before, and the price relative to the user's typical spend. Then the answer adds system properties: which features are computed where, their freshness requirements, defaults for new users and items, point-in-time construction for training, and which features need parity monitoring. Finally it names risks: leakage in conversion-rate features, staleness of stock, and sensitivity of inferred attributes.

## Implementation laboratory

The laboratory demonstrates smoothing of ratio features, decayed counters, the target-encoding trap, and a training–serving parity report.

```python
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(5)

# 1. Smoothed CTR: items have true CTRs from Beta(2, 60); impressions are heavy-tailed.
n_items = 20_000
true_ctr = rng.beta(2, 60, n_items)
impressions = np.maximum(1, rng.lognormal(3, 1.5, n_items).astype(int))
clicks = rng.binomial(impressions, true_ctr)
raw = clicks / impressions
# Empirical Bayes by the method of moments: Var(raw) = Var(r) + E[r(1-r)/n].
m = raw.mean()
var_r = max(raw.var() - np.mean(m * (1 - m) / impressions), 1e-8)
strength = m * (1 - m) / var_r - 1                       # alpha + beta
alpha, beta = m * strength, (1 - m) * strength
smoothed = (clicks + alpha) / (impressions + alpha + beta)
print(f"fitted prior alpha={alpha:.2f}, beta={beta:.1f} (true 2, 60)")
top = 200
for name, score in [("raw CTR", raw), ("smoothed CTR", smoothed)]:
    chosen = np.argsort(-score)[:top]
    print(f"{name:13s}: mean true CTR of top {top} = {true_ctr[chosen].mean():.4f}, "
          f"median impressions {np.median(impressions[chosen]):.0f}")
print("oracle       : mean true CTR of top 200 =", round(np.sort(true_ctr)[-top:].mean(), 4))
```

```python
# 2. Exponentially decayed counter: incremental update equals the exact sum.
half_life = 24.0                                         # hours
lam = np.log(2) / half_life
events = np.sort(rng.uniform(0, 240, 300))
c, t_last = 0.0, 0.0
for t in events:
    c = c * np.exp(-lam * (t - t_last)) + 1.0
    t_last = t
t_query = 250.0
incremental = c * np.exp(-lam * (t_query - t_last))
exact = np.exp(-lam * (t_query - events)).sum()
print(f"decayed count at t={t_query}: incremental {incremental:.6f}, exact {exact:.6f}")
assert abs(incremental - exact) < 1e-9
```

```python
# 3. Target encoding: naive (statistics include each row's own label) vs time-ordered
# (only earlier labels), evaluated as in production on a later period. Many merchants
# with few transactions each, as in a long-tailed marketplace.
n = 60_000
merchants = rng.integers(0, 15_000, n)
merchant_risk = rng.beta(0.5, 20, 15_000)
t = np.sort(rng.uniform(0, 100, n))
y = rng.random(n) < merchant_risk[merchants]
df = pd.DataFrame({"m": merchants, "t": t, "y": y.astype(float)})
train, test = df[df.t < 70].copy(), df[df.t >= 70].copy()
prior, k = train.y.mean(), 20.0
g = train.groupby("m").y.agg(["sum", "count"])
table = (g["sum"] + k * prior) / (g["count"] + k)          # built on the training period
train["te_naive"] = table.reindex(train.m).values          # includes each row's own label
test["te_naive"] = table.reindex(test.m).fillna(prior).values
earlier = (df.groupby("m").y.cumsum() - df.y + k * prior) / (df.groupby("m").cumcount() + k)
train["te_time"], test["te_time"] = earlier[df.t < 70].values, earlier[df.t >= 70].values
for name in ["te_naive", "te_time"]:
    print(f"{name:9s} AUC on training period {roc_auc_score(train.y, train[name]):.3f}, "
          f"on later period {roc_auc_score(test.y, test[name]):.3f}")
```

```python
# 4. Training-serving parity report: logged online values vs offline recomputation.
def psi(expected, actual, bins=10):
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected) + 1e-6
    a = np.histogram(actual, edges)[0] / len(actual) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))

n = 50_000
offline = {"views_7d": rng.poisson(20, n).astype(float),
           "price": rng.lognormal(3, 0.5, n),
           "session_clicks": rng.poisson(3, n).astype(float)}
online = {"views_7d": offline["views_7d"].copy(),
          "price": offline["price"] * np.where(rng.random(n) < 0.15, 100, 1),   # 15% in cents
          "session_clicks": np.where(rng.random(n) < 0.3, 0.0, offline["session_clicks"])}  # 30% defaulted
print(f"{'feature':15s} {'mismatch rate':>13s} {'PSI':>8s}")
for f in offline:
    mismatch = np.mean(~np.isclose(offline[f], online[f]))
    print(f"{f:15s} {mismatch:13.3f} {psi(offline[f], online[f]):8.3f}")
```

Smoothing changes which items look best: ranking by raw CTR selects items with a median of three impressions and lucky clicks, whose true CTR averages 0.050, while the smoothed ranking selects items with a median of 53 impressions and a true CTR of 0.087 (the oracle, which knows the true rates, reaches 0.119). The method-of-moments prior recovers the prior mean well but underestimates its strength, a typical small-sample behaviour of moment estimates. The decayed counter's two-number incremental update matches the exact sum. The naive target encoding has an AUC of 0.98 on the training period, because each row's statistic contains its own label, and 0.56 on the later period, where it does not; a model trained on it would put far too much weight on the feature. The time-ordered encoding scores 0.56 and 0.57, an honest estimate of its production value. The parity report shows the value of row-level comparison: both corrupted features have large mismatch rates (prices logged in cents for 15% of requests, session features silently defaulted for 30%), but only the second has a population stability index above the conventional 0.2 threshold (0.66); the cents corruption moves the price distribution only to 0.14, so a distribution monitor alone would miss it.

## Interview questions with model answers

**"What is a feature store and when would you not use one?"** A system that defines features once and materializes them into an offline store with history, for point-in-time training retrieval, and an online store with latest values, for low-latency serving, plus monitoring and governance. A small team with a few models can log served features and query its databases directly; the store pays off when many models share features and consistency between training and serving is costly to maintain by hand.

**"How do you prevent training–serving skew?"** Define each feature once and execute the same logic in both paths; log the feature values used at serving and train on them; run parity tests comparing logged and recomputed values; use point-in-time joins with availability times; freeze transformation statistics from training.

**"How do you represent a categorical feature with 100 million values?"** An embedding table, sharded, trained with a sparse optimizer, with an explicit vocabulary for frequent values and hashing (possibly with multiple hash functions) for the tail, plus content features for values too rare to learn.

**"How do you handle a feature that is sometimes missing at serving time?"** Give it a default value and a missingness indicator, train with feature dropout so the model sees defaults, monitor the missing rate, and for critical features define the policy when missing (fallback model, conservative decision).

**"Why smooth a click-through-rate feature?"** Because observed rates from few impressions are dominated by noise; shrinking toward a prior with pseudo-counts gives better estimates, and providing the count lets the model weight it.

**"Should you update the user embedding after every click?"** Usually not; feed recent clicks as sequence features to the ranker, which captures the change cheaply, and refresh the long-term embedding in batch.

## Hard interview questions with worked answers

**Q1 (target encoding). "A fraud model uses merchant-level fraud rate as a feature. It has AUC 0.96 in validation and 0.82 in production. The team computed the rate over the full training period. What went wrong?"** The rate for each training example included that example's own label and labels from later transactions, so the feature encoded the answer, particularly for merchants with few transactions. In production, the current transaction's label is unknown and chargebacks arrive weeks later. Recompute the feature time-ordered, using only labels known before each transaction (respecting the chargeback delay), with smoothing toward a category prior; validate on a later period. The expected production AUC is the time-ordered validation number.

**Q2 (embedding compatibility). "After deploying a new two-tower model, retrieval quality collapses in one region only. What is your hypothesis and how do you prevent it?"** The new query encoder is live in that region while the item index there still holds embeddings from the old item tower (the index rebuild or replication lagged), so query and item vectors are in different spaces. Prevent it by making the encoder and index a single versioned release unit: build and validate the new index everywhere, then switch both atomically per region, with a compatibility check at query time (the index carries its model version and the service refuses mismatches, falling back to the old pair).

**Q3 (fan-out). "A ranker needs 40 item features for 800 candidates; the online store has a p99 of 8 ms per multi-get of 50 keys. Design the fetch path for a 20 ms budget."** Co-locate all item features in one row per item so that one key returns 40 features. Batch the 800 items into 16 multi-gets spread across shards and issue them in parallel; the request's latency is the maximum of 16 calls, whose p99 is much worse than 8 ms (Chapter 69), so hedge the slowest calls and set per-call deadlines with defaults for late items. Cache features of popular items in the ranker's memory, since a few thousand items account for most candidate slots, which removes most lookups. Precompute features of the candidate pool in retrieval when possible, and prune candidates with the light ranker before fetching the expensive features.

**Q4 (feature value). "A team wants to add 200 new features. How do you decide which to keep?"** Group them by source and cost; run grouped ablations on temporally held-out data, then online experiments for the promising groups; compare the measured gain with the full cost (fetch latency, pipeline compute, maintenance, failure risk); check for leakage in any feature with outsized importance; prefer features robust to manipulation and free of sensitive proxies. Keep the groups whose online gain justifies their cost and delete the rest, since unused features remain dependencies.

**Q5 (skew diagnosis). "A new model's AUC online matches offline, but revenue from the auction dropped. What do you check?"** Calibration. A systematic skew in a feature, such as a constant offset from a changed default or a unit change applied uniformly, moves every logit in the same direction: ranking and AUC are unchanged while every predicted probability is biased, and an auction that multiplies bids by predicted click rates misprices every impression. Compare the mean prediction with the observed rate by segment, then run a parity check on the logged feature values against an offline recomputation for the same requests, looking for features whose mismatch has a non-zero mean. Random noise in a feature shows the opposite signature: AUC falls while the mean prediction stays put.

**Q6 (freshness). "Should this feature be computed in streaming or daily batch?"** Estimate how fast the underlying signal decorrelates, from the autocorrelation of the feature's values over time, and compute the expected cost of each pipeline's staleness: with correlation $\rho(a)$ at age $a$, serving an $a$-old value adds $2(1-\rho(a))$ times the feature's variance in squared error, averaged over the pipeline's age distribution ($L+T/2$ on average for a batch every $T$ with lag $L$). Translate the error into model quality by an ablation that serves features at the candidate ages offline. If the signal's correlation time is days, a daily batch loses almost nothing; if it is minutes, a daily value is worse than none. Then compare the quality gain with the cost of building and operating the stream.

## Exercises

**Exercise 73.1.** An item has 3 clicks in 20 impressions; the prior is Beta(1, 49). What is the smoothed CTR? What would it be with 300 clicks in 2,000 impressions?

*Solution.* $(3+1)/(20+50)=0.057$; $(300+1)/(2000+50)=0.147$, close to the raw 0.15.

**Exercise 73.2.** A decayed counter with a half-life of 2 hours has value 5 at 10:00 and receives an event at 11:00. What is its value just after the event, and at 13:00?

*Solution.* $\lambda=\ln2/2$. At 11:00, $5\cdot2^{-1/2}+1\approx4.54$. At 13:00, $4.54\cdot2^{-1}=2.27$.

**Exercise 73.3.** With 50 million distinct user IDs hashed into 100 million buckets, what fraction of users share a bucket with another user?

*Solution.* $1-e^{-n/m}=1-e^{-0.5}\approx0.39$.

**Exercise 73.4.** List three ways the "price" feature could differ between training and serving.

*Solution.* Units (cents in one path, currency units in the other); timing (training joins the price at the end of the day, serving uses the price at request time, which may include a flash discount); currency conversion done in one path only; missing handling (zero in one path, null in the other); rounding.

**Exercise 73.5.** An item tower update requires reindexing 800 million items; each embedding costs 0.2 ms of accelerator time. How long does reindexing take on 64 accelerators?

*Solution.* $8\times10^8\times0.2$ ms $=1.6\times10^5$ s of accelerator time, 2,500 s on 64 accelerators, about 42 minutes, plus index building.

**Exercise 73.6.** A feature's signal has a correlation time of 12 hours. What is the expected excess squared error, in units of the feature's variance, of an hourly batch with 30 minutes of lag, and of a daily batch with 2 hours of lag?

*Solution.* With $\phi^a=e^{-a/720}$ for $a$ in minutes, average $2(1-e^{-a/720})$ over ages uniform on $[30,90]$ and $[120,1560]$. For the hourly batch $\mathbb E[e^{-a/720}]=\frac{720}{60}(e^{-30/720}-e^{-90/720})\approx0.920$, so the cost is about 0.16. For the daily batch $\frac{720}{1440}(e^{-120/720}-e^{-1560/720})\approx0.366$, so the cost is about 1.27, worse than serving the mean.

**Exercise 73.7.** Item embeddings of the old and new model differ by an exact rotation. How many anchor items are needed, in principle, to recover it in 64 dimensions, and why are more used in practice?

*Solution.* Pick 64 items whose old vectors are linearly independent. That means no one of those vectors can be obtained by combining the others. Stack the old vectors as the rows of a square matrix $V_{\rm old}$, and stack the corresponding new vectors in the same order as $V_{\rm new}$. If one exact rotation $R$ maps every old vector to its new vector, then $V_{\rm old}R=V_{\rm new}$. Independent rows make $V_{\rm old}$ invertible. Multiplying both sides on the left by its inverse gives $R=V_{\rm old}^{-1}V_{\rm new}$, so only one map fits these pairs.

Here is what goes wrong with dependent anchors. In three dimensions, suppose every anchor lies in the $xy$ plane and maps to itself. Both the identity and the map that flips the sign of the third coordinate agree with every anchor. These are both orthogonal maps, though the sign flip is a reflection. For an example with two actual rotations, take anchors only on the $x$ axis. Any angle of rotation about that axis fits all of them. Adding further anchors along that same line cannot tell you the angle. In practice the embeddings may also differ in ways no rotation can fix. Choose anchors from a variety of items, inspect whether they cover the space, and check recall on held-out queries after fitting the map.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "Feature Systems and Representation Design" contained 18 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Sparse Text Retrieval Versus Dense Embeddings.** Sparse lexical retrieval such as BM25 excels at exact token matching. Dense embeddings excel at semantic matching. Query: "GPU for deep learning" may semantically match: "NVIDIA graphics accelerator" even if exact words differ. Dense embeddings can capture that. But lexical methods may perform better for exact product identifiers such as: "RTX 5090 FE 32GB" or rare codes. Therefore many modern retrieval systems use hybrid search:

```math
\mathrm{score} = \alpha \mathrm{score}_{\text{sparse}} + \beta \mathrm{score}_{\text{dense}}
```

Neither sparse nor dense retrieval is universally better.

**User-Feature Caching.** User features are harder because there may be hundreds of millions of users. A local cache cannot contain everything. But access usually follows a skewed distribution. Some users generate many requests. An LRU-style cache may capture hot users. The benefit depends on cache hit rate:

```math
H = \frac{\text{cache hits}} {\text{total lookups}}
```

Backend load becomes approximately:

```math
\mathrm{QPS}_{\text{backend}} = (1-H)\mathrm{QPS}_{\text{total}}
```

A 90% hit rate reduces backend demand by roughly 10×.

**Feature Engineering Has Not Disappeared in Deep Learning.** Even a modern Transformer-based recommender needs decisions about which interactions to include, sequence length, time-gap representation, user context, item metadata, feature normalization, sampling, embedding freshness, and missing-value semantics. These are feature-engineering decisions, even if the model learns the final latent representation. Deep learning changes the level at which feature engineering happens. It does not eliminate representation design.

**Foundation Models as Feature Extractors.** Suppose you have an image model that produces embedding:

```math
e_{\text{img}}\in\mathbb{R}^{1024}
```

Rather than training an image model from scratch, you can use this representation as a feature for recommendation. Likewise, a language model can encode product descriptions or support tickets. This can drastically reduce data requirements. However, foundation-model embeddings add computation and dependency on model versions. They also may not align perfectly with your downstream objective.

**Amazon-Style Follow-Up: “Should We Use User Demographics?”.** You should not automatically say yes. First ask whether they improve the objective, whether they are necessary, whether policy permits their use, and whether simpler behavioral features provide the same value. Behavioral signals such as browsing and purchases often directly reflect user interest. Demographics may add little incremental value and can raise privacy or fairness issues. The correct decision should come from ablation and governance requirements.

**Amazon-Style Follow-Up: “Should We Update User Embedding After Every Click?”.** There is no universal answer. If session intent changes rapidly and embedding update is cheap, event-driven updates can improve freshness. If computing the embedding requires a large sequence model, doing it after every click may be too expensive. A hybrid architecture may maintain a cheap session state online while recomputing a richer long-term embedding periodically. A strong answer includes update cost and quality gain.

**Foundation Models and Feature Pipelines.** For a frontier model, the traditional feature store may disappear almost entirely. An LLM receives raw token IDs. But feature design still exists. The tokenizer maps text: $\mathrm{text}\rightarrow[t_1,\dots,t_L]$. Position encodings represent sequence location. Document boundaries define context. Attention masks define which tokens interact. Mixture identifiers or modality tokens may encode source information. For multimodal systems, modality-specific encoders transform images, audio, or video into token-like representations. So even end-to-end foundation models rely heavily on representation architecture.

**Feature and Model Co-Design.** An important senior-level idea is that feature representation and model architecture should be designed together. A linear model benefits from explicit crosses and normalized features. A tree model benefits from raw structured inputs and can learn thresholds. A Transformer benefits from sequences and embeddings. A two-tower model requires independently computable user/query and item representations. A cross-encoder permits arbitrary pairwise interactions but loses retrieval scalability. Therefore:

```math
\text{representation constraints} \leftrightarrow \text{model constraints}.
```

Neither should be designed independently.

**Offline Feature Leakage Through Current Snapshots.** One of the easiest mistakes is creating historical training rows and joining them with today's user profile. Suppose user is currently a premium subscriber. But six months ago they were not. If historical examples use current status, the model sees future information. A point-in-time feature store prevents this by joining: example(t) to $\text{feature-state}(t^-)$. This concept is so important that you should mention it proactively in interviews.

**Columnar Versus Row-Oriented Offline Storage.** Training often reads specific columns across many examples. Columnar formats are efficient because they allow selective column reads and compression. Online inference often retrieves all features for one entity. That is more row-oriented. Again, offline and online workloads have fundamentally different storage patterns. This justifies separate physical feature stores.

**Feature Consistency During Failover.** Suppose region A fails and requests move to region B. Region B may have slightly stale user features. Is that acceptable? For recommendation, probably. For financial risk, perhaps not. Therefore disaster recovery architecture must consider feature consistency, not only model availability.

**A Strong Interview Response to “What Features Would You Use?”.** You should avoid listing dozens of arbitrary features. Instead organize them conceptually. For a recommender: user item context interaction sequence cross features.
Then explain freshness and computation for each class. For fraud: transaction account history velocity device/network merchant graph context. This shows structured thinking rather than feature brainstorming.

**“Which Is Better: Raw Sequence or Aggregates?”.** Raw sequence preserves detail and ordering. Aggregates are cheap and stable. A Transformer over raw history can learn complex patterns but may cost much more. Aggregates such as $`\mathrm{count}_{1h}, \mathrm{mean}_{7d}, \max _{30d}`$ provide powerful summaries. A hybrid is often strongest: recent raw sequence + long-term aggregates. This is usually a better answer than choosing one absolutely.

**“Which Is Better: Embedding or One-Hot?”.** For a feature with three categories, one-hot is perfectly reasonable. For 100M user IDs, embedding is far more practical. One-hot provides no learned similarity between categories. Embeddings do. But embeddings introduce parameters and require sufficient observations to learn meaningful vectors. Cardinality and semantic structure determine the choice.

**“Which Is Better: Online or Offline Embeddings?”.** Offline embeddings are cheaper and easier to cache. Online embeddings are fresher and can condition on current context. A static product embedding should usually be offline. A dynamic search query embedding must be online. A user embedding may be hybrid. This is a straightforward example of architecture following information availability.

**“Which Is Better: Feature Store or Direct DB Access?”.** For one model and a few simple features, direct database access may be sufficient. For dozens of models, shared historical features, point-in-time joins, online serving, and repeated reuse, a feature platform becomes much more valuable. The correct answer depends on organizational and system scale. Do not introduce a feature store solely because it is fashionable.

**“Which Is Better: Learned Features or Domain Features?”.** When structured domain knowledge captures important invariances efficiently, hand-crafted features can be excellent. When raw inputs are extremely complex, learned representations dominate. In many strong production systems, both coexist. For example, fraud detection may combine: Transformer embedding of transaction sequence with number of transactions in last 10 minutes. There is no need to force one paradigm to replace the other.

**What You Should Be Able to Say Under Interview Pressure.** If the interviewer asks: “How would you design the feature layer?” A strong response sounds approximately like: “I would classify features by entity and freshness. Stable item metadata and long-term aggregates can be computed offline and materialized. Session-level behavior and velocity features need streaming updates. Request-specific interactions, such as query-item similarity, should be computed after candidate retrieval. For high-cardinality IDs I would use learned embeddings rather than one-hot encoding, but combine them with content features so new users or items have a cold-start path. The offline feature pipeline must support point-in-time joins, and the online feature store should expose the same feature semantics with low-latency batched retrieval. I would version feature definitions, track freshness and missingness, and make the model tolerant to noncritical feature failures.” That answer demonstrates model knowledge, data engineering, reliability, and serving awareness simultaneously.

## Fundamentals and follow-up

### Feature freshness and parity

**Fundamentals.** The feature is the number of clicks in the previous 24 hours. An example occurs at noon Wednesday. Does a click at 1 p.m. Wednesday belong to its feature?

**Follow-up.** The store refreshes every 15 minutes. Describe how to test whether a backfilled training feature matches the online feature.

### Worked solutions

**Fundamentals.** It lies after the prediction cutoff and is excluded. The contributing window ends at noon Wednesday under the stated feature definition.

**Follow-up.** Capture feature values and version or snapshot timestamps from online requests. Recreate each feature with the same aggregation, event and availability cutoffs, and missing-value handling. Compare recorded and rebuilt values for ordinary traffic and cases with late events or updates near a refresh boundary.

## Further reading

Heng-Tze Cheng et al., "Wide & deep learning for recommender systems" (DLRS 2016), and Ruoxi Wang et al., "DCN V2" (WWW 2021), present explicit and learned crosses. Guorui Zhou et al., "Deep interest network for click-through rate prediction" (KDD 2018), introduces attention over behaviour sequences. Kilian Weinberger et al., "Feature hashing for large scale multitask learning" (ICML 2009), analyses hashing. Daniele Micci-Barreca, "A preprocessing scheme for high-cardinality categorical attributes" (SIGKDD Explorations 2001), introduces smoothed target encoding, and Liudmila Prokhorenkova et al., "CatBoost: unbiased boosting with categorical features" (NeurIPS 2018), analyses its leakage and the ordered remedy. Yantao Shen et al., "Towards backward-compatible representation learning" (CVPR 2020), addresses embedding compatibility. The Feast and Uber Michelangelo documentation describe production feature stores. Chapter 54 covers recommender embeddings, and Chapter 11 the calibration of model outputs consumed as features. For the theory added in this edition: Peter Schönemann, "A generalized solution of the orthogonal Procrustes problem" (Psychometrika, 1966); Yantao Shen et al., "Towards backward-compatible representation learning" ([arXiv:2003.11942](https://arxiv.org/abs/2003.11942)); Laurel Orr et al., "Managing ML pipelines: feature stores and the coming wave of embedding ecosystems" ([arXiv:2108.05053](https://arxiv.org/abs/2108.05053)); and Zhuoran Liu et al., "Monolith" ([arXiv:2209.07663](https://arxiv.org/abs/2209.07663)).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D08: Recommendation and ranking systems papers](source:D08).
