# Classic system design problems, solved for machine-learning engineers

You can draw a plausible design for a rate limiter in a minute. The next question is usually harder. What happens when traffic jumps just before the counter resets, or when several servers admit requests against the same limit? For a job scheduler, ask what happens when small jobs fit but a large job has been waiting for hours. Following one request or job through the system makes those questions concrete.

The cases that follow include feeds, search, monitoring, storage and other systems you may need to design as part of a machine-learning service. For each one, try to name a promise the user can observe and an event that might break it. Then trace the requests, do the arithmetic where it changes the choice, and test the behavior at that boundary.

## Rate limiter

**Requirements.** Limit each client (user, API key, IP address, tenant) to a number of requests or tokens per time window, across a fleet of servers, with low added latency, and return a clear rejection (HTTP 429 with a retry-after hint). Limits may be tiered by plan, and a language-model API limits both requests and tokens per minute.

**Algorithms.** A **token bucket** holds up to $B$ tokens and refills at rate $r$ per second; each request consumes tokens and is rejected if not enough remain. It permits bursts up to $B$ while bounding the long-run rate to $r$, and needs only two numbers per client (token count and last refill time), updated lazily on each request: $\text{tokens}\leftarrow\min\big(B,\ \text{tokens}+r\thinspace(t-t_{\text{last}})\big)$. A **leaky bucket** processes requests at a constant rate from a queue, smoothing bursts. A **fixed-window counter** counts requests per calendar window; it is simple but allows twice the limit around a window boundary (the end of one window and the start of the next). A **sliding-window log** stores the timestamp of every request in the window, which is exact and memory-hungry. A **sliding-window counter** approximates it by weighting the previous window's count by the fraction of it still inside the sliding window, $\text{count}\approx c_{\text{current}}+c_{\text{previous}}\cdot(1-\text{elapsed}/W)$, which is accurate when traffic is roughly uniform within windows. Token buckets are the most common choice.

**Distributed design.** Counters must be shared across the servers that handle a client's requests. A central in-memory store (Redis) partitioned by client key holds buckets, and each check is an atomic read–modify–write, implemented as a server-side script so that concurrent requests cannot both pass on the last token. The added latency is one round trip, about a millisecond. To avoid that round trip, servers can keep local buckets with a share of the limit and synchronize periodically, accepting small overshoot. If the limiter's store is unavailable, the system must choose to fail open (allow traffic, protecting availability) or fail closed (reject, protecting the backend); the choice depends on whether the limit protects capacity or enforces a contract.

**Machine-learning angle.** Language-model APIs limit tokens, but the number of output tokens is unknown when the request arrives. A common approach reserves the requested maximum output tokens at admission and refunds the unused part at completion. Rate limiting is also the first line of defence against model extraction and abuse, and adaptive limits driven by an abuse model (Chapter 81) tighten limits for suspicious clients.

**Theory: what a token bucket guarantees, and what a distributed limit costs.** A token bucket with rate $r$ and capacity $B$ admits, in any interval of length $\tau$, at most

```math
A(\tau)\le B+r\tau
```

requests: the bucket holds at most $B$ tokens at the start of the interval and gains $r\tau$ during it. In the language of network calculus (Le Boudec and Thiran, 2001), the admitted traffic has the **arrival curve** $B+r\tau$, the $(\sigma,\rho)$ envelope with $\sigma=B$ and $\rho=r$. The envelope is what makes rate limits useful for capacity planning. If a backend serves at rate at least $R$ after a latency of at most $T$ (a service curve $R(t-T)^+$) and the sum of the admitted envelopes satisfies $\sum_ir_i\le R$, then the backend's queue never exceeds $\sum_iB_i+T\sum_ir_i$ and no request waits longer than $T+\sum_iB_i/R$, whatever the clients do within their limits. Burst sizes, not only rates, therefore determine worst-case latency downstream. The **generic cell rate algorithm** can implement a bucket with one timestamp per client. Assume unit-cost requests, positive rate $r$ and integer capacity $B\ge1$. Let $I=1/r$ be the time to refill one token. Store a theoretical arrival time $\mathrm{TAT}$, initially the time of the first request. At time $t$, accept if $\mathrm{TAT}\le t+(B-1)I$, then set $\mathrm{TAT}=\max(\mathrm{TAT},t)+I$. On rejection keep the old timestamp. The time debt $\max(\mathrm{TAT}-t,0)$ corresponds to already consumed tokens that have yet to refill. Requiring at least one free token gives the $(B-1)I$ allowance. For $B=3$, a cold burst of three at time zero is accepted. Before the fourth request, $\mathrm{TAT}=3I$, which exceeds the allowance of $2I$, so the fourth is rejected. A shared implementation must update the timestamp atomically for each client. The original definition measures the same tolerance in time rather than cells. [ITU-T I.371, Traffic control and congestion control](https://www.itu.int/rec/T-REC-I.371-200403-I/en).

Suppose servers use stale global counts but accurate local counts, and each synchronization makes all admissions visible to every server. If admissions reach the limit between two synchronizations, additional admissions before the next synchronization are bounded by the actual arrivals during that one interval. With mean arrival rate $\lambda$ and sync period $\Delta$, $\lambda\Delta$ is an expected count for a fixed interval under a constant rate. It does not bound a burst. To give a worst-case bound, enforce an arrival envelope or a maximum amount of unreported allowance. Splitting a limit into fixed local shares avoids overshoot but can reject traffic when one server runs out before others. A central token lease can preserve the total limit if granted but unused tokens are counted against it. If leases can overlap after a failover, account for the maximum outstanding allowance per server and fence old leases.

The laboratory checks the envelope on 100 seconds of traffic with two bursts: the most requests a bucket with $r=10$ and $B=20$ admits in any 0.5, 1, 5 and 20 s window are 24, 29, 66 and 210, against bounds of 25, 30, 70 and 220. For a limit of 1,000 requests per second under 3,000 arrivals per second, a single server never overshoots; ten servers that synchronize every 10 ms overshoot by 1.3% on average and 3.0% at worst (the bound $\lambda\Delta/L$ is 3%); synchronizing every 100 ms gives 20.6% on average and 30.5% at worst for ten servers and 21.4% and 29.1% for fifty, close to the 30% bound in both cases.

```python
import numpy as np, math
# (1) A token bucket (rate r, burst B) admits at most B + r*tau requests in any window of length tau.
rl_rng = np.random.default_rng(7101)
def rl_bucket(times, r, B):
    tokens, last, ok = B, 0.0, []
    for t in times:
        tokens = min(B, tokens + r * (t - last)); last = t
        ok.append(tokens >= 1)
        if ok[-1]: tokens -= 1
    return np.array(ok)
r, B = 10.0, 20.0
times = np.sort(np.concatenate([rl_rng.uniform(0, 100, 900), rl_rng.uniform(30, 31, 200), rl_rng.uniform(70, 72, 300)]))
adm = times[rl_bucket(times, r, B)]
for tau in [0.5, 1.0, 5.0, 20.0]:
    worst = max(np.searchsorted(adm, s + tau, 'left') - i for i, s in enumerate(adm))
    print(f"window {tau:4.1f} s: most admitted {worst:3d}, bound B + r*tau = {B + r * tau:.0f}")
# (2) A global limit of L requests per 1 s window enforced by m servers that share counts every delta s.
def rl_distributed(m, delta, L=1000, rate=3000.0, T=50):
    over = []
    for w in range(T):
        arrivals = np.sort(rl_rng.uniform(0, 1, rl_rng.poisson(rate)))
        server = rl_rng.integers(0, m, len(arrivals))
        known, local, admitted, next_sync = 0, np.zeros(m, int), 0, delta
        for t, s in zip(arrivals, server):
            while t >= next_sync:                      # every server learns the global count
                known += local.sum(); local[:] = 0; next_sync += delta
            if known + local[s] < L:
                local[s] += 1; admitted += 1
        over.append(admitted / L - 1)
    return np.mean(over), np.max(over)
for m, delta in [(1, 0.1), (10, 0.01), (10, 0.1), (50, 0.1)]:
    mean_o, max_o = rl_distributed(m, delta)
    print(f"{m:2d} servers, sync every {delta*1000:4.0f} ms: mean overshoot {mean_o:6.1%}, worst {max_o:6.1%}")
```

## Unique ID generation

**Requirements.** Generate unique 64-bit identifiers at high rate on many machines, roughly sortable by time, without coordination on each request.

**Design.** The **Snowflake** layout uses 1 sign bit, 41 bits of milliseconds since a custom epoch (about 69 years), 10 bits of machine identifier (1,024 machines), and 12 bits of sequence number within the millisecond (4,096 identifiers per millisecond per machine). Identifiers are unique as long as machine identifiers are unique (assigned through a coordination service) and clocks never move backward; a generator that observes its clock going backward must wait or refuse. Identifiers sort by time across machines only to within clock skew. **UUIDs** (128-bit random, or time-ordered variants such as UUIDv7) need no coordination at all and are larger. Sequential database identifiers are simple but make the database a bottleneck and leak business volume.

**Machine-learning angle.** Event identifiers make at-least-once pipelines idempotent (Chapter 70), and request identifiers join a served prediction to its later outcome; both should be generated once, at the source, and propagated.

**Theory: how many random identifiers before a collision?** Identifiers drawn uniformly from $2^b$ values collide by the birthday argument. The probability that $n$ draws are all distinct is $\prod_{i< n}(1-i/2^b)\approx\exp\big(-n(n-1)/2^{b+1}\big)$, so

```math
P(\text{collision})\approx1-\exp\left(-\frac{n^2}{2^{b+1}}\right),
```

and collisions become likely near $n\approx2^{b/2}$. For 64-bit random identifiers this is $1-e^{-n^2/2^{65}}$: one billion identifiers collide with probability 0.0267 and ten billion with probability 0.933, so 64 random bits are not enough for event identifiers at web scale, which is one reason Snowflake-style layouts derive uniqueness from machine and sequence fields rather than from randomness. A version-4 UUID has 122 random bits, and $10^{12}$ of them collide with probability $9.4\times10^{-14}$. The laboratory checks the formula with 20,000 identifiers of 28 bits: predicted 0.525, simulated 0.532 over 3,000 trials (standard error about 0.009).

```python
# Birthday bound: n random b-bit identifiers collide with probability about 1 - exp(-n^2 / 2^(b+1)).
id_rng = np.random.default_rng(7102)
def id_collision(n, b): return -math.expm1(-n * n / 2 ** (b + 1))
for n, b in [(10**9, 64), (10**10, 64), (10**12, 122)]:
    print(f"{n:.0e} random {b}-bit ids: P(collision) = {id_collision(n, b):.2e}")
trials, n, b = 3000, 20_000, 28
sim = np.mean([len(np.unique(id_rng.integers(0, 2**b, n, dtype=np.uint64))) < n for _ in range(trials)])
print(f"check with {n} ids of {b} bits: formula {id_collision(n, b):.3f}, simulated {sim:.3f}")
```

## URL shortener

**Requirements.** Create a short alias for a long URL and redirect requests for the alias; optionally custom aliases, expiry and click analytics. Reads vastly outnumber writes.

**Estimates.** With 100 million new URLs per month (about 40 per second) and a 100:1 read ratio (about 4,000 redirects per second on average), five years of data is 6 billion records of perhaps 500 bytes, 3 TB. Seven base-62 characters give $62^7\approx3.5\times10^{12}$ aliases, ample.

**Design.** Generate an alias by encoding a unique 64-bit identifier in base 62, or by hashing the URL and taking a prefix (which requires collision handling). Store the mapping in a partitioned key–value store keyed by alias. Redirects read through a cache (popular links are heavily skewed) and return HTTP 301 (permanent, cached by browsers, which loses analytics) or 302 (temporary, every click reaches the service). Click events go to a log for asynchronous analytics. The hard parts are modest: avoiding collisions, preventing enumeration of aliases (use non-sequential encodings), and abuse, since shorteners are used to disguise malicious links, which is where a URL-classification model enters.

## Distributed key–value store

**Requirements.** `put(key, value)` and `get(key)` with high availability, horizontal scalability, tunable consistency, and low latency.

**Design.** This is the Dynamo design assembled in Chapter 70. Keys are placed by consistent hashing with virtual nodes, each key replicated on the next $n$ distinct nodes clockwise. Writes go to $w$ replicas and reads to $r$; with $r+w>n$ reads see the latest acknowledged write. Each node stores data in an LSM tree with a write-ahead log. Conflicting concurrent writes are detected with version vectors and resolved by the application or by last-writer-wins. Temporarily failed nodes are covered by **hinted handoff** (a neighbour accepts writes on the failed node's behalf and forwards them on recovery); permanently diverged replicas are reconciled by anti-entropy with Merkle trees. Membership and failure detection spread by gossip. The interview depth usually lies in the consistency trade-off (what $n$, $w$, $r$ to choose for a feature store versus a shopping cart), in hot keys, and in what happens during a network partition.

## Web crawler

**Requirements.** Download billions of web pages, respect robots.txt and per-host politeness, avoid duplicates and traps, revisit pages according to how often they change, and store content for indexing or for a pretraining corpus.

**Estimates.** One billion pages per month is about 400 pages per second; at an average of 500 KB per page (HTML plus resources, if fetched), that is 200 MB/s of download and 500 TB per month of raw storage before compression and deduplication.

**Design.** The **URL frontier** decides what to fetch next. The Mercator design separates two concerns: front queues order URLs by priority (page importance, estimated change rate, freshness need), and back queues each hold URLs of a single host, with a heap of the next time each host may be contacted, so that no host receives more than, say, one request per few seconds. Fetcher workers take a ready host, fetch one URL, and return the host to the heap. A local **DNS cache** avoids making DNS the bottleneck. Fetched pages are parsed for links, which are normalized (scheme, case, trailing slashes, session parameters removed), filtered (robots.txt, blocked domains, spam), and checked against a seen-URL set, a Bloom filter or a partitioned key–value store, before entering the frontier. Content is stored in object storage with metadata.

**Deep dives.** **Duplicate content** is pervasive (mirrors, syndication, boilerplate). Exact duplicates are found by content hashes; near-duplicates by **SimHash** (a 64-bit fingerprint in which similar documents differ in few bits; documents within a Hamming distance of about 3 are treated as near-duplicates, as in Manku et al.'s web-scale study) or by **MinHash** with locality-sensitive hashing, which estimates the Jaccard similarity of shingle sets: with $b$ bands of $r$ hash values, a pair with similarity $s$ becomes a candidate with probability $1-(1-s^r)^b$, an S-curve whose threshold is tuned by $b$ and $r$. **Traps** (infinite calendars, session-ID loops) are limited by maximum depth and URL length and by per-host page budgets. **Recrawl scheduling** treats each page's changes as a Poisson process with rate $\lambda$ estimated from past visits; revisiting proportionally to change rate is not optimal under a fixed budget, because very fast-changing pages are stale soon after any visit, and allocating budget to maximize expected freshness favours pages with moderate change rates (Cho and Garcia-Molina). The crawler is partitioned by host hash, so politeness state for a host lives on one worker.

**Machine-learning angle.** For pretraining, the crawler is the start of the data pipeline (Chapter 90): page-quality classifiers prioritize the frontier, language identification and quality filtering run after extraction, near-duplicate removal at corpus scale uses MinHash LSH, and provenance and opt-out signals (robots.txt directives for AI crawlers, removal requests) must be recorded per document so that they can be honoured later.

**Theory: the freshness-optimal crawl schedule.** Model each page $i$ as changing at the times of a Poisson process with rate $\lambda_i$ and revisit it at a fixed frequency $f_i$ (every $1/f_i$ days). Between visits, the stored copy is fresh until the first change; averaging the probability $e^{-\lambda_it}$ over an interval of length $1/f_i$ gives the fraction of time the copy is fresh,

```math
F(\lambda_i,f_i)=\frac{f_i}{\lambda_i}\Big(1-e^{-\lambda_i/f_i}\Big).
```

The crawler maximizes $\sum_iF(\lambda_i,f_i)$ subject to a budget $\sum_if_i=C$. Because $F$ is concave in $f$, the Lagrange conditions are necessary and sufficient: at the optimum every revisited page has the same marginal freshness per visit, $\partial F/\partial f_i=\mu$, and a page is not revisited at all if even its first visits are worth less than $\mu$. The derivative falls from $1/\lambda_i$ at $f\to0$ to zero, so pages that change faster than $1/\mu$ get **no** visits: a page that changes many times a day is stale almost immediately after any visit, so visits spent on it buy little freshness. This is the result of Cho and Garcia-Molina (2003), and it contradicts the intuition of revisiting in proportion to the change rate, which spends the budget exactly where it buys least. Uniform revisiting is better than proportional and close to optimal for many change-rate distributions.

The laboratory solves the problem for 1,000 pages with change rates log-uniform between 0.01 and 10 per day and a budget of 1,000 visits per day. Uniform revisiting gives a mean freshness of 0.719, proportional revisiting 0.542, and the Lagrangian optimum 0.756. The optimum gives the 10% fastest-changing pages 10.7% of the budget and never revisits 4.1% of pages, all of them changing more than 7.29 times per day. Real crawlers also weight pages by importance (the objective becomes $\sum_iw_iF_i$, so the cut-off on the change rate is lower for less important pages, which are dropped first) and estimate $\lambda_i$ from past visits, which is itself biased because a visit only reveals whether the page changed, not how often.

```python
# Crawl budget: page i changes as a Poisson process with rate lam_i and is revisited every 1/f_i days.
# Its expected freshness is F(lam, f) = (f/lam) * (1 - exp(-lam/f)). Maximize sum F subject to sum f = budget.
cr_rng = np.random.default_rng(7103)
cr_lam = np.exp(cr_rng.uniform(np.log(0.01), np.log(10.0), 1000))   # changes per day, log-uniform
cr_budget = 1000.0                                                   # page visits per day
def cr_fresh(lam, f):
    f = np.maximum(f, 1e-12)
    return f / lam * -np.expm1(-lam / f)
def cr_dF(lam, f):                                                   # derivative of F with respect to f
    x = lam / f
    return (-np.expm1(-x) - x * np.exp(-x)) / lam
def cr_optimal(lam, budget):
    def alloc(mu):                         # f_i with dF/df = mu; dF/df falls from 1/lam (f -> 0) to 0, so
        lo = np.full_like(lam, 1e-9)       # pages with 1/lam <= mu get no visits at all
        hi = np.full_like(lam, 1e6)
        for _ in range(100):
            mid = np.sqrt(lo * hi); up = cr_dF(lam, mid) > mu
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        return np.where(1 / lam <= mu, 0.0, lo)
    lo, hi = 1e-8, 1e3
    for _ in range(60):                    # bisect on the Lagrange multiplier mu
        mu = math.sqrt(lo * hi)
        lo, hi = (mu, hi) if alloc(mu).sum() > budget else (lo, mu)
    return alloc(hi)
uniform = np.full_like(cr_lam, cr_budget / len(cr_lam))
proportional = cr_budget * cr_lam / cr_lam.sum()
optimal = cr_optimal(cr_lam, cr_budget)
for name, f in [("uniform", uniform), ("proportional to change rate", proportional), ("optimal (Lagrange)", optimal)]:
    print(f"{name:28s}: mean freshness {cr_fresh(cr_lam, f).mean():.3f}, visits {f.sum():.0f}")
fast = cr_lam > np.quantile(cr_lam, 0.9)
print(f"optimal policy: share of budget to the 10% fastest-changing pages {optimal[fast].sum() / cr_budget:.3f}; "
      f"pages never revisited {np.mean(optimal == 0):.3f} (all with change rate above {cr_lam[optimal == 0].min():.2f}/day)")
```

## News feed

**Requirements.** Users follow others and see a feed of recent posts from those they follow, ranked; new posts appear within seconds to minutes; the feed loads in under 200 ms.

**Estimates.** With 500 million daily users, each loading the feed 10 times, there are $5\times10^9$ feed reads per day, about 58,000 per second on average. With 100 million posts per day and an average of 300 followers, fan-out on write would perform $3\times10^{10}$ inbox insertions per day.

**Design.** Two strategies exist. **Fan-out on write** (push) inserts each new post into the precomputed inbox of every follower; reads are cheap, but a post by an account with 100 million followers triggers 100 million writes, and much of the work is wasted on inactive followers. **Fan-out on read** (pull) gathers recent posts from all followed accounts at read time; writes are cheap, reads are expensive for users who follow many accounts. The standard answer is a **hybrid**: push for ordinary authors, pull for accounts with very many followers, merged at read time. Inboxes hold post identifiers (not content) in an in-memory store, trimmed to a few hundred entries; post content and author data are fetched in batches and cached.

**Ranking.** A modern feed is not chronological. The inbox and pulled posts form a candidate set, often augmented with recommended posts from accounts the user does not follow, and a ranking model orders them by predicted engagement and long-term value, followed by a re-ranker for diversity and policy (Chapter 78). The classic feed design thus becomes the retrieval stage of a recommendation system.

**Theory: where the hybrid threshold comes from.** It is tempting to say that push is expensive for accounts with many followers, but the cost per follower does not depend on the follower count. Let an author post $p$ times per day and have $f$ followers, of whom a fraction $\alpha$ are active and load their feeds $R$ times per day. Push costs $p\thinspace f\thinspace c_w$ per day (one inbox write per follower per post); pull costs $\alpha\thinspace f\thinspace R\thinspace c_r$ (each active follower's feed load reads the author's recent posts). Push is cheaper exactly when

```math
p\thinspace c_w< \alpha\thinspace R\thinspace c_r ,
```

a condition on posting and reading rates, not on $f$. Push wins for authors who post rarely relative to how often their followers read, and loses for prolific authors and for audiences that are mostly inactive. What $f$ controls is **latency and burstiness**: a pushed post reaches its last follower after $f/W$ seconds when the fan-out tier sustains $W$ inbox writes per second, and a single post by a very large account is a write burst that competes with every other author's delivery. The follower-count threshold of the hybrid design is therefore a delivery-time and peak-load bound, $f^\ast\approx W\thinspace t_{\max}$, while the per-author push-or-pull choice can additionally use the rate condition above.

The laboratory samples one million ordinary authors with Pareto-distributed follower counts (median 56) and adds 100 accounts with between 10 million and 200 million followers posting five times a day. Pure push needs 376,348 inbox writes per second on average, and one post by the largest account takes 198 s to deliver at a million writes per second. Pulling only for the 100 largest accounts removes 99.3% of push writes, because their posts dominate the fan-out volume, and leaves a slowest push delivery of 5.92 s; moving the threshold down to $10^5$ followers (225 authors, 0.0225% of all) removes 99.4% and brings the slowest delivery to 0.10 s.

```python
# Feed fan-out. Push costs one inbox write per follower per post; pull costs one read of the author's
# recent posts per active follower per feed load. Push is cheaper for an author exactly when
# posts_per_day * c_write < active_share * loads_per_day * c_read, whatever the follower count; the follower
# count instead sets how long one post takes to deliver and how large a write burst it causes.
ff_rng = np.random.default_rng(7104)
ordinary = np.minimum((ff_rng.pareto(1.1, 1_000_000) + 1) * 30, 1e7)        # 1M ordinary authors
celebs = np.exp(ff_rng.uniform(np.log(1e7), np.log(2e8), 100))              # 100 very large accounts
ff_followers = np.concatenate([ordinary, celebs]).astype(np.int64)
ff_posts = np.concatenate([ff_rng.gamma(0.5, 2.0, ordinary.size), np.full(100, 5.0)])   # posts per day
writes_per_day = (ff_followers * ff_posts).sum()
print(f"authors {ff_followers.size:,}; median followers {np.median(ff_followers):.0f}, mean {ff_followers.mean():.0f}, "
      f"largest {ff_followers.max():,}; pure push: {writes_per_day / 86400:,.0f} inbox writes/s on average")
W = 1e6                                                    # inbox writes per second the fan-out tier sustains
print(f"one post by the largest account, pushed at {W:.0e} writes/s: {ff_followers.max() / W:.0f} s to deliver")
for cutoff in [1e5, 1e6, 1e7]:
    big = ff_followers >= cutoff
    share = (ff_followers[big] * ff_posts[big]).sum() / writes_per_day
    print(f"pull for authors with >= {cutoff:.0e} followers: {big.sum():5d} authors ({big.mean():.4%}), {share:5.1%} of push "
          f"writes removed, slowest remaining push {ff_followers[~big].max() / W:5.2f} s")
```

## Chat and messaging

**Requirements.** One-to-one and group messages delivered in real time when the recipient is online and on reconnection when offline, in order within a conversation, with read receipts and presence; message history is stored durably.

**Estimates.** With 100 million concurrent connections and 100,000 persistent connections per gateway server, about 1,000 connection servers are needed. With 50 billion messages per day of 200 bytes, storage grows by 10 TB per day.

**Design.** Clients hold persistent connections (WebSockets) to **gateway servers**, and a session registry maps each online user to their gateway. Sending a message: the sender's gateway passes it to a **chat service**, which assigns a per-conversation sequence number, writes it durably to a message store (a wide-column store keyed by conversation and sequence number suits the access pattern "recent messages of a conversation"), and routes it to recipients' gateways through the session registry, or to a push-notification service if they are offline. Ordering within a conversation comes from the sequence number assigned by a single owner of the conversation (the conversation is partitioned to one chat-service shard); clients reorder by sequence and detect gaps. Delivery is at-least-once with client-side deduplication by message identifier. Group messages fan out to members; very large groups fan out on read. Presence is a soft state updated by heartbeats and propagated lazily, since exact presence is expensive and rarely needed. End-to-end encryption, if required, means the server stores ciphertext and cannot use content for server-side features.

**Machine-learning angle.** Spam and abuse detection on messages, notification ranking, and smart replies run alongside, subject to the encryption and privacy constraints.

## Notification system

**Requirements.** Send push, email and SMS notifications triggered by events or campaigns, respecting user preferences, quiet hours and frequency caps, without duplicates, with delivery tracking.

**Design.** Producers emit notification requests to a log. A **notification service** validates them, looks up preferences and device tokens, deduplicates (by an idempotency key per logical notification), applies frequency caps and quiet hours, and enqueues per-channel messages to workers that call external providers (APNs, FCM, email and SMS gateways) with retries, backoff, and per-provider rate limits. Delivery, open and click events flow back for analytics. Priorities separate time-critical messages (security codes) from bulk ones, with separate queues so that a large campaign cannot delay a login code.

**Machine-learning angle.** Notifications are a ranking and decision problem in disguise: which of many candidate notifications to send, when, and whether to send at all. The decision weighs the predicted probability of a valuable action against the probability of the user disabling notifications or uninstalling, a long-term cost. Volume controls should be learned and evaluated with long-term holdouts, because sending more notifications often raises short-term engagement while eroding the channel (Chapter 96).

## Search autocomplete

**Requirements.** As a user types, suggest the top completions for the prefix within about 50 ms per keystroke, based on popularity, freshness and the user's context.

**Design.** Aggregate query logs offline (hourly or daily) into counts per query with time decay, and build a trie in which each node stores the precomputed top $k$ completions of its prefix, so a lookup is a walk down the prefix followed by reading a list. The trie is built offline, serialized, and loaded into memory on serving replicas, sharded by prefix range if large. Clients debounce keystrokes and cache results; the server caches popular prefixes. Freshness for trending queries comes from a fast path, a streaming count of recent queries (a Count-Min sketch with a heap) whose top completions are blended with the trie's. Filters remove offensive, dangerous or legally restricted suggestions, which is a policy decision implemented outside the popularity model.

**Machine-learning angle.** Production autocomplete re-ranks candidates retrieved from the trie with a model that uses the prefix, the user's history and location, and the time, trained to predict the selected completion. Evaluation uses offline metrics such as mean reciprocal rank of the eventually issued query and keystrokes saved, and online experiments.

## Top-K and trending items

**Requirements.** Report the most frequent items (queries, hashtags, products) over sliding windows of minutes to hours, across a distributed stream, with bounded memory.

**Design.** Exact counting of all items is too expensive when the item space is huge, but the heavy hitters can be tracked approximately. Each stream processor maintains a **Count-Min sketch** for counts and a min-heap of the current top candidates: for each item, update the sketch, estimate its count, and insert it into the heap if the estimate exceeds the heap's minimum. Sketches from different processors merge by addition, so a second stage combines partial results. Sliding windows are implemented as a ring of per-minute sketches, adding the newest and subtracting or discarding the oldest. "Trending" is not the same as "frequent": a trending score compares the current rate to a baseline, for example the ratio of the last hour's count to the expected count from the previous week at the same hour, with smoothing for small counts, so that perennially popular items do not dominate.

**Theory: deterministic heavy-hitter summaries.** Count-Min gives a probabilistic overestimate bounded by $\epsilon N$ with $w=e/\epsilon$ counters per row (Chapter 70). Two deterministic summaries do better for top-$`K`$ with the same memory. **Misra–Gries** (1982) keeps at most $k$ counters: an arriving item increments its counter, takes a free counter if there is one, and otherwise decrements every counter by one (deleting zeros). Each decrement step removes $k+1$ units of count (the $k$ counters and the arriving item), and there can be at most $N/(k+1)$ such steps, so every item's count is underestimated by at most $N/(k+1)$, and every item with frequency above $N/(k+1)$ keeps a counter. **SpaceSaving** (Metwally, Agrawal and El Abbadi, 2005) instead replaces the smallest counter with the arriving item and increments it; the replaced value is an upper bound on the newcomer's earlier count, so estimates overcount by at most the minimum counter, which is at most $N/k$, and every item with frequency above $N/k$ is in the summary. Both summaries are mergeable (with a correction step), which is what a two-stage distributed top-$`K`$ needs. On a skewed stream SpaceSaving's error on the true heavy hitters is far below its bound, because heavy items enter early and are never evicted.

The laboratory runs 200,000 Zipf-distributed items with 200 counters. On the 20 most frequent items Misra–Gries undercounts by at most 768 (bound 995), SpaceSaving overcounts by at most 18 (bound 1,000), and a Count-Min sketch with the same 200 counters (4 rows of 50) overcounts by up to 2,626. All 14 items above $N/k$ are kept by both deterministic summaries.

```python
# Heavy hitters with k counters: Misra-Gries (undercounts by at most N/(k+1)) and SpaceSaving
# (overcounts by at most N/k), against a Count-Min sketch using the same number of counters.
hh_rng = np.random.default_rng(7105)
hh_stream = (hh_rng.zipf(1.1, 200_000) - 1) % 100_000
hh_N, hh_k = len(hh_stream), 200
hh_true = np.bincount(hh_stream, minlength=100_000)
def misra_gries(stream, k):
    c = {}
    for x in stream:
        if x in c: c[x] += 1
        elif len(c) < k: c[x] = 1
        else:
            for y in list(c):
                c[y] -= 1
                if c[y] == 0: del c[y]
    return c
def space_saving(stream, k):
    c = {}
    for x in stream:
        if x in c: c[x] += 1
        elif len(c) < k: c[x] = 1
        else:
            y = min(c, key=c.get); c[x] = c.pop(y) + 1
    return c
mg, ss = misra_gries(hh_stream, hh_k), space_saving(hh_stream, hh_k)
d, w = 4, hh_k // 4
salts = hh_rng.integers(1, 2**31 - 1, (d, 2))
cm = np.zeros((d, w), np.int64)
for row, (a, b) in enumerate(salts):
    np.add.at(cm[row], (a * hh_stream + b) % 2147483647 % w, 1)
top = np.argsort(-hh_true)[:20]
cm_est = np.array([min(cm[r, (a * x + b) % 2147483647 % w] for r, (a, b) in enumerate(salts)) for x in top])
mg_err = np.array([hh_true[x] - mg.get(x, 0) for x in top]); ss_err = np.array([ss.get(x, 0) - hh_true[x] for x in top])
print(f"N={hh_N}, k={hh_k} counters; top-20 items: Misra-Gries undercount max {mg_err.max()} (bound N/(k+1) = {hh_N // (hh_k + 1)}), "
      f"SpaceSaving overcount max {ss_err.max()} (bound N/k = {hh_N // hh_k}), Count-Min {d}x{w} overcount max {(cm_est - hh_true[top]).max()}")
heavy = set(np.flatnonzero(hh_true > hh_N / hh_k))
print(f"items above N/k: {len(heavy)}; all kept by SpaceSaving: {heavy <= set(ss)}; by Misra-Gries: {heavy <= set(mg)}")
```

## Distributed job scheduler for an accelerator cluster

**Requirements.** Many teams submit training, evaluation and inference jobs to a shared cluster of thousands of accelerators. The scheduler must allocate resources fairly by quotas and priorities, place multi-node jobs on well-connected machines, preempt low-priority work for urgent work, and recover from failures, with high utilization.

**Design.** Jobs specify resources (accelerator type and count, CPU, memory), priority, and whether they are preemptible. A **queue manager** orders pending jobs by priority and fair share. Large training jobs need **gang scheduling**: all of their workers must start together, because a partial allocation wastes resources while waiting. Placement is **topology-aware**: workers that communicate heavily (a tensor-parallel group) should share a server's high-bandwidth interconnect, and a data-parallel group should sit under as few network switches as possible (Chapter 98). Fairness across teams can follow quotas with borrowing (idle quota is lent and reclaimed by preemption) or **dominant resource fairness**, which equalizes each user's share of their most demanded resource. Preempted jobs must checkpoint and resume, so the scheduler gives them a grace period and the training framework must checkpoint frequently. A control plane with a consistent store holds job state; node agents report health; failed nodes are drained and their jobs restarted from checkpoints.

**Deep dives.** **Fragmentation**: if 8-accelerator servers are partially occupied by small jobs, a 64-accelerator job may wait despite enough free accelerators in total; bin-packing small jobs together and reserving whole servers for large jobs reduces this. **Head-of-line blocking**: a large job waiting for resources should not block smaller ones indefinitely, but backfilling small jobs can starve the large one; reservations with backfill (a small job may run only if it finishes before the large job's reserved start) resolve this. **Utilization metrics** should distinguish allocation (accelerators assigned) from useful work (model FLOPs utilization), since an allocated but stalled job wastes the same money. Chapter 99 extends this into a research-compute platform.

### Fit a small job before a reserved start

**Interview prompt.** One machine has eight accelerators. Four are busy until 10:20 and four are idle at 10:00. A high-priority training job needs all eight together and has the 10:20 slot reserved. Three other jobs are queued. Can any of them run now?

| Job | Accelerators needed | Maximum run time | Time to release the allocation | Ready to release if started at 10:00 |
| --- | ---: | ---: | ---: | --- |
| A | 4 | 17 min | 2 min | 10:19 |
| B | 4 | 19 min | 2 min | 10:21 |
| C | 5 | 7 min | 2 min | 10:09 |

Job A fits. With four idle accelerators it can start immediately, run for 17 minutes, and release the allocation two minutes later. Job B can start but could still hold its allocation at 10:20. Job C cannot start with the currently idle accelerators, even though its run would be short. The calculation checks both resource fit at launch and the time when those resources must be free. Temporarily using resources ahead of a reservation is called **backfilling**. [Slurm backfill scheduling documentation](https://slurm.schedmd.com/sched_config.html)

**Follow-up.** What if Job A's 17 minutes is an estimate? A mean runtime offers no reservation guarantee. Use an enforced time limit with enough time left to checkpoint and release the devices, or admit only jobs whose maximum fits. In this example a worker starting at 10:00 must begin its two-minute release procedure by 10:18. With a 1-minute scheduling margin, begin by 10:17. If releasing resources can itself take an unbounded time, include that in the reservation risk and say how the scheduler detects an overrun. Across several machines, also test that the eight devices are in the same usable placement group.

```python
def fits_before_reservation(free, requested, runtime, release, minutes_until_start):
    return requested <= free and runtime + release <= minutes_until_start

assert fits_before_reservation(4, 4, 17, 2, 20)
assert not fits_before_reservation(4, 4, 19, 2, 20)
assert not fits_before_reservation(4, 5, 7, 2, 20)
assert fits_before_reservation(4, 4, 18, 2, 20)
```

**Theory: dominant resource fairness.** With several resources (accelerators, CPUs, memory), "equal shares" is ambiguous, because users need resources in different proportions. Dominant resource fairness (Ghodsi et al., 2011) defines a user's **dominant share** as the largest fraction of any single resource it holds, and equalizes dominant shares, which it computes by **progressive filling**: repeatedly give one more task to the user with the smallest dominant share, among users whose next task still fits. Ghodsi et al. show that the allocation has four properties that simpler policies lack together: every user is at least as well off as with a static $1/n$ partition of every resource (sharing incentive); no user can gain by misreporting its demands (strategy-proofness); no user prefers another's allocation (envy-freeness); and no user can be given more without taking from another (Pareto efficiency). In their example of 9 CPUs and 18 GB shared by user A with tasks of ⟨1 CPU, 4 GB⟩ and user B with tasks of ⟨3 CPUs, 1 GB⟩, the laboratory's progressive filling gives A three tasks and B two, equal dominant shares of 2/3, with CPUs fully used and 78% of memory. For an accelerator cluster with 64 GPUs, 512 CPUs and 4 TB of memory shared by training, evaluation and data-processing jobs, it gives 3, 14 and 3 tasks and saturates the CPUs while only 59% of the GPUs are allocated: fairness on the dominant resource does not guarantee that the expensive resource is used, which is why accelerator schedulers also pack jobs to avoid leaving GPUs stranded by CPU or memory exhaustion.

```python
# Dominant resource fairness by progressive filling: repeatedly give one task to the user whose
# dominant share (largest share of any resource) is smallest, while the task still fits.
def drf(capacity, demands):
    capacity = np.array(capacity, float); used = np.zeros_like(capacity)
    tasks = {u: 0 for u in demands}; active = set(demands)
    while active:
        share = {u: max(tasks[u] * np.array(demands[u]) / capacity) for u in active}
        u = min(share, key=share.get)
        if np.all(used + demands[u] <= capacity + 1e-9):
            used += demands[u]; tasks[u] += 1
        else:
            active.discard(u)
    return tasks, used / capacity
tasks, util = drf([9, 18], {'A': [1, 4], 'B': [3, 1]})             # CPUs, GB: the example of Ghodsi et al.
print("CPU/memory example:", tasks, "utilization", np.round(util, 3))
tasks, util = drf([64, 512, 4096], {'train': [8, 32, 512], 'eval': [1, 16, 64], 'etl': [0, 64, 256]})
print("GPU/CPU/memory cluster:", tasks, "utilization", np.round(util, 3))
```

## Metrics, logging, and monitoring system

**Requirements.** Ingest metrics (time series) and logs from hundreds of thousands of hosts and services, store them with retention tiers, answer dashboard queries quickly, and evaluate alert rules continuously.

**Estimates.** Ten million active time series sampled every 10 seconds produce one million samples per second. Time-series compression (delta-of-delta timestamps and XOR-encoded floating-point values, as in Facebook's Gorilla) stores a sample in about 1.4 bytes, so a day of raw samples is about 120 GB.

**Design.** Agents on hosts collect and batch metrics and push them (or a server scrapes them) to an ingestion tier that writes to a time-series database partitioned by series, with recent data in memory and older blocks compressed on disk. **Downsampling** keeps raw data for days and aggregates (minute, hour) for months. Queries aggregate across series (for example, the p99 latency by region), which requires mergeable aggregates: averages and counts merge, percentiles do not, so histograms or quantile sketches are stored instead of raw percentiles. Alert rules evaluate continuously over recent windows and route to on-call systems with deduplication. Logs follow a parallel path into a log store with an inverted index, sampled and retained according to cost. **Cardinality** is the main hazard: a label with unbounded values (a user ID) multiplies the number of series and can overload the system, so labels are validated.

**Machine-learning angle.** Anomaly detection on metrics (seasonal baselines, forecasting residuals) reduces alert fatigue; model monitoring (Chapter 77) is built on the same infrastructure, adding feature and prediction distributions as metrics.

**Theory: mergeable quantiles with a relative-error guarantee.** Percentiles cannot be merged, but histograms can, and a histogram with logarithmically spaced buckets gives a guarantee that latency monitoring needs: every reported quantile is within a fixed *relative* error of a true sample value, uniformly from microseconds to minutes. DDSketch (Masson, Rim and Lee, 2019) fixes a relative accuracy $\alpha$, sets $\gamma=(1+\alpha)/(1-\alpha)$, and counts a positive value $x$ in bucket $i=\lceil\log_\gamma x\rceil$, which holds the interval $(\gamma^{i-1},\gamma^i]$. Reporting the bucket as $\hat x=2\gamma^i/(\gamma+1)$ gives, for every $x$ in it,

```math
\frac{\lvert\hat x-x\rvert}{x}\le\frac{\gamma-1}{\gamma+1}=\alpha ,
```

with equality at the bucket's ends. A $q$-quantile query walks the buckets in order until the cumulative count passes rank $q(n-1)$, so the answer is within relative error $\alpha$ of the sample's true $q$-quantile. Merging two sketches adds bucket counts, exactly. The number of buckets grows only with the logarithm of the range, about $\ln(x_{\max}/x_{\min})/\ln\gamma$. Rank-error sketches such as KLL (Karnin, Lang and Liberty, 2016) and t-digest (Dunning, 2019) bound the error in rank instead, which is coarser in the tail where latency monitoring looks.

The laboratory sketches four hosts' log-normal latencies, one host four times slower, with $\alpha=0.01$, merges the sketches, and compares with the exact quantiles of all 400,000 values: relative errors of 0.0055, 0.0037 and 0.0086 at the median, p99 and p99.9, within the 0.01 guarantee, using 392 buckets. The mean of the per-host p99s is 56.3 against a fleet p99 of 82.0.

```python
# A relative-error quantile sketch (DDSketch): value x > 0 goes to bucket ceil(log_g x) with
# g = (1 + a) / (1 - a); a bucket is reported as 2 g^i / (g + 1), within relative error a of every value in it.
qs_rng = np.random.default_rng(7106)
class DDSketch:
    def __init__(self, a=0.01):
        self.g = (1 + a) / (1 - a); self.counts = {}; self.n = 0
    def add(self, xs):
        idx, cnt = np.unique(np.ceil(np.log(xs) / np.log(self.g)).astype(int), return_counts=True)
        for i, c in zip(idx, cnt): self.counts[i] = self.counts.get(i, 0) + c
        self.n += len(xs)
    def merge(self, other):
        for i, c in other.counts.items(): self.counts[i] = self.counts.get(i, 0) + c
        self.n += other.n
    def quantile(self, q):
        rank, acc = q * (self.n - 1), 0
        for i in sorted(self.counts):
            acc += self.counts[i]
            if acc > rank: return 2 * self.g ** i / (self.g + 1)
hosts = [qs_rng.lognormal(np.log(m), 0.8, 100_000) for m in (5, 5, 5, 20)]     # one slow host
sketches = [DDSketch(0.01) for _ in hosts]
for s, h in zip(sketches, hosts): s.add(h)
merged = DDSketch(0.01)
for s in sketches: merged.merge(s)
allv = np.concatenate(hosts)
for q in [0.5, 0.99, 0.999]:
    exact, est = np.quantile(allv, q), merged.quantile(q)
    print(f"q={q}: exact {exact:7.2f}, merged sketch {est:7.2f}, relative error {abs(est / exact - 1):.4f} (guarantee 0.01)")
print(f"buckets used for 400,000 values: {len(merged.counts)}; mean of per-host p99s "
      f"{np.mean([np.quantile(h, 0.99) for h in hosts]):.1f} vs fleet p99 {np.quantile(allv, 0.99):.1f}")
```

## File storage and synchronization

**Requirements.** Users store files and synchronize them across devices; large files, offline edits, sharing and version history.

**Design.** Files are split into chunks of a few megabytes, each identified by a content hash. Clients upload only chunks the server does not already have (deduplication across versions and users) and only changed chunks on edits. Chunks live in object storage; a **metadata service** with a transactional database stores files, versions, chunk lists, and sharing permissions. Clients learn of changes through a notification channel (long polling or a persistent connection) and download new metadata and missing chunks. Concurrent edits on different devices produce conflicts, resolved by keeping both versions ("conflicted copy") for opaque files, or by operational transforms or CRDTs for collaboratively edited documents. Object storage provides durability through erasure coding: splitting data into $k$ data and $m$ parity fragments tolerates the loss of any $m$ fragments at a storage overhead of $(k+m)/k$, for example 1.5 for $k=6$, $m=3$, compared with 3 for triple replication.

## Video upload and streaming

**Requirements.** Users upload videos that are processed and streamed to many viewers at adaptive quality worldwide.

**Design.** Uploads go in resumable chunks to object storage. A **processing pipeline**, a directed graph of tasks, validates the file, transcodes it into several resolutions and codecs, packages segments for adaptive streaming (HLS or DASH), extracts thumbnails, and runs classifiers. Segments are served from a **content delivery network**; the player measures bandwidth and switches between renditions segment by segment (adaptive bitrate). Popular videos are cached at the edge; the long tail is served from origin storage. Transcoding is the dominant compute cost and is parallelized by splitting videos into segments.

**Machine-learning angle.** The processing graph is where content understanding runs (Chapter 85): classifiers for policy violations before or shortly after publication, embeddings for recommendation and search, automatic captions (Chapter 86), and per-title encoding that chooses bitrates based on content complexity.

## Payments and ledger

**Requirements.** Accept payments, move money between accounts, never lose or duplicate money, and reconcile with external payment processors; correctness dominates latency.

**Design.** A **ledger** records every movement as a balanced **double-entry** transaction (debits equal credits) in an append-only store; balances are derived from entries, not stored as mutable numbers that can drift. Every payment request carries an **idempotency key**; the payment service records the key and the payment's state machine (created, authorized, captured, refunded, failed) in a transactional database, so a retried request returns the existing payment rather than charging twice. Calls to external processors may time out with unknown outcomes; the service records the attempt, queries the processor's status or waits for its webhook, and reconciles, never assuming that a timeout means failure. Daily **reconciliation** compares internal ledgers with processor settlement reports and flags mismatches. Events are published through a transactional outbox.

**Machine-learning angle.** Fraud scoring sits in the authorization path with a tight latency budget (Chapter 81), and its decisions (approve, challenge, decline) must be recorded in the ledger's state machine so that outcomes can later be joined to decisions for training.

**Theory: the invariants a ledger maintains.** A payment system is correct when three invariants hold, and each design element exists to protect one of them. *Conservation*: every transaction is a set of entries whose debits and credits sum to zero in each currency, so the sum over all accounts is constant and any balance can be recomputed from the append-only log; storing balances as mutable numbers breaks this as soon as one update is lost. *At most one effect per intent*: each logical payment carries an idempotency key, and the payment's state machine (created, authorized, captured, refunded, failed) is stored with the key in one transaction, so a retried request reads the stored state instead of creating a second payment; this is the exactly-once construction of Chapter 70 applied to money. *Agreement with the outside world*: calls to external processors can time out with an unknown outcome, so the state machine has an explicit "unknown" state that is resolved by querying the processor or by its webhook, never by assuming failure, and daily reconciliation compares the internal ledger with the processor's settlement file, so that any violation of the first two invariants is detected within a day. Fraud decisions recorded as transitions of the same state machine are what make the training labels of Chapter 81 joinable to the decisions that produced them.

## Proximity service and location matching

**Requirements.** Find nearby entities (restaurants for a search, drivers for a ride request) quickly, with entity locations that may update every few seconds.

**Estimates.** One million active drivers reporting every 4 seconds produce 250,000 location updates per second, each small; the current locations fit in memory easily (a million entries of tens of bytes).

**Design.** Spatial indexes map two-dimensional coordinates to one-dimensional keys. A **geohash** interleaves the bits of latitude and longitude and encodes them in base 32; nearby points usually share prefixes (a 6-character geohash cell is about 1.2 by 0.6 km), so a radius query searches the cell containing the point and its eight neighbours, which handles boundary effects. **Quadtrees** subdivide regions adaptively, with more cells where entities are dense. Google's **S2** maps the sphere to cells along a Hilbert curve and is used for coverage queries. For static points of interest, the index is built offline and replicated; for moving drivers, an in-memory index sharded by region is updated from the location stream, with stale entries expiring.

**Machine-learning angle.** Proximity is only candidate generation. Matching riders to drivers optimizes estimated time of arrival, acceptance probability and marketplace balance, often by batching requests over a short window and solving an assignment problem rather than greedily taking the nearest driver (Chapter 84).

## Implementation laboratory

The laboratory implements the token bucket and the sliding-window counter, near-duplicate detection with SimHash and MinHash banding, streaming top-$`K`$ with a Count-Min sketch, and a geohash encoder.

```python
import numpy as np, hashlib, heapq, re
rng = np.random.default_rng(3)

# 1. Rate limiters on a bursty arrival stream: token bucket vs sliding-window counter.
class TokenBucket:
    def __init__(self, rate, burst):
        self.rate, self.burst, self.tokens, self.t = rate, burst, burst, 0.0
    def allow(self, t, cost=1.0):
        self.tokens = min(self.burst, self.tokens + self.rate * (t - self.t)); self.t = t
        if self.tokens >= cost:
            self.tokens -= cost; return True
        return False

class SlidingWindowCounter:
    def __init__(self, limit, window):
        self.limit, self.w, self.cur, self.prev, self.start = limit, window, 0, 0, 0.0
    def allow(self, t):
        while t >= self.start + self.w:
            self.prev, self.cur, self.start = self.cur, 0, self.start + self.w
        estimate = self.cur + self.prev * (1 - (t - self.start) / self.w)
        if estimate < self.limit:
            self.cur += 1; return True
        return False

# 60 seconds of traffic at 8 req/s with two 1-second bursts of 50 requests; limit 10 req/s.
times = np.sort(np.concatenate([rng.uniform(0, 60, 480), rng.uniform(10, 11, 50), rng.uniform(40, 41, 50)]))
tb, sw = TokenBucket(rate=10, burst=20), SlidingWindowCounter(limit=10, window=1.0)
a_tb = np.array([tb.allow(t) for t in times]); a_sw = np.array([sw.allow(t) for t in times])
def max_in_any_second(ts):
    return max(np.sum((ts >= s) & (ts < s + 1)) for s in np.arange(0, 60, 0.05))
print(f"admitted: token bucket {a_tb.sum()}, sliding window {a_sw.sum()} of {len(times)}")
print(f"max admitted in any 1 s: token bucket {max_in_any_second(times[a_tb])}, "
      f"sliding window {max_in_any_second(times[a_sw])}")
assert a_tb.sum() <= 10 * 60 + 20
```

```python
# 2. Near-duplicate detection: SimHash Hamming distance and MinHash Jaccard estimates.
def shingles(text, k=5):
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}

def h64(s, salt=""):
    return int.from_bytes(hashlib.blake2b((salt + s).encode(), digest_size=8).digest(), "big")

def simhash(features):
    v = np.zeros(64)
    for f in features:
        bits = h64(f)
        v += np.array([1 if bits >> i & 1 else -1 for i in range(64)])
    return sum(1 << i for i in range(64) if v[i] > 0)

def minhash(features, n=128):
    return np.array([min(h64(f, str(i)) for f in features) for i in range(n)])

vocab = [f"w{i}" for i in range(2000)]
base = " ".join(rng.choice(vocab, 400))
words = base.split()
near = " ".join(w if rng.random() > 0.03 else rng.choice(vocab) for w in words)   # 3% words changed
other = " ".join(rng.choice(vocab, 400))
S = {name: shingles(t) for name, t in [("base", base), ("near", near), ("other", other)]}
for name in ["near", "other"]:
    jac = len(S["base"] & S[name]) / len(S["base"] | S[name])
    est = np.mean(minhash(S["base"]) == minhash(S[name]))
    ham = bin(simhash(S["base"]) ^ simhash(S[name])).count("1")
    print(f"{name:5s}: Jaccard {jac:.3f}, MinHash estimate {est:.3f}, SimHash Hamming distance {ham}")

# LSH banding: probability that a pair with similarity s becomes a candidate.
b, r = 16, 8
for s in [0.3, 0.5, 0.7, 0.8, 0.9]:
    print(f"s={s:.1f}: P(candidate) = {1 - (1 - s**r)**b:.3f}")
```

```python
# 3. Streaming top-K with a Count-Min sketch and a bounded candidate set.
def topk_stream(stream, k=10, width=2000, depth=4):
    table = np.zeros((depth, width), dtype=np.int64)
    salts = [str(i) for i in range(depth)]
    candidates = {}
    for x in stream:
        cols = [h64(str(x), s) % width for s in salts]
        for row, c in enumerate(cols): table[row, c] += 1
        est = min(table[row, c] for row, c in enumerate(cols))
        if x in candidates or len(candidates) < 4 * k:
            candidates[x] = est
        else:
            weakest = min(candidates, key=candidates.get)
            if est > candidates[weakest]:
                del candidates[weakest]; candidates[x] = est
    return heapq.nlargest(k, candidates.items(), key=lambda kv: kv[1])

stream = (rng.zipf(1.2, 100_000) % 100_000).tolist()
approx = [x for x, _ in topk_stream(stream)]
exact = [x for x, _ in sorted(zip(*np.unique(stream, return_counts=True)), key=lambda kv: -kv[1])[:10]]
print("top-10 overlap with exact:", len(set(approx) & set(exact)), "of 10")
assert len(set(approx) & set(exact)) >= 8

# 4. Geohash encoding: interleave longitude and latitude bits, base-32 encode.
BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
def geohash(lat, lon, precision=6):
    lat_r, lon_r, bits, even, out = [-90.0, 90.0], [-180.0, 180.0], [], True, ""
    while len(out) < precision:
        rng_ = lon_r if even else lat_r; val = lon if even else lat
        mid = (rng_[0] + rng_[1]) / 2
        if val >= mid: bits.append(1); rng_[0] = mid
        else: bits.append(0); rng_[1] = mid
        even = not even
        if len(bits) == 5:
            out += BASE32[int("".join(map(str, bits)), 2)]; bits = []
    return out
print("Genoa", geohash(44.4056, 8.9463), "| nearby", geohash(44.4070, 8.9440), "| Milan", geohash(45.4642, 9.19))
assert geohash(57.64911, 10.40744, 11) == "u4pruydqqvj"      # standard test vector
```

The token bucket admits bursts (up to 29 requests in one second: its capacity of 20 plus refill) and otherwise holds the long-run rate near 10 per second, while the sliding-window counter admits at most 14 in any one-second interval; it exceeds the nominal 10 because its estimate assumes the previous window's requests were spread uniformly, which a burst violates. The choice depends on whether bursts are acceptable and how exact the limit must be. MinHash estimates track the true Jaccard similarities (0.81 against 0.82), the near-duplicate, in which 3% of words changed and therefore about 18% of five-word shingles, has a SimHash Hamming distance of 7 while the unrelated document has 30, close to the 32 expected for independent fingerprints, and the banding probabilities show the S-curve: pairs at similarity 0.9 are almost always candidates and pairs at 0.5 almost never. The streaming top-$`K`$ recovers the exact heavy hitters, and the geohash encoder reproduces the standard test vector.

## Interview questions with model answers

**"Token bucket or sliding window?"** A token bucket allows controlled bursts up to its capacity while bounding the average rate, with two numbers of state per client; a sliding window enforces the limit over every interval more strictly. APIs that tolerate short bursts use token buckets; contractual per-interval limits use sliding windows.

**"How do you design the feed for an account with 100 million followers?"** Do not fan out its posts on write. Pull them at read time for its followers and merge with the precomputed inbox of ordinary accounts' posts, then rank.

**"How does a crawler stay polite at scale?"** Partition by host so that one worker owns each host's queue and its next-allowed-fetch time; obey robots.txt and crawl-delay; cap concurrent connections per host and per IP range; back off on errors.

**"How do you guarantee a payment is not charged twice when the client retries?"** An idempotency key per logical payment, stored with the payment's state in a transactional database; a retry with the same key returns the existing result. External calls with unknown outcomes are reconciled, never blindly retried.

**"How do you find near-duplicate documents in a billion-document corpus?"** MinHash signatures of shingle sets with locality-sensitive banding to find candidate pairs in roughly linear time, then verify candidates by computing Jaccard similarity; exact duplicates first by content hash.

**"Why does a GPU cluster scheduler need gang scheduling?"** A synchronous distributed training job cannot make progress until all its workers run; allocating some of them wastes those accelerators and can deadlock the cluster when several jobs each hold part of what they need.

## Hard interview questions with worked answers

**Q1 (rate limiting for LLM APIs). "Design rate limiting for a language-model API that bills per token and must protect GPU capacity."** Limit requests per minute and tokens per minute per key and organization with token buckets in a fast shared store. Since output length is unknown at admission, reserve prompt tokens plus the requested maximum output, and refund the difference at completion; a client that always requests very large maxima consumes its budget accordingly, which encourages accurate limits. Capacity protection is separate from per-customer fairness: a global admission controller watches queue lengths and KV-cache memory on the serving fleet (Chapter 89) and sheds or queues lower-priority traffic when the fleet is saturated, even for customers within their limits. Return retry-after hints derived from bucket state. Abuse detection can lower limits adaptively.

**Q2 (crawler freshness). "Your crawl budget is fixed. Pages change as Poisson processes with different rates. Should you revisit each page in proportion to its change rate?"** No. If a page changes at rate $\lambda$ and is revisited every $I$ time units, its expected freshness (the fraction of time the stored copy is current) is $(1-e^{-\lambda I})/(\lambda I)$. A page that changes much faster than any affordable revisit interval contributes little freshness however often it is revisited within budget, so proportional allocation wastes budget on it. Maximizing total freshness under a budget constraint with a Lagrange multiplier gives an allocation that increases with $\lambda$ for slowly changing pages and then decreases, abandoning the fastest-changing pages unless they are important (Cho and Garcia-Molina, 2003). In practice, weight freshness by page importance and estimate $\lambda$ from observed changes.

**Q3 (chat ordering). "Two members of a group send messages at the same time from different continents. How do all members see the same order?"** Assign order at a single authority per conversation: the conversation's owning shard assigns monotonically increasing sequence numbers as messages arrive, and every client displays messages by sequence number, buffering when it detects a gap. Wall-clock timestamps from clients cannot be trusted for ordering. The cost is that every message travels to the owner's region; for global groups, place the owner where most members are, or accept per-region causal ordering with occasional reorderings.

**Q4 (scheduler). "Your training cluster reports 95% allocation but model FLOPs utilization averages 30%. Where do you look?"** Allocation measures assigned accelerators, not useful work. Measure per job: time waiting on data loading, communication (poor topology placement across switches), checkpoint stalls, failed-job restarts and lost progress since the last checkpoint, small batch sizes, and jobs idling in debugging sessions. Scheduler-level causes include fragmentation (jobs placed on poorly connected machines because contiguous blocks were unavailable) and preemption churn. Fixes are topology-aware placement, faster asynchronous checkpointing, input-pipeline profiling, reclaiming idle interactive allocations, and reporting goodput per team so that waste is visible.

**Q5 (distributed limits). "Our per-tenant limit of 1,000 requests per second is enforced by 40 API gateways that sync counters with Redis every 200 ms. A tenant reports being charged for 1,400 requests in one second. Is that a bug?"** It is the expected behaviour of that design. Between synchronizations every gateway sees the same remaining allowance and admits against it independently, so the overshoot in a window can reach the number of the tenant's requests that arrive during one synchronization interval, about $\lambda\Delta$: at 2,000 requests per second and 200 ms that is 400 requests, 40% of the limit. The number of gateways does not matter. To bound it, shorten the interval for tenants near their limit, lease tokens to gateways in small chunks so that the overshoot is at most the outstanding chunks, check the limit atomically in the store for the last part of the allowance, or bill by admitted requests counted after the fact. Which to choose depends on whether the limit protects capacity (small overshoots are harmless if the backend's envelope accounts for them) or a contract (where it must not be exceeded).

**Q6 (crawl scheduling). "With a fixed crawl budget, would you revisit news front pages that change every few minutes as often as possible?"** Not for freshness of a stored copy. A page that changes much faster than you can revisit it is stale almost immediately after each visit, so visits buy little freshness there; the freshness-optimal schedule equalizes marginal freshness per visit and can give such pages no scheduled revisits at all. If what matters is discovering new links or articles quickly, the objective is different (the expected delay to discover a new item, or importance-weighted freshness), and a news front page is valuable as a source of new URLs; schedule it by that objective, or subscribe to feeds and sitemaps instead of polling.

## Exercises

**Exercise 71.1.** A fixed-window limiter allows 100 requests per minute. What is the largest number of requests it can admit in any 60-second interval?

*Solution.* 200: 100 at the end of one window and 100 at the start of the next.

**Exercise 71.2.** How many years does a 41-bit millisecond timestamp cover, and how many identifiers per second can 1,024 Snowflake generators produce?

*Solution.* $2^{41}$ ms $\approx2.2\times10^{12}$ ms $\approx69.7$ years. Each generator produces up to $4{,}096\times1{,}000\approx4.1$ million per second, so 1,024 produce about $4.2\times10^9$ per second.

**Exercise 71.3.** With MinHash LSH using $b=20$ bands of $r=5$ rows, what is the probability that a pair with Jaccard similarity 0.6 becomes a candidate? With similarity 0.3?

*Solution.* $1-(1-0.6^5)^{20}=1-(1-0.0778)^{20}\approx0.80$; $1-(1-0.3^5)^{20}=1-(0.99757)^{20}\approx0.047$.

**Exercise 71.4.** A feed service uses fan-out on write. An average post goes to 300 followers, and 100 million posts are created per day. How many inbox writes per second, and what happens if 1% of posts come from accounts with 10 million followers?

*Solution.* $3\times10^{10}$ per day, about 350,000 per second. One percent of posts from 10-million-follower accounts adds $10^6\times10^7=10^{13}$ writes per day, 30 times the rest combined, which is why such accounts are handled by fan-out on read.

**Exercise 71.5.** Erasure coding with $k=10$ data and $m=4$ parity fragments: what is the storage overhead, and how many fragment losses are tolerated?

*Solution.* $14/10=1.4$ times the data, tolerating any 4 lost fragments, compared with 3 times for triple replication tolerating 2 losses.

**Exercise 71.6.** How many random 96-bit identifiers can be generated before the collision probability reaches $10^{-9}$?

*Solution.* Solve $n^2/2^{97}=10^{-9}$: $n=\sqrt{10^{-9}\times2^{97}}\approx\sqrt{1.58\times10^{20}}\approx1.26\times10^{10}$, about 12.6 billion.

**Exercise 71.7.** With DDSketch at relative accuracy 1%, how many buckets cover latencies from 0.1 ms to 100 s?

*Solution.* $\gamma=1.01/0.99\approx1.0202$ and $\ln\gamma\approx0.0200$; the range spans $\ln(10^6)\approx13.8$, so about $13.8/0.0200\approx691$ buckets, a few kilobytes per sketch.

## Fundamentals and follow-up

### Designing bounded fan-out

**Fundamentals.** A client request starts ten calls in parallel. Each eventually replies. What determines how soon the client can combine all ten results?

**Follow-up.** Each call independently meets its deadline with probability 0.99. Find the all-success probability and propose a change for optional sources.

### Worked solutions

**Fundamentals.** The last reply determines completion of the parallel phase. Combining results and returning them add their own time afterward.

**Follow-up.** Success requires ten simultaneous deadline successes, which has probability $0.99^{10}\approx0.904$ under independence. Give optional sources shorter deadlines and return a partial result with a recorded missing-source indicator. Evaluate completeness and latency together. In production, a shared dependency can make call delays correlated.

## Further reading

Alex Xu, *System Design Interview: An Insider's Guide* (volumes 1 and 2, 2020 and 2022), solves many of these problems in interview format. Allan Heydon and Marc Najork, "Mercator: a scalable, extensible web crawler" (WWW 1999), introduced the frontier design. Gurmeet Singh Manku, Arvind Jain and Anish Das Sarma, "Detecting near-duplicates for web crawling" (WWW 2007), and Andrei Broder, "On the resemblance and containment of documents" (1997), define SimHash-based and MinHash-based detection. Junghoo Cho and Hector Garcia-Molina, "Effective page refresh policies for web crawlers" (ACM TODS 2003), analyse recrawl allocation. Tuomas Pelkonen et al., "Gorilla: a fast, scalable, in-memory time series database" (VLDB 2015), describes metric compression. Ali Ghodsi et al., "Dominant resource fairness" (NSDI 2011), and the Borg paper by Abhishek Verma et al., "Large-scale cluster management at Google with Borg" (EuroSys 2015), cover cluster scheduling. Rajesh Nishtala et al., "Scaling Memcache at Facebook" (NSDI 2013), is a detailed account of caching at scale. For the theory added in this edition: Jean-Yves Le Boudec and Patrick Thiran, *Network Calculus* (Springer, 2001); Junghoo Cho and Hector Garcia-Molina, "Effective page refresh policies for web crawlers" (TODS 2003); Jayadev Misra and David Gries, "Finding repeated elements" (1982), and Ahmed Metwally, Divyakant Agrawal and Amr El Abbadi, SpaceSaving (ICDT 2005); Charles Masson, Jee Rim and Homin Lee, DDSketch ([arXiv:1908.10693](https://arxiv.org/abs/1908.10693)); Zohar Karnin, Kevin Lang and Edo Liberty, KLL ([arXiv:1603.05346](https://arxiv.org/abs/1603.05346)); Ted Dunning, t-digest ([arXiv:1902.04023](https://arxiv.org/abs/1902.04023)); and Ali Ghodsi et al., "Dominant resource fairness" (NSDI 2011). The laboratory checks the stated guarantees.

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D07: Distributed-systems foundations: MapReduce, Dynamo, Spanner, Raft](source:D07).
