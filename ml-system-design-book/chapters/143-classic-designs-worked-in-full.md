# Classic system design interviews worked in full

A URL shortener must return the right destination even when one link gets millions of clicks. A booking service must settle a race between two people who want the same seat. A chat service has to decide what an acknowledgement means when the recipient is offline. All three are distributed systems, but each answer turns on a different promise.

The twenty-five designs in this chapter start with what the user needs to be true. They estimate how often the system must keep that promise, then trace a request and examine what happens when something fails. Some problems take a short calculation. Others need a timing diagram or a proof that a particular outcome cannot occur. The traffic figures are assumptions for the exercises. If the interviewer gives you a different figure, say which part of the design you would reconsider.

## How to run a general design round

A general design round is judged on four things: whether the candidate asks the questions that change the design, whether the numbers are used to make decisions, whether the architecture is coherent and simple, and whether the candidate can go deep on the parts that are genuinely hard. A reliable sequence takes about 45 minutes:

1. **Requirements (5 minutes).** Separate functional requirements (what the system does) from non-functional ones (scale, latency, availability, consistency, durability, cost). Ask which operations dominate and which guarantees are non-negotiable. Write them down.
2. **Estimates (5 minutes).** Convert users and actions into requests per second (average and peak), storage per year, and bandwidth. Use round numbers: a day has about $10^5$ seconds (86,400), a month about $2.6\times10^6$, a year about $3\times10^7$. If peak is unknown, state an assumption and test a second scenario. A daily average alone gives no upper bound on a short burst.
3. **Interface and data model (5 minutes).** List the main API calls with their parameters and the main entities with their keys. The choice of keys decides the partitioning later.
4. **High-level design (10 minutes).** Draw the request path for the dominant operations: clients, load balancers, services, caches, stores, queues and asynchronous workers. Keep it simple enough to explain in two minutes.
5. **Deep dives (15 minutes).** Pick the two or three parts where the design can fail: a hot key, a consistency requirement, a fan-out, a hard algorithm. Explain the alternatives and choose.
6. **Failures, scaling and wrap-up (5 minutes).** What happens when a component, a zone or a region fails; what changes at ten times the load; what you would monitor.

Use the sequence to keep the interview moving. Give more time to a decision when the requirements or evidence make it difficult. A booking system may warrant a detailed diagram of a single seat claim, while a crawler may need a capacity estimate for the busiest host.

## Design 1: a URL shortener

**Requirements.** Users submit a long URL and receive a short alias such as `https://sho.rt/aZ3k9Qx`; visiting the alias redirects to the original. Optional features are custom aliases, expiry and click statistics. The service must be highly available for redirects (a broken short link breaks every page that embeds it), redirects must be fast, and aliases must not be guessable in sequence.

**Estimates.** Assume 100 million new links per month and 100 redirects per link over its life, spread so that reads outnumber writes about 100 to 1. Writes: $10^8/(2.6\times10^6\ \text{s})\approx40$ per second on average, perhaps 100 at peak. Redirects: about 4,000 per second on average and 10,000 to 20,000 at peak. Storage: five years is $6\times10^9$ links; at about 500 bytes per record (long URL, alias, owner, timestamps) that is 3 TB, small enough for a modest partitioned store. Alias space: seven characters from 62 symbols give $62^7\approx3.5\times10^{12}$ aliases, nearly 600 times the five-year need.

**Interface.**

```text
POST /links          {long_url, custom_alias?, expires_at?}  -> {alias}
GET  /{alias}        -> 301/302 redirect to long_url
GET  /links/{alias}/stats -> {clicks, by_day, by_country}
```

**Data model.** `links(alias PK, long_url, owner_id, created_at, expires_at)`. The table is a key–value lookup by alias, so a partitioned key–value store fits; a relational database with an index on `alias` also works at this size.

**High-level design.**

```text
client --> CDN/edge --> load balancer --> redirect service --> cache (alias -> URL)
                                               |                    | miss
                                               |                    v
                                               |              key-value store (partitioned by alias)
                                               +--> click log --> stream aggregation --> stats store
client --> API --> link service --> ID allocator --> key-value store
```

**Deep dive on alias assignment.** Give the database a uniqueness constraint on the alias. On creation, generate seven characters independently and uniformly from the 62 allowed characters, then attempt the insert. If an alias is already in use, draw a fresh one. An ordinary existence check followed by an insert leaves a race between two creators. The uniqueness constraint resolves the race at the insert itself. With $S=62^7=3{,}521{,}614{,}606{,}208$ possibilities and $N=6\times10^9$ occupied aliases, a new draw hits an occupied slot with probability $N/S\approx0.00170$, or 0.17 percent. If occupancy stays effectively constant across retries, the mean number of draws is $1/(1-N/S)\approx1.00171$. In practice, cap retries and report an allocation failure if the cap is reached.

A counter encoded in base 62 also provides unique identifiers when each counter value is used once. Servers can take disjoint blocks of, say, 10,000 identifiers from an allocator to avoid a remote call per link. The resulting identifiers have a visible sequence, so use the random allocation design for the public URLs in this exercise. If a link is private, authenticate the visitor and check access to the destination. An alias identifies a link. Access control decides who can follow it.

**Deep dive: the redirect path.** Redirect traffic is heavily skewed toward popular links, so a cache in front of the store absorbs most reads; with an 80 percent hit rate at 20,000 redirects per second, the store sees 4,000 reads per second, easily handled. The status code is a product decision: **301** (moved permanently) lets browsers and proxies cache the redirect, which reduces load but hides repeat clicks from the statistics; **302** (found, temporary) with an explicit cache policy such as `Cache-Control: no-store` keeps repeat requests visible to the redirect service under normal HTTP caching behaviour. If an edge server serves a cached answer, count that request at the edge for analytics. Expired links return 404 or 410.

**Deep dive: statistics.** Writing a counter row per click synchronously would put the statistics store on the redirect path. Instead, the redirect service appends a click event (alias, time, coarse location, referrer) to a log and returns immediately; a stream processor aggregates counts per alias per minute and writes them to a statistics store (Design 10 treats this aggregation pattern in depth).

**Failures and abuse.** If the cache fails, the store must absorb the full read load, so the store is sized for it or the cache is replicated. If the ID allocator is unavailable, link creation stops but redirects continue, which is the right priority. Shorteners are used to disguise phishing and malware links, so new long URLs are checked against blocklists and a URL-classification model, and existing aliases can be disabled; this is where machine learning enters the design.

**Follow-up questions.** *How would you support custom aliases?* Insert with a conditional write that fails if the alias exists, and reserve a namespace so that generated aliases never collide with custom ones (for example, generated aliases always have seven characters and custom ones at least eight). *How would you delete expired links?* A lazy check on read plus a background sweep partitioned by expiry date. *What if one link receives a million requests per second?* It is served from the CDN and from every cache replica; the store sees almost nothing.

## Design 2: a rate limiter

**Requirements.** Limit each client (API key, user, IP address, tenant) to a configured number of requests, or of tokens for a language-model API, per time window. The limiter runs in front of a fleet of servers, adds little latency, and returns HTTP 429 with a `Retry-After` header when a request is rejected. Limits are tiered by plan and may be changed without redeploying.

**Estimates.** Assume 1 million requests per second across the fleet and 10 million active keys. The limiter state per key is two numbers (tokens and last refill time), about 16 bytes plus key overhead, so 10 million keys need well under 10 GB, which fits in memory on a few machines.

**Algorithms.** A fixed-window counter caps activity within each clock-aligned interval. A sliding-window log keeps the timestamps needed to count activity over the last interval at each decision. A sliding-window counter estimates that count from buckets of time. A leaky bucket in its queueing form releases work at a controlled pace. A token bucket allows some bursts while capping long-run admitted work.

Let $B$ be the largest number of tokens the bucket can hold and $r$ the number added per second. The store remembers the balance $b$ and the time $t_{\mathrm{last}}$ when it recorded it. At request time $t$, add $r(t-t_{\mathrm{last}})$ to the old balance and cap the result at $B$. Admit only if this new balance covers the request's cost, then subtract that cost and record the time. For a service priced in model tokens, the gateway can reserve the prompt length plus the allowed output length and settle against measured usage after generation. Each reservation needs an identifier so that a retried settlement cannot refund it twice.

**High-level design.**

```text
client --> load balancer --> API gateway [limiter middleware] --> backend services
                                   |  atomic check-and-decrement
                                   v
                        limiter store (in-memory, partitioned by key, replicated)
                                   ^
                        rule service (limits per plan/key, pushed to gateways)
```

**Deep dive: correctness under concurrency.** Two gateway instances may check the same key at the same time. If each reads "one token left" and each decrements, both requests pass. The check and decrement must therefore be one atomic operation in the store, implemented as a server-side script (for example a Lua script in Redis) or a compare-and-set loop. Because the store is partitioned by key, all operations on one key go to one shard, so atomicity is local and cheap.

**Deep dive on local budgets.** An atomic remote check adds a network round trip to every admission. One alternative is to allocate disjoint shares of both the allowed burst and the refill rate to each gateway. That choice trades utilization for a firm aggregate limit. Another is to let all gateways admit against a stale copy of the same global counter. That choice shares capacity more freely and permits overshoot. The bounds for these two designs follow from different assumptions.

**Failures.** If the limiter store is unreachable, the gateway must fail open (let traffic through) or fail closed (reject). A limiter that protects a fragile backend fails closed or falls back to conservative local limits; one that enforces commercial quotas usually fails open for a short time and reconciles later, because rejecting all paying customers is worse than briefly over-serving some. Hot keys (a single tenant sending a large share of traffic) are handled by giving large tenants dedicated limiter shards.


**Quantitative core: what a token bucket guarantees, and what distributed budgets cost.** A token bucket with capacity $B$ and refill rate $r$ admits, in *any* interval of length $\tau$, at most $B+r\tau$ units of cost. *Proof.* At the start of the interval the bucket holds at most $B$ tokens. During the interval at most $r\tau$ tokens are added, and every admitted unit removes one token, while the count never goes negative. So admissions are at most the tokens available, $B+r\tau$. $\square$

This is the arrival curve of network calculus (Cruz, 1991): $B$ bounds the burst and $r$ the long-run rate. It is what a backend's capacity plan can rely on, whatever the clients do. A fixed window of limit $L$ per window $W$ gives no such guarantee: a client can send $L$ at the end of one window and $L$ at the start of the next, so $2L$ in an instant. That is why the token bucket or a sliding window is preferred when bursts matter.

When gateways act on a stale copy of the same counter, spreading the work across $n$ gateways trades accuracy for latency. Suppose each gateway admits while its view of the global count, last synchronised $\Delta$ seconds ago plus its own admissions since, is below $L$, and requests arrive at rate $R$ to every gateway. In the last synchronisation interval before the global count reaches $L$, each gateway can admit at most $\min(R\Delta,L-s)$, where $s$ is the count at the last synchronisation. So the total admitted is at most $L+(n-1)\min(R\Delta,L)$. The overshoot grows with the number of gateways, the synchronisation interval and the incoming request rate, so use a central check or disjoint grants when the quota must hold exactly.

The laboratory checks the envelope on 200 random buckets with bursty arrivals. The largest ratio of admissions to $B+r\tau$ over 10,000 random intervals is 0.998. With a limit of 1,000 per second, 100 ms synchronisation and 2,000 requests per second at each gateway, one gateway admits exactly 1,000. Four admit 1,600, at their bound of 1,600, and sixteen admit 3,200, within their bound of 4,000.

```python
# Laboratory: the token-bucket envelope, and the overshoot of gateways that synchronise a global count every delta seconds.
import math, random
rng_d2 = random.Random(1432)
def bucket_admits(times, B, r):
    tokens, last, out = B, 0.0, []
    for t in times:
        tokens = min(B, tokens + r * (t - last)); last = t
        if tokens >= 1: tokens -= 1; out.append(t)
    return out
worst = 0.0
for trial in range(200):
    B, r = rng_d2.randint(1, 20), rng_d2.uniform(1, 50)
    times = sorted(rng_d2.uniform(0, 10) for _ in range(rng_d2.randint(1, 2000)))   # arbitrary, often bursty, arrivals
    adm = bucket_admits(times, B, r)
    for _ in range(50):                                                              # random intervals [a, a + tau]
        a = rng_d2.uniform(0, 10); tau = rng_d2.uniform(0, 3)
        n = sum(1 for t in adm if a <= t <= a + tau)
        worst = max(worst, n / (B + r * tau))
print(f"token bucket: largest admitted / (B + r tau) over 10,000 random intervals = {worst:.3f} (bound 1)")
assert worst <= 1.0 + 1e-9
def gateway_overshoot(n, limit=1000, rate_per_gw=2000.0, delta=0.1, window=1.0, dt=0.001):
    # Fixed one-second window with a global limit. Each gateway admits while (global count at last sync + its own
    # admissions since then) < limit; counts are summed and redistributed every delta seconds.
    synced, local, admitted, t = 0, [0] * n, 0, 0.0
    next_sync = delta
    while t < window - 1e-12:
        for g in range(n):
            for _ in range(int(rate_per_gw * dt)):
                if synced + local[g] < limit: local[g] += 1; admitted += 1
        t += dt
        if t >= next_sync - 1e-12: synced += sum(local); local = [0] * n; next_sync += delta
    return admitted
for n in (1, 4, 16):
    adm = gateway_overshoot(n)
    bound = 1000 + (n - 1) * min(2000 * 0.1, 1000)
    print(f"{n:2d} gateways, sync every 100 ms, limit 1000/s: admitted {adm} (bound {bound:.0f})")
    assert 1000 <= adm <= bound
```

**Follow-up questions.** *Where should the limiter run: client, gateway or service?* At the gateway for per-client limits, and inside each service for protective concurrency limits (Chapter 66). *How do you rate-limit by IP address behind a corporate proxy?* Combine IP with authenticated identity; anonymous traffic gets stricter, coarser limits. *How do you tell a client when to retry?* Compute the time until enough tokens accumulate, $(\text{cost}-\text{tokens})/r$, and return it in `Retry-After`.

### Keep a global burst limit with local budgets

**Interview prompt.** Four gateways serve one tenant. The contract allows a burst of 60 requests and an ongoing refill of 120 requests per second. If equal local budgets are assigned, how many requests can the fleet admit in 0.25 seconds? Now suppose all traffic reaches one gateway during that interval. How much capacity can it use?

**Worked answer.** Give each gateway a capacity of $60/4=15$ requests and a rate of $120/4=30$ per second. At the start of an arbitrary interval it can hold at most 15 tokens. Over 0.25 seconds it can earn at most $30(0.25)=7.5$ more. Requests cost one token, so it admits at most $\lfloor22.5\rfloor=22$ requests. Four gateways together can therefore admit at most $4(22)=88$ requests, within the global bound $60+120(0.25)=90$. This calculation assumes fixed shares, no token borrowing and initially full buckets for attaining the local maximum. With all traffic at one gateway, only 22 requests can pass. The other shares are idle.

**Follow-up.** A controller wants to move ten burst tokens from gateway B to gateway A. It needs to retire those ten tokens from B's current grant before A spends a replacement grant. Otherwise B can still admit against its old grant while A admits against its new one. Use grants with explicit ownership and a handover protocol that prevents a stale grant from being spent after reassignment.

```python
from fractions import Fraction

interval = Fraction(1, 4)
local_limit = int(15 + 30 * interval)
global_limit = int(60 + 120 * interval)
assert local_limit == 22
assert 4 * local_limit == 88 <= global_limit == 90
```

## Design 3: unique ID generation

**Requirements.** Generate unique 64-bit identifiers at up to millions per second across many machines and data centres, without coordination on each call. Identifiers should be roughly sortable by creation time (useful for pagination and for range-partitioned stores) and should fit in a 64-bit integer.

**Options.** A database auto-increment column is simple but a single point of contention. UUIDs (128 bits, random) need no coordination but are long and unordered; UUID version 7 adds a time prefix and restores ordering. **Snowflake-style** identifiers pack a timestamp, a machine identifier and a per-machine sequence into 64 bits:

```text
| 1 bit sign | 41 bits milliseconds since epoch | 10 bits machine id | 12 bits sequence |
```

Forty-one bits of milliseconds last $2^{41}/(1000\times3600\times24\times365)\approx69.7$ years; ten bits allow 1,024 machines; twelve bits allow 4,096 identifiers per millisecond per machine, about 4 million per second per machine.

**Deep dive: clocks.** Snowflake identifiers depend on each machine's clock moving forward. If the clock jumps backwards (after a time-synchronisation correction), the generator could repeat identifiers. Generators therefore remember the last timestamp used and, if the clock reads earlier, wait until it catches up or refuse to issue identifiers and raise an alert. If the sequence overflows within one millisecond, the generator waits for the next millisecond. Machine identifiers must be unique, so they are assigned from a coordination service (Chapter 70) at startup and released on shutdown, with a lease so that a crashed machine's identifier is not reused while it might still be running.

**Follow-up questions.** *Are Snowflake identifiers strictly ordered?* Only per machine; across machines they are ordered to within clock skew, typically a few milliseconds. *What if you need 10 million per second on one machine?* Use more sequence bits and fewer machine bits, or hand out blocks of identifiers.

### Practice with an ID generator after a clock correction

A service builds identifiers from a worker number, a millisecond timestamp and a sequence number within that millisecond. If the clock goes backward and the worker resets the sequence, it can reuse an earlier identifier. Define whether the worker waits for the clock to catch up, keeps a logical timestamp, or refuses allocation until it can recover its state. Test a frozen clock separately, since there are only finitely many sequence values in one timestamp. In a system that restarts workers, two instances must never allocate from the same worker namespace at the same time. A unique identifier still does not make a retry idempotent. For that, a repeated logical request also has to carry the identifier created for the first attempt.

## Design 4: a distributed key–value store

**Requirements.** `put(key, value)` and `get(key)` for small values (under 1 MB), with high availability and low latency, horizontal scalability to petabytes, and tunable consistency. This is the Dynamo-style design that underlies many feature stores and session stores.

**Estimates.** Assume 10 billion keys of 1 KB on average, 10 TB of data, replicated three times for 30 TB, and 500,000 operations per second. With nodes holding 2 TB each, the cluster needs at least 15 nodes for storage, and more for throughput and headroom.

**Design.**

```text
client --> any node (coordinator for this request)
              | consistent hashing with virtual nodes: preference list of N replicas
              v
   replica A      replica B      replica C        (each: commit log + memtable + SSTables, LSM)
       \             |             /
        gossip membership, failure detection, hinted handoff, Merkle-tree anti-entropy
```

**Deep dive: partitioning and replication.** Keys are placed on a consistent-hash ring with a few hundred virtual nodes per physical node, so that adding a node moves only about $1/n$ of the data and load is balanced (Chapter 70 and its laboratory). Each key is stored on the next $N$ distinct physical nodes clockwise (its preference list), placed in different racks or zones.

**Deep dive on quorum reads and writes.** Let $N$ be the number of replicas for one key. The coordinator asks all of them to write, then acknowledges after $W$ have durably stored the value. A reader collects $R$ replies and picks the largest version under a shared, well-defined version order. Suppose a write completed before the read began. If their two groups were disjoint, they would contain $W+R$ different replicas out of $N$. When $W+R>N$, that is impossible. At least one read reply must therefore come from a replica that acknowledged the write. If replicas keep their versions or advance them, the reply is at least as recent as that write.

Intersection establishes that lower bound. Now trace a write that is still in progress. Start with version 1 at replicas A, B and C, and set $R=W=2$. Version 2 reaches A first. A read from A and B returns 2, then a later read from B and C returns 1 while the write is still outstanding. The reads went backwards. A register algorithm can prevent the reversal by having a reader write its chosen version back to a write quorum before replying, with replicas refusing to overwrite newer versions. In this example, after a write-back to A and B, a later read from B and C finds at least version 2 at B. A timed-out write may still have reached a replica and become visible. An API that promises definitive failure needs a separate way to resolve such outcomes.

The argument assumes both quorums come from the same $N$ home replicas. A *sloppy quorum* may count a substitute outside that set. A write to A and substitute D can be disjoint from a read of B and C. With three home replicas, $W=R=2$ balances the number of replies needed. $W=1,R=3$ favours write latency and $W=3,R=1$ favours read latency. A coordinator contacting all three waits according to the response times of the first $W$ or $R$ successful replies.

**Deep dive: versions and conflicts.** With leaderless replication, two clients can write the same key concurrently through different coordinators. Each value carries a version: a **vector clock** records, for each replica, how many updates it has coordinated, which lets the system tell whether one version descends from another (discard the older) or whether they are concurrent (keep both and let the reader merge, or resolve by last-writer-wins). Last-writer-wins by timestamp is simple and loses concurrent updates, which is acceptable for caches and features and unacceptable for shopping carts.

**Deep dive: failures.** Nodes detect failures with a gossip protocol: each node periodically exchanges heartbeat counters with a few random peers, and a node whose counter stops increasing is suspected. If a replica is down during a write, another node accepts the write with a **hint** and hands it off when the replica returns (sloppy quorum). This keeps writes available during failures at the cost of the intersection guarantee above; Chapter 70 quantifies how stale partial quorums are. Replicas that missed updates for a long time are repaired by **anti-entropy**: replicas compare Merkle trees of their key ranges and exchange only the ranges whose hashes differ. Reads that see stale replicas repair them (read repair).

**The storage engine.** Each node uses an LSM tree: writes go to a commit log and an in-memory table, which is flushed to sorted files; reads check the memory table and then the files, skipping files with Bloom filters; compaction merges files and drops overwritten values and expired deletion markers (tombstones).

**Follow-up questions.** *How do you support range scans?* Use range partitioning instead of hashing, at the cost of hot spots for sequential keys. *How do you add strong consistency?* Use a consensus group (Raft) per partition, as in many modern stores, giving linearizable operations at the cost of a leader per partition and higher write latency.

## Design 5: a distributed cache

**Requirements.** A shared in-memory cache in front of databases and services: `get`, `set` with time to live, and `delete`, at very high throughput (millions of operations per second), sub-millisecond latency, and capacity of terabytes. The cache may lose data (it is not the source of truth), but stale data must be bounded.

**Estimates.** For 5 TB of cached data on machines with 256 GB of memory, of which about 200 GB is usable, the cluster needs 25 machines, more with replication. A single in-memory server handles a few hundred thousand simple operations per second, so 5 million operations per second needs 20 to 50 servers; capacity and throughput give similar sizes here.

**Design.**

```text
application --> client library (consistent hashing over cache nodes, local near-cache for hot keys)
                     |
          cache node 1 ... cache node n   (in-memory hash table + LRU/LFU eviction, optional replica)
                     ^
          configuration service (membership; clients are notified of node changes)
```

**Deep dive: cache patterns.** In **cache-aside** (the most common), the application reads the cache, and on a miss reads the database and writes the value into the cache with a time to live. In **read-through**, the cache itself loads from the database on a miss. In **write-through**, writes go to the cache and synchronously to the database; in **write-back**, writes go to the cache and are flushed to the database later, which is fast and risks losing writes. For cache-aside, the safe update order is to write the database and then delete (not update) the cache entry, so that a concurrent reader cannot reinsert a stale value after the update; a short time to live bounds any remaining inconsistency.

**Deep dive: eviction.** Least-recently-used (LRU) eviction keeps recently accessed keys, implemented as a hash map plus a doubly linked list so that access and eviction are $O(1)$ (Chapter 112 implements it). Least-frequently-used (LFU) keeps popular keys and resists one-off scans that would flush an LRU cache. Practical caches approximate LRU by sampling a few keys and evicting the oldest, which avoids the memory of a full list.

**Deep dive: failure modes.** A **stampede** happens when a popular key expires and thousands of requests miss at once and all query the database. Remedies: let one request recompute the value while others wait or receive the stale value (request coalescing), refresh popular keys before expiry with a probability that rises as expiry approaches, and add random jitter to times to live so that many keys do not expire together. A **hot key** (a celebrity profile) can saturate one cache node; remedies are a near-cache in each application instance and replicating the key under several suffixed names. When a cache node fails, consistent hashing moves only its keys to other nodes, but those keys all miss, so the database sees a burst; capacity planning must include it.


**Quantitative core: hit ratio against size, and stampedes.** How large should the cache be? Under the independent-reference model, key $i$ is requested at rate $\lambda_i$ independently of the past. For an LRU cache of $C$ keys, the **Che approximation** (Che, Tung and Wang, 2002; justified asymptotically by Fricker, Robert and Roberts, 2012) treats the time for which a key stays in the cache after its last request as a constant $T_C$, the *characteristic time*. A key is then present when requested if it was requested within the last $T_C$, with probability $1-e^{-\lambda_iT_C}$, and $T_C$ solves "the expected number of keys in the cache equals $C$":

```math
\sum_i\left(1-e^{-\lambda_iT_C}\right)=C,\qquad \text{hit ratio}=\frac{\sum_i\lambda_i\left(1-e^{-\lambda_iT_C}\right)}{\sum_i\lambda_i}.
```

The approximation turns cache sizing into a one-line computation from a fitted popularity distribution. It is accurate for large caches and moderate skew. For a Zipf law with exponent below 1 it predicts the diminishing returns seen in practice: each tenfold increase in size buys a smaller increase in hit ratio. The laboratory compares it with a simulated LRU cache for Zipf(0.8) popularity over 10,000 keys. At sizes 100, 1,000 and 3,000, the simulated hit ratios are 0.156, 0.436 and 0.658, and the approximation gives 0.157, 0.437 and 0.659. Real traffic is not independent: bursts and scans make LRU worse and frequency-aware policies better, which is why the measured miss-ratio curve (Chapter 145) remains the final arbiter.

A stampede has a simple model. A key requested at rate $\lambda$ takes $\delta$ seconds to recompute. Without coalescing, every request that arrives between the expiry and the end of the first recomputation also misses and recomputes, so each expiry causes about $1+\lambda\delta$ recomputations. **Probabilistic early expiration** (Vattani, Chierichetti and Lowenstein, VLDB 2015) lets each request recompute early, while the old value is still served, if $t-\delta\beta\ln U\ge t_{\mathrm{expiry}}$ with $U$ uniform on $(0,1]$. The probability of recomputing rises smoothly as expiry approaches, so typically one request refreshes the value before it expires. The laboratory, with a 200 ms recomputation, finds 3.1, 20.9 and 201.4 recomputations per expiry at 10, 100 and 1,000 requests per second, against $1+\lambda\delta$ of 3, 21 and 201. With early expiration ($\beta=1$) the figures are 2.24, 2.83 and 2.68, bounded independently of the rate. Request coalescing (one recomputation, everyone else waits) reduces the count to one but needs coordination.

```python
# Laboratory: LRU hit ratio under Zipf popularity against the Che approximation; probabilistic early expiration.
from collections import OrderedDict
rng_d5 = random.Random(1435)
N, alpha = 10_000, 0.8
w = [1 / (i + 1) ** alpha for i in range(N)]; Z = sum(w); p = [x / Z for x in w]
def che(C):
    lo, hi = 0.0, 1e9                                   # solve sum_i (1 - exp(-p_i T)) = C for the characteristic time T
    for _ in range(200):
        T = (lo + hi) / 2
        lo, hi = (T, hi) if sum(1 - math.exp(-pi * T) for pi in p) < C else (lo, T)
    return sum(pi * (1 - math.exp(-pi * T)) for pi in p)
def lru_sim(C, n_req=300_000):
    cache, hits = OrderedDict(), 0
    keys = rng_d5.choices(range(N), weights=p, k=n_req)
    for i, k in enumerate(keys):
        if k in cache: cache.move_to_end(k); hits += i >= n_req // 3        # measure after warm-up
        else:
            cache[k] = True
            if len(cache) > C: cache.popitem(last=False)
    return hits / (n_req - n_req // 3)
for C in (100, 1000, 3000):
    sim, approx = lru_sim(C), che(C)
    print(f"Zipf(0.8) over 10,000 keys, LRU size {C:5d}: simulated hit ratio {sim:.3f}, Che approximation {approx:.3f}")
    assert abs(sim - approx) < 0.02
# Stampede: a key requested at rate lam per second takes delta seconds to recompute, and nothing coalesces requests.
# Plain expiry: every request between the expiry and the end of the first recomputation misses and recomputes.
# Probabilistic early expiration (XFetch): a request at time t < expiry recomputes early, while the old value is still
# served, if t - delta * beta * ln(U) >= expiry with U uniform on (0, 1].
def recomputes_per_expiry(lam, early, delta=0.2, beta=1.0, ttl=60.0, cycles=300):
    total = 0
    for _ in range(cycles):
        # Value computed at time 0, expiring at ttl. Arrivals are memoryless, so the simulation starts where an early
        # recomputation has non-negligible probability (exp(-20) per request before that point).
        t, done_at, count = (max(0.0, ttl - 20 * delta * beta) if early else ttl), math.inf, 0
        while t < done_at:
            t += rng_d5.expovariate(lam)
            if t >= done_at: break
            if t >= ttl or (early and t - delta * beta * math.log(1 - rng_d5.random()) >= ttl):
                count += 1; done_at = min(done_at, t + delta)
        total += count
    return total / cycles
for lam in (10, 100, 1000):
    plain, xf = recomputes_per_expiry(lam, False), recomputes_per_expiry(lam, True)
    print(f"{lam:5d} requests/s, 200 ms recompute: recomputations per expiry, plain {plain:6.1f} (1 + lam delta = {1 + lam * 0.2:5.0f}), early expiration {xf:.2f}")
    assert abs(plain - (1 + lam * 0.2)) < 0.15 * (1 + lam * 0.2) and xf < 4
```

**Follow-up questions.** *How large should the cache be?* Measure the hit rate as a function of size on a sample of traffic; under a Zipf-like popularity distribution, a small fraction of keys gives most hits, and returns diminish. *How do you keep the cache consistent across regions?* Each region has its own cache, and invalidations are broadcast through the replication log of the database (change data capture).

## Design 6: a web crawler

**Requirements.** Crawl billions of web pages, for example to build a search index or a pretraining corpus, revisiting pages at rates that match how often they change, while being polite to websites (respecting `robots.txt` and limiting request rates per host), robust to traps and malicious content, and deduplicating content.

**Estimates.** One billion pages per month is about 400 pages per second; at 100 KB per page, 40 MB/s of download bandwidth and 100 TB of raw content per month (much less after compression and deduplication). Politeness limits each host to perhaps one request per second, so throughput comes from crawling many hosts in parallel: 400 pages per second needs at least 400 hosts active at any time, and in practice tens of thousands.

**Design.**

```text
seed URLs --> URL frontier (priority queues + per-host politeness queues)
                   |
              fetchers (DNS cache, robots.txt cache, HTTP) --> content store (object storage)
                   |
              parser --> link extractor --> URL filter (seen-URL set, traps, robots) --> frontier
                   |
              dedup (content fingerprints, near-duplicate detection) --> index / corpus pipeline
```

**Deep dive: the URL frontier.** The frontier decides what to fetch next and when. It has two layers: front queues by priority (importance of the page, estimated change rate, freshness need), and back queues, one per host, each served no more often than the host's politeness limit. A selector takes URLs from front queues by priority and routes them to the back queue of their host; fetcher threads take the next host whose waiting time has elapsed (a heap keyed by next-allowed time). This guarantees politeness without idle fetchers.

**Deep dive: deduplication.** The seen-URL set has billions of entries; a Bloom filter in memory answers "possibly seen" with a small false-positive rate (a URL wrongly skipped), which is acceptable, backed by a persistent store for exact checks when needed. Content deduplication compares fingerprints: an exact hash catches identical copies, and **SimHash** or **MinHash** with locality-sensitive hashing catches near-duplicates (pages differing in boilerplate). For pretraining corpora, near-duplicate removal at document and paragraph level substantially improves data quality (Chapter 90).

**Deep dive: revisit policy.** Pages change at different rates. If changes are modelled as a Poisson process with rate $\lambda$, a page revisited every $T$ is stale at a random time with probability $1-(1-e^{-\lambda T})/(\lambda T)$. Revisiting fast-changing pages more often maximises freshness for a fixed crawl budget, although giving all the budget to the fastest-changing pages is not optimal, because pages that change faster than they can be revisited stay stale anyway.

**Failures and adversaries.** Spider traps (calendars with infinite pages, session identifiers in URLs) are limited by URL normalisation, depth and per-host page caps. Fetchers fail independently; the frontier is persisted so that a restart resumes. Malicious content is parsed in sandboxes.

**Follow-up questions.** *How do you distribute the crawler?* Partition hosts across crawler nodes by hashing the host name, so that each host's politeness is enforced by one node. *How do you prioritise?* Combine link-based importance (a PageRank-like score), domain quality and freshness need; for a pretraining corpus, add a learned quality classifier.

## Design 7: a news feed

**Requirements.** Users follow other users and see a feed of recent posts from the accounts they follow, newest or best first, with pagination. Posting must be fast; the feed must appear within a few seconds of a post and load in under 200 ms. Some accounts have tens of millions of followers.

**Estimates.** Assume 500 million daily active users, each opening the feed 10 times a day: $5\times10^9/10^5=50{,}000$ feed reads per second on average, perhaps 150,000 at peak. Assume 50 million posts per day, about 600 per second. The average user follows 200 accounts, but the distribution of followers is extremely skewed.

**Interface and data model.**

```text
POST /posts {text, media_ids}            GET /feed?cursor=...&limit=20
posts(post_id PK, author_id, created_at, body, media)      follows(follower_id, followee_id)
feed_cache(user_id -> list of (post_id, score))              # precomputed per user
```

**The central decision: fan-out on write or on read.** In **fan-out on write** (push), when a user posts, a worker inserts the post identifier into the precomputed feed list of each follower. Reading a feed is then one lookup, which makes reads cheap; writes cost one insert per follower. In **fan-out on read** (pull), a feed is assembled at read time by fetching recent posts from every followee and merging them, which makes posting free and reading expensive (200 followees means 200 lookups, although they can be batched and cached).

Push fails for celebrities: one post by an account with 50 million followers requires 50 million inserts, which at 1 million inserts per second takes nearly a minute and must be repeated for every post. Pull fails for heavy readers who follow thousands of accounts. The standard answer is **hybrid**: push posts from ordinary accounts into followers' feeds; do not push from accounts above a follower threshold (say 100,000); at read time, merge the precomputed feed with recent posts from the few celebrities the user follows, which are cheap to fetch because every reader requests the same few celebrity timelines and they stay in cache.

**High-level design.**

```text
post --> post service --> posts store + media store
              |
              +--> fan-out queue --> fan-out workers --(ordinary authors)--> feed cache per follower
                                                     (celebrity authors skipped)
feed read --> feed service --> feed cache (precomputed ids) + celebrity timelines (cached)
                   |                 merge, filter (blocked, deleted), rank
                   v
              hydrate posts (post cache, author cache, counters) --> response
```

**Deep dive: ranking.** A chronological feed merges by time. A ranked feed scores candidates from the precomputed list and other sources with a model predicting engagement and negative feedback; Chapter 78 and the Meta-style mocks in Chapter 137 develop this part. In an interview for a general design round, it is enough to say that ranking is a stage between candidate assembly and hydration and that it needs features served with low latency.

**Deep dive: storage and caching.** Feed lists are kept for active users only (a user inactive for 30 days gets their feed rebuilt by pull on return), store only identifiers (8 to 16 bytes each, a few hundred per user), and live in an in-memory store partitioned by user. Posts are hydrated from a post cache. Deleted or edited posts are handled at read time by filtering against the post store, so fan-out need not be undone.

**Failures.** If fan-out workers lag, feeds are stale but still served; the queue absorbs bursts. If the feed cache loses a partition, affected users' feeds are rebuilt by pull. Monitoring tracks fan-out lag (time from post to appearance in feeds) as a key service-level indicator.


**Quantitative core: what the push threshold buys.** Let author $a$ have $f_a$ followers and post at rate $p_a$, and let each user read the feed $\rho$ times a day. Pushing $a$ costs $p_af_a$ feed inserts per day. Pulling $a$ costs one timeline fetch on each feed read of each follower, $\rho f_a$ per day. Both are proportional to $f_a$, so the threshold is not justified by total operation counts: for an author who posts less often than followers read, pushing is the cheaper of the two by count.

Three other quantities justify it. The first is *the fan-out latency of one post*: $f_a$ inserts at a sustained rate $X$ take $f_a/X$ seconds, so a 50-million-follower post at a million inserts per second takes 50 seconds, violating a "feed within seconds" requirement for everyone. The second is *burstiness*: the inserts of one celebrity post arrive at once and compete with every other author's fan-out. The third is *cost per operation*: pulled timelines are few and are fetched by everyone, so they stay in cache and a fetch is cheap, whereas pushes write to millions of distinct cold lists. The threshold $h$ is chosen so that the worst post fans out within the latency target, $h\le X\cdot t_{\max}$, and so that the number of pulled timelines per read, $\sum_{f_a>h}f_a/U$ for $U$ users, stays small enough to merge within the read budget.

The laboratory draws one million accounts with Pareto(1.1) follower counts (mean 155, median 37, top 0.1 percent holding 34 percent of follow edges). With no threshold, pushing costs 180 inserts per second and the largest account's post takes 2.45 s at a million inserts per second. A threshold of 100,000 cuts inserts only to 147 per second, but the worst post now fans out in 0.10 s. The price is 28.5 pulled timelines per read, 3,297 fetches per second, all to 75 timelines that stay cached. A threshold of 10,000 means 54 pulled timelines per read over 1,108 timelines, which begins to strain the read path. At the chapter's scale of 500 million users the same proportions hold. The design choice is therefore about tail latency and the cost per operation, not about the total number of operations.

```python
# Laboratory: fan-out under a heavy-tailed follower distribution, and the push threshold.
# One million accounts with Pareto(1.1) follower counts; every account posts 0.1 times a day; each user reads the feed
# 10 times a day. Pushing a post costs one insert per follower; pulling an author costs one timeline fetch per feed read
# of each follower (served from a cache, since few authors are pulled and all readers fetch the same timelines).
rng_d7 = random.Random(1437)
U = 1_000_000
followers = sorted((int(rng_d7.paretovariate(1.1) * 20) for _ in range(U)), reverse=True)
F = sum(followers)
print(f"mean followers {F / U:.0f}, median {followers[U // 2]}, largest {followers[0]:,}; top 0.1% of accounts hold "
      f"{100 * sum(followers[:U // 1000]) / F:.0f}% of follow edges")
rows = {}
for h in (math.inf, 1_000_000, 100_000, 10_000):
    pushed = sum(f * 0.1 for f in followers if f <= h) / 86_400               # feed inserts per second
    pulled_per_read = sum(f for f in followers if f > h) / U                  # celebrity timelines fetched per feed read
    fetches = pulled_per_read * 10 * U / 86_400                                # timeline fetches per second
    distinct = sum(1 for f in followers if f > h)                              # distinct timelines that must stay cached
    worst_post = max([f for f in followers if f <= h], default=0) / 1e6       # seconds of fan-out at 1M inserts/s
    rows[h] = (pushed, pulled_per_read, worst_post)
    print(f"threshold {h:>12,}: push {pushed:5.0f} inserts/s, worst post fans out in {worst_post:5.2f} s; pull "
          f"{pulled_per_read:5.2f} timelines per read = {fetches:6.0f} fetches/s over {distinct:5d} cached timelines")
assert rows[100_000][2] < rows[math.inf][2] / 10 and rows[100_000][0] < rows[math.inf][0] and rows[10_000][1] > rows[100_000][1]
```

**Follow-up questions.** *How do you paginate a feed that changes while the user scrolls?* Use a cursor that encodes the position (score or timestamp and post identifier of the last item), not an offset. *How do you handle a user who follows a celebrity and is followed by millions?* The two directions are independent: the user's own posts are pushed or not according to their follower count; their feed pulls the celebrity's posts.

## Design 8: a chat and messaging service

**Requirements.** One-to-one and group conversations (groups up to a few hundred members), real-time delivery when the recipient is online, storage and later delivery when offline, message history on several devices, read receipts and presence (online/last seen). Messages must not be lost and must appear in the same order to all participants of a conversation.

**Estimates.** Assume 500 million daily users sending 40 messages a day: $2\times10^{10}$ messages per day, about 230,000 per second on average and perhaps 700,000 at peak. At 100 bytes per message plus metadata, about 3 TB per day before replication. Assume 100 million concurrent connections; at roughly 10 KB of memory per idle connection and 100,000 to 1 million connections per gateway server, a few hundred to a thousand gateway servers.

**Interface.** Clients keep a persistent connection (WebSocket or a custom protocol over TCP) to a gateway, because polling would waste resources and add latency. Messages: `send(conversation_id, client_msg_id, body)`, server events `message`, `ack`, `receipt`, `presence`.

**Data model.**

```text
messages(conversation_id, seq, sender_id, client_msg_id, body, sent_at)   # partition by conversation_id
conversations(conversation_id, members, last_seq)
inbox(user_id -> per-device delivery cursor per conversation)
```

**High-level design.**

```text
device <==persistent connection==> gateway (holds connections) <--> session registry (user/device -> gateway)
                                       |
                                 chat service: assign seq per conversation, persist, then route
                                       |                         |
                         message store (partitioned       routing: online -> recipient gateways
                         by conversation, replicated)              offline -> push notification service
```

**Deep dive: ordering.** Global ordering is unnecessary; ordering within a conversation is what users see. The chat service assigns each message a sequence number from a per-conversation counter, which is atomic because all writes for one conversation go to the shard that owns it. Clients display messages in sequence order and detect gaps (a missing sequence number means a message to fetch).

**Deep dive: delivery guarantees.** The sender's client attaches a client-generated message identifier; the server persists the message (idempotently: a retried send with the same identifier is not stored twice) and only then acknowledges to the sender, who shows one tick. Delivery to recipients is at-least-once: each device acknowledges receipt, and the server keeps a per-device cursor; on reconnection a device asks for everything after its cursor. Duplicates are discarded by the client using the message identifier. Read receipts are ordinary messages of a special type.

**Deep dive: groups and presence.** For small groups, the service fans the message out to each member's gateway (fan-out on write is fine because groups are small). Presence is expensive at scale because status changes fan out to every contact; it is made cheaper by sending presence only to contacts who currently have the conversation open, batching updates, and using heartbeats with a timeout (a user is offline if no heartbeat for 30 to 60 seconds).

**Deep dive: end-to-end encryption.** With end-to-end encryption, the server stores and routes ciphertext it cannot read; keys are exchanged between devices (the Signal protocol uses a double ratchet). The design consequence is that server-side features such as search and spam classification must run on the device or on metadata.

**Failures.** If a gateway crashes, its devices reconnect to another gateway and resynchronise from their cursors; nothing is lost because messages were persisted before acknowledgement. If a storage shard fails over, the sequence counter must continue from the last committed value, which a consensus-replicated shard guarantees.

**Follow-up questions.** *How do you support very large channels (100,000 members)?* Switch to fan-out on read: members pull from the channel's log when they open it, and only notifications are pushed. *How do you find which gateway a user is connected to?* A session registry (an in-memory key–value store with time to live refreshed by heartbeats).

## Design 9: a notification system

**Requirements.** Services send notifications to users via push (iOS, Android), SMS and e-mail; users have preferences (channels, quiet hours, opt-outs); some notifications are time-critical (security codes) and others are marketing; no user should receive duplicates or be flooded.

**Estimates.** Assume 1 billion notifications per day (about 12,000 per second on average, with marketing campaigns causing peaks of 100,000 per second or more). Third-party providers (Apple Push Notification service, Firebase Cloud Messaging, SMS gateways, e-mail providers) impose their own rate limits.

**Design.**

```text
producer services --> notification API (validate, idempotency key) --> priority queues
                                                                          |
               preferences + templates + rate/frequency limits <-- workers per channel
                                                                          |
                                         APNs / FCM / SMS gateway / e-mail provider
                                                                          |
                                        delivery status, retries (backoff), dead-letter queue, analytics
```

**Deep dive: reliability and duplicates.** The API accepts a request with an idempotency key and stores it before enqueueing; queues are durable. Workers retry provider failures with exponential backoff and jitter, and move permanently failing messages to a dead-letter queue. Providers may themselves deliver duplicates, so exactly-once delivery to the device is not achievable; the system aims for at-least-once with deduplication by notification identifier on the device where possible.

**Deep dive: priorities and fairness.** Separate queues for critical, transactional and marketing traffic prevent a campaign of 100 million marketing messages from delaying a password reset. Per-user frequency caps (for example no more than three marketing notifications per day) and quiet hours are checked by workers before sending, using a fast store of recent sends per user.

**Where machine learning enters.** Which notification to send, through which channel, and when, can be optimised by models that predict engagement and the probability of an opt-out; the objective must penalise opt-outs, because a user who disables notifications is lost to every future message. Chapter 100 works a design for notification ranking.

**Follow-up questions.** *How do you send a campaign to 100 million users?* A scheduler splits the audience into batches and feeds them at a rate the providers and downstream services can absorb, honouring each user's local time. *How do you track whether a notification was opened?* The client reports opens with the notification identifier; the analytics pipeline joins sends and opens.

## Design 10: ad-click aggregation

**Requirements.** Count clicks (and impressions) on ads per ad and per minute, with filters such as country and campaign, so that advertisers see near-real-time dashboards and billing uses accurate totals. Billing totals must be exact: no lost and no double-counted clicks. Queries over the last few minutes should return within seconds; corrections must be possible when fraudulent clicks are identified later.

**Estimates.** Assume 1 billion clicks per day (about 12,000 per second on average, 50,000 at peak) across 2 million ads. Each event is about 100 bytes, so raw events are 100 GB per day. Aggregates per ad per minute: at most 2 million ads times 1,440 minutes per day, but only active ads produce rows, perhaps 10 to 100 million rows per day.

**Design.**

```text
ad servers / click redirect --> click log (partitioned by ad_id, retained 7 days)
                                     |                                   |
                       stream aggregator (event-time,          raw event archive (object storage)
                       1-minute tumbling windows,                        |
                       watermark, dedup by click_id)          daily batch recomputation (reconciliation)
                                     |                                   |
                         aggregate store (ad_id, minute) <---- overwrite with batch results
                                     |
                         query service --> dashboards, billing
```

**Deep dive: exactly-once counting.** Clicks can be duplicated by client retries and by the log's at-least-once delivery. Each click carries a unique identifier assigned at the redirect, and the aggregator deduplicates within a window using a set of recent identifiers (or a Bloom filter with exact fallback). The aggregator's output and its consumption offsets must be committed atomically, so that a restarted aggregator neither loses nor repeats a window: stream processors achieve this with checkpoints of state and offsets together, and with idempotent writes keyed by (ad, minute) so that rewriting a window gives the same row.

**Deep dive: event time and late events.** Clicks are aggregated by when they happened, not when they arrived. The aggregator keeps windows open until the watermark (its estimate of the oldest event still in flight, for example the latest event time minus 30 seconds) passes the end of the window, then emits the count. Once the watermark reaches a window's end, the aggregator emits its first count. An event for that already emitted window can trigger an update if late revisions are allowed. Otherwise it is picked up by batch recomputation. This **lambda-style reconciliation**, a fast streaming estimate corrected by a batch recomputation over the archived raw events, is common for billing.

**Deep dive: hot ads.** A single viral ad can produce a large share of clicks, overloading one partition of the aggregator. The remedy is to pre-aggregate: split the hot key into sub-keys (`ad_id#k` for random $k$ in 1 to 16), count each, and sum the sub-counts in a second stage.

**Fraud and corrections.** Invalid clicks (bots, click farms) are detected by rules and models (Chapter 80) with some delay; corrections are written as negative adjustments keyed by click identifier, so that totals can be recomputed and billing adjusted with an audit trail.


**Quantitative core on lateness and reporting delay.** Let $M$ be the greatest event timestamp seen before the new event arrives and let $L$ be the configured lag. This example uses watermark $M-L$. An event with timestamp $t< M-L$ is behind that watermark. For tumbling one-minute windows, which divide time into non-overlapping intervals, its window ends at $60(\lfloor t/60\rfloor+1)$. The first result for the window has been emitted when that end is at or below $M-L$.

For example, the greatest timestamp seen might be 70 seconds and the lag 20 seconds, giving a watermark of 50. An incoming event stamped 40 is behind the watermark, but its window is $[0,60)$ and remains open. If a later event advances the greatest timestamp to 81, the watermark becomes 61 and the window emits. A newly arriving event stamped 40 now belongs to a window already emitted.

At a high event rate, $M$ can stay close to wall-clock time if at least some recent messages arrive quickly. Under that approximation, the fraction of events *behind the watermark* is close to $P(D>L)$, where $D$ is the delivery delay. Emission requires one additional wait: the time from the given event's timestamp to that window's end. Batch reconciliation over archived events lets the dashboard emit early while billing uses corrected totals.

The laboratory simulates 200,000 events at 200 per second with lognormal delays, a two-second median and log-scale standard deviation of 1. It compares the fraction behind the watermark with the probability that a delay exceeds $L$. It separately measures arrivals for windows already emitted, which must be a subset of the first fraction.

```python
# Laboratory: distinguish events behind the watermark from emitted windows.
rng_d10 = random.Random(14310)
def late_fraction(L, n=200_000, rate=200.0, mu=math.log(2.0), sigma=1.0):
    ev = []; t = 0.0
    for _ in range(n):
        t += rng_d10.expovariate(rate); ev.append((t + rng_d10.lognormvariate(mu, sigma), t))   # (arrival, event time)
    ev.sort()
    max_event = -math.inf
    behind, after_emission = 0, 0
    for arrival, et in ev:
        watermark = max_event - L
        window_end = 60 * (math.floor(et / 60) + 1)
        behind += et < watermark
        after_emission += window_end <= watermark
        max_event = max(max_event, et)
    return behind / n, after_emission / n
for L in (2, 10, 30, 120):
    sim, closed = late_fraction(L)
    tail = 0.5 * math.erfc((math.log(L) - math.log(2.0)) / math.sqrt(2))      # P(delay > L) for the lognormal
    print(f"lag {L} s: behind watermark {100 * sim:.3f}%, "
          f"after emission {100 * closed:.3f}%, delay tail {100 * tail:.3f}%")
    assert closed <= sim <= tail + 1e-4
    if L <= 60:
        assert sim >= 0.6 * tail

assert 40 < 70 - 20 < 60
assert 60 <= 81 - 20
```

**Follow-up questions.** *Why not write each click to a database and count with SQL?* At 50,000 writes per second with hot rows, the database becomes the bottleneck and concurrent counter updates conflict; pre-aggregation in the stream reduces writes by orders of magnitude. *How do you query arbitrary filters?* Store aggregates in a columnar analytical store with the filter dimensions as columns.

## Design 11: search autocomplete (typeahead)

**Requirements.** As a user types a query, suggest the top 5 to 10 completions within about 100 ms of each keystroke, ranked by popularity and personalised where possible, updated as trends change (within hours or minutes), and filtered for offensive suggestions.

**Estimates.** Assume 10 billion searches per day, with about 10 keystrokes each and suggestion requests on most keystrokes after debouncing: on the order of $10^{11}/10^5=10^6$ requests per second on average. Each request must be served from memory.

**Design.**

```text
keystrokes (debounced) --> CDN/edge cache for short prefixes --> suggestion service
                                                                      |
                                    in-memory trie shards (by prefix), each node stores top-k completions
                                                                      ^
query logs --> aggregation (counts per query per hour, decayed) --> trie builder --> versioned snapshots
                      |
           filters: offensive/blocked terms, legal removals
```

**Deep dive: the data structure.** A trie maps prefixes to nodes. Finding completions by traversing the subtree under the prefix is too slow for short prefixes with millions of descendants, so each node stores its precomputed top-$`k`$ completions; a lookup is then $O(\text{prefix length})$. The cost is memory (each node stores $k$ references) and rebuild time. Updating counts in place for every search would cause write contention, so tries are rebuilt from aggregated logs periodically (hourly or daily) and swapped atomically; a small real-time layer adds trending queries between rebuilds.

**Deep dive: ranking.** Popularity with time decay, $\text{score}=\sum_i w\cdot 2^{-(t-t_i)/h}$ with half-life $h$, keeps suggestions current. Personalisation blends global suggestions with the user's recent queries and context (location, language); a lightweight ranking model can reorder a candidate set of a few dozen completions. Filters remove offensive completions before they are served, which is a safety requirement, not an optimisation.

**Deep dive: scaling.** Short prefixes (one or two characters) are requested constantly and have the same answer for everyone in a region, so they are cached at the edge. Trie shards are partitioned by prefix ranges chosen to balance load (prefixes beginning with "s" are far more common than "x"), and replicated for throughput.

**Follow-up questions.** *How do you support typos?* Use edit-distance search over the trie with a small budget, or a separate spelling-correction model. *How do you support multiple languages?* Separate tries per language and locale.

## Design 12: a leaderboard and top-K service

**Requirements.** Two variants appear in interviews. (a) A game leaderboard: players' scores update in real time and players ask for the top 100 and for their own rank among millions of players. (b) Trending items: the top-$`K`$ most frequent items (hashtags, songs, products) over the last hour or day, from a stream of billions of events.

**Leaderboard design.** Keep scores in a sorted structure that supports update, top-$`k`$ and rank queries in $O(\log n)$: a balanced tree or skip list ordered by score (Redis sorted sets are skip lists with a hash map). For 10 million players, one sorted set fits in memory (about 1 GB). Rank of a player is the number of players with a higher score, computed in $O(\log n)$ with subtree sizes. For hundreds of millions of players, shard by score range so that the top shard holds the leaders; a player's rank is the sum of the sizes of the higher shards plus the rank within their shard.

**Top-K over a stream.** Exact counting of every distinct item over a day may need too much memory. A **count-min sketch** estimates counts with bounded overestimation in fixed memory: with width $w=\lceil e/\varepsilon\rceil$ and depth $d=\lceil\ln(1/\delta)\rceil$, each estimate exceeds the true count by at most $\varepsilon N$ with probability at least $1-\delta$, where $N$ is the stream length. A min-heap of size $K$ keeps the current top items by estimated count. The **space-saving** algorithm is an alternative that tracks $K'$ counters directly and is often more accurate for heavy hitters.

**Distributed design and windows.**

```text
events --> partitioned log --> per-partition counters per 1-minute window (sketch + local top-K')
                                      |
                           merge step: sum sketches (they add), merge candidate sets, recount, top-K
                                      |
                           sliding window = sum of last 60 one-minute summaries --> top-K store --> API
```

Sketches from different partitions can be added cell by cell, which makes them mergeable. A sliding hour is the sum of the last 60 one-minute summaries; older summaries drop out of the sum.

**Follow-up questions.** *Can top-$`K`$ be computed exactly by merging local top-$`K`$ lists?* No: an item can be just below the cut in every partition and still be in the global top-$`K`$. Each partition must report more candidates ($K'>K$), and their counts must then be computed exactly or from the merged sketch. *What about spam and manipulation?* Count distinct users rather than events (with a HyperLogLog per item when needed) and filter accounts flagged as automated.

## Design 13: a distributed message queue

**Requirements.** Producers publish messages to named topics; consumers read them, in order within a partition, at their own pace; messages are durable and retained for a configured time (for example seven days) so that consumers can replay; throughput of millions of messages per second; consumer groups share the work of a topic. This is the design of a Kafka-like log, which Chapter 70 introduced and which appears inside many machine-learning systems as the event backbone.

**Estimates.** Assume 1 million messages per second of 1 KB, 1 GB/s ingress; replicated three times, 3 GB/s of disk writes across the cluster; seven days of retention is $10^9\times604{,}800\approx600$ TB per replica, 1.8 PB in total. With brokers writing 200 MB/s sequentially each, at least 15 brokers for write bandwidth, more for storage.

**Design.**

```text
producers --(batch, compress, partition by key)--> broker = leader of partition p
                                                     |   append to segment files (sequential I/O)
                                                     |   replicate to followers (in-sync replicas)
consumers (group) <--(fetch from offset, zero-copy)-- broker
        |
   commit offsets per partition --> offsets topic
controller (consensus): partition leaders, membership, reassignment
```

**Deep dive: the log.** Each topic is split into partitions; each partition is an append-only sequence of messages identified by offsets, stored as segment files on disk. Appends are sequential writes, and reads by consumers that keep up are served from the operating system's page cache; sending file data directly from the page cache to the network socket (zero-copy) makes reads cheap. Retention deletes whole old segments, which is cheaper than deleting individual messages. Ordering is guaranteed within a partition only, so messages that must be ordered relative to each other (all events of one user) are given the same key, which maps to one partition.

**Deep dive: replication and durability.** Each partition has a leader and followers; followers fetch from the leader. The set of followers that are caught up is the in-sync replica set. A producer that requests acknowledgement from all in-sync replicas (and a minimum in-sync count of 2 out of 3) never loses an acknowledged message unless all in-sync replicas fail. If the leader fails, the controller (itself replicated by consensus) elects a new leader from the in-sync set. Choosing a leader outside the set ("unclean election") restores availability at the cost of losing messages, an explicit trade-off.

**Deep dive: consumer groups and delivery semantics.** A consumer group divides the partitions of a topic among its members; each partition is read by exactly one member, so the group's parallelism is limited by the number of partitions. Consumers commit the offset up to which they have processed. Committing before processing gives at-most-once delivery (a crash loses messages); committing after processing gives at-least-once (a crash causes reprocessing). Exactly-once *effects* are obtained by idempotent processing (the consumer's writes are keyed so that reprocessing overwrites) or by transactional writes that commit output and offsets together.


**Quantitative core: when is an acknowledged message safe?** Kafka-style replication (Kreps, Narkhede and Rao, 2011, and the Kafka documentation) gives a precise rule. Let the in-sync replica set (ISR) be the leader plus the followers that have recently caught up. With `acks=all`, the leader acknowledges a message only when every ISR member has it, and refuses writes when the ISR is smaller than `min.insync.replicas`. A new leader is elected only from the ISR (a clean election). Under these conditions an acknowledged message is on at least `min.insync.replicas` disks, and every possible new leader holds it. It can therefore be lost only if every replica that holds it fails before another catches up.

The weaker settings each break one link of the argument. `acks=1` acknowledges after the leader's write alone, so a leader failure before replication loses the message. `acks=all` with a minimum ISR of 1 lets the ISR shrink to the leader, after which acknowledgements again mean one copy. An *unclean* election picks a lagging replica when the ISR is empty: the partition becomes available again, and the messages the new leader lacks are lost. With 3 replicas and a minimum ISR of 2, the system tolerates one failure without loss and without refusing writes. Two failures make the partition refuse writes rather than lose data. This is the consistency-over-availability choice of Chapter 70, made per partition.

The laboratory simulates a three-replica partition for 300 steps, 2,000 runs per configuration. Its failure rate is deliberately exaggerated: 2 percent per step, with the failed replica's disk lost. Runs losing an acknowledged message number 1,722 with `acks=1`, 272 with `acks=all` and minimum ISR 1, and 16 with minimum ISR 2. All 16 are runs in which both copies' disks failed before re-replication. With unclean elections allowed, losses are 27, while none of those runs goes offline, against 269 offline runs with clean elections.

```python
# Laboratory: durability of a replicated log partition (three replicas) under four configurations.
# Each step: the leader appends a message (acks=1 acknowledges it at once); with probability 0.02 a replica fails for good
# (its disk is lost) and is replaced by an empty one; then an in-sync follower copies the leader's log with probability 0.9,
# otherwise it lags and leaves the in-sync set (ISR), and a lagging follower catches up and rejoins with probability 0.3;
# acks=all acknowledges the message once every ISR member has it, provided the ISR has at least min_isr members.
# A run loses data if some acknowledged message is no longer in the leader's log, or exists on no surviving disk.
rng_d13 = random.Random(14313)
def run_partition(acks_all, min_isr, unclean, steps=300):
    logs = [[], [], []]; isr = {0, 1, 2}; leader = 0; acked = set()
    for m in range(steps):
        logs[leader].append(m)
        if not acks_all: acked.add(m)
        if rng_d13.random() < 0.02:
            dead = rng_d13.randrange(3); logs[dead] = []; isr.discard(dead)
            if dead == leader:
                if isr: leader = min(isr)                                             # clean election
                elif unclean: leader = max((r for r in range(3) if r != dead), key=lambda r: len(logs[r]))
                else:                                                                 # partition goes offline
                    return ("offline, data lost" if not acked <= set().union(*map(set, logs)) else "offline"), \
                           not acked <= set().union(*map(set, logs))
                isr.add(leader)
        for f in (0, 1, 2):
            if f == leader: continue
            if f in isr:
                if rng_d13.random() < 0.9: logs[f] = list(logs[leader])
                else: isr.discard(f)
            elif rng_d13.random() < 0.3: logs[f] = list(logs[leader]); isr.add(f)
        if acks_all and len(isr) >= min_isr and logs[leader][-1:] == [m]: acked.add(m)   # every ISR member holds m
        if not acked <= set(logs[leader]): return "lost", True
    return "ok", False
configs = [("acks=1", False, 1, False), ("acks=all, min ISR 1", True, 1, False),
           ("acks=all, min ISR 2", True, 2, False), ("acks=all, min ISR 2, unclean", True, 2, True)]
loss = {}
for name, a, mi, uc in configs:
    res = [run_partition(a, mi, uc) for _ in range(2000)]
    loss[name] = sum(r[1] for r in res); offline = sum(r[0].startswith("offline") for r in res)
    both = sum(r[0] == "offline, data lost" for r in res)
    print(f"{name:30s}: runs losing an acknowledged message {loss[name]:4d} / 2000 ({both} of them because every copy's "
          f"disk failed); runs that went offline {offline:3d}")
assert loss["acks=1"] > loss["acks=all, min ISR 1"] > loss["acks=all, min ISR 2"] and loss["acks=all, min ISR 2, unclean"] > loss["acks=all, min ISR 2"]
```

**Follow-up questions.** *How many partitions should a topic have?* Enough for the peak consumer parallelism and throughput (a partition handles roughly tens of MB/s), but not thousands per topic without need, because each partition costs memory, file handles and leader-election time. *How is a queue (each message to one worker, acknowledged individually) different?* Work queues track acknowledgement per message and redeliver unacknowledged ones after a visibility timeout; they do not preserve order or allow replay. Logs suit event streams and replay; queues suit task distribution.

## Design 14: an object store

**Requirements.** Store immutable objects (bytes from a few KB to terabytes) addressed by bucket and key, with `PUT`, `GET` (including byte ranges), `DELETE` and `LIST` by prefix; durability of eleven nines; high availability; effectively unlimited capacity; high aggregate throughput. Training data, checkpoints and logs live in such stores.

**Estimates.** Assume 100 PB of logical data in $10^{11}$ objects. With triple replication, 300 PB of raw disk; with erasure coding of 10 data and 4 parity fragments, 140 PB, saving more than half the disks. Metadata for $10^{11}$ objects at 500 bytes each is 50 TB, which must be partitioned.

**Design.**

```text
client --> front end (auth, routing) --> metadata service (bucket/key -> object id, size, fragment locations)
                 |                              (partitioned by key range, replicated by consensus)
                 +--> data nodes: fragments of erasure-coded stripes across racks/zones
                 |
           background: repair of lost fragments, garbage collection, rebalancing, scrubbing (checksums)
```

**Deep dive: separating metadata and data.** The metadata service maps names to object identifiers and fragment locations; the data service stores fragments without knowing names. A `PUT` writes the fragments first, then commits the metadata entry atomically, so a reader never sees a half-written object. Large objects are uploaded in parts in parallel and committed together (multipart upload). `LIST` by prefix requires the metadata to be range-partitioned by key, which creates hot spots when many writers use sequential keys (a timestamp prefix); a common remedy is to spread prefixes, or to split hot key ranges automatically.

**Deep dive: durability by erasure coding.** A stripe of $k$ data fragments and $m$ parity fragments (a Reed–Solomon code) survives the loss of any $m$ fragments; with $k=10$, $m=4$ placed in 14 different failure domains, an object is lost only if 5 of 14 fragments are lost before repair. If each fragment is lost independently with probability $p$ during the repair window, the loss probability is about $\binom{14}{5}p^5$; with $p=10^{-4}$ that is $2{,}002\times10^{-20}\approx2\times10^{-17}$. The design keeps repair fast (the repair window short) because the probability depends on $p^5$. Reads of small objects use replication or a cached full copy, because decoding requires $k$ fragments. Chapter 70 derives this estimate, compares it with replication, and shows why correlated failures (a rack, a firmware bug) rather than independent ones dominate real loss rates.

**Deep dive: consistency.** Modern object stores provide strong read-after-write consistency for `PUT` and `LIST`, which requires that the metadata commit be linearizable (consensus-replicated). Overwrites create new versions; the metadata pointer switches atomically.

**Follow-up questions.** *Why is renaming a directory slow?* There are no directories, only keys with a common prefix; a rename copies every object. *How do you serve one hot object?* Cache it in the front end and at the CDN.

## Design 15: a video upload and streaming platform

**Requirements.** Creators upload videos; viewers watch them on devices with very different screens and network conditions; playback starts quickly and adapts to bandwidth; popular videos are served at enormous scale; the catalogue is searchable and recommended.

**Estimates.** Assume 500 hours of video uploaded per minute. A raw upload of one hour at 5 Mb/s is 2.25 GB; 500 hours per minute is about 1.1 TB per minute, 1.6 PB per day of raw uploads. Transcoding into about six resolutions multiplies storage by roughly 1.5 to 2 after compression. Viewing: 1 billion hours per day at an average of 3 Mb/s is $10^9\times3{,}600\times3\times10^6/8\approx1.35\times10^{18}$ bytes, about 1.35 EB per day, about 125 Tb/s on average, which only a CDN can deliver.

**Design.**

```text
creator --> upload service (resumable, chunked) --> raw store (object storage)
                                                         |
                       transcoding DAG: split into segments -> encode each segment x renditions (parallel)
                       -> package (HLS/DASH manifests) -> thumbnails, captions, content checks
                                                         |
viewer --> app --> metadata/API --> manifest --> CDN edge --> (miss) origin shield --> object store
```

**Deep dive: transcoding.** A video is split into segments of a few seconds and each segment is encoded into each rendition (for example 240p to 4K at several bitrates) in parallel, as a directed acyclic graph of tasks scheduled on a fleet of workers. Parallelism makes a long video available in minutes. Expensive encoders (better compression at more compute) are applied to popular videos after they become popular, because the bandwidth saved on a video watched a billion times outweighs the compute.

**Deep dive: adaptive bitrate streaming.** The player downloads a manifest listing renditions and segment URLs, then fetches segments one by one, choosing the rendition from measured throughput and buffer level. If the buffer falls, it switches down; if it is full and throughput is high, it switches up. Segments are plain files over HTTP, so CDNs cache them like any object.

**Deep dive: the CDN.** Popularity is extremely skewed: a small fraction of videos accounts for most views. Edge caches near viewers hold popular segments; an origin shield (a mid-tier cache) protects the origin from simultaneous misses at many edges; long-tail videos are served from origin or regional caches. Prefetching new uploads by popular creators to the edge before demand is a classic optimisation.

**Where machine learning enters.** Recommendation drives most viewing (Chapters 78 and 85), content moderation screens uploads (Chapter 81), and models choose encoding parameters per scene.

**Follow-up questions.** *How do you make uploads reliable on mobile networks?* Resumable chunked uploads: the client uploads chunks with offsets and resumes from the last acknowledged chunk. *How would you support live streaming?* Segments are produced in real time with a few seconds of latency; the same CDN and player logic apply, with shorter segments and fewer renditions.

## Design 16: file storage and synchronisation

**Requirements.** Users store files in the cloud and keep them synchronised across devices; edits on one device appear on others within seconds; files can be shared; previous versions can be restored; large files and slow networks must work.

**Estimates.** Assume 500 million users with 10 GB each on average, 5 EB of logical data before deduplication, and 100 million file changes per day, about 1,200 per second.

**Design.**

```text
device client (watcher, chunker, local index) <--> sync service (metadata: files, versions, chunk lists)
        |                                                    |
        +-- upload/download chunks --> block store (content-addressed by chunk hash, deduplicated)
                                                             |
                               notification service (long poll/WebSocket: "folder changed")
```

**Deep dive: chunking and deduplication.** Files are split into chunks of a few MB, each identified by the hash of its content. A file version is a list of chunk hashes. Uploading a modified file sends only chunks whose hashes the server does not already have, which saves bandwidth for small edits and deduplicates identical content across users. Fixed-size chunks shift entirely when bytes are inserted near the start of a file; **content-defined chunking** (choosing boundaries where a rolling hash of the content matches a pattern) keeps most boundaries stable under insertions.

**Deep dive: synchronisation and conflicts.** The metadata service keeps, for each file, a version history; a client sends an update conditioned on the version it last saw. If another device updated the file first, the condition fails and the client must reconcile. For opaque files, the usual resolution is to keep both versions ("conflicted copy"); real-time collaborative documents use operational transformation or CRDTs instead (Design 23). Devices learn about changes from a notification channel and then fetch the metadata delta since their last cursor.


**Quantitative core: why content-defined boundaries survive edits.** With fixed-size chunks, inserting $k$ bytes at offset $o$ shifts every later byte, so every chunk after $o$ changes and must be uploaded again. Content-defined chunking cuts wherever a rolling hash of the last $w$ bytes satisfies a condition with probability $2^{-b}$ (for example, its low $b$ bits are zero), which gives chunks of about $2^b$ bytes on average. A boundary depends only on the $w$ bytes before it. An insertion therefore changes only the boundaries within $w$ bytes after it, and the chunker resynchronises at the first unchanged boundary: one or two chunks change, whatever the file size. Minimum and maximum chunk sizes bound the variance of chunk lengths. The rolling hash costs one multiply and add per byte, which is why fast variants (Gear, FastCDC) use simpler hashes.

In the laboratory, ten bytes are inserted at offset 1,000 of a 200 KB random file. With fixed 2 KB chunks, none of the 98 chunks after the edit can be reused. With content-defined chunking (2 KB expected size, 32-byte window), 98.9 percent of the new chunks already exist.

```python
# Laboratory: fixed-size against content-defined chunking when 10 bytes are inserted near the start of a 200 KB file.
rng_d16 = random.Random(14316)
def fixed_chunks(data, size=2048):
    return [data[i:i + size] for i in range(0, len(data), size)]
def cdc_chunks(data, bits=11, window=32, min_size=256):
    # Cut where a rolling hash of the last 32 bytes has its low 11 bits equal to zero (expected chunk about 2 KB).
    B, M = 257, (1 << 61) - 1; Bw = pow(B, window, M); h = 0; out, start = [], 0
    for i, byte in enumerate(data):
        h = (h * B + byte) % M
        if i >= window: h = (h - data[i - window] * Bw) % M
        if i + 1 - start >= min_size and h & ((1 << bits) - 1) == 0:
            out.append(data[start:i + 1]); start = i + 1
    out.append(data[start:]); return out
data = bytes(rng_d16.randrange(256) for _ in range(200_000))
edited = data[:1000] + b"0123456789" + data[1000:]
for name, fn in (("fixed 2 KB", fixed_chunks), ("content-defined", cdc_chunks)):
    old, new = fn(data), fn(edited)
    reused = len(set(new) & set(old)) / len(new)
    print(f"{name:16s}: {len(old)} chunks, mean {len(data) / len(old):6.0f} bytes; after the insertion {100 * reused:5.1f}% "
          f"of the new chunks already exist")
assert len(set(cdc_chunks(edited)) & set(cdc_chunks(data))) / len(cdc_chunks(edited)) > 0.95
assert len(set(fixed_chunks(edited)) & set(fixed_chunks(data))) / len(fixed_chunks(edited)) < 0.05
```

**Follow-up questions.** *How do you keep metadata consistent at scale?* Partition the metadata by user or by shared namespace, and use transactions within a partition. *How do you handle a 50 GB file on a slow connection?* Chunked, resumable, parallel uploads, with chunks committed independently.

## Design 17: a payment system and ledger

**Requirements.** Accept payments from customers to merchants through external payment processors, record every movement of money, never charge twice, never lose a payment, reconcile with the processors and banks daily, and support refunds and payouts. Correctness dominates latency.

**Estimates.** Even large payment systems process thousands to tens of thousands of transactions per second at peak, modest in throughput terms; the difficulty is correctness under failures.

**Design.**

```text
checkout --> payment service (idempotency key, payment state machine) --> processor adapter --> card networks
                     |                                                          |
                     v                                                          v
          ledger (append-only, double-entry, strongly consistent)     webhooks / status polling
                     |
          reconciliation jobs (daily files from processors and banks) --> discrepancy queue (human review)
          risk/fraud scoring before authorisation (Chapter 81)
```

**Deep dive: idempotency and the state machine.** Each payment has a client-supplied idempotency key and moves through explicit states: created, authorised, captured, refunded, failed. A retried request with the same key returns the stored result instead of charging again. Calls to the external processor are the dangerous step: if the call times out, the system does not know whether the charge happened. It must not blindly retry with a new request; it retries with the same idempotency key at the processor (processors support this) or queries the processor's status, and leaves the payment in an "unknown" state until resolved. Chapter 70 treats exactly-once effects in general: an operation's effect is applied once if it is idempotent under retries, which a stored idempotency key and an atomic check-and-record make true.

**Deep dive: double-entry bookkeeping.** Every movement of money is recorded as a transaction with at least two entries, a debit to one account and a credit to another, summing to zero; the ledger is append-only, so corrections are new reversing entries, never edits. The invariant "the sum of all entries is zero" and per-account balances are checked continuously, which detects bugs early. Balances are derived from entries (or maintained transactionally with them), not updated independently. Stated as an invariant, every transaction is a set of entries whose amounts sum to zero, so the sum of all balances is conserved; a reconciliation that finds a non-zero sum has found a bug or a lost entry, which is why the invariant is checked continuously rather than trusted.

**Deep dive: reconciliation.** External systems are the source of truth for what actually moved. Daily settlement files from processors are matched against the ledger by transaction identifiers and amounts; mismatches (a charge the ledger lacks, a refund the processor lacks) go to an investigation queue. Reconciliation is what turns "probably correct" into "verified".

**Follow-up questions.** *How do you move money across currencies?* Record the exchange as entries in both currencies through a currency-conversion account, with the rate recorded. *Can the ledger be eventually consistent?* Not for balances that gate spending (an account must not go negative); the ledger uses a strongly consistent store, partitioned by account, with transactions spanning accounts handled by a single-partition design or a distributed transaction.

## Design 18: hotel and event-ticket booking

**Requirements.** Users search availability and book rooms (or seats); the system must never sell the same room-night or seat twice; payments may take minutes; for popular events, millions of users arrive at once for a limited inventory.

**Estimates.** Hotel booking is moderate in volume (thousands of bookings per second at most) and read-heavy (searches outnumber bookings by 100 to 1). Ticket on-sales are extreme bursts: 10 million users for 50,000 seats within minutes.

**Data model.** For hotels, inventory is counted per room type per night: `inventory(hotel_id, room_type, date, total, reserved)`. For seated events, each seat is an item: `seats(event_id, seat_id, status, hold_expires_at, order_id)`.

**Deep dive: preventing double booking.** Three standard techniques. (a) A database constraint: the booking transaction increments `reserved` with the condition `reserved < total` (or `UPDATE ... WHERE reserved < total` and check that one row was updated), for every night of the stay, in one transaction; the database's row locks serialise concurrent bookings of the same inventory row. (b) Optimistic concurrency: read the row with a version number and update only if the version is unchanged, retrying otherwise; good when contention is low. (c) For seats, a short **hold**: selecting a seat atomically sets its status to held with an expiry (for example ten minutes) and the user's identifier; payment converts the hold into a sale; an expired hold returns the seat. The atomic step can be a conditional update in the database or an atomic operation in an in-memory store, with the database as the system of record.

**Deep dive: the on-sale burst.** Letting 10 million users hit the inventory database at once would overload it, and most will not get seats anyway. A **virtual waiting room** admits users from a queue at the rate the booking path can handle, gives each a position, and issues signed admission tokens; bots are filtered at admission. Seat maps are served from cache and may be slightly stale; only the hold operation must be exact.

**Deep dive: payments.** The booking and the payment are separate steps; a saga creates the hold, charges the payment and confirms the booking, and compensates (releases the hold, refunds) if a later step fails. Idempotency keys protect each step against retries.


**Quantitative core: how much to overbook.** If $M$ tickets are sold for $N$ seats and each holder shows up independently with probability $q$, the number of show-ups is binomial, $X\sim\mathrm{Bin}(M,q)$, and the expected number denied boarding is $\mathrm{E}[(X-N)^+]$. With price $c$ per ticket and cost $d$ per denied passenger, selling ticket $M+1$ adds $c$ in revenue and adds a denial exactly when the new holder shows up and at least $N$ of the first $M$ do, with probability $q\cdot P(X_M\ge N)$. Selling stops being profitable when

```math
q\cdot d\cdot P\left(X_M\ge N\right)\ge c,
```

a critical-fractile rule, as in the newsvendor problem. Show-ups are not independent in reality (groups travel together, weather affects everyone), which fattens the tail, so the independence assumption understates the risk. Real systems fit a no-show model per flight or hotel and cap overbooking accordingly.

For $N=100$, $q=0.9$, $c=200$ and $d=800$, the laboratory computes the expectation exactly and checks it by simulation. Selling 105 tickets gives 0.02 expected denials. The optimum is 109 tickets, with 0.49 expected denials and expected profit 21,411 against 20,000 for no overbooking. Selling 120 gives 8 denials and lower profit.

```python
# Laboratory: overbooking. N = 100 seats, each ticket holder shows up independently with probability q = 0.9; a ticket
# earns 200 and each passenger denied boarding costs 800. Expected profit of selling M tickets, exactly and by simulation.
from math import comb
rng_d18 = random.Random(14318)
def expected_profit(M, N=100, q=0.9, price=200.0, bump=800.0):
    denied = sum(comb(M, k) * q**k * (1 - q)**(M - k) * (k - N) for k in range(N + 1, M + 1))
    return price * M - bump * denied, denied
best = max(range(100, 131), key=lambda M: expected_profit(M)[0])
for M in (100, 105, best, 120):
    prof, den = expected_profit(M)
    sim = sum(max(sum(rng_d18.random() < 0.9 for _ in range(M)) - 100, 0) for _ in range(4000)) / 4000
    print(f"sell {M:3d}: expected denied boardings {den:5.2f} (simulated {sim:5.2f}), expected profit {prof:8.0f}")
    assert abs(sim - den) < 0.1 + 0.1 * den
print("profit-maximising number of tickets:", best)
# The critical-fractile condition: sell one more ticket while P(show-ups of the first M exceed N - 1) * q * bump < price.
assert all((expected_profit(M + 1)[0] > expected_profit(M)[0]) == (M < best) for M in range(100, 125))
```

**Follow-up questions.** *How do you handle overbooking on purpose (as airlines do)?* Allow `reserved` to exceed `total` by a forecast no-show margin, a business decision informed by a no-show model. *How do you shard?* By hotel or by event, so that all inventory involved in one booking is in one partition and transactions stay local.

## Design 19: a stock exchange matching engine

**Requirements.** Accept buy and sell orders (limit orders with a price, market orders without), match them by price–time priority, publish trades and order-book updates to market participants, and do so with very low and predictable latency (microseconds to low milliseconds), strict fairness (orders processed in arrival order), and no loss of any acknowledged order. Trading quant firms (G-Research among them) and exchanges ask this problem.

**Estimates.** A large exchange handles millions of orders per second at peak across thousands of instruments; a single busy instrument may see hundreds of thousands of messages per second. Every message must be persisted before acknowledgement.

**The order book.** For each instrument the book holds resting limit orders: bids (buy orders) sorted by price descending, asks (sell orders) by price ascending, and within each price level a first-in-first-out queue by arrival time. A new buy limit order at price $p$ matches against asks with price at most $p$, starting from the lowest ask and the oldest order at that price, until it is filled or no ask is low enough; any remainder rests in the bids at $p$. Price levels are kept in a sorted structure (a balanced tree or, since prices are discrete ticks within a range, an array indexed by tick), each level is a linked list of orders, and a hash map from order identifier to node makes cancellation $O(1)$. The implementation laboratory implements and tests this logic.

**Design.**

```text
participants --> gateways (session, auth, risk checks: credit limits, fat-finger price bands)
                      |
                sequencer: assigns a global sequence number per instrument partition, writes to a replicated journal
                      |
                matching engine (single thread per instrument partition, in memory, deterministic)
                      |                                   |
              execution reports to participants     market-data publisher (multicast: trades, book updates)
                      |
              journal replay --> hot standby engine (identical state), clearing and settlement downstream
```

**Deep dive: determinism and the single-threaded engine.** Fairness and auditability require a total order of events per instrument. The sequencer stamps each incoming message with a sequence number and persists it to a replicated journal; the matching engine processes the journal in order on one thread with all state in memory, so it needs no locks and its output is a deterministic function of its input. A hot standby replays the same journal and holds identical state; on failure, it takes over from the last sequence number. Throughput scales by partitioning instruments across engines, not by multithreading one book.

**Deep dive: latency.** Latency comes from the network, serialisation and the persistence step. Exchanges use kernel-bypass networking, pre-allocated memory (no garbage collection or allocation on the hot path), compact binary protocols, and journals replicated to memory of other machines before being flushed to disk. Market data is published by multicast so that all participants receive it at the same time.

**Follow-up questions.** *How do you handle a market order when the book is thin?* Fill against available levels and cancel the remainder, or reject if a price band would be breached (protecting against erroneous orders). *How would you implement an auction (opening or closing)?* Collect orders without matching, then find the price that maximises executed volume and match all crossing orders at that single price.

## Design 20: a proximity service and ride matching

**Requirements.** (a) Proximity: find businesses or points of interest within a radius of a location, filtered and ranked, from a catalogue of hundreds of millions of places that changes slowly. (b) Ride matching: drivers report locations every few seconds; a rider requests a ride and the system finds nearby available drivers, chooses one, and tracks the trip, with millions of moving drivers.

**Estimates.** Proximity: 100,000 searches per second over 200 million places; reads dominate. Ride matching: 5 million active drivers reporting every 4 seconds is 1.25 million location updates per second, which must not be written to a disk-based database row by row.

**Deep dive: spatial indexing.** A **geohash** interleaves the bits of latitude and longitude and encodes them in base 32, so that places with a common prefix lie in a common rectangle; a prefix of length 6 is a cell of about 1.2 km by 0.6 km. A radius search looks up the query's cell and its eight neighbours (to handle points near cell edges) and filters by exact distance. A **quadtree** subdivides space adaptively, so dense cities get small cells and oceans one large cell. Hierarchical hexagonal grids (H3) and the spherical cells of S2 are used in production because their cells have more uniform area and neighbours. For slow-changing places, the index can be rebuilt periodically and held in memory by read replicas.

**Deep dive: moving drivers.** Driver locations are kept in memory, partitioned by geographic cell: each cell's server holds the drivers currently in it, updated on each report (a driver crossing a boundary moves between cells). Location history is written asynchronously to a log for analytics and ETA models. A matching request queries the rider's cell and its neighbours for available drivers, computes estimated pickup times with a routing service (Design 21), and selects a driver. Selecting greedily per request is simple; batching requests over a few seconds and solving an assignment problem over riders and drivers (minimising total pickup time) gives better global efficiency, which is what large ride-hailing systems do.

**Deep dive: consistency of assignment.** Two riders must not be assigned the same driver. The assignment is an atomic conditional update of the driver's state (available to assigned) in the driver's partition; if it fails, the matcher picks the next candidate.

**Where machine learning enters.** ETA prediction, demand forecasting, dynamic pricing and dispatch optimisation (Chapter 84).

**Follow-up questions.** *How do you handle a stadium emptying (thousands of requests in one cell)?* Split hot cells dynamically and batch matching. *How do you protect privacy?* Store precise locations for a limited time and coarsen them for analytics.

## Design 21: maps and routing

**Requirements.** Show map tiles at all zoom levels, search for places, compute routes between points with travel times that account for current traffic, and re-route during navigation; respond to a route request within about a second.

**Estimates.** The road network of the world has on the order of $10^9$ edges. Map tiles: at zoom level $z$ there are $4^z$ tiles; level 18 has $4^{18}\approx6.9\times10^{10}$ tiles, most of them ocean or empty, so tiles are rendered on demand and cached rather than all precomputed. Route requests: assume 50,000 per second at peak.

**Design.**

```text
client --> tile CDN (vector tiles per zoom/x/y) --> tile service (render on demand, cache)
client --> routing API --> routing engine (preprocessed graph, per region) <-- live traffic speeds
                                         ^                                         ^
                       map data pipeline (roads, turn restrictions, edits)    probe data from devices,
                                                                             ETA models (Chapter 84)
```

**Deep dive: shortest paths at scale.** Dijkstra's algorithm on a continental road graph explores millions of nodes and takes too long per request. **A\*** with a straight-line-distance heuristic helps somewhat. Production routers use preprocessing. **Contraction hierarchies** order nodes by importance and add shortcut edges so that a query runs a bidirectional search that only moves "upwards" in importance, exploring a few hundred nodes; queries take about a millisecond. Customisable variants separate the slow metric-independent preprocessing from a fast customisation step that applies new edge weights (live traffic) every few minutes. Graphs are partitioned by region, and long routes stitch regions together through boundary nodes.

**Deep dive: travel times.** Edge weights are predicted travel times that depend on the time of day and current conditions. Live speeds come from aggregated, anonymised device probes; historical profiles fill gaps; ETA models correct systematic errors of the summed edge times (Chapter 84). During navigation, the client reports progress and the server re-routes when the user deviates or when traffic changes the best route by more than a threshold.


**Quantitative core: why A* and landmarks are correct, and how much they save.** A* expands nodes in order of $g(v)+h(v)$, the distance found so far plus a heuristic estimate of the remaining distance to the target $t$. If $h$ is *admissible*, never exceeding the true remaining distance, A* returns a shortest path. If it is also *consistent*, $h(u)\le w(u,v)+h(v)$ for every edge, each node is settled once, as in Dijkstra's algorithm; in fact A* with a consistent $h$ is Dijkstra's algorithm on the reduced weights $w(u,v)-h(u)+h(v)\ge0$ (Chapter 116 proves Dijkstra's correctness for non-negative weights).

Straight-line distance divided by the maximum speed is consistent, but it is a weak bound for travel times. **ALT** (A*, landmarks and the triangle inequality; Goldberg and Harrelson, 2005) precomputes exact distances from a few landmarks $\ell$. For an undirected graph, the triangle inequality gives $d(v,t)\ge\vert d(\ell,t)-d(\ell,v)\vert$. The maximum over landmarks is a consistent heuristic, because each term changes by at most $w(u,v)$ across an edge. Landmarks on the periphery give tight bounds for most queries. Contraction hierarchies go further by preprocessing shortcuts, as described above.

The laboratory uses a 120 × 120 grid of 1 km roads with random speeds between 30 and 120 km/h and runs 30 random queries. Dijkstra settles 6,208 nodes per query on average, A* with the straight-line bound 2,860, and ALT with 8 peripheral landmarks 517. All three find the same travel time on every query.

```python
# Laboratory: Dijkstra, A* with the straight-line bound, and ALT (A* with landmarks and the triangle inequality)
# on a 120 x 120 grid road network whose edge travel times are distance divided by a random speed (30 to 120 km/h).
import heapq
rng_d21 = random.Random(14321)
G = 120
def nid(x, y): return x * G + y
adj = [[] for _ in range(G * G)]; vmax = 120.0
for x in range(G):
    for y in range(G):
        for dx, dy in ((1, 0), (0, 1)):
            if x + dx < G and y + dy < G:
                t = 1.0 / rng_d21.uniform(30, 120)                       # 1 km of road at a random speed: hours
                adj[nid(x, y)].append((nid(x + dx, y + dy), t)); adj[nid(x + dx, y + dy)].append((nid(x, y), t))
def search(s, goal, h):
    dist = {s: 0.0}; pq = [(h(s), s)]; settled = 0; done = set()
    while pq:
        _, u = heapq.heappop(pq)
        if u in done: continue
        done.add(u); settled += 1
        if u == goal: return dist[u], settled
        for v, w in adj[u]:
            nd = dist[u] + w
            if nd < dist.get(v, math.inf): dist[v] = nd; heapq.heappush(pq, (nd + h(v), v))
    return math.inf, settled
def all_dist(s):
    dist = [math.inf] * (G * G); dist[s] = 0.0; pq = [(0.0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]: continue
        for v, w in adj[u]:
            if d + w < dist[v]: dist[v] = d + w; heapq.heappush(pq, (d + w, v))
    return dist
landmarks = [nid(0, 0), nid(0, G - 1), nid(G - 1, 0), nid(G - 1, G - 1), nid(0, G // 2), nid(G - 1, G // 2), nid(G // 2, 0), nid(G // 2, G - 1)]
L = [all_dist(l) for l in landmarks]                                     # undirected: d(l, v) = d(v, l)
tot = {"Dijkstra": 0, "A*, straight line": 0, "ALT, 8 landmarks": 0}
for q in range(30):
    s, g = rng_d21.randrange(G * G), rng_d21.randrange(G * G)
    gx, gy = divmod(g, G)
    hs = {"Dijkstra": lambda v: 0.0,
          "A*, straight line": lambda v: math.hypot(v // G - gx, v % G - gy) / vmax,
          "ALT, 8 landmarks": lambda v: max(abs(Ld[g] - Ld[v]) for Ld in L)}
    res = {k: search(s, g, h) for k, h in hs.items()}
    assert len({round(r[0], 12) for r in res.values()}) == 1                # all three find the same shortest time
    for k in tot: tot[k] += res[k][1]
for k, v in tot.items(): print(f"{k:18s}: {v / 30:7.0f} nodes settled per query on average (graph has {G * G} nodes)")
assert tot["ALT, 8 landmarks"] < tot["A*, straight line"] < tot["Dijkstra"]
```

**Follow-up questions.** *Why vector tiles instead of images?* They are smaller, styled on the client, and rotate and scale smoothly. *How do you handle road closures?* Map edits and incident reports update edge weights to infinity in the next customisation step.

## Design 22: an e-mail service

**Requirements.** Users send and receive e-mail with attachments, search their mailboxes, organise them with labels and folders, and are protected from spam and phishing; mailboxes reach tens of gigabytes; the service interoperates with the rest of the internet over SMTP.

**Estimates.** Assume 1 billion users receiving 40 messages per day: $4\times10^{10}$ messages per day, about 460,000 per second. At an average of 50 KB (attachments dominate), about 2 PB per day of incoming data before deduplication of identical attachments.

**Design.**

```text
internet --SMTP--> inbound MTAs (connection limits, sender reputation, SPF/DKIM/DMARC checks)
                        |
                 spam/phishing/malware classification (models + rules) --> quarantine
                        |
                 delivery: write message to the recipient's mailbox shard
                 (metadata store + blob store for bodies/attachments) --> search indexer (per-user index)
                        |
clients (web/IMAP/mobile) --> mail API --> mailbox service --> push notification on new mail
outbound: mail API --> outbound queue --> outbound MTAs --> internet (retries for days)
```

**Deep dive: storage.** Mail is partitioned by user: one user's mailbox lives on one shard (with replicas), which makes per-user operations (list, label, search) local. Message metadata (headers, labels, thread identifiers) is in a structured store; bodies and attachments are in blob storage, deduplicated by content hash, since the same attachment is often sent to many recipients.

**Deep dive: search.** Each user's mail is indexed in a per-user inverted index, built incrementally on delivery. Per-user indexes are small and only the owner queries them, so they can live with the mailbox shard; there is no global index across users.

**Deep dive: spam and abuse.** Inbound filtering combines sender authentication (SPF, DKIM and DMARC verify that a message comes from a server authorised by the claimed domain), sender reputation, content classifiers and user feedback ("report spam" is a label). Outbound abuse (compromised accounts sending spam) must also be limited, because it damages the service's reputation with other providers, which then reject its mail.

**Follow-up questions.** *How do you guarantee that an accepted message is never lost?* The inbound server acknowledges the SMTP transaction only after the message is durably stored (replicated). *How do you thread conversations?* Use `Message-ID`, `In-Reply-To` and `References` headers, with subject-based heuristics as fallback.

## Design 23: real-time collaborative editing

**Requirements.** Several users edit the same document simultaneously; each sees others' changes within a fraction of a second; all copies converge to the same document; editing works with high latency and briefly offline; history and undo are supported.

**The core problem.** Two users edit concurrently: Alice inserts "x" at position 3 while Bob deletes the character at position 1. If each applies the other's operation literally, their documents diverge, because Bob's deletion shifts the positions Alice used. Two families of solutions exist.

**Operational transformation (OT).** Operations are transformed against concurrent operations before being applied: Alice's insert at 3, transformed against Bob's earlier-ordered delete at 1, becomes insert at 2. A central server orders all operations of a document, so each client only transforms its pending local operations against the server's stream. This is the classic design of server-centred editors.

**Conflict-free replicated data types (CRDTs).** Each character gets a unique, ordered identifier (for example a position between its neighbours' identifiers in a dense order, tagged with the author and a counter), so insertions and deletions commute and can be applied in any order with the same result; deletions leave tombstones. CRDTs do not need a central server for correctness, which suits peer-to-peer and offline editing; their costs are metadata per character and tombstone accumulation, which compaction addresses.

**Design.**

```text
clients (local copy, pending ops) <--WebSocket--> document session server (one per active document)
                                                        |  order/transform or merge ops
                                                        v
                                   operation log (append-only) --> periodic snapshots --> document store
                                   presence (cursors) via the same session, not persisted
```

**Deep dive: one session server per document.** Routing all editors of a document to one session server (by consistent hashing of the document identifier) gives a single place to order operations. The operation log is the source of truth; snapshots bound the replay time when a document is opened.


**Quantitative core: the property a transformation function must satisfy.** Let two sites generate operations $a$ and $b$ concurrently on the same document $S$. Each site applies its own operation and then the other's, transformed. Convergence requires the transformation property **TP1**:

```math
\mathrm{apply}(\mathrm{apply}(S,a),T(b,a))=\mathrm{apply}(\mathrm{apply}(S,b),T(a,b)).
```

For insertions and deletions in a string, the transformation shifts positions past concurrent edits. Its only subtle case is two insertions at the same position. Both sites must agree which goes first, so the function needs a deterministic tie-break, for example by site identifier. Without one, each site puts its own character first and the copies diverge.

A peer-to-peer system, in which operations can be transformed against sequences of concurrent operations in different orders, also needs **TP2**, a condition on transforming against two operations in either order. Several published transformation functions were later shown to violate it (Ressel, Nitsche-Ruhland and Gunzenhäuser, 1996, stated the conditions; counterexamples followed in the literature). A central server that imposes one order on all operations avoids TP2 entirely, which is why server-centred editors use OT and serverless ones use CRDTs. Chapter 70 proves that CRDTs converge.

The laboratory implements the string transformations and checks TP1 on 20,000 random pairs of concurrent operations. With a site-identifier tie-break there are no violations. Without it there are 3,064.

```python
# Laboratory: operational transformation for a string. Operations are ("ins", pos, char, site) and ("del", pos, site).
# TP1: for concurrent a and b on the same document, apply(apply(S, a), T(b, a)) == apply(apply(S, b), T(a, b)).
rng_d23 = random.Random(14323)
def apply(s, op):
    if op is None: return s
    return s[:op[1]] + op[2] + s[op[1]:] if op[0] == "ins" else s[:op[1]] + s[op[1] + 1:]
def T(a, b, tie_break=True):
    """Transform a so that it applies after b (a and b were generated on the same state)."""
    if a is None or b is None: return a
    if a[0] == "ins":
        if b[0] == "ins":
            before = b[1] < a[1] or (b[1] == a[1] and (b[3] < a[3] if tie_break else True))
            return ("ins", a[1] + 1, a[2], a[3]) if before else a
        return ("ins", a[1] - 1, a[2], a[3]) if b[1] < a[1] else a
    if b[0] == "ins": return ("del", a[1] + 1, a[2]) if b[1] <= a[1] else a
    if b[1] < a[1]: return ("del", a[1] - 1, a[2])
    return None if b[1] == a[1] else a                                    # both deleted the same character
def random_op(s, site):
    if s and rng_d23.random() < 0.4: return ("del", rng_d23.randrange(len(s)), site)
    return ("ins", rng_d23.randrange(len(s) + 1), rng_d23.choice("xyz"), site)
fails = {True: 0, False: 0}
for _ in range(20_000):
    s = "".join(rng_d23.choice("abc") for _ in range(rng_d23.randint(0, 6)))
    a, b = random_op(s, 1), random_op(s, 2)
    for tb in (True, False):
        fails[tb] += apply(apply(s, a), T(b, a, tb)) != apply(apply(s, b), T(a, b, tb))
print(f"TP1 violations in 20,000 random concurrent pairs: with a site-id tie-break {fails[True]}, without {fails[False]}")
assert fails[True] == 0 and fails[False] > 0
```

**Follow-up questions.** *How do you support undo?* Undo the user's own last operation by applying its inverse, transformed against later operations. *How do you scale to a document with 1,000 simultaneous editors?* Batch and rate-limit operations and presence updates; the session server is the bottleneck and must stay single-writer.

## Design 24: a metrics and monitoring system

**Requirements.** Collect numeric metrics (counters, gauges, histograms) from hundreds of thousands of hosts and services, store them for dashboards and queries over minutes to a year, and evaluate alert rules with low delay. Each unique combination of metric name and labels is a time series.

**Estimates.** Assume 100,000 hosts each emitting 1,000 series every 10 seconds: $10^7$ samples per second. With compression of about 1.5 bytes per sample (delta-of-delta timestamps and XOR-encoded floating-point values), about 15 MB/s, 1.3 TB per day at full resolution.

**Design.**

```text
agents (scrape or push) --> ingestion (partition by series hash) --> time-series storage
                                                                          | recent blocks in memory,
                                                                          | compressed chunks on disk,
                                                                          | downsampled rollups (1 min, 1 h)
alert evaluator (rule groups, sharded) <---- query engine ----> dashboards
          |
   alert manager: dedup, grouping, silencing, routing (pager, chat)
```

**Deep dive: cardinality.** The number of series, not samples, is what breaks monitoring systems: a label with unbounded values (user identifier, request identifier) creates millions of series, each with its own index entry and memory. Labels must have bounded cardinality; per-request data belongs in logs and traces, not metrics.

**Deep dive: storage and retention.** Recent data is kept in memory and appended to a write-ahead log; every few hours it is compressed into immutable blocks. Old data is downsampled (one-minute and one-hour aggregates keep minimum, maximum, sum and count, so averages and extremes remain computable) and moved to object storage. Percentiles cannot be averaged across hosts; histograms with fixed buckets (or mergeable sketches) are stored instead, and quantiles are computed from merged histograms.

**Deep dive: alerting.** Alerts should be based on symptoms users feel (error rate, latency against the service-level objective, burn rate of the error budget) rather than on causes (CPU usage), with multi-window burn-rate rules that page quickly for fast budget burn and open tickets for slow burn (Chapter 77).


**Quantitative core: mergeable quantiles with a guarantee.** Percentiles cannot be averaged: the mean of per-host 99th percentiles is not the 99th percentile of the fleet. Quantiles must therefore come from a mergeable summary. Fixed histogram buckets are mergeable, but their error depends on where the bucket edges fall. **DDSketch** (Masson, Rim and Lee, VLDB 2019) uses logarithmic buckets: with relative accuracy $\alpha$, let $\gamma=(1+\alpha)/(1-\alpha)$, put a positive value $x$ in bucket $i=\lceil\log_\gamma x\rceil$, and report bucket $i$ as $2\gamma^i/(\gamma+1)$. Every value in the bucket lies between $\gamma^{i-1}$ and $\gamma^i$, so the reported value is within a relative error $\alpha$ of every one of them, including the true quantile. Merging adds bucket counts, so sketches combine exactly across hosts and time.

The number of buckets grows with the logarithm of the value range, not with the number of values. Covering 1 µs to 1 hour at 1 percent accuracy takes about 1,100 buckets. Relative error is the right guarantee for latency, where 1 percent of 2 s matters as little as 1 percent of 2 ms. The rank-error guarantees of t-digest and KLL suit other uses.

The laboratory merges sketches from ten hosts with different lognormal latency distributions (200,000 values) at $\alpha=1$ percent. The estimated 50th, 99th and 99.9th percentiles are within 0.72, 0.91 and 0.13 percent of the exact ones, using 394 buckets. The average of the per-host 99th percentiles is 730.5 ms against a true fleet value of 933.8 ms, which shows why averaging is wrong.

```python
# Laboratory: a DDSketch-style log-bucket histogram. Relative accuracy alpha = 1%: gamma = (1 + alpha) / (1 - alpha),
# value x goes to bucket ceil(log_gamma x), and a bucket i is reported as 2 gamma^i / (gamma + 1).
from collections import Counter
rng_d24 = random.Random(14324)
alpha = 0.01; gamma = (1 + alpha) / (1 - alpha); lg = math.log(gamma)
def sketch(xs): return Counter(math.ceil(math.log(x) / lg) for x in xs)
def quantile(sk, q):
    n = sum(sk.values()); rank = int(q * (n - 1)); seen = 0          # the same rank convention as the exact quantile
    for i in sorted(sk):
        seen += sk[i]
        if seen > rank: return 2 * gamma ** i / (gamma + 1)
hosts = [[rng_d24.lognormvariate(math.log(20 + 15 * h), 0.6 + 0.05 * h) for _ in range(20_000)] for h in range(10)]  # ms
merged = sum((sketch(x) for x in hosts), Counter())
everything = sorted(v for x in hosts for v in x)
for q in (0.5, 0.99, 0.999):
    exact = everything[int(q * (len(everything) - 1))]
    est = quantile(merged, q)
    mean_of_host_q = sum(sorted(x)[int(q * (len(x) - 1))] for x in hosts) / len(hosts)
    print(f"p{100 * q:g}: exact {exact:7.1f} ms, merged sketch {est:7.1f} ms (error {100 * abs(est / exact - 1):.2f}%), "
          f"average of per-host p{100 * q:g} {mean_of_host_q:7.1f} ms")
    assert abs(est / exact - 1) <= alpha + 1e-9
print(f"buckets in the merged sketch: {len(merged)} for {len(everything):,} values")
```

**Follow-up questions.** *How does the monitoring system stay up when the infrastructure it monitors is down?* It runs on separate infrastructure, and a minimal external probe checks that the monitoring system itself is alive ("watching the watcher").

## Design 25: a distributed job scheduler

**Requirements.** Users submit jobs (one-off or recurring, with dependencies) that run on a fleet of machines; the scheduler assigns jobs to machines with enough resources, retries failures, enforces quotas and priorities, and never runs a non-idempotent job twice concurrently. Chapter 71 discusses a scheduler for accelerator clusters; this design is the general version (cron at scale, batch processing, workflow orchestration).

**Estimates.** Assume 10 million job runs per day (about 120 per second), a fleet of 50,000 machines, and recurring schedules that cause bursts at the top of each hour (every hourly job starts at minute 0).

**Design.**

```text
API --> job store (definitions, schedules, dependencies; strongly consistent)
            |
     trigger service (time-based, partitioned by job id, leader per partition) --> ready queue (by priority)
            |
     scheduler: placement by resources/quotas/affinity --> machines (agents: run, heartbeat, report)
            |
     state store: run states (queued, running, succeeded, failed), leases with fencing tokens
```

**Deep dive: exactly-once execution of a run.** A run is claimed by an agent with a lease (a time-limited lock) and a fencing token. If the agent stops heartbeating, the lease expires and the scheduler may start the run elsewhere; the fencing token ensures that if the first agent was only paused and resumes, its writes are rejected by the systems it updates. True exactly-once execution is impossible when machines can pause arbitrarily; what the design guarantees is at most one *effective* execution, provided jobs write their outputs idempotently or through fenced writes. Chapter 70 proves why fencing tokens are needed when leases depend on clocks and processes can pause, and defines exactly-once effects precisely.

**Deep dive: the top-of-the-hour burst.** Thousands of jobs scheduled at 00 minutes cause a burst. The trigger service spreads jobs with deterministic jitter within a tolerance declared by each job (for example "hourly, within 10 minutes"), and admission control limits the start rate.

**Deep dive: dependencies.** Workflows are directed acyclic graphs; a run becomes ready when all its upstream runs succeed. The scheduler stores the graph, checks for cycles when a workflow is defined (topological sort, Chapter 116), and supports backfills (rerunning a range of past dates) without overwhelming the fleet.

**Follow-up questions.** *How do you scale the scheduler itself?* Partition jobs across scheduler instances by job identifier, each partition owned by one leader elected through a coordination service. *What happens if the job store is unavailable?* No new runs start, running jobs continue, and triggers that were missed are caught up on recovery according to each job's catch-up policy.

## Implementation laboratory

The laboratory checks the arithmetic of the designs and implements four of their algorithms with tests: base-62 encoding and collision-safe alias assignment (Design 1), the token bucket (Design 2), the price–time-priority order book (Design 19) and geohash cells with neighbours (Design 20). It also checks the count-min sketch bound (Design 12), the erasure-coding loss estimate (Design 14) and the crawler staleness formula (Design 6) by simulation.

```python
import math, random, hashlib
from collections import deque
from math import comb

# Estimates used in the designs.
day, month = 86_400, 2.6e6
assert round(1e8 / month) == 38                          # URL shortener writes per second
assert 62**7 / 6e9 > 500                                 # alias space vs five-year need
assert abs(6e9**2 / (2 * 62**7) - 5.1e6) < 2e5           # expected colliding pairs for independent random draws
assert abs(2**41 / (1000 * 3600 * 24 * 365) - 69.7) < 0.1  # Snowflake timestamp lifetime, years
assert round(2e10 / day) == 231_481                      # chat messages per second
assert abs(1e9 * 604_800 / 1e12 - 604.8) < 1e-9          # message-queue retention, TB per replica
assert abs(comb(14, 5) * 1e-4**5 - 2.0e-17) < 1e-18      # erasure-coded loss estimate
bits_per_s = 1e9 * 3600 * 3e6 / day                      # video: 1e9 hours/day at 3 Mb/s
assert abs(bits_per_s / 1e12 - 125) < 1                  # about 125 Tb/s
assert abs(4**18 / 6.87e10 - 1) < 0.01                   # map tiles at zoom 18
print("estimates ok")

# Design 1: base-62 capacity and insertion with generated aliases.
ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

def base62(index):
    encoded = ""
    while True:
        index, remainder = divmod(index, len(ALPHABET))
        encoded = ALPHABET[remainder] + encoded
        if index == 0:
            return encoded

def claim_alias(aliases, destination, draw, attempts):
    for _ in range(attempts):
        candidate = draw()
        if candidate not in aliases:
            # One process in this laboratory. A service uses a unique
            # database constraint and attempts the insert atomically.
            aliases[candidate] = destination
            return candidate
    raise RuntimeError("no alias claimed within the retry limit")

assert base62(62**7 - 1) == "ZZZZZZZ"
assert len(base62(62**7)) == 8
aliases = {"0000001": "/first"}
draws = iter(["0000001", "0000002"])
assert claim_alias(aliases, "/second", lambda: next(draws), 2) == "0000002"
assert aliases == {"0000001": "/first", "0000002": "/second"}

# Design 2: token bucket with lazy refill.
class TokenBucket:
    def __init__(self, capacity, rate):
        self.capacity, self.rate, self.tokens, self.t = capacity, rate, capacity, 0.0
    def allow(self, now, cost=1):
        self.tokens = min(self.capacity, self.tokens + self.rate * (now - self.t)); self.t = now
        if self.tokens >= cost:
            self.tokens -= cost; return True
        return False
    def retry_after(self, cost=1):
        return max(0.0, (cost - self.tokens) / self.rate)
tb = TokenBucket(capacity=10, rate=2)        # bursts of 10, 2 per second long-run
burst = sum(tb.allow(0.0) for _ in range(15))
assert burst == 10 and abs(tb.retry_after() - 0.5) < 1e-12
admitted = sum(tb.allow(t / 10) for t in range(1, 101))   # 10 requests/s offered for 10 s
assert admitted == 20                                     # long-run rate bound: 2/s
print("token bucket ok")

# Design 19: a limit order book with price-time priority.
class OrderBook:
    def __init__(self):
        self.bids, self.asks, self.where, self.trades = {}, {}, {}, []   # price -> deque of [id, qty]
    def _best(self, side):
        book = self.bids if side == "buy" else self.asks
        live = [p for p, q in book.items() if q]
        return (max(live) if side == "buy" else min(live)) if live else None
    def submit(self, oid, side, qty, price=None):
        opp_side = "sell" if side == "buy" else "buy"
        opp = self.asks if side == "buy" else self.bids
        while qty > 0:
            best = self._best(opp_side)
            if best is None or (price is not None and (best > price if side == "buy" else best < price)):
                break
            level = opp[best]
            resting = level[0]
            fill = min(qty, resting[1])
            self.trades.append((oid, resting[0], best, fill))
            qty -= fill; resting[1] -= fill
            if resting[1] == 0:
                level.popleft(); del self.where[resting[0]]
        if qty > 0 and price is not None:                  # remainder rests; market remainder cancels
            book = self.bids if side == "buy" else self.asks
            entry = [oid, qty]; book.setdefault(price, deque()).append(entry)
            self.where[oid] = (book, price, entry)
    def cancel(self, oid):
        book, price, entry = self.where.pop(oid)
        book[price].remove(entry)

ob = OrderBook()
ob.submit("s1", "sell", 5, 101); ob.submit("s2", "sell", 5, 100); ob.submit("s3", "sell", 5, 100)
ob.submit("b1", "buy", 8, 100)                      # matches s2 (older at 100) then s3; not s1 at 101
assert ob.trades == [("b1", "s2", 100, 5), ("b1", "s3", 100, 3)]
ob.submit("b2", "buy", 10, 102)                     # takes s3's remaining 2 at 100, then s1's 5 at 101, rests 3 at 102
assert ob.trades[-2:] == [("b2", "s3", 100, 2), ("b2", "s1", 101, 5)] and ob._best("buy") == 102
ob.submit("b3", "buy", 4, 99); ob.cancel("b3"); assert 99 not in ob.where and not ob.bids[99]
ob.submit("m1", "sell", 10)                          # market sell: fills 3 at 102, rest cancels (no other bids)
assert ob.trades[-1] == ("m1", "b2", 102, 3) and ob._best("buy") is None
print("order book ok")

# Design 20: geohash encoding and the cell-plus-neighbours search.
B32 = "0123456789bcdefghjkmnpqrstuvwxyz"
def geohash(lat, lon, length=6):
    lat_r, lon_r, bits, even, out = [-90.0, 90.0], [-180.0, 180.0], 0, True, ""
    nbits = 0
    while len(out) < length:
        rng, val = (lon_r, lon) if even else (lat_r, lat)
        mid = (rng[0] + rng[1]) / 2
        bit = 1 if val >= mid else 0
        rng[0 if bit else 1] = mid
        bits = (bits << 1) | bit; nbits += 1; even = not even
        if nbits == 5:
            out += B32[bits]; bits, nbits = 0, 0
    return out
assert geohash(57.64911, 10.40744, 11) == "u4pruydqqvj"      # standard test vector
def cell_size(length):
    lon_bits = (5 * length + 1) // 2; lat_bits = 5 * length // 2
    return 360 / 2**lon_bits, 180 / 2**lat_bits
dlon, dlat = cell_size(6)
km_lat = dlat * 111.32; km_lon = dlon * 111.32               # at the equator
assert abs(km_lon - 1.22) < 0.01 and abs(km_lat - 0.61) < 0.01
# Points within one cell size of the query are always in the 3x3 block of cells around it.
random.seed(0)
for _ in range(2000):
    lat, lon = random.uniform(-60, 60), random.uniform(-170, 170)
    block = {geohash(lat + i * dlat, lon + j * dlon) for i in (-1, 0, 1) for j in (-1, 0, 1)}
    p = (lat + random.uniform(-dlat, dlat), lon + random.uniform(-dlon, dlon))
    assert geohash(*p) in block
print("geohash ok, cell ~ %.2f km x %.2f km" % (km_lon, km_lat))

# Design 12: count-min sketch overestimation bound.
def count_min(stream, eps, delta, seed=1):
    w, d = math.ceil(math.e / eps), math.ceil(math.log(1 / delta))
    salts = [str(seed * 1000 + i).encode() for i in range(d)]
    table = [[0] * w for _ in range(d)]
    h = lambda i, x: int.from_bytes(hashlib.blake2b(salts[i] + str(x).encode(), digest_size=8).digest(), "big") % w
    for x in stream:
        for i in range(d): table[i][h(i, x)] += 1
    return lambda x: min(table[i][h(i, x)] for i in range(d))
random.seed(1)
items = list(range(20_000))
stream = random.choices(items, weights=[1 / (k + 1) for k in items], k=100_000)   # Zipf-like
true = {}
for x in stream: true[x] = true.get(x, 0) + 1
eps, delta = 0.002, 0.01                                 # width 1,360, depth 5
est = count_min(stream, eps=eps, delta=delta)
errors = [est(x) - c for x, c in true.items()]
assert min(errors) >= 0                                  # never underestimates
assert max(errors) > 0                                   # collisions do occur at this width
assert sum(e > eps * len(stream) for e in errors) <= delta * len(errors)
print("count-min ok: max error", max(errors), "bound", eps * len(stream))

# Design 6: staleness of a page that changes as a Poisson process, revisited every T.
lam, T = 0.5, 3.0
formula = 1 - (1 - math.exp(-lam * T)) / (lam * T)
random.seed(2)
stale = 0
for _ in range(200_000):
    t = random.uniform(0, T)                  # random observation time since last visit
    stale += random.random() < 1 - math.exp(-lam * t)
assert abs(stale / 200_000 - formula) < 0.005
print("staleness ok: %.3f" % formula)
```

The alias test forces a collision before a successful insert. The first destination must survive unchanged. The order-book test checks that better prices match first, earlier orders match first at the same price, and a market order never rests. The spatial-index test checks a reference cell and its neighbours.

## Interview questions with model answers

**"Fan-out on write or on read for a feed?"** On write for ordinary accounts, because reads dominate and a precomputed list makes each read one lookup; on read for accounts with very many followers, whose posts would otherwise cost millions of writes each; merge both at read time.

**"How do you prevent a booking system from selling a seat twice?"** Make the claim on the seat an atomic conditional write (status from available to held, with an expiry) in the partition that owns the seat, and convert the hold to a sale only after payment; never check availability and then write in two separate steps.

**"Why is the matching engine single-threaded?"** Fairness and determinism require a total order of events per instrument; one thread processing a sequenced journal needs no locks, has predictable latency, and can be replicated exactly by replaying the journal. Throughput comes from partitioning instruments.

**"What is the difference between a log and a queue?"** A log retains ordered messages per partition for a time, and consumers track their own offsets, which allows replay and multiple independent consumers; a queue hands each message to one worker and deletes it after acknowledgement, which suits task distribution without ordering.

**"How do you achieve exactly-once counting of clicks?"** At-least-once delivery plus deduplication by click identifier, with aggregator state and input offsets checkpointed together and idempotent output writes keyed by window; a daily batch recomputation from raw events reconciles the streaming totals.

**"Why erasure coding instead of replication for an object store?"** For the same tolerance of lost fragments, a $(10,4)$ code uses 1.4 times the data size instead of 3 times for triple replication; the cost is reconstruction work on reads of lost fragments and on repairs, so small or hot objects may still be replicated.

**"How do you make shortest-path queries fast on a continental road network?"** Preprocess the graph (contraction hierarchies or a customisable partition-based method) so that a query explores hundreds of nodes instead of millions, and apply live traffic in a fast customisation step instead of redoing the preprocessing.

## Hard interview questions with worked answers

**Q1 (celebrity fan-out). "In your feed design, a celebrity with 80 million followers posts. Walk through what happens, and what the follower sees."** The post is written to the post store and the author's timeline; the fan-out worker sees that the author is above the push threshold and does nothing. When a follower opens the feed, the feed service reads the follower's precomputed list (posts pushed by ordinary followees) and the list of celebrities the follower follows (kept with the follow graph), fetches each celebrity's recent posts from the timeline cache (one cache entry serves millions of readers), merges by time or score, and hydrates. The follower sees the post at their next refresh; no write amplification occurred. The remaining cost is the merge at read time, bounded because a user follows few celebrities; for users who follow thousands of celebrities, cap the pull set to the most engaged ones.

**Q2 (exchange failover). "Your matching engine's primary crashes in the middle of a burst. How do you guarantee no acknowledged order is lost and no trade is executed twice?"** Every input message is sequenced and replicated to the journal before the gateway acknowledges it; the standby engine has replayed the journal up to the latest sequence number, so it holds identical state. On failover, it continues from the next sequence number. Outputs (execution reports, market data) carry the input sequence number that produced them, so downstream consumers discard duplicates emitted by both engines around the switch. Because the engine is deterministic, the standby produces the same trades the primary would have, which is why determinism is a design requirement rather than an optimisation.

**Q3 (cache consistency). "Your cache-aside service shows users stale profile data for minutes after they update it. Why, and how do you fix it?"** A common cause is the race between a reader and a writer: the reader misses, reads the old value from the database, the writer updates the database and deletes the cache entry, and then the slow reader writes the old value into the cache, where it stays until its time to live expires. Fixes: delete the cache entry after the database write and again after a short delay (double delete), use versioned values so that a write of an older version is rejected by the cache, or invalidate through the database's change stream, which is ordered with the writes. For the user's own view, read-your-writes can bypass the cache for a short time after an update.

**Q4 (ad-click hot partition). "During a sports final, one ad receives 30 percent of all clicks and the aggregator lags by ten minutes. What do you do now and afterwards?"** Now: adding consumers does not help, because one partition is read by one consumer, so mitigate by temporarily routing that ad's events through a salted key (`ad_id#k`) in the producer configuration, which spreads them over sixteen partitions, with a second-stage sum; dashboards show slightly delayed but correct totals because the batch reconciliation will catch any gaps. Afterwards: make salting automatic for keys detected as heavy hitters (a count-min sketch on the producer side flags them), and alert on per-partition lag rather than only global lag.

## Exercises

**Exercise 143.1.** A URL shortener uses six base-62 characters. How many links can it issue, and after how many random aliases does the probability of at least one collision reach one half?

*Solution.* $62^6\approx5.7\times10^{10}$ aliases. The birthday bound gives a collision probability of about $1-e^{-N^2/(2S)}$, which equals one half when $N\approx\sqrt{2S\ln2}\approx\sqrt{1.39\times5.7\times10^{10}}\approx2.8\times10^5$. Random aliases therefore need a collision check from the start, even when the space is mostly empty. Each insertion has a small chance of a clash, and the number of pairs grows quadratically with $N$.

**Exercise 143.2.** A token bucket has capacity 20 and rate 5 per second and is full at time 0. A client sends 30 requests at time 0 and then one request every 0.1 s. How many of the first 30 pass, and when does the next request pass?

*Solution.* 20 pass. The bucket is empty at time 0; it accumulates 5 tokens per second, so the first token is available at 0.2 s and the request sent at 0.2 s passes (the one at 0.1 s is rejected with a retry-after of 0.1 s).

**Exercise 143.3.** In Design 4 with $N=3$, a client wants reads that always see the latest acknowledged write and writes that survive the loss of one replica without blocking. Which $(W,R)$ should it choose, and what happens if two replicas are down?

*Solution.* $W=2,R=2$: $R+W>N$ gives overlapping quorums, and $W=2$ tolerates one failed replica. With two replicas down, neither quorum can be reached; the system must either reject operations (consistency) or accept sloppy quorums with hinted handoff (availability, with possible stale reads).

**Exercise 143.4.** Estimate the memory needed for the presence state of 300 million online users if each entry stores a user identifier (8 bytes), a gateway identifier (4 bytes), a last-heartbeat time (8 bytes) and 40 bytes of overhead in an in-memory store.

*Solution.* 60 bytes per user, 18 GB, which fits on a few machines; replication doubles it. The real cost of presence is the fan-out of updates, not the storage.

**Exercise 143.5.** An order book holds asks of 3 at 100 (order A, earlier), 4 at 100 (order B) and 6 at 101. A buy limit order for 9 at 101 arrives. List the trades and the resulting book.

*Solution.* 3 at 100 with A, 4 at 100 with B, 2 at 101 with the order at 101; the ask at 101 has 4 remaining and the buy order is fully filled, so nothing rests on the bid side.

**Exercise 143.6.** A daily active user base of 200 million opens a news feed eight times a day. The feed service caches each user's precomputed list of 500 post identifiers of 8 bytes for users active in the last 30 days (assume 400 million users). Estimate the read rate and the cache size.

*Solution.* $1.6\times10^9/86{,}400\approx18{,}500$ reads per second on average, perhaps 55,000 at peak. Cache: $4\times10^8\times500\times8$ bytes $=1.6$ TB, before replication, which needs a partitioned in-memory cluster of a dozen or more machines.

**Exercise 143.7.** Why can a monitoring system not compute the 99th-percentile latency of a service by averaging the 99th percentiles reported by each host? What should it store instead?

*Solution.* Percentiles are not linear: the 99th percentile of the union of samples depends on the full distributions, and averaging per-host percentiles can be far from it, especially when one host is slow. Store histograms with common bucket boundaries (or mergeable sketches such as t-digests), add them across hosts, and compute the percentile from the merged histogram.

**Exercise 143.8.** In Design 18, a hotel booking covers three nights. Why must the three inventory decrements be in one transaction, and what goes wrong with three separate conditional updates?

*Solution.* With separate updates, the first two nights can succeed and the third fail, leaving two nights reserved for a booking that cannot complete; concurrent bookings may then fail on those nights although the inventory is free. Either all three succeed or none; with separate updates, the system needs compensating releases, which is a saga, and other users can see the intermediate state.

## Fundamentals and follow-up

### Idempotency in classic systems

**Fundamentals.** A reservation request is retried using the same opaque operation ID. It succeeded the first time. What response should the retry see?

**Follow-up.** Two different clients concurrently try to reserve the same final seat. Design the storage invariant and test.

### Worked solutions

**Fundamentals.** Return the recorded outcome for that ID, including the same reservation identity when the request payload matches the original logical operation.

**Follow-up.** Use one durable authoritative seat record with at most one owner for the slot. Enforce the transition from available to reserved atomically, such as with a conditional update and a unique key. Send concurrent requests, induce response loss and retry. The invariant is at most one committed owner, while each logical request sees a consistent result.

## Further reading

Martin Kleppmann, *Designing Data-Intensive Applications* (2017), is the standard reference for the storage, replication, partitioning, consistency and stream-processing ideas used throughout this chapter. Alex Xu, *System Design Interview: An Insider's Guide*, volumes 1 and 2 (2020 and 2022), works many of these problems in interview format, including the proximity service, hotel reservation, ad-click aggregation, distributed message queue, object store, stock exchange, payment system and e-mail service. Giuseppe DeCandia et al., "Dynamo: Amazon's highly available key-value store" (SOSP 2007), is the source of the key–value design of Design 4. Jay Kreps, Neha Narkhede and Jun Rao, "Kafka: a distributed messaging system for log processing" (NetDB 2011), describes the log of Design 13. Graham Cormode and S. Muthukrishnan, "An improved data stream summary: the count-min sketch and its applications" (Journal of Algorithms, 2005), proves the bound used in Design 12. Robert Geisberger, Peter Sanders, Dominik Schultes and Daniel Delling, "Contraction hierarchies: faster and simpler hierarchical routing in road networks" (WEA 2008), introduced the routing method of Design 21. Martin Kleppmann and Alastair Beresford, "A conflict-free replicated JSON datatype" (IEEE TPDS 2017), and C. A. Ellis and S. J. Gibbs, "Concurrency control in groupware systems" (SIGMOD 1989), introduce CRDT-based and operational-transformation editing (Design 23).


*Added for the quantitative cores (November 2026):* Rene Cruz, "A calculus for network delay, part I" (IEEE Transactions on Information Theory, 1991), for arrival envelopes; Hao Che, Ye Tung and Zhijun Wang, "Hierarchical web caching systems: modeling, design and experimental results" (IEEE JSAC, 2002), and Christine Fricker, Philippe Robert and James Roberts, "A versatile and accurate approximation for LRU cache performance" (ITC 2012); Andrea Vattani, Flavio Chierichetti and Keegan Lowenstein, "Optimal probabilistic cache stampede prevention" (VLDB 2015); Jay Kreps, Neha Narkhede and Jun Rao, "Kafka: a distributed messaging system for log processing" (NetDB 2011), and the Apache Kafka documentation on replication; Wen Xia et al., "FastCDC" (USENIX ATC 2016), for content-defined chunking; Andrew Goldberg and Chris Harrelson, "Computing the shortest path: A* search meets graph theory" (SODA 2005); Robert Geisberger, Peter Sanders, Dominik Schultes and Daniel Delling, "Contraction hierarchies" (WEA 2008); Clarence Ellis and Simon Gibbs, "Concurrency control in groupware systems" (SIGMOD 1989), and Matthias Ressel, Doris Nitsche-Ruhland and Rul Gunzenhäuser, "An integrating, transformation-oriented approach to concurrency control and undo in group editors" (CSCW 1996); Charles Masson, Jee Rim and Homin Lee, "DDSketch: a fast and fully-mergeable quantile sketch with relative-error guarantees" (VLDB 2019).
**Primary course material (Appendix E).** [D07: Distributed-systems foundations: MapReduce, Dynamo, Spanner, Raft](source:D07).
