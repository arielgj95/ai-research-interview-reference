# Distributed-systems building blocks for machine-learning engineers

A request to score a recommendation may read features from several machines before the model can run. If one machine is slow, the service has to decide whether to wait, use a fallback, or report a failure. A request to submit a training job has a different concern. When it times out, a retry must avoid creating two jobs. We will use examples like these to study where the state lives and what guarantees each component can provide.

## Service interfaces and the request path

A request from a client typically traverses several layers (Figure 70.1). **DNS** resolves a name to the address of an entry point, often geographically chosen. A **content delivery network** caches static content and sometimes API responses near users. A **load balancer** distributes requests among replicas of a service. Layer-4 balancers route by connection (IP and port) and are fast; layer-7 balancers understand the protocol (HTTP, gRPC) and can route by path or header, terminate TLS, and retry. An **API gateway** handles cross-cutting concerns: authentication, rate limiting, request validation and routing to internal services. Behind it, **services** communicate by remote procedure calls, typically gRPC with Protocol Buffers internally (compact binary encoding, generated clients, streaming) and REST with JSON at public boundaries. **Service discovery** (a registry, DNS, or a service mesh) tells callers where the healthy replicas are.

![Figure 70.1. Common building blocks of an online service with its data plane. Stateless services scale by replication behind load balancers; state lives in caches, replicated databases, partitioned logs, and object storage; stream and batch processors derive new state from the log.](../diagrams/sd-building-blocks.pdf)

### Retrying a request that creates state

Suppose a client submits a training job. The server creates it and sends back an ID, but the reply is lost. A timeout tells the client that it did not receive a result. The timeout alone cannot tell it whether the job exists. If it retries with a new request identifier, the service may create another job.

The client can include an **idempotency key** on the first attempt and reuse that same key on retries of the same logical operation. Scope the key to the caller and the operation. Store the request's meaning, or a stable fingerprint of its relevant fields, with the key. If a repeat uses the same key with a different payload, reject it as a conflicting request. A replay of the original request can return the job ID already recorded. This also distinguishes a genuine second job request, which needs its own key.

Checking whether a key exists and creating the job in separate operations is unsafe. Two attempts may both observe the key as absent. For a database-backed job service, use a unique key constraint and put the job record, its idempotency result, and any pending message record in one database transaction. Concurrent attempts then converge on one committed record. If the job must be dispatched to a separate queue, a background publisher can send that pending message and retry if needed. If the publisher can crash after sending but before recording completion, the queue or worker also needs a stable job ID and idempotent handling. The database transaction protects its own writes. The worker's state transition or downstream service must protect the effect at its own boundary.

**Quick exercise.** Two replicas process the same submission key concurrently. Replica A commits the job and then crashes before replying. Replica B sees the committed key. What should B return? What if B sees the key with a different payload?

**Solution.** B returns the same committed job ID when the payload matches. A committed pending message can still be dispatched even though A crashed. If the payload is different, B signals a conflict. The cache or database must retain the key for the period during which a retry is expected. Once the key expires, the service may treat a replay as new, so that retention period belongs in the API contract.

### Pagination and schema changes

For a list endpoint, choose an ordering such as `(created_at, id)` with a unique tie breaker. A cursor can encode the last position in that ordering. The next request resumes after that position. This avoids scanning past a large numeric offset. It also avoids one common source of repeats when newer items are inserted before that position. If the caller needs every page to reflect exactly the same collection, use a snapshot or another stated consistency guarantee. Cursor ordering alone does not freeze the collection.

Versioning makes deploys safer when clients and servers upgrade at different times. Optional fields with documented defaults let older readers continue to handle newer messages. With a binary schema that identifies fields by number, such as Protocol Buffers, reserve removed field numbers to avoid interpreting a new field as an old one.

A service with no persistent local state can usually handle a retry on any healthy replica. That property makes replica scaling and replacement simpler. A database, cache, or log behind the service still has to make correct decisions about where shared state lives and how updates survive replica failures.

## Storage engines

A database's performance profile follows from its storage engine, and two designs dominate.

A **B-tree** keeps keys sorted in fixed-size pages arranged as a balanced tree, with a branching factor of hundreds, so a lookup among a billion keys touches three or four pages. Updates modify pages in place, protected by a write-ahead log for crash recovery. B-trees give fast, predictable reads and range scans, and are the default in relational databases. Their writes are random I/O, and each small update rewrites a whole page.

A **log-structured merge tree** (LSM tree) buffers writes in an in-memory sorted table (the memtable), also appended to a write-ahead log, and flushes it to disk as an immutable sorted file (an SSTable) when full. Background **compaction** merges SSTables, discarding overwritten and deleted entries. Writes are sequential and fast, which suits write-heavy workloads such as event ingestion and counters. Reads may have to check several SSTables, so each SSTable carries a Bloom filter (described below) that lets a read skip files that cannot contain the key. LSM trees trade **write amplification** (data is rewritten during compactions), **read amplification** (several files per read) and **space amplification** (obsolete versions awaiting compaction); compaction strategies (levelled or size-tiered) choose among these. Most distributed key–value and wide-column stores (Bigtable, Cassandra, HBase, RocksDB underneath many systems) use LSM trees.

### Amplification, quantified

The trade-offs among storage engines can be put in numbers by counting how many times a byte is written and how many places a read must look. Let the in-memory buffer hold $B$ bytes, the data hold $N$ bytes, and let each level of an LSM tree be $T$ times larger than the previous one (the size ratio), so there are $L\approx\log_T(N/B)$ levels.

Under **levelled** compaction each level holds one sorted run. When a level overflows, its data are merged into the next level, which is $T$ times larger, and merging rewrites the overlapping part of the larger level; over the life of a byte, each move down one level costs on the order of $T$ rewrites of comparable data, so the **write amplification** is $O(T\cdot L)$. A point read probes one run per level, at most $L$ runs, and Bloom filters reduce the expected disk reads to about $1+L\varepsilon$ with false-positive rate $\varepsilon$. Space amplification is small, about $1+1/T$, because only the last level holds most of the data and obsolete versions are merged away quickly. Under **tiered** (size-tiered) compaction each level accumulates up to $T$ runs before merging them all into one run of the next level, so each byte is written once per level, a write amplification of $O(L)$, while reads may probe up to $T$ runs per level, $O(T\cdot L)$, and obsolete versions can occupy up to about $T$ times the live data. With $N/B=1{,}000$ and $T=10$ ($L=3$), levelled compaction rewrites each byte on the order of 30 times and reads at most 3 runs; tiered compaction writes about 3 times and reads up to 30 runs. A **B-tree** has height $\log_bN$ for fan-out $b$ (three or four for a billion keys), reads one page per level, and rewrites a whole page for each small update, so its write amplification is roughly page size over record size (a 4 KB page and 100-byte records give 40), plus the write-ahead log.

These are order-of-magnitude counting arguments, and real engines (RocksDB's partial compactions, per-level size ratios, tiered-then-levelled hybrids) shift the constants. Their content is a three-way trade-off among read cost, update cost and memory or space overhead, which Athanassoulis et al. (2016) summarized as the RUM conjecture: no access method optimizes all three. For machine-learning systems it predicts where each engine belongs: write-heavy event and counter ingestion in levelled or tiered LSM stores tuned for writes, point-lookup feature serving in levelled LSM stores or B-trees with Bloom filters and large caches, and analytic training reads in columnar files.

**Columnar storage** stores each column of a table contiguously rather than each row. Analytical queries that read a few columns of billions of rows read only those columns, and values of one column compress well (dictionary, run-length and delta encodings). File formats such as Parquet and ORC store row groups with per-column chunks and statistics (minimum and maximum per chunk) that let queries skip irrelevant data. Columnar formats are the standard for training datasets and feature tables, because training jobs read many rows of a subset of columns. They are poor for point lookups and updates of single rows, which is why serving features come from key–value stores and training features from columnar tables, and why keeping the two consistent is a central problem of feature platforms (Chapter 73).

## Kinds of databases and when machine-learning systems use them

**Relational databases** (PostgreSQL, MySQL, and distributed variants such as Spanner or CockroachDB) offer schemas, joins, secondary indexes and transactions. ML systems use them for metadata: the model registry, experiment tracking, dataset and job catalogues, configuration, and anything that needs transactional integrity, such as budgets or job state.

**Key–value stores** (Redis, Memcached, DynamoDB, and LSM-based stores) map a key to a value with millisecond or sub-millisecond latency and scale horizontally by partitioning keys. They hold online features, user state, session data, embeddings for lookup, and caches.

**Wide-column stores** (Bigtable, Cassandra, HBase) are partitioned, sorted key–value stores whose values are rows with many columns, often versioned by timestamp. They suit time-series of per-entity data, such as a user's event history, and high write throughput.

**Document stores** (MongoDB, Firestore) store nested JSON-like documents with flexible schemas, convenient for product catalogues and content metadata.

**Object storage** (Amazon S3, Google Cloud Storage, Azure Blob) stores immutable blobs addressed by key, with very high durability (typically eleven nines, achieved by erasure coding across failure domains), effectively unlimited capacity, high aggregate throughput, and per-request latency of tens of milliseconds. It holds raw logs, training data, model checkpoints and artifacts. It is not a file system: listing is slow, objects are written whole, and renames are copies, which matters for checkpointing (Chapter 90).

**Data warehouses and lakehouses.** A warehouse (BigQuery, Snowflake, Redshift) is a managed columnar database for SQL analytics. A data lake stores files (often Parquet) in object storage; table formats such as Apache Iceberg, Delta Lake and Apache Hudi add a transaction log on top, giving atomic commits, schema evolution, and **time travel**, the ability to read a table as of a past snapshot. Time travel is valuable for machine learning, because a training set can be reproduced exactly by recording the snapshot it was read from.

**Search engines** (Elasticsearch, OpenSearch, Vespa) maintain inverted indexes for lexical retrieval, often combined with vector search (Chapter 79). **Vector databases** maintain approximate nearest-neighbour indexes with metadata filtering (Chapter 82). **Graph databases** store adjacency for traversal queries, although large-scale graph learning more often uses partitioned adjacency in key–value stores or files (Chapter 83). **Time-series databases** store metrics with compression tuned for timestamped numeric data, and are used for monitoring.

## Partitioning

When data or load exceeds one machine, it is **partitioned** (sharded): each partition holds a subset of keys and lives on one or more machines. Two schemes dominate.

**Range partitioning** assigns contiguous key ranges to partitions. Range scans are efficient, since adjacent keys live together, but load can concentrate: keys that are timestamps send all current writes to the last partition. Range-partitioned systems split partitions that grow too large or too hot.

**Hash partitioning** assigns a key to partition $h(k)\bmod n$. Load spreads evenly for typical keys, but range scans must query all partitions, and changing $n$ moves almost every key: when going from $n$ to $n+1$ partitions, a key stays only if $h(k)\bmod n=h(k)\bmod(n+1)$, which holds for about $1/(n+1)$ of keys.

**Consistent hashing** avoids mass movement. Servers and keys are hashed onto a circle, and each key is assigned to the first server clockwise from it. Adding a server moves only the keys between it and its predecessor, about $1/n$ of the total. With one point per server, the arcs have very unequal lengths (the arc owned by a server is approximately exponentially distributed, and the largest of $n$ arcs is about $\ln n$ times the average), so each server is given $V$ **virtual nodes**, points on the circle. A server's load is then a sum of $V$ arcs, and its relative standard deviation falls roughly as $1/\sqrt V$; with a few hundred virtual nodes, loads are within a few percent of each other. Virtual nodes also allow heterogeneous machines (more points for larger machines) and spread a failed server's load over many successors. The laboratory measures these effects. **Rendezvous hashing** (highest random weight) is an alternative: each key goes to the server with the highest $h(k,s)$, which has the same minimal-movement property without a ring.

### Arc lengths, jump and rendezvous hashing, and bounded loads

The imbalance of a ring with one point per server follows from the spacings of uniform points on a circle. With $n$ points placed independently and uniformly, the $n$ arcs have the joint distribution of uniform spacings, and for large $n$ each is approximately exponential with mean $1/n$. The largest of $n$ such arcs has expected length $H_n/n$, where $H_n=\sum_{i=1}^n1/i\approx\ln n+0.577$, so the most loaded of 20 servers expects $H_{20}=3.60$ times the average load. With $V$ virtual nodes per server, a server's share is a sum of $V$ approximately independent arcs, a Gamma variable whose coefficient of variation is $1/\sqrt V$: 100 virtual nodes give about 10% spread, 400 about 5%.

Two alternatives avoid the ring. **Rendezvous (highest-random-weight) hashing** assigns key $k$ to $\arg\max_sh(k,s)$. Removing a server moves only its keys, each to the server with its second-highest weight, and adding one moves to it exactly the keys for which it is the new maximum, an expected $1/(n+1)$ of all keys; a lookup costs $O(n)$ hash evaluations, reduced by hierarchical variants. **Jump consistent hashing** (Lamping and Veach, 2014) computes a bucket number in $O(\ln n)$ time with no stored state, by a pseudo-random walk that, when the number of buckets grows from $n$ to $n+1$, moves each key to the new bucket with probability exactly $1/(n+1)$; its limitation, stated by its authors, is that buckets must be numbered sequentially, so it suits shards that are added or removed at the end, not arbitrary servers that fail.

Balance in keys is not balance in load when popularity is skewed. One hot key sends all its traffic to one server whatever the hashing scheme. **Consistent hashing with bounded loads** (Mirrokni, Thorup and Zadimoghaddam, 2016) gives each server a capacity $\lceil c\thinspace m/n\rceil$ for $m$ requests (or clients) and $n$ servers, with $c=1+\epsilon$, and forwards an arrival to the next server clockwise when its home server is full. No server exceeds the cap by construction; the authors prove that the expected number of moves when a client or server is added or removed grows only by a factor $O(1/\epsilon^2)$ for $\epsilon\le1$ compared with unconstrained consistent hashing. The price is locality: forwarded requests miss the cache affinity that consistent hashing was chosen for.

The laboratory measures these effects on 30,000 keys and 20 servers. Jump hashing gives a maximum load 1.061 times the mean and moves 4.65% of keys when a 21st server is added; rendezvous hashing 1.042 and 4.71%; the minimum possible is $`1/21=4.76\%`$, and in both schemes every moved key goes to the new server. On a ring with 100 virtual nodes per server and 100,000 requests whose keys follow a Zipf distribution with exponent 1.3, the busiest server carries 5.74 times the mean load; bounded loads with $c=1.25$ and $c=1.1$ cap it at 1.25 and 1.10 times the mean, at the cost of serving 38.7% and 44.8% of requests away from their home server.

```python
import numpy as np, hashlib
# Placement schemes for keys on servers: ring with virtual nodes, rendezvous hashing and jump hashing,
# then consistent hashing with bounded loads under a skewed (Zipf) key popularity.
ph_rng = np.random.default_rng(7006)
def ph_h(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), 'big')
ph_keys = [ph_h(f"k{i}") for i in range(30_000)]
def ph_jump(key, n):                                 # Lamping and Veach (2014)
    b, j = -1, 0
    while j < n:
        b = j
        key = (key * 2862933555777941757 + 1) % (1 << 64)
        j = int((b + 1) * ((1 << 31) / ((key >> 33) + 1)))
    return b
def ph_rendezvous(key, n):
    return max(range(n), key=lambda s: ph_h(f"{key}/{s}"))
for name, f in [("jump", ph_jump), ("rendezvous", ph_rendezvous)]:
    a = np.array([f(k, 20) for k in ph_keys]); b = np.array([f(k, 21) for k in ph_keys])
    load = np.bincount(a, minlength=20)
    print(f"{name:10s}: max/mean load {load.max()/load.mean():.3f}, keys moved 20->21 {np.mean(a != b):.4f} "
          f"(minimum 1/21 = {1/21:.4f}), moved keys all go to the new server: {bool(np.all(b[a != b] == 20))}")
print(f"ring with one point per server: expected largest arc / mean arc = H_20 = {sum(1/i for i in range(1, 21)):.2f}")
# Bounded loads (Mirrokni et al.): requests arrive one by one with Zipf-distributed keys; each goes to the
# first server clockwise whose request count is below c times the current average.
pts = sorted((ph_h(f"s{s}#{v}"), s) for s in range(20) for v in range(100))
ring_pts = np.array([p for p, _ in pts], dtype=np.uint64); ring_srv = np.array([s for _, s in pts])
req_keys = (ph_rng.zipf(1.3, 100_000) - 1) % len(ph_keys)
home = np.searchsorted(ring_pts, np.array(ph_keys, dtype=np.uint64)) % len(ring_srv)
for c in [None, 1.25, 1.1]:
    load = np.zeros(20); away = 0
    for placed, kidx in enumerate(req_keys):
        j = home[kidx]
        if c is not None:
            cap = np.ceil(c * (placed + 1) / 20)
            while load[ring_srv[j]] + 1 > cap:
                j = (j + 1) % len(ring_srv)
        load[ring_srv[j]] += 1; away += ring_srv[j] != ring_srv[home[kidx]]
    print(f"ring with 100 vnodes, Zipf(1.3) requests, bound c={c}: max/mean load {load.max()/load.mean():.2f}, "
          f"requests served away from their home server {away / len(req_keys):.3f}")
```

**Hot keys** defeat any partitioning scheme: a celebrity's profile, a viral item, a popular query. Remedies include replicating hot keys to several partitions and spreading reads among them, adding a random suffix to split writes to a hot key into several sub-keys that are summed on read, caching hot keys in front of the store, and detecting hot keys with a heavy-hitter sketch. Recommendation and ads systems meet hot keys constantly, because popularity is heavy-tailed.

**Secondary indexes** complicate partitioning. A **local** index (each partition indexes its own data) makes writes cheap but queries by the indexed attribute must ask every partition (scatter–gather). A **global** index is itself partitioned by the indexed attribute; reads are targeted but writes must update another partition, usually asynchronously.

## Replication

Data is **replicated** for durability, availability and read throughput. Three designs exist.

**Single-leader replication.** All writes go to a leader, which streams its log to followers; reads can go to the leader (fresh) or to followers (scalable, possibly stale). Replication may be **synchronous** (the write is acknowledged after followers confirm, safer and slower) or **asynchronous** (acknowledged immediately, faster, with a window in which an acknowledged write can be lost if the leader fails). **Replication lag** produces anomalies: a user who writes and then reads from a lagging follower may not see their own write. Guarantees such as **read-your-writes** (route a user's reads to the leader for a while after they write, or to a follower that has caught up to the write's log position) and **monotonic reads** (route a user to the same replica) remove the worst anomalies. When the leader fails, a follower is promoted (**failover**), which risks losing unreplicated writes and requires all nodes to agree on the new leader; agreeing safely is the consensus problem below.

**Multi-leader replication** accepts writes at several leaders, typically one per region, and replicates between them asynchronously. Writes are fast locally and survive a region's loss, but concurrent writes to the same item in different regions conflict and must be resolved: by last-writer-wins (simple, loses data), by application-specific merges, or by **conflict-free replicated data types** (CRDTs), data structures such as grow-only counters and observed-remove sets whose merge is commutative, associative and idempotent, so replicas converge regardless of order.

### Why conflict-free replicated data types converge

A state-based CRDT converges because of algebra, not because of timing. Its states form a **join-semilattice**: a partial order in which any two states $x,y$ have a least upper bound $x\sqcup y$. Replicas merge by taking the join, which is commutative ($x\sqcup y=y\sqcup x$), associative and idempotent ($x\sqcup x=x$), and every local update moves the state upward in the order. Then the state of a replica is the join of all updates it has received, whatever the order and however many times each arrived, so any two replicas that have received the same set of updates are in the same state: strong eventual consistency (Shapiro et al., 2011). A grow-only counter stores a vector with one entry per replica, increments its own entry, merges by element-wise maximum and reads the sum; a counter that also decrements is a pair of grow-only counters. The algebra also marks the limit: an invariant such as "the balance never goes below zero" or "an item is sold at most once" is not preserved by merging two states that each satisfied it, so it needs coordination. Bailis et al. (2014) characterize exactly which invariants can be maintained without coordination ("invariant confluence"), which is the precise answer to the interview question of which ML-system state can live in an eventually consistent store: counters, sets of seen items and feature aggregates can; budgets, inventory and unique assignments cannot.

**Leaderless replication** (Dynamo-style) sends each write to $n$ replicas and considers it successful after $w$ acknowledge; each read queries $r$ replicas and takes the newest version. If $r+w>n$, every read set overlaps every write set in at least one replica, so a read sees the latest acknowledged write, absent concurrent writes and failures during the operation. Typical settings are $n=3$, $w=r=2$. Lowering $w$ or $r$ trades consistency for latency and availability. Stale replicas are repaired by **read repair** (a read that sees an old version writes the new one back) and **anti-entropy** (background comparison of replicas using Merkle trees, which identify differing key ranges by comparing hashes top-down).

## Consistency models, CAP, and PACELC

A **consistency model** states what values reads may return in the presence of concurrent writes and replication.

**Linearizability** (strong consistency) makes the system behave as if there were a single copy of the data and each operation took effect atomically at some instant between its start and end. Once a write completes, every later read returns it or something newer. It is the easiest model to reason about and the most expensive, because every operation must coordinate.

**Sequential consistency** requires that all processes see operations in some single order consistent with each process's program order, but not necessarily in real-time order. **Causal consistency** requires only that causally related operations (a reply after the message it answers) be seen in order by everyone; concurrent operations may be seen in different orders. **Eventual consistency** guarantees only that replicas converge if writes stop. Between these, **session guarantees** (read-your-writes, monotonic reads, writes-follow-reads) give each client a sensible view cheaply.

The **CAP theorem** states that when a network partition separates replicas, a system must choose between consistency (linearizability) and availability (every request to a non-failed node receives a response). It is a statement about behaviour during partitions only. **PACELC** completes it: if there is a Partition, choose between Availability and Consistency; Else, in normal operation, choose between Latency and Consistency. Most of the time there is no partition, and the real trade-off is that strong consistency costs latency, especially across regions, where a round trip is tens to hundreds of milliseconds.

For machine-learning designs, the practical question is which data needs which guarantee. Feature counters, embeddings, popularity statistics, and model outputs tolerate eventual consistency, because a few seconds of staleness or a small disagreement between replicas changes predictions negligibly. Permissions and access control, budgets and spend, inventory reservations, idempotency records, deletion requests, model-release pointers and experiment assignments need strong consistency, or at least careful design, because acting on stale values causes real harm: a revoked document shown to an assistant, an advertiser overcharged, an item sold twice, a deleted user's data used in training.

### Linearizability, precisely, and why a quorum needs a write-back

Consistency models are statements about **histories**: the record of each operation's invocation time, response time and result, as seen by clients. A history of operations on a register is **linearizable** (Herlihy and Wing, 1990) if there is a total order of its operations such that (i) the order respects real time, meaning that if operation $a$ returned before $b$ was invoked, $a$ precedes $b$; and (ii) every read returns the value of the latest write before it in that order. Each operation then appears to take effect at a single point between its invocation and its response. Two properties make the definition useful. It is **local**: a system is linearizable if each object in it is, so objects can be reasoned about one at a time. And it can be **checked**: given a history, a search over orders (Wing and Gong, 1993) either finds a valid order or proves that none exists. The search picks, at each step, an operation that no remaining operation finished before, applies it to the abstract register, and backtracks on a contradiction; with memoization on the set of remaining operations and the register's value, histories of tens of operations are checked instantly, and tools such as Jepsen and Porcupine apply the same idea to histories recorded from real databases.

The definition explains why quorum intersection is not enough. Take three replicas, $w=r=2$. A write of value 1 has reached replica 0 only and is still in flight. Reader A queries replicas 0 and 1, sees timestamps 1 and 0, returns 1 and finishes. Reader B starts afterwards, queries replicas 1 and 2, and returns 0. Each read intersected the write quorum the write would eventually have, yet B, which started after A finished, saw an older value than A: the history "new then old" has no valid order, because B must follow A and A must follow the write. The fix of Attiya, Bar-Noy and Dolev (1995), the ABD algorithm, adds a second phase to reads: before returning the newest value it saw, the reader writes that value back to a majority. Any later read then intersects a majority that holds a value at least that new. ABD makes single-writer registers linearizable at the cost of a second round trip on reads; multi-writer registers also need writers to read the highest timestamp first. Dynamo-style stores that skip the write-back and use sloppy quorums give, by design, something weaker.

The laboratory simulates three replicas with exponential message delays, one writer and two readers, and checks 2,000 random histories of twelve operations each with a Wing–Gong checker. Without write-back, 26 histories are not linearizable; with ABD's write-back, none is. The hand-built new-then-old history above is rejected by the checker.

```python
import numpy as np, heapq
from functools import lru_cache
# A three-replica register. One writer and two readers issue operations back to back; every message has
# an exponential delay. A read queries all replicas and returns the newest of the first two replies.
# With write_back=True (the ABD algorithm), the reader first writes that value back to two replicas.
lz_rng = np.random.default_rng(7001)
def lz_history(write_back, n_writes=4, reads_each=4):
    reps = [(0, 0)] * 3                                  # (timestamp, value) per replica
    ev = []; seq = [0]; hist = []; ops = {}
    def push(t, *a):
        seq[0] += 1; heapq.heappush(ev, (t, seq[0]) + a)
    def start(client, t):
        k = ops_left[client]
        if k == 0: return
        ops_left[client] -= 1
        oid = len(ops); kind = 'w' if client == 'W' else 'r'
        ops[oid] = dict(client=client, kind=kind, inv=t, phase=1, replies=[], val=None)
        if kind == 'w':
            ops[oid]['val'] = ops[oid]['ts'] = n_writes - k + 1
            for r in range(3): push(t + lz_rng.exponential(1), 'store', r, oid)
        else:
            for r in range(3): push(t + lz_rng.exponential(1), 'query', r, oid)
    ops_left = {'W': n_writes, 'R1': reads_each, 'R2': reads_each}
    for c in ops_left: start(c, lz_rng.exponential(1))
    while ev:
        t, _, kind, r, oid = heapq.heappop(ev); op = ops[oid]
        if kind == 'store':                               # replica applies a newer timestamp
            if op['ts'] > reps[r][0]: reps[r] = (op['ts'], op['val'])
            push(t + lz_rng.exponential(1), 'ack', r, oid)
        elif kind == 'query':
            push(t + lz_rng.exponential(1), 'reply', r, oid, ) ; op.setdefault('seen', {})[r] = reps[r]
        elif kind in ('ack', 'reply'):
            op['replies'].append(r)
            if len(op['replies']) != 2: continue          # act on the second reply only
            if op['kind'] == 'r' and op['phase'] == 1:
                ts, val = max(op['seen'][x] for x in op['replies'])
                op['val'] = val
                if write_back:
                    op.update(phase=2, replies=[], ts=ts)
                    for x in range(3): push(t + lz_rng.exponential(1), 'store', x, oid)
                    continue
            hist.append((op['inv'], t, op['kind'], op['val']))
            start(op['client'], t + lz_rng.exponential(0.5))
    return hist
def lz_linearizable(hist):
    """Wing-Gong search: some total order consistent with real time in which each read sees the last write."""
    hist = tuple(sorted(hist))
    @lru_cache(maxsize=None)
    def ok(remaining, value):
        if not remaining: return True
        first_resp = min(hist[i][1] for i in remaining)
        for i in remaining:
            inv, resp, kind, val = hist[i]
            if inv > first_resp: continue                 # some other op finished before this one began
            if kind == 'r' and val != value: continue
            if ok(remaining - {i}, val if kind == 'w' else value): return True
        return False
    return ok(frozenset(range(len(hist))), 0)
for wb in [False, True]:
    bad = sum(not lz_linearizable(lz_history(wb)) for _ in range(2000))
    print(f"quorum reads {'with' if wb else 'without'} write-back: {bad} of 2000 random histories not linearizable")
# The classic violation, built by hand: write(1) has reached replica 0 only; R1 reads {0,1} -> 1,
# then R2 starts after R1 returned and reads {1,2} -> 0.
print("hand-built new-then-old history linearizable?",
      lz_linearizable([(0.0, 10.0, 'w', 1), (1.0, 2.0, 'r', 1), (3.0, 4.0, 'r', 0)]))
```

### How stale is a partial quorum?

When $r+w\le n$ (a **partial quorum**, chosen for latency), a read can miss the latest write, and the question is how often. Probabilistically bounded staleness (Bailis et al., 2012) answers it. Suppose a write was acknowledged by exactly $w$ replicas chosen uniformly at random, and has not yet propagated further, and a read contacts $r$ replicas chosen uniformly. The read misses the write exactly when all $r$ read replicas lie among the $n-w$ that lack it:

```math
P(\text{miss})=\binom{n-w}{r}\Big/\binom{n}{r}.
```

If the last $k$ writes were placed independently, the probability that the read is older than all of them, called $k$-staleness, is that quantity to the power $k$. Anti-entropy and read repair make the real probability fall quickly with the time since the write; Bailis et al. model that propagation with measured delay distributions and report that eventually consistent configurations often return consistent data within tens of milliseconds while saving latency (this summary is from the paper's abstract). The laboratory at the end of the chapter simulates the time dimension; the formula here gives the worst case, immediately after acknowledgement. It is checked for four configurations: with $n=3,w=1,r=1$ a read misses the last write with probability 0.6667 (simulated 0.6627) and is older than all of the last three with probability 0.2963 (0.2968); with $n=5,w=2,r=2$ the probabilities are 0.3000 and 0.0270 (0.2999 and 0.0270).

```python
from math import comb
# PBS k-staleness: each of the last k writes was acknowledged by exactly w random replicas and has not
# propagated further; a read of r random replicas misses all of them with probability (C(n-w,r)/C(n,r))^k.
pb_rng = np.random.default_rng(7002)
for n, w, r in [(3, 1, 1), (3, 1, 2), (5, 2, 2), (5, 1, 3)]:
    p1 = comb(n - w, r) / comb(n, r)
    for k in [1, 3]:
        trials = 100_000
        miss = np.ones(trials, bool)
        reads = np.argsort(pb_rng.random((trials, n)), axis=1)[:, :r]
        for _ in range(k):
            writes = np.argsort(pb_rng.random((trials, n)), axis=1)[:, :w]
            hit = (reads[:, :, None] == writes[:, None, :]).any(axis=(1, 2))
            miss &= ~hit
        print(f"n={n} w={w} r={r} k={k}: P(read older than all last {k} writes) = {p1 ** k:.4f}, simulated {miss.mean():.4f}")
```

## Consensus and coordination

A group of replicas uses consensus to agree on the same sequence of commands even when some machines fail. In Raft, a majority elects a leader for a numbered term. The leader records commands in its log and sends them to followers. Once a command is committed, replicas can apply it in order. With five replicas, three can form a majority, so the cluster can still make progress after two crash failures if the remaining replicas can communicate and elect a leader. Coordination services use a replicated log for small but important pieces of state, such as which worker owns a job or which model version receives traffic.

### Why consensus is hard, and why Raft is safe

**The impossibility result.** Fischer, Lynch and Paterson (1985) proved that in an asynchronous system, one with no bound on message delays or on the relative speed of processes, no deterministic protocol can guarantee that processes reach agreement if even one of them may crash. The intuition is that a process that has not been heard from may be crashed or merely slow, and a protocol that waits for it may wait forever, while one that proceeds without it may decide differently from what it would have proposed. Practical protocols therefore separate two properties. **Safety** (no two nodes decide different values; committed log entries are never lost or reordered) holds under all timing. **Liveness** (a decision is eventually reached) is guaranteed only when the network behaves synchronously for long enough, the partial-synchrony model of Dwork, Lynch and Stockmeyer (1988). This is why a consensus cluster can stall during a network storm but should never corrupt its log.

**Paxos in one paragraph.** Single-decree Paxos (Lamport, 1998, 2001) has a proposer pick a ballot number $b$ higher than any it has seen and ask a majority of acceptors to promise not to accept lower ballots, returning any value they have already accepted (phase 1). If any acceptor reported an accepted value, the proposer must propose the value with the highest ballot among them; otherwise it may propose its own. It then asks a majority to accept $(b,v)$ (phase 2). A value is chosen when a majority accepts it. Safety follows from majority intersection: any later proposer's phase-1 majority contains an acceptor that accepted the chosen value, and that acceptor reports an acceptance at the chosen ballot or a later one. Induct on the intervening ballots. A reported higher acceptance already carries the chosen value by the induction hypothesis, so taking the highest reported acceptance preserves it. Multi-Paxos runs phase 1 once for a stable leader and phase 2 per log entry.

**What Raft counts as committed.** A leader can commit an entry from its own term once that entry is stored on a majority. In doing so it also commits earlier entries in its log. Merely copying an entry from an earlier term to a majority does not commit it. An election compares the term of the candidates' last entries first, using their log lengths only to break ties. A candidate with a later last-entry term can therefore win even if it is missing the older entry that has just been copied. Figure 8 of the Raft paper gives a trace where counting the older entry directly would let a later leader overwrite it.

To see why the current-term rule works, consider the first later leader whose log would be missing a committed current-term entry. One server must belong to both the majority that stored the entry and the majority that elected that later leader. This voter accepted the entry before voting. Otherwise it would already know about the higher term and reject the earlier leader's request. The entry must still be in the voter's log at the vote, since each intervening leader has it by the choice of the first leader missing it. The candidate's log must be at least as up to date as the voter's. If their last-entry terms are equal, the candidate's log is at least as long, and Raft's log-matching rule gives it the voter's prefix through the committed entry. If the candidate's last-entry term is later, that entry came from an intervening leader. That leader already had the committed entry, so the candidate's matching prefix contains it too. Both cases contradict the assumption that the candidate lacked the entry. [Ongaro and Ousterhout, Raft paper, Sections 5.4 and 8](https://raft.github.io/raft.pdf)

**Reads.** Before answering a linearizable read from memory, a leader needs to know which entries are committed, confirm that it still leads, and apply entries through the read's chosen commit index. One approach commits an entry in the current term and confirms leadership with a majority heartbeat before serving reads, waiting for the local state machine to catch up if necessary. A lease-based approach can avoid that round trip under additional timing assumptions. A process that only remembers it was once the leader can serve stale data after a failover.

### A worker wakes up after losing its lease

**Interview prompt.** A background worker acquires a lease to publish a model. It pauses long enough for the lease to expire. Another worker takes over and publishes version 8. The first worker wakes up and sends its delayed request to publish version 7. Where do you stop the stale write?

A check in the first worker before sending the request leaves a gap. It can pause after the check, or the request can spend time in transit. Give every new owner a strictly increasing number called a fencing token. Have the service storing the live model pointer check that token as part of the same atomic operation that writes the pointer. The worker's number establishes which ownership period it belongs to. The model's version can move backward during an intentional rollback, so model version and ownership number serve different purposes.

For this example the coordinator installs each new token on the pointer record before the new worker serves as owner. Suppose the first worker has token 41 and the second has token 42. The store now accepts writes only with token 42. Version 8 is published, and the request bearing token 41 is rejected even if it arrives afterward. If the ownership record and the pointer live in different stores, checking one and independently writing the other brings the race back. Either establish a common atomic boundary or give the destination a protocol for rejecting stale generations. A store that only remembers the highest token it has seen will reject an old request after it sees the new token. If ownership must take effect sooner, installation of the token is part of handing over ownership. [Burrows, The Chubby Lock Service, Section 2.4](https://www.usenix.org/legacy/events/osdi06/tech/full_papers/burrows/burrows_html/)

```python
import sqlite3

with sqlite3.connect(":memory:") as pointer_db:
    pointer_db.execute("CREATE TABLE pointer (name TEXT PRIMARY KEY, token INTEGER, version INTEGER)")
    pointer_db.execute("INSERT INTO pointer VALUES ('search', 41, 6)")
    transfer = pointer_db.execute(
        "UPDATE pointer SET token = ? WHERE name = ? AND token < ?", (42, "search", 42)
    )
    assert transfer.rowcount == 1

    def publish(token, version):
        result = pointer_db.execute(
            "UPDATE pointer SET version = ? WHERE name = ? AND token = ?",
            (version, "search", token),
        )
        return result.rowcount == 1

    assert publish(42, 8)
    assert not publish(41, 7)
    assert pointer_db.execute("SELECT token, version FROM pointer").fetchone() == (42, 8)
    assert publish(42, 6)  # The current owner can deliberately roll back.
```

This local example checks the write condition with a single statement. In a deployed system, use a durable, authoritative owner record. If one owner can issue multiple writes that arrive out of order, use a separate ordering or idempotency rule within that token.

### Availability of a quorum

A cluster of $n=2f+1$ nodes makes progress while a majority is up. With independent node unavailability $p$,

```math
P(\text{quorum unavailable})=\sum_{j=f+1}^{n}\binom{n}{j}p^j(1-p)^{n-j}\approx\binom{n}{f+1}p^{f+1}.
```

With $p=0.01$, three nodes give $2.98\times10^{-4}$, five $9.85\times10^{-6}$, seven $3.42\times10^{-7}$. Placement matters more than size once failures are correlated, because a zone outage removes several nodes at once. The laboratory adds zone outages of probability 0.001 each: three nodes in three zones are unavailable with probability $3.90\times10^{-4}$, five nodes spread 2–2–1 over three zones $7.50\times10^{-5}$, but five nodes spread 3–2 over two zones $1.08\times10^{-3}$, worse than three nodes in three zones, because losing the zone with three nodes loses the majority, and five nodes in one zone $9.82\times10^{-4}$. The rule is to place a consensus group so that no single failure domain holds a majority, which needs at least three domains.

```python
from math import comb
# Availability of a majority quorum: 2f+1 nodes, each down independently with probability p,
# plus zone outages (probability z per zone) that take down every node in the zone.
ca_rng = np.random.default_rng(7003)
def ca_quorum_up(layout, p, z, trials=400_000):
    n = sum(layout); need = n // 2 + 1
    zone_down = ca_rng.random((trials, len(layout))) < z
    up = np.zeros(trials, dtype=np.int64)
    for zi, k in enumerate(layout):
        node_up = (ca_rng.random((trials, k)) >= p).sum(axis=1)
        up += np.where(zone_down[:, zi], 0, node_up)
    return np.mean(up >= need)
p, z = 0.01, 0.001
for n in [3, 5, 7]:
    analytic = sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(n // 2 + 1))
    print(f"{n} nodes, independent failures only: quorum unavailable {1 - analytic:.2e}")
for name, layout in [("3 nodes in 3 zones", (1, 1, 1)), ("5 nodes in 3 zones (2,2,1)", (2, 2, 1)),
                     ("5 nodes in 2 zones (3,2)", (3, 2)), ("5 nodes in 1 zone", (5,))]:
    print(f"{name:28s}: quorum unavailable {1 - ca_quorum_up(layout, p, z):.2e} (zone outage probability {z})")
```

**Distributed locks and leases** need care. A lock holder can pause (a long garbage-collection pause, a network delay) beyond its lease, while another node acquires the lock; when the first resumes, two nodes believe they hold it. The fix is a **fencing token**: the lock service issues a monotonically increasing number with each grant, and the protected resource rejects requests carrying a token older than one it has seen. The same idea protects training checkpoints and model publication: a writer from a superseded job must not overwrite the output of its replacement.

**Clocks.** Physical clocks on different machines drift and are synchronized only approximately, so timestamps from different machines cannot order events reliably. **Logical clocks** (Lamport timestamps) order causally related events; **vector clocks** detect concurrency. Spanner's TrueTime exposes clock uncertainty as an interval and waits out the uncertainty to provide external consistency. For machine-learning pipelines, the lesson is that event-time joins (Chapter 72) must tolerate clock skew between producers, and that "latest timestamp wins" can silently drop correct data.

### Clocks, causality and commit wait

Lamport (1978) defined the **happened-before** relation: $a\to b$ if $a$ precedes $b$ in the same process, or $a$ sends a message that $b$ receives, or by transitivity. **Lamport clocks** (a counter incremented at each event and set to one more than the maximum of its own and the received value on each message) guarantee $a\to b\Rightarrow L(a)< L(b)$, but not the converse, so they order events consistently with causality without detecting concurrency. **Vector clocks** keep one counter per process and merge by element-wise maximum; they satisfy $a\to b\iff V(a)< V(b)$ (element-wise $\le$ with at least one strict inequality), so two events are concurrent exactly when their vectors are incomparable. This is what lets Dynamo-style stores keep both of two concurrent writes as siblings instead of silently dropping one, at the cost of vectors that grow with the number of writers. **Hybrid logical clocks** (Kulkarni et al., 2014) attach to each event a pair of a physical-time component and a small logical counter, preserve $a\to b\Rightarrow\mathrm{HLC}(a)< \mathrm{HLC}(b)$, and stay within the clock-synchronization error of physical time, so their timestamps are both causal and meaningful as wall-clock times; several distributed databases use them for snapshot reads.

**Last-writer-wins loses data under skew.** If each write carries its node's physical timestamp and a replica keeps the write with the larger timestamp, a node whose clock is behind loses writes that happened later in real time. Suppose nodes A and B write a key at Poisson rate $\lambda$ each and B's clock lags by $\delta$. B's write at real time $t$ carries $t-\delta$ and is discarded if A wrote in $(t-\delta,t)$; A's writes are never discarded. The fraction of all writes lost is therefore

```math
\tfrac12\big(1-e^{-\lambda\delta}\big),
```

which the laboratory confirms at one write per second per node: 0.0050 lost at 10 ms of skew, 0.0476 at 100 ms and 0.3162 at one second, matching the formula. Nothing reports these losses. Feature pipelines that resolve updates by "latest timestamp wins" across producers inherit exactly this failure.

**Commit wait.** Spanner (Corbett et al., 2012) makes timestamps safe by exposing their uncertainty. Its TrueTime interface returns an interval $[\mathit{earliest},\mathit{latest}]$ guaranteed to contain true time, with half-width $\varepsilon$ of a few milliseconds. A transaction takes commit timestamp $s=\mathit{latest}$ at commit time, then waits until $\mathit{earliest}>s$ before making its writes visible. After the wait, true time exceeds $s$. Any transaction that starts after this one becomes visible therefore begins after true time $s$ and receives a timestamp of at least its own start's $\mathit{latest}$, which exceeds $s$. Timestamp order thus agrees with real-time order (external consistency, Spanner's term for linearizability of transactions), and the price is a wait of about $2\varepsilon$ per read-write transaction. Investment in clock synchronization buys directly lower write latency.

```python
# Last-writer-wins with clock skew. Nodes A and B write the same key at Poisson times (rate lam each,
# per second); B's clock runs delta seconds behind. A write is silently discarded when the stored
# timestamp is already larger than its own.
lw_rng = np.random.default_rng(7004)
lam = 1.0
for delta in [0.001, 0.01, 0.1, 1.0]:
    n = 200_000
    tA = np.cumsum(lw_rng.exponential(1 / lam, n)); tB = np.cumsum(lw_rng.exponential(1 / lam, n))
    times = np.concatenate([tA, tB]); stamps = np.concatenate([tA, tB - delta])
    order = np.argsort(times); stamps = stamps[order]
    lost = stamps < np.maximum.accumulate(np.concatenate([[-np.inf], stamps[:-1]]))
    theory = 0.5 * (1 - np.exp(-lam * delta))
    print(f"skew {delta*1000:6.0f} ms: lost writes {lost.mean():.4f} (theory {theory:.4f})")
```

## Transactions across services

Within one database, transactions give atomicity and isolation (Chapter 65 discusses isolation levels and their anomalies). Across services or databases, there are three standard approaches. **Two-phase commit** (2PC) has a coordinator ask all participants to prepare, then to commit if all prepared; it is atomic but blocks if the coordinator fails after prepare, and it couples the availability of all participants. **Sagas** split a business transaction into local transactions, each with a compensating action (cancel the reservation, refund the payment) run if a later step fails; they are available and loosely coupled but give up isolation, so intermediate states are visible. The **transactional outbox** solves the common problem of updating a database and publishing an event atomically: the service writes the event into an outbox table in the same local transaction as the data change, and a separate process reads the outbox and publishes to the log, retrying until acknowledged. Consumers must then tolerate duplicates.

## Logs, queues, and delivery semantics

Asynchronous communication decouples producers from consumers in time and rate. Two abstractions are common.

A **message queue** (RabbitMQ, Amazon SQS) delivers each message to one consumer, which acknowledges it; unacknowledged messages are redelivered after a timeout. Queues suit task distribution: work items for a pool of workers.

A **partitioned log** (Apache Kafka, Pulsar, Kinesis) is an append-only, durable, replicated sequence of records, split into partitions. Producers append; consumers read sequentially and track their position (the **offset**) themselves; records are retained for a configured time or size regardless of consumption, so many independent consumers can read the same data, and a consumer can replay history by resetting its offset. Order is guaranteed within a partition, not across partitions, so records that must be processed in order (all events of one user) are given the same partition key. A **consumer group** divides partitions among its members, which caps a group's parallelism at the number of partitions. **Log compaction** retains only the latest record per key, turning a log into a durable changelog of a table.

Logs are the backbone of machine-learning data flows: impressions, clicks, transactions and model predictions are written to logs; stream processors compute features from them; batch jobs land them in the lake for training; and the same log can be replayed to rebuild state after a bug.

**Delivery semantics** describe what happens under failures. **At-most-once**: messages may be lost, never duplicated (acknowledge before processing). **At-least-once**: messages are never lost but may be processed more than once (acknowledge after processing; a crash between processing and acknowledgement causes redelivery). **Exactly-once** processing is achievable only within a closed system that commits the consumer's offset and its output atomically, as Kafka transactions and Flink's checkpointing do; across external side effects, the practical goal is **effectively-once**: at-least-once delivery plus idempotent processing, for example writes keyed by a unique event identifier so that duplicates overwrite rather than add. A training-data pipeline that counts events must therefore deduplicate by event identifier, or its labels and features will be inflated by retries. Messages that repeatedly fail go to a **dead-letter queue** for inspection, so one malformed record does not block a partition forever.

### Exactly-once, precisely

"Exactly-once" is a claim about **effects**, not deliveries: each input record changes the output state exactly once, despite crashes and retries. Messages themselves are delivered at least once whenever losses are retried. Three constructions turn at-least-once delivery into exactly-once effects, and each rests on one invariant.

**Idempotent effects.** If applying a record twice leaves the state as applying it once (an upsert keyed by the record's identifier, a set insertion, a maximum), duplicates are harmless. When the effect is not naturally idempotent (adding an amount), it is made so by storing the identifiers of applied records **in the same atomic transaction as the effect**: insert the identifier into a deduplication table and add the amount, or do neither. The table must be retained at least as long as a duplicate can arrive.

**Atomic offset and state.** If the consumer stores its input position in the same transaction as its output, then after a crash it restarts from exactly the position that matches the state, and replaying from there reproduces the lost suffix once. Kafka's transactions write output records and the consumer's offsets atomically; its **idempotent producer** attaches a producer identifier and a per-partition sequence number to each record so that the broker discards a retried duplicate append. Flink achieves the same for operator state with **consistent snapshots**: barriers injected into the sources flow through the dataflow, each operator snapshots its state when barriers from all inputs have arrived, and the snapshot together with the source offsets is a consistent cut in the sense of Chandy and Lamport (1985); recovery restores the cut and replays.

**Where it ends.** Both constructions stop at the boundary of the transactional system. An external side effect (charging a card, sending a notification, calling a model API that bills per call) cannot be rolled back with the consumer's transaction, so it needs an idempotency key honoured by the receiver, or a two-phase commit with a sink that supports it. The ordering of commit and effect decides what fails without these: committing the offset first loses records on a crash (at-most-once); applying first duplicates them (at-least-once).

The laboratory consumes 100,000 events, each adding 1 to a total, with a crash probability of $10^{-3}$ at each step. Committing before applying ends 95 to 127 events short in five runs; applying before committing ends 82 to 119 events over; deduplication by identifier stored with the total, and storing the offset with the total, both end exact in all five runs. A training pipeline that counts labels or purchases from a stream has exactly these failure modes, which is why a 3% disagreement with the finance system (Q3 below) is a delivery-semantics bug before it is anything else.

```python
# Exactly-once effects from at-least-once delivery. A consumer reads a partitioned log of 100,000 purchase
# events (each worth 1) and adds them to a running total in a database. It crashes with probability 1e-3
# after each step; on restart it resumes from the last committed offset.
ex_rng = np.random.default_rng(7005)
def ex_consume(design, n=100_000, p_crash=1e-3):
    total, committed, applied_ids = 0, 0, set()
    db_offset = 0                                     # offset stored in the database (design 'atomic')
    pos = committed
    while pos < n:
        crash = ex_rng.random(3) < p_crash            # crash points: after read, after apply, after commit
        if design == 'commit-then-apply':             # at-most-once
            committed = pos + 1
            if crash[0]: pos = committed; continue    # event lost
            total += 1
        elif design == 'apply-then-commit':           # at-least-once
            total += 1
            if crash[1]: pos = committed; continue    # event will be applied again
            committed = pos + 1
        elif design == 'idempotent':                  # dedup table in the same database as the total
            if pos not in applied_ids:                # (insert id and add amount in one transaction)
                applied_ids.add(pos); total += 1
            if crash[1]: pos = committed; continue
            committed = pos + 1
        elif design == 'atomic':                      # offset stored with the total, one transaction
            total += 1; db_offset = pos + 1
            if crash[1]: pos = db_offset; continue    # restart reads the offset from the database
        pos += 1
    return total - n
for design in ['commit-then-apply', 'apply-then-commit', 'idempotent', 'atomic']:
    errs = [ex_consume(design) for _ in range(5)]
    print(f"{design:18s}: error in the final total over 5 runs {errs}")
```

**Backpressure.** If consumers are slower than producers, an unbounded queue grows until memory or disk is exhausted, and the latency of every message grows with it. Bounded buffers that block or reject producers, consumer autoscaling based on lag (the gap between the latest offset and the consumer's offset), and load shedding of low-priority data are the remedies. Lag is the single most useful metric of a streaming pipeline.

### Practice with a lost acknowledgement

An evaluation service processes a result identified by $(\text{run ID},\text{example ID})$. A worker commits the result, but the acknowledgement is lost and the queue delivers it again. The aggregate number of completed examples must increase once. Later, the team needs to build a new read model while the old one is serving.

Use the result key as a unique constraint. In the same database transaction, insert the result if the key is absent and increment the aggregate only when that insert succeeds. If the worker crashes before commit, neither write takes effect and replay performs both. If it crashes after commit but before the acknowledgement, replay finds the key and changes neither. This assumes a given key represents the same logical evaluation. If re-evaluation is intended, give it a new run or version. If the effects span two services with no common transaction, write an outbox record alongside the result and make the downstream consumer idempotent on its event ID.

To migrate the read model, let both versions consume the same durable stream of committed result events. Backfill the new view from a known log position and then catch up from that point. Compare counts and representative keyed results at the same offsets before changing traffic. If an event has a different result under the new schema, record the expected difference and test it separately from duplicate or missing events. A rollout that writes to two independent stores without a shared recovery record can leave them permanently out of sync after a partial failure.

## Stream and batch processing

**Batch processing** computes over a bounded dataset. The MapReduce model, generalized by Spark, Beam and similar engines, expresses a computation as transformations of partitioned datasets with **shuffles** that regroup records by key between stages. Shuffles dominate cost, since they move data across the network, and **skew** dominates tail time: if one key has a large fraction of the records (a bot user, a null key, a popular item), the task that processes it runs far longer than the others. Remedies are salting the key (splitting it into sub-keys aggregated in a second stage), broadcasting the smaller side of a join instead of shuffling both, and filtering anomalous keys. Batch pipelines are orchestrated as directed acyclic graphs of tasks by workflow systems (Airflow, Dagster, Argo), with dependencies, retries, backfills and data-availability sensors.

**Stream processing** (Flink, Kafka Streams, Spark Structured Streaming, Dataflow) computes continuously over unbounded data. Its central concepts are about time. **Event time** is when an event happened; **processing time** is when the system sees it. Events arrive late and out of order (mobile clients reconnect, partitions lag). **Windows** group events by event time: tumbling (fixed, non-overlapping), sliding (fixed length, overlapping), and session windows (separated by inactivity). A **watermark** is the processor's assertion that no events with earlier event time are expected; when the watermark passes the end of a window, the window's result is emitted. Data arriving after the watermark is **late**: it can be dropped, used to update and re-emit the result, or routed to a side output. The watermark trades latency against completeness: a conservative watermark waits longer and drops less. **Stateful** operators (counters per user, joins between streams) keep state in a local store that is checkpointed consistently with input offsets, so that after a failure the job restores state and resumes from the corresponding offsets, which gives exactly-once state updates.

Two architectural patterns combine the two. The **lambda architecture** runs a batch path (complete, correct, slow) and a streaming path (fast, approximate) and merges them at query time. The **kappa architecture** uses only the streaming path, reprocessing history by replaying the log when logic changes. For machine-learning features, a common hybrid computes long-window aggregates in batch, short-window aggregates in streaming, and combines them, while ensuring that the definitions used for training reproduce what serving saw (Chapter 73).

## Caching

A cache stores the results of expensive operations closer to their consumers. Its value is captured by the expected latency

```math
\mathbb E[T] = h\thinspace T_{\text{hit}} + (1-h)\thinspace T_{\text{miss}},
```

where $h$ is the hit rate. With a 1 ms cache and a 50 ms backend, a hit rate of 90% gives 5.9 ms on average and cuts backend load tenfold. The hit rate depends on the popularity distribution. Under a Zipf distribution with exponent $s$ over $N$ items, caching the $C$ most popular items gives hit rate $H_{C,s}/H_{N,s}$, where $H_{n,s}=\sum_{i=1}^n i^{-s}$; for $s$ near 1, $H_{n,1}\approx\ln n+0.577$, so caching 1% of a million items captures about two-thirds of requests. Heavy tails make caches effective for popular content and useless for the long tail.

**Patterns.** In **cache-aside** (lazy loading), the application reads the cache, and on a miss reads the database and fills the cache. In **write-through**, writes go to the cache and the database together, keeping the cache fresh at the cost of write latency. In **write-back**, writes go to the cache and are flushed later, which is fast and risks loss. **Invalidation** is the hard part: entries can expire after a time-to-live (TTL), which bounds staleness; be deleted when the source changes, which requires the writer to know about the cache or a change stream to drive invalidation; or be versioned, with the version included in the key so that a new version naturally misses. **Eviction** policies choose what to drop when full: least recently used (LRU) adapts to recency, least frequently used (LFU) to stable popularity, and modern variants (TinyLFU, ARC) combine them.

**Failure modes.** A **cache stampede** (thundering herd) occurs when a popular entry expires and many requests miss simultaneously and overload the backend; remedies are request coalescing (one request recomputes while others wait for it), probabilistic early expiration, and jittered TTLs so that entries do not expire together. A **cold cache** after a deployment or failure sends full load to the backend; warm caches gradually or pre-populate them. **Hot keys** overload the cache node that holds them; replicate them or keep a small local cache in each application process.

**Caches in machine-learning systems** appear everywhere: feature caches in front of the feature store; embedding caches for popular items; result caches for popular queries and for repeated model calls (an LLM response cache keyed on the exact prompt, or a semantic cache keyed on a near-duplicate prompt, which needs care because near-duplicates can require different answers); prefix caches that store the transformer key–value cache of shared prompt prefixes (Chapter 89); and caches of evaluation results keyed by checkpoint and dataset version (Chapter 95). Every cache whose content depends on a model must include the model version in its key, or a model update will serve stale results computed by the old model.

## Probabilistic data structures

When exact answers are too expensive, sketches give approximate answers with bounded error in small, mergeable memory. Three are worth knowing, and all appear in machine-learning feature pipelines.

A **Bloom filter** answers set membership with no false negatives and a tunable false-positive rate. It is an array of $m$ bits and $k$ hash functions; inserting an element sets the $k$ bits it hashes to, and a query reports "present" if all $k$ bits are set. After inserting $n$ elements, a given bit is still zero with probability $(1-1/m)^{kn}\approx e^{-kn/m}$, so the false-positive probability is approximately

```math
\varepsilon \approx \left(1-e^{-kn/m}\right)^k.
```

It is minimized at $k=(m/n)\ln2$, where $\varepsilon\approx(1/2)^k\approx0.6185^{m/n}$. A 1% false-positive rate needs about 9.6 bits per element and 7 hash functions, regardless of the size of the elements. Bloom filters let LSM trees skip files, let crawlers skip seen URLs, and let recommenders filter items a user has already seen without storing full histories in the serving path.

A **Count-Min sketch** estimates frequencies in a stream. It is a $d\times w$ array of counters with one hash function per row; an item increments one counter per row, and its estimated count is the minimum over its $d$ counters. Collisions only add, so the estimate never underestimates, and with $w=\lceil e/\epsilon\rceil$ and $d=\lceil\ln(1/\delta)\rceil$ the overestimate is at most $\epsilon N$ (where $N$ is the total count) with probability at least $1-\delta$. It finds heavy hitters (hot keys, trending queries, attacking IP addresses) in fixed memory, and sketches from different machines merge by adding counters.

**HyperLogLog** estimates the number of distinct elements. It hashes each element, uses the first bits to choose one of $m$ registers, and stores in that register the maximum number of leading zeros seen in the rest of the hash; the count of distinct elements is estimated from a harmonic mean of $2^{\text{register}}$. Its relative standard error is about $1.04/\sqrt m$, so 16,384 registers (about 12 KB) give 0.8% error for billions of distinct elements. It counts unique users, distinct devices per account (a fraud feature), and distinct items per user, and sketches merge by taking register-wise maxima.

These structures make windowed distinct counts and heavy-hitter features feasible in stream processors, at the cost of approximation that the model must tolerate. Because their errors depend on the stream size, the same feature computed over different volumes (training on a sample, serving on everything) can differ systematically, a subtle source of training–serving skew.

## Reliability patterns

Failures in a distributed system are partial: some calls fail, some are slow, some succeed without the caller knowing. A small set of patterns keeps a fleet stable.

**Timeouts.** Every remote call needs a deadline, and deadlines should propagate: if a request has 50 ms left, a downstream call should not wait 200 ms. Without timeouts, slow dependencies exhaust threads and connections, and slowness spreads upstream.

**Retries with backoff and jitter.** Transient failures are retried, but retries add load exactly when a dependency is struggling. Exponential backoff spaces retries ($b,2b,4b,\dots$ up to a cap) and **jitter** randomizes them (for example, sleeping a uniform random time between zero and the backoff), so that clients that failed together do not retry together. Retries multiply across layers: if three layers each retry three times, a failing leaf receives up to 27 times the load. Retry budgets (retries at most 10% of requests) and retrying at only one layer prevent such storms. Only idempotent operations, or operations with idempotency keys, may be retried safely.

### Retry amplification and metastable failure

Retries turn a transient overload into a persistent one, and a short model shows why. Let fresh requests arrive at rate $\lambda$, let the server's capacity be $\mu>\lambda$, and let clients time out after $\tau$ and retry up to $r$ times. In the **healthy state** queueing delay is below $\tau$, almost every attempt succeeds, and the offered load is about $\lambda$. In the **failed state** a backlog makes every attempt wait longer than $\tau$, every attempt times out, and each fresh request generates $1+r$ attempts, so the offered load is $\lambda(1+r)$. Worse, a server that does not know the client has given up still processes the abandoned attempts, so its whole capacity goes to work nobody will use. If

```math
\lambda< \mu< \lambda(1+r),
```

both states are self-sustaining: the healthy one because load is below capacity, the failed one because load is above it. A surge that builds a backlog longer than $\tau$ moves the system from the first to the second, and it stays there after the surge ends. Bronson et al. (2021) named this pattern a **metastable failure**: a stable bad state, triggered by a transient, sustained by a feedback loop (retries, cache misses after a cold restart, garbage-collection pressure), and not resolved by removing the trigger. The fixes break the loop rather than the trigger. A **retry budget** caps the extra load at a fraction $b$ of fresh requests, and if $\lambda(1+b)< \mu$ the failed state is no longer self-sustaining, so the system recovers, although slowly while the backlog drains. **Deadline propagation** lets the server drop requests whose deadline has passed instead of working on them, so its capacity goes to requests that can still succeed. **Exponential backoff with jitter** spreads retries in time, and **load shedding**, **LIFO service under overload** or **admission control** keep queueing delay below $\tau$ for admitted requests.

The laboratory runs one server with capacity 1,000 requests per second and fresh traffic of 800 per second, with a ten-second surge to 1,500 per second; clients time out after 0.5 s. Without retries, the backlog drains in 23 s after the surge ends. With three immediate retries the system never recovers: 100 to 120 s after the surge, 3,206 attempts per second are offered and goodput is zero, although the fresh load is the same as before the surge. With a 10% retry budget it recovers after 63 s, and with three retries but expired work dropped by the server it recovers after 12 s. Recent work models these failures as continuous-time Markov chains whose escape probabilities predict recovery times (Alvaro et al., 2025) and traces them to destabilizing cycles of interaction among components that are each stable alone (Farahbakhsh et al., 2026); both are cited from their abstracts.

```python
import heapq
# Retries and metastable failure. One FIFO server (1,000 requests/s of capacity, exponential service)
# receives fresh requests at 800/s, with a 10-second surge to 1,500/s at t = 20 s. A client gives up after
# 0.5 s and retries immediately, up to r times; the server still processes abandoned requests unless it
# drops those whose deadline has passed. Goodput = requests answered within 0.5 s of their attempt.
ms_rng = np.random.default_rng(7008)
def ms_run(retries, drop_expired=False, budget=None, T=150.0, mu=1000.0, timeout=0.5):
    ev = []; t = 0.0
    while t < T:
        rate = 1500.0 if 20 <= t < 30 else 800.0
        t += ms_rng.exponential(1 / rate); heapq.heappush(ev, (t, 0))
    free = 0.0; good = np.zeros(int(T)); sent = np.zeros(int(T)); fresh = 0; retried = 0
    while ev:
        t, attempt = heapq.heappop(ev)
        if t >= T: continue
        sent[int(t)] += 1
        if attempt == 0: fresh += 1
        start = max(t, free)
        if drop_expired and start - t > timeout:      # deadline already passed: skip the work
            done = None
        else:
            free = start + ms_rng.exponential(1 / mu); done = free
        if done is not None and done - t <= timeout:
            good[int(t)] += 1
        elif attempt < retries and (budget is None or retried < budget * fresh):
            retried += 1; heapq.heappush(ev, (t + timeout, attempt + 1))
    ok = [s for s in range(30, int(T) - 5) if (good[s:s + 5] > 0.9 * 800).all()]
    recovery = f"{ok[0] - 30:3d} s" if ok else "never"
    return good[10:20].mean(), recovery, good[130:150].mean(), sent[130:150].mean()
for name, kw in [("no retries", dict(retries=0)), ("3 retries", dict(retries=3)),
                 ("3 retries, retry budget 10%", dict(retries=3, budget=0.1)),
                 ("3 retries, drop expired work", dict(retries=3, drop_expired=True))]:
    g0, rec, g1, s1 = ms_run(**kw)
    print(f"{name:30s}: goodput before the surge {g0:4.0f}/s; recovery after the surge ends {rec}; "
          f"at 100-120 s after it goodput {g1:4.0f}/s with {s1:5.0f}/s offered")
```

**Circuit breakers.** A client that sees a dependency failing stops calling it for a while (the circuit opens), fails fast or uses a fallback, and periodically lets a trial request through (half-open) to test recovery. This protects both the client's latency and the dependency's recovery.

**Bulkheads and isolation.** Separate resource pools (threads, connections, replicas) for different dependencies or tenants keep one failure from consuming everything. Multi-tenant ML platforms use the same idea to keep one team's runaway job from starving others (Chapter 99).

**Load shedding and admission control.** Under overload, rejecting some requests early (by priority, or the newest first) keeps latency acceptable for the rest; a system that accepts everything serves everyone slowly and eventually no one.

**Health checks and graceful shutdown.** Load balancers route only to replicas that pass health checks; a replica being drained stops receiving new requests and finishes in-flight ones. Health checks should test readiness to serve (model loaded, caches warm), not merely that the process is running.

**Observability.** **Metrics** (counters and histograms aggregated over time) show rates, errors and latency distributions; **logs** record discrete events with context; **distributed traces** follow one request across services with a shared trace identifier, showing where its time went. For machine-learning services, observability adds model-specific signals: input-feature distributions, prediction distributions, fallback rates, and the versions of model and data that served each request (Chapter 77).

## Deployment, regions, and disaster recovery

Services run as containers scheduled by an orchestrator such as Kubernetes, which places replicas on machines, restarts failed ones, and scales replica counts with load (horizontal autoscaling on CPU, queue length, or custom metrics such as latency or GPU utilization). Accelerator workloads add constraints: GPUs are scarce and expensive, models take minutes to load, so autoscaling must anticipate demand rather than react to it, and scheduling must respect interconnect topology (Chapter 98).

Large services run in several **regions**. **Active–passive** keeps a standby region ready to take over, simple but wasteful and slow to fail over. **Active–active** serves from all regions, routing users to the nearest healthy one; it requires each region to have capacity for the load of a failed peer and requires a decision about data that must be consistent across regions. Disaster recovery is specified by two numbers: the **recovery point objective** (RPO), how much recently written data may be lost, and the **recovery time objective** (RTO), how long until service resumes. Asynchronous cross-region replication gives an RPO of seconds to minutes; synchronous replication gives zero RPO at the cost of cross-region write latency. Model artifacts and indexes must also be available in every serving region, which for large models means planning the transfer of hundreds of gigabytes per release.

### Durability of replication and erasure coding

"Eleven nines of durability" is the output of a model, and the model is short. A data group stored as $N$ fragments survives the loss of up to $m$ of them: three replicas have $N=3,m=2$; a Reed–Solomon code with $k$ data and $m$ parity fragments has $N=k+m$. Let each surviving fragment's device fail at rate $\lambda$ and let the system rebuild one lost fragment at a time at rate $\mu$. The number of lost fragments is then a birth–death chain on $\lbrace0,\dots,m\rbrace$ with an absorbing state $m+1$ (data loss): from state $i$ it moves up at rate $(N-i)\lambda$ and down at rate $\mu$. The mean time to data loss (MTTDL) solves the linear equations $Qt=-\mathbf 1$ over the transient states, and when repair is much faster than failure the chain almost always returns to zero, giving

```math
\mathrm{MTTDL}\approx\frac{\mu^m}{\lambda^{m+1}\prod_{i=0}^{m}(N-i)} .
```

The exponent is the point: each additional tolerated failure multiplies durability by about $\mu/(N\lambda)$, the ratio of the failure interval to the repair time. Fast repair (many sources rebuilding a fragment in parallel) and tolerance of one more failure are the levers; more replicas cost space linearly for that gain, while erasure codes buy it at a fraction of the space. With disks that fail every four years and 12 hours to rebuild a fragment, the laboratory finds an MTTDL of $5.69\times10^6$ years for three replicas, $3.31\times10^7$ years for RS(6,3) at half the storage, and $1.22\times10^9$ years for RS(10,4) at 1.4 times the data, each within 1% of the approximation. A system with $10^6$ such groups has a 16% chance of losing at least one in a year with three replicas, 3.0% with RS(6,3) and 0.08% with RS(10,4). Fleets report durability per object per year in this sense, and the model's independence assumption is again the weak point: correlated failures (a rack, a firmware bug, a power event) dominate real data loss, which is why fragments are spread across failure domains.

```python
# Durability as an absorbing Markov chain. A data group of N fragments survives while at most m are lost;
# each surviving fragment fails at rate lam, and one lost fragment is rebuilt at a time at rate mu.
# Expected time to data loss (MTTDL) solves (Q t = -1) on the transient states.
def du_mttdl(N, m, lam, mu):
    Q = np.zeros((m + 1, m + 1))                      # states: 0..m fragments lost
    for i in range(m + 1):
        fail = (N - i) * lam
        Q[i, i] -= fail
        if i + 1 <= m: Q[i, i + 1] += fail           # to state m+1 (loss) otherwise
        if i > 0: Q[i, i - 1] += mu; Q[i, i] -= mu
    return np.linalg.solve(Q, -np.ones(m + 1))[0]
lam = 1 / (4 * 365 * 24.0)                          # a disk fails every four years on average (per hour)
mu = 1 / 12.0                                       # twelve hours to re-replicate one fragment
for name, N, m, overhead in [("3 replicas", 3, 2, 3.0), ("RS(6,3)", 9, 3, 1.5), ("RS(10,4)", 14, 4, 1.4)]:
    t = du_mttdl(N, m, lam, mu)
    approx = mu ** m / (np.prod([N - i for i in range(m + 1)]) * lam ** (m + 1))
    print(f"{name:10s}: storage overhead {overhead:.1f}x, MTTDL {t / 8766:.3g} years (approximation {approx / 8766:.3g}); "
          f"P(loss in a year) for 1e6 groups {1 - np.exp(-1e6 * 8766 / t):.2e}")
```

## What this means for machine-learning designs

The components combine into a few recurring patterns. Events flow into a partitioned log, keyed by entity so that per-entity order is preserved. A stream processor computes fresh features into a key–value store for serving and writes the same events to the lake for training. Batch jobs build datasets from columnar tables with time travel so that training sets are reproducible. Models and indexes are stored in object storage and published by updating a pointer in a strongly consistent configuration store. Online services are stateless replicas behind load balancers, reading state from caches and partitioned stores with timeouts and fallbacks, and every external effect is idempotent. Choosing consistency per data item, sizing partitions for hot keys, deduplicating at-least-once streams, and keeping caches versioned with the models that fill them are the details that distinguish a design that works from one that merely has the right boxes.

### Research on consistency and failure

Three lines of recent work are useful in research-engineering interviews. On consistency, probabilistically bounded staleness (Bailis et al., 2012) turned "eventually consistent" into measurable staleness, and invariant confluence (Bailis et al., 2014) gave a precise criterion for which application invariants need coordination. On consensus, Howard and Mortier (2020) showed that Paxos and Raft differ mainly in leader election, and production systems now combine consensus with leases, flexible quorums and hybrid logical clocks. On failure, metastable failures have moved from operational folklore (Bronson et al., 2021; Huang et al., 2022, who collected cases from many organizations) to analytical models: a queueing model for replicated storage (Habibi et al., 2023), a Markov-chain formalization whose spectrum predicts recovery times (Alvaro et al., 2025), and a causal account in terms of destabilizing interaction cycles (Farahbakhsh et al., 2026). The 2023–2026 papers are cited from their abstracts; Bronson et al., Huang et al. and the 2014 invariant-confluence paper.

## Implementation laboratory

The laboratory measures the load balance of consistent hashing with and without virtual nodes, checks the Bloom filter and Count-Min formulas, and simulates quorum reads.

```python
import numpy as np, hashlib, bisect
rng = np.random.default_rng(2)

def h(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), 'big')

# 1. Consistent hashing: load imbalance and keys moved when a server is added.
def ring(servers, vnodes):
    points = sorted((h(f"{s}#{v}"), s) for s in servers for v in range(vnodes))
    return [p for p, _ in points], [s for _, s in points]

def owner(r, key_hash):
    pts, owners = r
    i = bisect.bisect(pts, key_hash) % len(pts)
    return owners[i]

keys = [h(f"key{i}") for i in range(200_000)]
servers = [f"s{i}" for i in range(20)]
for v in [1, 10, 100, 500]:
    r = ring(servers, v)
    counts = np.bincount([int(owner(r, k)[1:]) for k in keys], minlength=20)
    r2 = ring(servers + ["s20"], v)
    moved = np.mean([owner(r, k) != owner(r2, k) for k in keys[:50_000]])
    print(f"vnodes={v:4d}: max/mean load {counts.max()/counts.mean():.2f}, "
          f"cv {counts.std()/counts.mean():.3f}, keys moved on adding a server {moved:.3f}")
# Modulo hashing for comparison: fraction of keys that move from 20 to 21 servers.
print("modulo hashing, keys moved 20->21:", np.mean([k % 20 != k % 21 for k in keys]))
```

```python
# 2. Bloom filter: measured false-positive rate against (1 - exp(-kn/m))^k.
class Bloom:
    def __init__(self, m, k):
        self.m, self.k, self.bits = m, k, np.zeros(m, dtype=bool)
    def _idx(self, x):
        a, b = h(x), h(x + "#salt") | 1        # double hashing: g_i = a + i*b
        return [(a + i * b) % self.m for i in range(self.k)]
    def add(self, x):
        self.bits[self._idx(x)] = True
    def __contains__(self, x):
        return bool(self.bits[self._idx(x)].all())

n = 20_000
for bits_per_item in [5, 10]:
    m = n * bits_per_item; k = max(1, round(bits_per_item * np.log(2)))
    bf = Bloom(m, k)
    for i in range(n): bf.add(f"in{i}")
    assert all(f"in{i}" in bf for i in range(0, n, 97))       # no false negatives
    fp = np.mean([f"out{i}" in bf for i in range(50_000)])
    theory = (1 - np.exp(-k * n / m)) ** k
    print(f"{bits_per_item} bits/item, k={k}: false positives {fp:.4f}, theory {theory:.4f}")
    assert abs(fp - theory) < 0.25 * theory + 0.002

# 3. Count-Min sketch on a Zipf stream: estimates never undercount, error within eps*N.
stream = rng.zipf(1.3, 300_000) % 50_000
eps, delta = 0.002, 0.01
w, d = int(np.ceil(np.e / eps)), int(np.ceil(np.log(1 / delta)))
table = np.zeros((d, w), dtype=np.int64)
salts = rng.integers(1, 2**61 - 1, size=(d, 2))
def cols(x):
    return [((a * int(x) + b) % (2**61 - 1)) % w for a, b in salts]
for x in stream:
    for row, c in enumerate(cols(x)): table[row, c] += 1
true = np.bincount(stream, minlength=50_000)
items = np.argsort(-true)[:200].tolist() + rng.integers(0, 50_000, 300).tolist()
err = np.array([min(table[r, c] for r, c in enumerate(cols(x))) - true[x] for x in items])
print(f"Count-Min {d}x{w}: min error {err.min()}, max error {err.max()}, bound eps*N = {eps*len(stream):.0f}")
assert err.min() >= 0 and np.mean(err <= eps * len(stream)) >= 1 - delta - 0.01
```

```python
# 4. Quorum reads: probability that a read misses the latest write when replicas apply
# writes with random delays, for different (n, w, r).
def stale_read_probability(n, w, r, trials=50_000, read_delay=1.0):
    # each replica receives the write after an exponential delay (mean 1); the write is
    # acknowledged when w replicas have it; a read starts read_delay after the acknowledgement
    # and queries r random replicas.
    delays = rng.exponential(1.0, (trials, n))
    ack = np.sort(delays, axis=1)[:, w - 1]
    read_time = ack + read_delay * rng.random(trials)
    chosen = np.argsort(rng.random((trials, n)), axis=1)[:, :r]
    has = np.take_along_axis(delays, chosen, axis=1) <= read_time[:, None]
    return 1 - has.any(axis=1).mean()

for n, w, r in [(3, 1, 1), (3, 2, 1), (3, 2, 2), (3, 3, 1), (5, 3, 3)]:
    print(f"n={n} w={w} r={r} (r+w>n: {r + w > n}): stale-read probability {stale_read_probability(n, w, r):.4f}")
    if r + w > n:
        assert stale_read_probability(n, w, r) == 0.0
```

The consistent-hashing block shows the effect of virtual nodes: with one point per server, the most loaded of 20 servers carries about three times the mean; with 500 virtual nodes, within about 10%. Adding a 21st server moves about 1/21 of the keys, whereas modulo hashing moves about 95%. The Bloom filter's measured false-positive rates match the formula, and the Count-Min sketch never undercounts and stays within its bound. The quorum simulation shows stale reads whenever $r+w\le n$ and none when $r+w>n$, as the intersection argument predicts.

## Interview questions with model answers

**"How would you store online features for a ranking model?"** A partitioned key–value store keyed by entity (user, item), with sub-millisecond to few-millisecond reads, replicated across zones, eventually consistent, fed by a stream processor for fresh features and by batch jobs for long-window ones. Batch reads of many keys per request, cache hot items in process, and set timeouts with default values so a slow partition degrades rather than fails the request.

**"Explain consistent hashing and why virtual nodes are used."** Keys and servers hash onto a ring and keys go to the next server clockwise, so adding or removing a server moves only about $1/n$ of the keys. One point per server gives very uneven arcs; many virtual nodes per server average the arcs and balance load, spread a failed server's load over many successors, and allow weighting by capacity.

**"What does $R+W>N$ guarantee?"** That every read quorum intersects every write quorum, so a read contacts at least one replica that has the latest acknowledged write. It does not by itself give linearizability under concurrent writes, failures during writes, or sloppy quorums.

**"Your consumer processes Kafka messages and writes to a database. How do you avoid double counting?"** Delivery is at-least-once, so make the write idempotent: key it by a unique event identifier (upsert or conditional insert), or store the consumer's offsets in the same database transaction as its output. Monitor consumer lag and route repeatedly failing messages to a dead-letter queue.

**"When is eventual consistency acceptable in an ML system?"** For data whose staleness changes decisions negligibly: counters, embeddings, popularity, cached predictions. Not for authorization, budgets, inventory, deletion requests, idempotency records or release pointers, where a stale read causes a wrong irreversible action.

**"How do you prevent a cache stampede?"** Coalesce concurrent misses for the same key so one request recomputes, add jitter to TTLs, refresh popular entries before expiry, and serve slightly stale values while refreshing.

## Hard interview questions with worked answers

**Q1 (partitioning). "User events are written to a log partitioned by user ID and consumed by a feature job. One partition's lag grows without bound while others are fine. Diagnose and fix."** A single partition lagging indicates skew: one or a few keys on that partition produce far more events than average, typically a bot, a test account, a null or default user ID, or a very popular shared account. Because a partition is consumed by one member of the consumer group, adding consumers does not help. Confirm with a heavy-hitter sketch per partition. Fixes depend on the cause: filter bots and invalid IDs upstream; for legitimate hot keys, split the key by a salt for aggregations that are commutative and combine sub-aggregates downstream; or route known heavy keys to a dedicated path. If per-user ordering is required, salting breaks it, so ordering-sensitive processing for hot users must be serialized differently (for example, by sequence numbers and reordering buffers).

**Q2 (consistency). "An enterprise assistant retrieves documents from an index replicated across regions. A user's access to a document is revoked. How do you ensure the assistant stops showing it immediately?"** The index is eventually consistent and may lag by minutes, so it cannot be the authority on permissions. Check authorization at query time against a strongly consistent permission service (or a permission version that the index entries carry and that is compared with the current version), after retrieval and before content enters the model's context. Propagate revocations with priority over content updates, and invalidate caches whose entries include the revoked document. The design separates the eventually consistent search structure from the strongly consistent decision of who may see what (Chapter 88).

**Q3 (delivery semantics). "A training pipeline counts purchases per item from an at-least-once event stream and the counts are 3% higher than the finance system's. Explain and fix."** Duplicates from retries (producers resending after a lost acknowledgement, consumers reprocessing after a crash before committing offsets) inflate counts. Each event needs a unique identifier assigned at the source; the pipeline deduplicates within a window long enough to cover redelivery, or writes keyed by the identifier. Reconcile against the source of truth periodically, and treat the discrepancy as a data-quality metric with an alert, because inflated counts bias features and labels silently.

**Q4 (coordination). "Two instances of a model-publication job run concurrently after a failover, and an older checkpoint overwrites the newer one in production. Prevent this."** The old job believed it still held the lease. Use a lock service that issues fencing tokens; the publication target (a version pointer in a strongly consistent store) accepts a write only with a token greater than any previously seen, or with a compare-and-set on the expected current version. Publish immutable artifacts under unique paths and change only the pointer, so an overwrite cannot corrupt an artifact, and record which job and token published each version.

**Q5 (linearizability). "Our feature store uses three replicas with W=2 and R=2. A colleague says that makes reads strongly consistent. Is that right?"** Quorum intersection guarantees that a read contacts a replica holding the latest *acknowledged* write. It does not make the register linearizable. While a write is in flight, one reader can see the new value from the single replica that has it and return, and a later reader can contact the two replicas that do not and return the old value, a new-then-old history that no single-copy order explains. Concurrent writers and sloppy quorums during failures add further anomalies. Linearizability needs reads to write back the value they return to a majority before answering (ABD), plus timestamps that order concurrent writes, or a consensus-replicated log. For most features the anomaly is harmless and the latency of a second round trip is not worth paying; for permissions, budgets or release pointers it is not harmless, and those belong in a consensus-backed store.

**Q6 (metastability). "After a ten-minute database brownout, our ranking service stayed at zero goodput for an hour even though the database recovered. Explain and fix."** That is a metastable failure. During the brownout, requests queued past their client timeouts; clients retried, so the service received several attempts per user request, and the service and database kept processing attempts whose clients had already given up. Once the offered load including retries exceeds capacity, the backlog never drains, even with the original trigger gone. Break the loop: shed load or restart with empty queues to return to the healthy state now; then add retry budgets so retries cannot exceed a small fraction of fresh traffic, propagate deadlines so servers drop expired work, use backoff with jitter, retry at one layer only, and admit requests at the edge according to measured capacity. Test it by injecting a brownout in a staging environment and checking that goodput returns without manual intervention.

## Exercises

**Exercise 70.1.** Size a Bloom filter for one billion URLs with a 0.1% false-positive rate.

*Solution.* $\varepsilon=0.6185^{m/n}$ gives $m/n=\ln(0.001)/\ln(0.6185)\approx14.4$ bits per element, so $1.44\times10^{10}$ bits, about 1.8 GB, with $k=14.4\ln2\approx10$ hash functions.

**Exercise 70.2.** A cache in front of a 40 ms database has 0.5 ms latency. What hit rate gives an average latency of 5 ms? By how much does it reduce database load?

*Solution.* $h\times0.5+(1-h)\times40=5$ gives $h=35/39.5\approx0.886$. Database load falls to $`1-h\approx11.4\%`$ of requests, an 8.8-fold reduction.

**Exercise 70.3.** A Raft cluster must tolerate two simultaneous node failures. How many nodes are needed, and how many must acknowledge each committed entry?

*Solution.* $2f+1=5$ nodes; a majority of 3 must store each entry.

**Exercise 70.4.** Under a Zipf distribution with $s=1$ over $10^7$ items, estimate the hit rate of a cache holding the top $10^5$ items.

*Solution.* $H_{10^5}/H_{10^7}\approx(\ln10^5+0.577)/(\ln10^7+0.577)=12.09/16.69\approx0.72$.

**Exercise 70.5.** Three service layers each retry failed calls twice (three attempts in total). The leaf service starts failing every call. How many leaf calls does one user request generate?

*Solution.* $3^3=27$. Retrying at only the top layer, or using retry budgets, limits it to 3.

**Exercise 70.6.** Design the storage for a model registry. Which data needs strong consistency?

*Solution.* Artifacts (weights, tokenizers, configuration) go to object storage under immutable, content-addressed paths. Metadata (versions, lineage, evaluation results, approvals) goes to a relational database. The pointer that says which version is live in each environment and region must be strongly consistent and updated with compare-and-set, with an audit log, so that rollouts and rollbacks are atomic and never point to a partially uploaded artifact.

**Exercise 70.7.** A five-node Raft cluster is placed with three nodes in zone A and two in zone B. Which single zone failure stops the cluster, and how would you place it instead?

*Solution.* Losing zone A leaves two of five nodes, below the majority of three, so the cluster cannot elect a leader or commit. Losing zone B leaves three and the cluster continues. Spread the nodes 2–2–1 over three zones so that no zone holds a majority; then any single zone failure leaves at least three nodes.

**Exercise 70.8.** A write has just been acknowledged by one of five replicas, and the other four have yet to receive it. A read contacts two distinct replicas chosen uniformly at random. What is the probability it misses the new copy? How many replicas must it contact to guarantee an intersection with the acknowledging set?

*Solution.* There are $\binom52=10$ equally likely pairs and $\binom42=6$ pairs consisting entirely of older replicas, so the miss probability is $0.6$. With one acknowledged copy, only a read of all five replicas guarantees contact with that particular replica. More generally, if $w$ distinct replicas acknowledge a write, $r+w>n$ guarantees an intersection when both sets use the same fixed group of $n$ replicas. The read still needs a version-selection rule to return the newest value it observes. Contacting an acknowledged replica does not settle the semantics of concurrent or partially completed writes.

## Fundamentals and follow-up

### Replication and read consistency

**Fundamentals.** A value is written to a primary and asynchronously copied to a replica. A read immediately hits that replica. Which value can the read return?

**Follow-up.** Design a read-your-writes path on this system without routing every read to the primary.

### Worked solutions

**Fundamentals.** It can return the prior value while the write is still being copied. The primary's acknowledgement alone gives no timing guarantee for the replica.

**Follow-up.** Return the acknowledged write version to the client and carry its minimum acceptable version on dependent reads. Route to a replica that has applied that version, wait within a deadline, or use the primary when no eligible replica is ready. This suffices if replicas expose applied versions with a well-defined order for the object and acknowledged versions survive failover.

## Further reading

Martin Kleppmann, *Designing Data-Intensive Applications* (O'Reilly, 2017), is the standard book-length treatment of the topics of this chapter. Giuseppe DeCandia et al., "Dynamo: Amazon's highly available key-value store" (SOSP 2007), introduced the leaderless design with quorums, consistent hashing and vector clocks. Fay Chang et al., "Bigtable" (OSDI 2006), and James Corbett et al., "Spanner" (OSDI 2012), describe the wide-column and globally consistent designs. Diego Ongaro and John Ousterhout, "In search of an understandable consensus algorithm" (USENIX ATC 2014), presents Raft. Jay Kreps, "The log: what every software engineer should know about real-time data's unifying abstraction" (2013), and Tyler Akidau et al., "The dataflow model" (VLDB 2015), explain logs and event-time processing. Graham Cormode and S. Muthukrishnan, "An improved data stream summary: the count-min sketch and its applications" (2005), and Philippe Flajolet et al., "HyperLogLog" (2007), define the sketches. The MIT 6.5840 distributed systems course materials in Appendix E cover consensus and replication in depth. For the theory added in this edition: Maurice Herlihy and Jeannette Wing, "Linearizability" (TOPLAS 1990), and Jeannette Wing and Chun Gong, "Testing and verifying concurrent objects" (JPDC 1993); Hagit Attiya, Amotz Bar-Noy and Danny Dolev, "Sharing memory robustly in message-passing systems" (JACM 1995); Michael Fischer, Nancy Lynch and Michael Paterson, "Impossibility of distributed consensus with one faulty process" (JACM 1985); Leslie Lamport, "Time, clocks, and the ordering of events" (CACM 1978) and "Paxos made simple" (2001); Sandeep Kulkarni et al., hybrid logical clocks (2014); K. Mani Chandy and Leslie Lamport, distributed snapshots (TOCS 1985); Marc Shapiro et al., conflict-free replicated data types (2011); Peter Bailis et al., "Probabilistically bounded staleness" ([arXiv:1204.6082](https://arxiv.org/abs/1204.6082)) and "Coordination avoidance in database systems" (VLDB 2014); Heidi Howard and Richard Mortier, "Paxos vs Raft" ([arXiv:2004.05074](https://arxiv.org/abs/2004.05074)); John Lamping and Eric Veach, jump consistent hash ([arXiv:1406.2294](https://arxiv.org/abs/1406.2294)); Vahab Mirrokni, Mikkel Thorup and Morteza Zadimoghaddam, "Consistent hashing with bounded loads" ([arXiv:1608.01350](https://arxiv.org/abs/1608.01350)); Manos Athanassoulis et al., the RUM conjecture (EDBT 2016); Nathan Bronson et al., "Metastable failures in distributed systems" (HotOS 2021), and Lexiang Huang et al., "Metastable failures in the wild" (OSDI 2022); and the 2023–2026 models of metastability by Habibi et al. ([arXiv:2309.16181](https://arxiv.org/abs/2309.16181)), Alvaro et al. ([arXiv:2510.03551](https://arxiv.org/abs/2510.03551)) and Farahbakhsh et al. ([arXiv:2606.00942](https://arxiv.org/abs/2606.00942)).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D07: Distributed-systems foundations: MapReduce, Dynamo, Spanner, Raft](source:D07).
