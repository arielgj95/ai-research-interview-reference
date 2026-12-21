# Randomized, streaming, external-memory and concurrent algorithms, and the limits of computation

A log can be too large for memory even when its records are easy to sort. A stream may continue forever, so storing everything is not an option. And when several workers share a queue, the order in which they read and write can affect the result.

The examples start by identifying the limiting resource, such as memory, disk transfers or coordination. We will count that resource directly, then check what the proposed algorithm guarantees under the stated assumptions.

## Randomized algorithms: tools

Two analysis tools carry most proofs. **Linearity of expectation**: $\mathbb E[X+Y]=\mathbb E[X]+\mathbb E[Y]$ always, even for dependent variables. Writing a count as a sum of **indicator variables** $X=\sum_iX_i$ with $X_i\in\lbrace 0,1\rbrace$ gives $\mathbb E[X]=\sum_i\Pr(X_i=1)$ without computing the distribution of $X$. Examples: the expected number of fixed points of a random permutation is $n\cdot\frac1n=1$; the expected number of comparisons of randomized quicksort is $\sum_{i< j}\frac{2}{j-i+1}\approx2n\ln n$, because elements of ranks $i$ and $j$ are compared exactly when one of them is the first pivot chosen among ranks $i..j$.

**Tail bounds** say how likely a random quantity is to be far from its mean. **Markov**: for $X\ge0$, $\Pr(X\ge a)\le\mathbb E[X]/a$. **Chebyshev**: $\Pr(|X-\mu|\ge k\sigma)\le1/k^2$. **Chernoff–Hoeffding**: for a sum of $n$ independent variables in $[0,1]$ with mean $\mu$, $\Pr(|X-\mu|\ge\varepsilon n)\le2e^{-2\varepsilon^2n}$. The practical consequences: repeating a Monte Carlo algorithm $k$ times and taking the majority (or the median of estimates) drives the error probability down exponentially in $k$, and a sample of $O(\varepsilon^{-2}\log(1/\delta))$ items estimates a proportion within $\pm\varepsilon$ with probability $1-\delta$. The **median trick** used by sketches is exactly this: each independent estimate is good with probability at least $3/4$, so the median of $O(\log(1/\delta))$ of them is good with probability $1-\delta$.

**Las Vegas and Monte Carlo** (Chapter 108): randomized quicksort and treaps are always correct with random running time; Bloom filters and Miller–Rabin have bounded time and a small probability of a wrong answer. Knowing which kind an algorithm is matters for how it can be used: a Monte Carlo answer needs either repetition or a verification step.

## Shuffling and sampling

**Fisher–Yates shuffle.** For $i$ from $n-1$ down to 1, swap $a_i$ with $a_j$ for $j$ uniform in $0..i$. *Proof of uniformity.* By induction, after processing position $i$, the element at position $i$ is uniform among the elements not yet fixed, and the choices at different steps are independent, so each of the $n!$ outcomes has probability $\frac1n\cdot\frac1{n-1}\cdots\frac12=\frac1{n!}$. The common bug, choosing $j$ uniform in $0..n-1$ at every step, produces $n^n$ equally likely sequences of choices, and since $n^n$ is not divisible by $n!$ for $n\ge3$, the outcomes cannot all be equally likely; the laboratory measures the bias for $n=3$. Python's `random.shuffle` is Fisher–Yates.

**Reservoir sampling** draws $k$ items uniformly from a stream of unknown length in one pass with $O(k)$ memory (proved in Chapter 109): keep the first $k$; replace a uniformly chosen slot with item $t>k$ with probability $k/t$. **Weighted reservoir sampling** (Efraimidis–Spirakis) draws $k$ items without replacement with probabilities proportional to weights: give item $i$ the key $u_i^{1/w_i}$ with $u_i$ uniform on $(0,1)$, and keep the $k$ largest keys with a min-heap. The single-item case can be checked directly: $\Pr(u_1^{1/w_1}>u_2^{1/w_2})=w_1/(w_1+w_2)$.

**Random pick with weights** from a static list: build prefix sums of the weights and binary-search a uniform number in $[0,W)$: $O(n)$ preprocessing and $O(\log n)$ per draw. **The alias method** (Walker, Vose) gives $O(1)$ per draw after $O(n)$ preprocessing: scale the probabilities by $n$, and repeatedly pair a "small" entry (below 1) with a "large" one, filling the small entry's column up to 1 with probability mass from the large entry; each column then holds at most two outcomes, and a draw picks a column uniformly and one of its two outcomes with a biased coin.

**Rejection sampling.** To build `rand7()` from `rand5()`: two calls give a uniform number in $0..24$; accept it if it is below 21 and return its value modulo 7 plus one, otherwise retry. Each attempt succeeds with probability $21/25$, so the expected number of calls is $2\cdot25/21\approx2.38$. Reusing the rejected remainder (values 21 to 24 give a uniform number in $0..3$) reduces the expected number of calls further. The general principle: generate a uniform value over a range that contains a multiple of the target size, and reject the excess.

**Random point in a circle.** Choosing a uniform angle and a uniform radius concentrates points near the centre, because the area within radius $r$ grows like $r^2$. Correct methods: rejection from the bounding square (acceptance probability $\pi/4$) or radius $R\sqrt u$ with $u$ uniform, which makes the cumulative distribution of the radius $r^2/R^2$, matching the area.

**Shuffle with constraints and random sets.** "Insert, delete and get a random element in $O(1)$" combines an array (for uniform indexing) with a hash map from value to index; deletion swaps the element with the last one and pops (Chapter 111). Allowing duplicates stores a set of indices per value.

## Hashing with guarantees

A deterministic hash function can be defeated by adversarial keys that all collide. A **universal family** $\mathcal H$ of hash functions into $m$ buckets satisfies $\Pr_{h\in\mathcal H}(h(x)=h(y))\le1/m$ for every pair $x\ne y$; choosing $h$ at random from it makes the expected chain length in a hash table $O(1+n/m)$ for every input. The classic family is $h_{a,b}(x)=((ax+b)\bmod p)\bmod m$ for a prime $p$ larger than the keys and random $a\ne0$, $b$. Python randomizes string hashing per process (`PYTHONHASHSEED`) for this reason: to prevent attackers from crafting colliding keys that make a web server's dictionaries quadratic. **Consistent hashing** maps keys and servers to points on a circle and assigns each key to the next server clockwise; adding or removing a server moves only about $1/n$ of the keys, and virtual nodes (many points per server) balance the load. It is the basis of distributed caches and partitioned stores (Chapter 70).

## Streaming algorithms and sketches

A **streaming algorithm** reads its input once (or a few times) in order and uses memory much smaller than the input, usually polylogarithmic or $O(1/\varepsilon)$. Exact answers are often impossible in small memory (counting distinct elements exactly requires memory proportional to their number), so streaming algorithms return approximations with stated error and probability guarantees.

**Majority and heavy hitters.** The Boyer–Moore majority vote (Chapter 111) finds an element occurring more than $n/2$ times, if one exists, with one counter. The **Misra–Gries** summary generalizes it to $k-1$ counters: for each item, increment its counter if present; else, if a counter is free, start one; else decrement all counters and drop zeros. Every item occurring more than $n/k$ times survives, and each stored count underestimates the true count by at most $n/k$. *Why.* Each decrement step removes $k$ units of count at once (the $k-1$ stored counters and the arriving item), and the total count is $n$, so there are at most $n/k$ decrement steps, each reducing any particular item's count by at most one.

**Bloom filters** answer set membership with no false negatives and a tunable false-positive rate. A bit array of $m$ bits and $k$ hash functions; inserting an item sets its $k$ bits; a query reports "present" if all $k$ bits are set. After inserting $n$ items, a given bit is still 0 with probability $(1-1/m)^{kn}\approx e^{-kn/m}$, so the false-positive probability is about

```math
p\approx\left(1-e^{-kn/m}\right)^k,
```

minimized at $k=\frac mn\ln2$, where $p\approx0.6185^{m/n}$. About 9.6 bits per item give 1% false positives regardless of item size; each halving of the false-positive rate costs about 1.44 more bits per item. Bloom filters cannot delete (clearing a bit could remove other items); **counting Bloom filters** store small counters instead of bits, and **cuckoo filters** support deletion with similar space. They are used to avoid disk reads for absent keys in LSM-tree storage engines, in caches, and in web crawlers to skip already-seen URLs.

**Count-min sketch** estimates the frequency of any item. A $d\times w$ array of counters with $d$ independent hash functions; an arrival increments one counter in each row; a frequency query returns the minimum of the item's $d$ counters. Each counter overestimates the true count by the counts of colliding items, whose expected total is $n/w$ per row (pairwise-independent hashing); by Markov, a row's excess exceeds $2n/w$ with probability at most $1/2$, so the minimum over $d$ rows exceeds it with probability at most $2^{-d}$. With $w=\lceil e/\varepsilon\rceil$ and $d=\lceil\ln(1/\delta)\rceil$ the usual statement follows: the estimate is never below the truth and exceeds it by more than $\varepsilon n$ with probability at most $\delta$. Combined with a heap of current candidates, it finds heavy hitters in high-volume streams (trending queries, top talkers in network traffic).

**Counting distinct elements: HyperLogLog.** Hash each item to a uniform bit string. The position of the first 1 bit, $\rho$, satisfies $\Pr(\rho\ge r)=2^{-(r-1)}$, so observing a maximum $\rho$ of $R$ suggests about $2^R$ distinct items: a single register is a very noisy estimate. HyperLogLog splits items into $m$ buckets by the first bits of the hash, keeps the maximum $\rho$ of the rest in each bucket (5 or 6 bits per register), and combines the registers with a harmonic mean, $E=\alpha_mm^2\left(\sum_j2^{-M_j}\right)^{-1}$, with corrections for small and large ranges. Its relative standard error is about $1.04/\sqrt m$: with $m=2^{14}$ registers (about 12 KB), about 0.8%, for any number of distinct items up to billions. Registers of two sketches merge by taking element-wise maxima, so counts can be computed per shard and combined, which is why databases and analytics systems offer `approx_count_distinct`. **Linear counting** (the fraction of empty buckets in a bitmap, $`\hat n=-m\ln(\text{zeros}/m)`$) is the small-range correction.

**Sliding windows and decay.** Exact counts over the last $W$ items need $O(W)$ memory in general; approximate sliding-window counts use exponential histograms, and many systems instead use exponentially decayed counters (Chapter 73), which need one number per key.

## External memory

When data does not fit in memory, the cost that matters is the number of block transfers between disk (or object storage) and memory. In the **I/O model**, memory holds $M$ items, data moves in blocks of $B$ items, and computation in memory is free. Scanning $N$ items costs $N/B$ I/Os; sorting costs $\Theta\big(\frac NB\log_{M/B}\frac NB\big)$ I/Os, which is the lower bound for comparison-based sorting in this model.

**External merge sort** achieves it. Pass 0 reads memory-sized chunks, sorts each in memory, and writes $N/M$ sorted **runs**. Each merge pass merges up to $k=M/B-1$ runs at a time (one input buffer of $B$ items per run plus one output buffer), using a heap of the runs' current heads (Chapter 115), and reduces the number of runs by a factor of $k$. The number of merge passes is $\lceil\log_k(N/M)\rceil$, and each pass reads and writes everything once. *Example.* Sorting 1 TB with 10 GB of memory gives 100 runs; with 1 MB buffers, $k$ is about 10,000, so a single merge pass suffices: the whole sort reads and writes the data twice. In practice, the analysis says to maximize the merge fan-in, to use large sequential reads, and to overlap I/O with computation by double buffering.

**Patterns over big data.** "Find the most frequent query in a 100 GB log with 4 GB of memory": hash-partition the queries into 50 files by `hash(query) % 50` in one pass (all occurrences of a query land in the same file), count each file in memory with a dictionary, and keep the global top results in a heap; or, if approximate answers suffice, a count-min sketch with a heap in one pass. "Find duplicate files among millions": group by size, then by a hash of the first block, then by a full hash, and compare bytes only within the final groups. "Join two huge tables": sort-merge join (sort both by key, merge) or hash join (partition both by key hash so that matching keys land in the same partition, then join each partition in memory). These are the building blocks of MapReduce and of every dataframe engine; the system-design view is in Chapters 70 and 72.

**B-trees** keep sorted data on disk with nodes the size of a block, so a node holds about $B$ keys and the tree has height $\log_BN$: a billion keys with $B=1000$ need three or four block reads per lookup, and the top levels are usually cached. LSM trees (log-structured merge trees) trade read cost for write throughput by buffering writes in memory and merging sorted files in the background, with Bloom filters to skip files that cannot contain a key.

### Count the merge passes using actual input buffers

Suppose a file occupies 240 equally sized blocks. Memory holds six blocks and the output of each pass is written to disk. First read six blocks at a time, sort the records in memory, and write them back as one sorted run. This creates $240/6=40$ runs. A run is a sequence of blocks that is already sorted across its whole length.

During merging, reserve one block for output. The other five blocks hold the current block from each input run. With a five-way merge, 40 runs become 8 on the next pass, then 2, then 1. The initial sorting pass plus three merge passes makes four passes. Each pass reads and writes 240 blocks under these assumptions, for $4(240+240)=1920$ block transfers.

A sixth input run would need memory to retain its current block. The output buffer already uses that block. In a real system, leave additional space for the heap of current records and buffer metadata. If the caller can consume the final sorted stream immediately, the final output need not be written to disk, saving 240 transfers in this example.

```python
def merge_run_counts(total_blocks, memory_blocks):
    if memory_blocks < 3 or total_blocks < 0:
        raise ValueError("merging needs at least two input blocks and one output block")
    runs = [(total_blocks + memory_blocks - 1) // memory_blocks]
    fan_in = memory_blocks - 1
    while runs[-1] > 1:
        runs.append((runs[-1] + fan_in - 1) // fan_in)
    return runs

assert merge_run_counts(240, 6) == [40, 8, 2, 1]
assert merge_run_counts(241, 6) == [41, 9, 2, 1]
assert merge_run_counts(0, 6) == [0]
```

## Concurrency for coding interviews

A **thread** is an independent flow of execution sharing memory with other threads of the same process. Shared memory makes communication cheap and correctness hard: when two threads read and update shared data without coordination, their steps interleave unpredictably, and an update can be lost. The canonical example: two threads each execute `counter += 1` a million times; in CPython, `counter += 1` is several bytecode operations (load, add, store), and a thread switch between the load and the store makes one increment overwrite the other. Whether lost updates are observed in a given run depends on the interpreter's switch interval and timing, which is exactly why such bugs are dangerous: tests pass and production fails.

**Primitives.** A **lock** (mutex) ensures that at most one thread executes a critical section at a time: `with lock:` acquires it and releases it even if an exception is raised. A **condition variable** lets a thread wait, releasing the lock while waiting, until another thread signals that a condition might have changed; waits must be in a `while` loop that rechecks the condition, because wake-ups can be spurious or the condition can be falsified again before the waiter runs. A **semaphore** holds a count of permits: `acquire` blocks when the count is zero; it bounds concurrency (at most $k$ simultaneous downloads) and signals between threads. An **event** is a one-shot flag that threads can wait for. A **thread-safe queue** (`queue.Queue`) packages a lock and two conditions and is the preferred way to pass work between threads, because it avoids hand-written synchronization.

**Bounded blocking queue (producer–consumer).** A buffer of capacity $c$; `put` blocks while the buffer is full, `get` blocks while it is empty. With one lock and two conditions (`not_full`, `not_empty`): `put` waits on `not_full` while the buffer is full, appends, and notifies `not_empty`; `get` is symmetric. Using one condition for both would wake the wrong kind of waiter; using `if` instead of `while` breaks under spurious wake-ups or several consumers. This is the most frequently asked concurrency implementation, and the laboratory verifies that no item is lost or duplicated with several producers and consumers.

**Ordering problems.** "Print in order" (three threads must run `first`, `second`, `third` in that order regardless of scheduling) uses two events or semaphores initialized to zero: `second` waits for the event set by `first`, `third` for the event set by `second`. "Print FooBar alternately" uses two semaphores, one starting at 1 and one at 0, handed back and forth. "Building $\mathrm{H_2O}$" uses a barrier for groups of three and semaphores limiting hydrogen to two permits and oxygen to one per molecule. Each is a small exercise in expressing an ordering constraint as a waiting condition.

**Readers–writers.** Many readers may read concurrently, but a writer needs exclusive access. A lock plus a reader count (the first reader acquires the write lock, the last releases it) is simple but can starve writers if readers keep arriving; a writer-preferring version blocks new readers once a writer is waiting. The trade-off between throughput and fairness is the discussion the interviewer wants.

**Deadlock.** Four conditions are necessary for deadlock (Coffman): mutual exclusion, hold and wait, no preemption, and a **circular wait**. Breaking any one prevents it; the practical method is breaking circular wait by **acquiring locks in a global order**. In the **dining philosophers** problem, five philosophers each need the two forks beside them; if every philosopher picks up the left fork first, all can hold one fork and wait forever for the other. Numbering forks and always picking up the lower-numbered fork first makes a cycle of waiting impossible, because the philosopher between forks 4 and 0 picks fork 0 first, breaking the symmetry. Other remedies: a waiter (semaphore) admitting at most four philosophers, or `acquire(timeout=...)` with back-off. **Livelock** (threads keep reacting to each other without progress) and **starvation** (a thread never gets the resource) are the related failures.

**Thread-safe data structures.** An LRU cache used by many threads protects its dictionary and linked list with one lock around each operation, since `get` mutates the recency order; finer-grained locking (striping the key space over several locks, each guarding a shard) improves throughput for independent keys. A thread-safe counter can use a lock, or per-thread counters summed on read. **Compare-and-swap** (atomic "set to new if equal to expected") underlies lock-free structures in C++ and Java; Python does not expose it, and interviews in Python accept locks.

**Python's global interpreter lock.** In CPython, only one thread executes Python bytecode at a time; the lock is released during blocking I/O and in many C extensions (NumPy, compression, hashing of large buffers). Consequently, threads speed up I/O-bound work (downloads, database calls) but not CPU-bound pure-Python work, which needs **processes** (`multiprocessing`, `concurrent.futures.ProcessPoolExecutor`) and pays for serialization of arguments and results. The GIL does not make code thread-safe: operations that are several bytecodes, such as `counter += 1` or check-then-act sequences, can still interleave. Python 3.13 introduced an experimental free-threaded build without the GIL, which makes correct locking more important, not less.

**Asynchronous I/O.** `asyncio` runs many tasks on one thread with cooperative scheduling: a task runs until it awaits I/O, and the event loop switches to another ready task. There are no preemptive switches inside a synchronous block of code, so many races disappear, but blocking calls (a CPU-heavy loop, `time.sleep`, a synchronous HTTP library) freeze every task. Concurrency is bounded with `asyncio.Semaphore`, and results are gathered with `asyncio.gather` or task groups.

**The concurrent web crawler** is a common prompt (reported at Anthropic and OpenAI, Chapter 103): given a start URL and a function returning the links on a page, crawl all pages under the same host. A correct design keeps a set of seen URLs (checked and updated atomically with respect to scheduling, which in `asyncio` is automatic between awaits and in threads requires a lock), a work queue, and a bounded number of workers; termination is detected when the queue is empty and no worker is busy (with `queue.Queue`, by `task_done`/`join`). Follow-ups include politeness (per-host rate limits), retries with back-off, robots rules, deduplicating URLs by normalization, and distributing the crawl across machines (partition URLs by host hash; a shared "seen" store or a Bloom filter per partition).

## Complexity theory and hard problems

**P** is the class of decision problems solvable in polynomial time; **NP** the class whose "yes" answers have certificates checkable in polynomial time (a proposed tour can be checked against a length bound; a satisfying assignment can be checked against a formula). A problem is **NP-hard** if every NP problem reduces to it in polynomial time, and **NP-complete** if it is also in NP. No polynomial algorithm is known for any NP-complete problem, and finding one would prove P = NP, which most researchers believe false. The practical meaning in an interview: once a problem is shown NP-hard, an exact polynomial-time algorithm for all inputs should not be expected, and the conversation turns to input size, structure, approximation and heuristics.

**Reductions worth knowing.** A polynomial reduction from a known hard problem $A$ to a new problem $B$ shows $B$ is hard: it maps each instance of $A$ to an instance of $B$ with the same answer. Standard chains: SAT to 3-SAT (split long clauses with new variables); 3-SAT to independent set (a triangle per clause, edges between complementary literals; the formula is satisfiable if and only if there is an independent set of size equal to the number of clauses); independent set, vertex cover and clique are three views of one problem (a set $S$ is independent if and only if $V\setminus S$ is a vertex cover, if and only if $S$ is a clique in the complement graph); 3-SAT to subset sum, and subset sum to partition and to 0/1 knapsack; Hamiltonian cycle to the travelling-salesman decision problem. Many interview problems are disguised versions: "schedule exams so that no student has two at once with the fewest slots" is graph colouring; "choose the fewest servers covering all regions" is set cover; "split tasks between two machines to minimize the makespan" is partition.

**Pseudo-polynomial algorithms.** Subset sum and knapsack are NP-hard, but DP solves them in $O(nT)$ for target $T$ (Chapter 119). This is polynomial in the *numeric value* $T$, not in the input size (which is about $n\log T$ bits), so it is efficient exactly when numbers are small; such problems are called **weakly** NP-hard. Problems that stay hard even with small numbers (3-partition, bin packing in general, TSP) are **strongly** NP-hard.

**Exact exponential algorithms for small inputs.** Bitmask DP gives $O(2^nn^2)$ for TSP (Held–Karp) instead of $O(n!)$; **meet in the middle** solves subset sum in $O(2^{n/2}n)$ by enumerating the sums of each half and matching them with sorting or hashing (Chapter 118); branch and bound with a good bound prunes most of the search tree in practice. Graphs with small treewidth, parameters such as the solution size $k$ (vertex cover in $O(2^kn)$ by branching on an uncovered edge's endpoints: **fixed-parameter tractability**), and special structure (bipartite graphs, interval graphs, trees) often turn hard problems easy.

**Approximation algorithms** guarantee a solution within a factor of optimal. **Vertex cover**: take both endpoints of every edge of a maximal matching; the result is at most twice the optimum, because any cover contains at least one endpoint of each matching edge and the matching edges are disjoint. **Set cover**: the greedy choice of the set covering the most uncovered elements is within a factor $H_n\approx\ln n$ of optimal, and no polynomial algorithm does substantially better unless P = NP. **Metric TSP**: doubling a minimum spanning tree and shortcutting repeated vertices gives a tour at most twice the optimum (an optimal tour minus an edge is a spanning tree, so the MST weighs at most the optimum, and shortcuts do not increase length under the triangle inequality); Christofides' algorithm adds a minimum matching on odd-degree vertices for a factor $3/2$. **Knapsack** has a fully polynomial-time approximation scheme: round values to multiples of $\varepsilon v_{\max}/n$ and run the value-indexed DP. **List scheduling** of jobs on $m$ machines (each job to the least-loaded machine) is within a factor $2-1/m$, and sorting jobs by decreasing length first improves it to $4/3$.

**Heuristics** have no guarantee but work well on many inputs: local search (2-opt for TSP, swapping two edges whenever it shortens the tour), simulated annealing (accept worse moves with a probability that decreases over time to escape local optima), genetic algorithms, and, often best in practice, modelling the problem as an integer linear program or a SAT instance and calling a solver (OR-Tools, Gurobi, CP-SAT). In an interview, recognizing hardness, stating the input size where exact search remains feasible, proposing an approximation with its guarantee, and naming the solver option is a strong answer.

**Lower bounds.** Some limits hold for every algorithm in a model. Comparison sorting needs $\Omega(n\log n)$ comparisons (a decision tree with $n!$ leaves has depth at least $\log_2n!$, Chapter 108). Element distinctness has the same bound in the algebraic decision-tree model, which is why hashing (outside the comparison model) is the way to beat it. Finding the maximum needs $n-1$ comparisons (every non-maximum must lose a comparison); finding both minimum and maximum needs about $3n/2$ (compare in pairs). **Adversary arguments** prove such bounds by letting an adversary answer queries so as to keep as many inputs consistent as possible; they also explain interview puzzles such as finding the "celebrity" in $n-1$ queries.

## Proofs for hashing, sketches, concurrency and hardness

The sections above use universal hashing, sketches, locks and reductions with brief justifications. This section proves the guarantees an expert interviewer expects a candidate to derive: why the Carter–Wegman family is universal and how two levels of it give perfect hashing in linear space; the error bounds of count-min, the AMS second-moment sketch and the Morris counter, and why exact distinct counting needs linear memory; why Peterson's algorithm guarantees mutual exclusion, checked over every interleaving; and one NP-hardness reduction in full.

### Universal and perfect hashing

**The Carter–Wegman family is universal.** Let $p$ be a prime larger than every key and $h_{a,b}(x)=((ax+b)\bmod p)\bmod m$ with $a\in\lbrace1,\dots,p-1\rbrace$ and $b\in\lbrace0,\dots,p-1\rbrace$ chosen uniformly. For keys $x\ne y$, let $r=(ax+b)\bmod p$ and $s=(ay+b)\bmod p$. Then $r\ne s$, because $r-s\equiv a(x-y)$ and neither factor is divisible by $p$; and the map $(a,b)\mapsto(r,s)$ is a bijection from the $p(p-1)$ choices onto the pairs of distinct residues, because $a=(r-s)(x-y)^{-1}$ and $b=r-ax$ are determined. So $(r,s)$ is a uniformly random pair of distinct residues. For a fixed $r$, the number of $s\ne r$ with $s\equiv r\pmod m$ is at most $\lceil p/m\rceil-1\le(p-1)/m$, so the collision probability is at most $\frac{p-1}{m}\cdot\frac1{p-1}=\frac1m$. $\square$ With chaining, a lookup then costs $O(1+n/m)$ in expectation for every set of keys, which is the guarantee behind every expected constant-time hash operation in this book.

**Perfect hashing in linear space (Fredman, Komlós and Szemerédi, 1984).** For a static set of $n$ keys, hash them with a universal function into $n$ buckets of sizes $b_i$. The expected number of colliding pairs is at most $\binom n2/n$, and $\sum_ib_i^2=n+2\cdot(\text{colliding pairs})$, so $\mathbb E\big[\sum_ib_i^2\big]<2n$; by Markov's inequality, a first-level function with $\sum_ib_i^2\le4n$ is found after at most two tries in expectation. Each bucket then gets its own table of size $b_i^2$ and its own universal function; the expected number of collisions in a table of size $b^2$ is at most $\binom b2/b^2< \frac12$, so a collision-free function is found after fewer than two tries on average. Total space is $O(n)$ and every lookup costs two hash evaluations in the worst case. **Cuckoo hashing** (Pagh and Rodler, 2001) achieves worst-case $O(1)$ lookups dynamically with two tables and two functions. **Linear probing** needs more than pairwise independence: Pagh, Pagh and Ružić (2007) showed that 5-wise independent functions give expected constant time, and Pătraşcu and Thorup (2010) that some 4-wise independent families do not, while simple **tabulation hashing** (XOR of random table entries indexed by the key's bytes) suffices (Pătraşcu and Thorup, 2012), which is why the independence of a hash family matters for probing schemes.

```python
import itertools, math, random, statistics
from collections import Counter, deque

def t127_worst_pair_collision(p, m):
    """Exhaustively, over the family h(x) = ((a x + b) mod p) mod m with a != 0, the largest collision rate of a pair."""
    worst = 0
    for x, y in itertools.combinations(range(p), 2):
        hits = sum(((a * x + b) % p) % m == ((a * y + b) % p) % m for a in range(1, p) for b in range(p))
        worst = max(worst, hits / (p * (p - 1)))
    return worst
for t127_p, t127_m in ((31, 4), (37, 6), (53, 10)):
    w = t127_worst_pair_collision(t127_p, t127_m)
    assert w <= 1 / t127_m
    print(f'p={t127_p}, m={t127_m}: worst pair collision probability {w:.4f} <= 1/m = {1 / t127_m:.4f}')

t127_P = (1 << 61) - 1
def t127_universal(rng, m):
    a, b = rng.randrange(1, t127_P), rng.randrange(t127_P)
    return lambda x: ((a * x + b) % t127_P) % m

def t127_fks(keys, rng):
    n = len(keys)
    while True:                                      # first level: retry until the sum of squares is small
        h = t127_universal(rng, n)
        buckets = [[] for _ in range(n)]
        for k in keys:
            buckets[h(k)].append(k)
        squares = sum(len(b) ** 2 for b in buckets)
        if squares <= 4 * n:
            break
    tries, space = 0, 0
    for b in buckets:
        size = len(b) ** 2
        while b:                                     # second level: quadratic size makes collisions unlikely
            tries += 1
            g = t127_universal(rng, size)
            if len({g(k) for k in b}) == len(b):
                break
        space += size
    return squares, space, tries / max(1, sum(1 for b in buckets if b))

t127_rng = random.Random(127)
for t127_n in (1000, 10000, 100000):
    keys = t127_rng.sample(range(10 ** 12), t127_n)
    squares, space, tries = t127_fks(keys, t127_rng)
    print(f'FKS n={t127_n:>6}: first-level sum of squares {squares / t127_n:.2f} n (expectation < 2n), '
          f'second-level space {space / t127_n:.2f} n, {tries:.2f} tries per bucket')
```

For three small primes, the exhaustive collision rate of the worst pair stays below $1/m$ (for example 0.2258 against 0.25 for $p=31$, $m=4$). FKS tables for $10^3$ to $10^5$ random keys used a first-level sum of squares of about $2n$, as the expectation predicts, and about 1.15 tries per second-level bucket.

### Error bounds for sketches

**Count-min** (Cormode and Muthukrishnan, 2005). With $d$ rows of $w$ counters and independent universal hash functions, the estimate $\hat f_x=\min_j C[j,h_j(x)]$ never underestimates. In one row, the excess over $f_x$ is the total count of other items that collide with $x$, whose expectation is at most $n/w$ by universality. By Markov's inequality the excess exceeds $en/w$ with probability at most $1/e$, and the rows are independent, so all $d$ rows exceed it with probability at most $e^{-d}$. Choosing $w=\lceil e/\varepsilon\rceil$ and $d=\lceil\ln(1/\delta)\rceil$ gives $\hat f_x\le f_x+\varepsilon n$ with probability at least $1-\delta$, in $O(\frac1\varepsilon\log\frac1\delta)$ space.

**The AMS second-moment sketch** (Alon, Matias and Szegedy, 1996) estimates $F_2=\sum_xf_x^2$, the self-join size. Draw signs $s(x)\in\lbrace\pm1\rbrace$ from a 4-wise independent family and keep $Z=\sum_xs(x)f_x$. Then $\mathbb E[Z^2]=\sum_{x,y}f_xf_y\mathbb E[s(x)s(y)]=F_2$, because cross terms vanish under pairwise independence, and with 4-wise independence $\mathrm{Var}(Z^2)=2\big(F_2^2-\sum_xf_x^4\big)\le2F_2^2$. Averaging $k$ independent copies divides the variance by $k$, so the relative standard deviation is at most $\sqrt{2/k}$; taking the median of $O(\log\frac1\delta)$ such averages gives a $(1\pm\varepsilon)$ estimate with probability $1-\delta$ in $O(\varepsilon^{-2}\log\frac1\delta)$ counters. The median-of-means step is the standard way to turn a variance bound into a high-probability bound.

**The Morris counter** (1978) counts to $n$ in $O(\log\log n)$ bits: keep an exponent $X$, increment it with probability $2^{-X}$, and estimate $n$ by $2^X-1$. *Unbiasedness:* given $X$, the next event changes $2^X$ to $2^{X+1}$ with probability $2^{-X}$, so the expected increase of $2^X$ is exactly 1 per event, and by induction $\mathbb E[2^X]=n+1$. A similar computation gives $\mathbb E[2^{2X}]=\frac32n^2+\frac32n+1$, so $\mathrm{Var}(2^X-1)=n(n-1)/2$ and a single counter has relative standard deviation about 0.71; averaging or using a base closer to 1 trades memory for accuracy, which is the idea behind HyperLogLog's registers.

**Exact distinct counting needs $n$ bits.** Over a universe of $n$ items, after a stream containing the set $S$, an exact counter must answer correctly after any continuation. Appending a single item $x$ increases the count exactly when $x\notin S$, so the memory state must determine $S$: two different sets reached the same state would be confused by some continuation. There are $2^n$ sets, so at least $n$ bits are needed. The same style of argument, through communication complexity of set disjointness, shows that even approximating $F_\infty$ (the largest frequency) requires linear space, while $F_0$, $F_1$ and $F_2$ admit small-space approximations, which is the dividing line of streaming theory.

```python
def t127_count_min(stream, w, d, rng):
    hashes = [t127_universal(rng, w) for _ in range(d)]
    table = [[0] * w for _ in range(d)]
    for x in stream:
        for row, h in zip(table, hashes):
            row[h(x)] += 1
    return lambda x: min(row[h(x)] for row, h in zip(table, hashes))

t127_stream = [min(int(1 / (1 - t127_rng.random()) ** 1.1), 10 ** 5) for _ in range(200_000)]
t127_truth = Counter(t127_stream)
t127_n = len(t127_stream)
for eps, delta in ((0.01, 0.05), (0.001, 0.01)):
    w, d = math.ceil(math.e / eps), math.ceil(math.log(1 / delta))
    est = t127_count_min(t127_stream, w, d, t127_rng)
    errors = [est(x) - c for x, c in t127_truth.items()]
    assert min(errors) >= 0
    bad = sum(e > eps * t127_n for e in errors) / len(errors)
    print(f'count-min eps={eps}, delta={delta} (w={w}, d={d}): fraction of items with error > eps n: {bad:.4f}')

def t127_four_wise_sign(rng):
    c = [rng.randrange(t127_P) for _ in range(4)]       # degree-3 polynomial: 4-wise independent
    return lambda x: 1 if ((((c[0] * x + c[1]) * x + c[2]) * x + c[3]) % t127_P) & 1 else -1

t127_F2 = sum(c * c for c in t127_truth.values())
for k in (16, 64, 256):
    estimates = []
    for _ in range(20):
        zs = []
        for _ in range(k):
            s = t127_four_wise_sign(t127_rng)
            zs.append(sum(s(x) * c for x, c in t127_truth.items()) ** 2)
        estimates.append(sum(zs) / k)
    rel = statistics.pstdev(e / t127_F2 for e in estimates)
    print(f'AMS second moment with {k:3d} averaged counters: relative sd {rel:.3f} (bound sqrt(2/k) = {math.sqrt(2 / k):.3f})')

def t127_morris(n, rng):
    x = 0
    for _ in range(n):
        if rng.random() < 2.0 ** -x:
            x += 1
    return 2 ** x - 1
for n in (100, 10000):
    runs = [t127_morris(n, t127_rng) for _ in range(2000)]
    mean, sd = statistics.mean(runs), statistics.pstdev(runs)
    print(f'Morris counter n={n}: mean estimate {mean:.0f} (unbiased: {n}); relative sd {sd / n:.3f} '
          f'(theory sqrt((n-1)/(2n)) = {math.sqrt((n - 1) / (2 * n)):.3f})')
```

On a skewed stream of 200,000 items, no item's count-min error exceeded $\varepsilon n$ for either parameter setting (the guarantee allows a fraction $\delta$). The AMS relative standard deviation fell as $1/\sqrt k$ (0.161, 0.081 and 0.058 for $k=16$, 64 and 256), below the bound $\sqrt{2/k}$ because this stream's $\sum_xf_x^4$ is a large share of $F_2^2$. Morris counters averaged 99 for $n=100$ and 10,258 for $n=10^4$ (standard error about 160), with relative standard deviations 0.697 and 0.701, matching $\sqrt{(n-1)/(2n)}$.

### Mutual exclusion, proved and checked

**Peterson's algorithm** (1981) gives two threads mutual exclusion with two flags and a `turn` variable: thread $i$ sets `flag[i] = True`, then `turn = j` (the other thread), then waits while `flag[j] and turn == j`. *Mutual exclusion.* Suppose both threads are in the critical section, and let thread $i$ be the last to write `turn`, so `turn == j` from then on. When thread $i$ passed its wait, it read `flag[j]` false or `turn` not $j$; `turn == j` held, so it read `flag[j]` false. But thread $j$ set `flag[j]` before writing `turn`, which happened before the write by thread $i$ and therefore before its read, and `flag[j]` stays true while $j$ is in its entry protocol or critical section, a contradiction. *No deadlock and bounded waiting:* if both wait, `turn` has one value and that thread proceeds; a waiting thread enters after the other passes through its critical section at most once, because the other's next entry sets `turn` to the waiting thread.

The proof assumes **sequential consistency**: every thread's reads see writes in a single global order consistent with program order. Modern processors and compilers reorder independent memory operations, so Peterson's algorithm fails on real hardware unless the flag write and the turn write are made visible before the read, with memory fences or sequentially consistent atomics (the release/acquire discussion of Chapter 106 is the C++ side of this). Herlihy's **consensus hierarchy** (1991) explains why hardware provides compare-and-swap: read/write registers cannot solve wait-free consensus even for two threads (consensus number 1), test-and-set and fetch-and-add solve it for two, and compare-and-swap for any number, so lock-free data structures for many threads need CAS-like primitives.

The laboratory explores every interleaving of two threads running the protocol in a loop, as a state graph, for Peterson's algorithm and two broken variants: flags without `turn` (each waits while the other's flag is set) and a variant that announces its flag but never waits.

```python
def t127_explore(entry_rule):
    """All interleavings of two threads under sequential consistency. Each thread loops:
    non-critical -> entry protocol -> critical -> exit. Returns (states, mutual exclusion violated?)."""
    start = ((0, 0), (False, False), 0)        # program counters, flags, turn
    seen, queue, violated, deadlock = {start}, deque([start]), False, False
    while queue:
        pcs, flags, turn = queue.popleft()
        if pcs == (3, 3):
            violated = True
        moved = False
        for i in (0, 1):
            j = 1 - i
            pc, fl = list(pcs), list(flags)
            if pcs[i] == 0:
                fl[i] = True; pc[i] = 1; t = turn
                if entry_rule == 'flag only':
                    pc[i] = 2
            elif pcs[i] == 1:                  # Peterson: give the turn away
                t = j; pc[i] = 2
            elif pcs[i] == 2:                  # wait while the other wants in and it is its turn
                t = turn
                blocked = flags[j] and (turn == j if entry_rule == 'peterson' else True)
                if entry_rule == 'never waits':
                    blocked = False
                if blocked:
                    continue
                pc[i] = 3
            else:                              # leave the critical section
                fl[i] = False; pc[i] = 0; t = turn
            moved = True
            nxt = (tuple(pc), tuple(fl), t)
            if nxt not in seen:
                seen.add(nxt); queue.append(nxt)
        deadlock |= not moved
    return len(seen), violated, deadlock

for t127_rule in ('peterson', 'flag only', 'never waits'):
    t127_states, t127_bad, t127_stuck = t127_explore(t127_rule)
    print(f'{t127_rule:16s}: {t127_states:2d} reachable states; mutual exclusion violated: {t127_bad}; deadlock: {t127_stuck}')
assert t127_explore('peterson')[1:] == (False, False)
```

Peterson's algorithm has 20 reachable states, none with both threads in the critical section and none in which neither can move. Flags alone preserve mutual exclusion but deadlock (both flags set, both waiting), and the variant that never waits lets both threads into the critical section. The exhaustive exploration is the small-scope model checking of Chapter 107.

### A reduction proved in full: 3-SAT to independent set

The earlier section lists reductions; here is one with both directions proved, the template for any NP-hardness argument. Given a 3-CNF formula with $m$ clauses, build a graph with one vertex per literal occurrence; join the three vertices of each clause into a triangle, and join every pair of vertices labelled with complementary literals ($x$ and $\lnot x$). *Claim:* the formula is satisfiable if and only if the graph has an independent set of size $m$. If an assignment satisfies the formula, pick one true literal in each clause: $m$ vertices, no two in the same triangle, and no two complementary (both are true), so independent. Conversely, an independent set of size $m$ has exactly one vertex per triangle and never contains complementary literals, so setting those literals true (and other variables arbitrarily) is consistent and satisfies every clause. The construction is polynomial (at most $3m$ vertices and $O(m^2)$ edges), so independent set, and with it clique and vertex cover, are NP-hard.

```python
def t127_sat_to_independent_set(clauses):
    """Vertices are (clause index, literal); triangles inside clauses; edges between complementary literals."""
    vertices = [(i, lit) for i, clause in enumerate(clauses) for lit in clause]
    edges = {(u, v) for u, v in itertools.combinations(vertices, 2) if u[0] == v[0] or u[1] == -v[1]}
    return vertices, edges

def t127_has_independent_set(vertices, edges, k):
    return any(all((u, v) not in edges and (v, u) not in edges for u, v in itertools.combinations(choice, 2))
               for choice in itertools.combinations(vertices, k))

for _ in range(150):
    nv, m = t127_rng.randint(1, 4), t127_rng.randint(1, 4)
    clauses = [tuple(t127_rng.choice([-1, 1]) * t127_rng.randint(1, nv) for _ in range(3)) for _ in range(m)]
    satisfiable = any(all(any((lit > 0) == a[abs(lit) - 1] for lit in c) for c in clauses)
                      for a in itertools.product([False, True], repeat=nv))
    vertices, edges = t127_sat_to_independent_set(clauses)
    assert satisfiable == t127_has_independent_set(vertices, edges, m)
print('3-SAT to independent set: formula satisfiable iff the graph has an independent set of size m (150 formulas)')

def t127_distinct_state_lower_bound(n):
    """Any exact distinct counter must distinguish all 2^n subsets seen so far: the state is a function of
    the subset, and appending x to the stream reveals whether x was in it."""
    def reveal(subset, x):
        return len(set(subset) | {x}) == len(set(subset))
    seen = {}
    for size in range(n + 1):
        for subset in itertools.combinations(range(n), size):
            signature = tuple(reveal(subset, x) for x in range(n))
            assert signature not in seen
            seen[signature] = subset
    return len(seen)
print(f'distinct counting over a universe of 12: {t127_distinct_state_lower_bound(12)} subsets give distinct '
      f'answers to the 12 follow-up queries, so at least 12 bits of state are needed')
```

On 150 random 3-CNF formulas, satisfiability by brute force coincides with the existence of an independent set of size $m$ in the constructed graph, and the counting argument for distinct elements is confirmed directly: the $2^{12}$ subsets of a 12-item universe give $2^{12}$ different answer patterns to the twelve possible one-item continuations.

### Closest sum when the empty subset is forbidden

Split the items into two halves. Enumerate the subset sums in each half, marking each sum with whether it uses at least one item. For each sum from the left half, find the right sums nearest its negative by binary search. If the left subset is nonempty, use the list of all right sums. If the left subset is empty, search the list of right sums from nonempty subsets only. This avoids returning zero just because both halves chose nothing. A zero from a nonempty subset remains a valid result.

There are at most $2^{\lceil n/2\rceil}$ sums per half. Listing sums by doubling the partial list takes time linear in the number generated. Sorting and binary searches add a logarithmic factor in that number. The same trade-off allows about forty input items in many interview settings, provided the sum representation fits the available memory. To return the subset too, store one mask with each candidate. Keep a nonempty representative when a sum of zero also arises from the empty subset.

```python
from bisect import bisect_left

def closest_nonempty_sum(values):
    def nonempty_sums(items):
        sums = []
        for value in items:
            sums += [value] + [value + previous for previous in sums]
        return sums

    if not values:
        return None
    mid = len(values) // 2
    left = nonempty_sums(values[:mid])
    right = sorted(nonempty_sums(values[mid:]))
    right_with_empty = sorted([0, *right])
    best = min(map(abs, right), default=float("inf"))
    for value in left:
        pos = bisect_left(right_with_empty, -value)
        for i in (pos - 1, pos):
            if 0 <= i < len(right_with_empty):
                best = min(best, abs(value + right_with_empty[i]))
    return best

assert closest_nonempty_sum([-2, 5]) == 2
assert closest_nonempty_sum([-2, 2]) == 0
assert closest_nonempty_sum([7]) == 7
assert closest_nonempty_sum([]) is None
```

## Implementation laboratory

The laboratory measures the shuffle bias of the incorrect algorithm, checks the samplers' distributions with chi-square statistics, verifies the error guarantees of the sketches empirically, runs an external merge sort with a small memory budget, exercises the synchronization primitives with real threads, and checks approximation guarantees against exact solutions on small instances.

```python
import random, math, heapq, itertools, bisect, hashlib, os, tempfile, threading, time, asyncio
from collections import Counter, defaultdict

rng = random.Random(127)

def chi_square(counts, expected):
    return sum((c - e) ** 2 / e for c, e in zip(counts, expected))

# Correct and naive shuffles for n = 3: exact outcome probabilities by enumeration.
def outcome_probs(shuffle_choices):
    probs = Counter()
    for choices in shuffle_choices:
        a = [0, 1, 2]
        for i, j in choices:
            a[i], a[j] = a[j], a[i]
        probs[tuple(a)] += 1
    total = sum(probs.values())
    return {k: v / total for k, v in probs.items()}
fy = [list(zip([2, 1], js)) for js in itertools.product(range(3), range(2))]          # j in 0..i
naive = [list(zip([0, 1, 2], js)) for js in itertools.product(range(3), repeat=3)]  # j in 0..n-1
p_fy, p_naive = outcome_probs(fy), outcome_probs(naive)
assert len(p_fy) == 6 and all(abs(p - 1 / 6) < 1e-12 for p in p_fy.values())
naive_range = (min(p_naive.values()) * 27, max(p_naive.values()) * 27)
assert naive_range == (4.0, 5.0)              # outcomes occur 4 or 5 times out of 27: biased

# Alias method versus prefix-sum sampling.
def build_alias(p):
    n = len(p); scaled = [x * n for x in p]; prob = [0.0] * n; alias = [0] * n
    small = [i for i, x in enumerate(scaled) if x < 1]; large = [i for i, x in enumerate(scaled) if x >= 1]
    while small and large:
        s, l = small.pop(), large.pop()
        prob[s], alias[s] = scaled[s], l
        scaled[l] -= 1 - scaled[s]
        (small if scaled[l] < 1 else large).append(l)
    for i in small + large: prob[i] = 1.0
    return prob, alias
def alias_draw(prob, alias):
    i = rng.randrange(len(prob))
    return i if rng.random() < prob[i] else alias[i]
w = [5, 1, 3, 0.5, 0.5]; P = [x / sum(w) for x in w]
prob, alias = build_alias(P)
exact = [0.0] * len(P)                         # exact distribution implied by the table
for i in range(len(P)):
    exact[i] += prob[i] / len(P); exact[alias[i]] += (1 - prob[i]) / len(P)
assert all(abs(a - b) < 1e-12 for a, b in zip(exact, P))
N = 100000
cnt = Counter(alias_draw(prob, alias) for _ in range(N))
stat = chi_square([cnt[i] for i in range(len(P))], [N * p for p in P])
assert stat < 18.5                            # 99.9% quantile of chi-square with 4 degrees of freedom

# Rejection sampling: rand7 from rand5, with call counting.
calls = [0]
def rand5():
    calls[0] += 1; return rng.randint(1, 5)
def rand7():
    while True:
        v = 5 * (rand5() - 1) + (rand5() - 1)
        if v < 21: return v % 7 + 1
cnt7 = Counter(rand7() for _ in range(70000))
assert chi_square([cnt7[i] for i in range(1, 8)], [10000] * 7) < 22.5   # 99.9% quantile, 6 dof
calls_per_draw = calls[0] / 70000
assert abs(calls_per_draw - 50 / 21) < 0.05

# Weighted reservoir (Efraimidis-Spirakis): single-item inclusion probabilities.
def weighted_reservoir(items, weights, k):
    heap = []
    for x, wt in zip(items, weights):
        key = rng.random() ** (1 / wt)
        if len(heap) < k: heapq.heappush(heap, (key, x))
        elif key > heap[0][0]: heapq.heapreplace(heap, (key, x))
    return [x for _, x in heap]
ws = [1, 2, 3, 4]
c1 = Counter(weighted_reservoir(range(4), ws, 1)[0] for _ in range(40000))
assert chi_square([c1[i] for i in range(4)], [40000 * x / 10 for x in ws]) < 16.3   # 3 dof

# Uniform points in a disc: the naive radius is biased toward the centre.
inner_naive = sum(rng.random() < 0.5 for _ in range(20000)) / 20000                 # P(r < R/2) naive = 1/2
inner_sqrt = sum(math.sqrt(rng.random()) < 0.5 for _ in range(20000)) / 20000       # correct = 1/4
assert abs(inner_naive - 0.5) < 0.02 and abs(inner_sqrt - 0.25) < 0.02
print(f"naive shuffle outcome counts out of 27: {naive_range}; rand5 calls per rand7: {calls_per_draw:.3f} (theory {50/21:.3f})")
```

Streaming summaries: Misra–Gries, a Bloom filter compared with its false-positive formula, count-min with its overestimate bound, and HyperLogLog compared with its standard-error prediction:

```python
def h64(x, seed):
    return int.from_bytes(hashlib.blake2b(f"{seed}:{x}".encode(), digest_size=8).digest(), "big")

def misra_gries(stream, k):
    c = {}
    for x in stream:
        if x in c: c[x] += 1
        elif len(c) < k - 1: c[x] = 1
        else:
            for y in list(c):
                c[y] -= 1
                if c[y] == 0: del c[y]
    return c
for _ in range(50):
    n, k = 3000, rng.randint(2, 10)
    stream = [min(int(rng.paretovariate(1.2)), 200) for _ in range(n)]
    true = Counter(stream); summ = misra_gries(stream, k)
    for x, t in true.items():
        if t > n / k: assert x in summ
        assert 0 <= t - summ.get(x, 0) <= n / k

class Bloom:
    def __init__(self, m, k): self.m, self.k, self.bits = m, k, bytearray(m)
    def _idx(self, x): return [h64(x, s) % self.m for s in range(self.k)]
    def add(self, x):
        for i in self._idx(x): self.bits[i] = 1
    def __contains__(self, x): return all(self.bits[i] for i in self._idx(x))
n_items, m = 2000, 2000 * 10
k_opt = round(m / n_items * math.log(2))
bf = Bloom(m, k_opt)
for i in range(n_items): bf.add(f"in{i}")
assert all(f"in{i}" in bf for i in range(n_items))           # no false negatives
fp = sum(f"out{i}" in bf for i in range(20000)) / 20000
predicted = (1 - math.exp(-k_opt * n_items / m)) ** k_opt

class CountMin:
    def __init__(self, w, d): self.w, self.d, self.t = w, d, [[0] * w for _ in range(d)]
    def add(self, x, c=1):
        for r in range(self.d): self.t[r][h64(x, 100 + r) % self.w] += c
    def query(self, x): return min(self.t[r][h64(x, 100 + r) % self.w] for r in range(self.d))
eps, delta = 0.01, 0.01
cm = CountMin(math.ceil(math.e / eps), math.ceil(math.log(1 / delta)))
stream = [int(rng.paretovariate(1.1)) for _ in range(20000)]
for x in stream: cm.add(x)
true = Counter(stream)
over = [cm.query(x) - c for x, c in true.items()]
assert min(over) >= 0
frac_bad = sum(o > eps * len(stream) for o in over) / len(over)
assert frac_bad <= delta + 0.01

def hll(items, p=12):
    m = 1 << p; reg = [0] * m
    for x in items:
        h = h64(x, 7); j = h >> (64 - p); rest = (h << p) & (2 ** 64 - 1)
        rho = 64 - p + 1 if rest == 0 else (64 - rest.bit_length()) + 1
        reg[j] = max(reg[j], rho)
    alpha = 0.7213 / (1 + 1.079 / m)
    E = alpha * m * m / sum(2.0 ** -r for r in reg)
    zeros = reg.count(0)
    if E <= 2.5 * m and zeros: E = m * math.log(m / zeros)      # linear counting for small ranges
    return E
errors = []
for trial in range(20):
    true_n = 50000
    est = hll((f"u{trial}-{i}" for i in range(true_n)), p=12)
    errors.append(est / true_n - 1)
rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
assert rmse < 2.5 * 1.04 / math.sqrt(1 << 12)
print(f"Bloom: k={k_opt}, measured false positives {fp:.4f}, formula {predicted:.4f}; "
      f"count-min fraction over eps*n: {frac_bad:.4f}; HLL relative RMSE {rmse:.4f} vs 1.04/sqrt(m) = {1.04/64:.4f}")
```

External merge sort with a memory budget of 1,000 numbers, counting runs, passes and items read, and checking the result against `sorted`:

```python
def external_sort(values, memory, fan_in, workdir):
    runs, reads = [], 0
    for start in range(0, len(values), memory):                 # pass 0: sorted runs
        chunk = sorted(values[start:start + memory])
        path = os.path.join(workdir, f"run0_{len(runs)}.txt")
        with open(path, "w") as f: f.write("\n".join(map(str, chunk)))
        runs.append(path)
    passes = 0
    while len(runs) > 1:
        passes += 1; new_runs = []
        for g in range(0, len(runs), fan_in):
            group = runs[g:g + fan_in]
            files = [open(p) for p in group]
            out_path = os.path.join(workdir, f"run{passes}_{len(new_runs)}.txt")
            with open(out_path, "w") as out:
                heap = []
                for i, f in enumerate(files):
                    line = f.readline()
                    if line: heapq.heappush(heap, (int(line), i))
                first = True
                while heap:
                    v, i = heapq.heappop(heap); reads += 1
                    out.write(("" if first else "\n") + str(v)); first = False
                    line = files[i].readline()
                    if line: heapq.heappush(heap, (int(line), i))
            for f in files: f.close()
            new_runs.append(out_path)
        runs = new_runs
    with open(runs[0]) as f:
        text = f.read()
    return ([int(x) for x in text.split("\n")] if text else []), passes, reads

with tempfile.TemporaryDirectory() as d:
    data = [rng.randint(-10**9, 10**9) for _ in range(50000)]
    out, passes, reads = external_sort(data, memory=1000, fan_in=8, workdir=d)
    assert out == sorted(data)
    assert passes == math.ceil(math.log(50000 / 1000, 8))         # 50 runs, fan-in 8: 2 passes
    assert reads == passes * len(data)
print("external merge sort:", passes, "merge passes over 50 runs with fan-in 8")
```

Concurrency with real threads: a lost-update demonstration (whose outcome depends on scheduling and is reported, not asserted), the bounded blocking queue with several producers and consumers, ordered printing, FooBar alternation, dining philosophers with ordered forks, and an `asyncio` crawler on a synthetic link graph:

```python
class Counter4:
    """Four threads, released together, each doing read / yield / write; the yield forces interleaving."""
    def __init__(self, locked):
        self.n = 0; self.lock = threading.Lock() if locked else None; self.start = threading.Barrier(4)
    def inc(self, times):
        self.start.wait()
        for _ in range(times):
            if self.lock: self.lock.acquire()
            v = self.n
            time.sleep(0)                       # give up the processor between the read and the write
            self.n = v + 1
            if self.lock: self.lock.release()
def run_counter(locked, times=2000):
    c = Counter4(locked); ts = [threading.Thread(target=c.inc, args=(times,)) for _ in range(4)]
    for t in ts: t.start()
    for t in ts: t.join()
    return c.n
lost = 8000 - run_counter(locked=False)
assert run_counter(locked=True) == 8000

class BoundedBlockingQueue:
    def __init__(self, capacity):
        self.cap, self.items = capacity, []
        self.lock = threading.Lock()
        self.not_full, self.not_empty = threading.Condition(self.lock), threading.Condition(self.lock)
        self.max_seen = 0
    def put(self, x):
        with self.not_full:
            while len(self.items) >= self.cap: self.not_full.wait()
            self.items.append(x); self.max_seen = max(self.max_seen, len(self.items))
            self.not_empty.notify()
    def get(self):
        with self.not_empty:
            while not self.items: self.not_empty.wait()
            x = self.items.pop(0); self.not_full.notify()
            return x

q = BoundedBlockingQueue(3); got = []; got_lock = threading.Lock(); STOP = object()
def producer(pid):
    for i in range(500): q.put((pid, i))
def consumer():
    while True:
        x = q.get()
        if x is STOP: return
        with got_lock: got.append(x)
prods = [threading.Thread(target=producer, args=(p,)) for p in range(4)]
cons = [threading.Thread(target=consumer) for _ in range(3)]
for t in prods + cons: t.start()
for t in prods: t.join()
for _ in cons: q.put(STOP)
for t in cons: t.join()
assert sorted(got) == sorted((p, i) for p in range(4) for i in range(500)) and q.max_seen <= 3

# Print in order with events, run many times with threads started in random order.
for _ in range(50):
    out = []; e1, e2 = threading.Event(), threading.Event()
    def first(): out.append("first"); e1.set()
    def second(): e1.wait(); out.append("second"); e2.set()
    def third(): e2.wait(); out.append("third")
    fs = [first, second, third]; rng.shuffle(fs)
    ts = [threading.Thread(target=f) for f in fs]
    for t in ts: t.start()
    for t in ts: t.join()
    assert out == ["first", "second", "third"]

# FooBar alternation with two semaphores.
out = []; foo_turn, bar_turn = threading.Semaphore(1), threading.Semaphore(0)
def foo(n):
    for _ in range(n): foo_turn.acquire(); out.append("foo"); bar_turn.release()
def bar(n):
    for _ in range(n): bar_turn.acquire(); out.append("bar"); foo_turn.release()
ts = [threading.Thread(target=bar, args=(200,)), threading.Thread(target=foo, args=(200,))]
for t in ts: t.start()
for t in ts: t.join()
assert out == ["foo", "bar"] * 200

# Dining philosophers: lower-numbered fork first; finishes without deadlock.
forks = [threading.Lock() for _ in range(5)]; meals = Counter()
def philosopher(i, rounds):
    a, b = sorted((i, (i + 1) % 5))
    for _ in range(rounds):
        with forks[a]:
            with forks[b]:
                meals[i] += 1
ts = [threading.Thread(target=philosopher, args=(i, 300)) for i in range(5)]
for t in ts: t.start()
for t in ts: t.join(timeout=20)
assert not any(t.is_alive() for t in ts) and all(meals[i] == 300 for i in range(5))

# asyncio crawler over a synthetic web with bounded concurrency.
pages = {f"http://a.com/{i}": [f"http://a.com/{j}" for j in rng.sample(range(300), 4)] + ["http://b.com/x"] for i in range(300)}
async def fetch_links(url):
    await asyncio.sleep(0.0005)
    return pages.get(url, [])
async def crawl(start, workers=8):
    host = start.split("/")[2]; seen = {start}; queue = asyncio.Queue(); queue.put_nowait(start)
    active = 0; peak = 0
    async def worker():
        nonlocal active, peak
        while True:
            url = await queue.get()
            active += 1; peak = max(peak, active)
            for link in await fetch_links(url):
                if link.split("/")[2] == host and link not in seen:   # no await between check and add
                    seen.add(link); queue.put_nowait(link)
            active -= 1; queue.task_done()
    tasks = [asyncio.create_task(worker()) for _ in range(workers)]
    await queue.join()
    for t in tasks: t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    return seen, peak
seen, peak = asyncio.run(crawl("http://a.com/0"))
reach = {"http://a.com/0"}; stack = ["http://a.com/0"]
while stack:
    u = stack.pop()
    for v in pages.get(u, []):
        if v.startswith("http://a.com") and v not in reach: reach.add(v); stack.append(v)
assert seen == reach and peak <= 8
print(f"unsynchronized counter lost {lost} of 8000 increments in this run; locked counter exact; "
      f"queue, ordering, FooBar, philosophers and crawler ({len(seen)} pages, peak {peak} workers) pass")
```

Hard problems: exact solutions on small instances against approximation algorithms, with the measured ratios compared with the proven guarantees:

```python
def exact_vertex_cover(n, edges):
    for k in range(n + 1):
        for S in itertools.combinations(range(n), k):
            s = set(S)
            if all(u in s or v in s for u, v in edges): return k
def matching_cover(edges):
    cover = set()
    for u, v in edges:
        if u not in cover and v not in cover: cover |= {u, v}
    return len(cover)
worst_vc = 1.0
for _ in range(200):
    n = rng.randint(2, 10); edges = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < 0.3]
    if not edges: continue
    opt, apx = exact_vertex_cover(n, edges), matching_cover(edges)
    assert opt <= apx <= 2 * opt; worst_vc = max(worst_vc, apx / opt)

def greedy_set_cover(universe, sets):
    left, used = set(universe), 0
    while left:
        best = max(sets, key=lambda s: len(left & s)); left -= best; used += 1
    return used
def exact_set_cover(universe, sets):
    for k in range(1, len(sets) + 1):
        for c in itertools.combinations(sets, k):
            if set().union(*c) >= set(universe): return k
worst_sc = 1.0
for _ in range(200):
    U = range(10); sets = [set(rng.sample(range(10), rng.randint(1, 5))) for _ in range(8)] + [{i} for i in range(10)]
    opt, apx = exact_set_cover(U, sets), greedy_set_cover(U, sets)
    assert apx <= opt * sum(1 / i for i in range(1, 11)); worst_sc = max(worst_sc, apx / opt)

def tsp_exact(D):
    n = len(D); dp = {(1, 0): 0}
    for mask in range(1, 1 << n):
        if not mask & 1: continue
        for j in range(n):
            if (mask, j) not in dp: continue
            for k in range(n):
                if not mask >> k & 1:
                    key = (mask | 1 << k, k); val = dp[(mask, j)] + D[j][k]
                    if val < dp.get(key, float("inf")): dp[key] = val
    full = (1 << n) - 1
    return min(dp[(full, j)] + D[j][0] for j in range(1, n))
def tsp_mst_double(D):
    n = len(D); in_tree = [False] * n; best = [float("inf")] * n; parent = [-1] * n; best[0] = 0
    children = defaultdict(list)
    for _ in range(n):
        u = min((i for i in range(n) if not in_tree[i]), key=lambda i: best[i]); in_tree[u] = True
        if parent[u] >= 0: children[parent[u]].append(u)
        for v in range(n):
            if not in_tree[v] and D[u][v] < best[v]: best[v], parent[v] = D[u][v], u
    order, stack = [], [0]
    while stack:
        u = stack.pop(); order.append(u); stack.extend(reversed(children[u]))
    return sum(D[order[i]][order[(i + 1) % n]] for i in range(n))
worst_tsp = 1.0
for _ in range(60):
    n = rng.randint(3, 9); pts = [(rng.random(), rng.random()) for _ in range(n)]
    D = [[math.dist(a, b) for b in pts] for a in pts]
    opt, apx = tsp_exact(D), tsp_mst_double(D)
    assert opt - 1e-9 <= apx <= 2 * opt + 1e-9; worst_tsp = max(worst_tsp, apx / opt)

def subset_sum_mitm(a, T):
    half = len(a) // 2
    left = {sum(c) for r in range(half + 1) for c in itertools.combinations(a[:half], r)}
    right = sorted({sum(c) for r in range(len(a) - half + 1) for c in itertools.combinations(a[half:], r)})
    return any((T - x) in set(right) for x in left)
for _ in range(200):
    a = [rng.randint(1, 50) for _ in range(rng.randint(0, 12))]; T = rng.randint(0, 200)
    assert subset_sum_mitm(a, T) == any(sum(c) == T for r in range(len(a) + 1) for c in itertools.combinations(a, r))
print(f"worst observed ratios: vertex cover {worst_vc:.2f} (bound 2), greedy set cover {worst_sc:.2f} "
      f"(bound H_10 = {sum(1/i for i in range(1, 11)):.2f}), MST-doubling TSP {worst_tsp:.2f} (bound 2)")
```

The recorded run passes every assertion, and the printed measurements were as follows. The enumerated naive shuffle for $n=3$ produces the six permutations with probabilities $4/27$ or $5/27$ instead of $1/6$, the bias the counting argument predicts. The `rand7` construction used 2.382 calls to `rand5` per output, against $50/21\approx2.381$. The Bloom filter with ten bits per item and $k=7$ hash functions had a measured false-positive rate of 0.89%, against the formula's 0.82% (the formula is an approximation that treats bits as independent, and the measurement has sampling error of about 0.07 percentage points). Count-min never underestimated, and no key exceeded its $\varepsilon n$ bound in this stream. HyperLogLog with $2^{12}$ registers had a relative root-mean-square error of 1.40% over 20 independent streams of 50,000 distinct items, consistent with the $1.04/\sqrt m\approx1.63$% prediction. The external sort needed exactly $\lceil\log_8 50\rceil=2$ merge passes.

The race demonstration is the one result that is reported rather than asserted, because the number of lost increments depends on scheduling. Four threads released together by a barrier, each yielding the processor between reading and writing the counter, lost 5,820 of their 8,000 increments in the recorded run; the locked version was exact every time. An earlier version of this experiment without the forced yield lost no increments at all, because each thread finished its loop within one scheduler time slice: a race that does not show up in a test is still a race.

The approximation ratios on random small instances were: vertex cover by maximal matching reached its bound of exactly 2 (a single edge, or any perfect matching, attains it, as Exercise 127.9 shows), greedy set cover's worst ratio was 1.33 against the bound $H_{10}\approx2.93$, and MST doubling for Euclidean TSP reached 1.26 against its bound of 2. Worst-case bounds are tight only on particular inputs, and for some algorithms those inputs are very simple.

## Interview questions with model answers

**"Prove that Fisher–Yates produces a uniform permutation, and explain why swapping with a uniformly random index from the whole array does not."** Each step chooses uniformly among the remaining elements for the next position, giving $n!$ equally likely choice sequences, each producing a distinct permutation. The naive version has $n^n$ equally likely choice sequences; since $n!$ does not divide $n^n$ for $n\ge3$, the permutations cannot be equally frequent.

**"How would you count distinct users in a stream of billions of events with 16 KB of memory?"** HyperLogLog: hash each user, use the first bits to choose one of $m$ registers, keep the maximum position of the first 1 bit in the remaining bits, and combine with a harmonic mean; the relative error is about $1.04/\sqrt m$, under 1% with $m=2^{14}$, and sketches from different machines merge by register-wise maxima.

**"What is a Bloom filter's false-positive rate and how do you size it?"** About $(1-e^{-kn/m})^k$, minimized with $k=(m/n)\ln2$ hash functions, giving about $0.6185^{m/n}$; about 9.6 bits per element for 1%. No false negatives; no deletion without counters.

**"Sort a file of 1 TB with 8 GB of memory."** External merge sort: create sorted runs of 8 GB, then merge with a heap with the largest fan-in the buffers allow; with 125 runs and fan-in in the thousands, one merge pass, so the data is read and written twice. Use large sequential I/O and overlap reading with merging.

**"Implement a bounded blocking queue."** One lock, two condition variables; `put` waits in a `while` loop while full, appends, notifies a consumer; `get` waits while empty, pops, notifies a producer. Explain why `while` (spurious wake-ups, competing consumers) and why two conditions.

**"What causes deadlock and how do you prevent it?"** Mutual exclusion, hold-and-wait, no preemption and circular wait together; prevent circular wait by acquiring locks in a global order, or use timeouts, or a single coarser lock.

**"Does the GIL make Python code thread-safe?"** No. It serializes bytecode execution, but compound operations (read-modify-write, check-then-act) span several bytecodes and can interleave. Threads help I/O-bound work; CPU-bound pure Python needs processes.

**"Your problem turns out to be NP-hard. What do you do?"** State the reduction or the known hard problem it contains, then use the input sizes: exact search with pruning or bitmask DP if small, pseudo-polynomial DP if numbers are small, an approximation algorithm with a guarantee, or a solver (ILP, SAT, CP), and measure.

## Hard interview questions with worked answers

**Q1. "Design a data structure that returns a uniformly random element and supports insert and delete, all in $O(1)$, with duplicates allowed."** An array of values for uniform indexing and a map from value to the set of indices where it occurs. Insert appends and records the index. Delete takes any index $i$ of the value, moves the last element into position $i$ (updating that element's index set: remove the last index, add $i$), and pops. Random access picks a uniform index. Each value's probability is proportional to its multiplicity, which is what "uniform over elements" means with duplicates.

```python
class RandomizedCollection:
    def __init__(self): self.a = []; self.pos = defaultdict(set)
    def insert(self, x): self.pos[x].add(len(self.a)); self.a.append(x)
    def remove(self, x):
        if not self.pos[x]: return False
        i = self.pos[x].pop(); last = self.a[-1]
        self.a[i] = last; self.pos[last].add(i); self.pos[last].discard(len(self.a) - 1); self.a.pop()
        return True
    def random(self): return self.a[rng.randrange(len(self.a))]
rc = RandomizedCollection(); ref = []
for _ in range(3000):
    if ref and rng.random() < 0.4:
        x = rng.choice(ref); ref.remove(x); assert rc.remove(x)
    else:
        x = rng.randint(0, 5); ref.append(x); rc.insert(x)
    assert sorted(rc.a) == sorted(ref) and all(rc.a[i] == v for v, s in rc.pos.items() for i in s)
```

**Q2. "Find the $k$ most frequent queries in a log too large for memory, exactly."** Start with a two-pass algorithm. On the first pass, route each query to one of $P$ files by hashing its string. Every copy of the same string goes to the same file. On the second pass, count the queries in one partition at a time. If each partition's distinct keys fit in RAM, keep its counts in a dictionary and merge them into a global heap of size $k$. The heap's root is the worst retained pair under the chosen order. Replace it only when you encounter a better pair. Because each query is counted in just one file, the heap ranks final counts and never needs to combine tentative counts from different partitions.

A partition may contain too many distinct strings for the allotted memory. Many repeats of one string increase the file length but add only one dictionary key. One option is another partitioning pass with a different hash, with a cap and a disk-based fallback for partitions that still do not fit. The implementation here takes that fallback directly. It counts into a disk-backed table with a unique row per query, then streams the final counts through a heap. It opens a private temporary directory and gives SQLite a bounded page-cache target. This keeps memory independent of the number of input rows, apart from the need to hold individual query strings and the final heap. The page-cache setting is a target for that cache, not a byte limit for the entire process.

```python
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

def topk_on_disk(stream, k, cache_kib=512):
    if k < 0 or cache_kib <= 0:
        raise ValueError("use a nonnegative k and a positive cache size")
    if k == 0:
        return []

    heap = []
    with TemporaryDirectory() as folder:
        database = Path(folder) / "query-counts.sqlite"
        with closing(sqlite3.connect(database)) as conn:
            conn.execute(f"PRAGMA cache_size = {-int(cache_kib)}")
            conn.execute("CREATE TABLE counts(query TEXT PRIMARY KEY, n INTEGER NOT NULL)")
            with conn:
                conn.executemany(
                    "INSERT INTO counts VALUES (?, 1) "
                    "ON CONFLICT(query) DO UPDATE SET n = n + 1",
                    ((query,) for query in stream),
                )
            for query, count in conn.execute("SELECT query, n FROM counts"):
                candidate = (count, query)
                if len(heap) < k:
                    heapq.heappush(heap, candidate)
                elif candidate > heap[0]:
                    heapq.heapreplace(heap, candidate)
    return sorted(heap, reverse=True)

assert topk_on_disk(iter(()), 3) == []
assert topk_on_disk(iter(("one",)), 0) == []
assert topk_on_disk(iter(("a", "b", "a", "b", "a\nb")), 2) == [(2, "b"), (2, "a")]
qs = [f"q{int(rng.paretovariate(1.3))}" for _ in range(20000)]
expected = sorted(((n, q) for q, n in Counter(qs).items()), reverse=True)[:5]
assert topk_on_disk(iter(qs), 5, cache_kib=64) == expected
```

The tie rule is larger count first and then lexicographically larger query, which matches the tuple order used by the heap. The table uses disk space that grows with the distinct queries and includes B-tree and transaction overhead. The final scan takes $O(U\log(k+1))$ time for $U$ distinct queries and uses $O(k)$ heap entries. The database work depends on lookup and update costs, including cache misses. Benchmark it against partitioning if counting must sustain production log rates.

**Q3. "Implement a thread-safe LRU cache and explain how to make it scale with many threads."** Wrap `get` and `put` of an ordered dictionary in one lock (both mutate recency). For scale, stripe: $S$ independent LRU caches, each with its own lock and capacity $C/S$, selected by key hash; this is approximate global LRU but removes contention for independent keys. Read-mostly workloads can also use sampled or clock-based eviction to avoid moving entries on every read.

```python
from collections import OrderedDict
class LockedLRU:
    def __init__(self, cap): self.cap = cap; self.d = OrderedDict(); self.lock = threading.Lock()
    def get(self, k):
        with self.lock:
            if k not in self.d: return None
            self.d.move_to_end(k); return self.d[k]
    def put(self, k, v):
        with self.lock:
            self.d[k] = v; self.d.move_to_end(k)
            if len(self.d) > self.cap: self.d.popitem(last=False)
cache = LockedLRU(50)
def worker(seed):
    r = random.Random(seed)
    for _ in range(3000):
        k = r.randint(0, 80)
        if r.random() < 0.5: cache.put(k, k * k)
        else:
            v = cache.get(k); assert v is None or v == k * k
ts = [threading.Thread(target=worker, args=(s,)) for s in range(6)]
for t in ts: t.start()
for t in ts: t.join()
assert len(cache.d) <= 50
```

**Q4. "Exams must be scheduled so that no student has two exams in the same slot. Minimize the number of slots."** Build a conflict graph (exams as vertices, an edge when a student takes both); a schedule is a proper colouring and the minimum number of slots is the chromatic number, which is NP-hard to compute (even to approximate well). For small instances, exact search over colourings with pruning or DP over subsets ($O(3^n)$ via independent sets); for large ones, greedy colouring in order of decreasing degree (DSatur is a stronger heuristic), with the maximum clique as a lower bound to report the gap. State that $\Delta+1$ colours always suffice for maximum degree $\Delta$.

```python
def greedy_colouring(n, edges):
    adj = defaultdict(set)
    for u, v in edges: adj[u].add(v); adj[v].add(u)
    colour = {}
    for v in sorted(range(n), key=lambda v: -len(adj[v])):
        used = {colour[w] for w in adj[v] if w in colour}
        colour[v] = next(c for c in itertools.count() if c not in used)
    return colour
def chromatic(n, edges):
    for k in range(1, n + 1):
        for cols in itertools.product(range(k), repeat=n):
            if all(cols[u] != cols[v] for u, v in edges): return k
    return 0
for _ in range(100):
    n = rng.randint(1, 7); edges = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < 0.4]
    col = greedy_colouring(n, edges)
    assert all(col[u] != col[v] for u, v in edges)
    maxdeg = max([sum(1 for e in edges if v in e) for v in range(n)], default=0)
    assert chromatic(n, edges) <= max(col.values()) + 1 <= maxdeg + 1
```

**Q5. "Is the subset-sum problem with $n=40$ numbers up to $10^{12}$ solvable in an interview's time limit?"** The DP over sums is infeasible ($T$ up to $4\times10^{13}$), and $2^{40}\approx10^{12}$ subsets is too many, but meet in the middle enumerates $2^{20}\approx10^6$ sums per half and matches them through sorting or a hash set in about $2^{20}\cdot20$ operations, under a second in C++ and a few seconds in Python. The laboratory checks the method against brute force; the follow-up "closest sum to $T$" sorts one half and binary-searches each sum of the other.

## Exercises

**Exercise 127.1.** Compute the exact probability that the naive shuffle (swap position $i$ with a uniform index in $0..n-1$, for each $i$) leaves the array $[1,2,3]$ unchanged.

*Solution.* Enumerating the 27 equally likely choice sequences, the identity arises 4 times, so the probability is $4/27\approx0.148$ instead of $1/6\approx0.167$. The laboratory's enumeration finds the permutation counts 4 and 5 out of 27.

**Exercise 127.2.** Show that the expected number of calls to `rand5` per `rand7` output in the two-call rejection method is $50/21$.

*Solution.* Each attempt uses 2 calls and succeeds with probability $21/25$. The number of attempts is geometric with mean $25/21$, so the expected number of calls is $2\cdot25/21=50/21\approx2.38$. The laboratory measured 2.38.

**Exercise 127.3.** Derive the optimal number of hash functions for a Bloom filter.

*Solution.* With $q=e^{-kn/m}$ the probability that a bit is still zero, $p=(1-q)^k$ and $\ln p=k\ln(1-q)=-\frac mn\ln q\ln(1-q)$. By symmetry of $\ln q\ln(1-q)$ in $q\leftrightarrow1-q$, the product is maximized in absolute value at $q=1/2$, giving $k=\frac mn\ln2$ and $p=2^{-k}=(1/2)^{(m/n)\ln2}\approx0.6185^{m/n}$.

**Exercise 127.4.** A count-min sketch has $w=272$ and $d=5$. What guarantee does it give for a stream of $10^6$ items?

*Solution.* With $\varepsilon=e/w=0.01$ and $\delta=e^{-d}\approx0.0067$, each estimate is at least the true count and at most the true count plus $10^4$ with probability at least $0.993$.

**Exercise 127.5.** Why does HyperLogLog use a harmonic mean of $2^{M_j}$ rather than an arithmetic mean?

*Solution.* Each register's estimate $2^{M_j}$ has a heavy right tail: one unusually long run of leading zeros doubles a register's value per extra zero. The arithmetic mean is dominated by such outliers; the harmonic mean is dominated by the small values and is far less sensitive to a few large ones, reducing the variance. The constant $\alpha_m$ corrects the resulting bias.

**Exercise 127.6.** How many merge passes does external merge sort need for $N=10^{11}$ records, memory for $M=10^8$ records, and a fan-in of 100? How much I/O in total?

*Solution.* Pass 0 creates $N/M=1000$ runs. Each merge pass divides the number of runs by 100: $\lceil\log_{100}1000\rceil=2$ passes. Every pass reads and writes all $N$ records, so 3 passes (including run creation) read and write the data three times each.

**Exercise 127.7.** In the bounded blocking queue, give an interleaving that loses progress if `get` uses `if not self.items: wait()` instead of `while`, with two consumers and one producer.

*Solution.* Both consumers find the queue empty and wait. The producer puts one item and calls `notify`, which wakes consumer A; before A reacquires the lock, consumer B (which was not waiting, having just arrived) acquires the lock, sees one item, and takes it. A then reacquires the lock and, with `if`, proceeds to pop from an empty list and raises an exception. With `while`, A rechecks, finds the queue empty, and waits again.

**Exercise 127.8.** Prove that ordering locks globally prevents deadlock.

*Solution.* Suppose a deadlock exists: a cycle of threads $T_1,\dots,T_k$ where each $T_i$ holds lock $L_i$ and waits for $L_{i+1}$ (indices modulo $k$), held by $T_{i+1}$. Since $T_i$ acquires locks in increasing order and holds $L_i$ while requesting $L_{i+1}$, we have $L_i< L_{i+1}$ for every $i$; around the cycle this gives $L_1< L_2< \dots< L_k< L_1$, a contradiction.

**Exercise 127.9.** Show that the 2-approximation for vertex cover is tight: give a family of graphs where it returns exactly twice the optimum.

*Solution.* A perfect matching on $2t$ vertices (t disjoint edges): the optimum takes one endpoint per edge, $t$ vertices; the algorithm takes both endpoints, $2t$. Also the complete bipartite graph $K_{t,t}$: the optimum is $t$ (one side), and a perfect matching gives $2t$.

**Exercise 127.10.** Reduce partition to "two machines, minimize the makespan", and conclude that the scheduling problem is NP-hard.

*Solution.* Given numbers $a_1..a_n$ with sum $S$, create jobs with these processing times. A makespan of $S/2$ is achievable if and only if the numbers can be split into two halves of equal sum. So a polynomial algorithm for the minimum makespan would decide partition, which is NP-complete.

**Exercise 127.11.** A function returns `True` with unknown probability $p$. How many independent calls are needed to estimate $p$ within $\pm0.01$ with probability 0.99?

*Solution.* By Hoeffding, $\Pr(|\hat p-p|\ge\varepsilon)\le2e^{-2\varepsilon^2n}\le\delta$ requires $n\ge\frac{\ln(2/\delta)}{2\varepsilon^2}=\frac{\ln200}{2\times10^{-4}}\approx26{,}492$.

```python
assert math.ceil(math.log(2 / 0.01) / (2 * 0.01 ** 2)) == 26492
```

**Exercise 127.12.** Design a test that detects a biased shuffle implementation with high probability, and estimate how many shuffles it needs for $n=3$ if the bias is that of the naive algorithm.

*Solution.* Shuffle $[0,1,2]$ $N$ times and run a chi-square test of the six outcome frequencies against $N/6$ each. Under the naive algorithm, three outcomes have probability $5/27$ and three $4/27$; the chi-square statistic grows like $N\sum_i(p_i-\frac16)^2/\frac16=N\cdot6\cdot6\cdot(\frac1{54})^2\approx0.0123N$. For the statistic to exceed the 99.9% quantile with 5 degrees of freedom (about 20.5) on average, $N\approx20.5/0.0123\approx1{,}700$ shuffles suffice; with a margin for randomness, a few thousand.

```python
def naive_shuffle(a):
    for i in range(len(a)):
        j = rng.randrange(len(a)); a[i], a[j] = a[j], a[i]
    return a
N = 5000
c = Counter(tuple(naive_shuffle([0, 1, 2])) for _ in range(N))
stat = chi_square([c[p] for p in itertools.permutations(range(3))], [N / 6] * 6)
assert stat > 20.5
```

## Fundamentals and follow-up

### Reservoir sampling

**Fundamentals.** A stream has current sample A. On the arrival of the second item B, with what probability should a size-one uniform reservoir replace A?

**Follow-up.** Prove that replacing the current sample with the item at stream position $t$ with probability $1/t$ preserves a uniform sample.

### Worked solutions

**Fundamentals.** Replace it with probability $1/2$. This gives each of the two stream positions equal chance to occupy the sample.

**Follow-up.** The first item is selected with probability one at $t=1$. At step $t>1$, every old item is currently held with probability $1/(t-1)$ by induction, then survives with probability $(t-1)/t$. Multiplication gives $1/t$. The new item is admitted with that same probability, completing the induction.

## Further reading

Rajeev Motwani and Prabhakar Raghavan, *Randomized Algorithms* (1995), and Michael Mitzenmacher and Eli Upfal, *Probability and Computing* (2nd edition, 2017), cover the analysis tools, hashing and sampling. Burton Bloom, "Space/time trade-offs in hash coding with allowable errors" (Communications of the ACM, 1970); Graham Cormode and S. Muthukrishnan, "An improved data stream summary: the count-min sketch and its applications" (Journal of Algorithms, 2005); Philippe Flajolet, Éric Fusy, Olivier Gandouet and Frédéric Meunier, "HyperLogLog: the analysis of a near-optimal cardinality estimation algorithm" (2007); Jayadev Misra and David Gries, "Finding repeated elements" (1982); Pavlos Efraimidis and Paul Spirakis, "Weighted random sampling with a reservoir" (2006); Michael Vose, "A linear algorithm for generating random numbers with a given distribution" (1991). Alok Aggarwal and Jeffrey Vitter, "The input/output complexity of sorting and related problems" (Communications of the ACM, 1988), defines the I/O model. Allen Downey, *The Little Book of Semaphores* (2nd edition, free online), is the best collection of synchronization puzzles; the Python documentation of `threading`, `queue` and `asyncio` states the guarantees used here. Michael Garey and David Johnson, *Computers and Intractability* (1979), is the classic catalogue of NP-complete problems; Vijay Vazirani, *Approximation Algorithms* (2001), and David Williamson and David Shmoys, *The Design of Approximation Algorithms* (2011, free online), cover the guarantees quoted here.

**Primary course material (Appendix G).** [G01: Algorithms](source:G01); [G02: MIT 6.006 Introduction to Algorithms, Spring 2020: lecture and recitation notes](source:G02); [G03: Open Data Structures (pseudocode edition)](source:G03); [G04: Competitive Programmer's Handbook](source:G04); [G05: Mathematics for Computer Science](source:G05); [G06: The Little Book of Semaphores](source:G06).
