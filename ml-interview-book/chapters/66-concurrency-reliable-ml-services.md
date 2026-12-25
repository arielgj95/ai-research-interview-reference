# Concurrency and reliable machine-learning services

An inference service can accept a request while another is waiting for the GPU. It can also fail while a client is retrying or while a worker is holding a scarce resource. To reason about these cases, follow one request from admission to completion. Track who owns it, how much work is waiting, and what needs to happen if that owner stops halfway through.

## Concurrency, parallelism and shared-state invariants

Concurrency lets several operations make progress over overlapping lifetimes. Parallelism executes operations simultaneously. An asynchronous event loop can overlap network waits without executing Python bytecode on multiple cores. A blocking network library or a long CPU computation still blocks that loop unless placed in a suitable executor or replaced by a nonblocking implementation. Thread behavior depends on the interpreter build and extensions; a global interpreter lock is not a contract that an application-level read-modify-write is atomic. Native numerical kernels may release it. Process pools can parallelize CPU work, with serialization and memory costs; GPU streams have their own ordering and synchronization rules.

**Lost-update derivation.** A counter starts at zero. Task A reads zero and yields; task B reads zero and yields; both later store one. Two completed increments produce one. This schedule is possible in one event-loop thread when the program awaits between the read and write. A mutex covering the entire read-modify-write prevents it. Locking only the final assignment does not: both stale reads have already occurred. In the laboratory, events force the bad schedule instead of relying on a lucky race.

Identify the invariant before choosing a primitive. A mutex protects a critical section; a semaphore limits simultaneous holders; a bounded queue limits buffered work; an event signals a condition; a condition variable combines a predicate with coordinated waiting. A semaphore with capacity 8 does not bound the number of tasks waiting for it if the caller has already created a million tasks. Bound admission or use a small worker pool fed by a bounded queue. Conversely, a queue of capacity 8 does not mean only 8 jobs exist: workers can each hold another job, and the producer can hold one awaiting insertion.

![A bounded admission queue feeds a fixed worker pool; locking must cover both reading and updating the shared state.](../diagrams/interview-service-bounds.svg)

Deadlock requires more than slowness: tasks can wait on one another in a cycle. If one operation locks A then B and another locks B then A, each may hold one lock while waiting for the other. A global lock order removes this acquisition cycle if all participants obey it. Avoid holding locks across remote calls or unbounded waits. Reentrant locks solve a narrower self-reentry problem; they do not repair arbitrary cycles. Livelock continually changes state without useful progress, and starvation delays one participant indefinitely despite progress elsewhere. These require scheduling and fairness analysis as well as mutual exclusion.

### Deadlock: conditions, ordering and detection

Coffman, Elphick and Shoshani (1971) identified four conditions that must all hold for a deadlock among lock holders: mutual exclusion (a resource is held by one task at a time), hold and wait (a task holds one resource while waiting for another), no preemption (resources are released only voluntarily), and circular wait (a cycle of tasks each waiting for a resource held by the next). Prevention removes one condition; the usual one is circular wait. *Claim:* if every task acquires locks in increasing order of a fixed global ranking, no deadlock among those locks is possible. *Proof.* In a cycle $T_1\to T_2\to\dots\to T_k\to T_1$ of the wait-for graph, $T_i$ holds a lock $\ell_i$ and waits for $\ell_{i+1}$, held by $T_{i+1}$. Because $T_i$ already holds $\ell_i$ and acquires in increasing order, $\mathrm{rank}(\ell_i)< \mathrm{rank}(\ell_{i+1})$; going round the cycle gives $\mathrm{rank}(\ell_1)< \mathrm{rank}(\ell_1)$, a contradiction. $\square$ Detection instead lets cycles form and finds them: build the wait-for graph (an edge from each waiting task to the holder of the lock it wants) and search for a cycle, then abort a victim; databases do this, with the aborted transaction retried. Avoidance (the banker's algorithm) grants a request only if a safe completion order still exists, which needs advance knowledge of maximum demands and is rare outside textbooks. Timeouts are a crude detector: they also fire on slow, non-deadlocked work.

```python
# Laboratory: deadlock with random lock order versus a global order, detected on the wait-for graph.
import numpy as np
dl_rng = np.random.default_rng(6604)
def run(ordered, n_threads=6, n_locks=4, trials=3000):
    deadlocks = 0
    for _ in range(trials):
        want = [list(dl_rng.choice(n_locks, 2, replace=False)) for _ in range(n_threads)]
        if ordered: want = [sorted(w) for w in want]
        held = {}; pos = [0] * n_threads; done = [False] * n_threads
        while not all(done):
            runnable = [t for t in range(n_threads) if not done[t] and (pos[t] == 2 or held.get(want[t][pos[t]]) is None)]
            if not runnable:                                     # every live thread waits: check the wait-for graph for a cycle
                waits = {t: held[want[t][pos[t]]] for t in range(n_threads) if not done[t]}
                t = next(iter(waits)); seen = set()
                while t not in seen: seen.add(t); t = waits[t]
                deadlocks += 1; break
            t = dl_rng.choice(runnable)
            if pos[t] < 2: held[want[t][pos[t]]] = t; pos[t] += 1
            else:
                for l in want[t]: held[l] = None
                done[t] = True
    return deadlocks / trials
print(f"deadlock rate: random acquisition order {run(False):.3f}, global lock order {run(True):.3f}")
```

With six threads each taking two of four locks, random acquisition order deadlocked in 54.6% of 3,000 simulated runs, every deadlock confirmed by a cycle in the wait-for graph; acquiring in the global order never deadlocked.

## Memory models: what a read may return

The lost update above is a race on a compound operation. A subtler question is what a single read may return when threads share memory without locks. A *memory model* answers it. Under *sequential consistency* (Lamport 1979), every execution behaves as some interleaving of the threads' operations in which each thread's operations keep their program order. Real processors and compilers do not provide it, because store buffers, caches and reordering optimizations make it expensive.

**The store-buffering test.** Thread 1 runs `x = 1; r1 = y` and thread 2 runs `y = 1; r2 = x`, with `x = y = 0` initially. Under sequential consistency, whichever store comes first in the interleaving is seen by the other thread's later load, so $r_1=r_2=0$ is impossible. On x86 processors, whose model is *total store order* (TSO; Sewell et al. 2010), each core places its stores in a FIFO store buffer and drains them to memory later, while its loads read its own buffer or memory. Both stores can sit in buffers while both loads read the old zeros, so $r_1=r_2=0$ is allowed. A fence that drains the store buffer before the load restores the sequentially consistent outcomes. Weaker models (ARM, POWER) also reorder stores with stores and loads with loads.

**The guarantee programmers use.** Language memory models (Java since 2005, C and C++ since 2011) promise *sequential consistency for data-race-free programs*: if every pair of conflicting accesses (same location, at least one a write) is ordered by synchronization (locks, atomics with the default ordering, thread start and join), the program behaves as if sequentially consistent (Adve and Hill 1990). A program with a data race gets weaker guarantees (Java) or undefined behaviour (C and C++). The *happens-before* relation, generated by program order and synchronization edges, defines "ordered by synchronization". In CPython with the global interpreter lock, individual bytecodes execute one at a time, which makes single operations on built-in objects atomic but not compound ones (`counter += 1` is a read, an add and a store); the free-threaded build introduced experimentally in Python 3.13 (PEP 703) removes the lock and protects built-in containers with per-object locks, so single container operations stay safe while unsynchronized compound updates race on real cores. Correct Python concurrency therefore relies on explicit synchronization in both builds.

```python
# Laboratory: the store-buffering litmus test under sequential consistency and under a store-buffer (TSO) model.
from functools import lru_cache
SB = {0: [("st", "x", 1), ("ld", "y", "r1")], 1: [("st", "y", 1), ("ld", "x", "r2")]}
SB_FENCED = {0: [("st", "x", 1), ("fence",), ("ld", "y", "r1")], 1: [("st", "y", 1), ("fence",), ("ld", "x", "r2")]}
def outcomes(prog, buffered):
    """Enumerate every execution. With buffered=True each thread's stores enter a FIFO buffer and drain to memory
    at arbitrary times; a load reads the thread's own newest buffered store, else memory (x86-TSO)."""
    res = set()
    def step(pc, mem, bufs, regs):
        moves = False
        for t in prog:
            if bufs[t]:                                          # drain the oldest buffered store
                (v, val), rest = bufs[t][0], bufs[t][1:]
                nb = dict(bufs); nb[t] = rest; step(pc, {**mem, v: val}, nb, regs); moves = True
            if pc[t] < len(prog[t]):
                op = prog[t][pc[t]]; npc = {**pc, t: pc[t] + 1}
                if op[0] == "st":
                    if buffered: nb = dict(bufs); nb[t] = bufs[t] + ((op[1], op[2]),); step(npc, mem, nb, regs)
                    else: step(npc, {**mem, op[1]: op[2]}, bufs, regs)
                elif op[0] == "ld":
                    own = [val for v, val in bufs[t] if v == op[1]]
                    step(npc, mem, bufs, {**regs, op[2]: own[-1] if own else mem[op[1]]})
                elif op[0] == "fence" and not bufs[t]: step(npc, mem, bufs, regs)
                moves = True
        if not moves: res.add((regs["r1"], regs["r2"]))
    step({t: 0 for t in prog}, {"x": 0, "y": 0}, {t: () for t in prog}, {})
    return sorted(res)
print("SC outcomes (r1, r2):", outcomes(SB, False))
print("TSO outcomes:", outcomes(SB, True))
print("TSO with fences:", outcomes(SB_FENCED, True))
```

Exhaustive enumeration gives the three outcomes $(0,1)$, $(1,0)$ and $(1,1)$ under sequential consistency, all four including $(0,0)$ under the store-buffer model, and the sequentially consistent three again when a fence separates each store from the following load.

## Progress guarantees and lock-free structures

A lock makes a structure *blocking*: if the holder is descheduled, every other thread waits. Non-blocking structures replace locks by atomic read–modify–write instructions, chiefly compare-and-swap, `CAS(addr, expected, new)`, which writes `new` only if the location still holds `expected` and reports whether it did. Their progress guarantees form a hierarchy (Herlihy and Shavit 2020): *wait-free* (every thread completes each operation in a bounded number of its own steps), *lock-free* (some thread completes an operation in a bounded number of system steps, so the system as a whole makes progress although an individual thread may starve), and *obstruction-free* (a thread completes if it runs alone long enough). A lock-free stack (Treiber's) pushes and pops by reading the top pointer, preparing the new top and retrying the CAS until it succeeds; a failed CAS means another thread made progress.

**The ABA problem.** CAS compares values, not histories. A thread reads top `A` with successor `B` and is preempted; others pop `A`, pop and free `B`, and push `A` back. The CAS from `A` to `B` now succeeds and installs a freed node as the top. The standard fixes are tagged pointers (a version counter updated with the pointer, so the CAS also compares the version), hazard pointers or epoch-based reclamation (a node is not reused while a thread may still hold a reference), and languages with garbage collection, which do not reuse an address that some thread still references.

**What cannot be built from what.** Herlihy (1991) classified objects by their *consensus number*, the largest number of threads for which they can solve wait-free consensus. Atomic read/write registers have consensus number 1, test-and-set, swap, fetch-and-add and queues have 2, and compare-and-swap has infinite consensus number. Consequently no wait-free implementation of a queue for three threads, or of compare-and-swap, exists from registers alone, while CAS is universal: any object has a wait-free implementation from CAS. This is why hardware provides CAS (or load-linked/store-conditional) and why "lock-free with only reads and writes" is impossible beyond trivial objects.

```python
# Laboratory: the ABA problem in a lock-free (Treiber) stack, replayed as a fixed interleaving.
class Mem:
    def __init__(self): self.next = {}; self.top = None; self.version = 0
    def cas_top(self, expected, new, tagged=False, seen_version=None):
        if self.top == expected and (not tagged or self.version == seen_version):
            self.top = new; self.version += 1; return True
        return False
def replay(tagged):
    m = Mem(); m.next = {"A": "B", "B": "C", "C": None}; m.top = "A"; freed = set()
    t1_top, t1_next, t1_ver = m.top, m.next[m.top], m.version         # T1 starts pop(): reads top=A, next=B ... preempted
    for _ in range(2):                                              # T2 pops A and B, frees B, pushes A back (reused node)
        old, ver = m.top, m.version; m.cas_top(old, m.next[old], tagged, ver)
    freed.add("B")
    ver = m.version; m.next["A"] = m.top; m.cas_top(m.top, "A", tagged, ver)
    ok = m.cas_top(t1_top, t1_next, tagged, t1_ver)                 # T1 resumes: CAS(top: A -> B)
    return ok, m.top, m.top in freed
for tagged in (False, True):
    ok, top, bad = replay(tagged)
    print(f"{'tagged pointer' if tagged else 'plain CAS':14s}: T1's CAS succeeded {ok}, top = {top}, top is a freed node: {bad}")
```

Replaying the interleaving, the plain CAS succeeded and left the freed node `B` on top; with a version tag the same CAS failed, because the version had changed three times, and the top remained `A`.

## Bounded asynchronous pipelines and cancellation

An asynchronous map needs a contract for order, errors and cancellation. The implementation below preserves input order, admits at most `buffer` queued jobs and uses exactly `workers` worker tasks. It requires finite, indexable input and returns a list, so result storage remains $O(n)$. For an unbounded stream, use an incremental sink and explicit acknowledgement instead. Bounded intermediate work does not make the whole application constant-memory.

The first propagated task exception aborts the operation and cancels its remaining tasks. The `finally` block waits for their cleanup. Once a worker removes an item from the queue, its cleanup calls `task_done` even if processing fails. This keeps queue accounting correct. The call records that processing of the queued item ended, whether successfully or with an exception. The example does not retry jobs or roll back completed external effects. Functions must cooperate with cancellation and avoid blocking the event loop. Cancelling an awaiter does not necessarily stop a thread, an external request or a launched GPU kernel. If the function suppresses cancellation forever, no wrapper can guarantee prompt cleanup.

```python
import asyncio

async def bounded_map(function, items, workers=3, buffer=4):
    if workers < 1 or buffer < 1:
        raise ValueError('workers and buffer must be positive')
    queue = asyncio.Queue(maxsize=buffer)
    stop = object()
    results = [None] * len(items)

    async def produce():
        for index, value in enumerate(items):
            await queue.put((index, value))
        for _ in range(workers):
            await queue.put(stop)

    async def consume():
        while True:
            job = await queue.get()
            try:
                if job is stop:
                    return
                index, value = job
                results[index] = await function(value)
            finally:
                queue.task_done()

    tasks = [asyncio.create_task(produce())]
    tasks += [asyncio.create_task(consume()) for _ in range(workers)]
    try:
        await asyncio.gather(*tasks)
        return results
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
```

Structured task groups in recent Python versions offer stronger built-in task-lifetime management; check the cancellation and cleanup behavior of the Python version you deploy. [Python asyncio task groups](https://docs.python.org/3/library/asyncio-task.html#task-groups). The explicit cleanup above also runs on the older interpreter used by this book's laboratory. Test caller cancellation, a worker exception while the producer is blocked, empty input, order preservation and exhaustion of the input. A throughput-only test misses resource leaks and hung producer tasks.

Backpressure means a slow consumer slows admission upstream. It is useful only if the upstream boundary can also wait, reject, spill or shed load; moving an unbounded queue to the HTTP server is not a solution. Define overload behavior explicitly: reject before expensive work, limit per-tenant outstanding work, preserve a small deadline budget for cleanup, and avoid accepting jobs whose estimated completion exceeds their deadline. For interactive inference, dropping an expired queued request can be better than spending GPU time on a response no client will use.

### Practice with an already full queue

A pipeline has two workers and room for one waiting item. At time zero, both workers are busy and each job has 80 ms left. A third job is already waiting and also needs 80 ms once it starts. A fourth job arrives with a deadline 100 ms away and needs 30 ms of worker time. If the existing workers finish at 80 ms, the third job takes one slot and the fourth can take the other. The fourth finishes no earlier than 110 ms under these assumptions. Waiting for the queue to open does not make the deadline feasible. Reject the job before expensive work or choose a smaller operation that fits.

### Check cleanup while the queue is full

Run a single worker and give its queue one waiting slot. Let the worker take the first job and pause on an event. The producer queues the second job and then pulls a third from the input. That third job cannot enter the queue until the worker makes room. At this point, fail the first job. The caller should get its error, the processing slot should be released, and the producer should stop. If cleanup waits for the blocked producer without first cancelling it, no remaining worker will make room.

The test gates the failure on the producer reaching the third job. It uses a timeout only to turn a hang into a failed test. The next assertion checks that no fourth item is requested, and the final one checks that the worker and producer are gone before the caller handles the error. A production workflow that durably accepted the queued jobs would also need to track which ones must be retried.

```python
async def check_failure_at_capacity():
    queue_is_full = asyncio.Event()
    pulls = []
    active_jobs = 0

    class Input:
        def __len__(self):
            return 4

        def __iter__(self):
            for value in range(len(self)):
                pulls.append(value)
                if value == 2:
                    queue_is_full.set()
                yield value

    async def fail_after_admission(value):
        nonlocal active_jobs
        assert value == 0
        active_jobs += 1
        try:
            await queue_is_full.wait()
            raise ValueError("first job failed")
        finally:
            active_jobs -= 1

    try:
        await asyncio.wait_for(
            bounded_map(fail_after_admission, Input(), workers=1, buffer=1),
            timeout=5,
        )
    except ValueError as exc:
        assert str(exc) == "first job failed"
    else:
        raise AssertionError("caller did not receive the worker error")

    assert pulls == [0, 1, 2] and active_jobs == 0
    assert {task for task in asyncio.all_tasks()} == {asyncio.current_task()}

asyncio.run(check_failure_at_capacity())
```

## Capacity, deadlines, retries and rate limits

Little's law is $L=\lambda W$ for a stable system with the relevant averages and matched boundaries. At 120 completed requests per second and mean residence time 0.25 seconds, there are on average 30 requests in that boundary. This is neither a p99 estimate nor a prescription for 30 workers. If mean service time is 0.20 seconds and there are 32 independent single-request workers, their idealized utilization is $120(0.20)/32=0.75$. Bursts, variable service times, batching and head-of-line blocking alter tail latency; Chapter 44 develops queueing models.

A relative timeout restarted at each hop can violate an end-to-end budget. Instead propagate an absolute monotonic deadline within one process and compute remaining time before each wait. Across machines, define clock and transport semantics; a local monotonic timestamp is not meaningful on another host. Suppose the client budget is 500 ms and preprocessing consumes 80 ms. The remaining stages share 420 ms, including network, queue, generation and cleanup. Giving each of three stages a fresh 500 ms admits up to 1.5 seconds before considering overhead. Distinguish queue timeout, connection timeout, first-token deadline and total-generation deadline.

**Count the work a retry policy creates.** Suppose each attempt fails independently with probability $p$ and we allow at most $k$ attempts, including the first. Let $A$ be the number actually made. The first is always made, the second is made if the first fails, and the third is made if the first two fail. Write $A$ as the sum of one indicator for reaching each attempt. Averaging gives

```math
\mathbb E[A]=1+p+\cdots+p^{k-1}=\frac{1-p^k}{1-p}\qquad (0\le p<1).
```

If $p=1$, every request reaches all $k$ attempts. The probability of failure after all attempts is $p^k$ because all $k$ trials must fail. At $p=0.2$ and $k=3$, this gives $1+0.2+0.04=1.24$ attempts on average and a final failure rate of $0.2^3=0.008$.

Now suppose the dependency is down for the entire retry window on one in five requests, and otherwise the first attempt succeeds. The first attempt still fails with probability $0.2$. But on the requests affected by an outage, both retries also fail. We make an average of $0.8(1)+0.2(3)=1.4$ attempts and still fail on 20% of requests. The comparison depends on how long failures persist relative to the retry delay. Look at outcomes by original request and attempt number before using the independent model.

Two layers that each allow three attempts can perform up to nine calls to the downstream dependency. Carry a shared deadline and attempt budget across the layers. Use a stable operation ID when retrying a request whose effect may have committed. A circuit breaker stops sending most calls during a persistent failure and uses a small number of probes to check for recovery.

### Token buckets and distributed admission

A token bucket with capacity $b$ and refill rate $r$ permits an initial burst up to $b$ followed by sustained rate $r$. At elapsed time $\Delta$, refill to $\min(b,\text{tokens}+r\Delta)$ before testing admission. Use a monotonic clock. Serialize refill-and-debit if callers share the bucket. Separate local replicas each granting the full global allowance multiply the permitted load. A distributed limiter needs an explicit consistency and overshoot policy; for expensive jobs, charge predicted token or compute cost rather than treating every request as equally costly.

The following implementation accepts time as an argument so its boundary behavior can be tested without sleeps. It is a sequential state machine; a production shared instance requires synchronization.

```python
import math

class TokenBucket:
    def __init__(self, capacity, rate, now=0.0):
        values = (capacity, rate, now)
        if not all(math.isfinite(x) for x in values):
            raise ValueError('parameters must be finite')
        if capacity <= 0 or rate < 0:
            raise ValueError('capacity must be positive and rate nonnegative')
        self.capacity, self.rate = float(capacity), float(rate)
        self.tokens, self.updated = float(capacity), float(now)

    def allow(self, now, cost=1.0):
        if not math.isfinite(now) or not math.isfinite(cost):
            raise ValueError('time and cost must be finite')
        if now < self.updated or cost <= 0:
            raise ValueError('time must not go backwards; cost must be positive')
        self.tokens = min(self.capacity,
                          self.tokens + self.rate * (now - self.updated))
        self.updated = now
        if cost > self.tokens:
            return False
        self.tokens -= cost
        return True

bucket = TokenBucket(3, 2)
assert [bucket.allow(0) for _ in range(4)] == [True,True,True,False]
assert not bucket.allow(0.49)
assert bucket.allow(0.5)
assert bucket.allow(100, cost=3)
assert not bucket.allow(100)
assert math.isclose(sum(.2**i for i in range(3)), 1.24)
assert math.isclose(.2**3, .008)
assert math.isclose(120*.25, 30)
assert math.isclose(120*.2/32, .75)
```

### Backoff, jitter and contention

The expected-attempts formula above treats failures as independent. Under contention they are not: clients that failed together retry together. Exponential backoff spreads retries over time, and jitter breaks the synchronization between clients. In the *full jitter* scheme the $k$-th retry waits a uniform time in $[0,\min(c,b2^k)]$ for a cap $c$ and base $b$ (Brooker 2015, AWS Architecture Blog, "Exponential backoff and jitter"). The laboratory models optimistic concurrency: in each time slot, among the clients that try, one wins and the others fail and back off. Without jitter, clients that collided in the same slot choose the same delay and collide again, so backoff only stretches the schedule. Retry storms in large systems combine this synchronization with the feedback analysed in Chapters 70 and 77 of the system-design book, where retries raise load during an outage and can sustain a metastable failure after the trigger is gone; retry budgets (a cap on retries as a share of requests) and admission control are the system-level remedies.

```python
# Laboratory: retries under contention (optimistic concurrency: in each slot one of the clients that try wins,
# the others fail and back off). All 50 clients start in slot 0.
import numpy as np
bo_rng = np.random.default_rng(6605)
def contend(policy, n=50, cap_exp=10, trials=300):
    calls, finish = [], []
    for _ in range(trials):
        next_t = np.zeros(n, int); k = np.zeros(n, int); done = np.zeros(n, bool); t = 0; c = 0
        while not done.all():
            trying = np.flatnonzero(~done & (next_t == t)); c += len(trying)
            if len(trying):
                winner = bo_rng.choice(trying); done[winner] = True
                for i in trying[trying != winner]:
                    k[i] = min(k[i] + 1, cap_exp); w = 2 ** k[i]
                    if policy == "immediate retry": d = 1
                    elif policy == "exponential": d = w
                    else: d = 1 + bo_rng.integers(0, w)               # full jitter: uniform on 1..w
                    next_t[i] = t + d
            t += 1
        calls.append(c); finish.append(t)
    return np.mean(calls), np.mean(finish)
for policy in ("immediate retry", "exponential", "exponential + full jitter"):
    c, f = contend(policy)
    print(f"{policy:26s}: {c:7.1f} attempts for 50 successes, last success in slot {f:6.1f}")
```

With 50 clients starting together, immediate retries used 1,275 attempts ($50\cdot51/2$: each slot's losers all try again) and finished in 50 slots; exponential backoff without jitter used the same 1,275 attempts, because colliding clients stay synchronized, and stretched the schedule to about 42,000 slots; full jitter needed 268 attempts and 142 slots. Backoff without jitter reduces the rate of attempts per unit time but not their number; jitter reduces both.

### Align collective calls before starting the workers

A collective is an operation that involves every process in a group. An all-reduce combines one value from each rank and gives the result to all ranks. A broadcast starts from one rank and sends its value to the group. Write down the sequence of calls for every rank. Suppose rank 0 calls all-reduce and then broadcast, while rank 1 calls broadcast and then all-reduce. At the first position the ranks are waiting for different operations. One may report an error or stall, depending on the runtime. Waiting longer does not bring their call sequences into agreement.

The same issue appears when one rank has no valid records and skips an all-reduce that the other ranks still enter. When the contract calls for a sum, every rank can participate with a zero numerator and zero count for its empty shard. Divide only after summing the counts and numerators, then take the same empty-global-batch branch on every rank. With counts 0 and 2, and sums 0 and 8, the answer is $(0+8)/(0+2)=4$. The check below compares operation names and payload sizes in a small trace. A real trace should also identify the group, data type and any root rank.

```python
from itertools import zip_longest

same_order = [("all-reduce", 2), ("broadcast", 1)]
different_order = [("broadcast", 1), ("all-reduce", 2)]
assert next(i for i, pair in enumerate(zip_longest(same_order, different_order))
            if pair[0] != pair[1]) == 0
assert all(left == right for left, right in zip_longest(same_order, same_order))
assert next(i for i, pair in enumerate(zip_longest(same_order, same_order[:1]))
            if pair[0] != pair[1]) == 1
rank_totals = [(0, 0), (8, 2)]
total_sum, total_count = map(sum, zip(*rank_totals))
assert total_sum / total_count == 4
```

## Distributed consistency, delivery and caches

An operation is linearizable if it can be placed at one point between its invocation and response, with a total order respecting nonoverlapping real-time operations. A history in which write 2 completes before a later read begins cannot return the old value 1 under a linearizable register. Concurrent operations may be ordered either way, subject to the operation's rules. A transaction is serializable when its outcome matches a serial order; strict serializability adds real-time ordering for transactions. Eventual consistency promises convergence under appropriate conditions, not a fixed staleness bound.

With $N=3$, writes to two replicas and reads from two have intersecting sets. That set arithmetic alone is not a complete linearizability protocol: replicas need a defined version ordering, rules for incomplete writes, coordination of concurrent writes and read repair or equivalent mechanisms. A coordinator crash after one acknowledgement leaves an uncertain operation. Explain which failures the protocol tolerates before asserting “quorum means consistent.” Consensus protocols implement an ordered replicated state machine under explicit failure and timing assumptions; naming a consensus algorithm is not a substitute for specifying the state transition it replicates.

During a network partition, a system requiring every successful operation to observe one linearizable history cannot also promise successful responses at every isolated replica for conflicting operations. This is the relevant consistency/availability tension; it is not a rule to choose any two arbitrary desirable properties under all conditions. In practice define which operations may serve stale data and which must fail or wait. An old recommendation may be acceptable; duplicating a charge or violating an authorization decision may not be.

At-least-once delivery permits duplicates. At-most-once delivery permits loss. “Exactly once” must identify the observable effect and its transactional boundary. Committing an output and then acknowledging an input can duplicate the output after a crash; acknowledging first can lose it. The database transaction and idempotency patterns of Chapter 65 solve specific local boundaries. For a message queue and external service, carry stable operation IDs and reconciliation state. Retries change message counts; they must not silently change business effects.

### Checking linearizability

Linearizability (Herlihy and Wing 1990) asks for one total order of the operations that respects the sequential specification and keeps every operation that finished before another started ahead of it. *Sequential consistency* drops the real-time condition and keeps only each process's own order; a history can be sequentially consistent and not linearizable, which is exactly the stale-read anomaly a client sees when a replica serves a value older than a write that has already been acknowledged. Linearizability is *local*: a history over several objects is linearizable if and only if the history of each object is, so linearizable objects compose; sequential consistency is not local, which is one reason systems specify linearizability. Deciding whether a history is linearizable is NP-complete in general (Gibbons and Korach 1997), but practical checkers search over orders with pruning (Wing and Gong 1993; the Knossos and Porcupine tools used with Jepsen) and succeed on the histories of real tests. The checker below searches all orders and is only for small histories; Chapter 70 of the system-design book treats the replication protocols (ABD quorums, consensus) that provide the property.

```python
# Laboratory: a brute-force linearizability checker for a read/write register, against sequential consistency.
import itertools
def legal(seq, init=0):
    v = init
    for op in seq:
        if op["kind"] == "w": v = op["val"]
        elif op["val"] != v: return False
    return True
def linearizable(hist):
    """hist: ops with invocation 'inv' and response 'res' times. Some total order must respect real time and the spec."""
    for perm in itertools.permutations(hist):
        if all(not (b["res"] < a["inv"]) for i, a in enumerate(perm) for b in perm[i + 1:]) and legal(perm): return True
    return False
def seq_consistent(hist):
    """Only each process's own order must be kept (no real-time constraint across processes)."""
    for perm in itertools.permutations(hist):
        if all(not (a["p"] == b["p"] and b["inv"] < a["inv"]) for i, a in enumerate(perm) for b in perm[i + 1:]) and legal(perm): return True
    return False
H = {
 "concurrent read sees old value": [dict(p=1, kind="w", val=1, inv=0, res=5), dict(p=2, kind="r", val=0, inv=1, res=3)],
 "stale read after the write returned": [dict(p=1, kind="w", val=1, inv=0, res=2), dict(p=2, kind="r", val=0, inv=3, res=4)],
 "reads go backwards": [dict(p=1, kind="w", val=1, inv=0, res=10), dict(p=2, kind="r", val=1, inv=1, res=2), dict(p=3, kind="r", val=0, inv=3, res=4)],
}
for name, h in H.items():
    print(f"{name:38s}: linearizable {linearizable(h)}, sequentially consistent {seq_consistent(h)}")
```

A read concurrent with a write may return either value, and the first history is linearizable. A read that starts after the write has returned and sees the old value is not linearizable, though it is sequentially consistent; so is a pair of reads that see the new value and then the old one.

### Cache invalidation and versioned publication

**Cache invalidation race.** A reader fetches model version 7 from the database. Before it populates the cache, a writer commits version 8 and invalidates the cache. The reader then caches version 7 after that invalidation. A TTL bounds residence after insertion only if its own rules are reliable; it does not make the preceding read current. One robust deployment pattern stores immutable artifacts under versioned keys and atomically publishes a version pointer with the required consistency. A request resolves the version once, then uses that model, tokenizer and feature schema throughout. Avoid mixing a new tokenizer with old weights. A cache key for generated answers should include model, prompt template, retrieval and authorization-relevant versions; tenant separation cannot be left to chance.

Cache stampedes occur when many misses trigger the same expensive load. Single-flight coordination lets callers share one in-flight load per key; handle loader exceptions, cancellation and removal of the in-flight entry. A loader's failure must not leave an unresolved future that all later callers await forever. TTL jitter and prewarming can reduce synchronized expiry. Negative caching needs a shorter or justified policy so a transient miss does not conceal a newly available artifact.

## Observability, rollout and incident reasoning

Define a service-level indicator before setting a target. An availability denominator should specify eligible requests and how client cancellations, invalid inputs and overload rejections are counted. A 99.9% monthly target over an assumed 30-day period has 43.2 minutes of time-based unavailability budget; a request-based budget is instead 0.1% of eligible requests. Uneven traffic makes these different quantities. Latency should be measured from the user boundary and separated into admission, queue, preprocessing, prefill, decode and network stages. Means hide tails; per-stage p99 values do not add to an exact end-to-end p99 because their joint dependence matters.

Record request IDs, model and data versions, queue depth, active work, token counts, error classes and retry counts. Control label cardinality in metrics; an unbounded request-ID label can overwhelm the monitoring system. Use traces for individual request paths and aggregate metrics for rates and distributions. Distinguish a faster kernel from a faster endpoint: a kernel change can increase memory pressure, reduce batch size and hurt end-to-end throughput.

A canary compares a small deployment slice against a stable baseline with explicit stop conditions. Shadow traffic can check correctness and resource use without returning its answers, but it doubles some work and may not reproduce interaction feedback. Define fallback compatibility: a fallback model with different output schema can be worse than a clear rejection. Preserve rollback artifacts and feature versions. For a bad deployment, first limit impact, then test hypotheses using timing, segmentation and controlled rollback. A narrative that merely lists dashboards does not explain why one measurement distinguishes a memory leak from a traffic shift.

## Implementation laboratory

The tests below force an unsafe interleaving, verify lock protection, and exercise the asynchronous pipeline's ordered result, error and cancellation paths. They use no timing assertions and make no network calls.

```python
async def concurrency_checks():
    state = {'value':0}
    both_read = asyncio.Event()
    ready = 0

    async def unsafe_increment():
        nonlocal ready
        old = state['value']
        ready += 1
        if ready == 2:
            both_read.set()
        await both_read.wait()
        state['value'] = old + 1

    await asyncio.gather(unsafe_increment(), unsafe_increment())
    assert state['value'] == 1  # Deliberately exposes a lost update.
    state['value'] = 0
    lock = asyncio.Lock()

    async def safe_increment():
        async with lock:
            old = state['value']
            await asyncio.sleep(0)  # Yield while retaining the lock.
            state['value'] = old + 1

    await asyncio.gather(*(safe_increment() for _ in range(30)))
    assert state['value'] == 30

    active = peak = 0
    async def square(value):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0)
            return value * value
        finally:
            active -= 1

    assert await bounded_map(square, list(range(20)), 3, 2) == [x*x for x in range(20)]
    assert 1 <= peak <= 3 and active == 0
    assert await bounded_map(square, [], 2, 1) == []

    async def broken(value):
        if value == 2:
            raise ValueError('injected worker failure')
        await asyncio.sleep(0)
        return value

    try:
        await bounded_map(broken, list(range(100)), 2, 1)
        raise AssertionError('worker failure was swallowed')
    except ValueError:
        pass

    entered = asyncio.Event()
    never = asyncio.Event()
    live = 0
    async def wait_forever(value):
        nonlocal live
        live += 1
        entered.set()
        try:
            await never.wait()
        finally:
            live -= 1

    parent = asyncio.create_task(bounded_map(wait_forever, list(range(100)), 2, 1))
    await entered.wait()
    parent.cancel()
    try:
        await parent
        raise AssertionError('caller cancellation was swallowed')
    except asyncio.CancelledError:
        pass
    assert live == 0
    # All child tasks have been awaited by bounded_map's cleanup.
    assert not [t for t in asyncio.all_tasks()
                if t is not asyncio.current_task() and not t.done()]
    print('Concurrency: forced race, mutex, bounds, error and cancellation pass')

asyncio.run(concurrency_checks())
assert math.isclose(30 * 24 * 60 * .001, 43.2)
```

## Hard interview questions with worked answers

**Q1. Why does a semaphore of size 16 fail to bound memory for a million requests?** If each request is already a task holding its payload, the semaphore limits only entry to the service call. Task objects and payloads still occupy memory. Admit through a bounded queue and fixed workers, and bound upstream connections or rejection behavior. **Follow-up:** the result list in this chapter remains proportional to input size, so use a streaming sink for an unbounded source.

**Q2. Should a worker retry after its HTTP response times out?** The timeout may occur after a remote commit. Retry only according to the operation's semantics, using a stable idempotency key where effects must be deduplicated. Honor the remaining deadline and retry budget. **Wrong answer:** all timeouts are failed operations. **Follow-up:** cancellation of the local request does not roll back the remote operation.

**Q3. A system has low GPU utilization and high endpoint latency. What next?** Decompose the request path. Measure queue wait, CPU preprocessing, input transfer, prefill/decode scheduling, lock contention and remote dependencies. Check whether CPU or network admission starves the device, whether the sampled utilization hides bursts, and whether the wrong workload was profiled. Predict how a specific intervention changes the critical path before scaling GPUs. **Follow-up:** small batches may lower individual latency while reducing throughput; state the service objective.

**Q4. Does a two-of-three read/write quorum guarantee linearizability?** No: intersection is necessary for many quorum designs but not a complete protocol. Specify version ordering, concurrent writes, incomplete operations and read behavior. A stale replica response cannot simply be returned because it is one of two responses. **Follow-up:** distinguish a single-key register from an atomic transaction across keys.

**Q5. Why can cache invalidation leave stale state even when every writer invalidates?** A reader may load old state before the write and populate the cache after invalidation. Use version-aware publication or another protocol covering the race. **Wrong answer:** invalidate twice with an arbitrary delay; that is a heuristic unless its timing assumptions are established. **Follow-up:** immutable model versions also prevent mixing weights, tokenizer and feature schema during rollout.

**Q6. Three independent services each have p99 latency 100 ms. Is the sequential chain's p99 300 ms?** Not in general. The quantile of a sum depends on the joint distribution. A union bound gives at least 97% probability that all three are at most 100 ms, hence that their sum is at most 300 ms, without independence. It does not yield a 99% guarantee. Measure the end-to-end distribution or use appropriately stronger component bounds. **Follow-up:** parallel fan-out is controlled by a maximum and can amplify tails differently.

## Exercises

**Exercise 66.1.** With 5 workers and queue capacity 7, how many admitted jobs can be in workers or the queue? Does that bound all memory?

*Solution.* At most 12 in those two locations. The producer may hold another pending item, upstream buffers may exist, and stored results may grow. State the boundary before claiming a global bound.

**Exercise 66.2.** A bucket has capacity 4, rate 2 per second and starts full. Four unit requests arrive at time 0, then two at time 0.75. How many succeed?

*Solution.* The first four succeed. Refill supplies 1.5 tokens; one of the next two succeeds, leaving 0.5. Fractional refill does not authorize a whole unit request until enough tokens exist.

**Exercise 66.3.** At 200 requests per second with mean residence time 0.4 seconds, what is mean outstanding work? What does this say about p99?

*Solution.* Little's law gives 80 for the same stable boundary. It supplies no p99 estimate. Heavy-tailed service can produce the same mean and a very different tail.

**Exercise 66.4.** A writes value 2 and returns; B then reads value 1. Can this be a linearizable register history? Could a stale-read cache produce it?

*Solution.* It cannot be linearizable because the completed write precedes the read in real time. A cache with weaker consistency can produce it; that behavior must match the application's contract.

**Exercise 66.5.** The producer is blocked on a full queue when a worker raises. Why must the caller cancel and await all remaining tasks?

*Solution.* Otherwise the producer can remain blocked because no worker drains its queue, and other workers may continue after the caller returns. Cancellation requests shutdown; awaiting collects exceptions and allows `finally` cleanup. Non-cooperative blocking code needs a separate containment strategy.

**Exercise 66.6.** A downstream outage causes every attempt to fail. Two layers each make three attempts. Is the expected attempt count 1.24?

*Solution.* No. The earlier formula assumed independent $p=0.2$ failures at one layer. With persistent failure and nested retries, up to nine downstream attempts occur for one outer operation. A shared budget and outage-aware admission are needed.

## Fundamentals and follow-up

### Reliability and retry semantics

**Fundamentals.** A client sends an increment request twice after losing the first response. Both requests are executed by the server. By how much does a naive counter increase?

**Follow-up.** Design an idempotent retry for the same logical increment and explain why the deduplication record and update must commit together.

### Worked solutions

**Fundamentals.** It increases by two. A missing response does not imply the server skipped the first increment.

**Follow-up.** Send a stable operation ID on each retry. In one transaction check or insert that ID, apply the increment once, and save its outcome. Subsequent requests with the same ID return that outcome. If marking the ID can commit independently of the increment, a crash between commits can either lose the increment or cause it to be applied twice.

## Further reading

- Herlihy and Shavit, *The Art of Multiprocessor Programming* (2nd edition, 2020), for progress conditions, lock-free structures and consensus numbers; Herlihy and Wing, "Linearizability: a correctness condition for concurrent objects" (TOPLAS 1990); Herlihy, "Wait-free synchronization" (TOPLAS 1991); Lamport, "How to make a multiprocessor computer that correctly executes multiprocess programs" (1979); Adve and Hill, "Weak ordering: a new definition" (ISCA 1990); Sewell et al., "x86-TSO: a rigorous and usable programmer's model for x86 multiprocessors" (CACM 2010); Coffman, Elphick and Shoshani, "System deadlocks" (Computing Surveys 1971); Wing and Gong, "Testing and verifying concurrent objects" (1993); Gibbons and Korach, "Testing shared memories" (SIAM J. Computing 1997); PEP 703, "Making the global interpreter lock optional in CPython"; Brooker, "Exponential backoff and jitter" (AWS Architecture Blog, 2015).
- Python's [coroutines and tasks](https://docs.python.org/3/library/asyncio-task.html), [queues](https://docs.python.org/3/library/asyncio-queue.html) and [synchronization primitives](https://docs.python.org/3/library/asyncio-sync.html) document cancellation and task-lifetime contracts. Check the version used by the service.
- Herlihy and Wing, [Linearizability: A Correctness Condition for Concurrent Objects](https://cs.brown.edu/~mph/HerlihyW90/p463-herlihy.pdf), gives the concurrent-object correctness definition.
- Ongaro and Ousterhout, [In Search of an Understandable Consensus Algorithm](https://raft.github.io/raft.pdf), develops replicated logs and the assumptions of consensus.
- Google's [Site Reliability Engineering book](https://sre.google/sre-book/table-of-contents/) treats service indicators, overload, cascading failures and incident response. These are engineering principles, not a claim about any employer's current interview questions.
