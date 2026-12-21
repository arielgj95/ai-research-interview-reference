# Company-style coding mocks with full solutions

Work through each mock as a conversation. Begin with the prompt, ask about any input or result that could be interpreted in two ways, and test your interpretation on a small example. When a follow-up changes the problem, name the assumption that changed before updating the code.

Company labels describe the emphasis of the practice case. Public interview formats vary by role and team. On a rehearsal, ask your partner to judge the clarity of the reasoning, the tests, and how you handled the follow-up.

## How to run a mock

Use a timer and a partner if possible, or record yourself. Allow 45 minutes per mock: about 5 minutes for clarification and examples, 5 to 10 for the approach and its complexity, 20 for code, and the rest for tests and follow-ups. Speak continuously; the interviewer evaluates reasoning as much as the result. Write the brute force first when the efficient approach is not obvious, and say so: a correct slow solution, followed by an improvement, scores better than an unfinished fast one.

A common rubric (paraphrasing the structure that companies' own preparation guides describe, Chapter 103) has four dimensions. **Problem solving**: did the candidate find an approach, analyse its complexity, and adapt when the interviewer changed a constraint? **Coding**: is the code correct, idiomatic, readable, with sensible names and decomposition? **Verification**: did the candidate test with examples and edge cases, find their own bugs, and reason about correctness? **Communication**: was the reasoning explained, were assumptions stated, were hints used well? Score each mock on these four dimensions and log the failure categories of Chapter 105.

The code in this chapter shares one namespace; the first block defines common imports.

```python
import random, heapq, bisect, itertools, math, time
from collections import deque, defaultdict, Counter, OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Protocol

rng = random.Random(129)
```

## OpenAI-style engineering mocks

The reported emphasis is on practical coding: problems that resemble a component of a real system, with an initial version followed by changes in requirements, and attention to code quality and testing.

### Mock OAI-1: fair token-budget scheduler

**Prompt.** Requests wait in a queue. Request $i$ has a positive token cost and a priority. A worker has a budget of $B$ tokens for the next batch. Choose a subset of the waiting requests with total cost at most $B$ that maximizes total priority; among subsets with equal priority, minimize total cost. At most 35 requests wait at once.

**Clarifying questions.** Are costs and priorities integers, and how large are they? (If $B$ is small, a knapsack DP over the budget works.) Is the answer the subset or only its value? Must the order of arrival matter (fairness)? Here: costs up to $10^9$ (so DP over the budget is infeasible), priorities are integers, return the chosen indices.

**Reasoning.** This is 0/1 knapsack, which is NP-hard in general, but $n\le35$ is the signal: $2^{35}\approx3.4\times10^{10}$ subsets is too many, while **meet in the middle** enumerates $2^{18}\approx2.6\times10^5$ subsets per half. For the right half, sort subsets by cost and compute, for each prefix, the best (priority, then lower cost) subset among those with cost at most that prefix's cost. For each left subset with cost $c$, the best compatible right subset is the prefix best at the largest cost not exceeding $B-c$, found by binary search. Because the left subset is fixed, maximizing the right part's priority and then minimizing its cost maximizes the combined lexicographic objective.

**Complexity.** $O(2^{n/2}n)$ time and $O(2^{n/2})$ memory.

**Follow-ups.** *What if costs are small integers?* DP over the budget, $O(nB)$. *What about fairness, so that a low-priority request does not starve?* Add aging: increase priority with waiting time, or reserve a share of the budget for the oldest requests; discuss the trade-off between throughput and latency. *What if requests keep arriving?* Run the selection per batch, cap the queue length considered (the 35 highest by priority per cost), and fall back to a greedy ratio heuristic when the queue is long, with the fractional relaxation as an upper bound to report the gap.

### Mock OAI-2: an LRU cache with snapshots

**Prompt.** Implement a fixed-capacity key–value cache with `get` and `put` in expected $O(1)$ time and least-recently-used eviction, plus `snapshot()`, which returns an immutable view of the cache's contents at that moment. Creating a snapshot should be $O(1)$; reading from a snapshot may be slower.

**Clarifying questions.** Does `get` on a snapshot affect recency? (No: snapshots are read-only views.) Can snapshots be released? How many snapshots may be alive at once? Does eviction remove a key from older snapshots? (No: a snapshot reflects the contents at its creation.)

**Reasoning.** Copying the dictionary on every snapshot is $O(n)$. Instead, keep a global **version counter** and, for each key, an append-only **history** of (version, value) pairs, with a tombstone when the key is evicted or deleted. A snapshot records the current version number. Reading key $k$ from a snapshot with version $s$ binary-searches $k$'s history for the last entry with version at most $s$. The live cache is an ordinary LRU (an ordered dictionary, or a hash map with a doubly linked list), and every mutation of the live cache also appends to the key's history and increments the version.

**Value and concurrency contract.** The implementation below is single-threaded and assumes immutable values. It preserves key-to-value bindings, not a deep frozen copy of a mutable object stored as a value. A concurrent extension must publish each complete history entry and create snapshots under compatible synchronization; the version counter alone is not a publication barrier. Concurrent history compaction additionally requires a reader-lifetime protocol. The follow-up describes a design direction, not thread safety of the code as written.

**Complexity.** `get` and `put` $O(1)$ amortized, `snapshot` $O(1)$, snapshot reads $O(\log h)$ for a history of length $h$. Memory grows with the number of mutations; old history entries can be compacted once no live snapshot is older than them (track live snapshots' versions in a min-heap or with reference counting).

**Follow-ups.** *Thread safety?* One lock around live operations; snapshot reads need no lock if histories are append-only and readers tolerate a concurrently appended tail (they search only versions up to their own). *Memory bound?* Compaction as above, or limit the number of live snapshots. *Persistent data structures?* A persistent hash array mapped trie gives $O(\log n)$ updates with full structural sharing, as in functional languages.

```python
def best_subset(costs, prios, B):
    n = len(costs); h = n // 2
    def enum(lo, hi):
        out = []
        for mask in range(1 << (hi - lo)):
            c = p = 0
            for i in range(hi - lo):
                if mask >> i & 1: c += costs[lo + i]; p += prios[lo + i]
            out.append((c, p, mask))
        return out
    left, right = enum(0, h), enum(h, n)
    right.sort()
    rc = [c for c, _, _ in right]; best_pref = []; best = None
    for c, p, m in right:
        if best is None or (p, -c) > (best[1], -best[0]): best = (c, p, m)
        best_pref.append(best)
    answer = (-1, 0, 0, 0)                                   # (priority, -cost, left mask, right mask)
    for c, p, m in left:
        if c > B: continue
        k = bisect.bisect_right(rc, B - c) - 1
        if k < 0: continue
        c2, p2, m2 = best_pref[k]
        cand = (p + p2, -(c + c2), m, m2)
        if cand[:2] > answer[:2]: answer = cand
    chosen = [i for i in range(h) if answer[2] >> i & 1] + [h + i for i in range(n - h) if answer[3] >> i & 1]
    return answer[0], -answer[1], chosen

for _ in range(200):
    n = rng.randint(0, 12); costs = [rng.randint(1, 20) for _ in range(n)]; prios = [rng.randint(0, 10) for _ in range(n)]
    B = rng.randint(0, 60)
    brute = max(((sum(prios[i] for i in S), -sum(costs[i] for i in S)) for r in range(n + 1) for S in itertools.combinations(range(n), r)
                 if sum(costs[i] for i in S) <= B), default=(0, 0))
    p, c, chosen = best_subset(costs, prios, B)
    assert (p, -c) == brute and sum(costs[i] for i in chosen) == c <= B and sum(prios[i] for i in chosen) == p

class SnapshotLRU:
    TOMB = object()
    def __init__(self, cap):
        self.cap = cap; self.live = OrderedDict(); self.version = 0
        self.vers = defaultdict(list); self.vals = defaultdict(list)          # per key: versions and values
    def _record(self, k, v):
        self.version += 1; self.vers[k].append(self.version); self.vals[k].append(v)
    def get(self, k):
        if k not in self.live: return None
        self.live.move_to_end(k); return self.live[k]
    def put(self, k, v):
        if self.cap == 0: return
        self.live[k] = v; self.live.move_to_end(k); self._record(k, v)
        if len(self.live) > self.cap:
            old, _ = self.live.popitem(last=False); self._record(old, self.TOMB)
    def snapshot(self):
        return SnapshotView(self, self.version)

class SnapshotView:
    def __init__(self, cache, version): self.c, self.s = cache, version
    def get(self, k):
        i = bisect.bisect_right(self.c.vers.get(k, []), self.s) - 1
        if i < 0: return None
        v = self.c.vals[k][i]
        return None if v is SnapshotLRU.TOMB else v

for _ in range(100):
    cap = rng.randint(0, 4); c = SnapshotLRU(cap); ref = OrderedDict(); snaps = []
    for _ in range(80):
        r = rng.random(); k = rng.randint(0, 6)
        if r < 0.45:
            v = rng.randint(0, 99); c.put(k, v)
            if cap:
                ref[k] = v; ref.move_to_end(k)
                if len(ref) > cap: ref.popitem(last=False)
        elif r < 0.85:
            want = ref.get(k)
            if k in ref: ref.move_to_end(k)
            assert c.get(k) == want
        else:
            snaps.append((c.snapshot(), dict(ref)))
        for view, frozen in snaps:
            kk = rng.randint(0, 6); assert view.get(kk) == frozen.get(kk)
print("OpenAI-style mocks 1-2 pass")
```

### Mock OAI-3: rate-limited task scheduler with cancellation

**Prompt.** Tasks arrive as (time, key, task id) in non-decreasing time order. A task may run only if at least `cooldown` time units have passed since the last executed task with the same key; otherwise it waits. At most one task runs per time unit, and among runnable tasks the earliest-arrived runs first. Cancellation events (time, task id) remove a task that has not yet run. Return the execution time of every task that runs.

**Clarifying questions.** Does a task take one time unit? (Yes.) What happens to a key's later tasks while an earlier one waits: does order within a key matter? (Tasks of the same key run in arrival order.) Can a cancellation arrive for a task that already ran? (Then it is ignored.)

**Reasoning.** A simulation over time with two kinds of waiting: per-key cooldown and the single worker. Keep, for each key, a queue of its pending tasks (only the head can run, since a key's tasks run in arrival order). The tempting single heap of keys ordered by "time the head becomes ready" is wrong: at time $t$ several keys may be ready, and the rule says the earliest-*arrived* head runs, not the one that became ready first. So use two heaps: a **waiting** heap ordered by ready time, and a **runnable** heap ordered by arrival sequence. At each time step, move every waiting entry whose ready time has come into the runnable heap, then run the runnable entry with the smallest sequence number; if nothing is runnable, jump the clock to the next ready time or the next event. Cancellations are handled **lazily**: mark the id cancelled, and when a cancelled task is (or becomes) the head of its key's queue, discard it and re-derive the key's head entry. A version number per key marks heap entries made stale by such re-derivations, because a heap cannot delete arbitrary entries. (The smallest counterexample the laboratory found for the single heap: cooldown 1, three tasks arriving at time 0 with keys `a`, `a`, `b`. At time 1 both keys are runnable; the rule runs the second `a` task, which arrived before the `b` task, but the single heap runs `b`, whose key became ready earlier. While searching for it, the brute force itself turned out to contain a bug, keeping the last rather than the first cancellation of a task: a reference implementation must be as simple and literal as possible, and a disagreement can be either side's fault.)

**Complexity.** $O((n+c)\log k)$ for $n$ tasks, $c$ cancellations and $k$ keys.

**Follow-ups.** *Multiple workers?* Pop up to $w$ runnable keys per time unit. *Priorities?* Add priority to the heap key ahead of arrival order, and discuss starvation. *Distributed?* Partition keys across schedulers by hash; the per-key cooldown is local to a partition.

### Mock OAI-4: streaming median with deletions and tests

**Prompt.** Design `add(x)`, `remove(x)` (called only for a present value) and `median()` for a multiset, each in about logarithmic time. Then describe how you would test it.

**Reasoning.** Two heaps with lazy deletion, balanced by counts of valid elements (Chapter 128's sliding-window median is the same structure). The pitfalls are the ones that broke that chapter's first draft: compare a removed value with the top of the lower heap to decide which side loses a valid element, discard dead elements from both tops before moving elements between heaps, and define the median of an even-sized multiset explicitly.

**Testing.** The interviewer wants a strategy, not one example. Differential testing against a sorted list on random sequences of operations, with many duplicates (values drawn from a small range) and long runs of removals that empty the structure; explicit tests for sizes 0, 1 and 2; and an invariant check after each operation (valid sizes differ by at most one, every valid element of the lower heap is at most every valid element of the upper heap).

```python
class CooldownScheduler:
    def __init__(self, cooldown): self.cd = cooldown
    def run(self, events):
        """events: ('task', time, key, id) or ('cancel', time, id), time-ordered. Returns {id: exec_time}."""
        pending = defaultdict(deque); key_of = {}; last = {}; cancelled = set(); done = {}
        waiting, runnable = [], []                       # (ready, seq, key, ver) and (seq, key, ver)
        ver = defaultdict(int); seq = itertools.count()
        def refresh(key):                                # re-derive the key's head entry; older entries become stale
            q = pending[key]
            while q and q[0][1] in cancelled: q.popleft()
            ver[key] += 1
            if q: heapq.heappush(waiting, (max(q[0][0], last.get(key, -math.inf) + self.cd), q[0][2], key, ver[key]))
        i, t = 0, 0
        while True:
            while i < len(events) and events[i][1] <= t:
                e = events[i]; i += 1
                if e[0] == "task":
                    key_of[e[3]] = e[2]; pending[e[2]].append((e[1], e[3], next(seq)))
                    if len(pending[e[2]]) == 1: refresh(e[2])
                elif e[2] in key_of and e[2] not in done:
                    cancelled.add(e[2]); q = pending[key_of[e[2]]]
                    if q and q[0][1] == e[2]: refresh(key_of[e[2]])
            while waiting and waiting[0][0] <= t:
                ready, s, key, v = heapq.heappop(waiting)
                if v == ver[key]: heapq.heappush(runnable, (s, key, v))
            while runnable and runnable[0][2] != ver[runnable[0][1]]: heapq.heappop(runnable)
            if runnable:
                _, key, _ = heapq.heappop(runnable); _, tid, _ = pending[key].popleft()
                done[tid] = t; last[key] = t; refresh(key); t += 1
                continue
            while waiting and waiting[0][3] != ver[waiting[0][2]]: heapq.heappop(waiting)
            nxt = [x for x in ((waiting[0][0] if waiting else None), (events[i][1] if i < len(events) else None)) if x is not None]
            if not nxt: return done
            t = min(nxt)

def brute_schedule(events, cd):
    tasks = [(e[1], e[2], e[3], n) for n, e in enumerate(events) if e[0] == "task"]
    cancels = {}
    for e in events:
        if e[0] == "cancel": cancels.setdefault(e[2], e[1])            # the earliest cancellation counts
    done, last, t = {}, {}, 0
    horizon = max([e[1] for e in events], default=0) + cd * (len(tasks) + 1) + len(tasks) + 2
    while t <= horizon:
        heads = {}
        for arr, key, tid, n in tasks:                     # head = earliest pending, not cancelled, arrived task of each key
            if tid in done or arr > t or (tid in cancels and cancels[tid] <= t): continue
            if key not in heads or n < heads[key][3]: heads[key] = (arr, key, tid, n)
        runnable = [h for h in heads.values() if t >= last.get(h[1], -math.inf) + cd]
        if runnable:
            arr, key, tid, n = min(runnable, key=lambda h: h[3]); done[tid] = t; last[key] = t
        t += 1
    return done

for _ in range(300):
    cd = rng.randint(0, 3); events = []; t = 0; ids = 0
    for _ in range(rng.randint(0, 10)):
        t += rng.randint(0, 2)
        if ids and rng.random() < 0.25: events.append(("cancel", t, rng.randrange(ids)))
        else: events.append(("task", t, rng.choice("ab"), ids)); ids += 1
    assert CooldownScheduler(cd).run(events) == brute_schedule(events, cd)

class MedianBag:
    def __init__(self): self.lo, self.hi, self.dead, self.nlo, self.nhi = [], [], Counter(), 0, 0
    def _prune(self):
        while self.lo and self.dead[-self.lo[0]]: self.dead[-self.lo[0]] -= 1; heapq.heappop(self.lo)
        while self.hi and self.dead[self.hi[0]]: self.dead[self.hi[0]] -= 1; heapq.heappop(self.hi)
    def _balance(self):
        self._prune()
        while self.nlo > self.nhi + 1: heapq.heappush(self.hi, -heapq.heappop(self.lo)); self.nlo -= 1; self.nhi += 1; self._prune()
        while self.nhi > self.nlo: heapq.heappush(self.lo, -heapq.heappop(self.hi)); self.nhi -= 1; self.nlo += 1; self._prune()
    def add(self, x):
        if not self.lo or x <= -self.lo[0]: heapq.heappush(self.lo, -x); self.nlo += 1
        else: heapq.heappush(self.hi, x); self.nhi += 1
        self._balance()
    def remove(self, x):
        self.dead[x] += 1
        if self.lo and x <= -self.lo[0]: self.nlo -= 1
        else: self.nhi -= 1
        self._balance()
    def median(self):
        if self.nlo == 0: return None
        return float(-self.lo[0]) if self.nlo > self.nhi else (-self.lo[0] + self.hi[0]) / 2

for _ in range(200):
    mb, ref = MedianBag(), []
    for _ in range(120):
        if ref and rng.random() < 0.45:
            x = rng.choice(ref); ref.remove(x); mb.remove(x)
        else:
            x = rng.randint(0, 5); bisect.insort(ref, x); mb.add(x)
        n = len(ref)
        want = None if n == 0 else (float(ref[n // 2]) if n % 2 else (ref[n // 2 - 1] + ref[n // 2]) / 2)
        assert mb.median() == want and abs(mb.nlo - mb.nhi) <= 1
print("OpenAI-style mocks 3-4 pass")
```

## Anthropic-style engineering mocks

Reported coding interviews favour practical, maintainable code that grows through several requirement stages over memorized tricks, with discussion of correctness, failure modes and testing (Chapter 103).

### Mock ANT-1: explaining a dependency failure

**Prompt.** A build system has directed dependencies $u\to v$ ("$`u`$ requires $v$"). Given a target and a set of packages known to be broken, return one shortest dependency chain from the target to a broken package, or an empty list. The graph may have cycles.

**Reasoning.** Unweighted shortest path from one source to the nearest of several targets: BFS from the target with parent pointers, stopping at the first broken package dequeued (or discovered). Cycles are harmless with a visited set. Reconstruct the chain by following parents.

**Follow-ups.** *Return all broken packages reachable and, for each, one shortest chain?* A single BFS gives all of them. *Explain the failure to a user?* Show the chain with the versions involved. *The graph is huge and changes often?* Cache reverse dependencies and recompute affected targets incrementally; with monotone invalidation (failures only accumulate), see Problem RE-1 below.

### Mock ANT-2: streaming near-duplicate detection

**Prompt.** Event identifiers arrive as integers up to $10^{18}$. Two events are near-duplicates if their identifiers differ by at most $d$ and they are at most $k$ positions apart in the stream. Report whether any near-duplicate pair exists.

**Reasoning.** A window of the last $k$ events and a value-neighbourhood query. An ordered set gives predecessor and successor in $O(\log k)$; Python lacks one, and **bucketing** is simpler: put value $x$ into bucket $\lfloor x/(d+1)\rfloor$. Two values in the same bucket differ by at most $d$, so a second value in a bucket is an immediate duplicate; values in adjacent buckets must be compared; values two or more buckets apart differ by more than $d$. Each bucket holds at most one value of the window (otherwise a duplicate was already reported), so a dictionary from bucket to value suffices; evict the value that leaves the window. $O(n)$ time, $O(k)$ memory. Python's floor division handles negative values correctly, which a C implementation must do by hand.

### Mock ANT-3: incremental conversation-tree validator

**Prompt.** Messages arrive as (id, parent id), with parent id `None` for a root, in arbitrary order (a reply can arrive before its parent). IDs are unique. At any time, `valid()` must say whether the relations seen so far can still be completed to a single rooted tree without changing any observed relation.

**Clarifying questions.** Can a message reference a parent that never arrives? (It may arrive later; until then the relation is still completable.) Can the same id arrive twice? (Treat it as invalid input.)

**Reasoning.** Each message has exactly one parent, so the relations form a set of in-trees (a forest pointing to parents) unless a **cycle** appears. Missing parents can arrive later and attach anywhere, so the only permanent violations are a cycle and **two explicit roots**. A cycle appears exactly when a new edge child→parent joins a node to its own descendant: since the child has just arrived, it is the top of its component, and the edge creates a cycle if and only if the parent is already in the child's component. Union–find detects this in near-constant time. `valid()` is then "no cycle seen and at most one explicit root".

**Follow-up.** *Report which message created the problem?* Record the first violating message. *Support deletion of a message?* Union–find does not support deletion; recompute, or keep parent pointers and run a DFS from the affected node.

### Mock ANT-4: a minimal patch to a label-aware interval merge

**Prompt.** A function receives half-open token intervals (start, end, label) and must merge intervals with the same label that overlap or touch, keeping different labels separate even if they overlap. A teammate's version merges globally and therefore combines different labels. Fix it with a minimal change that keeps the public return type (a list sorted by start, then label), and add tests.

**Reasoning.** The interviewer is evaluating judgment: the smallest correct change, preserving behaviour that callers rely on, plus a regression test that would have caught the bug. Group by label (sort by (label, start) and merge within each label), then restore the documented output order. The test suite should include the reported bug (overlapping different labels), touching intervals (`[1,3)` and `[3,5)` merge), nested intervals, empty input, and a property test comparing with a brute force that marks covered positions per label.

```python
def shortest_failure_chain(deps, target, broken):
    parent = {target: None}; q = deque([target])
    while q:
        u = q.popleft()
        if u in broken:
            chain = []
            while u is not None: chain.append(u); u = parent[u]
            return chain[::-1]
        for v in deps.get(u, []):
            if v not in parent: parent[v] = u; q.append(v)
    return []

def near_duplicate(stream, k, d):
    w = d + 1; buckets = {}
    for i, x in enumerate(stream):
        b = x // w
        if b in buckets: return True
        for nb in (b - 1, b + 1):
            if nb in buckets and abs(buckets[nb] - x) <= d: return True
        buckets[b] = x
        if i >= k: del buckets[stream[i - k] // w]
    return False

class TreeValidator:
    def __init__(self): self.p = {}; self.roots = 0; self.ok = True; self.seen = set()
    def _find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x: self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def add(self, mid, parent):
        if mid in self.seen: self.ok = False; return
        self.seen.add(mid)
        if parent is None:
            self.roots += 1; self._find(mid)
        else:
            a, b = self._find(mid), self._find(parent)
            if a == b: self.ok = False
            else: self.p[a] = b
    def valid(self): return self.ok and self.roots <= 1

def merge_by_label(intervals):
    out = []
    for s, e, lab in sorted(intervals, key=lambda t: (t[2], t[0])):
        if out and out[-1][2] == lab and s <= out[-1][1]: out[-1] = (out[-1][0], max(out[-1][1], e), lab)
        else: out.append((s, e, lab))
    return sorted(out, key=lambda t: (t[0], t[2]))

for _ in range(300):
    n = rng.randint(1, 8); deps = {u: [v for v in range(n) if rng.random() < 0.25] for u in range(n)}
    broken = {v for v in range(n) if rng.random() < 0.2}; target = rng.randrange(n)
    chain = shortest_failure_chain(deps, target, broken)
    dist = {target: 0}; q = deque([target])
    while q:
        u = q.popleft()
        for v in deps[u]:
            if v not in dist: dist[v] = dist[u] + 1; q.append(v)
    reach = [dist[b] for b in broken if b in dist]
    if not reach: assert chain == []
    else:
        assert len(chain) - 1 == min(reach) and chain[0] == target and chain[-1] in broken
        assert all(b in deps[a] for a, b in zip(chain, chain[1:]))
    s = [rng.randint(-30, 30) for _ in range(rng.randint(0, 12))]; k, d = rng.randint(1, 4), rng.randint(0, 3)
    assert near_duplicate(s, k, d) == any(abs(s[i] - s[j]) <= d for i in range(len(s)) for j in range(i + 1, min(len(s), i + k + 1)))
for _ in range(300):
    n = rng.randint(1, 7); msgs = []
    for i in range(n): msgs.append((i, None if rng.random() < 0.25 else rng.randrange(n + 2)))
    rng.shuffle(msgs); tv = TreeValidator(); seen = []
    for m in msgs:
        tv.add(*m); seen.append(m)
        par = dict(seen); cyc = False
        for start in par:
            x, steps = start, 0
            while x in par and par[x] is not None and steps <= len(par):
                x = par[x]; steps += 1
            if steps > len(par): cyc = True
        want = not cyc and sum(p is None for _, p in seen) <= 1
        assert tv.valid() == want
assert merge_by_label([(1, 5, "a"), (2, 6, "b"), (5, 7, "a")]) == [(1, 7, "a"), (2, 6, "b")]
for _ in range(300):
    iv = [(s, s + rng.randint(1, 4), rng.choice("ab")) for s in (rng.randint(0, 12) for _ in range(rng.randint(0, 7)))]
    got = merge_by_label(iv)
    for lab in "ab":
        cov = {x for s, e, l in iv if l == lab for x in range(s, e)}
        mine = [(s, e) for s, e, l in got if l == lab]
        assert {x for s, e in mine for x in range(s, e)} == cov
        assert all(e1 < s2 for (s1, e1), (s2, e2) in zip(sorted(mine), sorted(mine)[1:]))   # touching ones merged
    assert got == sorted(got, key=lambda t: (t[0], t[2]))
print("Anthropic-style mocks pass")
```

## Google DeepMind and Google Research-style mocks

The reported emphasis for research-engineering roles is algorithmic depth with clean derivations; problems often come from scientific workflows (experiment pipelines, sensor networks, graphs of states).

### Mock GDM-1: repeated queries on an experiment DAG

**Prompt.** An experiment pipeline is a DAG of $n\le200$ stages with $m\le2000$ edges; stage $v$ takes time $t_v$. A run follows a path from a source to a sink. There are up to $10^4$ queries, each temporarily disabling one stage $x$ and asking for the minimum total time of a source-to-sink path avoiding $x$.

**Reasoning.** The wording suggests recomputing a shortest path per query: $10^4\times(n+m)$ is about $2\times10^7$, feasible, but the better observation is that there are only $n$ distinct queries. Precompute the answer for every $x$ (a DAG DP in topological order skipping $x$, $O(n(n+m))\approx4.4\times10^5$ steps), then answer each query in $O(1)$. Stating this counting argument is the point of the mock. A cleverer method precomputes forward and backward DP values and, for each $x$, combines them across a "cut" of the topological order, but the simple method already fits.

### Mock GDM-2 and GDM-4: rerooting with weighted distances

**Prompt (GDM-2).** Sensors form a tree with edge lengths; sensor $v$ has a reading weight $a_v\ge0$. If sensor $r$ is the reference, the calibration cost is $\sum_va_v\thinspace\text{dist}(r,v)$. Return the cost for every possible reference in $O(n)$. **(GDM-4)** is the special case $a_v=1$: the sum of distances from every node.

**Reasoning.** Rerooting (Chapter 120). Root at 0; compute $A(v)$, the total weight in $v$'s subtree, and $\text{cost}(0)$ by a postorder pass. Moving the reference from $p$ to its child $c$ across an edge of length $w$ brings every node in $c$'s subtree $w$ closer and every other node $w$ farther:

```math
\text{cost}(c)=\text{cost}(p)+w\big(A_{\text{total}}-2A(c)\big).
```

A preorder pass applies the formula to every child. Both passes are iterative, to avoid recursion limits on path-like trees.

### Mock GDM-3: minimum cost with a reusable calibration

**Prompt.** In a directed graph with non-negative edge costs, some edges require a calibrated instrument. Calibration can be performed at any vertex, once, at cost $K$, after which all such edges are usable. Find the minimum cost from $s$ to $t$.

**Reasoning.** The physical vertex is not enough state: whether the instrument is calibrated changes which edges exist. The state is (vertex, calibrated), $2V$ states; edges: ordinary edges in both layers, calibration-required edges only in the calibrated layer, and a calibration edge $(v,0)\to(v,1)$ of cost $K$ at every vertex. Dijkstra on the layered graph, $O((V+E)\log V)$. The interviewer will ask why "calibrate when first needed" is not obviously right: calibrating earlier never helps (it costs the same), but deciding *whether* to calibrate requires comparing routes, which the layered graph does.

```python
def dag_queries(n, t, edges):
    adj = defaultdict(list); indeg = [0] * n
    for u, v in edges: adj[u].append(v); indeg[v] += 1
    order, q, deg = [], deque(i for i in range(n) if indeg[i] == 0), indeg[:]
    while q:
        u = q.popleft(); order.append(u)
        for v in adj[u]:
            deg[v] -= 1
            if deg[v] == 0: q.append(v)
    sources = {v for v in range(n) if indeg[v] == 0}; sinks = {v for v in range(n) if not adj[v]}
    ans = {}
    for x in range(n):
        best = [math.inf] * n
        for u in order:
            if u == x: continue
            if u in sources: best[u] = min(best[u], t[u])
            if best[u] == math.inf: continue
            for v in adj[u]:
                if v != x: best[v] = min(best[v], best[u] + t[v])
        ans[x] = min((best[v] for v in sinks if v != x), default=math.inf)
    return ans

def reroot_costs(n, wedges, a):
    adj = defaultdict(list)
    for u, v, w in wedges: adj[u].append((v, w)); adj[v].append((u, w))
    parent = [-1] * n; pw = [0] * n; order = []; seen = [False] * n; seen[0] = True; st = [0]; depth = [0] * n
    while st:
        u = st.pop(); order.append(u)
        for v, w in adj[u]:
            if not seen[v]: seen[v] = True; parent[v] = u; pw[v] = w; depth[v] = depth[u] + w; st.append(v)
    A = a[:]
    for u in reversed(order):
        if parent[u] >= 0: A[parent[u]] += A[u]
    cost = [0] * n; cost[0] = sum(a[v] * depth[v] for v in range(n)); total = A[0]
    for u in order:
        if parent[u] >= 0: cost[u] = cost[parent[u]] + pw[u] * (total - 2 * A[u])
    return cost

def calibrated_path(n, edges, s, t, K):
    adj = defaultdict(list)
    for u, v, c, needs in edges: adj[u].append((v, c, needs))
    dist = {(s, 0): 0}; pq = [(0, s, 0)]
    while pq:
        d, u, cal = heapq.heappop(pq)
        if d > dist[(u, cal)]: continue
        if u == t: return d
        moves = [((u, 1), K)] if not cal else []
        moves += [((v, cal), c) for v, c, needs in adj[u] if cal or not needs]
        for st_, c in moves:
            if d + c < dist.get(st_, math.inf): dist[st_] = d + c; heapq.heappush(pq, (d + c, *st_))
    return math.inf

for _ in range(100):
    n = rng.randint(2, 8); t = [rng.randint(1, 9) for _ in range(n)]
    edges = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < 0.35]
    ans = dag_queries(n, t, edges)
    succ = defaultdict(list)
    for u, v in edges: succ[u].append(v)
    indeg = Counter(v for _, v in edges)
    def paths(u):
        if not succ[u]: yield [u]
        for v in succ[u]:
            for p in paths(v): yield [u] + p
    allp = [p for s_ in range(n) if indeg[s_] == 0 for p in paths(s_)]
    for x in range(n):
        assert ans[x] == min((sum(t[v] for v in p) for p in allp if x not in p), default=math.inf)
for _ in range(100):
    n = rng.randint(1, 30); wedges = [(v, rng.randrange(v), rng.randint(1, 5)) for v in range(1, n)]; a = [rng.randint(0, 4) for _ in range(n)]
    D = [[math.inf] * n for _ in range(n)]
    for i in range(n): D[i][i] = 0
    for u, v, w in wedges: D[u][v] = D[v][u] = w
    for k in range(n):
        for i in range(n):
            for j in range(n): D[i][j] = min(D[i][j], D[i][k] + D[k][j])
    assert reroot_costs(n, wedges, a) == [sum(a[v] * D[r][v] for v in range(n)) for r in range(n)]
for _ in range(150):
    n = rng.randint(2, 6); K = rng.randint(0, 10)
    edges = [(rng.randrange(n), rng.randrange(n), rng.randint(0, 6), rng.random() < 0.4) for _ in range(rng.randint(1, 12))]
    best = math.inf
    for cal_at in [None] + list(range(n)):                  # brute force: Bellman-Ford style relaxation per choice
        d0 = [math.inf] * n; d0[0] = 0
        for _ in range(n):
            for u, v, c, needs in edges:
                if not needs and d0[u] + c < d0[v]: d0[v] = d0[u] + c
        if cal_at is None: best = min(best, d0[n - 1]); continue
        d1 = [math.inf] * n; d1[cal_at] = d0[cal_at] + K
        for _ in range(n):
            for u, v, c, needs in edges:
                if d1[u] + c < d1[v]: d1[v] = d1[u] + c
        best = min(best, d1[n - 1])
    assert calibrated_path(n, edges, 0, n - 1, K) == best
print("DeepMind-style mocks pass")
```

## Meta-style coding mocks

Reports describe two problems in 45 minutes, so fluency on standard patterns and clean first-attempt code matter more than exotic techniques.

### Mock META-1: merging ranked feeds with one post per author

**Prompt.** $k$ feeds, each sorted by decreasing score, contain records (score, author, post id). Return the $m$ highest-scoring posts overall with at most one post per author.

**Reasoning.** A $k$-way merge with a max-heap of feed heads. Pop the best; if its author is new, emit it; in either case push the next record of that feed. Stop after $m$ emissions. $O((m+s)\log k)$ where $s$ is the number of skipped duplicates. *Follow-up: what if one prolific author dominates the top of every feed?* Many skips; precompute per feed the next record by a different author, or cap per-author records at ingestion.

### Mock META-2: offline friend-connectivity thresholds

**Prompt.** Friendship edges have activation times. Each query $(u,v,t)$ asks whether $u$ and $v$ are connected using edges activated by time $t$. Up to $2\times10^5$ edges and queries.

**Reasoning.** Offline: sort edges by time and queries by threshold; sweep, unioning edges with time at most the current query's $t$; answer with union–find. Store each query's original index. $O((E+Q)\log(E+Q))$ for sorting plus near-constant per operation. *Online?* Then the answer is the earliest time $u$ and $v$ became connected, which is the maximum edge on their path in the minimum spanning forest by activation time (Chapter 125's path-maximum query).

### Mock META-3: shortest subarray with required multiplicities

**Prompt.** Given an array and requirements such as "at least two 2s and one 7", return the shortest contiguous subarray satisfying all requirements, or `None`.

**Reasoning.** Minimum-window pattern (Chapter 111) with multiplicities: track how many requirement keys are currently satisfied; a key becomes satisfied when its count reaches the requirement, unsatisfied when it drops below. Expand right; while all are satisfied, record and shrink left. The subtlety is counting satisfied *keys*, not elements. $O(n)$.

### Mock META-4: cloning a graph with random pointers

**Prompt.** Each node has a list of neighbours and an optional `random` pointer to any node of the same component. Clone the component reachable from a start node, preserving structure and random-pointer identity, without reusing original nodes.

**Reasoning.** Identity, not value: map each original node object to its clone in a dictionary keyed by the object (default identity hashing), create clones on first sight during BFS, and wire neighbours and random pointers through the map. Values may repeat, so mapping by value is the classic bug. $O(V+E)$.

```python
def merge_feeds(feeds, m):
    heap = [(-f[0][0], i, 0) for i, f in enumerate(feeds) if f]; heapq.heapify(heap); used, out = set(), []
    while heap and len(out) < m:
        _, i, j = heapq.heappop(heap); score, author, pid = feeds[i][j]
        if author not in used: used.add(author); out.append(pid)
        if j + 1 < len(feeds[i]): heapq.heappush(heap, (-feeds[i][j + 1][0], i, j + 1))
    return out

def offline_thresholds(n, edges, queries):
    p = list(range(n))
    def find(x):
        while p[x] != x: p[x] = p[p[x]]; x = p[x]
        return x
    edges = sorted(edges, key=lambda e: e[2]); order = sorted(range(len(queries)), key=lambda i: queries[i][2])
    ans = [False] * len(queries); j = 0
    for qi in order:
        u, v, t = queries[qi]
        while j < len(edges) and edges[j][2] <= t: p[find(edges[j][0])] = find(edges[j][1]); j += 1
        ans[qi] = find(u) == find(v)
    return ans

def shortest_with_requirements(a, need):
    have = Counter(); ok = 0; best = None; l = 0
    for r, x in enumerate(a):
        if x in need:
            have[x] += 1; ok += have[x] == need[x]
        while ok == len(need):
            if best is None or r - l < best[1] - best[0]: best = (l, r)
            y = a[l]
            if y in need:
                ok -= have[y] == need[y]; have[y] -= 1
            l += 1
    return best

class GNode:
    def __init__(self, val): self.val = val; self.nbrs = []; self.random = None
def clone_component(start):
    if start is None: return None
    m = {start: GNode(start.val)}; q = deque([start])
    while q:
        u = q.popleft()
        for w in u.nbrs + ([u.random] if u.random else []):
            if w not in m: m[w] = GNode(w.val); q.append(w)
    for u, c in m.items():
        c.nbrs = [m[w] for w in u.nbrs]; c.random = m[u.random] if u.random else None
    return m[start]

for _ in range(200):
    feeds = [sorted([(rng.randint(0, 50), rng.choice("abcde"), f"{i}-{j}") for j in range(rng.randint(0, 5))], reverse=True) for i in range(rng.randint(1, 4))]
    m = rng.randint(1, 6)
    allr = sorted((r for f in feeds for r in f), key=lambda r: -r[0])
    # brute force: process records by score; ties broken by feed order like the heap (feed index, position)
    keyed = sorted(((-r[0], i, j, r) for i, f in enumerate(feeds) for j, r in enumerate(f)))
    used, want = set(), []
    for _, _, _, (s, a_, pid) in keyed:
        if len(want) == m: break
        if a_ not in used: used.add(a_); want.append(pid)
    assert merge_feeds(feeds, m) == want
for _ in range(100):
    n = rng.randint(2, 8); edges = [(rng.randrange(n), rng.randrange(n), rng.randint(0, 10)) for _ in range(rng.randint(0, 12))]
    qs = [(rng.randrange(n), rng.randrange(n), rng.randint(0, 10)) for _ in range(10)]
    def conn(u, v, t):
        seen = {u}; st = [u]
        while st:
            x = st.pop()
            for a_, b_, ti in edges:
                if ti <= t:
                    for y, z in ((a_, b_), (b_, a_)):
                        if y == x and z not in seen: seen.add(z); st.append(z)
        return v in seen
    assert offline_thresholds(n, edges, qs) == [conn(*q_) for q_ in qs]
for _ in range(300):
    a = [rng.randint(0, 4) for _ in range(rng.randint(0, 12))]; need = {k: rng.randint(1, 2) for k in rng.sample(range(5), rng.randint(1, 2))}
    cands = [(j - i, i, j) for i in range(len(a)) for j in range(i, len(a)) if all(a[i:j + 1].count(k) >= c for k, c in need.items())]
    got = shortest_with_requirements(a, need)
    assert (got is None) == (not cands) and (got is None or got[1] - got[0] == min(cands)[0])
nodes = [GNode(rng.randint(0, 2)) for _ in range(6)]
for u in nodes: u.nbrs = rng.sample(nodes, 2); u.random = rng.choice(nodes + [None])
c = clone_component(nodes[0]); orig_ids = {id(x) for x in nodes}
mp, q = {nodes[0]: c}, deque([nodes[0]])
while q:
    u = q.popleft(); cu = mp[u]
    assert id(cu) not in orig_ids and cu.val == u.val and len(cu.nbrs) == len(u.nbrs)
    for w, cw in zip(u.nbrs + [u.random], cu.nbrs + [cu.random]):
        if w is None: assert cw is None; continue
        if w in mp: assert mp[w] is cw
        else: mp[w] = cw; q.append(w)
print("Meta-style mocks pass")
```

## Amazon-style coding and object-oriented mocks

Reports describe coding rounds with practical problems, an object-oriented design exercise for many roles, and a behavioural component on the leadership principles in every round (Chapter 103). In the coding part, clarity of modelling and extensibility are discussed explicitly.

### Mock AMZ-1: delivery slot capacity

**Prompt.** Delivery requests occupy half-open time intervals $[s,e)$ and consume some units of vehicle capacity. Given capacity $C$, decide whether all requests can be served without exceeding $C$ at any time, and return the peak usage.

**Reasoning.** A sweep over events: $+u$ at $s$, $-u$ at $e$. With half-open intervals, a request ending at $t$ frees capacity before one starting at $t$ uses it, so at equal times end events must be processed first: sort by (time, delta) with negative deltas first. The peak of the running sum is the answer. $O(n\log n)$. The common bug is the tie order; the test that catches it is two back-to-back requests that each use the full capacity.

### Mock AMZ-2: an object-oriented parcel-locker service

**Prompt.** Design the in-memory core of a parcel-locker service. Lockers have sizes; packages have sizes. Support `allocate(package)` returning a pickup code, `pickup(code)`, and `expire(now)` releasing packages left too long. The allocation policy is first-fit today and best-fit later.

**Design.** Domain objects `Locker` (id, size, occupant) and `Package` (id, size); an `AllocationPolicy` protocol with a method `choose(lockers, package)`; concrete `FirstFit` and `BestFit` policies; a `LockerService` that owns the lockers, the code-to-allocation map and a clock-injected expiry. Dependency injection of the policy (open–closed principle) means adding best-fit requires no change to the service. The interviewer will probe: how codes are generated (random, unguessable, unique), what happens when no locker fits (return an error rather than raising for an expected condition), concurrency (one lock around allocation, or per-size pools), and how `expire` avoids scanning everything (a heap of expiry times). Chapter 107 develops the object-oriented principles used here.

### Mock AMZ-3: inventory reservation with pluggable allocation

**Prompt.** An inventory holds batches (batch id, expiry, quantity). `reserve(q)` removes $q$ units according to a policy (first-in-first-out by arrival, or earliest expiry first). A reservation either succeeds completely or leaves the inventory unchanged.

**Reasoning.** Separate the **plan** from the **mutation**: the policy orders the batches; a pure function walks them and produces a list of (batch, quantity) takes; only if the plan covers $q$ is it applied. This makes atomicity trivial in a single thread and gives a natural unit of work for a transactional store. Tests: exact fulfilment, insufficient stock leaving the state unchanged, partial batch consumption, ties in expiry, and the two policies giving different plans on the same inventory.

### Mock AMZ-4: top products over a moving window

**Prompt.** Events (timestamp, product) arrive with non-decreasing timestamps. Support `add(event)` and `top(k)`, the $k$ most frequent products in the last $W$ time units (ties by product id).

**Reasoning.** A deque of events in time order and a counter of current frequencies; on each call, evict events older than the window from the left and decrement their counts. `top(k)` with `heapq.nsmallest(k, ...)` over the counter costs $O(d\log k)$ for $d$ distinct products in the window. If `top` is called far more often than products change, maintain buckets of products by count (like the LFU structure below) to answer in $O(k)$. The discussion of which operation dominates is the point.

```python
def peak_usage(requests):
    events = sorted([(s, u) for s, e, u in requests] + [(e, -u) for s, e, u in requests])
    cur = peak = 0
    for _, d in events: cur += d; peak = max(peak, cur)
    return peak

class Locker:
    def __init__(self, lid, size): self.id, self.size, self.occupant = lid, size, None
class AllocationPolicy(Protocol):
    def choose(self, lockers, package_size): ...
class FirstFit:
    def choose(self, lockers, size):
        return next((l for l in lockers if l.occupant is None and l.size >= size), None)
class BestFit:
    def choose(self, lockers, size):
        free = [l for l in lockers if l.occupant is None and l.size >= size]
        return min(free, key=lambda l: (l.size, l.id), default=None)
class LockerService:
    def __init__(self, sizes, policy, ttl, clock):
        self.lockers = [Locker(i, s) for i, s in enumerate(sizes)]; self.policy = policy; self.ttl = ttl; self.clock = clock
        self.by_code = {}; self.expiry = []; self._codes = random.Random(7)
    def allocate(self, package_id, size):
        locker = self.policy.choose(self.lockers, size)
        if locker is None: return None
        code = f"{self._codes.getrandbits(40):010x}"
        while code in self.by_code: code = f"{self._codes.getrandbits(40):010x}"
        locker.occupant = package_id; self.by_code[code] = locker
        heapq.heappush(self.expiry, (self.clock() + self.ttl, code)); return code
    def pickup(self, code):
        locker = self.by_code.pop(code, None)
        if locker is None: return None
        pkg, locker.occupant = locker.occupant, None; return pkg
    def expire(self):
        released = []
        while self.expiry and self.expiry[0][0] <= self.clock():
            _, code = heapq.heappop(self.expiry)
            if code in self.by_code: released.append(self.pickup(code))
        return released

def plan_reservation(batches, q, policy):
    order = sorted(batches, key=(lambda b: b["arrival"]) if policy == "fifo" else (lambda b: (b["expiry"], b["arrival"])))
    plan = []
    for b in order:
        if q == 0: break
        take = min(q, b["qty"])
        if take: plan.append((b["id"], take)); q -= take
    return plan if q == 0 else None
def reserve(batches, q, policy):
    plan = plan_reservation(batches, q, policy)
    if plan is None: return False
    by_id = {b["id"]: b for b in batches}
    for bid, take in plan: by_id[bid]["qty"] -= take
    return True

class WindowTop:
    def __init__(self, W): self.W = W; self.events = deque(); self.cnt = Counter()
    def add(self, ts, product): self.events.append((ts, product)); self.cnt[product] += 1; self._evict(ts)
    def _evict(self, now):
        while self.events and self.events[0][0] <= now - self.W:
            _, p = self.events.popleft(); self.cnt[p] -= 1
            if not self.cnt[p]: del self.cnt[p]
    def top(self, k, now):
        self._evict(now); return [p for _, p in heapq.nsmallest(k, ((-c, p) for p, c in self.cnt.items()))]

for _ in range(300):
    reqs = []
    for _ in range(rng.randint(0, 8)):
        s = rng.randint(0, 10); reqs.append((s, s + rng.randint(1, 5), rng.randint(1, 5)))
    assert peak_usage(reqs) == max([sum(u for s, e, u in reqs if s <= t < e) for t in range(0, 20)], default=0)
assert peak_usage([(0, 5, 10), (5, 9, 10)]) == 10          # back-to-back requests do not overlap
now = [0]; svc = LockerService([3, 1, 2], FirstFit(), ttl=10, clock=lambda: now[0])
c1 = svc.allocate("p1", 1); assert svc.by_code[c1].size == 3            # first fit takes the first adequate locker
svc2 = LockerService([3, 1, 2], BestFit(), ttl=10, clock=lambda: now[0])
c2 = svc2.allocate("p1", 1); assert svc2.by_code[c2].size == 1          # best fit takes the smallest adequate one
assert svc2.allocate("p2", 4) is None and svc2.pickup(c2) == "p1" and svc2.pickup(c2) is None
c3 = svc2.allocate("p3", 2); now[0] = 11; assert svc2.expire() == ["p3"] and all(l.occupant is None for l in svc2.lockers)
for _ in range(300):
    batches = [{"id": i, "arrival": i, "expiry": rng.randint(0, 5), "qty": rng.randint(0, 4)} for i in range(rng.randint(0, 5))]
    before = [dict(b) for b in batches]; q = rng.randint(0, 10); pol = rng.choice(["fifo", "expiry"])
    ok = reserve(batches, q, pol)
    assert ok == (sum(b["qty"] for b in before) >= q)
    if not ok: assert batches == before
    else: assert sum(b["qty"] for b in before) - sum(b["qty"] for b in batches) == q
b2 = [{"id": "old", "arrival": 0, "expiry": 9, "qty": 5}, {"id": "new", "arrival": 1, "expiry": 2, "qty": 5}]
assert plan_reservation(b2, 3, "fifo") == [("old", 3)] and plan_reservation(b2, 3, "expiry") == [("new", 3)]
for _ in range(100):
    W = rng.randint(1, 5); wt = WindowTop(W); hist = []; ts = 0
    for _ in range(40):
        ts += rng.randint(0, 2); p = rng.choice("abcd"); wt.add(ts, p); hist.append((ts, p))
        k = rng.randint(1, 3)
        live = Counter(q_ for t_, q_ in hist if t_ > ts - W)
        assert wt.top(k, ts) == [p_ for _, p_ in sorted((-c, p_) for p_, c in live.items())[:k]]
print("Amazon-style mocks pass")
```

### Follow-up on a moving window with replayed events

**Prompt.** A product feed counts one click per event. Each delivery contains an event ID, a product and a timestamp. Deliveries are in timestamp order, although a delivery may repeat an earlier ID. Include deliveries through time $t$, and report the counts in the trailing five-second window $(t-5,t]$. Assume a replay keeps the original event ID and arrives before the record of that ID is discarded.

An event for product A at time 1 arrives twice. A second event, for B, arrives at time 4. At time 4, both events are in the window and A and B have one each. At time 6, the left endpoint is 1, so A expires and B remains. Store active events in a queue ordered by timestamp. Keep a set of their IDs to ignore replayed deliveries and a dictionary of counts by product. A clock advance removes expired events from the front and decrements their product counts. The half-open boundary means an event exactly five seconds old is removed.

```python
from collections import Counter, deque

def active_click_counts(events, now, width):
    if width <= 0:
        raise ValueError("the window width must be positive")
    live = deque()
    active_ids = set()
    counts = Counter()

    def expire(time):
        while live and live[0][0] <= time - width:
            _, product, event_id = live.popleft()
            active_ids.remove(event_id)
            counts[product] -= 1
            if counts[product] == 0:
                del counts[product]

    for time, product, event_id in events:
        if time > now:
            break
        expire(time)
        if event_id not in active_ids:
            active_ids.add(event_id)
            live.append((time, product, event_id))
            counts[product] += 1
    expire(now)
    return dict(counts)

deliveries = [(1, "A", "click1"), (1, "A", "click1"), (4, "B", "click2")]
assert active_click_counts(deliveries, 4, 5) == {"A": 1, "B": 1}
assert active_click_counts(deliveries, 6, 5) == {"B": 1}
assert active_click_counts(deliveries, 9, 5) == {}
assert active_click_counts(deliveries, 2, 5) == {"A": 1}
```

Each accepted event enters and leaves the queue once, so the total expected work is linear in deliveries under the ordinary dictionary assumptions. In a long-running system keep the queue between requests. Ask what should happen when events arrive out of timestamp order or when a duplicate arrives after the original ID has expired. Either change breaks the stated clock or retention contract and requires a different admission or reconciliation policy.

## G-Research-style algorithmic mocks

Quantitative firms are reported to emphasize algorithmic depth, mathematical reasoning and code quality, sometimes with a code-review or refactoring exercise (Chapter 103).

### Mock GR-1: maximum subarray sum under point updates

**Prompt.** Maintain an array of $n\le2\times10^5$ integers under $q\le2\times10^5$ point updates; after each update, report the maximum subarray sum of the whole array.

**Reasoning.** Re-running Kadane per update is $O(nq)\approx4\times10^{10}$. A segment tree whose nodes store (total, best prefix, best suffix, best subarray) combines adjacent intervals in $O(1)$ (Chapter 124), so each update recomputes $O(\log n)$ nodes and the root holds the answer. The interviewer will ask for the combine rule and why it is associative but not commutative.

### Mock GR-2: closest subset sum

**Prompt.** Given at most 40 integers (possibly negative) and a target $T$, return a subset whose sum is closest to $T$.

**Reasoning.** Meet in the middle (Chapter 127): enumerate the $2^{20}$ subset sums of each half, sort the right half's sums, and for each left sum $x$ binary-search for $T-x$, inspecting the insertion point and its predecessor. Keep masks for reconstruction. $O(2^{n/2}n)$.

### Mock GR-3: a refactoring round

**Prompt.** A legacy function parses a transaction line, computes a fee with nested conditionals, mutates a global ledger, logs, and writes to a database through a connection it opens itself. Add a new fee rule (a discount for transactions above a threshold for premium accounts) and unit-test it.

**Reasoning.** The strong response does not rewrite everything. First **characterize** the current behaviour with tests (golden examples of inputs and fees). Then extract the fee computation into a pure function of (amount, account type, currency), inject the storage and logging dependencies so that tests can use fakes, and express fee rules as a list of small callables applied in order, so that the new rule is one added function with its own test. The laboratory shows a legacy fee function and its refactored equivalent, checked to agree on random inputs before the new rule is added.

### Mock GR-4: online inversion count

**Prompt.** Values in $[0,10^6]$ arrive one at a time; after each, report the number of inversions so far.

**Reasoning.** The new value $x$ creates one inversion with every earlier value greater than $x$: a Fenwick tree of counts over values answers "how many earlier values exceed $x$" in $O(\log V)$. Without the value bound, compress offline, or use an order-statistic structure online.

### Mock GR-5: reviewing a deceptively quadratic parser

**Prompt.** A tokenizer repeatedly executes `buffer = buffer[1:]` to consume characters. It passes all tests but is slow on megabyte inputs. Explain and fix it without changing the tokens it produces.

**Answer.** Slicing copies the remaining string, so consuming $n$ characters one at a time copies $n+(n-1)+\dots\approx n^2/2$ characters: quadratic time hidden in a line that looks constant. Keep an index into the unchanged string instead, and slice only when emitting a token. Prove equivalence with a differential test on random inputs and demonstrate the scaling with a timing measurement at two input sizes: doubling the input should roughly quadruple the old version's time and double the new one's.

```python
class MaxSubarrayTree:
    def __init__(self, a):
        self.n = len(a); self.t = [None] * (2 * self.n)
        for i, v in enumerate(a): self.t[self.n + i] = (v, v, v, v)
        for i in range(self.n - 1, 0, -1): self.t[i] = self._comb(self.t[2 * i], self.t[2 * i + 1])
    @staticmethod
    def _comb(L, R):
        if L is None: return R
        if R is None: return L
        return (L[0] + R[0], max(L[1], L[0] + R[1]), max(R[2], R[0] + L[2]), max(L[3], R[3], L[2] + R[1]))
    def update(self, i, v):
        i += self.n; self.t[i] = (v, v, v, v); i >>= 1
        while i: self.t[i] = self._comb(self.t[2 * i], self.t[2 * i + 1]); i >>= 1
    def best(self):
        resl = resr = None; l, r = self.n, 2 * self.n         # combine leaves in order (works for any n)
        while l < r:
            if l & 1: resl = self._comb(resl, self.t[l]); l += 1
            if r & 1: r -= 1; resr = self._comb(self.t[r], resr)
            l >>= 1; r >>= 1
        return self._comb(resl, resr)[3]

def closest_subset_sum(a, T):
    h = len(a) // 2
    def sums(part):
        out = [(0, 0)]
        for i, x in enumerate(part): out += [(s + x, m | 1 << i) for s, m in out]
        return out
    L, R = sums(a[:h]), sorted(sums(a[h:])); rs = [s for s, _ in R]; best = None
    for s, m in L:
        k = bisect.bisect_left(rs, T - s)
        for j in (k - 1, k):
            if 0 <= j < len(R):
                tot = s + R[j][0]
                if best is None or abs(tot - T) < abs(best[0] - T): best = (tot, m, R[j][1])
    return best[0], [i for i in range(h) if best[1] >> i & 1] + [h + i for i in range(len(a) - h) if best[2] >> i & 1]

LEDGER = []
def legacy_fee(line):                                      # characterized behaviour, side effects removed for the test
    amount_s, acct, cur = line.split(",")
    amount = float(amount_s)
    if cur == "EUR":
        if acct == "premium": fee = amount * 0.005 if amount > 100 else 0.5
        else: fee = amount * 0.01 if amount > 100 else 1.0
    else:
        if acct == "premium": fee = amount * 0.007 + 0.2
        else: fee = amount * 0.012 + 0.3
    return round(fee, 2)

def base_fee(amount, acct, cur):
    rates = {("EUR", "premium"): (0.005, 0.5), ("EUR", "standard"): (0.01, 1.0)}
    if cur == "EUR":
        rate, flat = rates[(cur, acct)]
        return amount * rate if amount > 100 else flat
    return amount * (0.007 if acct == "premium" else 0.012) + (0.2 if acct == "premium" else 0.3)
def premium_large_discount(amount, acct, cur, fee):        # the new rule, one function with its own test
    return fee * 0.8 if acct == "premium" and amount > 1000 else fee
def compute_fee(amount, acct, cur, rules=()):
    fee = base_fee(amount, acct, cur)
    for rule in rules: fee = rule(amount, acct, cur, fee)
    return round(fee, 2)
class Processor:
    def __init__(self, store, log, rules=()): self.store, self.log, self.rules = store, log, rules
    def process(self, line):
        amount_s, acct, cur = line.split(","); fee = compute_fee(float(amount_s), acct, cur, self.rules)
        self.store.append((line, fee)); self.log(f"processed {line} fee={fee}"); return fee

for _ in range(2000):
    line = f"{rng.choice([5, 50, 100, 100.5, 250, 999, 1500, 20000])},{rng.choice(['premium', 'standard'])},{rng.choice(['EUR', 'USD'])}"
    amount, acct, cur = line.split(",")
    assert legacy_fee(line) == compute_fee(float(amount), acct, cur)          # refactor preserves behaviour
store, logs = [], []
p = Processor(store, logs.append, rules=[premium_large_discount])
assert p.process("2000,premium,EUR") == 8.0 and p.process("2000,standard,EUR") == 20.0 and len(store) == 2 and len(logs) == 2

class InversionCounter:
    def __init__(self, V): self.V = V; self.t = [0] * (V + 2); self.seen = 0; self.total = 0
    def add(self, x):
        i, le = x + 1, 0
        while i > 0: le += self.t[i]; i -= i & -i
        self.total += self.seen - le; self.seen += 1
        i = x + 1
        while i <= self.V + 1: self.t[i] += 1; i += i & -i
        return self.total

def tokenize_slow(s):
    out, buf = [], s
    while buf:
        if buf[0].isdigit():
            j = 0
            while j < len(buf) and buf[j].isdigit(): j += 1
            out.append(buf[:j])
            for _ in range(j): buf = buf[1:]                 # the quadratic line, character by character
        else:
            if not buf[0].isspace(): out.append(buf[0])
            buf = buf[1:]
    return out
def tokenize_fast(s):
    out, i = [], 0
    while i < len(s):
        if s[i].isdigit():
            j = i
            while j < len(s) and s[j].isdigit(): j += 1
            out.append(s[i:j]); i = j
        else:
            if not s[i].isspace(): out.append(s[i])
            i += 1
    return out

for _ in range(150):
    a = [rng.randint(-10, 10) for _ in range(rng.randint(1, 20))]; st = MaxSubarrayTree(a)
    for _ in range(20):
        i = rng.randrange(len(a)); a[i] = rng.randint(-10, 10); st.update(i, a[i])
        assert st.best() == max(sum(a[l:r]) for l in range(len(a)) for r in range(l + 1, len(a) + 1))
for _ in range(150):
    a = [rng.randint(-30, 30) for _ in range(rng.randint(0, 12))]; T = rng.randint(-60, 60)
    tot, idx = closest_subset_sum(a, T)
    assert sum(a[i] for i in idx) == tot
    assert abs(tot - T) == min(abs(sum(c) - T) for r in range(len(a) + 1) for c in itertools.combinations(a, r))
for _ in range(100):
    ic = InversionCounter(50); seq = []
    for _ in range(30):
        x = rng.randint(0, 50); seq.append(x)
        assert ic.add(x) == sum(seq[i] > seq[j] for i in range(len(seq)) for j in range(i + 1, len(seq)))
for _ in range(200):
    s = "".join(rng.choice("12 +x") for _ in range(rng.randint(0, 30)))
    assert tokenize_slow(s) == tokenize_fast(s)
def timed(f, s):
    t0 = time.perf_counter(); f(s); return time.perf_counter() - t0
small, large = "1" * 20000 + " +", "1" * 40000 + " +"
slow_ratio = timed(tokenize_slow, large) / timed(tokenize_slow, small)
fast_ratio = timed(tokenize_fast, large) / timed(tokenize_fast, small)
print(f"G-Research-style mocks pass; doubling the input multiplied time by {slow_ratio:.1f} (slicing) and {fast_ratio:.1f} (index)")
```

## Bending Spoons-style problem-solving mocks

Bending Spoons' process is reported to emphasize problem solving and reasoning, including puzzle-like and modelling questions alongside coding (Chapter 103). The mocks below mix a coding problem with open modelling discussions.

### Mock BS-1: the longest stable window of frames

**Prompt.** Frame sharpness scores arrive in order. A contiguous segment is stable if its maximum minus its minimum is at most $d$. Return the longest stable segment.

**Reasoning.** Stability is monotone under shrinking, so a sliding window works if the window's maximum and minimum are available in amortized $O(1)$: two monotonic deques (decreasing for the maximum, increasing for the minimum, Chapter 112). Extend the right end; while unstable, advance the left end and drop deque fronts that fall out of the window. $O(n)$.

### Mock BS-2: a campaign cooldown planner

**Prompt.** Each day offers one campaign with a value and a category. Running a campaign of category $c$ forbids running category $c$ again for the next $\text{cooldown}[c]$ days. Choose campaigns to maximize total value.

**Discussion.** The statement invites a state that remembers the last day of every category, which is exponential in the number of categories. The key observation is that, with one campaign offered per day, categories do **not** interact: "at most one campaign per day" is automatic, and each category's constraint involves only its own days. So the problem splits into independent problems, one per category, each a weighted selection with a minimum gap: `best[i] = max(best[i-1], value_i + best[j])` where $j$ is the last earlier day of the same category at least $\text{cooldown}+1$ days before, found by binary search. $O(n\log n)$. The interviewer then changes the rules: *several campaigns are offered per day and at most one may run*. Now categories interact through the daily choice, and the state must include the remaining cooldown of each category: feasible when categories and cooldowns are small ($`\prod_c(\text{cooldown}_c+1)`$ states per day), otherwise an ILP or a heuristic. Recognizing when a constraint decouples the problem is the skill being tested.

### Mock BS-3: searching with one lie

**Prompt.** A hidden integer $x$ is in $[1,N]$. You may ask "is $x\le t$?" and the responder may lie at most once during the whole interaction. Design a strategy and compare the number of questions with ordinary binary search.

**Reasoning.** Without lies, $\lceil\log_2N\rceil$ questions suffice and are necessary. With one lie, a counting bound gives a lower bound: for each $x$ the responder has $q+1$ possible behaviours over $q$ questions (no lie, or a lie at one of the $q$ positions), and different (value, behaviour) pairs must lead to different answer sequences, of which there are $2^q$; hence $N(q+1)\le2^q$, so $q\ge\log_2N+\log_2(q+1)$, about $\log_2N+\log_2\log_2N$. A simple strategy asks each binary-search question until two answers agree (at most three times per question, and only once can the third be needed), costing $2\lceil\log_2N\rceil+1$. A near-optimal adaptive strategy (Berlekamp's volume method) keeps, for each candidate value, the number of lies it would require (0 or 1), defines the **volume** of a state with $r$ questions remaining as $\sum_{\text{lies}=0}(r+1)+\sum_{\text{lies}=1}1$ (the number of responder behaviours still possible), and chooses the threshold that splits the volume most evenly. The laboratory verifies the volume strategy exhaustively for all $x$ and lie positions and compares its worst case with the counting bound.

### Mock BS-4: identifying the period of a machine

**Prompt.** A machine outputs an infinite binary sequence that is periodic with an unknown minimal period $p\le P$. You may observe positions. How many consecutive observations from the start suffice to determine $p$, and what can never be determined?

**Reasoning.** Observe the prefix of length $L$ and take its smallest period (computed with the prefix function, Chapter 122). For $P\ge2$, if $L\ge2P-2$, this equals the true minimal period $p$. The prefix certainly has period $p$, so its smallest period is at most $p$. Suppose it also had a period $q< p$. By the **Fine–Wilf theorem**, a string with periods $p$ and $q$ and length at least $p+q-\gcd(p,q)$ also has period $g=\gcd(p,q)$. Since $p\ne q$ and both are at most $P$, $p+q-\gcd(p,q)\le(2P-1)-1=2P-2\le L$, so the prefix has period $g$; as $g$ divides $p$ and the prefix contains a full period, the whole infinite sequence has period $g< p$, contradicting minimality. The bound is tight: the laboratory finds, by brute force over all primitive patterns for $P\le7$, that the shortest prefix length that always determines the period is exactly $2P-2$ (a first draft of this section claimed $2P-1$, which suffices but is one more than necessary; the brute force corrected it). What cannot be determined without the bound $P$: any finite prefix is consistent with a longer period (the prefix itself followed by anything), so the bound is essential.

```python
def longest_stable(a, d):
    mx, mn, l, best = deque(), deque(), 0, (0, 0, -1)
    for r, x in enumerate(a):
        while mx and a[mx[-1]] <= x: mx.pop()
        while mn and a[mn[-1]] >= x: mn.pop()
        mx.append(r); mn.append(r)
        while a[mx[0]] - a[mn[0]] > d:
            l += 1
            if mx[0] < l: mx.popleft()
            if mn[0] < l: mn.popleft()
        if r - l + 1 > best[0]: best = (r - l + 1, l, r)
    return best

def campaign_plan(days, cooldown):
    """days: list of (value, category); one campaign offered per day."""
    total = 0
    by_cat = defaultdict(list)
    for i, (v, c) in enumerate(days): by_cat[c].append((i, v))
    for c, items in by_cat.items():
        idx = [i for i, _ in items]; best = [0] * (len(items) + 1)
        for k, (i, v) in enumerate(items, 1):
            j = bisect.bisect_right(idx, i - cooldown[c] - 1, 0, k - 1)
            best[k] = max(best[k - 1], v + best[j])
        total += best[-1]
    return total

def lie_search(N, ask):
    """Volume strategy for 'is x <= t?' with at most one lie. ask(t) returns the (possibly false) answer."""
    state = {v: 0 for v in range(1, N + 1)}; asked = 0
    def volume(st, r): return sum((r + 1) if l == 0 else 1 for l in st.values())
    r = 0
    while N * (r + 1) > 2 ** r: r += 1                       # questions budget from the counting bound
    r += 2
    while len({v for v in state}) > 1:
        best_t, best_v = None, None
        for t in range(1, N):
            yes = {v: l + (v > t) for v, l in state.items() if l + (v > t) <= 1}
            no = {v: l + (v <= t) for v, l in state.items() if l + (v <= t) <= 1}
            m = max(volume(yes, r - 1), volume(no, r - 1))
            if best_v is None or m < best_v: best_t, best_v = t, m
        ans = ask(best_t); asked += 1; r -= 1
        state = {v: l + ((v > best_t) if ans else (v <= best_t)) for v, l in state.items()}
        state = {v: l for v, l in state.items() if l <= 1}
    return next(iter(state)), asked

def min_period(s):
    pi = [0] * len(s)
    for i in range(1, len(s)):
        k = pi[i - 1]
        while k and s[i] != s[k]: k = pi[k - 1]
        pi[i] = k + (s[i] == s[k])
    return len(s) - pi[-1] if s else 0

for _ in range(300):
    a = [rng.randint(0, 9) for _ in range(rng.randint(1, 15))]; d = rng.randint(0, 4)
    L, l, r = longest_stable(a, d)
    assert L == max(j - i for i in range(len(a)) for j in range(i + 1, len(a) + 1) if max(a[i:j]) - min(a[i:j]) <= d)
    assert max(a[l:r + 1]) - min(a[l:r + 1]) <= d and r - l + 1 == L
for _ in range(300):
    days = [(rng.randint(0, 9), rng.choice("xy")) for _ in range(rng.randint(0, 9))]; cd = {"x": rng.randint(0, 2), "y": rng.randint(0, 2)}
    best = 0
    for mask in range(1 << len(days)):
        chosen = [i for i in range(len(days)) if mask >> i & 1]
        if all(not (days[i][1] == days[j][1] and j - i <= cd[days[i][1]]) for i in chosen for j in chosen if i < j):
            best = max(best, sum(days[i][0] for i in chosen))
    assert campaign_plan(days, cd) == best

worst = {}
for N in (2, 5, 8, 16, 24):
    for x in range(1, N + 1):
        for lie_at in [None] + list(range(12)):
            counter = [0]
            def ask(t):
                truth = x <= t; i = counter[0]; counter[0] += 1
                return (not truth) if i == lie_at else truth
            found, asked = lie_search(N, ask)
            assert found == x
            worst[N] = max(worst.get(N, 0), asked)
bounds = {N: next(q for q in range(1, 40) if N * (q + 1) <= 2 ** q) for N in worst}
assert all(worst[N] >= bounds[N] for N in worst)

shortest = {}
for P in range(1, 8):
    seqs = []
    for p in range(1, P + 1):
        for bits in itertools.product("01", repeat=p):
            pat = "".join(bits)
            if min_period(pat * 4) == p: seqs.append((p, pat))          # primitive patterns only
    for L in range(1, 3 * P):
        prefixes = {}
        ok = True
        for p, pat in seqs:
            pre = (pat * (L // p + 2))[:L]
            if pre in prefixes and prefixes[pre] != p: ok = False; break
            prefixes[pre] = p
        if ok: shortest[P] = L; break
    for p, pat in seqs:
        L = max(1, 2 * P - 2)
        assert min_period((pat * (2 * P))[:L]) == p             # Fine-Wilf: 2P - 2 always suffices
    assert shortest[P] == max(1, 2 * P - 2)                     # and it is the shortest that does
print("Bending Spoons-style mocks pass; one-lie search worst case vs counting bound:",
      {N: (worst[N], bounds[N]) for N in worst}, "; shortest determining prefix by P:", shortest)
```

### A follow-up when the input no longer fits in memory

You have just solved a mock that returns the ten most frequent strings in a finite list. Your interviewer now says that the input is a one-shot iterator with billions of strings and millions of distinct values. First ask whether the answer must be exact and whether local disk is available. If it must be exact, a heap of ten partial counts cannot recover a string evicted early that becomes frequent later. An external count table or disk partitions can preserve exact counts. If approximate results are acceptable, clarify whether the guarantee concerns a minimum frequency, an error in the count or the exact ordering of the top ten. Test a late heavy hitter and a tie at the cutoff. Score this part on whether your revised storage assumptions match your revised correctness argument.

## A mixed four-round loop

This loop combines four rounds as one company might in an onsite day; run it in one sitting with short breaks.

**Round 1: the longest substring with every character at most $k$ times.** A variable sliding window with a frequency map: the condition is monotone under shrinking (removing characters cannot create a violation), so each pointer only moves forward. $O(n)$.

**Round 2: minimum edge reversals to reach $t$ from $s$.** Model each directed edge $u\to v$ as a 0-cost move from $u$ to $v$ and a 1-cost move from $v$ to $u$ (traversing it backwards means reversing it). 0–1 BFS with a deque, $O(V+E)$ (Chapter 116).

**Round 3: an LFU cache with LRU tie-breaking in $O(1)$.** A dictionary from key to (value, frequency), a dictionary from frequency to an ordered dictionary of keys in recency order, and the current minimum frequency. On access, move the key from its frequency bucket to the next; if the old bucket was the minimum and is now empty, increment the minimum. On insertion of a new key at capacity, evict the oldest key in the minimum bucket, then insert the new key with frequency 1 and set the minimum to 1. Every operation is $O(1)$.

**Round 4: prove the interval-scheduling greedy.** By exchange (Chapter 121): the earliest-finishing interval can replace the first interval of any optimal solution without creating an overlap, and induction on the remaining intervals completes the proof. The interviewer is checking that the candidate can explain *why*, not only name the pattern.

```python
def longest_k_bounded(s, k):
    cnt, l, best = Counter(), 0, 0
    for r, ch in enumerate(s):
        cnt[ch] += 1
        while cnt[ch] > k: cnt[s[l]] -= 1; l += 1
        best = max(best, r - l + 1)
    return best

def min_reversals(n, edges, s, t):
    adj = defaultdict(list)
    for u, v in edges: adj[u].append((v, 0)); adj[v].append((u, 1))
    dist = [math.inf] * n; dist[s] = 0; dq = deque([s])
    while dq:
        u = dq.popleft()
        for v, w in adj[u]:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w; (dq.appendleft if w == 0 else dq.append)(v)
    return dist[t]

class LFUCache:
    def __init__(self, cap): self.cap = cap; self.kv = {}; self.freq = defaultdict(OrderedDict); self.minf = 0
    def _touch(self, k):
        v, f = self.kv[k]; del self.freq[f][k]
        if not self.freq[f]:
            del self.freq[f]
            if self.minf == f: self.minf += 1
        self.kv[k] = (v, f + 1); self.freq[f + 1][k] = None
    def get(self, k):
        if k not in self.kv: return -1
        self._touch(k); return self.kv[k][0]
    def put(self, k, v):
        if self.cap == 0: return
        if k in self.kv: self.kv[k] = (v, self.kv[k][1]); self._touch(k); return
        if len(self.kv) >= self.cap:
            old, _ = self.freq[self.minf].popitem(last=False)
            if not self.freq[self.minf]: del self.freq[self.minf]
            del self.kv[old]
        self.kv[k] = (v, 1); self.freq[1][k] = None; self.minf = 1

for _ in range(300):
    s = "".join(rng.choice("abc") for _ in range(rng.randint(0, 15))); k = rng.randint(1, 3)
    assert longest_k_bounded(s, k) == max([j - i for i in range(len(s) + 1) for j in range(i, len(s) + 1)
                                           if all(v <= k for v in Counter(s[i:j]).values())])
for _ in range(200):
    n = rng.randint(2, 7); edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(0, 10))]
    best = math.inf
    for mask in range(1 << len(edges)):                    # brute force over sets of reversed edges
        g = defaultdict(list)
        for i, (u, v) in enumerate(edges):
            if mask >> i & 1: g[v].append(u)
            else: g[u].append(v)
        seen = {0}; st = [0]
        while st:
            x = st.pop()
            for y in g[x]:
                if y not in seen: seen.add(y); st.append(y)
        if n - 1 in seen: best = min(best, bin(mask).count("1"))
    assert min_reversals(n, edges, 0, n - 1) == best
for _ in range(200):
    cap = rng.randint(0, 3); lfu = LFUCache(cap); ref = {}; clock = 0     # ref: key -> [value, freq, last_use]
    for _ in range(60):
        clock += 1; k = rng.randint(0, 5)
        if rng.random() < 0.5:
            want = -1
            if k in ref: ref[k][1] += 1; ref[k][2] = clock; want = ref[k][0]
            assert lfu.get(k) == want
        else:
            v = rng.randint(0, 99); lfu.put(k, v)
            if cap == 0: continue
            if k in ref: ref[k] = [v, ref[k][1] + 1, clock]
            else:
                if len(ref) >= cap:
                    victim = min(ref, key=lambda x: (ref[x][1], ref[x][2])); del ref[victim]
                ref[k] = [v, 1, clock]
        assert {k_: v_[0] for k_, v_ in ref.items()} == {k_: v_[0] for k_, v_ in lfu.kv.items()}
print("mixed loop passes")
```

## Cross-company loop: research engineer

**Problem RE-1: dynamic dependency impact.** A static DAG of derived artifacts with up to $10^6$ edges; `invalidate(x)` marks everything reachable from $x$ as invalid and returns how many artifacts became newly invalid. Invalidation is monotone: once invalid, always invalid. A DFS from each query repeats work, but monotonicity means a DFS can stop at already-invalid nodes, so every node and edge is processed at most once over all queries: $O(V+E)$ total, amortized. The follow-up "and now artifacts can be repaired" breaks monotonicity; then the discussion turns to recomputation per query, or to versioning (an artifact is valid if its version is at least the maximum version of its inputs).

**Problem RE-2: code review under changed assumptions.** A teammate uses Dijkstra on a graph where one promotional edge per path may be taken at a discount of 5, which can make its cost negative. Model the promotion as state (vertex, used): the expanded graph contains negative edges, so plain Dijkstra is invalid. But the negative edges only go from layer 0 to layer 1, and each layer has non-negative edges, so the graph has no negative cycle and a two-phase method works: Dijkstra in layer 0, then initialize layer 1 with $`\min_u(\text{dist}_0(u)+w(u,v)-5)`$ over discounted edges, and run Dijkstra in layer 1 from those (possibly negative) initial values. Dijkstra is correct with arbitrary initial values as long as the edges it relaxes are non-negative. Bellman–Ford on the expanded graph is the simple, slower alternative; the review should state both and the reason.

**Problem RE-3: testing an LRU cache.** A strong answer covers semantic examples, capacities 0 and 1, overwriting an existing key (which must refresh recency), repeated reads, eviction order, an invariant check between the hash map and the linked list after each operation, and randomized differential testing against a simple reference (an ordered dictionary or a list), as every laboratory in this chapter does. If concurrency is in scope, first define whether operations are atomic, then discuss locking.

```python
class Invalidator:
    def __init__(self, n, edges):
        self.adj = defaultdict(list); self.bad = [False] * n
        for u, v in edges: self.adj[u].append(v)
    def invalidate(self, x):
        if self.bad[x]: return 0
        self.bad[x] = True; st = [x]; count = 1
        while st:
            u = st.pop()
            for v in self.adj[u]:
                if not self.bad[v]: self.bad[v] = True; count += 1; st.append(v)
        return count

def promo_shortest(n, edges, s, disc=5):
    adj = defaultdict(list)
    for u, v, w in edges: adj[u].append((v, w))
    def dijkstra(init):
        dist = dict(init); pq = [(d, v) for v, d in init.items()]; heapq.heapify(pq)
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]: continue
            for v, w in adj[u]:
                if d + w < dist.get(v, math.inf): dist[v] = d + w; heapq.heappush(pq, (d + w, v))
        return dist
    d0 = dijkstra({s: 0}); init1 = {}
    for u, du in d0.items():
        for v, w in adj[u]: init1[v] = min(init1.get(v, math.inf), du + w - disc)
    d1 = dijkstra(init1) if init1 else {}
    return {v: min(d0.get(v, math.inf), d1.get(v, math.inf)) for v in range(n)}

for _ in range(200):
    n = rng.randint(1, 10); edges = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < 0.3]
    inv = Invalidator(n, edges); bad = set()
    for _ in range(5):
        x = rng.randrange(n); reach = {x}; st = [x]
        while st:
            u = st.pop()
            for a, b in edges:
                if a == u and b not in reach: reach.add(b); st.append(b)
        assert inv.invalidate(x) == len(reach - bad); bad |= reach
for _ in range(200):
    n = rng.randint(1, 7); edges = [(rng.randrange(n), rng.randrange(n), rng.randint(0, 8)) for _ in range(rng.randint(0, 12))]
    INF = math.inf; dist = {(0, 0): 0}                       # Bellman-Ford on the expanded graph
    for _ in range(2 * n + 1):
        for u, v, w in edges:
            for used in (0, 1):
                if dist.get((u, used), INF) + w < dist.get((v, used), INF): dist[(v, used)] = dist[(u, used)] + w
            if dist.get((u, 0), INF) + w - 5 < dist.get((v, 1), INF): dist[(v, 1)] = dist[(u, 0)] + w - 5
    got = promo_shortest(n, edges, 0)
    assert all(got[v] == min(dist.get((v, 0), INF), dist.get((v, 1), INF)) for v in range(n))
print("research-engineer loop passes")
```

## Cross-company loop: quantitative and product engineering

**Problem Q-1: a biased sample of users.** Sampling an active session uniformly and taking its owner does not sample users uniformly: a user with $k$ sessions is $k$ times as likely to be chosen (size-biased sampling, the mechanism behind the friendship paradox). To sample users uniformly from a stream of sessions in which user ids repeat, keep the user whose id has the smallest value under a random hash function: every distinct user is equally likely to hold the minimum, regardless of how many sessions it has, and memory is $O(1)$. (Reservoir sampling over sessions would inherit the size bias.) The laboratory measures both.

**Problem Q-2: a leaderboard under frequent updates.** Support `update(id, score)` and `top(k)`. A heap handles the maximum but not arbitrary score changes without lazy duplicates. Options: an ordered structure keyed by (−score, id) with a dictionary from id to current score (a bucketed sorted list in Python, Chapter 124), giving $O(\log n)$ updates and $O(k)$ top queries; a Fenwick tree over a bounded score range, which also answers "rank of player $x$"; or lazy heaps when `top` is rare. The right choice depends on the ratio of updates to queries and on the score domain, and saying so is the answer.

**Problem Q-3: explain the proof, not the pattern name.** The interviewer asks why the interval-scheduling greedy is correct and rejects "because it is the greedy pattern". The exchange argument of Round 4 above is the expected answer, followed by the counterexample showing why "shortest interval first" fails.

```python
import hashlib
def h32(x, seed):                                         # a random-looking hash keyed by the seed
    return int.from_bytes(hashlib.blake2b(f"{seed}:{x}".encode(), digest_size=4).digest(), "big")
def min_hash_user(sessions, seed):
    return min(sessions, key=lambda u: (h32(u, seed), u))
users = {"heavy": 9, "light1": 1, "light2": 1}
sessions = [u for u, k in users.items() for _ in range(k)]
by_session = Counter(rng.choice(sessions) for _ in range(30000))
by_minhash = Counter(min_hash_user(sessions, seed) for seed in range(30000))
assert by_session["heavy"] / 30000 > 0.7                 # size-biased: about 9/11
assert all(abs(by_minhash[u] / 30000 - 1 / 3) < 0.02 for u in users)

class Leaderboard:
    def __init__(self): self.score = {}; self.order = []      # sorted list of (-score, id)
    def update(self, pid, s):
        if pid in self.score:
            i = bisect.bisect_left(self.order, (-self.score[pid], pid)); self.order.pop(i)
        self.score[pid] = s; bisect.insort(self.order, (-s, pid))
    def top(self, k): return [pid for _, pid in self.order[:k]]
lb, ref = Leaderboard(), {}
for _ in range(3000):
    pid, s = rng.randint(0, 30), rng.randint(0, 100); lb.update(pid, s); ref[pid] = s
    k = rng.randint(1, 5); assert lb.top(k) == [p_ for _, p_ in sorted((-v, p_) for p_, v in ref.items())[:k]]
print("quantitative loop passes; P(heavy user) by session sampling:", round(by_session["heavy"] / 30000, 3),
      "by min-hash:", round(by_minhash["heavy"] / 30000, 3))
```

## What the recorded run shows

Every mock passes its brute-force or reference check in the recorded run. Four measurements are reported because they depend on the machine or on chance, or because they test a bound. Doubling the tokenizer's input multiplied the slicing version's running time by 4.1 and the index-based version's by 2.0, the quadratic and linear scaling the analysis predicts. The one-lie volume strategy, verified exhaustively over every hidden value and every lie position, used at worst 3, 6, 7, 8 and 9 questions for $N=2,5,8,16,24$, against counting lower bounds of 3, 5, 6, 7 and 8: within one question of optimal, while the simple repeat-until-agreement strategy would need up to $2\lceil\log_2N\rceil+1$ (11 for $N=24$). The shortest prefix that always determines a period was 1, 2, 4, 6, 8, 10 and 12 for $P=1..7$, matching $2P-2$ for $P\ge2$. The session-sampling experiment chose the heavy user (9 of 11 sessions) 81.8% of the time, against $9/11\approx81.8$%, while min-hash sampling chose it 33.7% of the time, against $1/3$. The first min-hash version used Python's built-in tuple hash with consecutive integer seeds and was visibly biased; the argument requires a hash that behaves like a random function, which a keyed cryptographic hash provides.

## Theory behind selected mocks

Most mocks above rely on results proved in Chapters 105–127, and their write-ups cite them. Two make claims that deserve a proof here, because interviewers at quantitative firms ask for exactly these follow-ups: why the online inversion count of GR-4 cannot be made faster than logarithmic per element in the comparison model, and why Berlekamp's volume method for searching with one lie (BS-3) is sound and its counting bound necessary.

**Online inversion counting needs $\Omega(\log n)$ comparisons per element.** The mock reports, after each arrival $x_t$, the number $c_t$ of earlier values greater than $x_t$. These numbers determine the sorted order of the input with no further comparisons: $x_t$ is larger than exactly $t-1-c_t$ of its predecessors, so inserting each element at that rank into a list of the elements so far reproduces the sorted order. An online algorithm that makes $o(n\log n)$ comparisons in total would therefore sort by comparisons in $o(n\log n)$, contradicting the decision-tree bound (Chapter 108). So the Fenwick-tree solution is optimal in the comparison model up to a constant factor. With bounded integer values, the word RAM does slightly better: dynamic rank queries can be answered in $O(\log n/\log\log n)$ time (Dietz, 1989), and Fredman and Saks (1989) proved this optimal in the cell-probe model, so no data structure answers the online question in constant time per element.

**Searching with one lie: volume conservation.** In BS-3, a state records for each candidate value how many lies it would require (0 or 1; candidates requiring two are eliminated), and with $r$ questions remaining its **volume** is $V=\sum_{\text{0 lies}}(r+1)+\sum_{\text{1 lie}}1$, the number of (value, lie-pattern) pairs still possible. *Lemma:* for any question, $V=V_\text{yes}+V_\text{no}$, where the right side uses $r-1$ remaining questions. A candidate needing no lie is consistent with one answer (it stays at 0 lies and contributes $r$) and inconsistent with the other (it moves to 1 lie and contributes 1), for a total of $r+1$, its old contribution. A candidate already needing one lie survives in exactly one branch with contribution 1. $\square$ At the end ($r=0$) the questioner knows the value only if the volume is at most 1, and an adversary can always choose the answer with the larger volume, so after $q$ questions the volume is at least $V_0/2^q$. Starting from $V_0=N(q+1)$ (every candidate with no lies), success needs $N(q+1)\le2^q$: the counting bound of the mock, now derived as a property of every strategy. The volume method chooses thresholds that split the volume as evenly as possible, which is why it comes within one or two questions of the bound in the mock's laboratory; Pelc (1987) determined the exact optimum for one lie, and Spencer and Winkler (1992) and Berlekamp's original work treat several lies, where the same conservation law holds with binomial weights.

```python
import random

def t129_online_inversions(stream):
    """Per arrival, the number of earlier values greater than it (a sorted list stands in for a Fenwick tree)."""
    import bisect
    seen, out = [], []
    for x in stream:
        out.append(len(seen) - bisect.bisect_right(seen, x))
        bisect.insort(seen, x)
    return out

def t129_sort_from_counts(stream, counts):
    """Sorting with no comparisons: the counts give each element's rank among its predecessors."""
    order = []
    for t, (x, c) in enumerate(zip(stream, counts)):
        order.insert(t - c, x)                 # t - c earlier elements are smaller
    return order

t129_rng = random.Random(129)
for _ in range(300):
    stream = t129_rng.sample(range(10 ** 6), t129_rng.randint(0, 60))
    assert t129_sort_from_counts(stream, t129_online_inversions(stream)) == sorted(stream)
print('per-arrival inversion counts determine the sorted order on 300 random streams')

def t129_volume(state, remaining):
    """state maps each candidate to the number of lies it needs (0 or 1); candidates needing 2 are dropped."""
    return sum(remaining + 1 if lies == 0 else 1 for lies in state.values())

def t129_answer(state, threshold, says_yes):
    new = {}
    for x, lies in state.items():
        truthful = (x <= threshold) == says_yes
        cost = lies + (0 if truthful else 1)
        if cost <= 1:
            new[x] = cost
    return new

for _ in range(2000):
    n, r = t129_rng.randint(1, 30), t129_rng.randint(1, 12)
    state = {x: t129_rng.randint(0, 1) for x in range(1, n + 1)}
    t = t129_rng.randint(0, n)
    assert t129_volume(state, r) == t129_volume(t129_answer(state, t, True), r - 1) + \
                                    t129_volume(t129_answer(state, t, False), r - 1)
print('volume conservation: each question splits the volume exactly into the volumes of its two answers (2,000 states)')
```

On 300 random streams, the per-arrival counts determine the sorted order exactly, and the volume identity holds for 2,000 random states and thresholds.

## Interview questions with model answers

**"What do interviewers at these companies look for in a coding round beyond a correct answer?"** Clarifying questions that change the solution, a stated complexity target derived from the constraints, readable code with sensible decomposition, tests including edge cases, reasoning about correctness, and graceful handling of changed requirements. The rubric in "How to run a mock" summarizes it.

**"How do you handle a requirement change halfway through?"** Restate the new requirement, identify which part of the current design it breaks, and change the smallest part: often the state (add a dimension), the data structure (from a heap to an ordered set), or the interface (inject a policy). Keep the old tests passing.

**"When should you write a brute force in an interview?"** When the efficient solution is not immediately clear, to anchor correctness; when testing, as a reference; and when the input is small enough that the brute force is the intended solution. Say explicitly that it is a baseline.

## Exercises

**Exercise 129.1.** In Mock OAI-1, why is it correct to keep, for each right-half cost prefix, only the lexicographically best (priority, −cost) subset?

*Solution.* For a fixed left subset, the combined objective is (left priority + right priority, −(left cost + right cost)); the left terms are constants, so the best right subset among those with cost at most $B-c$ is the lexicographically best right subset in that set, which is exactly the prefix best at the largest cost not exceeding $B-c$ (the sets are nested as the cost bound grows).

**Exercise 129.2.** In Mock ANT-2, why does each bucket hold at most one value of the current window?

*Solution.* Two values in the same bucket differ by at most $d$ (bucket width $d+1$). If a second value were placed in an occupied bucket within the window, the algorithm would already have reported a near-duplicate and stopped.

**Exercise 129.3.** In Mock GDM-2, derive the rerooting formula and check it on a path of three nodes $0-1-2$ with unit edges and weights $a=(1,2,3)$.

*Solution.* Moving from $p$ to child $c$ across length $w$: the $A(c)$ weight inside $c$'s subtree gets $w$ closer, the $A_{\text{total}}-A(c)$ outside gets $w$ farther: $\Delta=w(A_{\text{total}}-2A(c))$. Rooted at 0: $\text{cost}(0)=2\cdot1+3\cdot2=8$, $A(1)=5$, $A(2)=3$, total 6. $\text{cost}(1)=8+1\cdot(6-10)=4$ (direct: $1\cdot1+3\cdot1=4$). $\text{cost}(2)=4+(6-6)=4$ (direct: $1\cdot2+2\cdot1=4$).

```python
assert reroot_costs(3, [(0, 1, 1), (1, 2, 1)], [1, 2, 3]) == [8, 4, 4]
```

**Exercise 129.4.** In Mock AMZ-1, give the input on which processing start events before end events at equal times produces a wrong answer.

*Solution.* Requests $[0,5)$ and $[5,9)$, each using the full capacity $C$. With starts first at time 5, the running sum momentarily reaches $2C$ and the check fails, although the requests never overlap.

**Exercise 129.5.** In Mock BS-3, compute the counting lower bound for $N=10^6$ and compare it with the simple "repeat until two agree" strategy.

*Solution.* The smallest $q$ with $10^6(q+1)\le2^q$: $q=25$ gives $26\times10^6\approx2.6\times10^7\le2^{25}\approx3.36\times10^7$, while $q=24$ gives $2.5\times10^7>2^{24}\approx1.68\times10^7$; so at least 25 questions. The simple strategy uses up to $2\times20+1=41$.

```python
assert next(q for q in range(1, 100) if 10**6 * (q + 1) <= 2 ** q) == 25
```

**Exercise 129.6.** In the LFU cache, why must `minf` be set to 1 after inserting a new key, and why is it safe not to search for the new minimum after an eviction?

*Solution.* A newly inserted key has frequency 1, the smallest possible, so it is the minimum. After an eviction the minimum is immediately reset by that insertion; between operations, `minf` only changes when the minimum bucket empties during a touch, in which case the touched key moved to `minf + 1`, which is therefore the new minimum.

**Exercise 129.7.** In Problem RE-2, why is Dijkstra correct in layer 1 although its initial distances can be negative?

*Solution.* Dijkstra's correctness argument needs only that edge weights are non-negative: when the vertex with the smallest tentative distance is popped, any other path to it must leave the set of finalized vertices through a vertex whose tentative distance is at least as large, and non-negative edges cannot reduce it. The initial values act as edges from a virtual source with arbitrary weights, which are all taken before any other edge.

**Exercise 129.8.** Why does min-hash sampling select each distinct user with equal probability, and what property of the hash function is required?

*Solution.* Under a random hash function, the hash values of distinct users are independent and identically distributed (ties have probability zero for a continuous or large range), so each user is equally likely to have the smallest value, by symmetry; repeated sessions of the same user produce the same hash value and therefore do not increase its chance. The hash must behave like a random function on user ids, independent of the order and multiplicity of sessions.

## Fundamentals and follow-up

### Mock follow-ups

**Fundamentals.** A mock asks for intersection of two sets. Inputs contain duplicates. Which output contract should you clarify?

**Follow-up.** For multiset intersection, give one efficient approach and a test where set intersection would produce a different result.

### Worked solutions

**Fundamentals.** Decide whether each common value appears once, appears with its minimum multiplicity across the inputs, or follows another specified ordering or multiplicity rule.

**Follow-up.** Count values in one list. Scan the other and emit a value only when its remaining count is positive, decrementing after emission. Each value appears exactly its smaller input count because emissions stop at either count exhaustion or end of scan. For `[1,1,2]` and `[1,1,1]`, the multiset result contains two copies of 1.

## Further reading

Chapter 103 gives sources for the interview formats referred to here. Gayle Laakmann McDowell, *Cracking the Coding Interview* (6th edition, 2015), covers object-oriented design rounds; Michael Feathers, *Working Effectively with Legacy Code* (2004), is the classic on characterization tests and refactoring for the GR-3 style round. Elwyn Berlekamp, "Block coding for the binary symmetric channel with noiseless, delayless feedback" (1968), and Andrzej Pelc, "Searching games with errors: fifty years of coping with liars" (Theoretical Computer Science, 2002), cover search with lies; Nathan Fine and Herbert Wilf, "Uniqueness theorems for periodic functions" (1965), prove the periodicity lemma. Andrei Broder, "On the resemblance and containment of documents" (1997), introduced min-wise hashing.
