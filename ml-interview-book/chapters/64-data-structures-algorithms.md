# Algorithmic coding for machine-learning research

You have a set of query vectors and a catalogue of item vectors. A colleague suggests computing every score in one matrix and sorting its rows. The formula is correct, but the score matrix may be bigger than memory. Which parts of the calculation do you need to keep?

That question comes up in several forms in this chapter. A search keeps the best matches seen so far, a sampler keeps a few rows from a stream, and a variance calculation keeps three numbers for each shard. In each case, start by specifying the result. If two scores tie, do the items have a fixed order? If you sample a row, do you mean a user or an event? Once the result is defined, you can explain what information the algorithm may safely discard.

## Exact retrieval without the pairwise matrix

![Local exact top-k lists contain every possible global top-k item under a shared total order.](../diagrams/retrieval-merge-proof.pdf)


Suppose a query vector $q\in\mathbb{R}^d$ must retrieve the $k$ highest inner products from $N$ item vectors. A direct matrix multiplication followed by sorting computes all scores in $O(Nd+N\log N)$ time. For one query, the score array costs $O(N)$ extra storage. For a batch of $B$ queries, materializing all scores costs $O(BN)$ storage, which can dominate the vectors themselves. The output needs only $Bk$ pairs.

A heap lets us ask for the worst of the retained items without sorting the entire collection. First decide how to compare two results. Let higher scores win, with smaller integer item IDs winning ties. The heap key $(s,-i)$ puts both preferences in the same direction. If two items score 9, ID 4 has key $(9,-4)$ and beats ID 7 with key $(9,-7)$. Assume that each catalogue entry has a distinct ID and that scores are finite. If input can include repeated records for one ID, reconcile those records before the scan so a single item cannot take two result slots.

Keep up to $k$ items for each query in a min-heap. Its root is the worst retained item. If the heap has room, insert the next item. If it is full, replace the root only when the new item outranks it. To see why this works, assume the heap contains the best items from the prefix already scanned. A new item below the root has $k$ items ahead of it. One above the root belongs in the new best $k$, and the old root falls to position $k+1$. The empty starting heap satisfies the same claim, so it remains true after each step. Finally sort the retained keys to return best first.

For one query, the $N$ dot products take $O(Nd)$ time. Heap maintenance takes $O(N\log(k+1))$ for $k\ge1$, and sorting at most $k$ retained entries takes $O(k\log(k+1))$. The heap uses $O(k)$ additional space. Requesting $k=0$ returns an empty list. A batch of $B$ queries can compute scores for $c$ items at a time, keeping $O(Bc)$ scratch space for the current scores in addition to the heaps. It still scores every eligible query–item pair.

The score choice can change which items enter the heap. For a fixed nonzero query $q$ and nonzero item $x$, cosine similarity is $q^\top x/(\Vert q\Vert_2\Vert x\Vert_2)$. Squared Euclidean distance is $\Vert q\Vert_2^2+\Vert x\Vert_2^2-2q^\top x$. When all indexed items have the same positive norm, both of these rank items in the same order as the inner product if distance is sorted ascending. For example, with $q=(1,0)$ and items $(2,2)$ and $(1,0)$, inner product ranks $(2,2)$ first, but cosine and distance rank $(1,0)$ first. Their item norms differ. Declare how you handle zero vectors before using cosine.

### Merging shards proves a useful systems rule

If each of $r$ disjoint shards returns its own top $k$ under the same total order, the global top $k$ lies in their union. If an item was excluded locally, at least $k$ items in that shard alone beat it globally. Merge the $rk$ candidates. The argument fails if shards use inconsistent score normalization or omit an authorization filter that changes eligibility after retrieval. It also needs adjustment if the global objective includes diversity constraints: an item below local top $k$ can become useful when similar higher-ranked items are excluded.

Try $k=2$. An item ranked third on a shard can be absent from the shard's answer because its first two items beat it. Now suppose those first two items are excluded by a language filter after the shards send their results. The third item might be the best eligible result in the entire catalogue. Apply the filter before taking each local top two. If the shards cannot apply the filter, a fixed number of extra candidates offers no worst-case guarantee because an arbitrary number of rejected items may precede the first eligible item.

For approximate shard search, this proof describes only the exact merge. It does not repair candidates the local ANN index failed to find. Report candidate-generation recall and merge correctness separately.

## Sampling from a stream: identify the probability law

Uniform reservoir sampling of $k$ rows from a stream needs $O(k)$ storage. Fill the reservoir with the first $k$ rows. At one-based position $t>k$, draw an integer uniformly from $0$ through $t-1$; replace that reservoir slot if it is below $k$. The new row enters with probability $k/t$. A previous row was retained with probability $k/(t-1)$ and survives this step with probability $1-1/t$, giving $k/t$. This proves equal marginal inclusion probabilities. For uniformity over whole subsets, suppose every size-$`k`$ subset of the first $t-1$ rows has probability $1/\binom{t-1}{k}$. Fix a size-$`k`$ subset $S$ of the first $t$ rows. If $S$ omits the new row, the previous reservoir had to be $S$ and reject the new row. The probability is $(1-k/t)/\binom{t-1}{k}=1/\binom{t}{k}$. If $S$ contains the new row, the previous reservoir must have had the other $k-1$ members of $S$ plus one of the $t-k$ rows outside $S$. For each of those previous reservoirs the probability of replacing that extra member is $1/t$. Thus the total probability is $(t-k)/(t\binom{t-1}{k})$, the same result. At $t=k$ the reservoir is the only possible subset. If the stream ends before $k$ rows, return every row.

Take $k=2$ and a stream of three distinct events A, B and C. After A and B fill the reservoir, the draw for C can be 0, 1 or 2. Draw 0 gives the subset B and C. Draw 1 gives A and C. Draw 2 keeps A and B. Each subset has probability $1/3$, and each event appears in two of the three subsets, so its inclusion probability is $2/3$. The reservoir positions themselves are not a uniformly random ordering. For instance, if C replaces A, the stored order is C then B. Shuffle the final reservoir separately if the caller needs random output order.

Equal row inclusion is not equal user inclusion. A user producing 100 events receives more chances than a user producing one. If the evaluation unit is a user, sample user identifiers first or use a correctly specified weighted design. No post hoc statement that the reservoir was “random” resolves a mismatched sampling unit.

### Weighted sampling without replacement

For positive weight $w_i$, draw independent $U_i\sim\mathrm{Uniform}(0,1)$ and define an exponential key $T_i=-\log U_i/w_i$. Keep the $k$ smallest keys. The minimum key chooses row $i$ with probability $w_i/\sum_jw_j$: its exponential clock wins the race at its rate. After the first arrival, memorylessness gives the next weighted draw among remaining rows. Thus the procedure implements sequential probability-proportional-to-weight sampling without replacement.

The inclusion probability is generally **not** $kw_i/\sum_jw_j$. With weights $(9,1)$ and $k=2$, both rows are included with probability one, not $(1.8,.2)$. If an estimator requires inclusion probabilities, derive them for the actual design or use a different sampling method. Importance weights for independent draws cannot be reused automatically for a sample drawn without replacement.

Keys also make sampling mergeable. The global smallest $k$ lie among the smallest $k$ on each shard, by the same order argument used for retrieval. Each row must receive one stable independent key; independently redrawing a key on every retry changes the sample. Exclude zero-weight rows explicitly, reject negative weights, and define how duplicate event identities are handled. Finite pseudorandom precision means this is a numerical implementation of a continuous idealization; use a deterministic secondary identifier for the rare tie.

### Count inclusion after two weighted draws

Take three rows A, B and C with weights 2, 1 and 1. A arrives first with probability $2/4=1/2$. To find its chance of arriving second, consider B first, then A, or C first, then A. Each path has probability $(1/4)(2/3)=1/6$. Adding the disjoint possibilities gives A an inclusion probability of $1/2+1/6+1/6=5/6$. B and C have equal inclusion probabilities. Exactly two items are selected, so the three probabilities sum to 2, and each of B and C has probability $(2-5/6)/2=7/12$.

The race calculation follows from the clocks' survival probabilities. At time $t\ge0$, row $i$ has density $w_i e^{-w_i t}$ for its arrival. For it to arrive first, every other row $j$ must survive past $t$, each with probability $e^{-w_j t}$. Multiply the density and survival probabilities, then integrate over $t$. The result is $\int_0^\infty w_i e^{-(\sum_j w_j)t}\thinspace dt=w_i/\sum_j w_j$. After removing the winner, the remaining waiting times have the same exponential laws measured from the first arrival. This gives the second draw probabilities used above.

```python
from fractions import Fraction
from itertools import permutations

weights = [2, 1, 1]
inclusion = [Fraction(0) for _ in weights]
for first, second in permutations(range(len(weights)), 2):
    draw_probability = Fraction(weights[first], sum(weights))
    draw_probability *= Fraction(weights[second], sum(weights) - weights[first])
    inclusion[first] += draw_probability
    inclusion[second] += draw_probability
assert inclusion == [Fraction(5, 6), Fraction(7, 12), Fraction(7, 12)]
assert sum(inclusion) == 2
```

## Sequence batching as a dynamic program

Padding efficiency is a design problem with a mathematical cost. Suppose sequence lengths are sorted, batches must contain consecutive entries in that order, and each batch contains at most $b$ examples. Under dense padded attention, approximate the cost of a batch containing indices $j$ through $i-1$ by $(i-j)\ell_{i-1}^2$, since its maximum length is $\ell_{i-1}$. Ignore feature width and layer count when comparing choices because they are common positive factors.

Let $D[i]$ be the minimum cost for the first $i$ lengths. Then

```math
D[0]=0,\qquad
D[i]=\min_{\max(0,i-b)\le j< i}\left\lbrace D[j]+(i-j)\ell_{i-1}^{2}\right\rbrace.
```

The last batch starts at some legal $j$. Its preceding batches must achieve $D[j]$ in an optimum; otherwise replace that prefix by a cheaper one and improve the whole solution. This establishes optimal substructure. Store the minimizing $j$ to reconstruct boundaries. There are at most $b$ candidates per state, so time is $O(nb)$ after sorting and storage is $O(n)$.

Without a per-batch launch cost or a minimum occupancy constraint, the optimum tends toward singleton batches: every example avoids padding by running alone. A useful model adds a fixed batch cost $a$, giving $D[j]+a+(i-j)\ell_{i-1}^2$, or fixes the number of batches. This is a valuable interview correction. Minimizing arithmetic alone is not the same as maximizing accelerator throughput. Benchmark kernel occupancy, memory limits and compilation buckets before using the plan operationally.

The recurrence is exact for the stated consecutive-batch model. It does not prove that sorted contiguous batches are optimal for every arbitrary packing objective. Token packing into a fixed-length context is a different combinatorial problem, and attention masks must prevent unrelated samples from attending across their boundaries. Length-dependent sampling can also alter which examples appear in early updates, so audit the training distribution and weighting.

### Practice with the cost of one more batch

The sorted sequence lengths are $(1,2,4)$, the batch capacity is two, and each batch costs a fixed 5 units in addition to padded attention. One batch of lengths 1 and 2 costs $5+2\cdot2^2=13$. Running the length-4 sequence by itself costs $5+4^2=21$. This plan costs 34. Splitting all three into singletons costs $(5+1)+(5+4)+(5+16)=36$. Putting 2 and 4 together costs $5+2\cdot4^2=37$, plus 6 for the length-1 singleton, giving 43. The recurrence picks 34 because allowing one extra batch saves too little padding. If the launch cost drops to zero, singletons cost 21 and the former winner costs 24. A runtime benchmark can tell you whether the fixed-cost approximation holds on the hardware.

## Sufficient statistics as an associative reduction

Many distributed ML problems become simpler when the retained state has a merge operation. For a partition of observations, store count $n$, mean $m$ and centered sum of squares $M_2=\sum_i(x_i-m)^2$. Given two nonempty states $(n_a,m_a,M_a)$ and $(n_b,m_b,M_b)$, let $\delta=m_b-m_a$ and $n=n_a+n_b$. The combined state is

```math
m=m_a+\delta\frac{n_b}{n},\qquad
M_2=M_a+M_b+\delta^2\frac{n_an_b}{n}.
```

For $x$ in partition A, write $x-m=(x-m_a)+(m_a-m)$. The square has a term $(x-m_a)^2$, a cross term $2(x-m_a)(m_a-m)$, and a term $(m_a-m)^2$. When we sum over A, the first terms give $M_a$ and the cross terms sum to zero because $\sum_{x\in A}(x-m_a)=0$. This leaves $M_a+n_a(m_a-m)^2$. The same calculation for B gives $M_b+n_b(m_b-m)^2$. From the formula for $m$ we have $m_a-m=-\delta n_b/n$ and $m_b-m=\delta n_a/n$. Adding the two shift contributions gives

```math
n_a\delta^2\frac{n_b^2}{n^2}
+n_b\delta^2\frac{n_a^2}{n^2}
=\delta^2\frac{n_an_b(n_a+n_b)}{n^2}
=\delta^2\frac{n_an_b}{n}.
```

With shard A containing $1,3$ and shard B containing $6$, the local means are 2 and 6. The three observations have combined mean $10/3$. Their combined centered sum of squares is $2+0+(6-2)^2(2/3)=38/3$. The empirical variance of those three values is $38/9$. If the observations are independent draws from a common population and we want the unbiased estimate of its variance, divide by $n-1=2$ instead, giving $19/3$. An empty shard contributes no observations and can be skipped.

In exact arithmetic the merge is associative and commutative because it represents the same multiset statistics. Floating-point implementations need not agree bit for bit across reduction trees. Centered updates avoid the catastrophic cancellation of $\sum x_i^2-(\sum x_i)^2/n$ when the mean is huge relative to the spread, but cannot recover variation already lost when input numbers were rounded. Weighted versions need a specified weight interpretation; frequency weights, normalized importance weights and reliability weights do not share one universal unbiased-variance denominator.

This pattern connects Chapter 6's numerics, Chapter 42's distributed softmax and Chapter 127's mergeable sketches. Ask which state is sufficient for the desired output before distributing an arbitrary Python object. A mean alone cannot merge correctly across unequal counts. A top-$`k`$ list can merge for exact order statistics under the earlier contract. Exact medians of arbitrary shards cannot in general be reconstructed from their local medians and counts.

**How large the rounding errors are.** Chan, Golub and LeVeque (1983, "Algorithms for computing the sample variance: analysis and recommendations", *The American Statistician*) analysed these algorithms with the condition number $\kappa=\sqrt{1+n\bar x^2/M_2}$, roughly $\vert\text{mean}\vert/\text{sd}$ when the mean dominates. With unit roundoff $\varepsilon$, the textbook formula $\sum x_i^2-(\sum x_i)^2/n$ has relative error of order $n\varepsilon\kappa^2$ (a few orders smaller in practice, because rounding errors partly cancel), so it loses all accuracy once $\kappa^2$ approaches $1/\varepsilon$; Welford's centred update has error of order $n\varepsilon\kappa$; and combining partial states pairwise with the merge above replaces the factor $n$ by $\log_2n$. The same pairwise structure governs plain summation: accumulating $n$ numbers in sequence has error bound of order $n\varepsilon$, a pairwise tree of order $\varepsilon\log_2n$ (Chapter 6 derives both bounds). This is one reason why the reduction tree of a distributed all-reduce, or NumPy's blocked pairwise summation, gives more accurate results than a single running accumulator, in addition to being parallel.

```python
# Laboratory: rounding error of variance algorithms and of sequential versus pairwise summation.
import numpy as np
from fractions import Fraction
ve_rng = np.random.default_rng(6401)
def textbook(x):
    s = s2 = 0.0
    for v in x: s += v; s2 += v * v
    return (s2 - s * s / len(x)) / (len(x) - 1)
def welford(x):
    n = 0; m = 0.0; M2 = 0.0
    for v in x:
        n += 1; d = v - m; m += d / n; M2 += d * (v - m)
    return M2 / (n - 1)
def merge(a, b):
    (na, ma, Ma), (nb, mb, Mb) = a, b; n = na + nb; d = mb - ma
    return n, ma + d * nb / n, Ma + Mb + d * d * na * nb / n
def pairwise(x):
    if len(x) == 1: return (1, float(x[0]), 0.0)
    h = len(x) // 2; return merge(pairwise(x[:h]), pairwise(x[h:]))
for shift in (1e3, 1e6, 1e8):
    x = shift + ve_rng.standard_normal(20_000)
    xf = [Fraction(v) for v in x]; mu = sum(xf) / len(xf); exact = float(sum((v - mu) ** 2 for v in xf) / (len(xf) - 1))
    n, m, M2 = pairwise(x)
    errs = {name: abs(val - exact) / exact for name, val in [("textbook", textbook(x)), ("Welford", welford(x)), ("pairwise merge", M2 / (n - 1))]}
    print(f"mean {shift:.0e}, sd 1 (kappa^2 = {1 + shift ** 2:.0e}): " + ", ".join(f"{k} rel. error {v:.1e}" for k, v in errs.items()))
# Summation in float32: sequential accumulation error grows like n eps, pairwise like log2(n) eps.
for n in (10 ** 4, 10 ** 6):
    y = ve_rng.random(n).astype(np.float32); exact = float(np.sum(y.astype(np.float64)))
    seq = np.float32(0)
    for v in y: seq = np.float32(seq + v)
    pw = np.sum(y)                                   # NumPy sums float32 arrays pairwise in blocks
    print(f"n = {n:>9,}: float32 sequential rel. error {abs(float(seq) - exact) / exact:.1e}, pairwise {abs(float(pw) - exact) / exact:.1e}")
```

For 20,000 values with unit standard deviation, the textbook formula's relative error was $1.0\times10^{-8}$ at mean $10^3$, $4.0\times10^{-3}$ at mean $10^6$, and 24 (a meaningless result) at mean $10^8$; Welford's update gave $6.1\times10^{-15}$, $4.6\times10^{-11}$ and $5.8\times10^{-9}$, and the pairwise merge $3.4\times10^{-16}$, $1.1\times10^{-15}$ and $9.6\times10^{-11}$, all against the exact rational variance. In float32, summing a million uniforms sequentially had relative error $6.7\times10^{-6}$ against $9.2\times10^{-8}$ for pairwise summation.

**Where the depth is.** This chapter keeps to the algorithms ML systems use directly. The data-structure and algorithm theory behind them is developed in the DSA book: correctness and recurrences in Chapter 108, heaps and streaming top-$`k`$ in Chapter 115, dynamic programming in Chapters 119–120, and randomized, streaming and mergeable-sketch algorithms in Chapter 127.

## Implementation laboratory

The following implementations are small enough to inspect. The tests compare independent formulations, including a brute-force batching solver. They check deterministic correctness; they do not establish production retrieval throughput or distributed fault tolerance.

```python
import heapq
import math
import random
from functools import lru_cache


def exact_topk(rows, query, k):
    if k < 0:
        raise ValueError('negative k')
    if any(not math.isfinite(x) for x in query):
        raise ValueError('nonfinite query')
    heap = []
    for ident, row in rows:
        if len(row) != len(query):
            raise ValueError('dimension mismatch')
        if any(not math.isfinite(x) for x in row):
            raise ValueError('nonfinite vector')
        score = math.fsum(x*y for x, y in zip(row, query))
        if not math.isfinite(score):
            raise ValueError('nonfinite score')
        key = (score, -ident)
        if k and len(heap) < k:
            heapq.heappush(heap, key)
        elif k and key > heap[0]:
            heapq.heapreplace(heap, key)
    return [(-neg_id, score) for score, neg_id in sorted(heap, reverse=True)]


def reservoir(stream, k, rng):
    if k < 0:
        raise ValueError('negative k')
    kept = []
    for t, item in enumerate(stream, 1):
        if t <= k:
            kept.append(item)
        else:
            j = rng.randrange(t)
            if j < k:
                kept[j] = item
    return kept


def optimal_batches(lengths, max_batch, launch_cost):
    if max_batch < 1 or launch_cost < 0 or any(x < 1 for x in lengths):
        raise ValueError('invalid batching inputs')
    if list(lengths) != sorted(lengths):
        raise ValueError('lengths must be sorted')
    n = len(lengths)
    dp = [0] + [math.inf]*n
    prev = [-1]*(n+1)
    for i in range(1, n+1):
        for j in range(max(0, i-max_batch), i):
            cost = dp[j] + launch_cost + (i-j)*lengths[i-1]**2
            if cost < dp[i]:
                dp[i], prev[i] = cost, j
    groups = []
    i = n
    while i:
        j = prev[i]
        groups.append((j, i))
        i = j
    return dp[n], list(reversed(groups))


def merge_moments(a, b):
    na, ma, sa = a
    nb, mb, sb = b
    if na == 0:
        return b
    if nb == 0:
        return a
    n = na+nb
    delta = mb-ma
    return n, ma+delta*nb/n, sa+sb+delta*delta*na*nb/n


rng64 = random.Random(64)
for n in range(25):
    rows = [(i, [rng64.randint(-4, 4) for _ in range(3)]) for i in range(n)]
    query = [2, -1, 3]
    scores = [(i, sum(x*y for x, y in zip(row, query))) for i, row in rows]
    for k in range(7):
        expected = sorted(scores, key=lambda z: (-z[1], z[0]))[:k]
        assert exact_topk(rows, query, k) == expected
        shards = [rows[::2], rows[1::2]]
        candidates = [pair for shard in shards for pair in exact_topk(shard, query, k)]
        assert sorted(candidates, key=lambda z: (-z[1], z[0]))[:k] == expected
assert exact_topk([(7, [1]), (2, [1])], [1], 1) == [(2, 1.0)]
assert len(reservoir(range(100), 7, rng64)) == 7
assert reservoir(range(3), 8, rng64) == [0, 1, 2]
assert reservoir(range(3), 0, rng64) == []

for n in range(9):
    lengths = sorted(rng64.randint(1, 12) for _ in range(n))
    for cap in (1, 2, 4):
        @lru_cache(None)
        def brute(start):
            if start == n:
                return 0
            return min(10+(stop-start)*lengths[stop-1]**2+brute(stop)
                       for stop in range(start+1, min(n, start+cap)+1))
        cost, groups = optimal_batches(lengths, cap, 10)
        assert cost == brute(0)
        assert [j for lo, hi in groups for j in range(lo, hi)] == list(range(n))
        assert all(1 <= hi-lo <= cap for lo, hi in groups)
        assert cost == sum(10+(hi-lo)*lengths[hi-1]**2 for lo, hi in groups)

values = [1_000_000+x for x in (-3, 1, 4, 7, 9)]
state = (0, 0.0, 0.0)
for value in values:
    state = merge_moments(state, (1, value, 0.0))
mean = math.fsum(values)/len(values)
reference = math.fsum((x-mean)**2 for x in values)
assert state[0] == len(values)
assert math.isclose(state[1], mean, abs_tol=1e-9)
assert math.isclose(state[2], reference, abs_tol=1e-7)
print('Exact and sharded top-k; reservoir boundaries; optimal batching; stable moments: pass')
```

### Checking boundary cases with small inputs

```python
rows_with_ties = [(7, [9]), (4, [9]), (2, [7])]
assert exact_topk(rows_with_ties, [1], 0) == []
assert exact_topk(rows_with_ties, [1], 1) == [(4, 9.0)]
assert exact_topk(rows_with_ties, [1], 8) == [(4, 9.0), (7, 9.0), (2, 7.0)]

empty_shard = (0, 0.0, 0.0)
singletons = [(1, x, 0.0) for x in (1.0, 3.0, 6.0)]
first, second, third = singletons
left_tree = merge_moments(merge_moments(first, second), third)
right_tree = merge_moments(first, merge_moments(second, third))
assert merge_moments(empty_shard, first) == first
assert merge_moments(first, empty_shard) == first
assert left_tree[0] == right_tree[0] == 3
assert all(math.isclose(a, b) for a, b in zip(left_tree, right_tree))
assert math.isclose(left_tree[1], 10 / 3)
assert math.isclose(left_tree[2], 38 / 3)
```

## Interview simulation: “make it fit”

**Prompt, minutes 0–5.** Compute exact top-20 recommendations for 10,000 queries against 100 million embeddings, each of width 128. The corpus is immutable during the run. Scores are inner products; ties prefer smaller item IDs. The interviewer asks for a design before code.

**Model answer.** Clarify storage precision, device memory, throughput target and whether exhaustive scoring is truly required. The full score matrix contains $10^{12}$ values, or 4 TB in float32, before selection scratch. The embeddings alone contain $12.8\times10^9$ values, or 51.2 GB in float32. Block both queries and items. Run matrix multiplication per block and merge local top-20 into each query's running result. Exactness follows from the local top-$`k`$ invariant. State that arithmetic remains proportional to $BNd$ and estimate whether this is acceptable using measured effective throughput rather than peak alone.

**Follow-up, minutes 5–15.** Queries have per-user access restrictions. Does global top-20 followed by filtering work? No: the globally best eligible item can be ranked 21st overall, or much lower. Filter before selection or increase retrieval under a strategy whose eligibility recall is measured. If restrictions are highly selective, an eligible partition or a different retrieval plan may be necessary. Recheck authoritative access at delivery because an index snapshot may be stale.

**Follow-up, minutes 15–25.** The corpus is distributed across eight shards and one times out. Can the service return the same exact answer? Not in general. Any unseen shard may contain the winner. Return a declared partial result, fail the exact request, or use a replica that covers the missing state. The mathematical merge proof assumes every shard contributes its candidates; it is not a failure-tolerance proof.

**Follow-up, minutes 25–35.** Replace exact search by ANN to meet latency. Describe how to compare. Keep a representative exact eligible-search benchmark. Measure candidate recall at matched filters, corpus version, query distribution and budget, plus final ranking quality and latency. A high relevance score from the ranker cannot identify neighbors absent from its candidate set. Include the long tail of tenant sizes and access predicates.

**Follow-up, minutes 35–45.** Write and test the bounded-heap primitive. Cover empty input, $k=0$, $k>N$, equal scores, negative scores, nonfinite vectors and dimension mismatch. Clarify whether repeated IDs are illegal or require deduplication; the implementation above assumes distinct IDs. Explain why storing only score and identifier prevents heap comparisons from reaching array payloads. This complete answer connects algorithms, numerical contracts and service behavior without confusing them.

## Exercises with solutions

**Exercise 64.1 (a local median is insufficient).** Two shards each contain three sorted numbers. Can their exact global median be recovered from the two local medians and counts? **Solution.** Consider shard A $[0,10,100]$. With shard B $[1,20,21]$, the central global pair is $(10,20)$, giving median 15. Change A to $[9,10,11]$ while preserving its local median and count. The central pair is $(10,11)$, giving 10.5. Therefore those summaries do not identify the global median.

**Exercise 64.2 (weighted inclusion).** For weights $(8,1,1)$ and two exponential-race selections, is the first item's inclusion probability .8? **Solution.** .8 is its first-draw probability. It is excluded only if the two light items arrive first, in either order: $2(1/10)(1/9)=1/45$. Its inclusion probability is $44/45$. This distinction matters when constructing an unbiased estimator.

**Exercise 64.3 (a mergeable sample).** Two shards return their smallest five independently assigned random keys. Does selecting the smallest five of these ten produce the same result as scanning all keys? **Solution.** Yes, under globally comparable keys assigned once per row. Any locally discarded key already has five smaller keys on its shard. With duplicated records, first define whether the population is events or distinct identities; local deduplication alone may be insufficient.

**Exercise 64.4 (padding objective).** Lengths are $(2,3)$, maximum batch size two, fixed launch cost 20. Compare singleton and joint batches under the squared-length cost. **Solution.** Separate cost is $20+4+20+9=53$; joint cost is $20+2\cdot9=38$. If the launch cost were zero, separate cost 13 beats joint cost 18. The optimal grouping depends on the overhead model.

**Exercise 64.5 (the wrong denominator).** One worker sees 10 examples and reports mean loss 2; another sees 90 and reports mean 4. What is the global mean? **Solution.** $(10\cdot2+90\cdot4)/100=3.8$, not 3. For language modeling, the relevant counts may be valid target tokens rather than examples. A distributed average of local means is correct only when denominators agree or the reduction compensates for their differences.

**Exercise 64.6 (early stopping a scan).** Scores seen so far are poor. Can exact retrieval stop before reading the remaining vectors? **Solution.** Only with a valid upper bound proving that no unseen eligible item can beat the current threshold. Poor observed scores alone provide no such bound. A norm bound and an index-specific region bound can justify pruning; a guess about the data distribution cannot certify exactness.

**Exercise 64.7 (stability versus precision).** Why can stable variance merging still report zero spread for distinct real inputs? **Solution.** They may already round to the same representable floating-point number on ingestion. Stable arithmetic reduces subsequent error but cannot reconstruct information absent from the stored inputs. Inspect input dtype, scale and conversion before blaming the reduction tree.

**Exercise 64.8 (diversity breaks a proof).** Each shard returns only its top item. The final list must contain two different categories. Can the merge always find the best feasible pair? **Solution.** No. Both shard winners can have category A, while a lower-scoring category B item was discarded. The summary must preserve enough candidates for the constrained objective, such as category-conditioned candidates under specified category bounds. An unconstrained top-$`k`$ proof does not transfer automatically.

## Fundamentals and follow-up

### Algorithmic ML and top-k scoring

**Fundamentals.** Four documents have scores 0.7, 0.1, 0.9 and 0.4. Keep the two largest scores.

**Follow-up.** You receive a stream of $n$ scores and must retain the largest $k$, where $1\le k\le n$. Give a data structure and state why it maintains the right set.

### Worked solutions

**Fundamentals.** The selected scores are 0.9 and 0.7. Define a tie-break rule if a fixed output order matters.

**Follow-up.** Maintain a min-heap of at most $k$ selected items under a total ordering by score and tie-break key. When full, replace the current minimum only if the new item ranks higher. By induction the discarded item then ranks below the retained $k$. The heap uses $O(k)$ space and updates in $O(\log(k+1))$ time per item in the worst case.

## Further reading

Chan, Golub and LeVeque, "Algorithms for computing the sample variance: analysis and recommendations" (The American Statistician 1983), and Welford, "Note on a method for calculating corrected sums of squares and products" (Technometrics 1962).

Read Chapters 6, 34, 42, 60 and 82 for the numerical and systems consequences, and Chapters 108, 115, 119 and 127 for proofs, heaps, dynamic programming and randomized summaries. The [Stanford CS229 notes](source:C01), [Mathematics for Computer Science](source:G05) and [Algorithms](source:G01) provide complementary background; the source guides give attributed editions and direct access links.
