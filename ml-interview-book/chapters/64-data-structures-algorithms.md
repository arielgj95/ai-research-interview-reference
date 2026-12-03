# Algorithmic coding for machine-learning research

A research implementation has two contracts. It must compute the intended mathematical quantity, and it must do so within the available time and memory. A correct formula implemented with an accidental quadratic intermediate can be unusable. A fast approximation with an unspecified error can answer a different question. This chapter connects the numerical implementations of Chapter 60 to the complete algorithm curriculum in Chapters 105–129. Those chapters teach arrays, hashing, lists, trees, graphs, dynamic programming and their proofs. Here we use those tools to solve ML-specific problems, keeping the objective, invariant, complexity and reference check together.

In a coding interview, clarify the input before selecting a technique. Are scores finite? Are ties interchangeable? Do samples have an identity beyond their vector? Can the corpus fit in memory? Is a requested sample uniform over rows, users or events? Do sequence boundaries change the attention mask? These questions often decide correctness before the first loop is written.

## Exact retrieval without the pairwise matrix

![Local exact top-k lists contain every possible global top-k item under a shared total order.](../diagrams/retrieval-merge-proof.pdf)


Suppose a query vector $q\in\mathbb{R}^d$ must retrieve the $k$ highest inner products from $N$ item vectors. A direct matrix multiplication followed by sorting computes all scores in $O(Nd+N\log N)$ time. For one query, the score array costs $O(N)$ extra storage. For a batch of $B$ queries, materializing all scores costs $O(BN)$ storage, which can dominate the vectors themselves. The output needs only $Bk$ pairs.

Process the items in blocks and maintain a bounded heap for each query. For a single query, the heap contains the best $k$ pairs among the items already examined. Its root is the least desirable retained pair. If a new pair is better than the root, replace the root; otherwise discard it. Induction proves correctness: a discarded item already has at least $k$ observed items above it, so no future item can make it necessary. At termination, sort the heap to produce the requested order.

Tie behavior belongs in the specification. Let a larger score win, then a smaller item identifier. A heap key $(s,-i)$ orders both preferences in the desirable direction: larger tuples are better. The root is the worst retained tuple. Do not let Python compare a payload tensor after equal scores; comparing arrays may be ambiguous or expensive. Do not leave NaN ordering implicit. Reject nonfinite values or specify a separate missing-score policy.

The scan takes $O(Nd+N\log k+k\log k)$ time and $O(k)$ working storage beyond the input, for one query. A block implementation can use efficient dense multiplication while limiting scratch storage to $O(Bc)$ for block size $c$. It still performs the exact $BN$ dot products: bounded memory does not make exact search sublinear. Chapters 34 and 82 explain when approximate retrieval is an acceptable change to the contract.

### Merging shards proves a useful systems rule

If each of $r$ disjoint shards returns its own top $k$ under the same total order, the global top $k$ lies in their union. If an item was excluded locally, at least $k$ items in that shard alone beat it globally. Merge the $rk$ candidates. The argument fails if shards use inconsistent score normalization or omit an authorization filter that changes eligibility after retrieval. It also needs adjustment if the global objective includes diversity constraints: an item below local top $k$ can become useful when similar higher-ranked items are excluded.

For approximate shard search, this proof describes only the exact merge. It does not repair candidates the local ANN index failed to find. Report candidate-generation recall and merge correctness separately.

## Sampling from a stream: identify the probability law

Uniform reservoir sampling of $k$ rows from a stream needs $O(k)$ storage. Fill the reservoir with the first $k$ rows. At one-based position $t>k$, draw an integer uniformly from $0$ through $t-1$; replace that reservoir slot if it is below $k$. The new row enters with probability $k/t$. A previous row was retained with probability $k/(t-1)$ and survives this step with probability $1-1/t$, giving $k/t$. This proves equal marginal inclusion probabilities; the stronger uniform-subset statement follows by induction on subsets.

Equal row inclusion is not equal user inclusion. A user producing 100 events receives more chances than a user producing one. If the evaluation unit is a user, sample user identifiers first or use a correctly specified weighted design. No post hoc statement that the reservoir was “random” resolves a mismatched sampling unit.

### Weighted sampling without replacement

For positive weight $w_i$, draw independent $U_i\sim\mathrm{Uniform}(0,1)$ and define an exponential key $T_i=-\log U_i/w_i$. Keep the $k$ smallest keys. The minimum key chooses row $i$ with probability $w_i/\sum_jw_j$: its exponential clock wins the race at its rate. After the first arrival, memorylessness gives the next weighted draw among remaining rows. Thus the procedure implements sequential probability-proportional-to-weight sampling without replacement.

The inclusion probability is generally **not** $kw_i/\sum_jw_j$. With weights $(9,1)$ and $k=2$, both rows are included with probability one, not $(1.8,.2)$. If an estimator requires inclusion probabilities, derive them for the actual design or use a different sampling method. Importance weights for independent draws cannot be reused automatically for a sample drawn without replacement.

Keys also make sampling mergeable. The global smallest $k$ lie among the smallest $k$ on each shard, by the same order argument used for retrieval. Each row must receive one stable independent key; independently redrawing a key on every retry changes the sample. Exclude zero-weight rows explicitly, reject negative weights, and define how duplicate event identities are handled. Finite pseudorandom precision means this is a numerical implementation of a continuous idealization; use a deterministic secondary identifier for the rare tie.

## Sequence batching as a dynamic program

Padding efficiency is a design problem with a mathematical cost. Suppose sequence lengths are sorted, batches must contain consecutive entries in that order, and each batch contains at most $b$ examples. Under dense padded attention, approximate the cost of a batch containing indices $j$ through $i-1$ by $(i-j)\ell_{i-1}^2$, since its maximum length is $\ell_{i-1}$. Ignore feature width and layer count when comparing choices because they are common positive factors.

Let $D[i]$ be the minimum cost for the first $i$ lengths. Then

$$
D[0]=0,\qquad
D[i]=\min_{\max(0,i-b)\le j<i}\left\lbrace D[j]+(i-j)\ell_{i-1}^{2}\right\rbrace.
$$

The last batch starts at some legal $j$. Its preceding batches must achieve $D[j]$ in an optimum; otherwise replace that prefix by a cheaper one and improve the whole solution. This establishes optimal substructure. Store the minimizing $j$ to reconstruct boundaries. There are at most $b$ candidates per state, so time is $O(nb)$ after sorting and storage is $O(n)$.

Without a per-batch launch cost or a minimum occupancy constraint, the optimum tends toward singleton batches: every example avoids padding by running alone. A useful model adds a fixed batch cost $a$, giving $D[j]+a+(i-j)\ell_{i-1}^2$, or fixes the number of batches. This is a valuable interview correction. Minimizing arithmetic alone is not the same as maximizing accelerator throughput. Benchmark kernel occupancy, memory limits and compilation buckets before using the plan operationally.

The recurrence is exact for the stated consecutive-batch model. It does not prove that sorted contiguous batches are optimal for every arbitrary packing objective. Token packing into a fixed-length context is a different combinatorial problem, and attention masks must prevent unrelated samples from attending across their boundaries. Length-dependent sampling can also alter which examples appear in early updates, so audit the training distribution and weighting.

## Sufficient statistics as an associative reduction

Many distributed ML problems become simpler when the retained state has a merge operation. For a partition of observations, store count $n$, mean $m$ and centered sum of squares $M_2=\sum_i(x_i-m)^2$. Given two nonempty states $(n_a,m_a,M_a)$ and $(n_b,m_b,M_b)$, let $\delta=m_b-m_a$ and $n=n_a+n_b$. The combined state is

$$
m=m_a+\delta\frac{n_b}{n},\qquad
M_2=M_a+M_b+\delta^2\frac{n_an_b}{n}.
$$

To derive the second identity, write each observation's displacement from the merged mean as its displacement from its partition mean plus the shift of that partition mean. The cross terms vanish because centered deviations sum to zero inside a partition. The remaining two shift-square contributions simplify to the final correction. Return $M_2/(n-1)$ for the unbiased sample variance when $n\ge2$, or $M_2/n$ for the empirical second central moment. These answer different questions.

In exact arithmetic the merge is associative and commutative because it represents the same multiset statistics. Floating-point implementations need not agree bit for bit across reduction trees. Centered updates avoid the catastrophic cancellation of $\sum x_i^2-(\sum x_i)^2/n$ when the mean is huge relative to the spread, but cannot recover variation already lost when input numbers were rounded. Weighted versions need a specified weight interpretation; frequency weights, normalized importance weights and reliability weights do not share one universal unbiased-variance denominator.

This pattern connects Chapter 6's numerics, Chapter 42's distributed softmax and Chapter 127's mergeable sketches. Ask which state is sufficient for the desired output before distributing an arbitrary Python object. A mean alone cannot merge correctly across unequal counts. A top-$k$ list can merge for exact order statistics under the earlier contract. Exact medians of arbitrary shards cannot in general be reconstructed from their local medians and counts.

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

**Where the depth is.** This chapter keeps to the algorithms ML systems use directly. The data-structure and algorithm theory behind them is developed in the DSA book: correctness and recurrences in Chapter 108, heaps and streaming top-$k$ in Chapter 115, dynamic programming in Chapters 119–120, and randomized, streaming and mergeable-sketch algorithms in Chapter 127.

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

## Interview simulation: “make it fit”

**Prompt, minutes 0–5.** Compute exact top-20 recommendations for 10,000 queries against 100 million embeddings, each of width 128. The corpus is immutable during the run. Scores are inner products; ties prefer smaller item IDs. The interviewer asks for a design before code.

**Model answer.** Clarify storage precision, device memory, throughput target and whether exhaustive scoring is truly required. The full score matrix contains $10^{12}$ values, or 4 TB in float32, before selection scratch. The embeddings alone contain $12.8\times10^9$ values, or 51.2 GB in float32. Block both queries and items. Run matrix multiplication per block and merge local top-20 into each query's running result. Exactness follows from the local top-$k$ invariant. State that arithmetic remains proportional to $BNd$ and estimate whether this is acceptable using measured effective throughput rather than peak alone.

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

**Exercise 64.8 (diversity breaks a proof).** Each shard returns only its top item. The final list must contain two different categories. Can the merge always find the best feasible pair? **Solution.** No. Both shard winners can have category A, while a lower-scoring category B item was discarded. The summary must preserve enough candidates for the constrained objective, such as category-conditioned candidates under specified category bounds. An unconstrained top-$k$ proof does not transfer automatically.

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
