# Binary search, sorting, selection, and intervals

Order is the most powerful structure an algorithm can exploit. A sorted array can be searched in logarithmic time; a monotone predicate over an answer space can be inverted by the same search; sorting a set of intervals makes overlapping ones adjacent; sorting turns many pair problems into two-pointer scans. This chapter treats binary search as a reasoning discipline built on an invariant (rather than as code to memorize, which is where its notorious off-by-one bugs come from), extends it to rotated arrays, peaks and "binary search on the answer", develops the sorting algorithms with their invariants, costs and stability, proves the comparison lower bound and shows how counting and radix sort escape it, treats selection by quickselect and its deterministic variant, and applies sorting to interval problems and sweep lines.

## Binary search as an invariant

Binary search finds a boundary in a sequence that is **monotone** with respect to a predicate: a sequence of positions where a predicate is false, followed by positions where it is true (or the reverse). In a sorted array, the predicate "`a[i] >= x`" is false for a prefix and true for the rest, and the first true position is where `x` is or would be inserted. Every binary search problem in this chapter is an instance of: **find the first position where a monotone predicate becomes true**.

The search keeps an interval that is guaranteed to contain the answer, and halves it by testing the predicate at the middle. With the **half-open convention** used throughout this book, the answer lies in $[\text{lo},\text{hi}]$, where `hi` may equal `n` to mean "no position satisfies the predicate":

```python
# fragment
def first_true(lo, hi, pred):
    """Smallest i in [lo, hi) with pred(i) true, or hi if none; pred must be monotone (F...F T...T)."""
    while lo < hi:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid          # mid may be the answer; keep it
        else:
            lo = mid + 1      # mid is not the answer; discard it
    return lo
```

The invariant is: every position below `lo` has a false predicate, and the answer is at most `hi` (every position from `hi` on, within range, has a true predicate). Each case of the update preserves it: if `pred(mid)` is true, the first true position is at most `mid`; if false, it is at least `mid + 1`. Termination: `mid` satisfies `lo <= mid < hi`, so either update strictly shrinks `hi - lo`. At the end, `lo == hi` is the answer. Chapter 108 gave this proof in detail.

The two classic bugs are both violations of this reasoning. Writing `lo = mid` (instead of `mid + 1`) when the predicate is false can loop forever when `hi == lo + 1`, because `mid == lo`. Writing `hi = mid - 1` when the predicate is true can discard the answer. A **closed-interval convention** (`lo, hi = 0, n - 1`, loop `while lo <= hi`, updates `lo = mid + 1` and `hi = mid - 1`, with the answer tracked separately) is equally valid when used consistently; mixing conventions is what causes bugs. Choose one and derive the updates from its invariant every time.

**Why logarithmic.** The interval length at least halves each iteration, so after $k$ iterations it is at most $n/2^k$, and the loop ends after $\lceil\log_2(n+1)\rceil$ iterations.

**Lower bound, upper bound, first and last occurrence.** The lower bound of `x` is `first_true(0, n, lambda i: a[i] >= x)` (Python's `bisect_left`); the upper bound is `first_true(0, n, lambda i: a[i] > x)` (`bisect_right`). The first occurrence of `x` is the lower bound if `a[lb] == x`; the last occurrence is the upper bound minus one, if that position holds `x`; the count of `x` is their difference. "Search insert position" is the lower bound. "Find the largest element at most `x`" is the upper bound minus one. Expressing everything through `first_true` with the right predicate avoids writing a new loop for each variant.

**Midpoint overflow.** In languages with fixed-width integers, `(lo + hi) / 2` can overflow when `lo + hi` exceeds the maximum integer; `lo + (hi - lo) / 2` avoids it. Python's integers do not overflow, but the safe form costs nothing and shows awareness.

### Rotated sorted arrays

A sorted array rotated at an unknown pivot (for example `[4, 5, 6, 7, 0, 1, 2]`) consists of two sorted runs. **Finding the minimum**: the predicate "`a[i] <= a[n - 1]`" is false on the first run and true on the second (every element of the second run is at most the last element, every element of the first run is larger), so the minimum is `first_true(0, n, lambda i: a[i] <= a[-1])`. **Searching for a target**: at each step, one half of `[lo, mid]` and `[mid, hi]` is sorted (determined by comparing `a[lo]` with `a[mid]`); if the target lies within the sorted half's range, search there, otherwise in the other half. With **duplicates**, `a[lo] == a[mid] == a[hi]` gives no information about which half is sorted (`[1, 1, 1, 0, 1]` versus `[1, 0, 1, 1, 1]`), and the only safe step is to shrink by one, which degrades the worst case to $O(n)$. This is a classic follow-up: the lower bound for searching a rotated array with duplicates is $\Omega(n)$, since an array of all ones except one zero can hide the zero anywhere.

**A peak element** (strictly greater than its neighbours, with out-of-range neighbours treated as $-\infty$) is found in $O(\log n)$ even though the array is not sorted: if `a[mid] < a[mid + 1]`, a peak exists to the right of `mid` (the values rise from `mid`, and either keep rising to the end, which is then a peak, or fall at some point, which is a peak); otherwise a peak exists at or left of `mid`. The predicate "`a[i] > a[i + 1]`" is not monotone, but the argument guarantees that the interval always contains a peak, which is all the invariant needs.

**A sorted matrix.** If each row is sorted and each row's first element exceeds the previous row's last, the matrix is a sorted array of length $mn$ viewed in row-major order: index $k$ maps to `(k // n, k % n)`, and binary search runs in $O(\log mn)$. If rows and columns are sorted independently, start at the top-right corner: if the value is too large, discard its column (everything below in that column is larger); if too small, discard its row; $O(m+n)$. Counting elements at most $x$ in such a matrix uses the same staircase walk, which enables "the $k$-th smallest element in a sorted matrix" by binary search on the value.

### Binary search on the answer

Many optimization problems have the form: find the smallest value $v$ such that a condition $C(v)$ holds, where $C$ is monotone (if $C(v)$ holds then $C(v')$ holds for all $v'>v$). Even when the input is not sorted, the **answer space** is ordered, and binary search over it needs only a **feasibility check** for a given $v$, which is often a simple greedy pass.

*Koko eating bananas.* Piles $p_i$, $h$ hours; at speed $s$, pile $i$ takes $\lceil p_i/s\rceil$ hours. Feasibility: $\sum_i\lceil p_i/s\rceil\le h$, monotone in $s$ (faster never takes longer). Search $s$ in $[1,\max p_i]$: $O(n\log\max p)$.

*Ship packages within $D$ days.* Weights in order, capacity $c$: greedily fill each day until the next package does not fit; feasible if the number of days is at most $D$. Monotone in $c$; search in $[\max w,\sum w]$. The greedy check is correct because loading as much as possible each day never increases the number of days (an exchange argument, Chapter 121).

*Split array largest sum* (split into $k$ contiguous parts minimizing the largest part sum) is the same problem with $k=D$.

*Maximize the minimum distance* (place $k$ objects at given positions so that the smallest pairwise gap is as large as possible): $C(d)$ = "we can place $k$ objects with all gaps at least $d$", checked greedily by placing each object at the first position at least $d$ after the previous; $C$ is monotone decreasing in $d$, so search for the **last** true, which is the first true of the negated predicate minus one.

*The $k$-th smallest in a multiplication table* or *in a sorted matrix*: binary search on the value $v$, counting elements at most $v$ in $O(m)$ per step; the smallest $v$ with count at least $k$ is the answer (it is always an element of the table, because the count changes only at element values).

*Real-valued answers.* For continuous monotone conditions (the maximum average subarray of length at least $k$, Chapter 111; the smallest radius covering points), iterate a fixed number of times (about 50–100 iterations reach double precision) or until `hi - lo` is below the required tolerance.

The recognition clue for binary search on the answer: "minimize the maximum" or "maximize the minimum", a numeric answer in a bounded range, and a condition that is easy to check for a given candidate but hard to optimize directly.

**The median of two sorted arrays** in $O(\log\min(m,n))$ is a well-known hard problem of this family: binary search the number $i$ of elements taken from the shorter array into the left half of the merged order (with $j=\lfloor(m+n+1)/2\rfloor-i$ from the other), such that `A[i-1] <= B[j]` and `B[j-1] <= A[i]`; the median is then read from the four boundary elements, with $\pm\infty$ for out-of-range indices.

## Sorting algorithms

Sorting arranges elements in non-decreasing order of a key. Two properties matter beyond speed. A sort is **stable** if elements with equal keys keep their input order, which enables multi-key sorting by successive passes and is required when equal keys carry other data (Chapter 106). A sort is **in place** if it uses $O(1)$ (or $O(\log n)$) extra memory.

| Algorithm | Best | Average | Worst | Extra space | Stable |
|---|---|---|---|---|---|
| Selection sort | $n^2$ | $n^2$ | $n^2$ | $1$ | no |
| Insertion sort | $n$ | $n^2$ | $n^2$ | $1$ | yes |
| Bubble sort | $n$ | $n^2$ | $n^2$ | $1$ | yes |
| Merge sort | $n\log n$ | $n\log n$ | $n\log n$ | $n$ | yes |
| Quicksort (random pivot) | $n\log n$ | $n\log n$ | $n^2$ (unlikely) | $\log n$ | no |
| Heapsort | $n\log n$ | $n\log n$ | $n\log n$ | $1$ | no |
| Counting sort | $n+k$ | $n+k$ | $n+k$ | $n+k$ | yes |
| Radix sort (LSD) | $d(n+b)$ | $d(n+b)$ | $d(n+b)$ | $n+b$ | yes |
| Timsort (Python) | $n$ | $n\log n$ | $n\log n$ | $n$ | yes |

**Selection sort** repeatedly selects the minimum of the unsorted suffix and swaps it into place: invariant, the prefix holds the smallest elements in order. Always $\Theta(n^2)$ comparisons but only $n-1$ swaps, which matters when writes are expensive.

**Insertion sort** inserts each element into the sorted prefix by shifting larger elements right: invariant, the prefix of length $i$ is sorted (a permutation of the original prefix). Its running time is $\Theta(n+I)$ where $I$ is the number of **inversions** (pairs out of order), so it is linear on nearly sorted input, and for small arrays its low overhead makes it the fastest; hybrid sorts use it for short runs.

**Bubble sort** swaps adjacent out-of-order pairs; each pass bubbles the maximum of the unsorted part to the end. It is mostly of historical interest; with an early exit when no swap occurs, it detects sorted input in one pass.

**Merge sort** divides the array in halves, sorts each recursively and merges: $T(n)=2T(n/2)+\Theta(n)=\Theta(n\log n)$ always (Chapter 108). Merging takes from the left half on ties, which makes it stable. It needs $O(n)$ extra memory for arrays (not for linked lists, Chapter 112), parallelizes well, and its merge step solves related problems: **counting inversions** (when an element from the right half is merged before $r$ remaining left elements, it forms $r$ inversions with them; total $O(n\log n)$), and **external sorting** of data larger than memory (sort chunks that fit in memory, then merge them with a heap, Chapter 115).

**Quicksort** chooses a pivot, partitions the array into elements less than the pivot, (equal,) and greater, and sorts the parts recursively. With a uniformly random pivot, the expected number of comparisons is about $2n\ln n$ on every input (Chapter 108), and the in-place partition makes it fast in practice. A bad pivot rule (always the first element) degrades to $\Theta(n^2)$ on sorted input, and many equal elements degrade two-way partitioning; three-way partitioning (below) handles duplicates. **Lomuto's partition** keeps a boundary `i` such that `a[lo..i-1] < pivot`, scanning `j` and swapping smaller elements to the boundary; it is easy to get right. **Hoare's partition** moves two indices towards each other, swapping out-of-place pairs; it does fewer swaps but its boundary conventions are subtle. Recursing into the smaller part first and looping on the larger keeps the stack depth $O(\log n)$ in the worst case. **Introsort** (used by C++'s `std::sort`) switches to heapsort if recursion depth exceeds $2\log n$, guaranteeing $O(n\log n)$.

**Heapsort** builds a max-heap in $O(n)$ and repeatedly swaps the maximum to the end and sifts down: $O(n\log n)$ worst case, in place, not stable. Its memory access pattern is cache-unfriendly, so it is slower than quicksort in practice (Chapter 115).

**The comparison lower bound.** Any comparison sort makes $\Omega(n\log n)$ comparisons in the worst case: a decision tree that distinguishes all $n!$ orders has height at least $\log_2 n!=\Theta(n\log n)$ (Chapter 108).

**Counting sort** sorts integers in a range of size $k$ by counting occurrences and computing, by prefix sums of counts, the output position of each element; placing elements from the end of the input backwards into their positions makes it stable. $O(n+k)$, so linear when $k=O(n)$; it escapes the lower bound because it indexes by value rather than comparing. **Radix sort** sorts by digits from least to most significant with a stable sort per digit (counting sort): $d$ passes over $n$ numbers in base $b$ cost $O(d(n+b))$; for 32-bit integers with $b=2^{16}$, two passes. Stability of the per-digit sort is essential: it preserves the order established by less significant digits. **Bucket sort** distributes uniformly distributed real numbers into $n$ buckets and sorts each, $O(n)$ expected.

**Python's sort** is Timsort (Chapter 106): adaptive, stable, $O(n)$ on sorted input. In interviews, use the built-in sort unless asked to implement one; say so, and know its complexity and stability.

**Custom orders.** Some problems need a comparison that is not a simple key. *Largest number formed by concatenating numbers*: order strings $a$ before $b$ if $a+b>b+a$; this relation is a total order on strings of digits (it is transitive, which can be proved by viewing $a+b>b+a$ as comparing $a/(10^{|a|}-1)$ with $b/(10^{|b|}-1)$), and `functools.cmp_to_key` adapts it for `sorted`. A comparator that is not a consistent total order (not transitive) makes sorting results undefined.

## Selection

Finding the $k$-th smallest element does not require sorting. **Quickselect** partitions around a random pivot and recurses only into the side containing rank $k$: expected $O(n)$, worst case $O(n^2)$ (Chapter 108 analysed the expectation, about $2n$ to $3.4n$ comparisons). Interviewers often ask for the $k$-th largest element: quickselect for rank $n-k$, or a size-$k$ min-heap in $O(n\log k)$ (Chapter 115), which is better for streams and small $k$.

**Median of medians** makes selection deterministic $O(n)$: split into groups of 5, take each group's median, recursively find the median of those medians, and use it as the pivot. At least about $3n/10$ elements are guaranteed on each side of this pivot, giving $T(n)\le T(n/5)+T(7n/10)+O(n)$, which is linear because $1/5+7/10<1$. Its constant is large, so randomized quickselect is preferred in practice; the deterministic version answers the follow-up "can you guarantee linear time?".

**Three-way partitioning (Dutch national flag).** Partition an array into elements less than, equal to, and greater than a pivot in one pass with three indices: `lt` (end of the "less" region), `i` (the current element) and `gt` (start of the "greater" region). If `a[i] < pivot`, swap it to `lt` and advance both; if greater, swap it with `a[gt - 1]` and shrink `gt` without advancing `i` (the swapped-in element has not been examined); if equal, advance `i`. Invariant: `a[:lt] < pivot`, `a[lt:i] == pivot`, `a[gt:] > pivot`, and `a[i:gt]` is unexamined. It sorts an array of 0s, 1s and 2s in one pass ("sort colors") and makes quicksort and quickselect efficient with many duplicates.

## Intervals

An interval problem involves a set of ranges $[s_i,e_i]$. Sorting by start time makes potentially overlapping intervals adjacent: after sorting, an interval can overlap a later one only if it overlaps the intervals in between in a chain, so a single scan suffices. The first question to settle (Exercise 105.4) is whether touching intervals, such as $[1,2]$ and $[2,3]$, overlap; it decides `<` versus `<=` in every comparison.

**Merge intervals.** Sort by start; keep a list of merged intervals; for each interval, if it starts at or before the end of the last merged interval, extend that end to the maximum of the two ends; otherwise append it. Why does one comparison with the last merged interval suffice? Because merged intervals are disjoint and sorted, and the current interval's start is at least every previous start, so it cannot overlap an earlier merged interval without overlapping the last. $O(n\log n)$.

**Insert interval** into a sorted, disjoint list: copy intervals ending before the new one starts, merge all that overlap it, copy the rest: $O(n)$.

**Interval list intersections** of two sorted disjoint lists: two pointers; the intersection of the current pair is $[\max(s_1,s_2),\min(e_1,e_2)]$ if non-empty; advance the pointer whose interval ends first.

**Non-overlapping intervals** (remove the fewest intervals to make the rest non-overlapping) is the complement of **interval scheduling** (keep the most non-overlapping intervals): sort by **end** and greedily keep each interval that starts at or after the end of the last kept one. The exchange argument (Chapter 108, Chapter 121) proves it optimal; sorting by start, or by length, fails, with simple counterexamples. **Minimum arrows to burst balloons** is the same greedy: an arrow at the end of the earliest-ending balloon bursts all balloons that start before it.

**Meeting rooms.** Whether one person can attend all meetings: sort by start and check adjacent pairs. The minimum number of rooms (**Meeting Rooms II**) equals the maximum number of meetings in progress at any time. Two methods: a min-heap of end times of ongoing meetings, popping those that ended before the current start (Chapter 115); or a **sweep line**: sort all starts and all ends separately and walk through them, incrementing at a start and decrementing at an end, with ends processed before starts at equal times when a meeting ending at $t$ frees its room for one starting at $t$. The maximum counter value is the answer.

**Sweep lines in general** turn a set of intervals or geometric objects into **events** sorted by coordinate, processed with a running state: the number of active intervals, the set of active intervals in a balanced tree or heap (the skyline problem, Chapter 115), or a count per position via a difference array (Chapter 111). The tie-breaking order of events at equal coordinates encodes the open/closed semantics and is where bugs hide.

## Theory of searching, sorting and selection

The earlier sections prove the invariants and quote the costs. This section derives the costs exactly and adds the bounds that answer "can it be done faster?": the optimality of binary search and its alternatives when keys are unbounded or uniformly distributed; the exact expected comparison count of quicksort and the behaviour with equal keys; the counting argument behind median of medians; the correctness of radix sort; and what is known about sorting and selection beyond comparisons.

### Searching: optimality and two alternatives

**Binary search is optimal among comparison-based methods.** A search for the insertion point of $x$ in a sorted array of $n$ elements has $n+1$ possible answers, and each comparison of $x$ with an element has two outcomes, so a decision tree with fewer than $\lceil\log_2(n+1)\rceil$ levels cannot distinguish all answers (Chapter 108). Binary search halves the candidate interval at each step and attains the bound.

**Exponential (galloping) search** finds the insertion point $k$ without knowing $n$, or faster when $k$ is small: probe positions $1,2,4,8,\dots$ until $a_{2^j-1}\ge x$, then binary-search the last doubling interval. The first phase takes $\lceil\log_2(k+1)\rceil+1$ probes and the second at most $\lceil\log_2(k+1)\rceil$, so about $2\log_2k$ comparisons in total, independent of $n$. It is the right search for unbounded or streamed sorted data, and it is how Timsort's galloping merges a short run into a long one (Chapter 106).

**Interpolation search** guesses the position from the values, $\text{pos}=\text{lo}+\frac{x-a_\text{lo}}{a_\text{hi}-a_\text{lo}}(\text{hi}-\text{lo})$, as one opens a dictionary near the right letter. If the keys are drawn independently from a uniform distribution, the expected number of probes is $\log_2\log_2n+O(1)$ (Perl, Itai and Avni, 1978; Yao and Yao, 1976): each probe reduces the expected uncertainty from $m$ positions to about $\sqrt m$. It escapes the $\log_2n$ lower bound because it uses arithmetic on the keys, not only comparisons. The price is the worst case: on keys that grow exponentially, each probe advances by a single position and the search is linear.

```python
import math, random, sys

def t113_binary(a, x):
    lo, hi, probes = 0, len(a), 0
    while lo < hi:
        mid = (lo + hi) // 2
        probes += 1
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo, probes

def t113_exponential(a, x):
    probes, bound = 0, 1
    while bound <= len(a):
        probes += 1
        if a[bound - 1] >= x:
            break
        bound *= 2
    lo, hi = bound // 2, min(bound, len(a))   # the answer lies in [lo, hi]
    while lo < hi:
        mid = (lo + hi) // 2
        probes += 1
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo, probes

def t113_interpolation(a, x):
    lo, hi, probes = 0, len(a) - 1, 0
    while lo <= hi and a[lo] <= x <= a[hi]:
        probes += 1
        if a[hi] == a[lo]:
            pos = lo
        else:
            pos = lo + (x - a[lo]) * (hi - lo) // (a[hi] - a[lo])
        if a[pos] == x:
            return pos, probes
        if a[pos] < x:
            lo = pos + 1
        else:
            hi = pos - 1
    return -1, probes

t113_rng = random.Random(113)
for t113_n in (10 ** 3, 10 ** 5, 10 ** 6):
    a = sorted(t113_rng.sample(range(10 * t113_n), t113_n))
    keys = [a[t113_rng.randrange(t113_n)] for _ in range(2000)]
    worst_binary = max(t113_binary(a, x)[1] for x in keys)
    mean_interp = sum(t113_interpolation(a, x)[1] for x in keys) / len(keys)
    near = [a[t113_rng.randrange(min(32, t113_n))] for _ in range(2000)]
    mean_exp_near = sum(t113_exponential(a, x)[1] for x in near) / len(near)
    assert all(t113_exponential(a, x)[0] == t113_binary(a, x)[0] for x in keys[:200])
    print(f'n={t113_n:>8,}: binary {worst_binary} probes (ceil log2(n+1) = {math.ceil(math.log2(t113_n + 1))}); '
          f'interpolation mean {mean_interp:.2f} (log2 log2 n = {math.log2(math.log2(t113_n)):.2f}); '
          f'exponential, answer below 32: mean {mean_exp_near:.2f}')
t113_skewed = [2 ** i for i in range(60)]
print('keys 2^0..2^59, searching for 2^50: interpolation', t113_interpolation(t113_skewed, 2 ** 50)[1],
      'probes, binary', t113_binary(t113_skewed, 2 ** 50)[1], 'probes')
```

Binary search used exactly $\lceil\log_2(n+1)\rceil$ probes at worst (10, 17 and 20). Interpolation search on uniformly random keys averaged 2.9, 4.0 and 4.4 probes, tracking $\log_2\log_2n$ (3.3, 4.1 and 4.3), while on the keys $2^0,\dots,2^{59}$ it needed 51 probes to find $2^{50}$, against 6 for binary search. Exponential search for answers among the first 32 positions averaged about 8.4 probes regardless of $n$.

### Quicksort exactly

Let $C_n$ be the expected number of comparisons made by quicksort with a uniformly random pivot and a partition that compares each other element with the pivot once. The pivot's rank is uniform on $1,\dots,n$, and the two sides are then sorted independently, so

$$
C_n=n-1+\frac1n\sum_{k=1}^{n}\big(C_{k-1}+C_{n-k}\big)=n-1+\frac2n\sum_{k=0}^{n-1}C_k,\qquad C_0=0.
$$

Multiplying by $n$ and subtracting the same identity for $n-1$ removes the sum: $nC_n-(n-1)C_{n-1}=2(n-1)+2C_{n-1}$, that is, $nC_n=(n+1)C_{n-1}+2(n-1)$. Dividing by $n(n+1)$,

$$
\frac{C_n}{n+1}=\frac{C_{n-1}}{n}+\frac{2(n-1)}{n(n+1)}=\frac{C_{n-1}}{n}+\frac{4}{n+1}-\frac2n,
$$

and summing from 1 to $n$ gives $\frac{C_n}{n+1}=4(H_{n+1}-1)-2H_n=2H_n+\frac{4}{n+1}-4$, where $H_n=\sum_{j\le n}1/j$. Hence

$$
C_n=2(n+1)H_n-4n=2n\ln n-(4-2\gamma)n+O(\log n)\approx1.386\thinspace n\log_2n-2.85n,
$$

with $\gamma\approx0.577$ Euler's constant. Quicksort therefore makes about 39% more comparisons than the information-theoretic minimum $\log_2n!\approx n\log_2n-1.44n$, and is nevertheless faster in practice than merge sort because its inner loop is a sequential scan with few writes. The variance is $\Theta(n^2)$ (the standard deviation is about $0.65n$), so the number of comparisons concentrates: the relative spread shrinks like $1/\log n$.

**Equal keys.** The analysis assumes distinct keys. With many equal keys, the partition scheme matters. Lomuto's partition puts all elements equal to the pivot on one side, so an array of $n$ equal keys produces the split $(n-1,0)$ at every level and $\Theta(n^2)$ comparisons. Hoare's partition, whose two scans stop on keys equal to the pivot and swap them, splits equal keys evenly and costs $\Theta(n\log n)$. Three-way partitioning (the Dutch-flag scheme of the earlier section) removes all keys equal to the pivot in one pass, so an array with $d$ distinct values costs $O(n\log d)$ expected comparisons, and $O(n)$ when all keys are equal. Library sorts that use quicksort use one of the latter two.

```python
def t113_quicksort_comparisons(a, rng):
    comparisons, stack = 0, [(0, len(a) - 1)]
    a = list(a)
    while stack:
        lo, hi = stack.pop()
        if lo >= hi:
            continue
        p = rng.randint(lo, hi)
        a[p], a[hi] = a[hi], a[p]
        pivot, i = a[hi], lo
        for j in range(lo, hi):              # Lomuto: one comparison per element
            comparisons += 1
            if a[j] < pivot:
                a[i], a[j] = a[j], a[i]
                i += 1
        a[i], a[hi] = a[hi], a[i]
        stack += [(lo, i - 1), (i + 1, hi)]
    return comparisons

def t113_exact(n):
    harmonic = sum(1 / k for k in range(1, n + 1))
    return 2 * (n + 1) * harmonic - 4 * n

for t113_n in (100, 1000, 10000):
    runs = [t113_quicksort_comparisons(t113_rng.sample(range(10 ** 7), t113_n), t113_rng) for _ in range(40)]
    mean = sum(runs) / len(runs)
    sd = (sum((r - mean) ** 2 for r in runs) / (len(runs) - 1)) ** 0.5
    print(f'n={t113_n:>6}: mean {mean:,.0f} (sd {sd:,.0f}) comparisons; 2(n+1)H_n - 4n = {t113_exact(t113_n):,.0f}; '
          f'1.386 n log2 n = {1.386 * t113_n * math.log2(t113_n):,.0f}')

def t113_three_way_comparisons(a, rng):
    comparisons, stack, a = 0, [(0, len(a) - 1)], list(a)
    while stack:
        lo, hi = stack.pop()
        if lo >= hi:
            continue
        pivot = a[rng.randint(lo, hi)]
        lt, i, gt = lo, lo, hi + 1
        while i < gt:
            comparisons += 1
            if a[i] < pivot:
                a[lt], a[i] = a[i], a[lt]; lt += 1; i += 1
            elif a[i] > pivot:
                gt -= 1; a[i], a[gt] = a[gt], a[i]
            else:
                i += 1
        stack += [(lo, lt - 1), (gt, hi)]
    return comparisons
t113_equal = [7] * 2000
print('2,000 equal keys: Lomuto', t113_quicksort_comparisons(t113_equal, t113_rng),
      'comparisons; three-way', t113_three_way_comparisons(t113_equal, t113_rng))
```

Averaged over 40 random permutations, the counts (647, 10,887 and 154,997 for $n=100$, 1,000 and 10,000) agree with $2(n+1)H_n-4n$ (648, 10,986 and 155,772) to within about one standard error of the mean (the printed standard deviation divided by $\sqrt{40}$), and are well below the $1.386\thinspace n\log_2n$ leading term alone, because the linear correction $-2.85n$ is large at these sizes. On 2,000 equal keys, Lomuto's partition made 1,999,000 comparisons, exactly $\binom{2000}{2}$, and three-way partitioning made 2,000.

### Selection: median of medians, counted

**The counting argument.** Split the $n$ elements into $\lceil n/5\rceil$ groups of five (the last possibly smaller) and let $p$ be the median of the group medians. At least half of the groups, $\lceil\frac12\lceil n/5\rceil\rceil$ of them, have a median at least $p$, and each such group contributes three elements at least $p$ (its median and the two above it), except possibly the last, partial group and the group of $p$ itself. So at least $3\big(\lceil\frac12\lceil n/5\rceil\rceil-2\big)\ge\frac{3n}{10}-6$ elements are at least $p$, and symmetrically at least that many are at most $p$. Either side of the partition therefore has at most $\frac{7n}{10}+6$ elements, and the running time satisfies

$$
T(n)\le T(\lceil n/5\rceil)+T(7n/10+6)+cn.
$$

By substitution, $T(n)\le Dn$ for a suitable constant $D$: the right side is at most $D(n/5+1)+D(7n/10+6)+cn=Dn-\big(Dn/10-7D-cn\big)$, which is at most $Dn$ once $D\ge20c$ and $n\ge140$. The groups have size five because the sum of the fractions, $\frac15+\frac7{10}=\frac9{10}$, must be below one; with groups of three, $\frac13+\frac23=1$ and the recurrence gives $\Theta(n\log n)$ (Chapter 108's uneven split).

**How many comparisons selection needs.** The minimum needs $n-1$ comparisons and the minimum and maximum together $\lceil3n/2\rceil-2$ (Chapter 108). For the median, the best known lower bound is about $(2+\varepsilon)n$ comparisons for a small $\varepsilon>0$ (Dor and Zwick, 2001; earlier $2n-o(n)$ by Bent and John, 1985), and the best known deterministic algorithm uses about $2.95n$ (Dor and Zwick, 1999). Median of medians as written uses far more, which is why randomised quickselect (about $3.4n$ expected comparisons for the median) is used in practice, and why Floyd and Rivest's sampling refinement, which needs only $1.5n+o(n)$ comparisons in expectation, is the theoretically best randomised method.

```python
def t113_select(a, k, counter):
    """k-th smallest (0-based) by median of medians; counter[0] counts comparisons."""
    if len(a) <= 5:
        counter[0] += len(a) * (len(a) - 1) // 2      # charge a full insertion sort
        return sorted(a)[k]
    medians = []
    for i in range(0, len(a), 5):
        group = a[i:i + 5]
        counter[0] += len(group) * (len(group) - 1) // 2
        medians.append(sorted(group)[len(group) // 2])
    pivot = t113_select(medians, len(medians) // 2, counter)
    counter[0] += len(a)
    lower = [x for x in a if x < pivot]
    upper = [x for x in a if x > pivot]
    assert len(lower) <= 7 * len(a) // 10 + 6 and len(upper) <= 7 * len(a) // 10 + 6
    if k < len(lower):
        return t113_select(lower, k, counter)
    if k >= len(a) - len(upper):
        return t113_select(upper, k - (len(a) - len(upper)), counter)
    return pivot

for t113_n in (10 ** 3, 10 ** 4, 10 ** 5):
    data = t113_rng.sample(range(10 ** 8), t113_n)
    counter = [0]
    assert t113_select(data, t113_n // 2, counter) == sorted(data)[t113_n // 2]
    print(f'median of medians, n={t113_n:>7,}: {counter[0] / t113_n:.1f} n comparisons')
```

The recursion-size assertion (each side at most $\frac{7n}{10}+6$) held on every call. Charging a full sort of each group of five, the implementation used 8.9, 9.5 and 9.7 comparisons per element for $n=10^3$, $10^4$ and $10^5$: linear, with a constant that explains why the deterministic algorithm is a guarantee rather than a practical choice.

### Radix sort's correctness and sorting beyond comparisons

**Least-significant-digit radix sort is correct.** Claim: after the pass on digit $t$ (counting from the least significant), the keys are sorted by their last $t$ digits. For $t=1$ this is the correctness of the per-digit sort. Suppose it holds after pass $t$ and consider two keys after pass $t+1$. If their digits $t+1$ differ, the pass orders them by that digit, which is the most significant of the last $t+1$ digits. If the digits are equal, the per-digit sort is **stable**, so it keeps their order from pass $t$, which by induction is the order of their last $t$ digits. In both cases they are in the order of their last $t+1$ digits. The proof shows exactly where stability is needed; an unstable per-digit sort breaks the induction.

**Integer sorting.** On the word RAM, where keys are $w$-bit integers and arithmetic on words is constant time, sorting is not bound by $n\log n$: Han (2004) sorts in $O(n\log\log n)$ deterministic time and Han and Thorup (2002) in $O(n\sqrt{\log\log n})$ expected time, and whether $O(n)$ is possible for all $w$ is a long-standing open problem. These algorithms are not used in practice; the practical consequence is radix sort, linear for fixed-width keys, and the interview consequence is that the $\Omega(n\log n)$ bound must always be stated together with its model.

## Implementation laboratory

The laboratory implements the algorithms above and checks them against direct computation on random inputs, including duplicates, rotations with duplicates, touching intervals and equal keys for stability.

```python
import random, bisect, math, heapq, itertools
from functools import cmp_to_key

rng = random.Random(113)

def first_true(lo, hi, pred):
    while lo < hi:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo

for _ in range(2000):
    a = sorted(rng.randint(0, 9) for _ in range(rng.randint(0, 10)))
    x = rng.randint(-1, 10)
    assert first_true(0, len(a), lambda i: a[i] >= x) == bisect.bisect_left(a, x)
    assert first_true(0, len(a), lambda i: a[i] > x) == bisect.bisect_right(a, x)

def find_min_rotated(a):                      # distinct values
    return a[first_true(0, len(a), lambda i: a[i] <= a[-1])]

def search_rotated(a, target):                # duplicates allowed; returns True/False
    lo, hi = 0, len(a) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if a[mid] == target:
            return True
        if a[lo] == a[mid] == a[hi]:          # no information: shrink both ends
            lo += 1; hi -= 1
        elif a[lo] <= a[mid]:                 # left half [lo, mid] sorted
            if a[lo] <= target < a[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        else:                                 # right half [mid, hi] sorted
            if a[mid] < target <= a[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
    return False

for _ in range(2000):
    base = sorted(rng.sample(range(20), rng.randint(1, 10)))
    k = rng.randrange(len(base)); rot = base[k:] + base[:k]
    assert find_min_rotated(rot) == min(base)
    dup = sorted(rng.randint(0, 4) for _ in range(rng.randint(1, 9)))
    k = rng.randrange(len(dup)); rot = dup[k:] + dup[:k]
    t = rng.randint(-1, 5)
    assert search_rotated(rot, t) == (t in rot)

def find_peak(a):
    return first_true(0, len(a) - 1, lambda i: a[i] > a[i + 1])
for _ in range(1000):
    a = [rng.randint(0, 5) for _ in range(rng.randint(1, 10))]
    a = [x * 10 + i % 2 for i, x in enumerate(a)]          # neighbours distinct
    if any(a[i] == a[i + 1] for i in range(len(a) - 1)):
        continue
    p = find_peak(a)
    assert (p == 0 or a[p] > a[p - 1]) and (p == len(a) - 1 or a[p] > a[p + 1])

# Binary search on the answer.
def min_eating_speed(piles, h):
    return first_true(1, max(piles) + 1, lambda s: sum(-(-p // s) for p in piles) <= h)
def ship_capacity(weights, days):
    def feasible(c):
        need, load = 1, 0
        for w in weights:
            if load + w > c:
                need += 1; load = 0
            load += w
        return need <= days
    return first_true(max(weights), sum(weights) + 1, feasible)
def brute_ship(weights, days):
    best = float("inf")
    for cuts in itertools.combinations(range(1, len(weights)), min(days, len(weights)) - 1):
        parts = [sum(weights[i:j]) for i, j in zip((0,) + cuts, cuts + (len(weights),))]
        best = min(best, max(parts))
    return best
for _ in range(400):
    piles = [rng.randint(1, 20) for _ in range(rng.randint(1, 5))]; h = rng.randint(len(piles), 30)
    s = min_eating_speed(piles, h)
    assert sum(-(-p // s) for p in piles) <= h and (s == 1 or sum(-(-p // (s - 1)) for p in piles) > h)
    w = [rng.randint(1, 9) for _ in range(rng.randint(1, 7))]; d = rng.randint(1, len(w))
    assert ship_capacity(w, d) == brute_ship(w, d)

def max_min_distance(positions, k):
    positions = sorted(positions)
    def can(d):                                # can we place k objects with gaps >= d?
        count, last = 1, positions[0]
        for p in positions[1:]:
            if p - last >= d:
                count += 1; last = p
        return count >= k
    # can(d) is true for small d and false for large d: find the first d where it fails, minus one.
    return first_true(1, positions[-1] - positions[0] + 2, lambda d: not can(d)) - 1
for _ in range(300):
    pos = rng.sample(range(30), rng.randint(2, 7)); k = rng.randint(2, len(pos))
    best = max(min(b - a for a, b in zip(c, c[1:])) for c in itertools.combinations(sorted(pos), k))
    assert max_min_distance(pos, k) == best

def kth_in_table(m, n, k):
    return first_true(1, m * n + 1, lambda v: sum(min(v // i, n) for i in range(1, m + 1)) >= k)
for _ in range(200):
    m, n = rng.randint(1, 6), rng.randint(1, 6); k = rng.randint(1, m * n)
    assert kth_in_table(m, n, k) == sorted(i * j for i in range(1, m + 1) for j in range(1, n + 1))[k - 1]

def median_two_sorted(A, B):
    if len(A) > len(B):
        A, B = B, A
    m, n = len(A), len(B); half = (m + n + 1) // 2
    lo, hi = 0, m
    while lo <= hi:
        i = (lo + hi) // 2; j = half - i
        a_left = A[i - 1] if i > 0 else -math.inf
        a_right = A[i] if i < m else math.inf
        b_left = B[j - 1] if j > 0 else -math.inf
        b_right = B[j] if j < n else math.inf
        if a_left <= b_right and b_left <= a_right:
            if (m + n) % 2:
                return max(a_left, b_left)
            return (max(a_left, b_left) + min(a_right, b_right)) / 2
        if a_left > b_right:
            hi = i - 1
        else:
            lo = i + 1
for _ in range(1000):
    A = sorted(rng.randint(0, 9) for _ in range(rng.randint(0, 6)))
    B = sorted(rng.randint(0, 9) for _ in range(rng.randint(1 if not A else 0, 6)))
    merged = sorted(A + B); L = len(merged)
    expected = merged[L // 2] if L % 2 else (merged[L // 2 - 1] + merged[L // 2]) / 2
    assert median_two_sorted(A, B) == expected

# Sorting algorithms, stability, inversions.
def insertion_sort(a):
    a = a[:]
    for i in range(1, len(a)):
        x, j = a[i], i - 1
        while j >= 0 and a[j] > x:
            a[j + 1] = a[j]; j -= 1
        a[j + 1] = x
    return a

def merge_sort_count(a):
    """Return (sorted list, number of inversions)."""
    if len(a) <= 1:
        return a[:], 0
    mid = len(a) // 2
    left, x = merge_sort_count(a[:mid]); right, y = merge_sort_count(a[mid:])
    out, i, j, inv = [], 0, 0, x + y
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:                       # <= keeps it stable
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1; inv += len(left) - i
    out += left[i:] + right[j:]
    return out, inv

def quicksort(a, rng=rng):
    a = a[:]
    def sort(lo, hi):                              # sorts a[lo:hi] in place, three-way partition
        while hi - lo > 1:
            pivot = a[rng.randrange(lo, hi)]
            lt, i, gt = lo, lo, hi
            while i < gt:
                if a[i] < pivot:
                    a[lt], a[i] = a[i], a[lt]; lt += 1; i += 1
                elif a[i] > pivot:
                    gt -= 1; a[gt], a[i] = a[i], a[gt]
                else:
                    i += 1
            if lt - lo < hi - gt:                  # recurse on the smaller side, loop on the larger
                sort(lo, lt); lo = gt
            else:
                sort(gt, hi); hi = lt
    sort(0, len(a))
    return a

def counting_sort_by_key(items, key, k):
    counts = [0] * (k + 1)
    for it in items:
        counts[key(it)] += 1
    for v in range(1, k + 1):
        counts[v] += counts[v - 1]                 # counts[v] = number of keys <= v
    out = [None] * len(items)
    for it in reversed(items):                     # backwards: stable
        counts[key(it)] -= 1; out[counts[key(it)]] = it
    return out

def radix_sort(nums, base=10):
    if not nums:
        return []
    exp, out = 1, nums[:]
    while max(nums) // exp:
        out = counting_sort_by_key(out, lambda x: (x // exp) % base, base - 1)
        exp *= base
    return out

for _ in range(1500):
    a = [rng.randint(0, 9) for _ in range(rng.randint(0, 12))]
    assert insertion_sort(a) == sorted(a) == quicksort(a) == merge_sort_count(a)[0]
    assert merge_sort_count(a)[1] == sum(a[i] > a[j] for i in range(len(a)) for j in range(i + 1, len(a)))
    assert radix_sort([x * 37 for x in a]) == sorted(x * 37 for x in a)
    tagged = [(rng.randint(0, 3), i) for i in range(rng.randint(0, 10))]
    assert counting_sort_by_key(tagged, lambda t: t[0], 3) == sorted(tagged, key=lambda t: t[0])   # stable like sorted()

def largest_number(nums):
    order = sorted(map(str, nums), key=cmp_to_key(lambda a, b: -1 if a + b > b + a else (1 if a + b < b + a else 0)))
    s = "".join(order)
    return "0" if s and s[0] == "0" else s
for _ in range(300):
    nums = [rng.randint(0, 40) for _ in range(rng.randint(1, 5))]
    assert largest_number(nums) == str(max(int("".join(map(str, p))) for p in itertools.permutations(nums)))

# Selection: quickselect and median of medians.
def quickselect(a, k):                             # k-th smallest, 0-indexed
    a = a[:]
    while True:
        pivot = a[rng.randrange(len(a))]
        lows = [x for x in a if x < pivot]; pivots = [x for x in a if x == pivot]
        if k < len(lows):
            a = lows
        elif k < len(lows) + len(pivots):
            return pivot
        else:
            k -= len(lows) + len(pivots); a = [x for x in a if x > pivot]

def median_of_medians(a, k):
    if len(a) <= 5:
        return sorted(a)[k]
    medians = [sorted(a[i:i + 5])[len(a[i:i + 5]) // 2] for i in range(0, len(a), 5)]
    pivot = median_of_medians(medians, len(medians) // 2)
    lows = [x for x in a if x < pivot]; highs = [x for x in a if x > pivot]
    equal = len(a) - len(lows) - len(highs)
    if k < len(lows):
        return median_of_medians(lows, k)
    if k < len(lows) + equal:
        return pivot
    return median_of_medians(highs, k - len(lows) - equal)

for _ in range(800):
    a = [rng.randint(0, 20) for _ in range(rng.randint(1, 40))]; k = rng.randrange(len(a))
    assert quickselect(a, k) == median_of_medians(a, k) == sorted(a)[k]

def sort_colors(a):
    a = a[:]; lt, i, gt = 0, 0, len(a)
    while i < gt:
        if a[i] == 0:
            a[lt], a[i] = a[i], a[lt]; lt += 1; i += 1
        elif a[i] == 2:
            gt -= 1; a[gt], a[i] = a[i], a[gt]
        else:
            i += 1
    return a
for _ in range(500):
    a = [rng.randint(0, 2) for _ in range(rng.randint(0, 12))]
    assert sort_colors(a) == sorted(a)

# Intervals (touching intervals [1,2],[2,3] are treated as overlapping).
def merge_intervals(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out
def covered_points(iv):
    return {x for s, e in iv for x in range(2 * s, 2 * e + 1)}     # doubled to see touching vs gap
def erase_overlap(iv):                                # minimum removals; touching allowed to coexist here
    kept, end = 0, -math.inf
    for s, e in sorted(iv, key=lambda t: t[1]):
        if s >= end:
            kept += 1; end = e
    return len(iv) - kept
def min_rooms(iv):
    events = sorted([(s, 1) for s, e in iv] + [(e, -1) for s, e in iv])   # ends (-1) before starts at ties
    cur = best = 0
    for _, d in events:
        cur += d; best = max(best, cur)
    return best
def min_rooms_heap(iv):
    ends = []
    for s, e in sorted(iv):
        if ends and ends[0] <= s:
            heapq.heapreplace(ends, e)
        else:
            heapq.heappush(ends, e)
    return len(ends)

for _ in range(1500):
    iv = []
    for _ in range(rng.randint(0, 7)):
        s = rng.randint(0, 10); iv.append([s, s + rng.randint(1, 4)])
    merged = merge_intervals(iv)
    assert covered_points(merged) == covered_points(iv)
    assert all(a[1] < b[0] for a, b in zip(merged, merged[1:]))
    best_keep = max((len(c) for r in range(len(iv) + 1) for c in itertools.combinations(sorted(iv), r)
                     if all(x[1] <= y[0] for x, y in zip(c, c[1:]))), default=0)
    assert erase_overlap(iv) == len(iv) - best_keep
    max_overlap = max((sum(s <= t < e for s, e in iv) for t in range(0, 16)), default=0)
    assert min_rooms(iv) == min_rooms_heap(iv) == max_overlap
print("binary search, sorting, selection and interval checks pass")
```

All checks pass in the recorded run. The single `first_true` routine reproduces `bisect_left` and `bisect_right` exactly; the rotated-array search is correct with duplicates, the peak finder always returns a true peak, and the answer-space searches (eating speed, shipping capacity against an exhaustive search over all splits, maximum minimum distance, the $k$-th element of a multiplication table, and the median of two sorted arrays) agree with brute force. The sorting implementations agree with `sorted`, merge sort counts inversions correctly, counting sort is stable (it orders tagged items exactly as Python's stable sort does), radix sort is correct, and the concatenation comparator yields the largest number among all permutations. Quickselect and median of medians agree with sorting, and the three interval algorithms agree with exhaustive checks, including the sweep-line tie rule (ends before starts) that lets a meeting ending at time $t$ free its room for one starting at $t$.

## Interview questions with model answers

**"How do you avoid off-by-one errors in binary search?"** Fix a convention and its invariant (the answer lies in `[lo, hi]` with `hi` possibly `n`), derive each update from the invariant, and check termination: `mid` must be strictly less than `hi` so that both updates shrink the interval.

**"When can you binary-search the answer?"** When the answer is a value in an ordered range and feasibility is monotone in it ("if capacity $c$ works, any larger capacity works"), with a feasibility check that is cheaper than optimizing directly.

**"Merge sort or quicksort?"** Merge sort: guaranteed $O(n\log n)$, stable, needs $O(n)$ memory, natural for linked lists and external sorting. Quicksort: in place, faster in practice due to locality, expected $O(n\log n)$ with random pivots, not stable; three-way partitioning for duplicates.

**"How do you find the $k$-th largest element?"** Quickselect in expected $O(n)$; a size-$k$ min-heap in $O(n\log k)$ for streams or small $k$; median of medians for guaranteed $O(n)$.

**"Why sort intervals by end time for the maximum set of non-overlapping intervals?"** Choosing the interval that ends first leaves the most room for the rest; an exchange argument shows some optimal solution starts with it. Sorting by start or by length fails on simple counterexamples (a long interval that starts first blocks two short ones).

## Hard interview questions with worked answers

**Q1. "Search a sorted array of unknown length (you can call `get(i)`, which returns infinity beyond the end)."** Find a bound by exponential search: check indices 1, 2, 4, 8, ... until `get(hi) >= target`, then binary-search in `[hi / 2, hi]`. Both phases are $O(\log p)$, where $p$ is the target's position.

**Q2. "Count pairs $i<j$ with $a_i>2a_j$ (reverse pairs) in $O(n\log n)$."** Modify merge sort: before merging two sorted halves, count, with two pointers, for each element of the left half how many elements of the right half satisfy $a_i>2a_j$ (the pointer into the right half only advances as $a_i$ increases), then merge normally. Each level costs $O(n)$, so $O(n\log n)$ in total.

**Q3. "Design an efficient way to find the $k$-th smallest pair distance $|a_i-a_j|$ among all pairs."** Sort the array; binary-search the distance $d$; count pairs with distance at most $d$ with a two-pointer sweep in $O(n)$; the smallest $d$ with count at least $k$ is the answer. Total $O(n\log n+n\log R)$ for value range $R$.

## Exercises

**Exercise 113.1.** Give the predicate for finding the last index $i$ with `a[i] <= x` using `first_true`.

*Solution.* `first_true(0, n, lambda i: a[i] > x) - 1`; the result is $-1$ if no element is at most `x`.

**Exercise 113.2.** Prove that counting sort, as implemented with a backward pass, is stable.

*Solution.* After the prefix-sum step, `counts[v]` is one past the last output position for key `v`. Processing the input backwards, the last item with key `v` goes to the last position for `v`, the previous one just before it, and so on; so items with equal keys appear in the output in their input order.

**Exercise 113.3.** Given meeting intervals and a number of rooms $r$, decide whether all meetings can be scheduled. What changes if each meeting must stay in one room and rooms differ in capacity?

*Solution.* With identical rooms, feasible if and only if the maximum overlap (sweep line) is at most $r$, since the greedy heap assignment uses exactly that many rooms. With capacities, it becomes an assignment problem: process meetings by start time and assign each to the smallest free room with enough capacity (a balanced tree of free rooms by capacity); this greedy is not always optimal in general variants, and the problem can require matching or flow formulations (Chapter 125).

**Exercise 113.4.** Given sorted timestamps and a query time, return the $k$ timestamps closest to the query (ties prefer the smaller timestamp), in $O(\log n+k)$ time.

*Solution.* Binary-search the insertion point of the query, then expand two pointers outwards: at each step take the left candidate if it is at least as close as the right one (ties to the smaller timestamp, which is the left one), otherwise the right one. The chosen timestamps form a contiguous block, so the result is the slice between the final pointers. An alternative binary-searches directly for the left end of the block of $k$ in $O(\log(n-k)+k)$.

```python
import bisect, random

def k_closest(ts, q, k):
    hi = bisect.bisect_left(ts, q); lo = hi - 1
    for _ in range(k):
        if lo >= 0 and (hi >= len(ts) or q - ts[lo] <= ts[hi] - q): lo -= 1
        else: hi += 1
    return ts[lo + 1:hi]

r = random.Random(1134)
for _ in range(500):
    ts = sorted(r.sample(range(0, 60), r.randint(1, 15))); q = r.randint(-5, 65); k = r.randint(1, len(ts))
    assert k_closest(ts, q, k) == sorted(sorted(ts, key=lambda t: (abs(t - q), t))[:k])
```

**Exercise 113.5.** An array is non-decreasing up to a maximum and non-increasing after it, and the maximum may be a flat plateau. Return the first index of the maximum. When does binary search work, and when must it fail?

*Solution.* With strictly increasing then strictly decreasing values, compare $a_m$ with $a_{m+1}$: if $a_m<a_{m+1}$ the peak is to the right, otherwise at $m$ or to the left; this predicate is monotone, so binary search finds the peak in $O(\log n)$. With plateaus allowed *outside* the maximum (equal neighbours on the slopes), $a_m=a_{m+1}$ does not say on which side the peak lies, and no algorithm can beat $O(n)$ in the worst case: an adversary can hide a single higher element anywhere in a long flat stretch. With plateaus only at the maximum (strict slopes), equality means $m$ is on the plateau, and the first index of the plateau is found by a second binary search, restricted to the indices up to the one found, for the first index whose value equals the maximum (on that range the values are non-decreasing, so the predicate is monotone; on the whole array it is not). The laboratory checks the strict-slope version against a linear scan.

```python
def first_peak_strict_slopes(a):
    lo, hi = 0, len(a) - 1
    while lo < hi:                                  # some index of the maximum
        m = (lo + hi) // 2
        if a[m] < a[m + 1]: lo = m + 1
        else: hi = m
    peak, found = a[lo], lo
    lo, hi = 0, found                               # a[0..found] is non-decreasing, so this predicate is monotone
    while lo < hi:
        m = (lo + hi) // 2
        if a[m] < peak: lo = m + 1
        else: hi = m
    return lo

for _ in range(500):
    up = sorted(r.sample(range(0, 50), r.randint(0, 8))); top = (max(up) if up else 0) + r.randint(1, 5)
    down = sorted(r.sample(range(0, top), r.randint(0, min(8, top))), reverse=True)
    a = up + [top] * r.randint(1, 4) + down
    assert first_peak_strict_slopes(a) == a.index(max(a))
```

**Exercise 113.6.** Find the smallest divisor $d$ such that $\sum_i\lceil a_i/d\rceil\le T$ (with $T\ge n$).

*Solution.* The sum is non-increasing in $d$, so binary search on $d\in[1,\max a_i]$ with the predicate "the sum is at most $T$"; each evaluation costs $O(n)$, total $O(n\log\max a)$. The bound $T\ge n$ guarantees that $d=\max a_i$ is feasible (every term is 1).

```python
def smallest_divisor(a, T):
    lo, hi = 1, max(a)
    while lo < hi:
        d = (lo + hi) // 2
        if sum(-(-x // d) for x in a) <= T: hi = d
        else: lo = d + 1
    return lo

for _ in range(300):
    a = [r.randint(1, 40) for _ in range(r.randint(1, 8))]; T = r.randint(len(a), 3 * len(a) + 10)
    assert smallest_divisor(a, T) == min(d for d in range(1, max(a) + 1) if sum(-(-x // d) for x in a) <= T)
```

**Exercise 113.7.** Insert a record into a list sorted by key so that records with equal keys keep their insertion order (the list stays stably sorted). Which `bisect` function is correct, and why?

*Solution.* `bisect_right` (equivalently `insort_right`) on the keys: it places the new record after all existing records with the same key, preserving the order of insertion among equal keys. `bisect_left` would place it before them and reverse their insertion order. With a separate list of keys (or Python 3.10's `key=` argument), the record list and key list are updated at the same index.

```python
def stable_insert(records, keys, rec):
    i = bisect.bisect_right(keys, rec[0]); keys.insert(i, rec[0]); records.insert(i, rec)

for _ in range(200):
    incoming = [(r.randint(0, 4), n) for n in range(15)]; records, keys = [], []
    for rec in incoming: stable_insert(records, keys, rec)
    assert records == sorted(incoming, key=lambda t: t[0])       # Python's sort is stable
```

**Exercise 113.8.** Merge two sorted arrays in place, where the first has enough trailing space for the second, in $O(m+n)$ time and $O(1)$ extra space.

*Solution.* Fill from the back: compare the largest remaining elements of both arrays and write the larger at the last free position. Writing from the back never overwrites an unread element of the first array, because the write position is always at least the read position of the first array (it exceeds it by the number of second-array elements not yet placed).

```python
def merge_in_place(a, m, b, n):
    i, j, w = m - 1, n - 1, m + n - 1
    while j >= 0:
        if i >= 0 and a[i] > b[j]: a[w] = a[i]; i -= 1
        else: a[w] = b[j]; j -= 1
        w -= 1

for _ in range(300):
    x = sorted(r.randint(0, 20) for _ in range(r.randint(0, 8))); y = sorted(r.randint(0, 20) for _ in range(r.randint(0, 8)))
    a = x + [None] * len(y); merge_in_place(a, len(x), y, len(y))
    assert a == sorted(x + y)
```

**Exercise 113.9.** Given intervals, find the minimum number to remove so that the rest do not overlap (touching endpoints allowed).

*Solution.* Keep the maximum number of non-overlapping intervals by the earliest-end greedy (Chapter 121) and remove the rest: $n-$(maximum compatible set). Sort by end, $O(n\log n)$.

```python
import itertools
def min_removals(iv):
    kept, end = 0, float("-inf")
    for s, e in sorted(iv, key=lambda t: t[1]):
        if s >= end: kept += 1; end = e
    return len(iv) - kept

for _ in range(300):
    iv = [(s, s + r.randint(1, 4)) for s in (r.randint(0, 10) for _ in range(r.randint(0, 7)))]
    best = max(k for k in range(len(iv) + 1) for c in itertools.combinations(sorted(iv), k)
               if all(p[1] <= q[0] for p, q in zip(c, c[1:])))
    assert min_removals(iv) == len(iv) - best
```

## Reference problem bank: sorting and selection

The following worked problems retain the earlier ML reference's algorithm examples in their DSA subject chapter. Use them as additional implementation and proof practice after the main treatment. Their complete executable block uses its own seeded checks.

#### Properties and the lower bound

A sort is *stable* if equal keys keep their input order, which matters when sorting by several keys in succession (sort by the secondary key, then stably by the primary) and in radix sort. It is *in place* if it uses $O(1)$ extra memory beyond the input, though recursion may still use $O(\log n)$ stack, so "in place" does not mean constant memory. It is *adaptive* if it runs faster on nearly sorted input. Python's built-in sort (Timsort, a merge-sort hybrid that exploits existing runs) is stable, adaptive, and $O(n\log n)$ in the worst case; sorting by a `key` function computes each key once, while a comparator via `functools.cmp_to_key` is called $O(n\log n)$ times and must define a consistent total order.

**The comparison lower bound.** Any algorithm that sorts by pairwise comparisons can be drawn as a binary decision tree whose leaves are the $n!$ possible orderings. A tree of depth $d$ has at most $2^d$ leaves, so the worst case needs $d\ge\log_2n!=n\log_2n-n\log_2e+O(\log n)$ comparisons, by Stirling's formula; by Kraft's inequality, the *average* depth over all leaves is at least $\log_2n!$ as well. The laboratory counts merge-sort comparisons on random permutations: 16, 295, and 8,952 for $n=8$, 64, and 1,024, against $\log_2n!$ of 15.3, 296.0, and 8,769. A single input can use slightly fewer comparisons than $\log_2n!$ (as the $n=64$ case shows), since the bound holds for the worst case and on average, not for every input. Counting and radix sorts beat $n\log n$ because they do not compare: they use the keys' values as array indices.

#### Elementary and divide-and-conquer sorts

**Insertion sort** shifts each element left past larger ones. Its running time is $O(n+I)$, where $I$ is the number of inversions, so it is $O(n)$ on sorted input and $O(n^2)$ on reversed input; it is the method of choice for small or nearly sorted arrays and is used inside hybrid sorts for short runs. Bubble sort and selection sort are $O(n^2)$ in all cases that matter and are mainly of historical interest; selection sort makes only $O(n)$ swaps.

**Merge sort** splits the array, sorts both halves, and merges them in linear time. The recurrence $T(n)=2T(n/2)+O(n)$ gives $O(n\log n)$ in every case, with $O(n)$ extra memory. Taking from the left half on ties makes it stable. Merging also *counts inversions*: when an element of the right half is output before $k$ remaining elements of the left half, it forms an inversion with each of them, so adding $k$ at that moment counts all inversions in $O(n\log n)$. The inversion count measures how far a ranking is from sorted, and Kendall's tau between two rankings is $1-4I/(n(n-1))$. The same merge pattern counts "reverse pairs" with $a_i>2a_j$ (count with a separate pointer before merging, because the condition differs from the sort order) and the number of smaller elements to the right of each element (merge indices, adding the number of right-half elements already passed). Merge sort is also the natural sort for linked lists, which have no random access, and for external sorting of data larger than memory, which merges sorted runs from disk with a heap.

**Quicksort** partitions around a pivot and recurses on both sides. The *Lomuto* scheme keeps elements smaller than the pivot to the left of a boundary and swaps the pivot into place at the end; the *Hoare* scheme moves two pointers inward, swapping out-of-place pairs, does fewer swaps, and returns a split point rather than the pivot's final position. With a fixed pivot choice, sorted input produces maximally unbalanced partitions and $O(n^2)$ time. A *random* pivot makes the expected time $O(n\log n)$ for every input: two elements $i<j$ of the sorted order are compared exactly when one of them is the first pivot chosen from the range between them, which has probability $2/(j-i+1)$, so the expected number of comparisons is $\sum_{i<j}2/(j-i+1)\le2n\ln n$. Many equal keys degrade two-way partitioning; *three-way partitioning* (the Dutch national flag invariant of Chapter 111) groups keys equal to the pivot and never recurses on them, making arrays with few distinct keys linear. Recursing on the smaller part first (or pushing the larger part on an explicit stack) bounds the stack depth by $O(\log n)$. Quicksort is often the fastest comparison sort in practice because its inner loop is simple and sequential in memory, but it is not stable.

**Heapsort** builds a heap in $O(n)$ and extracts the maximum $n$ times, for $O(n\log n)$ worst-case time and $O(1)$ extra memory, but with poor cache behaviour and no stability (Chapter 115).

| Algorithm | Best | Average | Worst | Extra memory | Stable |
|---|---|---|---|---|---|
| Insertion | $O(n)$ | $O(n^2)$ | $O(n^2)$ | $O(1)$ | yes |
| Merge | $O(n\log n)$ | $O(n\log n)$ | $O(n\log n)$ | $O(n)$ | yes |
| Quicksort (random pivot) | $O(n\log n)$ | $O(n\log n)$ | $O(n^2)$ | $O(\log n)$ stack | no |
| Heapsort | $O(n\log n)$ | $O(n\log n)$ | $O(n\log n)$ | $O(1)$ | no |
| Counting | $O(n+K)$ | $O(n+K)$ | $O(n+K)$ | $O(n+K)$ | yes |
| Radix ($d$ digits, base $b$) | $O(d(n+b))$ | $O(d(n+b))$ | $O(d(n+b))$ | $O(n+b)$ | yes |

#### Selection

**Quickselect** finds the $k$-th smallest element by partitioning and recursing only into the side containing position $k$. With a random pivot the expected time is $O(n)$, since the expected size of the remaining part shrinks geometrically: $T(n)\le T(3n/4)+O(n)$ in expectation, as a random pivot lands in the middle half with probability $\frac12$. The worst case is $O(n^2)$. *Median of medians* guarantees $O(n)$: split into groups of five, take each group's median, recursively find the median of those medians, and partition around it. At least $3/10$ of the elements are smaller than this pivot and $3/10$ larger, so $T(n)\le T(n/5)+T(7n/10)+O(n)$, and since $\frac15+\frac7{10}<1$ the total is linear. Its constant is large, so in practice randomized quickselect is preferred (introselect switches to median of medians only when progress stalls). For the $k$ largest of a stream, a heap of size $k$ costs $O(n\log k)$ with $O(k)$ memory; partial sorting (`heapq.nsmallest`, `numpy.partition`) avoids sorting everything.

#### Non-comparison sorts

**Counting sort** counts each key in $\lbrace0,\dots,K-1\rbrace$, converts counts into starting positions by a prefix sum, and places each element at its key's next position, scanning the input in order so that the sort is stable, in $O(n+K)$. **Radix sort** sorts by digits from least to most significant with a stable counting sort per digit; stability is essential, because the order established by lower digits must survive sorting by higher ones. Signed integers are shifted by the minimum, or negatives are sorted separately. With $d$ digits in base $b$, the cost is $O(d(n+b))$. **Bucket sort** distributes values that are roughly uniform on $[0,1)$ into $n$ buckets and sorts each with insertion sort, in expected $O(n)$; adversarial inputs that land in one bucket make it quadratic. **Coordinate compression** maps arbitrary values to ranks $0,\dots,m-1$ by sorting the distinct values and binary searching, so that counting arrays and Fenwick trees (Chapter 124) can index them.

#### Sorting as a problem-solving step

**Custom orders.** The largest number formed by concatenating integers sorts strings by the rule "$a$ before $b$ when $ab>ba$". This comparator is a valid total order (it is transitive, which can be shown by comparing the numbers $ab$ and $ba$ as $a\cdot10^{|b|}+b$ and $b\cdot10^{|a|}+a$), and the result must be normalized when all inputs are zero. Envelopes nest only if both width and height increase: sorting by width ascending and, for equal widths, height *descending* prevents two envelopes of the same width from both entering the increasing subsequence of heights, which then reduces to LIS (Chapter 120).

**Nearly sorted data.** If every element is within $k$ positions of its sorted place, a min-heap of size $k+1$ outputs the sorted sequence in $O(n\log k)$, since the smallest remaining element must be among the next $k+1$. Merging a sorted array into another with spare room at the end fills from the back, which never overwrites unread elements and needs no extra memory.

**Ties and keys.** Specify tie-breaking explicitly (meeting intervals that end and start at the same time, Chapter 115), and when sorting tuples, remember that ties fall through to the next field. Sorting large objects is cheaper through an index array or by key.

```python
import random, math, heapq, functools, itertools, bisect
R = random.Random(7)
def check(name, fn, ref, gen, trials=300):
    for _ in range(trials):
        args = gen(); got, want = fn(*args), ref(*args)
        assert got == want, (name, args, got, want)
    print(f"{name:34s} ok ({trials} random cases against brute force)")
ri = lambda n, lo, hi: [R.randint(lo, hi) for _ in range(n)]

def insertion_sort(a):                                # adaptive: O(n + inversions)
    a = a[:]
    for i in range(1, len(a)):
        x, j = a[i], i - 1
        while j >= 0 and a[j] > x: a[j + 1] = a[j]; j -= 1
        a[j + 1] = x
    return a
comparisons = 0
def merge_sort(a, key=lambda x: x):                   # stable; returns (sorted list, inversion count)
    global comparisons
    if len(a) <= 1: return a[:], 0
    m = len(a) // 2; L, x = merge_sort(a[:m], key); Rr, y = merge_sort(a[m:], key); out, i, j, inv = [], 0, 0, x + y
    while i < len(L) and j < len(Rr):
        comparisons += 1
        if key(L[i]) <= key(Rr[j]): out.append(L[i]); i += 1          # <= : equal keys keep their left-first order
        else: out.append(Rr[j]); j += 1; inv += len(L) - i           # Rr[j] jumps over every remaining left element
    out += L[i:] + Rr[j:]; return out, inv
def lomuto(a, lo, hi):                                # pivot a[hi]; a[lo..i) < pivot
    p = a[hi]; i = lo
    for j in range(lo, hi):
        if a[j] < p: a[i], a[j] = a[j], a[i]; i += 1
    a[i], a[hi] = a[hi], a[i]; return i
def quicksort(a):
    a = a[:]; stack = [(0, len(a) - 1)]
    while stack:                                      # explicit stack; push the larger part first so the smaller is processed next
        lo, hi = stack.pop()
        if lo >= hi: continue
        r = R.randint(lo, hi); a[r], a[hi] = a[hi], a[r]           # random pivot defeats sorted inputs
        p = lomuto(a, lo, hi)
        parts = sorted([(lo, p - 1), (p + 1, hi)], key=lambda t: t[1] - t[0], reverse=True)
        stack.extend(parts)
    return a
def hoare(a, lo, hi):                                 # returns j with a[lo..j] <= pivot <= a[j+1..hi]
    p = a[(lo + hi) // 2]; i, j = lo - 1, hi + 1
    while True:
        i += 1
        while a[i] < p: i += 1
        j -= 1
        while a[j] > p: j -= 1
        if i >= j: return j
        a[i], a[j] = a[j], a[i]
def quicksort_hoare(a):
    a = a[:]
    def qs(lo, hi):
        if lo < hi: p = hoare(a, lo, hi); qs(lo, p); qs(p + 1, hi)
    qs(0, len(a) - 1); return a
def quicksort3(a):                                    # three-way partition: equal keys are never recursed on
    a = a[:]
    def qs(lo, hi):
        if lo >= hi: return
        p = a[R.randint(lo, hi)]; lt, i, gt = lo, lo, hi
        while i <= gt:
            if a[i] < p: a[lt], a[i] = a[i], a[lt]; lt += 1; i += 1
            elif a[i] > p: a[i], a[gt] = a[gt], a[i]; gt -= 1
            else: i += 1
        qs(lo, lt - 1); qs(gt + 1, hi)
    qs(0, len(a) - 1); return a
def quickselect(a, k):                                # k-th smallest (0-based), expected O(n)
    a = a[:]; lo, hi = 0, len(a) - 1
    while True:
        if lo == hi: return a[lo]
        r = R.randint(lo, hi); a[r], a[hi] = a[hi], a[r]; p = lomuto(a, lo, hi)
        if k == p: return a[p]
        if k < p: hi = p - 1
        else: lo = p + 1
def median_of_medians_select(a, k):                   # deterministic O(n)
    if len(a) <= 5: return sorted(a)[k]
    meds = [sorted(a[i:i + 5])[len(a[i:i + 5]) // 2] for i in range(0, len(a), 5)]
    p = median_of_medians_select(meds, len(meds) // 2)
    L = [x for x in a if x < p]; E = [x for x in a if x == p]; G = [x for x in a if x > p]
    if k < len(L): return median_of_medians_select(L, k)
    if k < len(L) + len(E): return p
    return median_of_medians_select(G, k - len(L) - len(E))
def counting_sort(a, key, K):                         # stable; keys in range(K)
    cnt = [0] * (K + 1)
    for x in a: cnt[key(x) + 1] += 1
    for i in range(K): cnt[i + 1] += cnt[i]           # cnt[k] = first output position for key k
    out = [None] * len(a)
    for x in a: out[cnt[key(x)]] = x; cnt[key(x)] += 1
    return out
def radix_sort(a, base=10):                           # LSD radix for signed ints: shift by the minimum
    if not a: return []
    mn = min(a); b = [x - mn for x in a]; mx = max(b); exp = 1
    while mx // exp: b = counting_sort(b, lambda x: x // exp % base, base); exp *= base
    return [x + mn for x in b]
def bucket_sort(xs):                                  # floats in [0, 1): expected O(n) for uniform inputs
    n = len(xs); buckets = [[] for _ in range(n)]
    for x in xs: buckets[int(x * n)].append(x)
    return [y for bkt in buckets for y in insertion_sort(bkt)]
def sort_k_sorted(a, k):                              # every element within k of its sorted position: O(n log k)
    h, out = [], []
    for x in a:
        heapq.heappush(h, x)
        if len(h) > k: out.append(heapq.heappop(h))
    while h: out.append(heapq.heappop(h))
    return out
def merge_into(a, m, b):                              # a has room for b at the end: fill from the back, O(1) extra space
    i, j, w = m - 1, len(b) - 1, m + len(b) - 1
    while j >= 0:
        if i >= 0 and a[i] > b[j]: a[w] = a[i]; i -= 1
        else: a[w] = b[j]; j -= 1
        w -= 1
    return a
def count_smaller_after(a):                           # merge sort over (value, index), counting right-side elements that pass
    res = [0] * len(a)
    def ms(idx):
        if len(idx) <= 1: return idx
        m = len(idx) // 2; L, Rr = ms(idx[:m]), ms(idx[m:]); out, j = [], 0
        for i in L:
            while j < len(Rr) and a[Rr[j]] < a[i]: out.append(Rr[j]); j += 1
            res[i] += j; out.append(i)
        return out + Rr[j:]
    ms(list(range(len(a)))); return res
def reverse_pairs(a):                                 # pairs i < j with a[i] > 2 a[j]: count before merging
    def ms(x):
        if len(x) <= 1: return x, 0
        m = len(x) // 2; L, c1 = ms(x[:m]); Rr, c2 = ms(x[m:]); c, j = c1 + c2, 0
        for v in L:
            while j < len(Rr) and v > 2 * Rr[j]: j += 1
            c += j
        return sorted(L + Rr), c
    return ms(a)[1]
def largest_number(nums):                             # order by concatenation: a before b iff ab > ba
    s = sorted(map(str, nums), key=functools.cmp_to_key(lambda x, y: (x + y < y + x) - (x + y > y + x)))
    out = "".join(s); return "0" if out and out[0] == "0" else out
def russian_doll(env):                                # sort by width up, height down; LIS on heights
    env = sorted(env, key=lambda e: (e[0], -e[1])); tails = []
    for _, h in env:
        i = bisect.bisect_left(tails, h)
        if i == len(tails): tails.append(h)
        else: tails[i] = h
    return len(tails)
def doll_ref(env):
    best = 0
    for k in range(len(env) + 1):
        for p in itertools.permutations(env, k):
            if all(p[i][0] < p[i + 1][0] and p[i][1] < p[i + 1][1] for i in range(k - 1)): best = max(best, k)
    return best
def compress(a): vals = sorted(set(a)); return [bisect.bisect_left(vals, x) for x in a]

check("insertion sort", insertion_sort, sorted, lambda: (ri(R.randint(0, 12), -5, 5),))
check("merge sort + inversions", lambda a: merge_sort(a), lambda a: (sorted(a), sum(a[i] > a[j] for i in range(len(a)) for j in range(i + 1, len(a)))), lambda: (ri(R.randint(0, 12), -5, 5),))
check("merge sort is stable", lambda a: merge_sort(a, key=lambda t: t[0])[0], lambda a: sorted(a, key=lambda t: t[0]), lambda: ([(R.randint(0, 3), i) for i in range(R.randint(0, 12))],))
check("quicksort (Lomuto, random pivot)", quicksort, sorted, lambda: (ri(R.randint(0, 15), -5, 5),))
check("quicksort (Hoare)", quicksort_hoare, sorted, lambda: (ri(R.randint(0, 15), -5, 5),))
check("quicksort (three-way)", quicksort3, sorted, lambda: (ri(R.randint(0, 15), 0, 3),))
check("quickselect", quickselect, lambda a, k: sorted(a)[k], lambda: (lambda a: (a, R.randrange(len(a))))(ri(R.randint(1, 15), -5, 5)))
check("median of medians", median_of_medians_select, lambda a, k: sorted(a)[k], lambda: (lambda a: (a, R.randrange(len(a))))(ri(R.randint(1, 40), -9, 9)))
check("counting sort (stable)", lambda a: counting_sort(a, lambda t: t[0], 4), lambda a: sorted(a, key=lambda t: t[0]), lambda: ([(R.randint(0, 3), i) for i in range(R.randint(0, 12))],))
check("radix sort (signed)", radix_sort, sorted, lambda: (ri(R.randint(0, 15), -999, 999),))
check("bucket sort", bucket_sort, sorted, lambda: ([R.random() for _ in range(R.randint(0, 20))],))
def ksorted():                                         # displace each element of a sorted array by at most k positions
    n, k = R.randint(0, 15), R.randint(1, 3); s = sorted(R.sample(range(100), n))
    order = sorted(range(n), key=lambda i: i + R.uniform(0, k)); a = [s[i] for i in order]
    assert all(abs(i - s.index(x)) <= k for i, x in enumerate(a)); return a, k
check("sort a k-sorted array (heap)", sort_k_sorted, lambda a, k: sorted(a), ksorted)
check("merge sorted arrays in place", lambda a, b: merge_into(a + [0] * len(b), len(a), b), lambda a, b: sorted(a + b), lambda: (sorted(ri(R.randint(0, 6), 0, 9)), sorted(ri(R.randint(0, 6), 0, 9))))
check("count smaller after self", count_smaller_after, lambda a: [sum(a[j] < a[i] for j in range(i + 1, len(a))) for i in range(len(a))], lambda: (ri(R.randint(0, 12), -5, 5),))
check("reverse pairs", reverse_pairs, lambda a: sum(a[i] > 2 * a[j] for i in range(len(a)) for j in range(i + 1, len(a))), lambda: (ri(R.randint(0, 12), -9, 9),))
check("largest number", largest_number, lambda nums: max(("".join(map(str, p)) for p in itertools.permutations(nums)), key=lambda s: (len(s), s)).lstrip("0") or "0", lambda: (ri(R.randint(1, 6), 0, 120),))
check("Russian doll envelopes", russian_doll, doll_ref, lambda: ([(R.randint(1, 5), R.randint(1, 5)) for _ in range(R.randint(0, 6))],))
check("coordinate compression", compress, lambda a: [sorted(set(a)).index(x) for x in a], lambda: (ri(R.randint(0, 12), -1000, 1000),))
for n in (8, 64, 1024):
    comparisons = 0; merge_sort(R.sample(range(n), n))
    print(f"n = {n:5d}: merge sort used {comparisons} comparisons; lower bound log2(n!) = {math.lgamma(n + 1) / math.log(2):.0f}; n log2 n = {n * math.log2(n):.0f}")
```

Every sorting function matches Python's `sorted` on random arrays (with many duplicates for three-way quicksort); stability is checked by sorting (key, original index) pairs; selection matches indexing the sorted array; inversion, reverse-pair, and smaller-after-self counts match quadratic counting; the largest-number and envelope results match exhaustive search over permutations.

## Fundamentals and follow-up

### Binary search boundaries

**Fundamentals.** In $[1,3,3,8]$, what is the first index with value at least 3?

**Follow-up.** Describe a lower-bound search on a sorted list, including its answer when all values are smaller than the target.

### Worked solutions

**Fundamentals.** Index 1 under zero-based indexing. The second occurrence is later and must not replace the first.

**Follow-up.** Initially set candidate interval $[l,r)=[0,n)$, where $n$ is list length. Test its midpoint $m$. If the value at $m$ is too small, move $l$ to $m+1$ because all earlier entries are too small. Otherwise set $r=m$ and retain $m$ as the current boundary candidate. When the interval empties, $l$ is the first eligible index or $n$ when none qualifies.

## Further reading

Jon Bentley, *Programming Pearls* (2nd edition, 1999), column 4 ("Writing correct programs", on binary search). Joshua Bloch, "Extra, extra, read all about it: nearly all binary searches and mergesorts are broken" (Google Research blog, 2006), on midpoint overflow. Robert Sedgewick and Kevin Wayne, *Algorithms* (4th edition, 2011), chapter 2 (sorting, three-way quicksort). Manuel Blum, Robert Floyd, Vaughan Pratt, Ronald Rivest and Robert Tarjan, "Time bounds for selection" (Journal of Computer and System Sciences, 1973). David Musser, "Introspective sorting and selection algorithms" (Software: Practice and Experience, 1997). Tim Peters, "listsort.txt" (CPython source), on Timsort.

**Primary course material (Appendix G).** [G02: MIT 6.006 Introduction to Algorithms, Spring 2020: lecture and recitation notes](source:G02); [G03: Open Data Structures (pseudocode edition)](source:G03); [G04: Competitive Programmer's Handbook](source:G04).
