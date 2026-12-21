# Recognition training, proof drills and a timed practice bank

The interview prompt usually leaves out the name of the technique. You might be asked to cut a string, place jobs in rooms, or find a range with a given sum. The useful first step is to describe the choices the program can make and the part of the input each choice affects.

Try each exercise before reading its solution. Write down a direct way to check a small answer, then look for the repeated work. If the proposed shortcut needs an assumption, look for a small input that tests that assumption.

## A recognition system

### Constraints imply complexity

The input bounds are the strongest single clue. A typical judge (or interviewer's expectation) allows roughly $10^8$ simple operations in C++ and $10^7$ in Python within a few seconds, so the bounds translate into target complexities:

| Bound on $n$ | Feasible complexity | Typical techniques |
|---|---|---|
| $n\le 10$–12 | $O(n!)$, $O(n^n)$ | permutations, brute-force search |
| $n\le 20$–25 | $O(2^n n)$ | bitmask DP, subsets, meet in the middle for $n\le40$ |
| $n\le 100$–500 | $O(n^3)$ | interval DP, Floyd–Warshall, cubic DP |
| $n\le 5000$ | $O(n^2)$ | pairwise DP, quadratic scans |
| $n\le 10^5$–$`10^6`$ | $O(n\log n)$ or $O(n)$ | sorting, heaps, binary search, hashing, two pointers, Fenwick/segment trees |
| $n\le 10^9$ or more | $O(\log n)$ or $O(\sqrt n)$ | binary search on the answer, math, matrix exponentiation |

Value bounds matter separately from length bounds: values up to $10^4$ allow counting arrays or DP over values (pseudo-polynomial); values up to $10^9$ require compression, hashing or sorting; values up to $10^{18}$ require care with overflow in fixed-width languages and suggest logarithmic-time arithmetic. A bound like "at most 16 distinct skills" or "the grid has at most 10 columns" is a bitmask invitation.

### Words in the statement

Certain phrasings recur, and each narrows the search. "Contiguous subarray" or "substring" suggests sliding windows (if a validity condition is monotone under extension: shrinking a valid window keeps it valid) or prefix sums with a hash map (if the condition is an exact sum or a count, or values can be negative). "Subsequence" suggests DP over indices, or greedy with binary search (LIS). "Minimum number of operations/steps/moves" suggests BFS over states, or Dijkstra if steps have different costs. "Number of ways" suggests DP or combinatorics, never enumeration. "Minimize the maximum" or "maximize the minimum" suggests binary search on the answer with a greedy feasibility check. "$`k`$-th smallest/largest" suggests a heap of size $k$, quickselect, or binary search on the value with counting. "Nearest greater/smaller", "next warmer day", "span" suggests a monotonic stack. "Maximum/minimum over every window of size $k$" suggests a monotonic deque. "Merge $k$ sorted" or "the current best candidate among many" suggests a heap. "Dependencies", "prerequisites", "order of" suggests topological sorting. "Connected", "groups", "same set", especially with incremental merging, suggests union–find. "Prefix", "autocomplete", "dictionary of words" suggests a trie. "All combinations/permutations/partitions" (the output itself is exponential) suggests backtracking. "Intervals" splits into three different problems: merging overlaps (sort by start), choosing non-overlapping ones (sort by end, greedy), and counting simultaneous ones (sweep or heap).

### Properties of the input

Some techniques require a property that the statement mentions only in passing. **Positivity**: sliding windows on sums need non-negative values (with negatives, a window's sum is not monotone in its length, and prefix sums with a hash map or a monotonic deque over prefix sums are needed). **Sortedness**: sorted input invites two pointers and binary search; if the input is not sorted but order does not matter, sorting first costs $O(n\log n)$ and often pays. **Monotonicity of a predicate**: binary search on the answer requires that feasibility is monotone in the parameter; check it explicitly before using it. **A small universe**: 26 letters, 10 digits, values below 1000 enable counting arrays, bitmasks and per-value DP. **Acyclicity**: dependencies that cannot be circular, or moves that strictly increase some quantity (a cell's height, a word's length, time), make the state graph a DAG, so DP over a topological order (often memoized DFS) applies. **Static versus dynamic**: queries on a fixed array admit prefix sums and sparse tables; interleaved updates require Fenwick or segment trees; known-in-advance queries allow offline sorting. **Streaming versus random access**: one pass with bounded memory rules out sorting and requires heaps, sketches or reservoir sampling.

### Heuristics for hard problems

When no pattern fits, the following questions often reveal one. *What is the brute force, and what does it recompute?* (Memoize it: DP. Precompute it: prefix structures.) *What does the answer look like in the last step?* ("Which balloon bursts last" turns burst balloons into interval DP.) *Can the process be reversed?* (Adding edges instead of deleting them turns deletion connectivity into union–find; running time backwards turns "latest start" into "earliest finish".) *Can the complement be counted?* (Subarrays with exactly $k$ distinct values = at most $k$ minus at most $k-1$.) *Is there a dominance relation?* (A state that is worse in every coordinate can be discarded: monotonic stacks, Pareto frontiers, Dijkstra with extra state.) *Is there a hidden graph?* (Words one edit apart, numbers related by divisibility, accounts sharing emails, states of a puzzle.) *What is the state, and how many states are there?* (The product of state count and transition cost is the complexity; if it is too big, find the redundant component of the state.)

## Proof drills

Each question below asks for a short argument of the kind an interviewer requests after a solution. The answers are compressed; the full proofs are in the chapters cited.

**Why does lower-bound binary search with `hi = mid` terminate and return the first index where the predicate is true?** Invariant: the answer is in $[lo,hi]$ (with $hi=n$ meaning "none"). If `pred(mid)` holds, the first true index is at most mid, so `hi = mid` keeps it; otherwise it is above mid, so `lo = mid + 1`. The interval shrinks strictly because $mid< hi$ when $lo< hi$ (Chapter 113).

**Why is a monotonic stack algorithm $O(n)$ although it has a nested loop?** Each element is pushed once and popped at most once, so the total number of inner iterations over the whole run is at most $n$ (aggregate analysis, Chapter 112).

**Why does a variable-size sliding window over non-negative numbers find the shortest subarray with sum at least $S$?** For each right end, the left pointer advances while the sum stays at least $S$; since values are non-negative, a window that is too short for one right end remains invalid for no reason other than its sum, and moving the left pointer back can never help a later right end, so each pointer moves only forward: $O(n)$ (Chapter 111).

**Why is BFS correct for unweighted shortest paths, and why mark visited when enqueuing?** BFS dequeues vertices in non-decreasing distance order (the queue holds at most two consecutive distance values), so the first time a vertex is discovered is along a shortest path. Marking on enqueue prevents the same vertex from being enqueued many times, which would cost up to $O(E)$ queue entries and break the $O(V+E)$ bound (Chapter 116).

**Why does Dijkstra fail with negative edges?** It finalizes a vertex when it is popped, assuming no later path can be shorter; a negative edge discovered later can make a path through an unfinalized vertex shorter than the finalized distance (Chapter 116).

**Why is heapify $O(n)$?** Sifting down a node at height $h$ costs $O(h)$, and there are at most $n/2^{h+1}$ nodes of height $h$, so the total is $\sum_hh\cdot n/2^{h+1}=O(n)$ (Chapter 115).

**Why does union by size give logarithmic height?** A node's depth increases only when its tree is merged under a tree at least as large, which at least doubles the size of the tree containing it; this can happen at most $\log_2n$ times (Chapter 117).

**Why does 0/1 knapsack iterate capacities downward in the one-dimensional DP?** `dp[c]` must read the value before the current item was considered; iterating downward reads `dp[c - w]` before it is overwritten in this round, while iterating upward would allow the item to be used twice, which is exactly the unbounded knapsack (Chapter 119).

**Why does Kadane's algorithm discard negative prefixes?** The best subarray ending at $i$ either is $a_i$ alone or extends the best subarray ending at $i-1$; if that best is negative, extending it only lowers the sum (Chapter 119).

**Why is the LIS "tails" algorithm correct?** `tails[k]` is the smallest possible last element of an increasing subsequence of length $k+1$ among the elements seen; the array is strictly increasing, and replacing the first element $\ge x$ by $x$ keeps the invariant, while appending extends the longest length (Chapter 119).

**Why is the cut property enough to prove Kruskal's algorithm?** Each edge Kruskal adds is the lightest edge crossing the cut between its endpoint's current component and the rest; the cut property says some MST contains it, and an exchange argument keeps the partial forest inside some MST (Chapter 117).

**Why does Floyd's cycle-finding meet at the cycle entrance after resetting one pointer?** If the tail has length $\mu$ and the cycle length is $\lambda$, at the meeting point the slow pointer has walked $\mu+k$ steps and the fast $2(\mu+k)$, so $\mu+k$ is a multiple of $\lambda$; walking $\mu$ more steps from the meeting point lands at the entrance, which is also where a pointer from the head arrives after $\mu$ steps (Chapter 112).

**Why does a queue made of two stacks have amortized $O(1)$ operations?** Each element is pushed onto the input stack once, moved to the output stack once, and popped once (Chapter 112).

**Why is enumerating all submasks of all masks $O(3^n)$?** Each element is either outside the mask, in the mask but not the submask, or in both: three choices per element (Chapter 123).

**Why does reservoir sampling select each item with probability $k/n$?** Item $t>k$ enters with probability $k/t$; it survives each later step $s$ with probability $1-\frac ks\cdot\frac1k=\frac{s-1}s$; the product telescopes to $k/n$ (Chapter 109).

**Why must backtracking with a path-local "visited" set undo its marks, while a graph search's global set must not?** In backtracking, "visited" means "on the current path"; another path may legitimately use the same cell. In a graph search, "visited" means "already discovered", which is permanent (Chapter 118).

### A proof drill with a tempting sliding window

Find the longest nonempty subarray with sum at most 2 in $(3,-2,3)$. A method that drops the leftmost element as soon as the sum exceeds 2 discards the first 3 immediately. It would miss the feasible prefix $(3,-2)$, because adding a negative number can make an infeasible window feasible later. With nonnegative values, extending the window cannot lower the sum, which is the property that justifies discarding the left boundary permanently. For this short input, enumerate the prefix differences and find the longest valid interval. Both length-two intervals sum to 1, and the length-three interval sums to 4, so the answer is two. A correct reduction for arbitrary signed values needs to preserve prefix order as well as value comparisons.

### Find the fewest cuts into palindromes

Split the string aab into palindromes, which read the same in both directions. Cutting between every pair of letters gives a | a | b, two cuts. The first two letters together form aa, so aa | b uses one. The full string has different first and final letters, so zero cuts are impossible.

To generalize, let $P[i,j]$ record whether the part from position $i$ through $j$ is a palindrome. A single letter always qualifies. A longer part qualifies when its endpoints match and its interior is a palindrome. For two letters the interior is empty, so matching endpoints suffice. Fill the table by increasing right endpoint. The interior of each longer part ends earlier and is already available. Let $B[t]$ be the smallest number of palindrome pieces covering the first $t$ letters. Set $B[0]=0$. If the last piece starts at $i$ and ends at $t-1$, it is allowed exactly when $P[i,t-1]$ is true. Its total is $B[i]+1$. Take the minimum over the allowed starts.

For aab, the best piece counts for prefix lengths 0 through 3 are $0,1,1,2$. Every nonempty partition needs one fewer cut than pieces, so the final answer is $2-1=1$. The empty input needs zero cuts. Computing and using the table each take $O(n^2)$ time. The table stores $O(n^2)$ booleans. A follow-up can ask you to record the winning last-piece start for each prefix and use those positions to reconstruct the cuts.

```python
def fewest_palindrome_cuts(text):
    size = len(text)
    if size == 0:
        return 0
    palindrome = [[False] * size for _ in range(size)]
    best_pieces = list(range(size + 1))
    for end in range(size):
        for start in range(end + 1):
            palindrome[start][end] = (
                text[start] == text[end]
                and (end - start < 2 or palindrome[start + 1][end - 1])
            )
            if palindrome[start][end]:
                best_pieces[end + 1] = min(best_pieces[end + 1], best_pieces[start] + 1)
    return best_pieces[size] - 1

assert fewest_palindrome_cuts("aab") == 1
assert fewest_palindrome_cuts("racecar") == 0
assert fewest_palindrome_cuts("abc") == 2
assert fewest_palindrome_cuts("") == 0
```

## A catalogue of reductions and the properties they require

Recognition maps a problem to a technique, and each mapping is a reduction in the sense of Chapter 105: it is correct only if a specific property of the problem holds. Experienced interviewers probe that property, because a candidate who applies a pattern without it produces a plausible but wrong solution. The table lists recurring reductions with the property each needs and the standard input that breaks it; the chapter cited proves the property.

| Reduction | Property it requires | Breaks when | Chapter |
|---|---|---|---|
| Binary search on the answer | the feasibility predicate is monotone in the candidate | the predicate asks for exactly $c$, or feasibility depends on parity | 113 |
| Sliding window for longest/shortest valid subarray | validity closed under sub-windows (longest) or super-windows (shortest) | values can be negative | 111 |
| Exactly $k$ as at most $k$ minus at most $k-1$ | the at-most families are nested | the quantity is not monotone under extension | 111 |
| Prefix sums plus a hash map | the operation has inverses (a group) | the aggregate is max, min or gcd | 111 |
| Contribution counting (each element's share of all subarrays) | ties broken asymmetrically (strict on one side, non-strict on the other) | both sides strict or both non-strict, with repeated values | 112 |
| Greedy by sorting | an exchange argument or a matroid structure | weights interact (weighted interval scheduling, 0/1 knapsack) | 121 |
| Dijkstra's algorithm | non-negative edge weights (monotone path costs) | a negative edge | 116 |
| Monotone deque or stack | dominance: a newer, better element makes older ones useless forever | queries need the second best, or elements can be deleted from the middle | 112 |
| Dynamic programming | the future depends only on the state, not the history | the state omits something the transition needs (the last city in a tour) | 119 |
| Counting DP | each object corresponds to exactly one path in the state graph | loop order counts orderings when combinations are wanted | 119 |
| Offline sorting of queries | all queries known in advance and answers independent of each other | answers must be produced online | 117, 124 |
| Reversing time | deletions become insertions when processed backwards | operations interleave queries whose answers feed later operations | 117 |
| Union–find for connectivity | an equivalence relation that only merges | edges are deleted online, or the relation is directed | 117 |
| Bitmask over subsets | the relevant set has at most about 20 elements | the set is the whole input | 120, 123 |
| Meet in the middle | the objective decomposes over two halves and the halves combine by sorting or hashing | constraints couple the halves | 118 |
| Quadrangle-inequality speed-ups | the cost satisfies the quadrangle inequality | costs are arbitrary data | 120 |
| Lagrangian relaxation for "exactly $k$ parts" | the optimal cost is convex in $k$ | non-convex cost sequences | 120 |
| Max-flow / bipartite matching | integrality and capacities modelled as edges | costs on vertices not split, or constraints that are not capacities | 125 |

The laboratory checks three of these properties on random inputs and shows the failure when each is dropped: binary search on a non-monotone predicate ("is there a subarray with sum exactly $c$?"), contribution counting with symmetric tie rules, and answering deletions offline by reversing time.

```python
import itertools, random

t128_rng = random.Random(1280)

def t128_first_true(lo, hi, pred):
    while lo < hi:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo

# 1. Binary search on the answer needs a monotone predicate.
t128_wrong = 0
for _ in range(500):
    a = [t128_rng.randint(0, 6) for _ in range(t128_rng.randint(1, 8))]
    sums = {sum(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1)}
    total = sum(a)
    at_least = lambda c: any(s >= c for s in sums)              # monotone (decreasing): binary search is exact
    largest = t128_first_true(0, total + 1, lambda c: not at_least(c + 1))
    assert largest == max(sums)
    exactly = lambda c: c in sums                                 # not monotone
    target = t128_rng.randint(0, total)
    guess = t128_first_true(0, total + 1, lambda c: c >= target and exactly(c))
    true_answer = min((s for s in sums if s >= target), default=total + 1)
    t128_wrong += guess != true_answer
print(f'binary search on a non-monotone predicate gave a wrong answer on {t128_wrong} of 500 arrays; '
      f'on the monotone reformulation, never')

# 2. Contribution counting needs an asymmetric tie rule.
def t128_sum_of_minimums(a, left_strict, right_strict):
    n, total = len(a), 0
    for i, x in enumerate(a):
        l = i
        while l > 0 and (a[l - 1] > x if left_strict else a[l - 1] >= x):
            l -= 1
        r = i
        while r < n - 1 and (a[r + 1] > x if right_strict else a[r + 1] >= x):
            r += 1
        total += x * (i - l + 1) * (r - i + 1)
    return total
t128_counts = {'strict both': 0, 'non-strict both': 0, 'asymmetric': 0}
for _ in range(500):
    a = [t128_rng.randint(1, 3) for _ in range(t128_rng.randint(1, 8))]
    brute = sum(min(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1))
    t128_counts['strict both'] += t128_sum_of_minimums(a, True, True) != brute
    t128_counts['non-strict both'] += t128_sum_of_minimums(a, False, False) != brute
    t128_counts['asymmetric'] += t128_sum_of_minimums(a, True, False) != brute
print('contribution counting, wrong results in 500 arrays with repeated values:', t128_counts)
assert t128_counts['asymmetric'] == 0

# 3. Reversing time turns deletions into insertions.
def t128_components_after_each_deletion(n, edges, deletions):
    alive = set(range(len(edges))) - set(deletions)
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    components = n
    def add(e):
        nonlocal components
        a, b = find(edges[e][0]), find(edges[e][1])
        if a != b:
            parent[a] = b; components -= 1
    for e in alive:
        add(e)
    answers = []
    for e in reversed(deletions):          # answer after deleting e = state before re-adding it
        answers.append(components)
        add(e)
    return answers[::-1]

def t128_components_brute(n, edges, live):
    seen, count = set(), 0
    adj = {v: [] for v in range(n)}
    for e in live:
        u, v = edges[e]; adj[u].append(v); adj[v].append(u)
    for s in range(n):
        if s not in seen:
            count += 1; stack = [s]; seen.add(s)
            while stack:
                u = stack.pop()
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v); stack.append(v)
    return count

for _ in range(300):
    n = t128_rng.randint(1, 8)
    edges = [(t128_rng.randrange(n), t128_rng.randrange(n)) for _ in range(t128_rng.randint(0, 10))]
    deletions = t128_rng.sample(range(len(edges)), t128_rng.randint(0, len(edges)))
    expected, live = [], set(range(len(edges)))
    for e in deletions:
        live.discard(e)
        expected.append(t128_components_brute(n, edges, live))
    assert t128_components_after_each_deletion(n, edges, deletions) == expected
print('offline deletions answered by adding edges in reverse order: correct on 300 random graphs')
```

Binary search on the monotone reformulation ("is there a subarray with sum at least $c$?") always finds the largest subarray sum, while binary search for the first $c\ge t$ with a subarray summing to exactly $c$ returned a wrong answer on 156 of 500 arrays. Contribution counting with an asymmetric tie rule matches brute force on all 500 arrays with repeated values, and both symmetric rules fail on 361 of them, one by counting subarrays with tied minima twice and the other by not counting them. Adding the surviving edges and then the deleted ones in reverse order answers every connectivity query after each deletion correctly on 300 random graphs.

## The practice bank

The drills are grouped into five sets of roughly increasing difficulty. Within a set the techniques are deliberately mixed. Each solution begins with the recognition step, because that is the skill being trained. The code for each set runs as one laboratory block, with brute-force checks on random inputs.

```python
import random, heapq, bisect, itertools, math
from collections import deque, defaultdict, Counter
from functools import lru_cache

rng = random.Random(128)
```

### Set A: arrays, strings and windows

**Drill 128.1. Count subarrays with exactly $k$ distinct values.** Given an array and $k$, count the contiguous subarrays containing exactly $k$ distinct values.

*Recognition.* "Contiguous" with a distinct-count condition. "At most $k$ distinct" is monotone under shrinking (a sub-window of a valid window is valid), so it has a sliding window; "exactly $k$" is not monotone. Complement trick: exactly $k$ = at most $k$ minus at most $k-1$.

*Solution.* For "at most $k$", for each right end, shrink the left end until the window has at most $k$ distinct values; all windows ending at the right end and starting at or after the left end are valid, adding $r-l+1$. $O(n)$.

**Drill 128.2. Shortest subarray with sum at least $K$ (values may be negative).** Return the length of the shortest non-empty subarray with sum at least $K$, or $-1$.

*Recognition.* A sum condition on contiguous subarrays with negative values: the sliding window fails because the sum is not monotone in the window's length. Use prefix sums $P$: we want the largest $i< j$ with $P_i\le P_j-K$.

*Solution.* Keep a deque of indices with increasing prefix values. For each $j$: while the front satisfies $P_j-P_{\text{front}}\ge K$, record $j-\text{front}$ and pop it (no later $j$ can give a shorter subarray with that start); then pop from the back while $P_{\text{back}}\ge P_j$ (the new index dominates: smaller or equal prefix and later), and push $j$. $O(n)$.

**Drill 128.3. Sum of subarray minimums.** Return $\sum$ over all contiguous subarrays of their minimum.

*Recognition.* A sum over all subarrays of an extremum: contribution technique. Each element is the minimum of the subarrays that extend left until a smaller element and right until a smaller-or-equal one (the asymmetric tie rule counts each subarray once).

*Solution.* Monotonic stacks give, for each $i$, the distance $L_i$ to the previous strictly smaller element and $R_i$ to the next smaller-or-equal; the contribution is $a_iL_iR_i$. $O(n)$.

**Drill 128.4. Text justification.** Format words into lines of width $W$: greedy line filling, spaces distributed as evenly as possible with extra spaces on the left gaps, last line left-justified.

*Recognition.* Simulation with careful rules; no algorithmic trick. The skill tested is decomposition into helper functions and edge cases (one word on a line, the last line).

*Solution.* Greedily take words while their total length plus one space per gap fits. For a full line with $g$ gaps and $s$ spaces to distribute, each gap gets $\lfloor s/g\rfloor$ and the first $s\bmod g$ gaps one more. $O(\text{total length})$.

**Drill 128.5. Minimum window subsequence.** Find the shortest substring of $s$ that contains $t$ as a subsequence (leftmost if tied).

*Recognition.* Subsequence, not multiset: the window technique for "contains all characters" does not apply because order matters. Two-pointer forward/backward scanning works: scan forward to complete a match of $t$, then scan backward from the end to find the latest start that still matches, which gives the shortest window ending there.

*Solution.* Forward scan to the end of a match, backward scan to its tightest start, record, then restart the forward scan from start + 1. $O(|s|\cdot|t|)$ worst case; a DP `dp[j]` = latest start for matching $t[:j]$ ending at the current position gives the same bound.

**Drill 128.6. Maximum sum of a rectangle no larger than $k$.** In a matrix (rows $\le100$, columns $\le100$), find the maximum sum of a sub-rectangle with sum at most $k$.

*Recognition.* Fix the pair of rows (or columns, the smaller dimension): the problem reduces to "maximum subarray sum at most $k$" in one dimension, which is prefix sums plus a sorted structure: for each prefix $P_j$, the best earlier prefix is the smallest $P_i\ge P_j-k$.

*Solution.* $O(\min(m,n)^2\cdot\max(m,n)\log\max(m,n))$ with `bisect` on a sorted list (insertion is $O(n)$ in a Python list but fast for these sizes).

```python
def subarrays_at_most(a, k):
    cnt, l, distinct, total = Counter(), 0, 0, 0
    for r, x in enumerate(a):
        cnt[x] += 1; distinct += cnt[x] == 1
        while distinct > k:
            cnt[a[l]] -= 1; distinct -= cnt[a[l]] == 0; l += 1
        total += r - l + 1
    return total
def exactly_k_distinct(a, k):
    return subarrays_at_most(a, k) - (subarrays_at_most(a, k - 1) if k > 0 else 0)

def shortest_subarray_at_least(a, K):
    P = list(itertools.accumulate(a, initial=0)); dq = deque(); best = math.inf
    for j, p in enumerate(P):
        while dq and p - P[dq[0]] >= K: best = min(best, j - dq.popleft())
        while dq and P[dq[-1]] >= p: dq.pop()
        dq.append(j)
    return best if best < math.inf else -1

def sum_subarray_mins(a):
    n = len(a); left = [0] * n; right = [0] * n; st = []
    for i in range(n):
        while st and a[st[-1]] >= a[i]: st.pop()
        left[i] = i - (st[-1] if st else -1); st.append(i)
    st = []
    for i in range(n - 1, -1, -1):
        while st and a[st[-1]] > a[i]: st.pop()
        right[i] = (st[-1] if st else n) - i; st.append(i)
    return sum(a[i] * left[i] * right[i] for i in range(n))

def justify(words, W):
    lines, i = [], 0
    while i < len(words):
        j, width = i, 0
        while j < len(words) and width + len(words[j]) + (j - i) <= W:
            width += len(words[j]); j += 1
        line = words[i:j]; gaps = len(line) - 1
        if j == len(words) or gaps == 0:
            s = " ".join(line); lines.append(s + " " * (W - len(s)))
        else:
            spaces = W - width; q, r = divmod(spaces, gaps)
            lines.append("".join(w + " " * (q + (k < r)) for k, w in enumerate(line[:-1])) + line[-1])
        i = j
    return lines

def min_window_subsequence(s, t):
    best = ""; i = 0
    while i < len(s):
        k = 0
        while i < len(s):
            if s[i] == t[k]:
                k += 1
                if k == len(t): break
            i += 1
        if i == len(s): break
        end = i; k = len(t) - 1
        while k >= 0:
            if s[i] == t[k]: k -= 1
            i -= 1
        start = i + 1
        if not best or end - start + 1 < len(best): best = s[start:end + 1]
        i = start + 1
    return best

def max_sum_submatrix(M, k):
    R, C = len(M), len(M[0]); best = -math.inf
    for top in range(R):
        col = [0] * C
        for bot in range(top, R):
            for c in range(C): col[c] += M[bot][c]
            seen, p = [0], 0
            for x in col:
                p += x; i = bisect.bisect_left(seen, p - k)
                if i < len(seen): best = max(best, p - seen[i])
                bisect.insort(seen, p)
    return best

for _ in range(300):
    a = [rng.randint(1, 4) for _ in range(rng.randint(0, 14))]; k = rng.randint(1, 4)
    assert exactly_k_distinct(a, k) == sum(len(set(a[i:j])) == k for i in range(len(a)) for j in range(i + 1, len(a) + 1))
    b = [rng.randint(-5, 6) for _ in range(rng.randint(1, 14))]; K = rng.randint(-3, 10)
    lens = [j - i for i in range(len(b)) for j in range(i + 1, len(b) + 1) if sum(b[i:j]) >= K]
    assert shortest_subarray_at_least(b, K) == (min(lens) if lens else -1)
    c = [rng.randint(1, 6) for _ in range(rng.randint(1, 12))]
    assert sum_subarray_mins(c) == sum(min(c[i:j]) for i in range(len(c)) for j in range(i + 1, len(c) + 1))
    s = "".join(rng.choice("abc") for _ in range(rng.randint(1, 14))); t = "".join(rng.choice("abc") for _ in range(rng.randint(1, 3)))
    def is_subseq(x, y):
        it = iter(y); return all(ch in it for ch in x)
    cands = [s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1) if is_subseq(t, s[i:j])]
    want = min(cands, key=len) if cands else ""           # min returns the leftmost among equal lengths
    assert min_window_subsequence(s, t) == want
    M = [[rng.randint(-5, 5) for _ in range(rng.randint(1, 4))]]; M += [[rng.randint(-5, 5) for _ in M[0]] for _ in range(rng.randint(0, 3))]
    kk = rng.randint(-3, 8)
    sums = [sum(M[r][c] for r in range(r1, r2 + 1) for c in range(c1, c2 + 1))
            for r1 in range(len(M)) for r2 in range(r1, len(M)) for c1 in range(len(M[0])) for c2 in range(c1, len(M[0]))]
    ok = [x for x in sums if x <= kk]
    assert max_sum_submatrix(M, kk) == (max(ok) if ok else -math.inf)
lines = justify("This is an example of text justification.".split(), 16)
assert lines == ["This    is    an", "example  of text", "justification.  "]
for _ in range(200):
    words = ["x" * rng.randint(1, 6) for _ in range(rng.randint(1, 12))]; W = rng.randint(6, 15)
    out = justify(words, W)
    assert all(len(l) == W for l in out) and " ".join(" ".join(l.split()) for l in out).split() == words
print("Set A passes")
```

### Set B: stacks, heaps and design

**Drill 128.7. Sliding window median.** Return the median of every window of size $k$.

*Recognition.* A median of a changing multiset: two heaps (a max-heap of the lower half, a min-heap of the upper half) with **lazy deletion** of elements leaving the window, or a sorted list.

*Solution.* With a sorted list maintained by `bisect.insort` and deletion by index, each step is $O(k)$ in the worst case but fast in practice; with two heaps and a counter of pending deletions, $O(n\log n)$ in the worst case (dead elements can accumulate inside a heap until they reach its top). The heap version must balance by counts of *valid* elements and must discard dead elements from the tops of both heaps before moving an element between them; the first draft of the laboratory code moved a just-deleted top element and failed the brute-force check, which is the typical bug.

**Drill 128.8. Maximum frequency stack.** `push(x)`; `pop()` removes and returns the most frequent element, ties broken by the most recent push.

*Recognition.* "Most frequent, then most recent" suggests grouping by frequency: a stack per frequency level. When $x$ reaches frequency $f$, push it on stack $f$. Pop from the highest non-empty level.

*Solution.* A counter of frequencies, a dictionary from frequency to a stack, and the current maximum frequency, which decreases by one when its stack empties (because every element on level $f$ also appears on level $f-1$). All operations $O(1)$.

**Drill 128.9. Time-based key–value store.** `set(key, value, timestamp)` with increasing timestamps per key; `get(key, t)` returns the value with the largest timestamp $\le t$.

*Recognition.* Timestamps arrive in increasing order, so each key's history is a sorted list: binary search (`bisect_right` minus one). $O(\log n)$ per query.

**Drill 128.10. A news feed (design Twitter).** `post(user, tweet)`, `follow`, `unfollow`, and `feed(user)` returning the 10 most recent tweets of the user and the users they follow.

*Recognition.* Merging the most recent items from several sorted lists: a heap over each followed user's latest tweet (Chapter 115's $k$-way merge), stopping after 10 items. $O(f+10\log f)$ per feed for $f$ followees.

**Drill 128.11. Smallest range covering elements from $k$ lists.** Given $k$ sorted lists, find the smallest range $[a,b]$ that includes at least one number from each list.

*Recognition.* "One from each list" with a moving minimum: a heap holding one current element per list, plus the current maximum. The range is [heap minimum, maximum]; advance the list that supplied the minimum (only increasing the minimum can shrink the range).

*Solution.* $O(N\log k)$ for $N$ total elements; stop when a list is exhausted.

**Drill 128.12. Range module.** Track a set of half-open intervals with `add(l, r)`, `remove(l, r)` and `query(l, r)` (is $[l,r)$ fully covered?).

*Recognition.* A dynamic set of disjoint intervals: a sorted list of boundaries where coverage changes (even index = start, odd index = end). Each operation locates its endpoints with binary search and replaces a slice.

*Solution.* `bisect_left` / `bisect_right` on the boundary list decide whether an endpoint falls inside a covered interval (odd position) or a gap (even position). $O(\log n)$ search plus $O(n)$ slice replacement in Python lists.

```python
def sliding_median(a, k):
    lo, hi, dead, out = [], [], Counter(), []            # lo: max-heap (negated), hi: min-heap
    balance = 0                                          # valid(lo) - valid(hi)
    def prune(h, sign):
        while h and dead[sign * h[0]]:
            dead[sign * h[0]] -= 1; heapq.heappop(h)
    for i, x in enumerate(a):
        if not lo or x <= -lo[0]: heapq.heappush(lo, -x); balance += 1
        else: heapq.heappush(hi, x); balance -= 1
        if i >= k:
            y = a[i - k]; dead[y] += 1
            if lo and y <= -lo[0]: balance -= 1
            else: balance += 1
        prune(lo, -1); prune(hi, 1)                      # a heap top may have just died
        while balance > 1: heapq.heappush(hi, -heapq.heappop(lo)); balance -= 2; prune(lo, -1)
        while balance < 0: heapq.heappush(lo, -heapq.heappop(hi)); balance += 2; prune(hi, 1)
        if i >= k - 1:
            out.append(float(-lo[0]) if k % 2 else (-lo[0] + hi[0]) / 2)
    return out

class FreqStack:
    def __init__(self): self.freq = Counter(); self.levels = defaultdict(list); self.top = 0
    def push(self, x):
        self.freq[x] += 1; f = self.freq[x]; self.levels[f].append(x); self.top = max(self.top, f)
    def pop(self):
        x = self.levels[self.top].pop(); self.freq[x] -= 1
        if not self.levels[self.top]: self.top -= 1
        return x

class TimeMap:
    def __init__(self): self.times = defaultdict(list); self.vals = defaultdict(list)
    def set(self, k, v, t): self.times[k].append(t); self.vals[k].append(v)
    def get(self, k, t):
        i = bisect.bisect_right(self.times[k], t) - 1
        return self.vals[k][i] if i >= 0 else ""

class Twitter:
    def __init__(self): self.t = 0; self.posts = defaultdict(list); self.follows = defaultdict(set)
    def post(self, u, tid): self.posts[u].append((self.t, tid)); self.t += 1
    def follow(self, a, b):
        if a != b: self.follows[a].add(b)
    def unfollow(self, a, b): self.follows[a].discard(b)
    def feed(self, u):
        heap = []
        for v in self.follows[u] | {u}:
            if self.posts[v]:
                i = len(self.posts[v]) - 1; t, tid = self.posts[v][i]; heap.append((-t, tid, v, i))
        heapq.heapify(heap); out = []
        while heap and len(out) < 10:
            _, tid, v, i = heapq.heappop(heap); out.append(tid)
            if i: t, tid2 = self.posts[v][i - 1]; heapq.heappush(heap, (-t, tid2, v, i - 1))
        return out

def smallest_range(lists):
    heap = [(l[0], i, 0) for i, l in enumerate(lists)]; heapq.heapify(heap)
    hi = max(l[0] for l in lists); best = (heap[0][0], hi)
    while True:
        lo, i, j = heapq.heappop(heap)
        if hi - lo < best[1] - best[0]: best = (lo, hi)
        if j + 1 == len(lists[i]): return best
        nxt = lists[i][j + 1]; hi = max(hi, nxt); heapq.heappush(heap, (nxt, i, j + 1))

class RangeModule:
    def __init__(self): self.b = []
    def add(self, l, r):
        i, j = bisect.bisect_left(self.b, l), bisect.bisect_right(self.b, r)
        self.b[i:j] = ([l] if i % 2 == 0 else []) + ([r] if j % 2 == 0 else [])
    def remove(self, l, r):
        i, j = bisect.bisect_left(self.b, l), bisect.bisect_right(self.b, r)
        self.b[i:j] = ([l] if i % 2 == 1 else []) + ([r] if j % 2 == 1 else [])
    def query(self, l, r):
        i, j = bisect.bisect_right(self.b, l), bisect.bisect_left(self.b, r)
        return i == j and i % 2 == 1

for _ in range(200):
    a = [rng.randint(-5, 5) for _ in range(rng.randint(1, 20))]; k = rng.randint(1, len(a))
    want = [float(sorted(a[i:i + k])[k // 2]) if k % 2 else (sorted(a[i:i + k])[k // 2 - 1] + sorted(a[i:i + k])[k // 2]) / 2
            for i in range(len(a) - k + 1)]
    assert sliding_median(a, k) == want
for _ in range(100):
    fs, ref, stamp = FreqStack(), [], 0
    for _ in range(60):
        if ref and rng.random() < 0.4:
            freq = Counter(x for x, _ in ref); m = max(freq.values())
            cand = max((s, x) for x, s in ref if freq[x] == m and s == max(s2 for x2, s2 in ref if x2 == x))
            ref.remove((cand[1], cand[0])); assert fs.pop() == cand[1]
        else:
            x = rng.randint(0, 4); fs.push(x); ref.append((x, stamp)); stamp += 1
tm = TimeMap(); tm.set("k", "a", 1); tm.set("k", "b", 4)
assert [tm.get("k", t) for t in (0, 1, 3, 4, 9)] == ["", "a", "a", "b", "b"]
tw = Twitter(); tw.post(1, 5); tw.follow(1, 2); tw.post(2, 6); assert tw.feed(1) == [6, 5]
tw.unfollow(1, 2); assert tw.feed(1) == [5]
for _ in range(200):
    lists = [sorted(rng.sample(range(30), rng.randint(1, 5))) for _ in range(rng.randint(1, 4))]
    vals = sorted({x for l in lists for x in l})
    cands = [(a_, b_) for a_ in vals for b_ in vals if a_ <= b_ and all(any(a_ <= x <= b_ for x in l) for l in lists)]
    best = min(cands, key=lambda p: (p[1] - p[0], p[0]))
    got = smallest_range(lists)
    assert got[1] - got[0] == best[1] - best[0]
for _ in range(200):
    rm, cov = RangeModule(), set()
    for _ in range(25):
        l = rng.randint(0, 20); r = rng.randint(l + 1, 22); op = rng.randrange(3)
        if op == 0: rm.add(l, r); cov |= set(range(l, r))
        elif op == 1: rm.remove(l, r); cov -= set(range(l, r))
        else: assert rm.query(l, r) == all(x in cov for x in range(l, r))
print("Set B passes")
```

### Set C: graphs

**Drill 128.13. Longest increasing path in a matrix.** Return the length of the longest strictly increasing path moving in four directions.

*Recognition.* A path in a grid with a strictly increasing value has no cycles: the graph of moves is a DAG. Longest path in a DAG is DP over a topological order, here memoized DFS: `best(cell) = 1 + max(best(neighbour))` over larger neighbours.

*Solution.* $O(mn)$ states and transitions. In Python, avoid deep recursion by processing cells in decreasing value order (a valid topological order), which is iterative.

**Drill 128.14. Number of shortest paths.** In a weighted graph with positive weights, count the shortest paths from $s$ to every vertex (modulo $10^9+7$).

*Recognition.* Dijkstra plus a count: when a strictly shorter distance is found, reset the count to the predecessor's; when an equal distance is found, add. Counts are final when a vertex is popped, because all its shortest-path predecessors have smaller distances and were popped earlier (positive weights).

**Follow-up with zero-weight edges.** Consider the directed edges $s\to a$ of weight 1, $s\to b$ of weight 1, $b\to a$ of weight 0, and $a\to t$ of weight 1. Both $a$ and $b$ have distance 1. If Dijkstra removes $a$ first, it gives $t$ a count of one. Later $b$ adds a second way to reach $a$, but the extra count has already missed $a$'s turn to pass it to $t$. The true answer is two. The distances from Dijkstra are still correct.

Compute distances first. Keep an edge $u\to v$ if $d(u)+w(u,v)=d(v)$ and $u$ is reachable. These edges can extend a shortest path while retaining its optimal length. When this graph is acyclic, process it in topological order, which places every predecessor before the vertices that use its count. In the example the order is $s,b,a,t$, so $a$ has both ways before it forwards its count. If a reachable zero-cost cycle lies on a shortest route to $t$, and revisiting vertices is allowed, repeatedly going around that cycle yields infinitely many shortest walks. Ask which kind of path the problem intends before deciding what to return.

**Drill 128.15. Cheapest route with one discount.** In a weighted directed graph, you may halve the cost of one edge. Find the cheapest $s$–$`t`$ cost.

*Recognition.* "One special action" means the state is (vertex, whether the coupon is used): Dijkstra on a layered graph of $2V$ states.

**Drill 128.16. Bus routes.** Each bus follows a route (a list of stops) in a loop. Find the minimum number of buses needed to go from stop $S$ to stop $T$.

*Recognition.* "Minimum number of buses" is BFS, but over **routes**, not stops: two routes are adjacent when they share a stop. BFS from all routes containing $S$; build the stop-to-routes map; mark each route and each stop visited once, so the total work is proportional to the total route length.

**Drill 128.17. Minimum cost to make a valid path in a grid.** Each cell points in one of four directions; changing a cell's direction costs 1. Find the minimum cost to make a path from the top-left to the bottom-right.

*Recognition.* Moving along the arrow costs 0, in another direction costs 1: edge weights in $\lbrace 0,1\rbrace$, so 0–1 BFS with a deque (push 0-edges to the front, 1-edges to the back). $O(mn)$.

**Drill 128.18. Shortest path visiting all nodes.** In an undirected connected graph with $n\le12$ vertices, find the length of the shortest walk that visits every vertex (vertices and edges may repeat).

*Recognition.* $n\le12$ and "visit all": the state is (current vertex, set of visited vertices). Unweighted moves: BFS over $n2^n$ states, starting from every vertex at once.

**Drill 128.19. Evaluate division.** Given equations $a/b=k$ and queries $x/y$, return the values or $-1$.

*Recognition.* Ratios compose along paths: a weighted graph where an edge $a\to b$ has weight $k$ and $b\to a$ weight $1/k$; a query multiplies weights along any path. With many queries, **weighted union–find** stores, for each node, its ratio to its root, updated during path compression.

**Drill 128.20. Largest component size by common factor.** Nodes are distinct positive integers; two are connected if they share a factor greater than 1. Return the size of the largest component.

*Recognition.* Pairwise gcd tests are $O(n^2)$; instead union each number with its prime factors (factors are virtual nodes), using a smallest-prime-factor sieve. Then count component sizes among the original numbers. $O(V\log\log V+n\log V)$ for values up to $V$.

**Drill 128.21. Parallel courses with durations.** Courses have durations and prerequisites; any number can run at once. Find the minimum time to finish all.

*Recognition.* Dependencies form a DAG; the finish time of a course is its duration plus the latest finish among its prerequisites: longest path in a DAG, computed in topological order (Kahn's algorithm). $O(V+E)$. The answer is the "critical path" of project scheduling.

```python
def longest_increasing_path(M):
    R, C = len(M), len(M[0]); best = {}
    for v, r, c in sorted(((M[r][c], r, c) for r in range(R) for c in range(C)), reverse=True):
        best[(r, c)] = 1 + max([best[(r + dr, c + dc)] for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                                if 0 <= r + dr < R and 0 <= c + dc < C and M[r + dr][c + dc] > v], default=0)
    return max(best.values())

def count_shortest_paths(n, edges, s, MOD=10**9 + 7):
    adj = defaultdict(list)
    for u, v, w in edges: adj[u].append((v, w)); adj[v].append((u, w))
    dist = [math.inf] * n; ways = [0] * n; dist[s] = 0; ways[s] = 1; pq = [(0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]: continue
        for v, w in adj[u]:
            if d + w < dist[v]: dist[v] = d + w; ways[v] = ways[u]; heapq.heappush(pq, (dist[v], v))
            elif d + w == dist[v]: ways[v] = (ways[v] + ways[u]) % MOD
    return dist, ways

def cheapest_with_coupon(n, edges, s, t):
    adj = defaultdict(list)
    for u, v, w in edges: adj[u].append((v, w))
    dist = {(s, 0): 0}; pq = [(0, s, 0)]
    while pq:
        d, u, used = heapq.heappop(pq)
        if d > dist.get((u, used), math.inf): continue
        if u == t: return d
        for v, w in adj[u]:
            for nd, nu in ((d + w, used), (d + w // 2, 1)) if not used else ((d + w, 1),):
                if nd < dist.get((v, nu), math.inf): dist[(v, nu)] = nd; heapq.heappush(pq, (nd, v, nu))
    return -1

def bus_routes(routes, S, T):
    if S == T: return 0
    stop_routes = defaultdict(list)
    for i, r in enumerate(routes):
        for st in r: stop_routes[st].append(i)
    seen_r, seen_s = set(stop_routes[S]), {S}; q = deque((i, 1) for i in stop_routes[S])
    while q:
        i, d = q.popleft()
        for st in routes[i]:
            if st == T: return d
            if st in seen_s: continue
            seen_s.add(st)
            for j in stop_routes[st]:
                if j not in seen_r: seen_r.add(j); q.append((j, d + 1))
    return -1

def min_cost_grid(G):
    R, C = len(G), len(G[0]); D = {1: (0, 1), 2: (0, -1), 3: (1, 0), 4: (-1, 0)}
    dist = [[math.inf] * C for _ in range(R)]; dist[0][0] = 0; dq = deque([(0, 0)])
    while dq:
        r, c = dq.popleft()
        for k, (dr, dc) in D.items():
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C:
                w = 0 if G[r][c] == k else 1
                if dist[r][c] + w < dist[nr][nc]:
                    dist[nr][nc] = dist[r][c] + w
                    (dq.appendleft if w == 0 else dq.append)((nr, nc))
    return dist[R - 1][C - 1]

def shortest_path_all_nodes(adj):
    n = len(adj); full = (1 << n) - 1
    q = deque((v, 1 << v, 0) for v in range(n)); seen = {(v, 1 << v) for v in range(n)}
    while q:
        v, m, d = q.popleft()
        if m == full: return d
        for w in adj[v]:
            st = (w, m | 1 << w)
            if st not in seen: seen.add(st); q.append((w, st[1], d + 1))

class RatioDSU:
    def __init__(self): self.p = {}; self.w = {}            # value(x) = w[x] * value(p[x])
    def find(self, x):
        if self.p[x] != x:
            root = self.find(self.p[x]); self.w[x] *= self.w[self.p[x]]; self.p[x] = root
        return self.p[x]
    def add(self, a, b, k):                                  # a / b = k
        for x in (a, b):
            if x not in self.p: self.p[x] = x; self.w[x] = 1.0
        ra, rb = self.find(a), self.find(b)
        if ra != rb: self.p[ra] = rb; self.w[ra] = k * self.w[b] / self.w[a]
    def query(self, a, b):
        if a not in self.p or b not in self.p or self.find(a) != self.find(b): return -1.0
        return self.w[a] / self.w[b]

def largest_component_by_factor(nums):
    V = max(nums) + 1; spf = list(range(V))
    for i in range(2, int(V ** 0.5) + 1):
        if spf[i] == i:
            for j in range(i * i, V, i):
                if spf[j] == j: spf[j] = i
    parent = list(range(V))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for x in nums:
        y = x
        while y > 1:
            p = spf[y]; parent[find(x)] = find(p)
            while y % p == 0: y //= p
    return max(Counter(find(x) for x in nums).values())

def parallel_courses(n, durations, prereq):
    indeg = [0] * n; adj = defaultdict(list)
    for a, b in prereq: adj[a].append(b); indeg[b] += 1           # a before b
    finish = durations[:]; q = deque(i for i in range(n) if indeg[i] == 0); done = 0
    while q:
        u = q.popleft(); done += 1
        for v in adj[u]:
            finish[v] = max(finish[v], finish[u] + durations[v]); indeg[v] -= 1
            if indeg[v] == 0: q.append(v)
    return max(finish) if done == n else None

for _ in range(150):
    M = [[rng.randint(0, 6) for _ in range(rng.randint(1, 4))]]; M += [[rng.randint(0, 6) for _ in M[0]] for _ in range(rng.randint(0, 3))]
    R, C = len(M), len(M[0])
    @lru_cache(None)
    def brute(r, c):
        return 1 + max([brute(r + dr, c + dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                        if 0 <= r + dr < R and 0 <= c + dc < C and M[r + dr][c + dc] > M[r][c]], default=0)
    assert longest_increasing_path(M) == max(brute(r, c) for r in range(R) for c in range(C))
for _ in range(150):
    n = rng.randint(2, 7); edges = [(rng.randrange(n), rng.randrange(n), rng.randint(1, 3)) for _ in range(rng.randint(1, 12))]
    edges = [(u, v, w) for u, v, w in edges if u != v]
    dist, ways = count_shortest_paths(n, edges, 0)
    def all_paths(u, target, seen, cost):                   # simple paths suffice: positive weights
        if u == target: yield cost; return
        for a, b, w in edges:
            for x, y in ((a, b), (b, a)):
                if x == u and y not in seen: yield from all_paths(y, target, seen | {y}, cost + w)
    for v in range(n):
        costs = list(all_paths(0, v, {0}, 0))
        if costs:
            m = min(costs); assert dist[v] == m
            # parallel edges count as different paths; enumeration over edge list does the same
            assert ways[v] == costs.count(m)
for _ in range(150):
    n = rng.randint(2, 6); edges = [(rng.randrange(n), rng.randrange(n), rng.randint(1, 9)) for _ in range(rng.randint(1, 10))]
    best = math.inf
    def walk(u, seen, cost, used):
        global best
        if u == n - 1: best = min(best, cost); return
        for a, b, w in edges:
            if a == u and b not in seen:
                walk(b, seen | {b}, cost + w, used)
                if not used: walk(b, seen | {b}, cost + w // 2, True)
    walk(0, {0}, 0, False)
    assert cheapest_with_coupon(n, edges, 0, n - 1) == (best if best < math.inf else -1)
assert bus_routes([[1, 2, 7], [3, 6, 7]], 1, 6) == 2 and bus_routes([[7, 12], [4, 5, 15], [6], [15, 19], [9, 12, 13]], 15, 12) == -1
for _ in range(150):
    G = [[rng.randint(1, 4) for _ in range(rng.randint(1, 3))]]; G += [[rng.randint(1, 4) for _ in G[0]] for _ in range(rng.randint(0, 2))]
    R, C = len(G), len(G[0]); best = math.inf
    for choice in itertools.product(range(1, 5), repeat=R * C):    # brute force over all re-pointings
        cost = sum(choice[i] != G[i // C][i % C] for i in range(R * C))
        if cost >= best: continue
        r = c = 0; seen = set()
        while (r, c) not in seen and 0 <= r < R and 0 <= c < C and (r, c) != (R - 1, C - 1):
            seen.add((r, c)); dr, dc = {1: (0, 1), 2: (0, -1), 3: (1, 0), 4: (-1, 0)}[choice[r * C + c]]; r, c = r + dr, c + dc
        if (r, c) == (R - 1, C - 1): best = cost
    assert min_cost_grid(G) == best
assert shortest_path_all_nodes([[1, 2, 3], [0], [0], [0]]) == 4
for _ in range(60):
    n = rng.randint(1, 6); edges = {(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < 0.5}
    edges |= {(i, i + 1) for i in range(n - 1)}                       # connected
    adj = [[v for v in range(n) if (min(u, v), max(u, v)) in edges] for u in range(n)]
    d = [[0 if i == j else (1 if (min(i, j), max(i, j)) in edges else math.inf) for j in range(n)] for i in range(n)]
    for k_ in range(n):
        for i in range(n):
            for j in range(n): d[i][j] = min(d[i][j], d[i][k_] + d[k_][j])
    best = min((sum(d[p[i]][p[i + 1]] for i in range(n - 1)) for p in itertools.permutations(range(n))), default=0)
    assert shortest_path_all_nodes(adj) == best
ds = RatioDSU(); ds.add("a", "b", 2.0); ds.add("b", "c", 3.0)
assert abs(ds.query("a", "c") - 6.0) < 1e-9 and abs(ds.query("c", "a") - 1 / 6) < 1e-9 and ds.query("a", "x") == -1.0
for _ in range(100):
    nums = rng.sample(range(2, 60), rng.randint(1, 10))
    comp = {x: {x} for x in nums}
    for x, y in itertools.combinations(nums, 2):
        if math.gcd(x, y) > 1:
            merged = comp[x] | comp[y]
            for z in merged: comp[z] = merged
    assert largest_component_by_factor(nums) == max(len(s) for s in comp.values())
assert parallel_courses(3, [3, 2, 5], [(0, 2), (1, 2)]) == 8 and parallel_courses(2, [1, 1], [(0, 1), (1, 0)]) is None
print("Set C passes")
```

### Set D: dynamic programming

**Drill 128.22. Delete and earn.** Choosing value $x$ earns $x$ and deletes every $x-1$ and $x+1$. Maximize the total.

*Recognition.* Choosing a value means taking all its copies (earning $`x\cdot\text{count}(x)`$) and forbids its neighbours: after aggregating by value, it is house robber on the value line. $O(n+V)$ or $O(n\log n)$ over sorted distinct values.

**Drill 128.23. Maximum profit in job scheduling.** Jobs with start, end and profit; choose non-overlapping jobs maximizing profit.

*Recognition.* Weighted interval scheduling: greedy fails with weights (Chapter 121). Sort by end; `dp[i] = max(dp[i-1], profit_i + dp[p(i)])` with $p(i)$ the number of jobs ending at or before job $i$ starts, by binary search. $O(n\log n)$.

**Drill 128.24. Longest common increasing subsequence.** The longest sequence that is a subsequence of both arrays and strictly increasing.

*Recognition.* Combines LCS and LIS; the naive state (i, j, last value) is cubic. Fix the second array's index as the end: `best[j]` = LCIS ending with $b_j$. Iterate over $a_i$; keep the best `best[j]` over $j$ with $b_j< a_i$ seen so far in the row as a running maximum; when $b_j=a_i$, update `best[j]` with running maximum + 1. $O(nm)$.

**Drill 128.25. Cherry pickup.** In an $n\times n$ grid with cherries (1), empty cells (0) and walls ($-1$), go from the top-left to the bottom-right moving right/down, then back moving left/up, maximizing cherries collected (each counted once).

*Recognition.* Two independent greedy trips fail (the first trip's best path can ruin the second). Model both trips as two walkers moving forward simultaneously: after $t$ steps both are on the anti-diagonal $r+c=t$, so the state is $(t,r_1,r_2)$; when they share a cell, count it once. $O(n^3)$.

**Drill 128.26. Predict the winner.** Two players alternately take a number from either end of an array; does the first player win (or tie)?

*Recognition.* Two-player zero-sum games with optimal play: minimax DP on intervals, storing the **score difference** for the player to move: `d(i, j) = max(a_i - d(i+1, j), a_j - d(i, j-1))`. $O(n^2)$.

**Drill 128.27. Strange printer.** A printer prints runs of one character over any range, overwriting. Find the minimum number of turns to print a string.

*Recognition.* Interval DP with the "first character" trick: `f(i, j)` = turns for $s[i..j]$. Print $s_i$ alone (1 + `f(i+1, j)`), or let the print of $s_i$ extend to a later position $k$ with $s_k=s_i$, splitting into `f(i, k-1) + f(k+1, j)` where the first part's run of $s_i$ also covers $s_k$. $O(n^3)$.

**Drill 128.28. Split array into consecutive subsequences.** Can a sorted array be split into subsequences of consecutive integers, each of length at least 3?

*Recognition.* Greedy with counts: each number should extend an existing subsequence ending at $x-1$ if one exists (extending never hurts), otherwise start a new one, which requires $x+1$ and $x+2$ to be available. Exchange argument: starting a new sequence when an extension was possible can only leave a short sequence behind. $O(n)$.

```python
def delete_and_earn(nums):
    gain = Counter()
    for x in nums: gain[x] += x
    take = skip = 0; prev = None
    for v in sorted(gain):
        if prev is not None and v == prev + 1: take, skip = skip + gain[v], max(take, skip)
        else: take, skip = max(take, skip) + gain[v], max(take, skip)
        prev = v
    return max(take, skip)

def job_scheduling(jobs):
    jobs = sorted(jobs, key=lambda j: j[1]); ends = [e for _, e, _ in jobs]; dp = [0] * (len(jobs) + 1)
    for i, (s, e, p) in enumerate(jobs, 1):
        k = bisect.bisect_right(ends, s, 0, i - 1)
        dp[i] = max(dp[i - 1], p + dp[k])
    return dp[-1]

def lcis(a, b):
    best = [0] * len(b)
    for x in a:
        run = 0
        for j, y in enumerate(b):
            if y < x: run = max(run, best[j])
            elif y == x: best[j] = max(best[j], run + 1)
    return max(best, default=0)

def cherry_pickup(G):
    n = len(G); NEG = -math.inf
    @lru_cache(None)
    def f(t, r1, r2):
        c1, c2 = t - r1, t - r2
        if not (0 <= r1 < n and 0 <= c1 < n and 0 <= r2 < n and 0 <= c2 < n): return NEG
        if G[r1][c1] < 0 or G[r2][c2] < 0: return NEG
        here = G[r1][c1] + (G[r2][c2] if r1 != r2 else 0)
        if t == 2 * n - 2: return here
        nxt = max(f(t + 1, r1 + a, r2 + b) for a in (0, 1) for b in (0, 1))
        return here + nxt
    return max(0, f(0, 0, 0))

def predict_winner(a):
    @lru_cache(None)
    def d(i, j):
        return 0 if i > j else max(a[i] - d(i + 1, j), a[j] - d(i, j - 1))
    return d(0, len(a) - 1) >= 0

def strange_printer(s):
    s = "".join(ch for i, ch in enumerate(s) if i == 0 or ch != s[i - 1])
    @lru_cache(None)
    def f(i, j):
        if i > j: return 0
        res = 1 + f(i + 1, j)
        for k in range(i + 1, j + 1):
            if s[k] == s[i]: res = min(res, f(i, k - 1) + f(k + 1, j))
        return res
    return f(0, len(s) - 1)

def split_consecutive(nums):
    left = Counter(nums); ends = Counter()
    for x in nums:
        if not left[x]: continue
        left[x] -= 1
        if ends[x - 1]: ends[x - 1] -= 1; ends[x] += 1
        elif left[x + 1] and left[x + 2]: left[x + 1] -= 1; left[x + 2] -= 1; ends[x + 2] += 1
        else: return False
    return True

for _ in range(300):
    nums = [rng.randint(1, 7) for _ in range(rng.randint(0, 9))]
    vals = sorted(set(nums))
    best = max((sum(v * nums.count(v) for v in sub) for r in range(len(vals) + 1) for sub in itertools.combinations(vals, r)
                if all(b - a != 1 for a, b in zip(sub, sub[1:]))), default=0)
    assert delete_and_earn(nums) == best
    jobs = []
    for _ in range(rng.randint(0, 7)):
        s = rng.randint(0, 10); jobs.append((s, s + rng.randint(1, 5), rng.randint(1, 20)))
    bj = max((sum(p for _, _, p in c) for r in range(len(jobs) + 1) for c in itertools.combinations(sorted(jobs, key=lambda j: j[0]), r)
              if all(x[1] <= y[0] for x, y in zip(c, c[1:]))), default=0)
    assert job_scheduling(jobs) == bj
    a = [rng.randint(0, 5) for _ in range(rng.randint(0, 7))]; b = [rng.randint(0, 5) for _ in range(rng.randint(0, 7))]
    def subseqs(x): return {c for r in range(len(x) + 1) for c in itertools.combinations(x, r)}
    common = [c for c in subseqs(a) & subseqs(b) if all(p < q for p, q in zip(c, c[1:]))]
    assert lcis(a, b) == max(map(len, common))
    arr = [rng.randint(0, 9) for _ in range(rng.randint(1, 8))]
    @lru_cache(None)
    def g(i, j, first):                                    # brute force: explicit maximin on scores
        if i > j: return 0
        if first: return max(arr[i] + g(i + 1, j, False), arr[j] + g(i, j - 1, False))
        return min(g(i + 1, j, True), g(i, j - 1, True))
    assert predict_winner(arr) == (2 * g(0, len(arr) - 1, True) >= sum(arr))
for _ in range(80):
    n = rng.randint(1, 4); G = [[rng.choice([0, 1, 1, -1]) for _ in range(n)] for _ in range(n)]; G[0][0] = max(G[0][0], 0); G[-1][-1] = max(G[-1][-1], 0)
    def paths(r, c):
        if G[r][c] < 0: return []
        if (r, c) == (n - 1, n - 1): return [[(r, c)]]
        out = []
        if r + 1 < n: out += [[(r, c)] + p for p in paths(r + 1, c)]
        if c + 1 < n: out += [[(r, c)] + p for p in paths(r, c + 1)]
        return out
    P = paths(0, 0)
    best = max((sum(G[r][c] for r, c in set(p) | set(q)) for p in P for q in P), default=0)
    assert cherry_pickup(G) == best
for _ in range(60):
    s = "".join(rng.choice("ab") for _ in range(rng.randint(1, 6)))
    # brute force: BFS over canvases, each turn paints a run of one character over a range
    target = s; start = "_" * len(s); seen = {start}; q = deque([(start, 0)])
    while q:
        cur, d = q.popleft()
        if cur == target: break
        for ch in "ab":
            for i in range(len(s)):
                for j in range(i, len(s)):
                    nxt = cur[:i] + ch * (j - i + 1) + cur[j + 1:]
                    if nxt not in seen: seen.add(nxt); q.append((nxt, d + 1))
    assert strange_printer(s) == d
for _ in range(300):
    nums = sorted(rng.randint(1, 6) for _ in range(rng.randint(1, 9)))
    @lru_cache(None)
    def can(rem):
        if not rem: return True
        x = rem[0]
        for L in range(3, len(rem) + 1):
            seq = list(range(x, x + L)); r = list(rem)
            ok = True
            for v in seq:
                if v in r: r.remove(v)
                else: ok = False; break
            if not ok: break
            if can(tuple(r)): return True
        return False
    assert split_consecutive(nums) == can(tuple(nums))
print("Set D passes")
```

### Set E: mixed hard problems

**Drill 128.29. Minimum interval to include each query.** Intervals and point queries; for each query, the size of the smallest interval containing it ($-1$ if none).

*Recognition.* Many queries over static intervals: offline. Sort queries; sweep, pushing intervals that start at or before the query into a min-heap by size, lazily popping those that end before the query. $O((n+q)\log n)$.

**Drill 128.30. Remove invalid parentheses.** Remove the minimum number of parentheses to make the string valid; return all distinct results.

*Recognition.* "Minimum number of removals" and "all results": BFS by number of removals, level by level, stopping at the first level containing a valid string; deduplicate with a set. A smarter DFS first counts the excess open and close parentheses that must go.

**Drill 128.31. $k$-th smallest pair distance.** Given an array, return the $k$-th smallest $|a_i-a_j|$ over pairs.

*Recognition.* "$`k`$-th smallest" over $\Theta(n^2)$ implicit values: binary search on the answer $d$, counting pairs with distance $\le d$ with two pointers on the sorted array in $O(n)$. $O(n\log n+n\log W)$.

**Drill 128.32. Making a large island.** In a binary grid, change at most one 0 to 1; return the largest island possible.

*Recognition.* Recomputing islands for each flip is $O((mn)^2)$. Label islands once with their sizes; for each 0, sum the sizes of the *distinct* adjacent island labels plus one. $O(mn)$.

**Drill 128.33. Number of atoms.** Parse a chemical formula with nested parentheses and multipliers (`K4(ON(SO3)2)2`) into sorted atom counts.

*Recognition.* Nested structure with multipliers: a stack of counters (Chapter 112's decode-string pattern). On `(`, push a new counter; on `)` followed by a number, pop, multiply, and merge into the counter below.

**Drill 128.34. Employee free time.** Given each employee's sorted list of busy intervals, return the common free intervals of positive length.

*Recognition.* Merge all intervals (a heap $k$-way merge, or sort all), then output gaps between merged intervals. $O(N\log k)$.

**Drill 128.35. Find the $k$-th smallest element in a sorted matrix.** Rows and columns sorted; $n\times n$.

*Recognition.* Either a heap from the first column ($`O(k\log n)`$) or binary search on the value with a staircase count from the bottom-left corner ($`O(n\log W)`$), which is better for large $k$.

**Drill 128.36. Count of smaller elements in a stream with deletions, online.** Support `insert(x)`, `delete(x)`, and `rank(x)` (number of stored elements $< x$) for values up to $10^9$, operations arriving online.

*Recognition.* Online with large values: no offline compression. Options: `SortedList`, a treap (Chapter 124), or a dynamic segment tree over the value range. The bucketed sorted list is the practical Python answer.

```python
def min_interval_queries(intervals, queries):
    intervals = sorted(intervals); order = sorted(range(len(queries)), key=lambda i: queries[i])
    heap, i, ans = [], 0, [-1] * len(queries)
    for qi in order:
        q = queries[qi]
        while i < len(intervals) and intervals[i][0] <= q:
            l, r = intervals[i]; heapq.heappush(heap, (r - l + 1, r)); i += 1
        while heap and heap[0][1] < q: heapq.heappop(heap)
        if heap: ans[qi] = heap[0][0]
    return ans

def valid_parens(s):
    bal = 0
    for ch in s:
        bal += ch == "("; bal -= ch == ")"
        if bal < 0: return False
    return bal == 0
def remove_invalid(s):
    level = {s}
    while True:
        good = {x for x in level if valid_parens(x)}
        if good: return sorted(good)
        level = {x[:i] + x[i + 1:] for x in level for i in range(len(x)) if x[i] in "()"}

def kth_pair_distance(a, k):
    a = sorted(a); lo, hi = 0, a[-1] - a[0]
    while lo < hi:
        mid = (lo + hi) // 2; cnt = 0; l = 0
        for r in range(len(a)):
            while a[r] - a[l] > mid: l += 1
            cnt += r - l
        if cnt >= k: hi = mid
        else: lo = mid + 1
    return lo

def largest_island(G):
    n, m = len(G), len(G[0]); label = {}; size = {}; lab = 2
    for r in range(n):
        for c in range(m):
            if G[r][c] == 1 and (r, c) not in label:
                stack = [(r, c)]; label[(r, c)] = lab; cnt = 0
                while stack:
                    x, y = stack.pop(); cnt += 1
                    for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                        if 0 <= nx < n and 0 <= ny < m and G[nx][ny] == 1 and (nx, ny) not in label:
                            label[(nx, ny)] = lab; stack.append((nx, ny))
                size[lab] = cnt; lab += 1
    best = max(size.values(), default=0)
    for r in range(n):
        for c in range(m):
            if G[r][c] == 0:
                labs = {label[(x, y)] for x, y in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)) if (x, y) in label}
                best = max(best, 1 + sum(size[l] for l in labs))
    return best

def count_atoms(f):
    stack = [Counter()]; i = 0
    def number():
        nonlocal i
        j = i
        while i < len(f) and f[i].isdigit(): i += 1
        return int(f[j:i]) if i > j else 1
    while i < len(f):
        if f[i] == "(": stack.append(Counter()); i += 1
        elif f[i] == ")":
            i += 1; mult = number(); top = stack.pop()
            for k, v in top.items(): stack[-1][k] += v * mult
        else:
            j = i + 1
            while j < len(f) and f[j].islower(): j += 1
            name = f[i:j]; i = j; stack[-1][name] += number()
    return "".join(k + (str(v) if v > 1 else "") for k, v in sorted(stack[0].items()))

def employee_free_time(schedules):
    allv = sorted(iv for s in schedules for iv in s); free = []; end = allv[0][1]
    for s, e in allv[1:]:
        if s > end: free.append((end, s))
        end = max(end, e)
    return free

def kth_in_sorted_matrix(M, k):
    n = len(M); lo, hi = M[0][0], M[-1][-1]
    while lo < hi:
        mid = (lo + hi) // 2; cnt = 0; c = n - 1
        for r in range(n):
            while c >= 0 and M[r][c] > mid: c -= 1
            cnt += c + 1
        if cnt >= k: hi = mid
        else: lo = mid + 1
    return lo

for _ in range(200):
    iv = []
    for _ in range(rng.randint(0, 6)):
        l = rng.randint(0, 15); iv.append((l, l + rng.randint(0, 6)))
    qs = [rng.randint(0, 22) for _ in range(rng.randint(1, 6))]
    assert min_interval_queries(iv, qs) == [min([r - l + 1 for l, r in iv if l <= q <= r], default=-1) for q in qs]
assert remove_invalid("()())()") == ["(())()", "()()()"] and remove_invalid(")(") == [""]
for _ in range(150):
    s = "".join(rng.choice("()a") for _ in range(rng.randint(0, 8)))
    # brute force: keep subsequences that drop only parentheses, valid, with maximal length
    keep = [x for x in {"".join(s[i] for i in idx) for r in range(len(s) + 1) for idx in itertools.combinations(range(len(s)), r)
                        if all(s[j] in "()" for j in set(range(len(s))) - set(idx))} if valid_parens(x)]
    L = max(map(len, keep)); assert remove_invalid(s) == sorted(x for x in keep if len(x) == L)
for _ in range(200):
    a = [rng.randint(0, 30) for _ in range(rng.randint(2, 10))]; d = sorted(abs(x - y) for x, y in itertools.combinations(a, 2))
    k = rng.randint(1, len(d)); assert kth_pair_distance(a, k) == d[k - 1]
for _ in range(100):
    n, m = rng.randint(1, 4), rng.randint(1, 4); G = [[rng.randint(0, 1) for _ in range(m)] for _ in range(n)]
    def biggest(H):
        seen, best = set(), 0
        for r in range(n):
            for c in range(m):
                if H[r][c] and (r, c) not in seen:
                    st, cnt = [(r, c)], 0; seen.add((r, c))
                    while st:
                        x, y = st.pop(); cnt += 1
                        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                            if 0 <= nx < n and 0 <= ny < m and H[nx][ny] and (nx, ny) not in seen: seen.add((nx, ny)); st.append((nx, ny))
                    best = max(best, cnt)
        return best
    flips = [biggest(G)] + [biggest([[1 if (x, y) == (r, c) else G[x][y] for y in range(m)] for x in range(n)])
                            for r in range(n) for c in range(m) if G[r][c] == 0]
    assert largest_island(G) == max(flips)
assert count_atoms("H2O") == "H2O" and count_atoms("Mg(OH)2") == "H2MgO2" and count_atoms("K4(ON(SO3)2)2") == "K4N2O14S4"
assert employee_free_time([[(1, 2), (5, 6)], [(1, 3)], [(4, 10)]]) == [(3, 4)]
for _ in range(100):
    n = rng.randint(1, 5); base = sorted(rng.randint(0, 20) for _ in range(n * n))
    M = [[0] * n for _ in range(n)]
    for idx, (r, c) in enumerate(sorted(((r, c) for r in range(n) for c in range(n)), key=lambda p: (p[0] + p[1], p[0]))): M[r][c] = base[idx]
    assert all(M[r][c] <= M[r][c + 1] for r in range(n) for c in range(n - 1)) and all(M[r][c] <= M[r + 1][c] for r in range(n - 1) for c in range(n))
    k = rng.randint(1, n * n); assert kth_in_sorted_matrix(M, k) == sorted(base)[k - 1]

class OnlineRank:
    LOAD = 64
    def __init__(self): self.buckets = []
    def insert(self, x):
        if not self.buckets: self.buckets.append([x]); return
        i = min(bisect.bisect_left([b[-1] for b in self.buckets], x), len(self.buckets) - 1)
        bisect.insort(self.buckets[i], x)
        if len(self.buckets[i]) > 2 * self.LOAD: b = self.buckets[i]; self.buckets[i:i + 1] = [b[:self.LOAD], b[self.LOAD:]]
    def delete(self, x):
        for i, b in enumerate(self.buckets):
            if b[-1] >= x:
                j = bisect.bisect_left(b, x)
                if j < len(b) and b[j] == x:
                    b.pop(j)
                    if not b: self.buckets.pop(i)
                    return True
                return False
        return False
    def rank(self, x):
        r = 0
        for b in self.buckets:
            if b[-1] < x: r += len(b)
            else: return r + bisect.bisect_left(b, x)
        return r
orank, ref = OnlineRank(), []
for _ in range(5000):
    op = rng.random(); x = rng.randint(0, 10**9)
    if ref and op < 0.3:
        y = rng.choice(ref); ref.remove(y); assert orank.delete(y)
    elif op < 0.7: bisect.insort(ref, x); orank.insert(x)
    else: assert orank.rank(x) == bisect.bisect_left(ref, x)
print("Set E passes")
```

All five sets pass in the recorded run, each against an independent brute force on random inputs (enumeration of subarrays, subsequences, paths, schedules, canvases or flips). The brute forces are written from the problem definitions rather than as second implementations of the same idea: the strange-printer check performs a breadth-first search over all intermediate canvases, and the cherry-pickup check enumerates pairs of monotone paths and counts the union of their cells, which is exactly the "count each cherry once" rule. The value of this discipline showed during writing: the first version of the sliding-window median moved an element that had just been marked deleted from one heap to the other, and the comparison with sorted windows failed within the first few random arrays.

## How to practise with this bank

Treat each set as a 90-minute session: pick three drills at random, solve each under the time limit while talking aloud, and test with the brute force before reading the solution. Record the failure category when a drill goes wrong, using the categories of Chapter 105: recognition (chose the wrong technique), design (right technique, wrong state or invariant), implementation (bugs), testing (missed edge cases), and communication (could not explain complexity or correctness). After a week, the categories show where to spend time: recognition failures call for re-reading the recognition system above and the "When X fails" sections of the technique chapters; implementation failures call for rewriting the laboratory code of the relevant chapter from memory. The company mocks of Chapter 129 then combine these drills into full interview loops.

## Interview questions with model answers

**"How do you decide on an approach in the first five minutes?"** Restate the problem with an example; read the constraints to set the target complexity; look for the signal words and the properties of the input (contiguous, sorted, positive, small universe, DAG); write the brute force and identify what it recomputes; then choose the technique that removes the recomputation and confirm its complexity against the constraints.

**"Your sliding-window solution fails on some inputs. What do you check?"** Whether validity is monotone under shrinking: negative numbers break sum windows, and "exactly $k$" conditions are not monotone (use the at-most difference).

**"When is binary search on the answer valid?"** When feasibility is monotone in the parameter (if $x$ works, every larger $x$ works, or every smaller). State the predicate, prove monotonicity in a sentence, and make the feasibility check fast.

**"How do you recognize a DP?"** Overlapping subproblems (the brute force recomputes the same sub-question with the same parameters) and optimal substructure (the answer combines answers of sub-questions). Count the states and transitions to get the complexity before coding.

## Exercises

**Exercise 128.1.** For each statement, name the technique and the target complexity: (a) "$`n\le 2\times10^5`$, find the length of the longest subarray whose sum is divisible by $k$"; (b) "$`n\le 18`$, minimum cost to visit all cities"; (c) "$`n\le 10^5`$ positive weights, minimize the largest sum when splitting the array into $m$ parts"; (d) "$`n\le 10^5`$ queries 'is $x$ reachable from $y$' after edges are added online".

*Solution.* (a) Prefix sums modulo $k$ with the first index of each remainder in a hash map, $O(n)$. (b) Bitmask DP over (visited set, current city), $O(2^nn^2)$. (c) Binary search on the largest sum with a greedy feasibility check, $O(n\log\sum)$. (d) Union–find for undirected connectivity, near-constant per operation; if edges are directed, reachability under insertions is hard in general and the conversation should establish the graph type.

**Exercise 128.2.** Why does the "at most $k$" window count $r-l+1$ new subarrays for each right end?

*Solution.* After shrinking, $[l,r]$ is the longest valid window ending at $r$; every window $[l',r]$ with $l\le l'\le r$ is a sub-window of a valid window and therefore valid (at most $k$ distinct values is preserved under shrinking), and every window starting before $l$ is invalid. So exactly $r-l+1$ valid windows end at $r$.

**Exercise 128.3.** In Drill 128.2, prove that popping the deque's front after recording it is safe.

*Solution.* If $P_j-P_i\ge K$ for the front index $i$, any later $j'>j$ using the same start $i$ would give a longer subarray $j'-i>j-i$; so $i$ cannot be the start of a better answer and can be discarded.

**Exercise 128.4.** In Drill 128.3, what goes wrong if both stacks use strict comparisons?

*Solution.* With equal values, a subarray whose minimum occurs twice would be counted for both occurrences, overcounting. One side must use strict and the other non-strict comparison so that each subarray is attributed to exactly one occurrence of its minimum (here, the leftmost).

**Exercise 128.5.** Why can the maximum frequency in Drill 128.8 only decrease by one after a pop?

*Solution.* An element at frequency $f$ was pushed onto every level $1..f$ as its frequency grew. When the top level $f$ empties, every element that had frequency $f$ now has frequency $f-1$ and is still on level $f-1$, which is therefore non-empty.

**Exercise 128.6.** In Drill 128.25 (cherry pickup), why is it wrong to take the best path, remove its cherries, and then take the best path again?

*Solution.* The first path may collect cherries in a way that leaves the remaining cherries unreachable together, while a slightly worse first path allows a much better second path. Example: a grid where the single best path takes one cherry from each of two branches that a pair of paths could cover entirely. The two-walker DP considers both paths jointly. Constructing a concrete $3\times3$ counterexample by brute force is a good exercise with the laboratory's path enumerator.

**Exercise 128.7.** Give the complexity of Drill 128.16 (bus routes) in terms of the total length $L$ of all routes, and explain why BFS over stops would be slower.

*Solution.* Each route is enqueued once and its stops scanned once, and each stop's route list is scanned once: $O(L)$. BFS over stops with an edge between every pair of stops on the same route creates $O(\sum|r|^2)$ edges, quadratic in the route length.

**Exercise 128.8.** In the weighted union–find of Drill 128.19, derive the weight assigned when linking root $r_a$ under root $r_b$ for the equation $a/b=k$.

*Solution.* We store $\text{val}(x)=w_x\cdot\text{val}(\text{root}(x))$. After the union we need $\text{val}(r_a)=w_{r_a}\text{val}(r_b)$ with $\text{val}(a)=k\thinspace\text{val}(b)$. Substituting $\text{val}(a)=w_a\text{val}(r_a)$ and $\text{val}(b)=w_b\text{val}(r_b)$ gives $w_aw_{r_a}\text{val}(r_b)=k\thinspace w_b\text{val}(r_b)$, so $w_{r_a}=k\thinspace w_b/w_a$.

**Exercise 128.9.** Strange printer: why can consecutive duplicate characters be collapsed before the DP?

*Solution.* Any printing of the string can be transformed into one where each maximal run of equal characters is printed by the same turns: a turn printing the character over part of the run can be extended to the whole run without affecting other positions (the run's characters are all equal and are the final values). So the answer for `aab` equals that for `ab`, and collapsing reduces the DP size.

**Exercise 128.10.** In Drill 128.31, why does the binary search return an actual pair distance rather than some value between distances?

*Solution.* Let $c(d)$ be the number of pairs at distance at most $d$. The search finds the smallest $d$ with $c(d)\ge k$. The function $c$ is a step function that increases only at actual pair distances; if $d$ were not a pair distance, then $c(d-1)=c(d)$, so $d-1$ would also satisfy the condition, contradicting minimality.

## Reference problem bank: harder patterns and mixed problems

The following worked problems retain the earlier ML reference's algorithm examples in their DSA subject chapter. Use them as additional implementation and proof practice after the main treatment. Their complete executable block uses its own seeded checks.

#### Patterns that recur in hard problems

**Binary search on the answer, both directions.** "Minimize the maximum" and "maximize the minimum" are binary searches over the answer with a greedy feasibility check. *Splitting an array* of positive values into $k$ contiguous parts to minimize the largest part sum: for a cap $c$, greedily extend each part until the next element would exceed $c$; the number of parts needed is nonincreasing in $c$, so the smallest feasible cap is a first-True search over $[\max a,\sum a]$. The greedy check is correct because closing a part earlier never helps: any feasible split can be shifted to put as many elements as possible into earlier parts without exceeding the cap. *Placing $`k`$ items* on sorted positions to maximize the minimum gap is the mirror image: feasibility ("can the gap be at least $d$?") is nonincreasing in $d$, so the answer is the *last* True, found with the upper middle `(lo + hi + 1) // 2` to avoid an infinite loop. Recognizing the monotone predicate is the main step: the search space is the answer, not the input.

**Weighted variants and Fenwick trees over values.** The longest increasing subsequence with a profit per element (maximize total profit rather than length) loses the patience-sorting trick, but the DP $best(v)=p+\max_{u< v}best(u)$ over values is a prefix-maximum query: coordinate-compress the values and keep a Fenwick tree of maxima indexed by value, querying ranks below the current value before updating. The cost is $O(n\log n)$.

**Meet in the middle.** Subset sum closest to a target with $n\le40$ signed values cannot use the pseudo-polynomial DP (values are large and signed) and $2^{40}$ is too many subsets. Split the array in half, enumerate the $2^{n/2}$ subset sums of each half, sort one list, and for each sum of the other half binary search for the best partner, in $O(2^{n/2}n)$. Meet in the middle replaces $2^n$ by $2^{n/2}$ whenever a solution decomposes into two independent halves joined by a simple condition. When the state is a set but the cost depends on order, bitmask DP (Chapter 120) is the alternative.

**Bidirectional search.** For a shortest path between two given nodes with branching factor $b$ and distance $d$, BFS from both ends explores about $2b^{d/2}$ nodes instead of $b^d$. Expand the smaller frontier, and when a newly reached node has been seen from the other side, finish the current layer before returning, because a shorter connection can appear later in the same layer. It needs the target explicitly and reversible edges.

**Monotone windows after sorting.** "Maximum frequency of an element after at most $k$ increments": after sorting, the best target is some array value $a_r$, and the cheapest elements to raise to it are those just below it, a contiguous window. The cost of raising $a_l..a_r$ to $a_r$ is $a_r(r-l+1)-\sum a_{l..r}$, which grows when the window grows, so a sliding window applies. Sorting created the monotonicity.

**Counting pairs of prefixes with an order structure.** The number of subarrays with sum in $[lo,hi]$ counts pairs of prefixes $P_i< P_j$ (by position) with $lo\le P_j-P_i\le hi$. Process prefixes left to right and count earlier prefixes in $[P_j-hi,P_j-lo]$ with a Fenwick tree over compressed prefix values, in $O(n\log n)$; the merge-sort counting of Chapter 113 is the offline alternative. The question to ask is which metadata to store per prefix: a count for "how many", the first index for "longest", a remainder for divisibility (a subarray of length at least two whose sum is a multiple of $k$ needs equal remainders at indices at least two apart, so store the *first* index of each remainder).

**Lazy deletion and reversal.** When items must be removed from a heap, mark them and discard them when they surface (Chapter 115). When edges are deleted over time and connectivity is queried after each deletion, process the operations in reverse: deletions become insertions, which union–find handles efficiently. Offline reversal is often the key to a problem that looks dynamic.

**State dominance.** In searches over states with resources (remaining eliminations, fuel, time), a state that is at the same node with more resource dominates the other, and the dominated state can be skipped. Graph search over rich states (Chapter 116) relies on this to stay tractable.

**Reservoir sampling.** To sample one item uniformly from a stream of unknown length in $O(1)$ memory, keep the $i$-th item (1-based) with probability $1/i$. By induction, after $n$ items each earlier item survives with probability $\frac1i\prod_{j=i+1}^n(1-\frac1j)=\frac1i\cdot\frac in=\frac1n$. For $k$ items, keep the $i$-th with probability $k/i$, replacing a random member of the reservoir. The laboratory draws 50,000 samples from a stream of five items and finds counts 10,109, 10,072, 9,910, 9,967, and 9,942, consistent with uniformity (chi-square $p=0.56$).

#### The mixed mock problems

The original reference closed with twenty mixed problems that require choosing among the patterns of this chapter. Each is listed with the pattern and the section where it is solved.

**Problem 1.** Split positive package weights, in order, among $k$ trucks to minimize the largest load: binary search on the answer with a greedy check (above). **Problem 2.** Shortest subarray with sum at least $K$, signed values: prefix sums with a monotonic deque (Chapter 112). **Problem 3.** Subset sum closest to a target, $n\le40$, signed: meet in the middle (above). **Problem 4.** Non-overlapping jobs with maximum total profit: weighted interval scheduling, DP with binary search (Chapter 120). **Problem 5.** Maximum subarray sum after each point update: a segment tree whose nodes store the total, best prefix, best suffix, and best subarray, combined as $`\text{best}=\max(\text{best}_L,\text{best}_R,\text{suffix}_L+\text{prefix}_R)`$ (code below). **Problem 6.** Increasing subsequence maximizing profit: DP with a Fenwick tree of maxima over values (above). **Problem 7.** Shortest single-letter mutation sequence between words: BFS with wildcard buckets, bidirectional if large (Chapter 116). **Problem 8.** Components after each road deletion: offline reversal with union–find (above). **Problem 9.** For each index, the number of later smaller elements: merge-sort counting or a Fenwick tree over ranks (Sections 8 and 9). **Problem 10.** Choose up to $k$ items maximizing (sum of one property) × (minimum of another): sort by the second property descending so the current item is the minimum, and keep the $k$ largest first-property values in a min-heap (code below). **Problem 11.** Subarrays with equal numbers of zeros and ones: map zeros to $-1$ and count equal prefix sums (Sections 1 and 9). **Problem 12.** Maximum number of events attended, one per day, each within its interval: sweep days, push events that start into a heap of end days, discard expired events, and attend the one ending soonest (exchange argument: attending the earliest-ending open event never hurts); the code checks it against maximum bipartite matching. **Problem 13.** Tasks with durations and prerequisites, unlimited parallelism, minimum completion time: longest path in the DAG by topological order (the critical path; Chapter 116); the original's statement was cut off after "prerequisites and task durations", and this is its standard form. **Problem 14.** Minimum-cost route visiting $n\le18$ cities: Held–Karp bitmask DP (Chapter 120). **Problem 15.** Maximum XOR of a pair: bitwise trie (Chapter 124). **Problem 16.** Millions of range-minimum queries on a static array: sparse table (Chapter 124). **Problem 17.** Uniform sample from a stream of unknown length in $O(1)$ memory: reservoir sampling (above). **Problem 18.** Median after each element of a stream: two heaps (Chapter 115). **Problem 19.** Count subarrays with sum $K$ when values may be negative: prefix sums with a hash map, since sliding windows fail (Chapter 111); the original's statement retained only "array values may be negative", and this is the problem it introduced. **Problem 20.** Merge millions of sorted streams when memory cannot hold all records: $k$-way merge with a heap holding one record per stream (`heapq.merge`), or, if even the heads do not fit, a hierarchy of merges (external sorting; Chapter 113).

#### Execution under interview conditions

**A workflow.** Restate the problem and constraints; give the brute force and its complexity; identify the pattern from the constraint profile and the question's shape; state the invariant or recurrence; code it with helper functions that name the logic (a feasibility check, a `find`); test on the edge cases and a random comparison when time allows; and state the time and space complexity with the argument. If the first solution is suboptimal, say so and improve it; if stuck, solve a smaller case, relax a constraint, or look for a monotone predicate, a sorted order, or a small state.

**Lower bounds.** Recognizing when no improvement is possible saves time. Output size is a lower bound: listing all subsets takes $\Omega(n2^n)$. Information is a lower bound: comparison sorting needs $\Omega(n\log n)$, and finding an element in an unsorted array needs $\Omega(n)$ probes. If the requested complexity beats such a bound, the problem must have extra structure (bounded values, sortedness, or an offline formulation).

**A final map of distinctions.** Sliding window when validity is monotone, prefix sums with a hash map when it is not; greedy when an exchange argument exists, DP when choices interact; DP on DAGs, shortest-path algorithms on graphs with cycles; heaps for one extreme, balanced trees for order statistics, Fenwick trees for invertible prefix queries, segment trees for general associative ranges; BFS for unweighted shortest paths, Dijkstra for nonnegative weights, Bellman–Ford for negative ones; backtracking when every solution is needed or the state cannot be compressed, memoization when it can; binary search on indices when the input is sorted, on answers when feasibility is monotone.

```python
import random, math, itertools, bisect, heapq
from collections import deque, defaultdict, Counter
R = random.Random(9)
def check(name, fn, ref, gen, trials=300):
    for _ in range(trials):
        args = gen(); got, want = fn(*args), ref(*args)
        assert got == want, (name, args, got, want)
    print(f"{name:34s} ok ({trials} random cases against brute force)")
ri = lambda n, lo, hi: [R.randint(lo, hi) for _ in range(n)]

def split_array(a, k):                                # minimize the largest part sum of k contiguous parts (positive values)
    def parts_needed(cap):                            # greedy: fill each part as far as possible
        parts, cur = 1, 0
        for x in a:
            if cur + x > cap: parts += 1; cur = 0
            cur += x
        return parts
    lo, hi = max(a), sum(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if parts_needed(mid) <= k: hi = mid
        else: lo = mid + 1
    return lo
def split_ref(a, k):
    return min(max(sum(a[i:j]) for i, j in zip((0,) + c, c + (len(a),))) for c in itertools.combinations(range(1, len(a)), min(k, len(a)) - 1))
def max_min_distance(pos, k):                         # place k items to maximize the minimum gap (aggressive cows)
    pos = sorted(pos)
    def ok(d):
        cnt, last = 1, pos[0]
        for p in pos[1:]:
            if p - last >= d: cnt += 1; last = p
        return cnt >= k
    lo, hi = 0, pos[-1] - pos[0]
    while lo < hi:                                    # last True: largest d with ok(d)
        mid = (lo + hi + 1) // 2
        if ok(mid): lo = mid
        else: hi = mid - 1
    return lo
def mmd_ref(pos, k): return max(min(b - a for a, b in zip(c, c[1:])) if k > 1 else 0 for c in itertools.combinations(sorted(pos), k)) if k > 1 else 0
def max_profit_lis(vals, profits):                    # strictly increasing subsequence maximizing total profit: Fenwick of prefix maxima
    ranks = sorted(set(vals)); n = len(ranks); t = [0] * (n + 1)
    def query(i):                                     # max over ranks < i (1-based prefix of length i)
        r = 0
        while i > 0: r = max(r, t[i]); i -= i & -i
        return r
    def update(i, v):
        i += 1
        while i <= n: t[i] = max(t[i], v); i += i & -i
    best = 0
    for v, p in zip(vals, profits):
        r = bisect.bisect_left(ranks, v); cur = query(r) + p; update(r, cur); best = max(best, cur)
    return best
def mpl_ref(vals, profits):
    n = len(vals); best = 0
    for m in range(1 << n):
        idx = [i for i in range(n) if m >> i & 1]
        if all(vals[a] < vals[b] for a, b in zip(idx, idx[1:])): best = max(best, sum(profits[i] for i in idx))
    return best
def closest_subset_sum(a, target):                    # meet in the middle: O(2^(n/2) * n)
    def sums(xs):
        out = [0]
        for x in xs: out += [s + x for s in out]
        return out
    L, Rs = sums(a[:len(a) // 2]), sorted(sums(a[len(a) // 2:])); best = math.inf
    for s in L:
        i = bisect.bisect_left(Rs, target - s)
        for j in (i - 1, i):
            if 0 <= j < len(Rs): best = min(best, abs(s + Rs[j] - target))
    return best
def closest_ref(a, target): return min(abs(sum(c) - target) for k in range(len(a) + 1) for c in itertools.combinations(a, k))
def bidirectional_bfs(adj, s, t):                     # expand the smaller frontier; distances from both sides
    if s == t: return 0
    ds, dt = {s: 0}, {t: 0}; fs, ft = [s], [t]
    while fs and ft:
        if len(fs) > len(ft): fs, ft, ds, dt = ft, fs, dt, ds
        nxt, best = [], math.inf
        for u in fs:
            for v in adj[u]:
                if v in dt: best = min(best, ds[u] + 1 + dt[v])
                if v not in ds: ds[v] = ds[u] + 1; nxt.append(v)
        if best < math.inf: return best               # finish the whole layer before returning
        fs = nxt
    return -1
def bfs_dist(adj, s, t):
    d = {s: 0}; q = deque([s])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in d: d[v] = d[u] + 1; q.append(v)
    return d.get(t, -1)
def critical_path(n, dur, prereq):                    # earliest finish of all tasks with unlimited parallelism
    g = defaultdict(list); indeg = [0] * n
    for a, b in prereq: g[a].append(b); indeg[b] += 1
    start = [0] * n; q = deque(i for i in range(n) if indeg[i] == 0); seen = 0
    while q:
        u = q.popleft(); seen += 1
        for v in g[u]:
            start[v] = max(start[v], start[u] + dur[u]); indeg[v] -= 1
            if indeg[v] == 0: q.append(v)
    return max(start[i] + dur[i] for i in range(n)) if seen == n else -1
def cp_ref(n, dur, prereq):
    from functools import lru_cache
    pre = defaultdict(list)
    for a, b in prereq: pre[b].append(a)
    @lru_cache(None)
    def fin(v): return dur[v] + max([fin(u) for u in pre[v]] or [0])
    return max(fin(v) for v in range(n))
def max_freq_after_k(a, k):                           # sort, window where raising everything to the right end costs <= k
    a = sorted(a); l = 0; s = 0; best = 0
    for r, x in enumerate(a):
        s += x
        while x * (r - l + 1) - s > k: s -= a[l]; l += 1
        best = max(best, r - l + 1)
    return best
def mf_ref(a, k):
    best = 0
    for t in set(a):
        need = sorted(t - x for x in a if x <= t); c = used = 0
        for d in need:
            if used + d <= k: used += d; c += 1
        best = max(best, c)
    return best
def reservoir(stream, rng):                           # keep item i with probability 1/(i+1)
    keep = None
    for i, x in enumerate(stream):
        if rng.randrange(i + 1) == 0: keep = x
    return keep
def count_range_sum(a, lo, hi):                       # number of subarrays with sum in [lo, hi]: Fenwick over compressed prefixes
    P = [0]
    for x in a: P.append(P[-1] + x)
    vals = sorted(set(P)); t = [0] * (len(vals) + 1)
    def add(i):
        i += 1
        while i <= len(vals): t[i] += 1; i += i & -i
    def pre(i):
        r = 0
        while i > 0: r += t[i]; i -= i & -i
        return r
    cnt = 0
    for p in P:                                       # earlier prefixes q with p - hi <= q <= p - lo
        cnt += pre(bisect.bisect_right(vals, p - lo)) - pre(bisect.bisect_left(vals, p - hi)); add(bisect.bisect_left(vals, p))
    return cnt
def continuous_multiple(a, k):                        # subarray of length >= 2 with sum a multiple of k: first index per remainder
    first = {0: -1}; pre = 0
    for i, x in enumerate(a):
        pre = (pre + x) % k
        if pre in first:
            if i - first[pre] >= 2: return True
        else: first[pre] = i
    return False
class MaxSubarraySeg:                                 # node = (total, best prefix, best suffix, best subarray); point updates
    def __init__(s, a):
        s.n = 1
        while s.n < len(a): s.n *= 2
        E = (0, -math.inf, -math.inf, -math.inf); s.t = [E] * (2 * s.n)
        for i, x in enumerate(a): s.t[s.n + i] = (x, x, x, x)
        for i in reversed(range(1, s.n)): s.t[i] = s.comb(s.t[2 * i], s.t[2 * i + 1])
    @staticmethod
    def comb(L, Rr):
        if L[3] == -math.inf: return Rr
        if Rr[3] == -math.inf: return L
        return (L[0] + Rr[0], max(L[1], L[0] + Rr[1]), max(Rr[2], Rr[0] + L[2]), max(L[3], Rr[3], L[2] + Rr[1]))
    def set(s, i, x):
        i += s.n; s.t[i] = (x, x, x, x)
        while i > 1: i //= 2; s.t[i] = s.comb(s.t[2 * i], s.t[2 * i + 1])
    def best(s): return s.t[1][3]
def components_after_deletions(n, edges, deletions):  # offline: add edges in reverse deletion order with union-find
    p = list(range(n))
    def find(x):
        while p[x] != x: p[x] = p[p[x]]; x = p[x]
        return x
    removed = set(deletions); comps = n; out = []
    for u, v in edges:
        if (u, v) not in removed:
            a, b = find(u), find(v)
            if a != b: p[a] = b; comps -= 1
    for e in reversed(deletions):
        out.append(comps); a, b = find(e[0]), find(e[1])
        if a != b: p[a] = b; comps -= 1
    return out[::-1]
def comps_ref(n, edges, deletions):
    alive = set(edges); out = []
    for e in deletions:
        alive.discard(e); p = list(range(n))
        def find(x):
            while p[x] != x: x = p[x]
            return x
        c = n
        for u, v in alive:
            a, b = find(u), find(v)
            if a != b: p[a] = b; c -= 1
        out.append(c)
    return out
def max_performance(speed, eff, k):                   # choose <= k: maximize (sum of speeds) * (min efficiency)
    best, h, s = 0, [], 0
    for e, sp in sorted(zip(eff, speed), reverse=True):   # current e is the minimum of everything chosen so far
        heapq.heappush(h, sp); s += sp
        if len(h) > k: s -= heapq.heappop(h)
        best = max(best, s * e)
    return best
def perf_ref(speed, eff, k):
    return max(sum(speed[i] for i in c) * min(eff[i] for i in c) for m in range(1, k + 1) for c in itertools.combinations(range(len(speed)), m))
def max_events(ev):                                   # each event [s, e] needs one day in its range; one event per day
    ev = sorted(ev); h, i, day, cnt = [], 0, 0, 0
    last = max((e for _, e in ev), default=0)
    for day in range(1, last + 1):
        while i < len(ev) and ev[i][0] == day: heapq.heappush(h, ev[i][1]); i += 1
        while h and h[0] < day: heapq.heappop(h)
        if h: heapq.heappop(h); cnt += 1              # attend the open event that ends soonest
    return cnt
def events_ref(ev):                                   # maximum bipartite matching events -> days
    match = {}
    def aug(i, seen):
        for d in range(ev[i][0], ev[i][1] + 1):
            if d not in seen:
                seen.add(d)
                if d not in match or aug(match[d], seen): match[d] = i; return True
        return False
    return sum(aug(i, set()) for i in range(len(ev)))

check("split array (min largest sum)", split_array, split_ref, lambda: (lambda a: (a, R.randint(1, len(a))))(ri(R.randint(1, 7), 1, 9)))
check("max minimum distance", max_min_distance, mmd_ref, lambda: (lambda p: (p, R.randint(2, len(p))))(R.sample(range(30), R.randint(2, 7))))
check("max-profit increasing subsequence", max_profit_lis, mpl_ref, lambda: (lambda n: (ri(n, 0, 6), ri(n, 1, 9)))(R.randint(1, 10)))
check("closest subset sum (meet in middle)", closest_subset_sum, closest_ref, lambda: (ri(R.randint(0, 10), -20, 20), R.randint(-30, 30)))
def gcase():
    n = R.randint(1, 12); adj = {u: [] for u in range(n)}
    for u in range(n):
        for v in range(u + 1, n):
            if R.random() < 0.25: adj[u].append(v); adj[v].append(u)
    return (adj, R.randrange(n), R.randrange(n))
check("bidirectional BFS", bidirectional_bfs, bfs_dist, gcase)
def cpcase():
    n = R.randint(1, 7); order = R.sample(range(n), n); pre = [(order[i], order[j]) for i in range(n) for j in range(i + 1, n) if R.random() < 0.3]
    return (n, ri(n, 1, 9), pre)
check("critical path (DAG)", critical_path, cp_ref, cpcase)
check("max frequency after k increments", max_freq_after_k, mf_ref, lambda: (ri(R.randint(1, 8), 1, 9), R.randint(0, 10)))
counts = Counter(reservoir(range(5), random.Random(s)) for s in range(50000))
from scipy.stats import chisquare
print(f"reservoir sampling over 5 items, 50,000 runs: counts {[counts[i] for i in range(5)]}, chi-square p = {chisquare([counts[i] for i in range(5)]).pvalue:.2f}")
check("count range sum (Fenwick)", count_range_sum, lambda a, lo, hi: sum(lo <= sum(a[i:j]) <= hi for i in range(len(a)) for j in range(i + 1, len(a) + 1)), lambda: (ri(R.randint(0, 10), -5, 5), *sorted((R.randint(-5, 5), R.randint(-5, 5)))))
check("continuous subarray multiple of k", continuous_multiple, lambda a, k: any(sum(a[i:j]) % k == 0 for i in range(len(a)) for j in range(i + 2, len(a) + 1)), lambda: (ri(R.randint(0, 8), 0, 9), R.randint(1, 7)))
for _ in range(300):
    a = ri(R.randint(1, 10), -5, 5); st = MaxSubarraySeg(a)
    for _ in range(15):
        i = R.randrange(len(a)); a[i] = R.randint(-5, 5); st.set(i, a[i])
        assert st.best() == max(sum(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1))
print(f"{'max subarray with updates (segment)':34s} ok (300 arrays, 15 updates each)")
def ccase():
    n = R.randint(1, 8); edges = list({(u, v) for u in range(n) for v in range(u + 1, n) if R.random() < 0.3}); dels = R.sample(edges, R.randint(0, len(edges)))
    return (n, edges, dels)
check("components after deletions (offline)", components_after_deletions, comps_ref, ccase)
check("max performance (sum x min)", max_performance, perf_ref, lambda: (lambda n: (ri(n, 1, 9), ri(n, 1, 9), R.randint(1, n)))(R.randint(1, 7)))
check("max events attended", max_events, events_ref, lambda: ([(s, s + R.randint(0, 3)) for s in ri(R.randint(0, 8), 1, 8)],))
streams = [sorted(ri(R.randint(0, 6), 0, 50)) for _ in range(20)]
assert list(heapq.merge(*streams)) == sorted(sum(streams, []))
print(f"{'k-way merge of 20 streams (heapq.merge)':34s} ok")
```

Every function matches brute force on random inputs: all splits, placements, subsets, and paths; recursive critical-path computation; exhaustive increments for maximum frequency; quadratic enumeration for range sums and divisible subarrays; recomputation after each update or deletion; all team choices; and bipartite matching for event attendance.

## Fundamentals and follow-up

### Proof drills

**Fundamentals.** If two array indices are required for an answer, can a one-element input ever succeed?

**Follow-up.** Use a hash set to decide if two distinct positions sum to target $T$. Give the invariant that prevents reusing the current position.

### Worked solutions

**Fundamentals.** It cannot contain two distinct positions. If distinctness is part of the contract, it should return the defined no-answer result.

**Follow-up.** Before processing a value $x$ at index $i$, the set contains exactly the values at indices smaller than $i$. Test whether $T-x$ is in that set, then insert $x$. A match uses an earlier position. For any valid pair the earlier value is present when the later one is processed, so every pair is discoverable.

## Further reading

Steven Skiena, *The Algorithm Design Manual* (3rd edition, 2020), part II (the "hitchhiker's guide" catalogue) is organized by problem recognition. Antti Laaksonen, *Competitive Programmer's Handbook* (2018, free online), is a compact source of the patterns with constraints-to-complexity guidance; Steven Halim and Felix Halim, *Competitive Programming 4* (2020), has an extensive problem classification. Gayle Laakmann McDowell, *Cracking the Coding Interview* (6th edition, 2015), and Adnan Aziz, Tsung-Hsien Lee and Amit Prakash, *Elements of Programming Interviews in Python* (2016), are the standard interview problem collections; the drills here can be extended with their problems using the same brute-force checking discipline. The problem names used in this chapter follow common usage on public practice sites; the statements and solutions are written for this book.

**Primary course material (Appendix G).** [G04: Competitive Programmer's Handbook](source:G04).
