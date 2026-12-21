# Algorithm analysis, recurrences, amortization, and proofs of correctness

Two functions both cut their input in half. One continues with one half. The other solves both halves and then combines the answers. Counting how many times the input can be halved tells you the depth of both computations, but it does not yet tell you their total work.

We will count what happens at each level, account for any output that has to be retained, and prove that the calculation actually returns the requested result. Small inputs help reveal where the work goes and give you a way to check the formula.

## The cost model

Complexity is defined relative to a **cost model**: an agreement about which operations cost one unit. The standard model for algorithm analysis is the **word RAM**: memory is an array of words of $w$ bits with $w\ge\log_2 n$ (so that an index or a pointer fits in a word), and arithmetic, comparisons, memory reads and writes on words cost one unit each. In this model, adding two integers is constant time, indexing an array is constant time, and comparing two strings of length $L$ costs $O(L)$, because a string is $L/w$ or $L$ words.

The model matters when it is violated. Python integers have arbitrary precision, so multiplying two $b$-bit integers is not one unit (Chapter 106). Comparing strings, hashing tuples and copying slices cost time proportional to their length. A hash-table operation is $O(1)$ **expected**, under the assumption that the hash function behaves like a random function on the keys used, not in the worst case. When an argument uses such an operation, state its cost explicitly: "each comparison of two strings costs $O(L)$, so sorting costs $O(nL\log n)$".

## Asymptotic notation

For functions $f,g$ from the positive integers to the non-negative reals:

$f(n)=O(g(n))$ means there are constants $c>0$ and $n_0$ such that $f(n)\le c\thinspace g(n)$ for all $n\ge n_0$: $f$ grows **at most** as fast as $g$, up to a constant factor.

$f(n)=\Omega(g(n))$ means there are $c>0$ and $n_0$ with $f(n)\ge c\thinspace g(n)$ for all $n\ge n_0$: **at least** as fast.

$f(n)=\Theta(g(n))$ means both: the **same** growth rate up to constant factors.

$f(n)=o(g(n))$ means $f(n)/g(n)\to0$: strictly slower; $\omega$ is the reverse.

These describe functions, not algorithms or cases. "Merge sort is $O(n\log n)$" means its worst-case running time, as a function of $n$, is bounded above by a constant times $n\log n$. "Quicksort is $O(n^2)$ in the worst case and $O(n\log n)$ in expectation" makes two statements about two functions. A frequent confusion is to equate $O$ with the worst case and $\Omega$ with the best case; any case (worst, best, average, expected) can be bounded above, below or tightly.

**Constants and lower-order terms are dropped** because they depend on the machine and the implementation, while the growth rate determines behaviour at scale: $3n^2+100n\log n+7=\Theta(n^2)$. But constants matter in practice when comparing algorithms with the same growth rate, and lower-order terms matter at small $n$ (an $O(n^2)$ insertion sort beats an $O(n\log n)$ merge sort for $n$ below a few dozen, which is why library sorts switch to insertion sort for small runs).

**Several parameters.** When the input has several sizes (a graph with $V$ vertices and $E$ edges, a grid of $m\times n$, $n$ strings of length up to $L$, $q$ queries), keep them separate: breadth-first search is $O(V+E)$, not $O(n)$; looping over two independent lists is $O(n+m)$, not $O(n)$. Saying "$`O(n)`$" where $n$ is ambiguous is a common interview error.

**Output size.** Some problems require output of a given size: generating all subsets produces $2^n$ subsets of average size $n/2$, so any algorithm takes $\Omega(n2^n)$ time to write them. **Output-sensitive** bounds state the cost in terms of the output size $k$: "reporting all intersections takes $O((n+k)\log n)$".

The common growth rates, in increasing order, with a typical source:

| Growth | Typical source |
|---|---|
| $1$ | arithmetic, hash-table operations (expected), indexing |
| $\log n$ | binary search, balanced-tree operations, heap operations |
| $\sqrt n$ | trial division up to the square root, square-root decomposition |
| $n$ | a single scan, two pointers, BFS/DFS (as $V+E$) |
| $n\log n$ | sorting, divide and conquer with linear merging, $n$ heap operations |
| $n^2$ | all pairs, two-sequence dynamic programming |
| $n^3$ | Floyd–Warshall, matrix multiplication (naive), interval DP |
| $2^n$ | all subsets, bitmask DP over subsets ($2^n n$ or $2^n n^2$) |
| $n!$ | all permutations |

Logarithms differ by constant factors between bases ($\log_2 n=\log_{10}n/\log_{10}2$), so the base is omitted inside $O$.

## Counting the work of loops

The work of a program is the sum, over all executions of each statement, of its cost. For simple nested loops, write the sum and evaluate it:

```math
\sum_{i=0}^{n-1}\sum_{j=i+1}^{n-1}1=\sum_{i=0}^{n-1}(n-1-i)=\frac{n(n-1)}{2}=\Theta(n^2).
```

**Nested loops do not always multiply.** The most important counting argument in interview algorithms is that a variable which only moves forward bounds the total work of an inner loop. In a sliding window,

```python
# fragment
left = 0
for right in range(n):
    ...                       # extend the window
    while window_invalid():
        ...                   # shrink
        left += 1
```

the inner `while` may run many times for one value of `right`, but `left` only increases and never exceeds `n`, so the total number of inner iterations over the whole run is at most $n$. The total work is $O(n)$ for the outer loop plus $O(n)$ for all inner iterations together: $O(n)$. The same argument proves that the monotonic stack is linear (each index is pushed once and popped at most once), that two pointers moving towards each other are linear, and that the "merge" step of merge sort is linear. When asked "why is this linear despite the nested loop?", name the monotone quantity and its bound.

**Logarithmic loops.** A loop that halves (or multiplies by a constant) its control variable runs $O(\log n)$ times: `while n > 0: n //= 2` runs $\lfloor\log_2 n\rfloor+1$ times. A loop `for i in range(1, n+1): for j in range(i, n+1, i)` runs $\sum_{i=1}^{n}n/i\approx n\ln n$ times, the harmonic sum; this is the cost of the sieve of Eratosthenes-like loops over multiples (the sieve itself is $O(n\log\log n)$ because only primes start inner loops, Chapter 109).

**Useful sums.** $\sum_{i=1}^n i=\frac{n(n+1)}2$; $\sum_{i=1}^n i^2=\frac{n(n+1)(2n+1)}6$; $\sum_{i=0}^{k}r^i=\frac{r^{k+1}-1}{r-1}$, which for $r>1$ is dominated by its largest term and for $r<1$ is bounded by $\frac1{1-r}$; $\sum_{i=1}^n\frac1i=\ln n+O(1)$; $\sum_{i=1}^n\log i=\log n!=n\log n-n\log e+O(\log n)=\Theta(n\log n)$ (Stirling's approximation). A geometric series is the reason that repeatedly halving work costs about twice the first step, and that doubling arrays cost linear total copying.

## Recurrences

The running time of a recursive algorithm satisfies a **recurrence**: merge sort splits the input in two halves, sorts each recursively and merges in linear time, so $T(n)=2T(n/2)+\Theta(n)$ with $T(1)=\Theta(1)$. Three methods solve recurrences.

**The recursion tree.** Draw the tree of calls with the non-recursive work at each node and sum level by level. For merge sort, level $i$ has $2^i$ calls on inputs of size $n/2^i$, each doing $cn/2^i$ work: $cn$ per level, over $\log_2 n+1$ levels, so $T(n)=\Theta(n\log n)$. For $T(n)=3T(n/2)+n$ (Karatsuba-style multiplication with three half-size products), level $i$ does $(3/2)^i n$ work; the levels grow geometrically, so the last level dominates: there are $3^{\log_2 n}=n^{\log_2 3}\approx n^{1.585}$ leaves, and $T(n)=\Theta(n^{\log_2 3})$. For $T(n)=T(n/2)+n$ (quickselect with a perfect pivot), levels shrink geometrically, the root dominates, and $T(n)=\Theta(n)$.

**The master theorem.** For $T(n)=aT(n/b)+f(n)$ with $a\ge1$, $b>1$, compare $f(n)$ with $n^{\log_b a}$, the number of leaves of the recursion tree:

1. If $f(n)=O(n^{\log_b a-\epsilon})$ for some $\epsilon>0$ (the work grows towards the leaves), then $T(n)=\Theta(n^{\log_b a})$.
2. If $f(n)=\Theta(n^{\log_b a}\log^k n)$ for some $k\ge0$ (balanced), then $T(n)=\Theta(n^{\log_b a}\log^{k+1}n)$.
3. If $f(n)=\Omega(n^{\log_b a+\epsilon})$ and the regularity condition $af(n/b)\le cf(n)$ holds for some $c<1$ (the work shrinks towards the leaves), then $T(n)=\Theta(f(n))$.

Examples: binary search $T(n)=T(n/2)+1$: $a=1,b=2$, $n^{\log_2 1}=1=f(n)$, case 2 with $k=0$: $\Theta(\log n)$. Merge sort: case 2: $\Theta(n\log n)$. Strassen's matrix multiplication $T(n)=7T(n/2)+\Theta(n^2)$: case 1: $\Theta(n^{\log_2 7})\approx n^{2.81}$. Building a balanced tree from a sorted array $T(n)=2T(n/2)+1$: case 1: $\Theta(n)$. Quickselect with a perfect pivot $T(n)=T(n/2)+n$: case 3: $\Theta(n)$.

The theorem does not apply to recurrences that subtract rather than divide ($T(n)=T(n-1)+n$, which sums to $\Theta(n^2)$; $T(n)=2T(n-1)+1$, which is $\Theta(2^n)$, the Tower of Hanoi), or to uneven splits like $T(n)=T(n/3)+T(2n/3)+n$, which the recursion tree solves: every level does at most $n$ work, the depth is $\log_{3/2}n$, so $T(n)=O(n\log n)$ (and $\Omega(n\log n)$ by counting the full levels). The Akra–Bazzi theorem generalizes the master theorem to such splits.

**Substitution (induction).** Guess the form and prove it by induction. To show $T(n)=2T(\lfloor n/2\rfloor)+n\le cn\log_2 n$ for $n\ge2$: assume it for smaller arguments; then $T(n)\le2c\lfloor n/2\rfloor\log_2\lfloor n/2\rfloor+n\le cn(\log_2 n-1)+n=cn\log_2 n-(c-1)n\le cn\log_2 n$ for $c\ge1$, with base cases covered by choosing $c$ large enough. Substitution is the rigorous method; the tree is the method for guessing.

**Recursion with memoization.** A memoized recursion's time is (number of distinct states) times (work per state excluding recursive calls), because each state is computed once. Fibonacci with memoization: $n$ states, $O(1)$ each: $O(n)$; without memoization $T(n)=T(n-1)+T(n-2)+1=\Theta(\varphi^n)$ with $\varphi\approx1.618$. This is the bridge to dynamic programming (Chapter 119).

### Separate the work at each level from the number of levels

A function splits a list of $n$ items in half, recursively processes both halves, then scans the $n$ items once to combine the results. Assume $n=2^h$ and the work of a one-item call is 1. We can describe the total work by $T(1)=1$ and $T(n)=2T(n/2)+n$ for $n>1$. The first term counts the child calls. The second counts just the current call's scan.

At the root, the scan costs $n$. On the next level, two scans cost $n/2$ each, again $n$ in total. At level $d$, there are $2^d$ scans of size $n/2^d$. Their product is still $n$. These scan levels run from $d=0$ through $d=h-1$, giving $nh$ work. The last level contains $n$ one-item calls, contributing another $n$. Therefore $T(n)=n\log_2 n+n$. For eight items the three scan levels cost 8 each, and the leaves cost 8 more, for a total of 32.

If the combining work were a single operation per call, the total work would be $1+2+4+\cdots+n=2n-1$. The recursion depth would still be $\log_2 n$. For the space calculation, distinguish the active call stack from any arrays the code allocates. The stack of one depth-first traversal holds $h+1$ frames, but combining by copying data may require additional storage.

```python
def combine_work(size):
    if size == 1:
        return 1
    return 2 * combine_work(size // 2) + size

for exponent in range(7):
    n_items = 2 ** exponent
    assert combine_work(n_items) == n_items * (exponent + 1)
```

### Count the space used by the output

Returning all subsets of $n$ distinct items as copied lists requires storing $2^n$ lists and $n2^{n-1}$ element references. Each item appears in exactly half of the subsets, since toggling that item's membership pairs every subset containing it with one that does not. This makes the total size $O(n2^n)$ even if a generator can describe each next subset by changing a single bit.

## Amortized analysis

**Amortized cost** bounds the total cost of a sequence of operations, divided by the number of operations, in the worst case over sequences. It is not an average over random inputs: no probability is involved; even an adversarial sequence costs at most the amortized bound per operation on average. Individual operations may be expensive. Three methods prove amortized bounds.

**Aggregate method.** Bound the total cost of any sequence of $m$ operations directly. Dynamic array appends with doubling: the resizes copy $1+2+4+\dots<2m$ elements in total, so $m$ appends cost $O(m)$, $O(1)$ amortized each.

**Accounting method.** Charge each operation an amortized cost, possibly more than its actual cost; store the surplus as credit on parts of the data structure; pay for expensive operations from credit; show credit never goes negative. For the dynamic array, charge 3 units per append: 1 pays for writing the element, 2 are stored on it. When the array of capacity $k$ is full and doubles, the $k/2$ elements added since the last resize carry $k$ credits, which pay for copying all $k$ elements.

**Potential method.** Define a potential function $\Phi$ on the data structure's state, with $\Phi\ge\Phi_0$ (usually $\Phi_0=0$ and $\Phi\ge0$). The amortized cost of an operation is its actual cost plus the change in potential, $\hat c_i=c_i+\Phi_i-\Phi_{i-1}$. Summing, $\sum\hat c_i=\sum c_i+\Phi_m-\Phi_0\ge\sum c_i$, so amortized costs bound actual costs. A good potential is large when an expensive operation is imminent and drops when it happens.

*The binary counter.* Incrementing a binary counter flips trailing ones to zero and one zero to one; one increment can flip $\log n$ bits, but $n$ increments flip fewer than $2n$ bits. Potential: the number of ones. An increment that flips $t$ ones to zero and one zero to one has actual cost $t+1$ and potential change $1-t$, so amortized cost 2.

*A queue from two stacks.* Push onto an input stack; to pop, if the output stack is empty, move all elements from input to output (reversing their order), then pop the output. A single pop can cost $O(n)$, but each element is moved at most once from input to output, so $m$ operations cost $O(m)$. Potential: twice the size of the input stack; a push has amortized cost 3, a transfer of $k$ elements costs $k$ and releases $2k$ potential... more precisely, a pop that transfers $k$ elements has actual cost $k+1$ (moves plus the pop) and potential change $-2k$, amortized $1-k\le1$.

*The monotonic stack* (Chapter 112): potential equal to the stack size; each push costs 1 and raises the potential by 1; a run of $p$ pops costs $p$ and lowers it by $p$; every operation has amortized cost $O(1)$.

Amortized bounds are appropriate when the total time matters (batch processing, an algorithm composed of many operations); they are not appropriate when each operation has a latency requirement (a real-time system cannot tolerate an occasional $O(n)$ resize, which is why some structures use incremental resizing or de-amortized designs).

## Expected running time of randomized algorithms

A **randomized algorithm** uses random choices; its running time on a fixed input is a random variable, and the **expected running time** is its expectation for the worst input. This differs from **average-case** analysis, which averages a deterministic algorithm's time over a distribution of inputs: randomized quicksort is $O(n\log n)$ in expectation on every input, including sorted ones, while deterministic quicksort with a first-element pivot is $O(n\log n)$ on average over random permutations but $\Theta(n^2)$ on sorted input.

**Linearity of expectation** is the main tool: the expectation of a sum is the sum of expectations, regardless of dependence. Express the cost as a sum of **indicator variables** (1 if an event happens, 0 otherwise) and add their probabilities.

*Randomized quicksort's comparisons.* Let the sorted elements be $z_1< \dots< z_n$. Elements $z_i$ and $z_j$ ($i< j$) are compared if and only if the first pivot chosen among $z_i,\dots,z_j$ is $z_i$ or $z_j$ (if a pivot strictly between them is chosen first, they go to different sides and are never compared). With uniform pivots, this has probability $\frac2{j-i+1}$. Hence the expected number of comparisons is

```math
\sum_{i< j}\frac{2}{j-i+1}=\sum_{i=1}^{n-1}\sum_{d=1}^{n-i}\frac{2}{d+1}\le2n\sum_{d=2}^{n}\frac1d<2n\ln n,
```

so randomized quicksort performs about $2n\ln n\approx1.39n\log_2 n$ comparisons in expectation, on every input.

*Quickselect* finds the $k$-th smallest by partitioning around a random pivot and recursing into one side. A pivot in the middle half (ranks between $n/4$ and $3n/4$) occurs with probability $1/2$ and leaves at most $3n/4$ elements; so after an expected two partitions the size drops by a factor $3/4$, and the expected total work is at most $2n\sum_i(3/4)^i=8n$ comparisons; a sharper analysis gives at most about $3.4n$ for the median and $2n$ for the extremes. The laboratory measures it.

**Tail bounds.** Expectation alone does not say how often the time is much larger. Markov's inequality gives $P(X\ge a\thinspace E[X])\le1/a$ for non-negative $X$; for randomized quicksort, concentration results show that the running time exceeds $c\thinspace n\log n$ only with probability polynomially small in $n$. In interviews it is enough to say that bad pivots must be chosen repeatedly for the quadratic case, which is exponentially unlikely.

**Las Vegas and Monte Carlo.** A Las Vegas algorithm is always correct with random running time (randomized quicksort); a Monte Carlo algorithm has bounded running time and may be wrong with small probability (Miller–Rabin primality testing, Bloom filters, Chapter 127). Repetition reduces a Monte Carlo algorithm's error probability exponentially.

## Lower bounds

An upper bound shows that a problem can be solved within some time; a **lower bound** shows that no algorithm (in a model) can do better. Lower bounds tell you when to stop optimizing and are favourite follow-up questions.

**Trivial bounds.** Any algorithm must read its input and write its output: $\Omega(n)$ to find the maximum of $n$ unsorted numbers (an unread element could be the maximum), $\Omega(n+k)$ to report $k$ results.

**The comparison-sorting bound.** A comparison sort can be modelled as a binary decision tree: each internal node compares two elements, each leaf is an output permutation. To sort all inputs of $n$ distinct elements correctly, the tree must have at least $n!$ leaves (one for each order), so its height is at least $\log_2 n!=\Theta(n\log n)$ by Stirling's approximation. Therefore every comparison sort makes $\Omega(n\log n)$ comparisons in the worst case (and in the average case, by a similar argument on average leaf depth). The bound does not apply to algorithms that use the values themselves: counting sort and radix sort run in $O(n+k)$ or $O(d(n+b))$ for integer keys (Chapter 113).

**Element distinctness** ("are all elements distinct?") has an $\Omega(n\log n)$ lower bound in the algebraic decision-tree model, so sorting is optimal for it among comparison-based methods; hashing escapes the model and gives $O(n)$ expected.

**Adversary arguments.** Imagine an adversary that answers the algorithm's queries so as to keep the answer undetermined as long as possible. Finding both the minimum and the maximum of $n$ elements needs $\lceil3n/2\rceil-2$ comparisons, proved by an adversary that tracks which elements could still be the minimum or maximum; the matching algorithm compares elements in pairs and compares the smaller with the current minimum and the larger with the current maximum.

**Reductions.** If problem A can be solved using an algorithm for problem B with little extra work, then a lower bound for A implies one for B. Since sorting reduces to computing a convex hull (place numbers on a parabola; the hull's order is the sorted order), the convex hull has an $\Omega(n\log n)$ lower bound in comparison-based models (Chapter 126). Chapter 127 extends reductions to NP-hardness.

## Space analysis

Space complexity counts the **peak** memory alive at once, not the total ever allocated. Conventions should be stated: **auxiliary space** excludes the input (and usually the output); some authors include the input. Recursion consumes stack space proportional to the maximum depth: a depth-first traversal of a balanced tree uses $O(\log n)$ stack, of a path-shaped tree $O(n)$; merge sort uses $O(n)$ for merging plus $O(\log n)$ stack; quicksort uses $O(\log n)$ stack in expectation (and $O(\log n)$ worst case if it recurses on the smaller side first and loops on the larger). Python's slicing creates copies whose space counts while they are alive. Memoization tables count. Output is usually reported separately: generating all subsets needs $\Theta(n2^n)$ output space but only $O(n)$ auxiliary space for the recursion.

## Proving correctness

A correctness proof shows that for every valid input the algorithm terminates and returns the specified output. Testing cannot do this, since it checks finitely many inputs; a proof covers all of them (and the random-testing harness of Chapter 105 is the complement: cheap evidence that the proof's assumptions match the code).

### Loop invariants

A **loop invariant** is a statement about the program's variables that is true before each iteration of a loop. Proving it has three parts, analogous to induction:

**Initialization**: it is true before the first iteration. **Maintenance**: if it is true before an iteration, it remains true before the next. **Termination**: when the loop ends, the invariant together with the exit condition implies the desired result. A separate **termination argument** shows that the loop ends, usually by a **variant**: a non-negative integer quantity that strictly decreases each iteration.

*Example: binary search for the first index with `a[i] >= x` in a sorted array (the `lower_bound` template of Chapter 106).* Invariant: every index below `lo` has `a[i] < x`, and every index at or above `hi` (within the array) has `a[i] >= x`; equivalently, the answer lies in $[\text{lo},\text{hi}]$. Initialization: `lo = 0`, `hi = n`; there are no indices below 0, and the answer is in $[0,n]$ by definition (with $n$ meaning "none"). Maintenance: with `mid` in $[\text{lo},\text{hi})$, if `a[mid] < x` then by sortedness all indices up to `mid` have values below `x`, so setting `lo = mid + 1` preserves the invariant; otherwise `a[mid] >= x` and all indices from `mid` up have values at least `x`, so `hi = mid` preserves it. Termination: the variant `hi - lo` strictly decreases (because `lo <= mid < hi`), so the loop ends with `lo == hi`, which by the invariant is the first index with `a[i] >= x`. The proof explains every detail of the code: why `mid + 1` but `hi = mid`, why `lo < hi`, why `hi` starts at `n` and not `n - 1`.

*Example: Kadane's algorithm* for the maximum subarray sum. Invariant after processing index $i$: `current` is the maximum sum of a non-empty subarray ending exactly at $i$, and `best` is the maximum over all non-empty subarrays ending at or before $i$. Maintenance: a subarray ending at $i$ either consists of $a_i$ alone or extends a subarray ending at $i-1$, whose best sum is the previous `current`; so the new `current` is $\max(a_i,\ \text{current}+a_i)$, and `best` takes the maximum with it. Termination: after the last index, `best` is the answer.

### Induction on recursive structure

Recursive algorithms are proved by (strong) induction on the input size or on the structure: assume the recursive calls are correct on their smaller inputs (the inductive hypothesis), and show that the combination step produces a correct result. Base cases must be correct and must be reached (the recursion's arguments decrease in a well-founded order). For merge sort: the base case of size at most 1 is sorted; by hypothesis both recursive calls return sorted halves containing the same elements as the input halves; merging two sorted lists produces a sorted list of their union (by the merge loop's invariant: the output is the sorted list of the smallest elements removed so far, and the next output element is the smaller of the two heads). For tree algorithms (Chapter 114), induction is on subtrees: assume the function is correct for the children and show it for the node.

### Exchange arguments for greedy algorithms

A greedy algorithm makes a locally best choice and never reconsiders it. To prove it optimal, show that some optimal solution makes the same first choice: take any optimal solution, and if it differs from the greedy choice, **exchange** part of it for the greedy choice without making it worse. Then induct on the remaining subproblem. For interval scheduling (choose the maximum number of non-overlapping intervals), the greedy rule picks the interval that ends first; in any optimal solution, replacing its first interval by the greedy one keeps the solution feasible (the greedy interval ends no later, so it cannot conflict with the rest) and of equal size. Chapter 121 develops exchange arguments and their failure modes (why "shortest interval first" is wrong, with a counterexample).

### Counterexamples

To show a proposed algorithm wrong, one counterexample suffices, and the smallest one is the most convincing. Interviewers frequently propose plausible but wrong greedy rules; finding a counterexample quickly (two or three elements, chosen to make the local choice bad) is a valuable skill. The random-testing harness of Chapter 105 automates the search: run the proposed algorithm against a brute force on small random inputs and shrink any disagreement.

## A template for presenting an argument

In an interview, a complete complexity argument fits in four sentences: define the size parameters; say how many times each element or state is processed (with the monotone quantity or the count of states); state the cost of each processing step including hidden costs (hashing, slicing, heap operations); add the phases and simplify. A correctness argument fits in three: state the invariant; say why each iteration (or the combination step) preserves it; say what it implies at the end. For example, for the prefix-sum counter of Chapter 105: "The input has $n$ elements; each is processed once with one dictionary lookup and one update, each $O(1)$ expected; so $O(n)$ expected time and $O(n)$ space for the dictionary. Invariant: before processing element $j$, the dictionary counts the prefix sums $P_0,\dots,P_{j-1}$, including the empty prefix; the number of subarrays ending at $j$ with sum $k$ equals the count of $P_{j+1}-k$ among them, which is what we add; so after the loop the total counts all subarrays."

## Proofs behind the tools

The sections above state the tools and use them. An interviewer at a theory-heavy firm will ask where they come from: why the master theorem has three cases, why a table that shrinks when half empty is a bad idea, why finding the second largest element needs more than $n-1$ comparisons, or why a loop with no integer counter terminates. This section proves the tools, and a laboratory checks each result numerically.

### The master theorem, proved

Let $T(n)=aT(n/b)+f(n)$ with $a\ge1$, $b>1$, $T(1)=\Theta(1)$, and assume first that $n$ is a power of $b$, $n=b^k$. Unrolling the recursion gives a tree in which level $j$ (for $j=0,\dots,k-1$) has $a^j$ nodes, each on an input of size $n/b^j$ and each doing $f(n/b^j)$ non-recursive work, and level $k$ has $a^k=a^{\log_bn}=n^{\log_ba}$ leaves. Writing $c=\log_ba$,

```math
T(n)=\Theta(n^c)+\sum_{j=0}^{k-1}a^jf(n/b^j).
```

The three cases are three behaviours of this sum.

*Case 1:* $f(n)=O(n^{c-\varepsilon})$ for some $\varepsilon>0$. Then the $j$-th term is at most a constant times $a^j(n/b^j)^{c-\varepsilon}=n^{c-\varepsilon}(ab^{-c}b^{\varepsilon})^j=n^{c-\varepsilon}b^{\varepsilon j}$, because $ab^{-c}=1$. The sum is an increasing geometric series dominated by its last term: $n^{c-\varepsilon}\sum_{j< k}b^{\varepsilon j}< n^{c-\varepsilon}b^{\varepsilon k}/(b^\varepsilon-1)=O(n^c)$. The leaves dominate and $T(n)=\Theta(n^c)$.

*Case 2:* $f(n)=\Theta(n^c\log^pn)$ with $p\ge0$. The $j$-th term is $\Theta\big(a^j(n/b^j)^c\log^p(n/b^j)\big)=\Theta\big(n^c(\log_bn-j)^p\big)$ (constants absorb the base of the logarithm), so every level does about the same work, and $\sum_{j< k}(k-j)^p=\sum_{i=1}^{k}i^p=\Theta(k^{p+1})$. Hence $T(n)=\Theta(n^c\log^{p+1}n)$; more precisely the sum is about $k^{p+1}/(p+1)$, which is why the laboratory finds $T(n)\approx\frac12n\log_2^2n$ for $f(n)=n\log_2n$.

*Case 3:* $f(n)=\Omega(n^{c+\varepsilon})$ and the **regularity condition** $af(n/b)\le qf(n)$ holds for some $q<1$ and all large $n$. Applying regularity $j$ times gives $a^jf(n/b^j)\le q^jf(n)$, a decreasing geometric series, so the sum lies between $f(n)$ (its first term) and $f(n)/(1-q)$, and the root dominates: $T(n)=\Theta(f(n))$. The growth condition alone is not enough; regularity is what makes the levels shrink geometrically. For polynomial $f(n)=n^{c+\varepsilon}$ it holds automatically with $q=b^{-\varepsilon}$; it can fail for functions that oscillate, which is why the theorem states it.

*Floors and ceilings.* When $n$ is not a power of $b$ and the recursion uses $\lceil n/b\rceil$, the argument at depth $j$ is at most $n/b^j+b/(b-1)$, an additive constant more than in the exact case; for $f$ that grows polynomially this changes each level's work by a constant factor and does not affect the $\Theta$ bound (CLRS, 3rd edition, Section 4.6.2, gives the details).

*Uneven splits: the Akra–Bazzi theorem.* For $T(x)=\sum_{i=1}^{m}a_iT(b_ix)+g(x)$ with constants $a_i>0$, $0< b_i<1$ and $g$ of polynomial growth, let $p$ be the unique real number with $\sum_ia_ib_i^p=1$. Then

```math
T(x)=\Theta\Big(x^p\Big(1+\int_1^x\frac{g(u)}{u^{p+1}}\thinspace du\Big)\Big)
```

(Akra and Bazzi, 1998; the theorem tolerates floors and ceilings). For $T(n)=T(n/3)+T(2n/3)+n$, $p=1$ (because $\frac13+\frac23=1$) and the integral is $\int_1^nu^{-1}du=\ln n$, so $T(n)=\Theta(n\log n)$; the recursion-tree argument of the earlier section gives the same answer and the constant: every level does $n$ work until the shallow branches end, and the depth is governed by the entropy $H=\frac13\log_23+\frac23\log_2\frac32\approx0.918$ bits, so $T(n)\approx n\log_2n/H\approx1.09\thinspace n\log_2n$. For the median-of-medians recurrence $T(n)=T(n/5)+T(7n/10)+n$, $\frac15+\frac7{10}<1$ forces $p<1$ (about 0.84), the integral is $\Theta(n^{1-p})$, and $T(n)=\Theta(n)$, with constant $1/(1-\frac15-\frac7{10})=10$, the sum of the geometric series of level costs.

*The substitution method's classic trap.* For $T(n)=2T(n/2)+1$, the guess $T(n)\le cn$ fails: the inductive step gives $2c(n/2)+1=cn+1$, which is not at most $cn$. The guess is right but too weak to carry the induction; strengthening it to $T(n)\le cn-d$ gives $2(cn/2-d)+1=cn-2d+1\le cn-d$ for $d\ge1$. Subtracting a lower-order term is the standard repair, and interviewers who ask for a substitution proof often choose a recurrence where it is needed.

```python
import math
from functools import lru_cache

def t108_solve(a, b, f, n):
    """Exact T(n) = a T(n/b) + f(n) for n a power of b, with T(1) = 1."""
    total, size, nodes = 0, n, 1
    while size > 1:
        total += nodes * f(size)
        nodes, size = nodes * a, size // b
    return total + nodes

t108_cases = [
    ('T = 8T(n/2) + n^2  (case 1)', 8, 2, lambda n: n * n, lambda n: n ** 3),
    ('T = 2T(n/2) + n    (case 2)', 2, 2, lambda n: n, lambda n: n * math.log2(n)),
    ('T = 2T(n/2) + n log n (case 2, k=1)', 2, 2, lambda n: n * math.log2(n), lambda n: n * math.log2(n) ** 2),
    ('T = 2T(n/2) + n^2  (case 3)', 2, 2, lambda n: n * n, lambda n: n * n),
    ('T = 3T(n/2) + n    (Karatsuba)', 3, 2, lambda n: n, lambda n: n ** math.log2(3)),
]
for t108_name, a, b, f, g in t108_cases:
    ratios = [t108_solve(a, b, f, b ** k) / g(b ** k) for k in (10, 15, 20)]
    print(f'{t108_name:38s} T(n)/prediction at n=2^10, 2^15, 2^20:', [round(r, 3) for r in ratios])

def t108_akra_bazzi_p(weights_and_fractions):
    lo, hi = -5.0, 5.0                       # sum a_i b_i^p is decreasing in p
    for _ in range(200):
        mid = (lo + hi) / 2
        if sum(a * b ** mid for a, b in weights_and_fractions) > 1:
            lo = mid
        else:
            hi = mid
    return lo

@lru_cache(maxsize=None)
def t108_uneven(n):                          # T(n) = T(n/3) + T(2n/3) + n
    return 1 if n <= 2 else t108_uneven(n // 3) + t108_uneven(n - n // 3) + n

@lru_cache(maxsize=None)
def t108_mom(n):                             # T(n) = T(n/5) + T(7n/10) + n
    return 1 if n <= 4 else t108_mom(n // 5) + t108_mom(7 * n // 10) + n

print('Akra-Bazzi p for (1/3, 2/3):', round(t108_akra_bazzi_p([(1, 1 / 3), (1, 2 / 3)]), 4),
      '| for (1/5, 7/10):', round(t108_akra_bazzi_p([(1, 1 / 5), (1, 7 / 10)]), 4))
print('T(n)/(n log2 n) for the 1/3-2/3 split:',
      [round(t108_uneven(n) / (n * math.log2(n)), 3) for n in (10 ** 3, 10 ** 5, 10 ** 7)])
print('T(n)/n for median of medians:', [round(t108_mom(n) / n, 3) for n in (10 ** 3, 10 ** 5, 10 ** 7)])
```

The exact solutions approach the predictions with the constants the proofs give: a factor 2 in cases 1 and 3 (the geometric series $\sum_j2^{-j}$), $1+1/\log_2n$ in the balanced case, $\frac12$ for $f(n)=n\log n$ (the factor $`1/(p+1)`$), 3 for Karatsuba ($1/(1-\frac23)$ from the ratio $\frac32$ of consecutive levels, seen from the leaves). The Akra–Bazzi exponent for $(\frac15,\frac7{10})$ is 0.8398, the uneven split approaches $1.09\thinspace n\log_2n$, and the median-of-medians ratio $T(n)/n$ climbs slowly towards 10 (6.0, 8.1 and 9.1 at $n=10^3,10^5,10^7$), because the geometric series converges at rate $0.9$ per level.

### Amortised analysis of a table that grows and shrinks

A dynamic array that only grows has constant amortised cost per append (Chapter 106). Supporting deletion raises the question of when to shrink. The natural rule, halving the capacity when the table becomes half full, is wrong: with $n=2^k$ elements in a full table, the sequence insert, delete, delete, insert, insert, delete, delete, ... forces a doubling (copying $n$ elements) and a halving (copying about $n$ elements) every few operations, so $m$ operations cost $\Theta(mn)$. The fix is hysteresis: double when full, halve when the load factor $\alpha=\text{num}/\text{size}$ drops below one quarter. After a resize the table is half full, so at least $\text{size}/4$ operations must happen before the next one, and those operations pay for it.

The potential method makes this precise (CLRS, Section 16.4 in the fourth edition). Define

```math
\Phi=\begin{cases}2\cdot\text{num}-\text{size}&\text{if }\alpha\ge\frac12,\\\frac12\text{size}-\text{num}&\text{if }\alpha< \frac12.\end{cases}
```

$\Phi$ is zero when the table is half full (as it is just after any resize) and grows as the load moves away from one half in either direction: it reaches num when the table is full and about num when it is a quarter full, exactly the cost of the resize that is about to happen. Checking the cases, each with actual cost $c$ (one unit per element written or moved) and amortised cost $\hat c=c+\Delta\Phi$: an insertion without resize at $\alpha\ge\frac12$ has $\hat c=1+2=3$; an insertion that doubles a full table of num elements costs $\text{num}+1$ and changes $\Phi$ from num to 2, so $\hat c=3$; an insertion at $\alpha< \frac12$ has $\hat c=1-1=0$; a deletion at $\alpha< \frac12$ without resize has $\hat c=1+1=2$; a deletion that halves the table when num falls to $\frac14\text{size}-1$ costs $\text{num}+1$ and changes $\Phi$ from about num to about 0, so $\hat c$ is at most a constant; a deletion at $\alpha\ge\frac12$ has $\hat c=1-2<0$. Every operation has $O(1)$ amortised cost, and since $\Phi\ge0$ and starts at 0, the total actual cost of any sequence is at most the sum of amortised costs.

```python
def t108_table_moves(ops, shrink_below):
    """Element moves of a table that doubles when full and halves when the load drops below shrink_below."""
    size, num, moves = 1, 0, 0
    for op in ops:
        if op == 'insert':
            if num == size:
                moves += num
                size *= 2
            num += 1
        else:
            num -= 1
            if size > 1 and num < shrink_below * size:
                moves += num
                size //= 2
    return moves

t108_n = 1 << 12
t108_ops = ['insert'] * (t108_n + 1) + ['delete', 'delete', 'insert', 'insert'] * 2000
for t108_rule in (0.5, 0.25):
    t108_moves = t108_table_moves(t108_ops, t108_rule)
    print(f'halve below {t108_rule}: {t108_moves:,} moves for {len(t108_ops):,} operations '
          f'({t108_moves / len(t108_ops):.1f} per operation)')
```

On a table of 4,097 elements, 8,000 boundary operations cost 16.4 million moves under the half-full rule, about 1,355 per operation, and 8,191 moves in total under the quarter rule, fewer than one per operation including the initial growth. The second figure is the guarantee the potential function proves; the first is the thrashing that it rules out.

### Lower bounds, proved

**Average-case comparison sorting.** The worst-case bound says that some input forces $\lceil\log_2n!\rceil$ comparisons. The stronger statement is that the *average* over all $n!$ input orders is also at least $\log_2n!$. A comparison sort is a binary decision tree with $L\ge n!$ reachable leaves, and the average number of comparisons on uniformly random input is the average leaf depth, $\bar d=\frac1L\sum_\ell d_\ell$. The leaf depths of any binary tree satisfy **Kraft's inequality** $\sum_\ell2^{-d_\ell}\le1$ (a leaf at depth $d$ accounts for a fraction $2^{-d}$ of the root's paths, and these fractions are disjoint). The function $x\mapsto2^{-x}$ is convex, so by Jensen's inequality $2^{-\bar d}\le\frac1L\sum_\ell2^{-d_\ell}\le\frac1L$, that is, $\bar d\ge\log_2L\ge\log_2n!$. Applied to a randomised algorithm through Yao's principle (below), the same argument shows that randomisation does not help comparison sorting.

**The maximum needs $n-1$ comparisons.** Every element other than the maximum must lose at least one comparison, or an adversary could make it the maximum without contradicting any answer; each comparison produces exactly one loser; so at least $n-1$ comparisons are needed. The bound is a counting argument on "losses", and its shape recurs below.

**The second largest needs $n+\lceil\log_2n\rceil-2$ comparisons.** The tournament algorithm achieves this: a knockout tournament finds the maximum with $n-1$ comparisons, the second largest must have lost directly to the maximum (anything else lost to something that is not the maximum, hence is not second), and the maximum played at most $\lceil\log_2n\rceil$ games, so finding the largest of the elements it beat takes at most $\lceil\log_2n\rceil-1$ more. For the lower bound (Kislitsyn, 1964), consider the elements that lost to the maximum. Every element other than the maximum must lose at least once, and every element that lost to the maximum, except the second largest, must also lose to some other element (otherwise it could be the second largest). If the maximum is compared with $r$ distinct elements, at least $(n-1)+(r-1)$ losses, hence comparisons, are needed. An adversary forces $r\ge\lceil\log_2n\rceil$: it gives each element a weight, initially 1; when two elements that have never lost are compared, the heavier wins and takes the loser's weight; otherwise it answers consistently with earlier answers in a way that leaves the unbeaten element unbeaten. Each comparison won by the eventual maximum at most doubles its weight, and its final weight is $n$ (every other element has lost, and its weight has flowed to the winner), so the maximum must have won at least $\log_2n$ comparisons, all against distinct elements.

**Merging needs $2n-1$ comparisons.** To merge two sorted lists $a_1< \dots< a_n$ and $b_1< \dots< b_n$, an adversary chooses the interleaving $a_1< b_1< a_2< b_2< \dots< a_n< b_n$. Every pair of elements adjacent in this order, one from each list, must be compared directly: if $a_i$ and $b_i$ (or $b_i$ and $a_{i+1}$) were never compared, swapping their values would be consistent with every answer the algorithm received and would change the correct output. There are $2n-1$ such adjacent pairs, so $2n-1$ comparisons are necessary, and the standard merge uses exactly that many on this input.

**Yao's minimax principle.** For randomised algorithms, the relevant measure is the worst-case *expected* cost. Yao's principle (1977), which follows from von Neumann's minimax theorem for finite zero-sum games between an algorithm designer and an input adversary, says that for any distribution over inputs, the expected cost of the best *deterministic* algorithm against that distribution is a lower bound on the worst-case expected cost of every randomised algorithm. To prove a lower bound for randomised algorithms, it is therefore enough to choose a hard input distribution and bound deterministic algorithms on it. With uniformly random orders, the average-case bound above shows that every randomised comparison sort makes at least $\log_2n!$ comparisons in expectation on some input.

**Beyond comparisons.** In the algebraic decision-tree model, where each test is the sign of a polynomial of bounded degree in the inputs, Ben-Or (1983) proved that element distinctness needs $\Omega(n\log n)$ tests, by counting the connected components of the set of "yes" inputs ($n!$ of them, one per order). Hashing escapes the model, which is why it decides distinctness in $O(n)$ expected time.

```python
import itertools, random

def t108_second_largest(values):
    """Tournament: returns (largest, second largest, comparisons)."""
    comparisons = 0
    players = [(v, []) for v in values]      # each player carries the values it has beaten
    while len(players) > 1:
        nxt = []
        for i in range(0, len(players) - 1, 2):
            (x, bx), (y, by) = players[i], players[i + 1]
            comparisons += 1
            nxt.append((x, bx + [y]) if x > y else (y, by + [x]))
        if len(players) % 2:
            nxt.append(players[-1])
        players = nxt
    best, beaten = players[0]
    second = beaten[0]
    for v in beaten[1:]:
        comparisons += 1
        second = max(second, v)
    return best, second, comparisons

t108_rng = random.Random(108)
for t108_size in (2, 3, 5, 8, 100, 1000, 1024, 1025):
    t108_values = t108_rng.sample(range(10 ** 6), t108_size)
    best, second, used = t108_second_largest(t108_values)
    assert [second, best] == sorted(t108_values)[-2:]
    t108_bound = t108_size + math.ceil(math.log2(t108_size)) - 2
    assert used <= t108_bound and (used == t108_bound or t108_size & (t108_size - 1))
    print(f'n={t108_size}: {used} comparisons, n + ceil(log2 n) - 2 = {t108_bound}')

def t108_merge_comparisons(a, b):
    i = j = count = 0
    while i < len(a) and j < len(b):
        count += 1
        if a[i] <= b[j]:
            i += 1
        else:
            j += 1
    return count
assert t108_merge_comparisons(list(range(0, 200, 2)), list(range(1, 200, 2))) == 199

class t108_Key:
    count = 0
    def __init__(self, v):
        self.v = v
    def __lt__(self, other):
        t108_Key.count += 1
        return self.v < other.v
    def __le__(self, other):
        t108_Key.count += 1
        return self.v <= other.v

def t108_merge_sort(xs):
    if len(xs) <= 1:
        return xs
    left, right = t108_merge_sort(xs[:len(xs) // 2]), t108_merge_sort(xs[len(xs) // 2:])
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    return out + left[i:] + right[j:]

for t108_size in (4, 6, 8):
    t108_total = t108_worst = 0
    for perm in itertools.permutations(range(t108_size)):
        t108_Key.count = 0
        t108_merge_sort([t108_Key(v) for v in perm])
        t108_total += t108_Key.count
        t108_worst = max(t108_worst, t108_Key.count)
    t108_avg = t108_total / math.factorial(t108_size)
    t108_bound = math.log2(math.factorial(t108_size))
    assert t108_avg >= t108_bound
    print(f'n={t108_size}: merge sort average {t108_avg:.3f}, worst {t108_worst}, log2 n! = {t108_bound:.3f}')
```

The tournament meets the bound $n+\lceil\log_2n\rceil-2$ exactly for sizes 2, 5, 8, 100, 1,000, 1,024 and 1,025 on the random inputs drawn, and uses fewer comparisons on the size-3 input where the maximum received a bye; the bound is a worst case. The standard merge uses exactly $2n-1=199$ comparisons on the adversary's interleaving of two lists of 100. Over all permutations of 4, 6 and 8 elements, merge sort's average number of comparisons (4.667, 9.833 and 15.733) is above $\log_2n!$ (4.585, 9.492 and 15.299) and close to it, as the average-case bound requires.

### Partial and total correctness, and termination beyond counters

A **Hoare triple** $\lbrace P\rbrace\thinspace S\thinspace\lbrace Q\rbrace$ asserts that if precondition $P$ holds before statement $S$ runs and $S$ terminates, postcondition $Q$ holds afterwards: **partial correctness**. **Total correctness** adds that $S$ terminates. The loop-invariant method of the earlier section is Hoare's rule for loops: if $\lbrace I\wedge B\rbrace\thinspace S\thinspace\lbrace I\rbrace$ (the body preserves the invariant when the guard holds), then $\lbrace I\rbrace$ `while B: S` $\lbrace I\wedge\lnot B\rbrace$. The assignment rule, $\lbrace Q[e/x]\rbrace\thinspace x:=e\thinspace\lbrace Q\rbrace$ (the postcondition with $e$ substituted for $x$), explains the order-of-updates bugs of linked-list code: to establish a postcondition after `prev.next = node`, its precondition must already hold with `prev.next` replaced by `node`, which forces saving references before overwriting them.

Termination is proved by a **variant**: a function of the state into a **well-founded** order (one with no infinite strictly decreasing sequence) that strictly decreases at every iteration or recursive call. Non-negative integers are the usual choice, but some algorithms need more. Pairs of non-negative integers ordered lexicographically are well founded, although an element can have infinitely many smaller ones: $(2,0)>(1,n)$ for every $n$. This proves that the Ackermann function, $A(0,n)=n+1$, $A(m,0)=A(m-1,1)$, $A(m,n)=A(m-1,A(m,n-1))$, terminates: every recursive call decreases the pair $(m,n)$ lexicographically, even though the second argument of the outer call in the third case is itself an enormous value. Multiset orderings (Dershowitz and Manna, 1979) handle algorithms whose state is a collection, such as the explicit-stack version below, where each step replaces one pending argument $m>0$ by smaller ones.

```python
def t108_ackermann(m, n):
    """Iterative Ackermann with an explicit stack; the variant is the multiset of pending first arguments."""
    stack, steps = [m], 0
    while stack:
        m = stack.pop()
        steps += 1
        if m == 0:
            n += 1
        elif n == 0:
            stack.append(m - 1); n = 1
        else:
            stack.append(m - 1); stack.append(m); n -= 1
    return n, steps

print('Ackermann values and steps:', [(m, n, *t108_ackermann(m, n)) for m, n in [(1, 3), (2, 3), (3, 3)]])
assert t108_ackermann(2, 3)[0] == 9 and t108_ackermann(3, 3)[0] == 61
```

$A(2,3)=9$ takes 44 steps and $A(3,3)=61$ takes 2,432 steps of the explicit-stack evaluation, and $A(4,2)$ has 19,729 decimal digits; the lexicographic variant proves that all of them terminate, while no counting argument of the kind used for ordinary loops would.

## Implementation laboratory

The laboratory checks the analyses numerically: it counts operations in recurrences against their closed forms, verifies the amortized costs of the binary counter and the two-stack queue, and measures the expected comparisons of randomized quicksort and quickselect.

```python
import math, random

# 1. Recurrences: count work exactly and compare with the predicted growth.
def T(n, a, b, f, memo):
    if n <= 1:
        return 1
    if n not in memo:
        memo[n] = a * T(n // b, a, b, f, memo) + f(n)
    return memo[n]

for name, a, b, f, predicted in [
        ("2T(n/2)+n   (merge sort)", 2, 2, lambda n: n, lambda n: n * math.log2(n)),
        ("T(n/2)+1    (binary search)", 1, 2, lambda n: 1, lambda n: math.log2(n)),
        ("3T(n/2)+n   (Karatsuba)", 3, 2, lambda n: n, lambda n: n ** math.log2(3)),
        ("T(n/2)+n    (ideal quickselect)", 1, 2, lambda n: n, lambda n: n),
        ("7T(n/2)+n^2 (Strassen)", 7, 2, lambda n: n * n, lambda n: n ** math.log2(7))]:
    ratios = [T(2 ** k, a, b, f, {}) / predicted(2 ** k) for k in (10, 15, 20)]
    print(f"{name:32s} T(n)/prediction at n=2^10,2^15,2^20: " + "  ".join(f"{r:6.3f}" for r in ratios))

# 2. Amortized: binary counter bit flips and two-stack queue moves.
bits, flips = 0, 0
m = 1 << 16
for _ in range(m):
    x = bits
    t = (x ^ (x + 1)).bit_length()          # number of bits that change
    flips += t; bits += 1
print(f"binary counter: {flips} flips for {m} increments = {flips/m:.4f} per increment (bound 2)")

class TwoStackQueue:
    def __init__(self): self.inp, self.out, self.moves = [], [], 0
    def push(self, x): self.inp.append(x)
    def pop(self):
        if not self.out:
            while self.inp:
                self.out.append(self.inp.pop()); self.moves += 1
        return self.out.pop()

q, rng, ops, expected = TwoStackQueue(), random.Random(1), 0, []
from collections import deque
ref = deque()
for _ in range(100_000):
    if ref and rng.random() < 0.5:
        assert q.pop() == ref.popleft()
    else:
        v = rng.random(); q.push(v); ref.append(v)
    ops += 1
print(f"two-stack queue: {q.moves} element moves over {ops} operations ({q.moves/ops:.3f} per operation)")

# 3. Randomized quicksort and quickselect comparisons.
def quicksort_comparisons(a, rng):
    count = 0
    stack = [a]
    while stack:
        xs = stack.pop()
        if len(xs) <= 1:
            continue
        p = xs[rng.randrange(len(xs))]
        count += len(xs) - 1
        stack.append([x for x in xs if x < p]); stack.append([x for x in xs if x > p])
    return count

def quickselect_comparisons(a, k, rng):
    count = 0
    while True:
        p = a[rng.randrange(len(a))]
        count += len(a) - 1
        lo = [x for x in a if x < p]
        if k < len(lo):
            a = lo
        elif k == len(lo):
            return count
        else:
            k -= len(lo) + 1; a = [x for x in a if x > p]

rng = random.Random(7)
n = 20_000
data = list(range(n))                       # sorted input: harmless for random pivots
qs = sum(quicksort_comparisons(data, rng) for _ in range(5)) / 5
print(f"randomized quicksort on sorted input, n={n}: {qs:,.0f} comparisons; 2n ln n = {2*n*math.log(n):,.0f}")
for k_name, k in [("minimum", 0), ("median", n // 2)]:
    c = sum(quickselect_comparisons(data, k, rng) for _ in range(20)) / 20
    print(f"quickselect {k_name:7s}: {c/n:.2f} n comparisons on average")
```

In the recorded run, the ratio of the exact recurrence to its predicted growth settles to a constant for each recurrence, which is what $\Theta$ asserts. For merge sort and binary search the ratio falls slowly towards 1 (1.10, 1.07 and 1.05 at $n=2^{10},2^{15},2^{20}$), because the exact counts are $n\log_2 n+n$ and $\log_2 n+1$, whose lower-order terms vanish only logarithmically. Karatsuba-style recursion settles at 3, the ideal quickselect recurrence at 2 ($n+n/2+\dots\approx2n$), and Strassen-style recursion at $7/3$. The binary counter flipped 131,071 bits in 65,536 increments, $2m-1$, matching the amortized bound of 2; the two-stack queue moved 0.5 elements per operation (each element is moved once, and half the operations were pushes). Randomized quicksort on already sorted input made about 331,000 comparisons for $n=20{,}000$, close to the exact expectation $2(n+1)H_n-4n\approx339{,}000$ and below the simpler bound $2n\ln n\approx396{,}000$, confirming that random pivots remove the dependence on input order. Quickselect averaged $2.4n$ comparisons for the minimum and $3.3n$ for the median over 20 trials each; the theoretical expectations are about $2n$ and $3.39n$, and the run-to-run spread of quickselect is large enough that 20 trials do not pin the first constant down closely.

## Interview questions with model answers

**"What is the difference between amortized and average-case complexity?"** Amortized complexity bounds the average cost per operation over any sequence of operations, in the worst case; no probability is involved. Average-case complexity averages over a probability distribution of inputs. Expected complexity of a randomized algorithm averages over its own random choices, for the worst input.

**"Why is heap construction $O(n)$ rather than $O(n\log n)$?"** Sift-down from the bottom: a node at height $h$ costs $O(h)$, and there are at most $n/2^{h+1}$ such nodes, so the total is $\sum_h h\thinspace n/2^{h+1}=O(n)$ because $\sum h/2^h$ converges (Chapter 115).

**"Can you sort faster than $n\log n$?"** Not with comparisons alone: the decision-tree argument gives $\Omega(n\log n)$. With integer keys of bounded range or length, counting sort and radix sort are linear.

**"What is the space complexity of recursive DFS on a tree?"** $O(h)$ for the call stack, where $h$ is the height: $O(\log n)$ if balanced, $O(n)$ if skewed, plus any visited structures.

**"Solve $T(n)=4T(n/2)+n^2$."** $a=4,b=2$, $n^{\log_2 4}=n^2=f(n)$: case 2, $T(n)=\Theta(n^2\log n)$.

## Hard interview questions with worked answers

**Q1. "Prove that the following loop is $O(n)$: `j = 0; for i in range(n): while j < n and ok(i, j): j += 1`, assuming `ok` is $O(1)$."** The inner loop's body increments `j`, which never decreases and never exceeds `n`; therefore the body executes at most `n` times in total over all values of `i`. Each evaluation of the inner loop's condition either leads to an execution of the body or exits the inner loop; exits happen once per outer iteration, so at most $n$ times. Total: at most $n$ outer iterations, $n$ body executions and $2n$ condition evaluations: $O(n)$.

**Q2. "A dynamic array grows by a factor of 1.5 instead of 2. What is the amortized cost of an append, and why might a library choose 1.5?"** Still $O(1)$: total copying is at most $n\sum_{i\ge0}(2/3)^i=3n$. The constant is higher (3 copies per element instead of 2) but less memory is wasted (at most a third rather than half), and with factor below the golden ratio, freed earlier blocks can in principle be combined to hold a later allocation, which some allocators exploit.

**Q3. "Your teammate claims an algorithm that finds the median of $n$ numbers using $O(\log n)$ comparisons after an $O(n)$ preprocessing pass that does no comparisons. Is this possible?"** Not in the comparison model: finding the median requires $\Omega(n)$ comparisons, because an algorithm that has not compared an element with others cannot know its rank (an adversary can make any uncompared element the median). A preprocessing pass that does no comparisons gains no order information, so the claim is impossible unless it uses non-comparison operations on the values (for example, bucketing small integers by value, which is counting, not comparison).

## Exercises

**Exercise 108.1.** Give tight bounds: (a) `for i in range(n): for j in range(i, n, i + 1): ...`; (b) `i = n; while i > 1: i = int(math.sqrt(i))`; (c) $T(n)=2T(n/4)+\sqrt n$.

*Solution.* (a) The inner loop runs about $(n-i)/(i+1)$ times; summing over $i$ gives $\sum_{i}n/(i+1)-O(n)=\Theta(n\log n)$. (b) Taking square roots halves the logarithm each time, so the loop runs $\Theta(\log\log n)$ times. (c) $a=2$, $b=4$, $n^{\log_4 2}=\sqrt n=f(n)$: case 2, $\Theta(\sqrt n\log n)$.

**Exercise 108.2.** Prove by a loop invariant that the following computes the maximum of a non-empty list: `best = a[0]; for x in a[1:]: if x > best: best = x`.

*Solution.* Invariant: before processing the element at index $i$ (for $i\ge1$), `best` is the maximum of `a[0..i-1]`. Initialization: for $i=1$, `best = a[0]`, the maximum of `a[0..0]`. Maintenance: after comparing with `a[i]` and keeping the larger, `best` is the maximum of `a[0..i]`. Termination: after the last element, `best` is the maximum of the whole list. (The slice `a[1:]` copies the list, so a production version would use indices; the proof is unaffected.)

**Exercise 108.3.** Using the potential method, show that a stack with operations `push`, `pop` and `multipop(k)` (pop up to $k$ elements) has $O(1)$ amortized cost per operation.

*Solution.* Let $\Phi$ be the stack size, $\Phi\ge0$, $\Phi_0=0$. Push: actual cost 1, $\Delta\Phi=1$, amortized 2. Pop: actual 1, $\Delta\Phi=-1$, amortized 0. Multipop removing $k'=\min(k,s)$ elements: actual $k'$, $\Delta\Phi=-k'$, amortized 0. So $m$ operations cost at most $2m$.

**Exercise 108.4.** A proposed greedy for coin change "always take the largest coin not exceeding the remaining amount" is optimal for coins $\lbrace1,5,10,25\rbrace$. Give a coin system and amount where it fails.

*Solution.* Coins $\lbrace1,3,4\rbrace$, amount 6: greedy takes $4+1+1$ (three coins), while $3+3$ uses two. Coin change in general requires dynamic programming (Chapter 119).

**Exercise 108.5.** A dynamic array grows by a factor $g>1$ when full. Show that the total cost of copying over $n$ appends is at most $\frac{g}{g-1}n$, and compare $g=2$ with $g=1.5$.

*Solution.* Resizes happen at capacities $c_0,c_0g,c_0g^2,\dots$ up to $n$; the copies sum to a geometric series bounded by $n(1+1/g+1/g^2+\dots)=n\cdot\frac{g}{g-1}$. For $g=2$ the bound is $2n$ copies, for $g=1.5$ it is $3n$, in exchange for less wasted space (at most a third instead of half). The laboratory counts copies for both.

```python
def copies(n, g):
    cap, size, total = 1, 0, 0
    for _ in range(n):
        if size == cap: total += size; cap = max(cap + 1, int(cap * g))
        size += 1
    return total
for n in (10**3, 10**4, 10**5):
    assert copies(n, 2) <= 2 * n and copies(n, 1.5) <= 3 * n
```

**Exercise 108.6.** Solve $T(n)=T(n/3)+T(2n/3)+n$ and explain why the master theorem does not apply directly.

*Solution.* The subproblems have different sizes, so the recurrence is not of the form $aT(n/b)+f(n)$. In the recursion tree, each level's total work is at most $n$ (the subproblem sizes at a level sum to at most $n$), and the depth is $\log_{3/2}n$ along the longest branch, giving $O(n\log n)$; the shortest branch has depth $\log_3n$ with full levels of work $n$ up to there, giving $\Omega(n\log n)$. So $T(n)=\Theta(n\log n)$ (the Akra–Bazzi method gives the same result). The laboratory checks that $T(n)/(n\log n)$ settles to a constant.

```python
from functools import lru_cache
import math
@lru_cache(None)
def T(n):
    return 1 if n <= 2 else T(n // 3) + T(n - n // 3) + n
ratios = [T(n) / (n * math.log(n)) for n in (10**3, 10**4, 10**5, 10**6)]
assert max(ratios) - min(ratios) < 0.2 * max(ratios)
print("T(n)/(n ln n):", [round(x, 3) for x in ratios])
```

**Exercise 108.7.** Prove that finding both the minimum and the maximum of $n$ numbers can be done with $\lceil3n/2\rceil-2$ comparisons, and implement it.

*Solution.* Process elements in pairs: compare the two elements of a pair (1 comparison), then the smaller with the current minimum and the larger with the current maximum (2 comparisons): 3 comparisons per pair instead of 4. With $n$ even, the first pair initializes both with 1 comparison, giving $1+3(n-2)/2=3n/2-2$. A matching lower bound follows from an adversary argument: each element must lose a comparison (except the maximum) and win one (except the minimum), and a comparison between two untouched elements is the only kind that produces both a winner and a loser among elements with no history.

```python
import random
def min_max(a):
    comps = 0
    if len(a) % 2: lo = hi = a[0]; start = 1
    else:
        comps += 1; lo, hi = (a[0], a[1]) if a[0] < a[1] else (a[1], a[0]); start = 2
    for i in range(start, len(a), 2):
        x, y = a[i], a[i + 1]; comps += 1
        if x > y: x, y = y, x
        comps += 2; lo = min(lo, x); hi = max(hi, y)
    return lo, hi, comps
rng = random.Random(1087)
for n in range(1, 40):
    a = [rng.randint(0, 99) for _ in range(n)]; lo, hi, c = min_max(a)
    assert (lo, hi) == (min(a), max(a)) and c == math.ceil(3 * n / 2) - 2
```

**Exercise 108.8.** Prove the correctness of lower-bound binary search with a loop invariant, and state precisely what it returns.

*Solution.* For a sorted array and target $x$, the function returns the smallest index $i$ with $a_i\ge x$, or $n$ if none. Invariant: every index below `lo` has $a< x$, and every index at or above `hi` has $a\ge x$ (with `hi` $=n$ initially meaning "none known"). If $a_{\text{mid}}< x$, setting `lo = mid + 1` keeps the first part; otherwise `hi = mid` keeps the second. The interval shrinks each iteration, and when `lo == hi` the invariant says `lo` is exactly the first index with $a\ge x$.

```python
import bisect
def lower_bound(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x: lo = mid + 1
        else: hi = mid
    return lo
for _ in range(500):
    a = sorted(rng.randint(0, 9) for _ in range(rng.randint(0, 10))); x = rng.randint(-1, 10)
    assert lower_bound(a, x) == bisect.bisect_left(a, x)
```

**Exercise 108.9.** Show that any comparison-based algorithm that decides whether all $n$ elements are distinct needs $\Omega(n\log n)$ comparisons in the decision-tree model with only "less than" comparisons, and explain how hashing escapes the bound.

*Solution.* (Sketch.) Consider inputs that are permutations of $1..n$: all are "distinct". An algorithm that answers correctly must, for each such input, have compared every pair of elements that are adjacent in sorted order (otherwise changing one of them to equal the other gives a "not distinct" input with the same comparison outcomes). So each leaf of the decision tree reached by a permutation determines the sorted order, and the tree must distinguish $n!$ orders: depth at least $\log_2n!=\Omega(n\log n)$. Hashing uses operations other than comparisons (arithmetic on keys) and achieves expected $O(n)$, which is why `len(set(a)) == len(a)` beats sorting asymptotically.

## Fundamentals and follow-up

### Counting loop work

**Fundamentals.** A loop visits every element of a list of length $n$ once, doing constant work each time. What is the asymptotic time?

**Follow-up.** A nested loop visits indices $0\le j< i< n$. Count iterations exactly and give the asymptotic time for constant work per visit.

### Worked solutions

**Fundamentals.** It is $\Theta(n)$ because the total cost is proportional to the number of iterations.

**Follow-up.** For each outer index $i$ there are $i$ legal values of $j$. Summing $0+1+\cdots+(n-1)$ gives $n(n-1)/2$ by pairing first and last terms. The leading quadratic term gives $\Theta(n^2)$ time.

## Further reading

Thomas Cormen, Charles Leiserson, Ronald Rivest and Clifford Stein, *Introduction to Algorithms* (4th edition, 2022), chapters 2–4 (analysis, recurrences, master theorem), 7 and 9 (randomized quicksort and selection), 16 (amortized analysis). Jeff Erickson, *Algorithms* (2019, freely available under a Creative Commons licence), chapters on recursion, recurrences and amortization. Robert Sedgewick and Philippe Flajolet, *An Introduction to the Analysis of Algorithms* (2nd edition, 2013). Robert Tarjan, "Amortized computational complexity" (SIAM Journal on Algebraic and Discrete Methods, 1985). Mohamad Akra and Louay Bazzi, "On the solution of linear recurrence equations" (Computational Optimization and Applications, 1998).

**Primary course material (Appendix G).** [G01: Algorithms](source:G01); [G02: MIT 6.006 Introduction to Algorithms, Spring 2020: lecture and recitation notes](source:G02); [G05: Mathematics for Computer Science](source:G05).
