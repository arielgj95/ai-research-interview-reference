# Ordered structures and range queries

An array changes between queries, and each query asks for a sum over a range. Recomputing a prefix sum after every change is easy to explain but can repeat work. A tree of small aggregates lets an update repair just the parts that contain the changed element.

Start by writing down the updates and queries the problem needs. Then decide how the structure groups data, what each group stores, and whether you can combine or subtract those groups to obtain the answer.

## Binary search trees and why balance matters

A **binary search tree** (BST) stores keys in nodes so that, for every node, all keys in its left subtree are smaller and all keys in its right subtree are larger (Chapter 114 develops traversal, validation and deletion). Search, insertion and deletion follow one root-to-leaf path, so they cost $O(h)$ for height $h$. The height depends on the insertion order: inserting sorted keys produces a path of height $n$, and every operation degrades to linear time. **Balanced** BSTs restore $O(\log n)$ height by restructuring the tree after updates.

The primitive operation is the **rotation**. A right rotation at node $y$ with left child $x$ makes $x$ the root of the subtree, $y$ its right child, and $x$'s former right subtree $B$ becomes $y$'s left subtree. The in-order sequence, $A\ x\ B\ y\ C$, is unchanged, so the BST invariant is preserved; only depths change: $A$ moves up by one, $C$ down by one. Every balancing scheme is a policy for when to rotate.

**AVL trees** keep, at every node, the heights of the two subtrees within one of each other. After an insertion or deletion, heights are recomputed along the path to the root, and a node that becomes unbalanced is fixed by one rotation (the "left-left" and "right-right" cases) or two (the "left-right" and "right-left" cases). The minimum number of nodes $N(h)$ in an AVL tree of height $h$ satisfies $N(h)=N(h-1)+N(h-2)+1$, which grows like the Fibonacci numbers, so $h\le1.44\log_2(n+2)$. **Red–black trees** colour nodes so that no red node has a red child and every root-to-leaf path has the same number of black nodes; the longest path is at most twice the shortest, so $h\le2\log_2(n+1)$. They rebalance with fewer rotations than AVL trees and are the basis of `std::map` in C++ and `TreeMap` in Java. Implementing either in an interview is rare and long; explaining the invariant, the height bound and the rotation is expected.

**Augmentation.** A balanced BST can store, at each node, a summary of its subtree that is recomputable from the node's key and its children's summaries: the subtree size, the subtree sum, the maximum. Because rotations change only a constant number of parent–child links, the summaries can be repaired in $O(1)$ per rotation and $O(\log n)$ per update. With **subtree sizes**, the tree becomes an **order-statistic tree**: the **rank** of a key (number of smaller keys) is computed on the search path by adding the size of each left subtree skipped plus one for each node passed on the right; the **$k$-th smallest** key is found by comparing $k$ with the size of the left subtree at each node and descending. Both cost $O(\log n)$. The file-system example of Chapter 107 (directory sizes maintained along the path of every write) is the same idea on an unbalanced tree.

## Treaps

A **treap** is a BST on keys that is simultaneously a heap on random **priorities** assigned at insertion. For distinct keys and priorities, the tree is unique: the root is the key with the highest priority, its left subtree is the treap of smaller keys, its right subtree the treap of larger keys. Since priorities are random, the root is a uniformly random key, which is exactly the structure of the recursion tree of randomized quicksort; hence the expected depth of every node is $O(\log n)$, about $2\ln n$, regardless of the insertion order. No balancing information has to be maintained beyond the priorities.

The cleanest implementation uses two operations instead of rotations. **Split**(t, k) divides treap $t$ into a treap of keys less than $k$ and a treap of keys at least $k$: if the root's key is less than $k$, the root and its left subtree go to the left result, and the right subtree is split recursively; otherwise symmetrically. **Merge**(a, b), for treaps $a$ and $b$ with all keys of $a$ smaller than all keys of $b$, makes the root with the higher priority the new root and merges recursively into the appropriate side. Both follow one path, costing expected $O(\log n)$. Insertion is split at the new key and two merges; deletion is two splits isolating the key and one merge of the outer parts. With subtree sizes, a treap is an order-statistic tree; with an "implicit key" (the position in a sequence, represented only by subtree sizes), it becomes a sequence supporting insertion, deletion, reversal of a range (with a lazy "reverse" flag) and concatenation in $O(\log n)$, which is the standard tool for "rope" problems.

## Skip lists

A **skip list** is a sorted linked list with express lanes. Every element appears at level 0; each element present at level $i$ is promoted to level $i+1$ with probability $1/2$. A search starts at the top level, moves right while the next key is smaller than the target, and drops a level when it cannot. The expected number of levels is $\log_2n+O(1)$, and the expected number of steps per level is at most 2 (looking backwards along the search path, each step is either "up" with probability $1/2$ or "left"), so search, insertion and deletion cost expected $O(\log n)$. Skip lists are simple to make concurrent (Redis's sorted sets and LevelDB's memtable use them), which is the usual reason to mention them; for an interview implementation, the coin-flipping insertion and the per-level update pointers are the parts to get right.

## Ordered sets in Python

Python's standard library has no balanced BST. In practice, there are three choices. **`bisect` on a list** gives $O(\log n)$ search but $O(n)$ insertion and deletion, because elements shift; for $n$ up to about $10^5$ with a moderate number of updates this is often fast enough, since the shift is a `memmove` in C. **`sortedcontainers.SortedList`** (a third-party package widely accepted in interviews and on competitive platforms) stores a list of sorted sublists of a few hundred to a few thousand elements; insertion and deletion touch one sublist and an index of sublist maxima, and it supports `bisect_left`, indexing by rank (`sl[k]`) and `irange` in practice-fast $O(\log n)$ amortized time with a small constant. A **heap with lazy deletion** (Chapter 115) suffices when only the minimum or maximum is queried. When the interviewer forbids libraries, a short treap or a bucketed list (the same idea as `SortedList`, about 40 lines) is the realistic answer, and stating this trade-off is part of the answer.

## Fenwick trees

A **Fenwick tree** (binary indexed tree) maintains an array $a_1..a_n$ under point updates and answers prefix sums $S(i)=a_1+\dots+a_i$, both in $O(\log n)$, with a single array of $n+1$ numbers and a few lines of code.

**Idea.** Write $i$ in binary. The prefix $[1,i]$ splits into at most $\log_2 n$ blocks whose lengths are the powers of two of $i$'s set bits, taken from the lowest: for $i=13=1101_2$, the blocks are $(12,13]$ of length 1, $(8,12]$ of length 4, and $(0,8]$ of length 8. The tree stores, at index $j$, the sum of the block ending at $j$ whose length is the lowest set bit of $j$:

```math
T[j]=\sum_{k=j-\mathrm{low}(j)+1}^{j}a_k,\qquad \mathrm{low}(j)=j\mathbin{\mathrm{AND}}(-j).
```

**Query.** $S(i)=T[i]+S(i-\mathrm{low}(i))$: take the block ending at $i$ and continue from its start. Each step clears the lowest set bit of $i$ (Chapter 123), so the loop runs once per set bit, at most $\lfloor\log_2n\rfloor+1$ times.

**Update.** Adding $\delta$ to $a_p$ must update every $T[j]$ whose block contains $p$. Those indices are $p$, then $p+\mathrm{low}(p)$, then that number plus its lowest bit, and so on up to $n$. *Why.* The block of $j$ covers $(j-\mathrm{low}(j),j]$. Starting from $j=p$, the next index whose block contains $p$ is the smallest $j>p$ such that $j-\mathrm{low}(j)< p$; adding the lowest set bit carries it into a higher position, producing a $j$ whose lowest set bit is larger than every bit position where $p$ and $j$ differ, which is exactly this condition. Each step increases the position of the lowest set bit, so there are at most $\log_2n+1$ steps.

**Build** in $O(n)$: set $T[j]=a_j$, then for $j=1..n$ add $T[j]$ into $T[j+\mathrm{low}(j)]$ if that index exists; each block's sum is complete before it is propagated to its parent block. Range sums are $S(r)-S(l-1)$, which requires an **invertible** operation (sums, XOR, products modulo a prime away from zero). For maxima, which are not invertible, a Fenwick tree still answers *prefix* maxima under updates that only *increase* values, which is enough for longest-increasing-subsequence DPs (Chapter 119), but not arbitrary range maxima.

**Point assignment** ($a_p\leftarrow v$) is an update by $\delta=v-a_p$, which requires keeping a copy of the array. Confusing assignment with addition is one of the most common bugs.

**Range update, point query.** Store the difference array $d_i=a_i-a_{i-1}$ in a Fenwick tree. Adding $v$ to $a_l..a_r$ adds $v$ at $d_l$ and subtracts $v$ at $d_{r+1}$; then $a_i=\sum_{k\le i}d_k$ is a prefix query.

**Range update, range query.** With the difference array, the prefix sum is

```math
\sum_{i=1}^{x}a_i=\sum_{i=1}^{x}\sum_{k=1}^{i}d_k=\sum_{k=1}^{x}d_k(x-k+1)=(x+1)\sum_{k=1}^{x}d_k-\sum_{k=1}^{x}k\thinspace d_k.
```

So two Fenwick trees, one over $d_k$ and one over $k\thinspace d_k$, answer prefix sums under range additions, each operation in $O(\log n)$. Deriving this identity on the whiteboard is a good demonstration of understanding rather than memorization.

**Two dimensions.** A 2D Fenwick tree nests the loops: $T[x][y]$ covers the rectangle of blocks in both coordinates; updates and prefix-rectangle queries cost $O(\log n\log m)$, and a rectangle sum is obtained by inclusion–exclusion of four prefix rectangles.

**Searching by prefix sum.** To find the smallest $i$ with $S(i)\ge k$ (for non-negative values), descend by powers of two: starting from $\text{pos}=0$, for step $=2^{\lfloor\log_2n\rfloor}$ down to 1, if $\text{pos}+\text{step}\le n$ and $T[\text{pos}+\text{step}]< k$, move $\text{pos}$ forward and subtract. This is binary lifting on the implicit tree, $O(\log n)$ instead of $O(\log^2n)$ for a binary search over prefix queries. With a Fenwick tree of counts over a value range, it returns the **$k$-th smallest element** of a dynamic multiset: an order-statistic structure in a dozen lines.

### Practice tracing a prefix tree by hand

Use the one-based values $(4,1,0,3)$. Node 3 covers only position 3, while node 2 covers positions 1 and 2. To find the prefix sum through position 3, read node 3 and then node 2, for $0+5=5$. Adding 2 at position 3 changes node 3 and its next containing node, 4. The new prefix sum through position 3 is 7 and the full sum is 10.

For rank selection, use nonnegative counts, for example $(2,0,3,1)$. Their prefix sums are $(2,2,5,6)$. The item of rank 3 is at index 3. A target above 6 has no matching element. The one-based lab uses $n+1$ for that case and rejects nonpositive ranks. Update indices must be between 1 and $n$. An update at internal index zero would never advance, since its low bit is zero.

## Coordinate compression and counting with Fenwick trees

A Fenwick tree indexed by **value** counts how many elements seen so far lie in a value range. When values are large or negative, **coordinate compression** maps the distinct values to their ranks $1..m$ in sorted order. The map preserves order and equality, which is all that comparisons need; compressing with `sorted(set(values))` and a dictionary (or `bisect`) costs $O(n\log n)$. The common bug is to compress with `enumerate(sorted(values))` without deduplication, which assigns equal values different ranks and breaks equality tests.

**Inversions.** The number of pairs $i< j$ with $a_i>a_j$ is computed by scanning left to right and, for each $a_j$, adding the number of earlier elements greater than it: (elements seen) minus (elements $\le a_j$), a prefix query on the compressed value. $O(n\log n)$. The merge-sort method (Chapter 113) counts the same pairs during merging and is the other standard answer.

**Count of smaller numbers after self** scans right to left and queries, for each element, the number of already-seen (later) elements with a strictly smaller compressed value. **Reverse pairs** (pairs with $a_i>2a_j$) needs, for each $j$, the number of earlier elements greater than $2a_j$: compress the union of all $a_i$ and all $2a_j$ values so that both the inserted values and the query thresholds have ranks.

**Fenwick trees as DP accelerators.** In a DP where `dp[i]` depends on a maximum or sum of `dp[j]` over earlier $j$ whose *values* lie in a range (longest increasing subsequence, number of increasing subsequences, the longest chain with a constraint), a Fenwick tree over compressed values replaces the $O(n)$ inner loop by an $O(\log n)$ query. Recognizing that a DP transition is a range query over values is one of the most useful advanced skills.

### Count only earlier values that are strictly larger

An inversion is a pair of positions $i< j$ whose values satisfy $a_i>a_j$. Count inversions in $[4,1,1,3]$. There are three, because 4 exceeds each value to its right. The two 1s are equal and contribute no inversion with each other.

Assign consecutive ranks to the distinct values in sorted order: 1 has rank 1, 3 has rank 2, and 4 has rank 3. A Fenwick tree stores counts by rank for the positions already scanned. For a new item of rank $r$, the prefix sum through $r$ counts all earlier items at most as large as it, including ties. Subtract this count from the number already seen. The difference counts exactly the earlier larger items.

The scan adds zero for 4 because nothing precedes it. For the first 1, the prefix through rank 1 is zero, so add $1-0=1$. For the second 1, that prefix is one, so add $2-1=1$. For 3, the prefix through rank 2 is two, so add $3-2=1$. Insert the new rank after calculating its contribution. Every pair is counted once, when its right endpoint is read. If you also count equal values, query the prefix ending just before rank $r$ instead.

Sorting the distinct values and running one prefix query and update per item take $O(n\log(n+1))$ time. The tree and rank map use space proportional to the number of distinct values.

## Segment trees

A **segment tree** stores, for an array of length $n$, the aggregate of every node's interval in a balanced binary tree: the root covers $[0,n)$, and a node covering $[l,r)$ has children covering $[l,m)$ and $[m,r)$ with $m=\lfloor(l+r)/2\rfloor$. The aggregate can be any **associative** operation with an identity element (sum, minimum, maximum, gcd, matrix product, "maximum subarray sum" represented by a 4-tuple). Commutativity is not required, provided the combine function takes the left child first.

**Query.** A query range $[ql,qr)$ is decomposed into at most two nodes per level: at each level, the nodes partially overlapping the query are at most the two that contain its endpoints. So a query visits $O(\log n)$ nodes and combines their aggregates. **Point update** changes one leaf and recomputes its $\lceil\log_2n\rceil$ ancestors.

**Size.** A recursive segment tree over arbitrary $n$ stored in an array with children $2v$ and $2v+1$ needs up to $4n$ slots: the tree's height is $\lceil\log_2n\rceil$, so it has fewer than $2^{\lceil\log_2n\rceil+1}\le4n$ nodes. An **iterative** (bottom-up) segment tree places the leaves at indices $n..2n-1$, computes node $v$ from $2v$ and $2v+1$ for $v=n-1$ down to 1, and answers queries by moving two pointers up from the leaves:

```python
# fragment
def query(l, r):                 # aggregate of a[l:r]
    resl, resr = IDENTITY, IDENTITY
    l += n; r += n
    while l < r:
        if l & 1: resl = combine(resl, t[l]); l += 1
        if r & 1: r -= 1; resr = combine(t[r], resr)
        l >>= 1; r >>= 1
    return combine(resl, resr)
```

It uses exactly $2n$ slots, no recursion, and works for any $n$ (not only powers of two); keeping separate left and right accumulators makes it correct for non-commutative operations. It is the version to write when only point updates are needed.

**Neutral elements.** The identity must be neutral for the operation: 0 for sums, $+\infty$ for minimum, $-\infty$ for maximum, 0 for gcd, the identity matrix for products. Initializing a minimum-query accumulator with 0 fails immediately on a positive singleton: `min(0, 5)` returns 0 rather than 5. A negative singleton can conceal the defect because `min(0, -5)` is correct. Padding and query accumulators need the identity $+\infty$; actual leaves still need their data values.

**Non-trivial aggregates.** The **maximum subarray sum over a range under point updates** stores at each node the tuple (total, best prefix, best suffix, best subarray). Combining a left node $L$ and right node $R$: total $=L_t+R_t$; prefix $=\max(L_p, L_t+R_p)$; suffix $=\max(R_s, R_t+L_s)$; best $=\max(L_b, R_b, L_s+R_p)$. The combine is associative but not commutative. Similar tuples maintain the longest run of equal elements or the longest increasing run in a range. Some aggregates cannot be merged from fixed-size summaries at all: the number of distinct values in a range depends on which values occur in both halves. That limitation is where Mo's algorithm and offline processing enter (below).

## Lazy propagation

To support **range updates** (add $v$ to every element of $[l,r)$, or assign $v$ to all of them) together with range queries, each node stores a **pending** (lazy) update that applies to its whole interval but has not yet been pushed to its children. An update that fully covers a node applies the update to that node's aggregate (for a sum under addition, add $v$ times the interval length; for a minimum under addition, add $v$) and composes it with the node's pending tag, without visiting the children. When a later operation needs to descend into a node's children, it first **pushes** the pending tag down to both children. Every operation then touches $O(\log n)$ nodes.

The algebra must be right. The tag type must form a monoid under composition (two pending additions compose to their sum; an assignment followed by an addition composes to an assignment of the sum; an addition followed by an assignment is just the assignment), and the tag must act on aggregates (an addition of $v$ changes a sum by $v\cdot\text{len}$ and a minimum by $v$). Writing out "how does a tag change an aggregate, and how do two tags compose" before coding is the reliable method; getting the order of composition wrong is the typical bug. Problems such as "range add, range minimum", "range assign, range sum", and "count of ones under range flip" are all instances.

**Dynamic and sparse segment trees.** When the index range is huge (coordinates up to $10^9$) but the number of updates is small, nodes are created only when first touched, storing children in dictionaries or growing arrays; each update creates $O(\log C)$ nodes for a coordinate range of size $C$. Alternatively, compress coordinates offline. **Persistent** segment trees create new nodes along the update path instead of modifying, so every past version remains queryable; they answer "the $k$-th smallest in a subarray" by subtracting two versions. A **merge-sort tree** stores the sorted list of each node's interval and answers "how many elements in $[l,r)$ are below $x$" in $O(\log^2n)$. These are named-and-explained material in most interviews and implemented only at quantitative or competitive-programming-heavy firms.

## Sparse tables

When the array is static and the operation is **idempotent** ($x\circ x=x$: minimum, maximum, gcd, AND, OR), overlapping blocks can be combined without double counting, which allows constant-time queries. A **sparse table** stores $\text{sp}[k][i]$, the aggregate of $a[i..i+2^k)$, computed by $\text{sp}[k][i]=\text{sp}[k-1][i]\circ\text{sp}[k-1][i+2^{k-1}]$ in $O(n\log n)$ time and space. A query on $[l,r)$ takes $k=\lfloor\log_2(r-l)\rfloor$ and combines the two blocks $[l,l+2^k)$ and $[r-2^k,r)$, which overlap but together cover the range. For sums, which are not idempotent, the overlap would be counted twice; a sparse table can still answer sums in $O(\log n)$ by decomposing the range into disjoint power-of-two blocks, but prefix sums are simpler. Range-minimum queries with a sparse table are also the standard route to $O(1)$ lowest-common-ancestor queries via the Euler tour (Chapter 125).

## Square-root decomposition and Mo's algorithm

**Square-root decomposition** splits the array into about $\sqrt n$ blocks of about $\sqrt n$ elements and stores a summary per block. A range query combines the summaries of the fully covered blocks and scans the at most $2\sqrt n$ elements of the partial blocks: $O(\sqrt n)$ per query. Updates change one element and its block's summary. It is slower than a segment tree but extremely flexible: per-block sorted lists answer "how many elements in the range are below $x$" in $O(\sqrt n\log n)$, and range updates are handled with a per-block tag. The bucketed sorted list behind `SortedList` is the same idea applied to an ordered set.

**Mo's algorithm** answers many **offline** range queries for aggregates that can be updated by adding or removing one element at a range end, even when they cannot be merged from summaries (the number of distinct values in a range is the standard example). Sort the queries by (block of the left endpoint, right endpoint), with blocks of size about $n/\sqrt q$, and move a window $[L,R)$ from one query to the next, adding or removing elements. *Cost.* Within a block of left endpoints, $R$ moves monotonically, at most $n$ in total per block, so $O(n\sqrt q)$ over all blocks; $L$ moves at most one block size per query, $O(q\cdot n/\sqrt q)=O(n\sqrt q)$. With $n=q=10^5$ that is about $3\times10^7$ elementary steps, fine in C++ and borderline in Python.

## Offline query processing

Many query problems become easier when all queries are known in advance. The general pattern is to sort the queries by a parameter, process events and queries together in that order, and write answers into an array indexed by the original query order (forgetting the original order is the classic bug). Examples: "count elements $\le x$ in each prefix" (sort queries by prefix end, insert elements in order, query a Fenwick tree); "for each query threshold, are $u$ and $v$ connected using edges of weight $\le t$" (sort edges and queries by weight, union–find, Chapter 117); "number of distinct values in each range" (sort queries by right endpoint, keep for each value its last occurrence in a Fenwick tree, and count positions $\ge l$ holding a last occurrence: $O((n+q)\log n)$, faster than Mo's algorithm); and "the maximum XOR with an element not exceeding $m_i$" (sort queries by $m_i$, insert elements into a binary trie in increasing order, Chapter 122). Offline processing converts a hard dynamic problem into an easy incremental one.

## Theory of balanced trees and range structures

The structures above are stated with their bounds. This section proves the bounds that an expert is expected to derive: the height of AVL and red–black trees, the expected search cost of skip lists and treaps, and the amortised bound of splay trees, which have no balance information at all. It then derives the block size of Mo's algorithm and states the lower bound that limits every dynamic range-sum structure.

### Height bounds for AVL and red–black trees

**AVL trees.** Let $N(h)$ be the fewest nodes in an AVL tree of height $h$. Such a tree has a root and two subtrees, one of height $h-1$ and, to be as small as possible, the other of height $h-2$, each themselves minimal; so $N(h)=N(h-1)+N(h-2)+1$ with $N(0)=1$, $N(1)=2$. Adding one to both sides gives the Fibonacci recurrence for $N(h)+1$, and the initial values fix $N(h)=F_{h+3}-1$. Since $F_k\ge\varphi^{k-2}$ (more precisely $F_k>\varphi^k/\sqrt5-1$), an AVL tree with $n$ nodes has height $h$ with $n\ge F_{h+3}-1$, which solves to

```math
h< \log_\varphi(n+2)+\log_\varphi\sqrt5-3\approx1.4405\log_2(n+2)-1.3277.
```

(Knuth states it as $1.4405\log_2(n+2)-0.3277$ because he counts levels, one more than the height used here.) The minimal trees, called Fibonacci trees, attain the bound: AVL trees are at most about 44% taller than perfectly balanced ones.

**Red–black trees.** The rules are: every node is red or black, the root and the empty leaves are black, a red node has black children, and every path from a node to an empty leaf has the same number of black nodes (the node's **black height** $bh$). *Claim:* a subtree whose root has black height $bh$ contains at least $2^{bh}-1$ internal nodes. By induction on height: each child has black height at least $bh-1$, so the subtree has at least $2(2^{bh-1}-1)+1=2^{bh}-1$ nodes. Because red nodes have black children, at least half the nodes on any root-to-leaf path are black, so the height $h$ satisfies $bh\ge h/2$ and $n\ge2^{h/2}-1$: $h\le2\log_2(n+1)$. The rules have a simpler reading: merging every red node into its black parent turns the tree into a **2–3–4 tree** (nodes with one to three keys and two to four children) whose leaves are all at the same depth, the black height. Red–black insertion and deletion are 2–3–4 tree node splits and merges expressed with rotations and colour flips, which is how to remember their cases; left-leaning red–black trees (Sedgewick, 2008) restrict the encoding to 2–3 trees and halve the number of cases. Red–black trees rebalance with $O(1)$ rotations per update (amortised $O(1)$ colour changes), which is why libraries prefer them to AVL trees for update-heavy workloads, while AVL trees, being shallower, are slightly faster for lookups.

```python
import math, random

def t124_min_avl_nodes(h):
    """Fewest nodes in an AVL tree of height h (a single node has height 0)."""
    a, b = 1, 2                                 # heights 0 and 1
    if h == 0:
        return 1
    for _ in range(h - 1):
        a, b = b, a + b + 1
    return b

t124_fib = [0, 1]
while len(t124_fib) < 60:
    t124_fib.append(t124_fib[-1] + t124_fib[-2])
for t124_h in range(0, 40):
    n = t124_min_avl_nodes(t124_h)
    assert n == t124_fib[t124_h + 3] - 1
    assert t124_h < 1.4405 * math.log2(n + 2) - 1.3277
print('minimum AVL sizes are F(h+3) - 1 and every height satisfies h < 1.4405 log2(n+2) - 1.3277 (h < 40)')
for t124_h in (10, 20, 30):
    n = t124_min_avl_nodes(t124_h)
    print(f'  height {t124_h}: at least {n:,} nodes; a perfectly balanced tree of that size has height {int(math.log2(n))}')
```

The minimum AVL sizes match $F_{h+3}-1$ and satisfy the height bound for every height below 40. A height-30 AVL tree must have at least 3,524,577 nodes, a size whose perfectly balanced tree has height 21: the ratio 30/21 is the 1.44 factor at work.

### Randomised balance: skip lists and treaps

**Skip lists.** Each element is promoted to the next level with probability $p$ (here $\frac12$). Analyse a search **backwards**, from the bottom-level node where it ends, retracing the path up and to the left. At each node, the path came from above if the node was promoted (probability $p$) and from the left otherwise; so the number of leftward steps between two upward steps is geometric with mean $(1-p)/p$, and the path climbs one level per $1/p$ steps on average. Climbing to level $L=\log_{1/p}n$, above which the expected number of nodes per level is at most one, takes $L/p$ expected steps, and the levels above $L$ add $O(1)$ in expectation, because the number of nodes at level $L+j$ is at most $np^{L+j}=p^j$ in expectation. The expected search cost is therefore $\frac1p\log_{1/p}n+O(1)$, which is $2\log_2n+O(1)$ for $p=\frac12$, and the height is $O(\log n)$ with high probability, since a given element reaches level $c\log_2n$ with probability $n^{-c}$. Skip lists are popular in concurrent settings (Java's `ConcurrentSkipListMap`, the memtables of several LSM stores) because insertions change only local pointers and need no rebalancing.

**Treaps.** A treap with independent uniform priorities has exactly the shape of the BST obtained by inserting its keys in decreasing priority order, a uniformly random insertion order. Its expected node depth is therefore $2(1+1/n)H_n-4\approx2\ln n$ (Chapter 114), its expected height $O(\log n)$, and each split or merge follows one root-to-leaf path. The randomness is in the structure, not in the input, so no input order is bad, which is the same guarantee randomised quicksort gives.

### Splay trees: logarithmic amortised cost with no balance information

A **splay tree** (Sleator and Tarjan, 1985) is a plain BST that, after each access, rotates the accessed node $x$ to the root by **splaying**: while $x$ is not the root, if $x$ and its parent $p$ are both left children (or both right), rotate $p$ then $x$ (**zig-zig**); if one is a left child and the other a right child, rotate $x$ twice (**zig-zag**); if $p$ is the root, rotate $x$ once (**zig**). A single access can cost $\Theta(n)$, but every sequence of $m$ accesses costs $O((m+n)\log n)$.

*Potential.* Let $s(v)$ be the number of nodes in the subtree of $v$, $r(v)=\log_2s(v)$ its **rank**, and $\Phi=\sum_vr(v)$. *Access lemma.* The amortised cost (rotations plus change in $\Phi$) of splaying $x$ in a tree with root $t$ is at most $3(r(t)-r(x))+1$.

*Proof.* Write $r$ and $r'$ for ranks before and after one step. In a **zig-zig** step with parent $p$ and grandparent $g$, only $x$, $p$ and $g$ change rank, $r'(x)=r(g)$, and the step costs 2 rotations, so its amortised cost is $2+r'(p)+r'(g)-r(p)-r(x)\le2+r'(x)+r'(g)-2r(x)$, using $r'(p)\le r'(x)$ and $r(p)\ge r(x)$. After the step, the old subtree of $x$ and the new subtree of $g$ are disjoint parts of the new subtree of $x$, so $s(x)+s'(g)\le s'(x)$; by concavity of the logarithm, $r(x)+r'(g)\le2r'(x)-2$ (the sum of logs of two numbers with a given sum is largest when they are equal, at $`2\log_2(s'(x)/2)`$). Substituting $2\le2r'(x)-r(x)-r'(g)$ gives an amortised cost at most $3(r'(x)-r(x))$. A **zig-zag** step is bounded by $2(r'(x)-r(x))$ by the same argument, and the single **zig** at the end by $1+r'(x)-r(x)\le1+3(r'(x)-r(x))$. Summing over the steps, the rank differences telescope from $r(x)$ to $r(t)$, and only the final zig contributes the $+1$. $\square$

Since $r(t)=\log_2n$ and $r(x)\ge0$, an access costs at most $3\log_2n+1$ amortised rotations, and the potential is between 0 and $n\log_2n$, so $m$ accesses cost at most $m(3\log_2n+1)+n\log_2n$ rotations in total. Choosing other node weights in the same proof gives stronger results: splay trees are within a constant factor of the best static BST for any access frequencies (**static optimality**), and accessing a recently used key is cheap (**working-set** property). Accessing all keys in order costs $O(n)$ in total (Tarjan's sequential access theorem). Whether splay trees are within a constant factor of every dynamic BST algorithm, the **dynamic optimality conjecture**, has been open since 1985; Tango trees (Demaine, Harmon, Iacono and Pătraşcu, 2004) are $O(\log\log n)$-competitive.

```python
class t124_SkipList:
    def __init__(self, rng, p=0.5, max_level=32):
        self.rng, self.p, self.max_level = rng, p, max_level
        self.head = [None] * max_level         # forward pointers of the header; nodes are [key, forwards]
        self.level = 1
    def insert(self, key):
        update, node = [None] * self.max_level, None
        forward = self.head
        for lv in range(self.level - 1, -1, -1):
            while forward[lv] is not None and forward[lv][0] < key:
                forward = forward[lv][1]
            update[lv] = forward
        lv = 1
        while lv < self.max_level and self.rng.random() < self.p:
            lv += 1
        for i in range(self.level, lv):
            update[i] = self.head
        self.level = max(self.level, lv)
        new = [key, [None] * lv]
        for i in range(lv):
            new[1][i], update[i][i] = update[i][i], new
    def search_steps(self, key):
        steps, forward = 0, self.head
        for lv in range(self.level - 1, -1, -1):
            while forward[lv] is not None and forward[lv][0] < key:
                forward = forward[lv][1]
                steps += 1
            steps += 1                          # the comparison that stops the level, then drop down
        return steps

t124_rng = random.Random(124)
for t124_n in (1000, 10000, 100000):
    sl = t124_SkipList(t124_rng)
    keys = t124_rng.sample(range(10 * t124_n), t124_n)
    for k in keys:
        sl.insert(k)
    queries = [t124_rng.choice(keys) for _ in range(2000)]
    mean = sum(sl.search_steps(q) for q in queries) / len(queries)
    print(f'skip list n={t124_n:>6}: mean search cost {mean:.1f} steps, levels {sl.level}; '
          f'2 log2 n = {2 * math.log2(t124_n):.1f}')
class t124_Splay:
    """Splay tree on dicts; counts rotations."""
    def __init__(self, keys):
        self.left, self.right, self.parent = {}, {}, {}
        self.root, self.rotations = None, 0
        prev = None
        for k in sorted(keys):                  # build a left path (worst initial shape): each new key is the root
            if prev is not None:
                self.left[k], self.parent[prev] = prev, k
            self.parent[k] = None
            prev = k
        self.root = prev
    def _rotate(self, x):
        p, g = self.parent[x], self.parent[self.parent[x]]
        if self.left.get(p) == x:
            b = self.right.get(x)
            self.left[p] = b; self.right[x] = p
        else:
            b = self.left.get(x)
            self.right[p] = b; self.left[x] = p
        if b is not None:
            self.parent[b] = p
        self.parent[p], self.parent[x] = x, g
        if g is None:
            self.root = x
        elif self.left.get(g) == p:
            self.left[g] = x
        else:
            self.right[g] = x
        self.rotations += 1
    def access(self, key):                      # the key is known to be present
        x = key
        while self.parent[x] is not None:
            p = self.parent[x]
            g = self.parent[p]
            if g is not None:
                zigzig = (self.left.get(g) == p) == (self.left.get(p) == x)
                self._rotate(p if zigzig else x)   # zig-zig rotates the parent first
            self._rotate(x)

for t124_n in (1000, 10000):
    for name, order in (('sequential', list(range(t124_n))),
                        ('random', [t124_rng.randrange(t124_n) for _ in range(t124_n)])):
        tree = t124_Splay(range(t124_n))
        tree.rotations = 0
        for k in order:
            tree.access(k)
        bound = t124_n * (3 * math.log2(t124_n) + 1) + t124_n * math.log2(t124_n)
        assert tree.rotations <= bound
        print(f'splay n={t124_n:>5} {name:10s}: {tree.rotations / t124_n:.2f} rotations per access '
              f'(3 log2 n + 1 = {3 * math.log2(t124_n) + 1:.1f})')
```

Skip-list searches cost 22.4, 29.8 and 37.2 steps on average for $n=10^3$, $10^4$ and $10^5$ (counting the drop at each level), tracking $2\log_2n$ (19.9, 26.6 and 33.2) plus a constant, as the backwards analysis predicts. Starting from a path, the worst initial shape, splay trees used 4.4 rotations per access for sequential access, independent of $n$ as the sequential access theorem predicts, and 12.6 and 18.0 per access for random access at $n=10^3$ and $10^4$, below the amortised bound $3\log_2n+1$ (30.9 and 40.9); the total for every run is within the proven bound.

### Mo's block size, and a lower bound for range sums

**Mo's algorithm.** Sorting $q$ offline queries on an array of length $n$ by (block of the left end, right end) with blocks of size $B$ moves the right pointer at most $n$ within each block of left ends, $n\cdot n/B$ in total, and the left pointer at most $B$ per query (plus $n$ when passing between blocks), $qB+n$ in total. The total $qB+n^2/B$ is minimised at $B=n/\sqrt q$, giving $O(n\sqrt q)$ pointer moves, each an $O(1)$ add or remove for the aggregates Mo's algorithm is used for. The common choice $B=\sqrt n$ is optimal only when $q\approx n$. Alternating the direction of the right-end order between consecutive blocks roughly halves the right pointer's travel in practice, and Hilbert-curve orders do better still.

**A lower bound.** Fenwick and segment trees support point updates and prefix sums in $O(\log n)$. Pătraşcu and Demaine (STOC 2004) proved this optimal in the **cell-probe model**, which charges only memory accesses and so covers every data structure: any structure for dynamic prefix sums over $n$ elements with words of $\Theta(\log n)$ bits needs $\Omega(\log n)$ amortised time per operation, and more precisely updates and queries trade off as $t_u\log(t_q/t_u)=\Omega(\log n)$ and symmetrically. So no clever structure can make both updates and queries constant time, and making one faster makes the other slower in a precisely known way.

```python
def t124_mo_moves(n, queries, block):
    order = sorted(range(len(queries)), key=lambda i: (queries[i][0] // block, queries[i][1]))
    left, right, moves = 0, -1, 0
    for i in order:
        l, r = queries[i]
        moves += abs(left - l) + abs(right - r)
        left, right = l, r
    return moves

t124_n, t124_q = 100_000, 10_000
t124_queries = [tuple(sorted((t124_rng.randrange(t124_n), t124_rng.randrange(t124_n)))) for _ in range(t124_q)]
for t124_block in (100, int(t124_n / t124_q ** 0.5), 10_000):
    moves = t124_mo_moves(t124_n, t124_queries, t124_block)
    bound = t124_q * t124_block + t124_n * (t124_n // t124_block + 1)
    print(f'Mo block {t124_block:>6}: {moves:,} pointer moves (bound qB + n(n/B + 1) = {bound:,})')
t124_unsorted = sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(t124_queries, t124_queries[1:]))
print(f'queries in input order: {t124_unsorted:,} pointer moves')
```

On $10^5$ positions with $10^4$ random queries, Mo's order needed 81.8 million pointer moves with blocks of 100, 13.1 million with the optimal $B=n/\sqrt q=1{,}000$ and 33.6 million with blocks of 10,000, each below the bound $qB+n(n/B+1)$, against 531 million in input order.

## Choosing a structure

The choice follows from the operations required and the algebra of the aggregate.

| Need | Structure | Query | Update | Requirement |
|---|---|---|---|---|
| range aggregate, no updates | prefix sums | $O(1)$ | rebuild $O(n)$ | invertible operation |
| range min/max/gcd, no updates | sparse table | $O(1)$ | rebuild $O(n\log n)$ | idempotent operation |
| range sum, point updates | Fenwick tree | $O(\log n)$ | $O(\log n)$ | invertible operation |
| range sum, range updates | two Fenwick trees or lazy segment tree | $O(\log n)$ | $O(\log n)$ | |
| any associative aggregate, point updates | iterative segment tree | $O(\log n)$ | $O(\log n)$ | associative, identity |
| range updates and range queries in general | lazy segment tree | $O(\log n)$ | $O(\log n)$ | tags compose and act on aggregates |
| ordered set with rank and selection | order-statistic tree, treap, `SortedList`, Fenwick over values | $O(\log n)$ | $O(\log n)$ | values known (Fenwick) or comparable |
| offline range queries, non-mergeable aggregate | Mo's algorithm | amortized | | add/remove one element |
| huge sparse index range | dynamic segment tree or compression | $O(\log C)$ | $O(\log C)$ | |

## Common bugs

Most failures with these structures are not conceptual. **Fenwick indexing**: the tree is one-based, because $\mathrm{low}(0)=0$ and an update loop starting at index 0 never advances; shift indices by one at the interface. **Assignment versus addition**: a Fenwick update adds; assigning requires the difference from a stored copy. **Neutral element**: the identity of a minimum tree is $+\infty$, not 0. **Lazy tag order**: pushing before descending, and composing an assignment with a later addition correctly. **Compression**: deduplicate values before ranking, and include query thresholds that are not array values (reverse pairs). **Half-open intervals**: decide once whether ranges are $[l,r)$ or $[l,r]$ and convert at the interface; mixed conventions produce off-by-one errors in the partial blocks of square-root decomposition and in sparse-table queries. **Offline order**: store each query's original index. **Recursion depth**: recursive segment trees have depth $\log n$, which is safe, but recursive treap operations have expected depth $O(\log n)$ and worst-case depth $n$ with bad random numbers, so a fixed seed is appropriate for reproducible tests and a proper random source for production.

## Implementation laboratory

The laboratory implements each structure and checks it against a naive array under random operations, including negative values, repeated values, and ranges of every length.

```python
import random, bisect, math, itertools
from collections import defaultdict

rng = random.Random(124)

class Fenwick:
    def __init__(self, n):
        self.n = n; self.t = [0] * (n + 1)
    @classmethod
    def build(cls, a):                       # a is 0-based; O(n)
        f = cls(len(a))
        for i, v in enumerate(a, 1):
            f.t[i] += v
            j = i + (i & -i)
            if j <= f.n:
                f.t[j] += f.t[i]
        return f
    def add(self, i, d):                     # 1-based
        if not 1 <= i <= self.n:
            raise IndexError("Fenwick update index is outside 1..n")
        while i <= self.n:
            self.t[i] += d; i += i & -i
    def prefix(self, i):
        if not 0 <= i <= self.n:
            raise IndexError("Fenwick prefix endpoint is outside 0..n")
        s = 0
        while i > 0:
            s += self.t[i]; i -= i & -i
        return s
    def range(self, l, r):                   # sum of a[l..r], 1-based inclusive
        return self.prefix(r) - self.prefix(l - 1)
    def lower_bound(self, k):                # first matching index, or n + 1
        if k <= 0:
            raise ValueError("rank must be positive")
        pos, step = 0, 1 << self.n.bit_length()
        while step:
            if pos + step <= self.n and self.t[pos + step] < k:
                pos += step; k -= self.t[pos]
            step >>= 1
        return pos + 1

rank_tree = Fenwick.build([2, 0, 3, 1])
assert rank_tree.lower_bound(3) == 3
assert rank_tree.lower_bound(7) == 5
for bad_index in (-1, 0, 5):
    try:
        rank_tree.add(bad_index, 1)
    except IndexError:
        pass
    else:
        raise AssertionError("invalid Fenwick update index")

class RangeFenwick:                          # range add, range sum
    def __init__(self, n):
        self.b1, self.b2 = Fenwick(n), Fenwick(n)
    def add(self, l, r, v):                  # 1-based inclusive
        self.b1.add(l, v); self.b2.add(l, v * l)
        if r + 1 <= self.b1.n:
            self.b1.add(r + 1, -v); self.b2.add(r + 1, -v * (r + 1))
    def prefix(self, x):
        return (x + 1) * self.b1.prefix(x) - self.b2.prefix(x)
    def range(self, l, r):
        return self.prefix(r) - self.prefix(l - 1)

for trial in range(200):
    n = rng.randint(1, 40)
    a = [rng.randint(-50, 50) for _ in range(n)]
    f = Fenwick.build(a); g = Fenwick(n)
    for i, v in enumerate(a, 1):
        g.add(i, v)
    assert f.t == g.t
    rf = RangeFenwick(n)
    for i, v in enumerate(a, 1):
        rf.add(i, i, v)
    for _ in range(100):
        l = rng.randint(1, n); r = rng.randint(l, n)
        if rng.random() < 0.5:
            i, d = rng.randint(1, n), rng.randint(-20, 20)
            a[i - 1] += d; f.add(i, d); rf.add(i, i, d)
        else:
            v = rng.randint(-5, 5)
            for k in range(l - 1, r):
                a[k] += v
            for k in range(l, r + 1):
                f.add(k, v)
            rf.add(l, r, v)
        l = rng.randint(1, n); r = rng.randint(l, n)
        assert f.range(l, r) == rf.range(l, r) == sum(a[l - 1:r])

# Order statistics with a Fenwick tree of counts.
for _ in range(100):
    m = 60; cnt = Fenwick(m); bag = []
    for _ in range(80):
        if bag and rng.random() < 0.3:
            v = bag.pop(rng.randrange(len(bag))); cnt.add(v, -1)
        else:
            v = rng.randint(1, m); bag.append(v); cnt.add(v, 1)
        if bag:
            k = rng.randint(1, len(bag))
            assert cnt.lower_bound(k) == sorted(bag)[k - 1]

# 2D Fenwick tree.
class Fenwick2D:
    def __init__(self, n, m):
        self.n, self.m = n, m; self.t = [[0] * (m + 1) for _ in range(n + 1)]
    def add(self, x, y, d):
        i = x
        while i <= self.n:
            j = y
            while j <= self.m:
                self.t[i][j] += d; j += j & -j
            i += i & -i
    def prefix(self, x, y):
        s, i = 0, x
        while i > 0:
            j = y
            while j > 0:
                s += self.t[i][j]; j -= j & -j
            i -= i & -i
        return s
    def rect(self, x1, y1, x2, y2):
        return (self.prefix(x2, y2) - self.prefix(x1 - 1, y2)
                - self.prefix(x2, y1 - 1) + self.prefix(x1 - 1, y1 - 1))
n, m = 9, 7; grid = [[0] * (m + 1) for _ in range(n + 1)]; f2 = Fenwick2D(n, m)
for _ in range(500):
    x, y, d = rng.randint(1, n), rng.randint(1, m), rng.randint(-9, 9)
    grid[x][y] += d; f2.add(x, y, d)
    x1, x2 = sorted((rng.randint(1, n), rng.randint(1, n))); y1, y2 = sorted((rng.randint(1, m), rng.randint(1, m)))
    assert f2.rect(x1, y1, x2, y2) == sum(grid[i][j] for i in range(x1, x2 + 1) for j in range(y1, y2 + 1))
print("Fenwick (build, range update, order statistics, 2D) checks pass")
```

Counting with compression: inversions, smaller elements after self, and reverse pairs, against quadratic brute force:

```python
def compress(values):
    s = sorted(set(values))
    return {v: i + 1 for i, v in enumerate(s)}, len(s)

def inversions(a):
    rank, m = compress(a); f = Fenwick(m); total = 0
    for seen, x in enumerate(a):
        total += seen - f.prefix(rank[x]); f.add(rank[x], 1)
    return total

def count_smaller_after(a):
    rank, m = compress(a); f = Fenwick(m); out = [0] * len(a)
    for i in range(len(a) - 1, -1, -1):
        out[i] = f.prefix(rank[a[i]] - 1); f.add(rank[a[i]], 1)
    return out

def reverse_pairs(a):
    rank, m = compress(a + [2 * x for x in a]); f = Fenwick(m); total = 0
    for seen, x in enumerate(a):
        total += seen - f.prefix(rank[2 * x]); f.add(rank[x], 1)
    return total

for _ in range(400):
    a = [rng.randint(-15, 15) for _ in range(rng.randint(0, 25))]
    n = len(a)
    assert inversions(a) == sum(a[i] > a[j] for i in range(n) for j in range(i + 1, n))
    assert count_smaller_after(a) == [sum(a[j] < a[i] for j in range(i + 1, n)) for i in range(n)]
    assert reverse_pairs(a) == sum(a[i] > 2 * a[j] for i in range(n) for j in range(i + 1, n))
print("compression-based counting checks pass")
```

Segment trees: the iterative tree with a non-commutative aggregate (maximum subarray sum), and a recursive lazy tree supporting range assignment and range addition with sum and minimum queries:

```python
NEG = float("-inf")
def leaf(v):
    return (v, v, v, v)                          # total, prefix, suffix, best
IDENT = (0, NEG, NEG, NEG)
def combine(L, R):
    if L is IDENT: return R
    if R is IDENT: return L
    return (L[0] + R[0], max(L[1], L[0] + R[1]), max(R[2], R[0] + L[2]), max(L[3], R[3], L[2] + R[1]))

class SegTree:
    def __init__(self, a):
        self.n = len(a); self.t = [IDENT] * (2 * self.n)
        for i, v in enumerate(a):
            self.t[self.n + i] = leaf(v)
        for v in range(self.n - 1, 0, -1):
            self.t[v] = combine(self.t[2 * v], self.t[2 * v + 1])
    def update(self, i, v):
        i += self.n; self.t[i] = leaf(v); i >>= 1
        while i:
            self.t[i] = combine(self.t[2 * i], self.t[2 * i + 1]); i >>= 1
    def query(self, l, r):                       # [l, r)
        resl = resr = IDENT; l += self.n; r += self.n
        while l < r:
            if l & 1: resl = combine(resl, self.t[l]); l += 1
            if r & 1: r -= 1; resr = combine(self.t[r], resr)
            l >>= 1; r >>= 1
        return combine(resl, resr)

def kadane(xs):
    best, cur = NEG, NEG
    for x in xs:
        cur = x if cur == NEG else max(x, cur + x); best = max(best, cur)
    return best

for _ in range(100):
    a = [rng.randint(-10, 10) for _ in range(rng.randint(1, 30))]
    st = SegTree(a)
    for _ in range(60):
        if rng.random() < 0.4:
            i = rng.randrange(len(a)); a[i] = rng.randint(-10, 10); st.update(i, a[i])
        l = rng.randrange(len(a)); r = rng.randint(l + 1, len(a))
        assert st.query(l, r)[3] == kadane(a[l:r]) and st.query(l, r)[0] == sum(a[l:r])

class LazyTree:
    """Range assign, range add; range sum and range min. Tags: (assign or None, add)."""
    def __init__(self, a):
        self.n = len(a); size = 4 * self.n
        self.sm = [0] * size; self.mn = [0] * size; self.asg = [None] * size; self.ad = [0] * size
        self._build(1, 0, self.n, a)
    def _build(self, v, l, r, a):
        if r - l == 1:
            self.sm[v] = self.mn[v] = a[l]; return
        m = (l + r) // 2
        self._build(2 * v, l, m, a); self._build(2 * v + 1, m, r, a); self._pull(v)
    def _pull(self, v):
        self.sm[v] = self.sm[2 * v] + self.sm[2 * v + 1]; self.mn[v] = min(self.mn[2 * v], self.mn[2 * v + 1])
    def _apply(self, v, l, r, asg, ad):
        if asg is not None:                  # assignment overrides everything pending below
            self.sm[v] = asg * (r - l); self.mn[v] = asg; self.asg[v] = asg; self.ad[v] = 0
        if ad:
            self.sm[v] += ad * (r - l); self.mn[v] += ad; self.ad[v] += ad
    def _push(self, v, l, r):
        m = (l + r) // 2
        for c, cl, cr in ((2 * v, l, m), (2 * v + 1, m, r)):
            self._apply(c, cl, cr, self.asg[v], self.ad[v])
        self.asg[v] = None; self.ad[v] = 0
    def update(self, ql, qr, asg=None, ad=0, v=1, l=0, r=None):
        if r is None: r = self.n
        if qr <= l or r <= ql: return
        if ql <= l and r <= qr:
            self._apply(v, l, r, asg, ad); return
        self._push(v, l, r); m = (l + r) // 2
        self.update(ql, qr, asg, ad, 2 * v, l, m); self.update(ql, qr, asg, ad, 2 * v + 1, m, r); self._pull(v)
    def query(self, ql, qr, v=1, l=0, r=None):
        if r is None: r = self.n
        if qr <= l or r <= ql: return 0, float("inf")
        if ql <= l and r <= qr: return self.sm[v], self.mn[v]
        self._push(v, l, r); m = (l + r) // 2
        s1, m1 = self.query(ql, qr, 2 * v, l, m); s2, m2 = self.query(ql, qr, 2 * v + 1, m, r)
        return s1 + s2, min(m1, m2)

for _ in range(150):
    a = [rng.randint(-20, 20) for _ in range(rng.randint(1, 35))]
    lt = LazyTree(a)
    for _ in range(80):
        l = rng.randrange(len(a)); r = rng.randint(l + 1, len(a))
        if rng.random() < 0.5:
            v = rng.randint(-9, 9)
            if rng.random() < 0.5:
                lt.update(l, r, asg=v)
                for k in range(l, r): a[k] = v
            else:
                lt.update(l, r, ad=v)
                for k in range(l, r): a[k] += v
        l = rng.randrange(len(a)); r = rng.randint(l + 1, len(a))
        assert lt.query(l, r) == (sum(a[l:r]), min(a[l:r]))
print("segment tree (non-commutative, lazy assign+add) checks pass")
```

Sparse tables, square-root decomposition and Mo's algorithm, and the offline distinct-count method:

```python
class SparseTable:
    def __init__(self, a, op=min):
        self.op = op; self.sp = [list(a)]; k = 1
        while (1 << k) <= len(a):
            prev = self.sp[-1]; half = 1 << (k - 1)
            self.sp.append([op(prev[i], prev[i + half]) for i in range(len(a) - (1 << k) + 1)]); k += 1
    def query(self, l, r):                       # [l, r), l < r
        k = (r - l).bit_length() - 1
        return self.op(self.sp[k][l], self.sp[k][r - (1 << k)])

for _ in range(200):
    a = [rng.randint(-100, 100) for _ in range(rng.randint(1, 50))]
    smin, smax, sg = SparseTable(a, min), SparseTable(a, max), SparseTable([abs(x) for x in a], math.gcd)
    for _ in range(40):
        l = rng.randrange(len(a)); r = rng.randint(l + 1, len(a))
        assert smin.query(l, r) == min(a[l:r]) and smax.query(l, r) == max(a[l:r])
        g = 0
        for x in a[l:r]: g = math.gcd(g, abs(x))
        assert sg.query(l, r) == g

def mo_distinct(a, queries):
    n, q = len(a), len(queries)
    block = max(1, int(n / max(1, math.sqrt(q))))
    order = sorted(range(q), key=lambda i: (queries[i][0] // block, queries[i][1]))
    cnt = defaultdict(int); distinct = 0; L = R = 0; ans = [0] * q; moves = 0
    for i in order:
        l, r = queries[i]
        while R < r: cnt[a[R]] += 1; distinct += cnt[a[R]] == 1; R += 1; moves += 1
        while L > l: L -= 1; cnt[a[L]] += 1; distinct += cnt[a[L]] == 1; moves += 1
        while R > r: R -= 1; cnt[a[R]] -= 1; distinct -= cnt[a[R]] == 0; moves += 1
        while L < l: cnt[a[L]] -= 1; distinct -= cnt[a[L]] == 0; L += 1; moves += 1
        ans[i] = distinct
    return ans, moves

def offline_distinct(a, queries):
    """Sort queries by right end; keep a 1 at the last occurrence of each value."""
    f = Fenwick(len(a)); last = {}; ans = [0] * len(queries); j = 0
    order = sorted(range(len(queries)), key=lambda i: queries[i][1])
    for i in order:
        l, r = queries[i]                       # [l, r)
        while j < r:
            if a[j] in last: f.add(last[a[j]] + 1, -1)
            last[a[j]] = j; f.add(j + 1, 1); j += 1
        ans[i] = f.range(l + 1, r)
    return ans

for _ in range(60):
    n = rng.randint(1, 200); a = [rng.randint(1, 15) for _ in range(n)]
    qs = []
    for _ in range(rng.randint(1, 200)):
        l = rng.randrange(n); qs.append((l, rng.randint(l + 1, n)))
    want = [len(set(a[l:r])) for l, r in qs]
    got, moves = mo_distinct(a, qs)
    assert got == want == offline_distinct(a, qs)
    assert moves <= 3 * n * math.sqrt(len(qs)) + 2 * n + len(qs) * 2
print("sparse table, Mo's algorithm and offline distinct-count checks pass")
```

Ordered sets: a treap with split and merge and subtree sizes, a skip list, and a bucketed sorted list, each checked against a sorted Python list under random insertions, deletions, rank and selection queries; the treap's height is recorded to compare with the $2\ln n$ expectation:

```python
class TNode:
    __slots__ = ("key", "pri", "left", "right", "size")
    def __init__(self, key):
        self.key, self.pri, self.left, self.right, self.size = key, rng.random(), None, None, 1
def sz(t): return t.size if t else 0
def upd(t): t.size = 1 + sz(t.left) + sz(t.right); return t
def split(t, k):                     # (< k, >= k)
    if t is None: return None, None
    if t.key < k:
        a, b = split(t.right, k); t.right = a; return upd(t), b
    a, b = split(t.left, k); t.left = b; return a, upd(t)
def merge(a, b):
    if a is None or b is None: return a or b
    if a.pri > b.pri:
        a.right = merge(a.right, b); return upd(a)
    b.left = merge(a, b.left); return upd(b)
class Treap:
    def __init__(self): self.root = None
    def insert(self, k):
        a, b = split(self.root, k); self.root = merge(merge(a, TNode(k)), b)
    def erase_one(self, k):
        a, b = split(self.root, k); m, c = split(b, k + 1)   # integer keys
        if m: m = merge(m.left, m.right)
        self.root = merge(merge(a, m), c)
    def rank(self, k):               # number of keys < k
        t, r = self.root, 0
        while t:
            if t.key < k: r += sz(t.left) + 1; t = t.right
            else: t = t.left
        return r
    def kth(self, i):                # 0-based
        t = self.root
        while True:
            if i < sz(t.left): t = t.left
            elif i == sz(t.left): return t.key
            else: i -= sz(t.left) + 1; t = t.right
    def height(self):
        def h(t): return 0 if t is None else 1 + max(h(t.left), h(t.right))
        return h(self.root)

class SkipList:
    MAXL = 20
    class N:
        __slots__ = ("key", "nxt")
        def __init__(self, key, lvl): self.key, self.nxt = key, [None] * lvl
    def __init__(self): self.head = self.N(None, self.MAXL); self.level = 1
    def _path(self, k):
        upd, x = [None] * self.MAXL, self.head
        for i in reversed(range(self.level)):
            while x.nxt[i] and x.nxt[i].key < k: x = x.nxt[i]
            upd[i] = x
        return upd
    def insert(self, k):
        lvl = 1
        while lvl < self.MAXL and rng.random() < 0.5: lvl += 1
        upd = self._path(k)
        for i in range(self.level, lvl): upd[i] = self.head
        self.level = max(self.level, lvl); node = self.N(k, lvl)
        for i in range(lvl): node.nxt[i] = upd[i].nxt[i]; upd[i].nxt[i] = node
    def erase_one(self, k):
        upd = self._path(k); x = upd[0].nxt[0]
        if x is None or x.key != k: return False
        for i in range(len(x.nxt)): upd[i].nxt[i] = x.nxt[i]
        return True
    def contains(self, k):
        x = self._path(k)[0].nxt[0]; return x is not None and x.key == k
    def items(self):
        out, x = [], self.head.nxt[0]
        while x: out.append(x.key); x = x.nxt[0]
        return out

class BucketList:
    """Sorted multiset as a list of sorted buckets of bounded size (the SortedList idea)."""
    LOAD = 32
    def __init__(self): self.b = []
    def insert(self, x):
        if not self.b: self.b.append([x]); return
        i = min(bisect.bisect_left([bk[-1] for bk in self.b], x), len(self.b) - 1)
        bisect.insort(self.b[i], x)
        if len(self.b[i]) > 2 * self.LOAD:
            bk = self.b[i]; self.b[i:i + 1] = [bk[:self.LOAD], bk[self.LOAD:]]
    def erase_one(self, x):
        for i, bk in enumerate(self.b):
            if bk[-1] >= x:
                j = bisect.bisect_left(bk, x)
                if j < len(bk) and bk[j] == x:
                    bk.pop(j)
                    if not bk: self.b.pop(i)
                    return True
                return False
        return False
    def kth(self, k):
        for bk in self.b:
            if k < len(bk): return bk[k]
            k -= len(bk)
        raise IndexError

for _ in range(30):
    tr, sl, bl, ref = Treap(), SkipList(), BucketList(), []
    for _ in range(600):
        if ref and rng.random() < 0.35:
            x = rng.choice(ref); ref.remove(x)
            tr.erase_one(x); assert sl.erase_one(x) and bl.erase_one(x)
        else:
            x = rng.randint(0, 300); bisect.insort(ref, x); tr.insert(x); sl.insert(x); bl.insert(x)
        if ref:
            i = rng.randrange(len(ref)); y = rng.randint(-5, 305)
            assert tr.kth(i) == ref[i] == bl.kth(i) and tr.rank(y) == bisect.bisect_left(ref, y)
            assert sl.contains(y) == (y in ref)
    assert sl.items() == ref

heights = []
for n in (1000, 4000, 16000):
    t = Treap()
    for k in range(n):                       # sorted insertion: worst case for a plain BST
        t.insert(k)
    heights.append((n, t.height(), round(2 * math.log(n), 1)))
print("ordered-set checks pass; treap heights after sorted insertion (n, height, 2 ln n):", heights)
```

All checks pass in the recorded run. The treap heights after inserting $1{,}000$, $4{,}000$ and $16{,}000$ keys in sorted order, the input that turns a plain BST into a path, were 18, 26 and 33, against $2\ln n\approx13.8$, $16.6$ and $19.4$. The two numbers measure different things: $2\ln n$ is the expected depth of a typical node, while the height is the depth of the deepest node, whose expectation for random BSTs grows like $4.31\ln n$ with a negative lower-order correction ($-1.95\ln\ln n$), so heights between the two values are what the theory predicts at these sizes. Mo's algorithm stayed within the $O(n\sqrt q)$ movement bound on every random instance, and the offline Fenwick method gave identical distinct counts.

## Interview questions with model answers

**"Explain how a Fenwick tree works and why its operations are logarithmic."** Index $j$ stores the sum of the block of length $\mathrm{low}(j)$ ending at $j$. A prefix query walks $i\to i-\mathrm{low}(i)$, removing one set bit per step; an update walks $p\to p+\mathrm{low}(p)$, raising the lowest set bit each step. Both take at most $\log_2n+1$ steps.

**"When would you choose a segment tree over a Fenwick tree?"** When the operation is not invertible (range minimum or maximum with arbitrary updates), when range updates combine with non-sum queries (lazy propagation), or when the aggregate is a richer tuple (maximum subarray sum). Fenwick trees are shorter and faster for prefix-invertible aggregates.

**"Why can a sparse table answer range minimum in $O(1)$ but not range sum?"** Minimum is idempotent, so two overlapping power-of-two blocks covering the range give the right answer; for sums, the overlap would be counted twice.

**"How do you count, for each element, how many later elements are smaller?"** Compress values to ranks; scan from the right, query a Fenwick tree for the count of ranks below the current one, then insert it. $O(n\log n)$. Merge sort with index tracking is the alternative.

**"What does lazy propagation store, and what are the two rules you must define?"** A pending update per node, applied to the node's aggregate but not yet to its children. Define how a tag changes an aggregate (for a sum, add $v$ times the length) and how two tags compose (an assignment overrides earlier additions; additions add); push tags to children before descending.

**"Python has no TreeMap. What do you do when you need one?"** `sortedcontainers.SortedList` if allowed; otherwise `bisect` on a list when updates are few, a heap with lazy deletion when only extremes are queried, a Fenwick tree over compressed values when the universe of values is known, or a short treap.

**"Why is a treap balanced in expectation?"** Its shape is that of the BST built by inserting keys in decreasing priority order, a uniformly random order, so it is distributed as a random BST, the recursion tree of randomized quicksort, with expected node depth $O(\log n)$.

## Hard interview questions with worked answers

**Q1. "Design a structure over an array that supports: add $v$ to all elements in $[l,r]$, and return the sum over $[l,r]$. Do it with Fenwick trees only."** Represent the array by its difference array $d$. A range addition changes two entries of $d$. The prefix sum of the array is $(x+1)\sum_{k\le x}d_k-\sum_{k\le x}k\thinspace d_k$, so maintain two Fenwick trees, over $d_k$ and over $k\thinspace d_k$; each operation is four or two Fenwick operations, $O(\log n)$. Derive the identity by exchanging the order of summation, as in the main text; the laboratory's `RangeFenwick` checks it against direct updates.

```python
rf = RangeFenwick(6)
rf.add(2, 5, 3); rf.add(1, 3, -1)
assert [rf.range(i, i) for i in range(1, 7)] == [-1, 2, 2, 3, 3, 0] and rf.range(1, 6) == 9
```

**Q2. "Given an array, answer $10^5$ queries: how many distinct values lie in $a[l..r]$?"** Offline: sort queries by right endpoint; sweep the array, keeping a Fenwick tree with a 1 at the last occurrence of each value seen so far (when a value reappears, move its 1). After processing up to $r$, the answer for $[l,r]$ is the number of 1s in positions $l..r$, because each distinct value in the range is counted exactly once at its last occurrence up to $r$, which lies in the range if and only if the value occurs there. $O((n+q)\log n)$. Mo's algorithm also works in $O(n\sqrt q)$; an online version needs a persistent segment tree.

```python
assert offline_distinct([1, 2, 1, 3, 2, 2], [(0, 3), (1, 6), (2, 4), (5, 6)]) == [2, 3, 2, 1]
```

**Q3. "Maintain a dynamic multiset with insert, delete and 'return the median' in $O(\log n)$."** Two heaps with lazy deletion (Chapter 115) handle insertions and deletions of arbitrary elements if deletions are recorded in a counter and the heaps' sizes are tracked by valid elements. Alternatively, a Fenwick tree over compressed values (offline) or an order-statistic tree answers "$`k`$-th smallest" with $k=\lceil n/2\rceil$. Discussing both and the conditions (values known in advance for the Fenwick tree) is the expected answer.

```python
cnt = Fenwick(100); bag = []
for v in [5, 1, 9, 7, 3]:
    cnt.add(v, 1); bag.append(v)
cnt.add(9, -1); bag.remove(9)
assert cnt.lower_bound((len(bag) + 1) // 2) == sorted(bag)[(len(bag) - 1) // 2] == 3
```

**Q4. "Return the maximum subarray sum within $a[l..r]$, with point updates interleaved."** A segment tree whose nodes store (total, best prefix, best suffix, best). The combine rule takes the best crossing subarray as the left suffix plus the right prefix. Queries must combine nodes in left-to-right order, because the operation is not commutative; the iterative tree does this with separate left and right accumulators.

```python
st = SegTree([2, -5, 3, 4, -1, 2, -6, 5])
assert st.query(0, 8)[3] == 8 and st.query(4, 8)[3] == 5
st.update(6, 6)
assert st.query(0, 8)[3] == 19
```

**Q5. "The calendar must accept a booking only if no time is booked three times. Bookings arrive online with times up to $10^9$."** For moderate numbers of bookings, a sorted map of +1/−1 events with a sweep per booking costs $O(n)$ per booking. For many bookings, a dynamic segment tree over the time range with "range add" and "range maximum" checks whether $\max(\text{count over }[s,e))+1\le2$ before adding; each operation creates and visits $O(\log C)$ nodes with $C=10^9$. An offline variant compresses all endpoints first. The point is to recognize "range add, range max, online, huge coordinates."

```python
class DynSeg:
    """Range add / range max over [0, C) with nodes created on demand."""
    def __init__(self, C):
        self.C = C; self.mx = defaultdict(int); self.lz = defaultdict(int)
    def add(self, l, r, v, node=1, nl=0, nr=None):
        nr = self.C if nr is None else nr
        if r <= nl or nr <= l: return
        if l <= nl and nr <= r:
            self.mx[node] += v; self.lz[node] += v; return
        m = (nl + nr) // 2
        self.add(l, r, v, 2 * node, nl, m); self.add(l, r, v, 2 * node + 1, m, nr)
        self.mx[node] = self.lz[node] + max(self.mx[2 * node], self.mx[2 * node + 1])
    def max(self, l, r, node=1, nl=0, nr=None):
        nr = self.C if nr is None else nr
        if r <= nl or nr <= l: return float("-inf")
        if l <= nl and nr <= r: return self.mx[node]
        m = (nl + nr) // 2
        return self.lz[node] + max(self.max(l, r, 2 * node, nl, m), self.max(l, r, 2 * node + 1, m, nr))

def calendar(bookings, C=10**9):
    t, out = DynSeg(C), []
    for s, e in bookings:
        ok = t.max(s, e) + 1 <= 2
        if ok: t.add(s, e, 1)
        out.append(ok)
    return out
assert calendar([(10, 20), (50, 60), (10, 40), (5, 15), (5, 10), (25, 55)]) == [True, True, True, False, True, True]
for _ in range(100):
    bk = [(s, s + rng.randint(1, 8)) for s in (rng.randint(0, 30) for _ in range(12))]
    accepted, want = [], []
    for s, e in bk:
        ok = all(sum(1 for a, b in accepted if a <= x < b) + 1 <= 2 for x in range(s, e))
        if ok: accepted.append((s, e))
        want.append(ok)
    assert calendar(bk, 64) == want
```

## Exercises

**Exercise 124.1.** List the Fenwick indices visited by a prefix query at $i=22$ and by an update at $p=5$ when $n=32$.

*Solution.* Query: $22=10110_2\to20\ (10100_2)\to16\ (10000_2)\to0$; it sums $T[22]$ (block $(20,22]$), $T[20]$ (block $(16,20]$) and $T[16]$ (block $(0,16]$). Update: $5\to6\to8\to16\to32$.

```python
q, i = [], 22
while i: q.append(i); i -= i & -i
u, p = [], 5
while p <= 32: u.append(p); p += p & -p
assert q == [22, 20, 16] and u == [5, 6, 8, 16, 32]
```

**Exercise 124.2.** Prove that the $O(n)$ Fenwick build produces the same array as $n$ updates.

*Solution.* By induction on $j$ in increasing order: when index $j$ is processed, every index $i< j$ whose block lies inside $j$'s block has already added its complete block sum into its parent, and the parents of those indices form a chain ending at $j$ (each block of $j$'s child chain is covered exactly once). So $T[j]$ equals the sum of its block before being propagated to $j+\mathrm{low}(j)$. The laboratory compares both constructions on random arrays.

**Exercise 124.3.** Why must Fenwick indices start at 1? What happens with a 0-based update loop `while i < n: t[i] += d; i += i & -i` called with `i = 0`?

*Solution.* $\mathrm{low}(0)=0$, so the loop never advances and runs forever (and a query loop starting at 0 returns immediately). Shifting all indices by one at the interface avoids the problem.

**Exercise 124.4.** Show that a recursive segment tree query visits at most four nodes per level, and conclude that it visits $O(\log n)$ nodes.

*Solution.* At each level, the nodes intersecting the query range form a contiguous run. Nodes strictly inside the range whose parent is also inside are never visited (the parent returned). So the visited nodes at a level are children of at most two partially covered nodes of the previous level (those containing the endpoints), giving at most four. With $\lceil\log_2n\rceil+1$ levels, the total is $O(\log n)$.

**Exercise 124.5.** Define tags and their composition for a lazy segment tree supporting "multiply the range by $a$, then add $b$" (affine updates) with range-sum queries modulo a prime.

*Solution.* A tag is a pair $(a,b)$ meaning $x\mapsto ax+b$. Applied to a node of length $L$ with sum $S$: $S\mapsto aS+bL$. Composition, applying $(a_1,b_1)$ first and then $(a_2,b_2)$: $x\mapsto a_2(a_1x+b_1)+b_2$, the tag $(a_2a_1,\ a_2b_1+b_2)$. The identity tag is $(1,0)$. Order matters: composing in the wrong order is the typical bug.

```python
def compose(t1, t2):               # t1 first, then t2
    return (t2[0] * t1[0], t2[0] * t1[1] + t2[1])
for _ in range(100):
    t1, t2, x = (rng.randint(-5, 5), rng.randint(-5, 5)), (rng.randint(-5, 5), rng.randint(-5, 5)), rng.randint(-9, 9)
    a, b = compose(t1, t2)
    assert a * x + b == t2[0] * (t1[0] * x + t1[1]) + t2[1]
```

**Exercise 124.6.** Count the number of subarrays whose sum lies in $[\text{lo},\text{hi}]$ in $O(n\log n)$.

*Solution.* With prefix sums $P_0..P_n$, count pairs $i< j$ with $\text{lo}\le P_j-P_i\le\text{hi}$, that is $P_j-\text{hi}\le P_i\le P_j-\text{lo}$. Compress all prefix values, scan $j$ from left to right, query the Fenwick tree for the number of earlier prefixes in the value range, and insert $P_j$. Merge-sort counting is the alternative.

```python
def count_range_sum(a, lo, hi):
    P = list(itertools.accumulate(a, initial=0))
    vals = sorted(set(P)); f = Fenwick(len(vals)); total = 0
    for p in P:
        L = bisect.bisect_left(vals, p - hi); R = bisect.bisect_right(vals, p - lo)
        total += f.prefix(R) - f.prefix(L)
        f.add(bisect.bisect_left(vals, p) + 1, 1)
    return total
for _ in range(300):
    a = [rng.randint(-6, 6) for _ in range(rng.randint(0, 15))]; lo = rng.randint(-5, 3); hi = lo + rng.randint(0, 6)
    assert count_range_sum(a, lo, hi) == sum(lo <= sum(a[i:j]) <= hi for i in range(len(a)) for j in range(i + 1, len(a) + 1))
```

**Exercise 124.7.** For a static array, compare the preprocessing and query costs of prefix-minimum arrays, a sparse table, a segment tree and square-root decomposition for range-minimum queries, and say which you would choose for $n=10^6$ and $q=10^7$ queries.

*Solution.* Prefix minima answer only prefixes, not arbitrary ranges. Sparse table: $O(n\log n)$ time and memory (about $2\times10^7$ entries), $O(1)$ query. Segment tree: $O(n)$ build, $O(\log n)$ query (about 20 steps). Square-root: $O(n)$ build, $O(\sqrt n)\approx1000$ steps per query. With $10^7$ queries, the sparse table's constant-time query dominates, if its memory is acceptable; otherwise a segment tree. (Block decomposition with in-block sparse tables reduces memory to $O(n)$ with $O(1)$ queries, which is worth naming.)

**Exercise 124.8.** In Mo's algorithm, why is the block size chosen near $n/\sqrt q$, and what happens with block size 1 or $n$?

*Solution.* With block size $B$, the right pointer moves $O(n)$ per block, for $O(n\cdot n/B)$ in total, and the left pointer moves $O(B)$ per query, for $O(qB)$. Balancing gives $B=n/\sqrt q$ and total $O(n\sqrt q)$. With $B=1$ the right pointer resets for almost every query ($O(nq)$ in the worst case); with $B=n$ all queries are in one block sorted by right endpoint, and the left pointer can move $O(n)$ per query.

**Exercise 124.9.** Implement "range add, point query" with a single Fenwick tree and explain why it is correct.

*Solution.* Store the difference array: adding $v$ on $[l,r]$ adds $v$ at $l$ and $-v$ at $r+1$; the value at $i$ is the prefix sum up to $i$, since the additions starting at or before $i$ and not yet cancelled are exactly the ranges containing $i$.

```python
n = 10; f = Fenwick(n); arr = [0] * (n + 1)
for _ in range(200):
    l = rng.randint(1, n); r = rng.randint(l, n); v = rng.randint(-5, 5)
    f.add(l, v)
    if r + 1 <= n: f.add(r + 1, -v)
    for k in range(l, r + 1): arr[k] += v
    i = rng.randint(1, n)
    assert f.prefix(i) == arr[i]
```

**Exercise 124.10.** Using a treap with implicit keys, describe how to reverse the subarray $a[l..r)$ in $O(\log n)$ expected time.

*Solution.* Store a "reversed" flag in each node and subtree sizes instead of keys. Split the treap by position into $[0,l)$, $[l,r)$ and $[r,n)$ (splitting by "the first $k$ elements" using sizes), toggle the flag on the middle root, and merge the three. Before using a node's children (in split, merge, or traversal), push the flag: swap the two children and toggle their flags. Each operation follows $O(\log n)$ expected nodes.

**Exercise 124.11.** Show that the number of inversions of an array equals the number of swaps performed by insertion sort, and give an array of length $n$ with the maximum number of inversions.

*Solution.* Each adjacent swap in insertion sort exchanges an inverted adjacent pair and removes exactly one inversion (other pairs keep their relative order), and the sort ends with zero inversions; so the number of swaps is the initial number of inversions. The reversed sorted array has every pair inverted: $n(n-1)/2$.

**Exercise 124.12.** A list of $n$ points in the plane and $q$ axis-aligned query rectangles are given offline. Count the points in each rectangle in $O((n+q)\log n)$.

*Solution.* A rectangle count is $F(x_2,y_2)-F(x_1^-,y_2)-F(x_2,y_1^-)+F(x_1^-,y_1^-)$ with $F(x,y)$ the number of points with coordinates at most $(x,y)$. Each $F$ is a "dominance count": sort the points and the $4q$ corner queries by $x$, sweep, inserting points into a Fenwick tree over compressed $y$, and answer each corner with a prefix query when the sweep reaches its $x$. This replaces a 2D structure by a 1D Fenwick tree plus sorting.

```python
def rect_counts(points, rects):
    ys = sorted({y for _, y in points}); f = Fenwick(len(ys))
    events = []
    for qi, (x1, y1, x2, y2) in enumerate(rects):
        for x, y, s in ((x2, y2, 1), (x1 - 1, y2, -1), (x2, y1 - 1, -1), (x1 - 1, y1 - 1, 1)):
            events.append((x, 1, y, s, qi))
    for x, y in points:
        events.append((x, 0, y, 0, -1))
    ans = [0] * len(rects)
    for x, kind, y, s, qi in sorted(events):
        if kind == 0:
            f.add(bisect.bisect_left(ys, y) + 1, 1)
        else:
            ans[qi] += s * f.prefix(bisect.bisect_right(ys, y))
    return ans
for _ in range(100):
    pts = [(rng.randint(0, 10), rng.randint(0, 10)) for _ in range(rng.randint(0, 20))]
    rs = []
    for _ in range(10):
        x1, x2 = sorted((rng.randint(0, 10), rng.randint(0, 10))); y1, y2 = sorted((rng.randint(0, 10), rng.randint(0, 10)))
        rs.append((x1, y1, x2, y2))
    assert rect_counts(pts, rs) == [sum(x1 <= x <= x2 and y1 <= y <= y2 for x, y in pts) for x1, y1, x2, y2 in rs]
```

## Reference problem bank: bit manipulation, prefix transforms, and range queries

The following worked problems retain the earlier ML reference's algorithm examples in their DSA subject chapter. Use them as additional implementation and proof practice after the main treatment. Their complete executable block uses its own seeded checks.

#### Bit manipulation

**Operators and idioms.** For a nonnegative integer $x$: bit $k$ is `x >> k & 1`; setting, clearing, and toggling it use `|`, `& ~`, and `^` with `1 << k`; `x & (x - 1)` clears the lowest set bit, because subtracting one flips the lowest set bit and all zeros below it; `x & -x` isolates the lowest set bit, because in two's complement $-x=\lnot x+1$. Counting set bits by repeatedly clearing the lowest one (Kernighan's method) takes as many iterations as there are set bits. A power of two is a positive $x$ with `x & (x - 1) == 0`. Python integers are unbounded, so negative numbers have infinitely many leading ones in the two's-complement view; to emulate 32-bit arithmetic, mask with `0xFFFFFFFF` and reinterpret values at or above $2^{31}$ as negative, as the "single number II" code does.

**XOR identities.** XOR is associative and commutative, $x\oplus x=0$, and $x\oplus0=x$. Hence the XOR of a list in which every value appears twice except one is that one value, in $O(n)$ time and $O(1)$ space; a sum or a set also works but can overflow or uses $O(n)$ memory. The missing number in $0..n$ is the XOR of the list with $0..n$. If *two* values appear once, the XOR of everything is $p\oplus q\ne0$; any set bit of it, such as the lowest, distinguishes $p$ from $q$, and splitting the list by that bit puts $p$ and $q$ in different halves, each of which reduces to the one-value case. If every other value appears three times, count each bit position modulo 3.

**Bitmasks as sets.** A subset of $n\le20$ or so elements is an integer: union is `|`, intersection `&`, membership a bit test. The submasks of $m$ are enumerated by `s = (s - 1) & m` down to zero. Over all masks, the total number of (mask, submask) pairs is $3^n$, since each element is independently outside the mask, in the mask but not the submask, or in both; this is the cost of subset-convolution DPs. Bitmask states drive the DPs of Chapter 120 and the visit-all search of Chapter 116.

**Bitwise tries and XOR maximization.** To find the maximum $x\oplus y$ over pairs, insert all numbers into a trie over their bits from the most significant, then, for each $x$, walk the trie choosing the opposite bit whenever possible. Greedy choice from the top is correct because a 1 in bit $b$ outweighs all lower bits together ($2^b>\sum_{c< b}2^c$). The cost is $O(n\cdot\text{bits})$. Gray codes $g_i=i\oplus(i\gg1)$ list all $n$-bit numbers with consecutive codes differing in one bit.

#### Prefix transforms

Chapter 111 counted subarrays by prefix sums in a hash map; the same idea works for any group operation and any property of a prefix pair. *Divisible sums*: two prefixes with the same remainder modulo $k$ bound a subarray whose sum is divisible by $k$ (Python's `%` returns a nonnegative remainder for positive $k$, which avoids the negative-remainder bug of C-like languages). *Equal numbers of zeros and ones*: map 0 to $-1$, and a zero-sum subarray is a balanced one; storing the first index of each prefix value gives the longest. *Even vowel counts*: the parity of each vowel's count is one bit, so the prefix state is a 5-bit mask, only 32 states, and two equal masks bound a substring in which every vowel occurs an even number of times. Two-dimensional prefix sums answer rectangle sums in $O(1)$ by inclusion–exclusion, $P[r_2][c_2]-P[r_1][c_2]-P[r_2][c_1]+P[r_1][c_1]$.

**Contribution counting.** Some sums over all subarrays are computed per element instead of per subarray. The sum of subarray minimums equals $\sum_ia_i\cdot\ell_i\cdot r_i$, where $\ell_i$ and $r_i$ count the subarrays in which $a_i$ is the minimum, obtained from the previous smaller and next smaller elements with monotonic stacks (Chapter 112). Ties must be broken asymmetrically (strictly smaller on one side, smaller-or-equal on the other), or subarrays with repeated minima are counted twice. The sum of subarray ranges is the sum of maxima minus the sum of minima.

#### Range-query structures

The question is how to answer many queries "aggregate of $a_l..a_{r-1}$" when the array may change. Prefix sums answer static sum queries in $O(1)$ but cost $O(n)$ per update.

**Fenwick trees** (binary indexed trees) store, at 1-based index $i$, the sum of the range $(i-\mathrm{lowbit}(i),i]$, where $\mathrm{lowbit}(i)$ is the lowest set bit of $i$. A prefix query adds $t[i]$ and strips the lowest bit until $i=0$; a point update adds to $t[i]$ and adds the lowest bit until $i>n$. Each touches $O(\log n)$ entries, because each step removes or carries a bit. Range sums are differences of prefixes, which requires an invertible operation (sums and XOR, not minimum). Building in $O(n)$ copies the array and pushes each node's total to its parent $i+\mathrm{lowbit}(i)$. With nonnegative values, binary lifting over the tree finds the smallest index whose prefix sum reaches $k$ in $O(\log n)$, which turns a Fenwick tree of counts into an order-statistics structure. Combined with coordinate compression (Chapter 113), a Fenwick tree counts, for each element, the smaller elements to its right, in $O(n\log n)$, the same answer that the merge-sort method of Chapter 113 gives offline.

**Segment trees** store aggregates over a recursive halving of the array: a node covers a range and stores the combination of its two children. Any associative operation works (sum, minimum, maximum, gcd, or a richer summary such as best subarray sum, which stores four numbers per node). A query decomposes the range into $O(\log n)$ canonical nodes, and a point update recomputes the $O(\log n)$ ancestors of a leaf. The iterative bottom-up version in the code stores leaves at $n..2n-1$ and works for any $n$.

**Lazy propagation** supports range updates. A node fully covered by an update records the pending change (a tag) and updates its own aggregate without visiting its children; the tag is pushed to the children only when a later operation must descend. For range add with range sum, applying $v$ to a node covering $L$ elements adds $vL$ to its sum. A common bug is to forget to push tags before descending in a query or an update, which makes children stale.

**Sparse tables** answer static range-minimum queries in $O(1)$ after $O(n\log n)$ preprocessing, storing minima of all ranges of length $2^j$; a query covers $[l,r)$ with two overlapping blocks of length $2^k\le r-l$. Overlap is harmless for idempotent operations (min, max, gcd) but double-counts for sums, which is why sparse tables are not used for sums.

**Choosing.** Static sums: prefix sums. Static idempotent queries: sparse table. Point updates with invertible range queries: Fenwick tree. Point updates with any associative query, or range updates: segment tree, lazy if needed. Offline problems (all queries known in advance) can sort queries and process them with a sweep and a Fenwick tree; Mo's algorithm orders range queries to move window ends a total of $O(n\sqrt q)$ steps; square-root decomposition splits the array into $\sqrt n$ blocks for $O(\sqrt n)$ operations of almost any kind.

#### Strings and ancestors

**Rolling hashes.** Rabin–Karp hashes each window of the text as a polynomial in a base modulo a large prime and updates the hash in $O(1)$ when the window slides, comparing it with the pattern's hash, for $O(n+m)$ expected time. Equal hashes must be verified by comparing the strings, since different strings can collide; a modulus such as the Mersenne prime $2^{61}-1$ makes collisions rare. **The Z-function** gives, for each position, the length of the longest substring starting there that matches a prefix of the string, in $O(n)$ by reusing the rightmost match window $[l,r)$; searching for a pattern applies it to `pattern + separator + text`. **Binary lifting** stores the $2^j$-th ancestor of every node, so the $k$-th ancestor is found by decomposing $k$ into powers of two, in $O(\log n)$ after $O(n\log n)$ preprocessing; lowest common ancestors use the same table.

```python
import random, math, itertools, bisect
from collections import Counter
R = random.Random(8)
def check(name, fn, ref, gen, trials=300):
    for _ in range(trials):
        args = gen(); got, want = fn(*args), ref(*args)
        assert got == want, (name, args, got, want)
    print(f"{name:34s} ok ({trials} random cases against brute force)")
ri = lambda n, lo, hi: [R.randint(lo, hi) for _ in range(n)]

def popcount(x):                                      # Kernighan: x & (x - 1) clears the lowest set bit
    c = 0
    while x: x &= x - 1; c += 1
    return c
def single_number(a):                                 # every other value appears twice
    r = 0
    for x in a: r ^= x
    return r
def single_number_ii(a):                              # every other value appears three times: count bits mod 3 (32-bit signed)
    r = 0
    for b in range(32):
        s = sum(x >> b & 1 for x in a) % 3
        if s: r |= 1 << b
    return r - (1 << 32) if r >= 1 << 31 else r
def two_singles(a):                                   # two values appear once: split by any bit where they differ
    x = 0
    for v in a: x ^= v
    low = x & -x; p = q = 0
    for v in a:
        if v & low: p ^= v
        else: q ^= v
    return tuple(sorted((p, q)))
def missing_number(a): return single_number(a + list(range(len(a) + 1)))
def submask_pairs(n):                                 # sum over masks of the number of submasks = 3^n
    total = 0
    for m in range(1 << n):
        s = m
        while True:
            total += 1
            if s == 0: break
            s = (s - 1) & m                           # next smaller submask
    return total
def max_xor_pair(a, bits=10):                         # bitwise trie, greedy from the highest bit
    root, best = {}, 0
    for x in a:
        node = root
        for b in reversed(range(bits)): node = node.setdefault(x >> b & 1, {})
    for x in a:
        node, cur = root, 0
        for b in reversed(range(bits)):
            want = 1 - (x >> b & 1)
            if want in node: cur |= 1 << b; node = node[want]
            else: node = node[1 - want]
        best = max(best, cur)
    return best
def reverse_bits(x, w=32): return int(format(x, f"0{w}b")[::-1], 2)
def gray(n): return [i ^ (i >> 1) for i in range(1 << n)]

class Fenwick:                                        # 1-indexed; tree[i] covers (i - lowbit(i), i]
    def __init__(s, n): s.n, s.t = n, [0] * (n + 1)
    @classmethod
    def build(cls, a):                                # O(n): push each node's partial sum to its parent
        f = cls(len(a)); f.t[1:] = a[:]
        for i in range(1, f.n + 1):
            j = i + (i & -i)
            if j <= f.n: f.t[j] += f.t[i]
        return f
    def add(s, i, v):                                 # 0-based index
        if not 0 <= i < s.n:
            raise IndexError("Fenwick update index is outside 0..n-1")
        i += 1
        while i <= s.n: s.t[i] += v; i += i & -i
    def prefix(s, i):                                 # sum of a[0..i)
        if not 0 <= i <= s.n:
            raise IndexError("Fenwick prefix endpoint is outside 0..n")
        r = 0
        while i > 0: r += s.t[i]; i -= i & -i
        return r
    def range_sum(s, l, r): return s.prefix(r) - s.prefix(l)   # a[l..r)
    def kth(s, k):                                    # first matching index, or n
        if k <= 0:
            raise ValueError("rank must be positive")
        pos, step = 0, 1 << s.n.bit_length()
        while step:
            if pos + step <= s.n and s.t[pos + step] < k: pos += step; k -= s.t[pos]
            step >>= 1
        return pos                                    # 0-based index
rank_tree_zero = Fenwick.build([2, 0, 3, 1])
assert rank_tree_zero.kth(3) == 2
assert rank_tree_zero.kth(7) == 4
assert rank_tree_zero.prefix(0) == 0 and rank_tree_zero.prefix(4) == 6
for bad_endpoint in (-1, 5):
    try:
        rank_tree_zero.prefix(bad_endpoint)
    except IndexError:
        pass
    else:
        raise AssertionError("an invalid prefix endpoint was accepted")
try:
    rank_tree_zero.add(-1, 1)
except IndexError:
    pass
else:
    raise AssertionError("invalid Fenwick update index")

class SegTree:                                        # iterative, range minimum, point assignment
    def __init__(s, a):
        s.n = len(a); s.t = [math.inf] * (2 * s.n); s.t[s.n:] = a
        for i in reversed(range(1, s.n)): s.t[i] = min(s.t[2 * i], s.t[2 * i + 1])
    def set(s, i, v):
        i += s.n; s.t[i] = v
        while i > 1: i //= 2; s.t[i] = min(s.t[2 * i], s.t[2 * i + 1])
    def query(s, l, r):                               # min of a[l..r)
        res = math.inf; l += s.n; r += s.n
        while l < r:
            if l & 1: res = min(res, s.t[l]); l += 1
            if r & 1: r -= 1; res = min(res, s.t[r])
            l //= 2; r //= 2
        return res
class LazySeg:                                        # range add, range sum, recursive with lazy tags
    def __init__(s, n): s.n = n; s.sum = [0] * (4 * n); s.lazy = [0] * (4 * n)
    def _apply(s, x, l, r, v): s.sum[x] += v * (r - l); s.lazy[x] += v
    def _push(s, x, l, r):
        if s.lazy[x]:
            m = (l + r) // 2; s._apply(2 * x, l, m, s.lazy[x]); s._apply(2 * x + 1, m, r, s.lazy[x]); s.lazy[x] = 0
    def add(s, ql, qr, v, x=1, l=0, r=None):
        if r is None: r = s.n
        if qr <= l or r <= ql: return
        if ql <= l and r <= qr: s._apply(x, l, r, v); return
        s._push(x, l, r); m = (l + r) // 2
        s.add(ql, qr, v, 2 * x, l, m); s.add(ql, qr, v, 2 * x + 1, m, r); s.sum[x] = s.sum[2 * x] + s.sum[2 * x + 1]
    def query(s, ql, qr, x=1, l=0, r=None):
        if r is None: r = s.n
        if qr <= l or r <= ql: return 0
        if ql <= l and r <= qr: return s.sum[x]
        s._push(x, l, r); m = (l + r) // 2
        return s.query(ql, qr, 2 * x, l, m) + s.query(ql, qr, 2 * x + 1, m, r)
class SparseTable:                                    # static range minimum in O(1) per query after O(n log n) build
    def __init__(s, a):
        s.t = [a[:]]; j = 1
        while (1 << j) <= len(a):
            p = s.t[-1]; s.t.append([min(p[i], p[i + (1 << (j - 1))]) for i in range(len(a) - (1 << j) + 1)]); j += 1
    def query(s, l, r):                               # min of a[l..r), r > l; two overlapping power-of-two blocks
        k = (r - l).bit_length() - 1; return min(s.t[k][l], s.t[k][r - (1 << k)])
def count_smaller_fenwick(a):                         # right to left, ranks by coordinate compression
    vals = sorted(set(a)); f = Fenwick(len(vals)); out = []
    for x in reversed(a):
        r = bisect.bisect_left(vals, x); out.append(f.prefix(r)); f.add(r, 1)
    return out[::-1]
def even_vowels(s):                                   # longest substring with every vowel an even number of times: parity mask
    first = {0: -1}; mask = best = 0
    for i, c in enumerate(s):
        if c in "aeiou": mask ^= 1 << "aeiou".index(c)
        if mask in first: best = max(best, i - first[mask])
        else: first[mask] = i
    return best
def subarrays_div_k(a, k):                            # prefix remainders; Python % is nonnegative for k > 0
    seen, pre, cnt = Counter({0: 1}), 0, 0
    for x in a: pre = (pre + x) % k; cnt += seen[pre]; seen[pre] += 1
    return cnt
def longest_equal_01(a):                              # +1 for 1, -1 for 0: longest zero-sum subarray, first occurrence
    first, bal, best = {0: -1}, 0, 0
    for i, x in enumerate(a):
        bal += 1 if x else -1
        if bal in first: best = max(best, i - first[bal])
        else: first[bal] = i
    return best
def sum_subarray_mins(a):                             # contribution: a[i] is the minimum of left[i] * right[i] subarrays
    n = len(a); left, right, st = [0] * n, [0] * n, []
    for i in range(n):                                # previous strictly smaller
        while st and a[st[-1]] >= a[i]: st.pop()
        left[i] = i - (st[-1] if st else -1); st.append(i)
    st = []
    for i in reversed(range(n)):                      # next smaller-or-equal: ties assigned to exactly one index
        while st and a[st[-1]] > a[i]: st.pop()
        right[i] = (st[-1] if st else n) - i; st.append(i)
    return sum(a[i] * left[i] * right[i] for i in range(n))
def prefix2d(g):
    m, n = len(g), len(g[0]); P = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n): P[i + 1][j + 1] = g[i][j] + P[i][j + 1] + P[i + 1][j] - P[i][j]
    return lambda r1, c1, r2, c2: P[r2][c2] - P[r1][c2] - P[r2][c1] + P[r1][c1]   # rectangle [r1, r2) x [c1, c2)
def rabin_karp(text, pat, base=257, mod=(1 << 61) - 1):
    n, m = len(text), len(pat)
    if m == 0 or m > n: return [] if m else list(range(n + 1))
    hp = ht = 0; pw = pow(base, m - 1, mod)
    for i in range(m): hp = (hp * base + ord(pat[i])) % mod; ht = (ht * base + ord(text[i])) % mod
    out = []
    for i in range(n - m + 1):
        if hp == ht and text[i:i + m] == pat: out.append(i)            # verify to rule out collisions
        if i + m < n: ht = ((ht - ord(text[i]) * pw) * base + ord(text[i + m])) % mod
    return out
def z_function(s):                                    # z[i] = length of the longest common prefix of s and s[i:]
    n = len(s); z = [0] * n; l = r = 0
    for i in range(1, n):
        if i < r: z[i] = min(r - i, z[i - l])
        while i + z[i] < n and s[z[i]] == s[i + z[i]]: z[i] += 1
        if i + z[i] > r: l, r = i, i + z[i]
    if n: z[0] = n
    return z
def kth_ancestor_table(parent):                       # binary lifting: up[j][v] = 2^j-th ancestor
    n = len(parent); up = [parent[:]]
    for j in range(1, max(1, n.bit_length())):
        prev = up[-1]; up.append([prev[prev[v]] if prev[v] >= 0 else -1 for v in range(n)])
    def kth(v, k):
        j = 0
        while k and v >= 0:
            if k & 1: v = up[j][v] if j < len(up) else -1
            k >>= 1; j += 1
        return v
    return kth

check("popcount (Kernighan)", popcount, lambda x: bin(x).count("1"), lambda: (R.randint(0, 1 << 40),))
def singles():
    vals = R.sample(range(-50, 50), R.randint(1, 6)); s = vals[0]; a = [s] + [v for v in vals[1:] for _ in (0, 1)]; R.shuffle(a); return (a, s)
check("single number (XOR)", lambda a, s: single_number(a), lambda a, s: s, singles)
def singles3():
    vals = R.sample(range(-50, 50), R.randint(1, 6)); s = vals[0]; a = [s] + [v for v in vals[1:] for _ in (0, 1, 2)]; R.shuffle(a); return (a, s)
check("single number II (bits mod 3)", lambda a, s: single_number_ii(a), lambda a, s: s, singles3)
def doubles():
    vals = R.sample(range(0, 60), R.randint(2, 6)); a = vals[:2] + [v for v in vals[2:] for _ in (0, 1)]; R.shuffle(a); return (a, tuple(sorted(vals[:2])))
check("two single numbers", lambda a, s: two_singles(a), lambda a, s: s, doubles)
check("missing number", missing_number, lambda a: (set(range(len(a) + 1)) - set(a)).pop(), lambda: (lambda n, m: ([x for x in range(n + 1) if x != m],))(*(lambda n: (n, R.randint(0, n)))(R.randint(0, 12))))
check("submask enumeration total = 3^n", submask_pairs, lambda n: 3 ** n, lambda: (R.randint(0, 9),), trials=20)
check("max XOR pair (bit trie)", max_xor_pair, lambda a: max(x ^ y for x in a for y in a), lambda: (ri(R.randint(1, 12), 0, 1023),))
check("reverse bits", reverse_bits, lambda x: int(bin(x)[2:].zfill(32)[::-1], 2), lambda: (R.randint(0, (1 << 32) - 1),))
check("Gray code (adjacent differ by 1 bit)", lambda n: (sorted(gray(n)), all(popcount(gray(n)[i] ^ gray(n)[(i + 1) % (1 << n)]) == 1 for i in range(1 << n)) if n else True), lambda n: (list(range(1 << n)), True), lambda: (R.randint(0, 8),), trials=20)
for _ in range(300):
    a = ri(R.randint(1, 15), 0, 5); f = Fenwick.build(a); g = Fenwick(len(a))
    for i, x in enumerate(a): g.add(i, x)
    assert f.t == g.t
    for _ in range(20):
        i = R.randrange(len(a)); v = R.randint(-2, 3)
        if a[i] + v >= 0: a[i] += v; f.add(i, v)
        l, r = sorted((R.randint(0, len(a)), R.randint(0, len(a)))); assert f.range_sum(l, r) == sum(a[l:r])
        k = R.randint(1, max(1, sum(a)))
        if sum(a) >= k: assert f.kth(k) == next(i for i in range(len(a)) if sum(a[:i + 1]) >= k)
print(f"{'Fenwick (build, update, query, kth)':34s} ok (300 random arrays, 20 operations each)")
for _ in range(300):
    a = ri(R.randint(1, 15), -9, 9); st = SegTree(a); lz = LazySeg(len(a)); b = [0] * len(a); a0 = a[:]; sp = SparseTable(a0)   # sparse table: static copy
    for _ in range(20):
        l, r = sorted(R.sample(range(len(a0) + 1), 2)); assert sp.query(l, r) == min(a0[l:r])
        i = R.randrange(len(a)); v = R.randint(-9, 9); st.set(i, v); c = a[:]; c[i] = v
        l, r = sorted(R.sample(range(len(a) + 1), 2)); assert st.query(l, r) == min(c[l:r])
        a = c
        l, r = sorted(R.sample(range(len(b) + 1), 2)); v = R.randint(-3, 3); lz.add(l, r, v)
        for j in range(l, r): b[j] += v
        l, r = sorted(R.sample(range(len(b) + 1), 2)); assert lz.query(l, r) == sum(b[l:r])
print(f"{'segment tree, lazy tree, sparse table':34s} ok (300 random arrays, 20 operations each)")
check("count smaller after self (Fenwick)", count_smaller_fenwick, lambda a: [sum(a[j] < a[i] for j in range(i + 1, len(a))) for i in range(len(a))], lambda: (ri(R.randint(0, 12), -5, 5),))
check("even vowels (parity mask)", even_vowels, lambda s: max([j - i for i in range(len(s)) for j in range(i, len(s) + 1) if all(s[i:j].count(v) % 2 == 0 for v in "aeiou")] or [0]), lambda: ("".join(R.choice("aeiouxy") for _ in range(R.randint(0, 12))),))
check("subarrays divisible by k", subarrays_div_k, lambda a, k: sum(sum(a[i:j]) % k == 0 for i in range(len(a)) for j in range(i + 1, len(a) + 1)), lambda: (ri(R.randint(0, 12), -9, 9), R.randint(1, 6)))
check("longest equal 0/1 subarray", longest_equal_01, lambda a: max([j - i for i in range(len(a)) for j in range(i, len(a) + 1) if 2 * sum(a[i:j]) == j - i] or [0]), lambda: (ri(R.randint(0, 12), 0, 1),))
check("sum of subarray minimums", sum_subarray_mins, lambda a: sum(min(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1)), lambda: (ri(R.randint(0, 10), 0, 5),))
def p2():
    m, n = R.randint(1, 5), R.randint(1, 5); g = [ri(n, -5, 5) for _ in range(m)]; r1, r2 = sorted(R.sample(range(m + 1), 2)); c1, c2 = sorted(R.sample(range(n + 1), 2))
    return (g, r1, c1, r2, c2)
check("2D prefix sums", lambda g, *q: prefix2d(g)(*q), lambda g, r1, c1, r2, c2: sum(g[i][j] for i in range(r1, r2) for j in range(c1, c2)), p2)
check("Rabin-Karp", rabin_karp, lambda t, p: [i for i in range(len(t) - len(p) + 1) if t[i:i + len(p)] == p], lambda: ("".join(R.choice("ab") for _ in range(R.randint(0, 15))), "".join(R.choice("ab") for _ in range(R.randint(1, 3)))))
check("Z-function", z_function, lambda s: [len(s)] + [next((k for k in range(len(s) - i) if s[k] != s[i + k]), len(s) - i) for i in range(1, len(s))] if s else [], lambda: ("".join(R.choice("ab") for _ in range(R.randint(0, 15))),))
def anc_case():
    n = R.randint(1, 20); parent = [-1] + [R.randrange(i) for i in range(1, n)]; return (parent, R.randrange(n), R.randint(0, 20))
def anc_ref(parent, v, k):
    for _ in range(k):
        if v < 0: break
        v = parent[v]
    return v
check("binary lifting (k-th ancestor)", lambda p, v, k: kth_ancestor_table(p)(v, k), anc_ref, anc_case)
```

The bit routines match direct computation; the Fenwick tree, segment tree, lazy segment tree, and sparse table are checked after every operation in random sequences of updates and queries against a plain list; prefix-transform and contribution-counting functions match quadratic enumeration; Rabin–Karp and the Z-function match direct string comparison; binary lifting matches walking up the parent array.

## Fundamentals and follow-up

### Range sums

**Fundamentals.** A prefix array uses $P(i)$ for the sum of elements before index $i$. Given $P(2)=7$ and $P(5)=15$, find the sum in $[2,5)$.

**Follow-up.** An array supports many point updates and half-open range sums. Why choose a Fenwick tree over a stored full prefix array?

### Worked solutions

**Fundamentals.** Subtract the prefix before index 2 from the prefix before index 5. The answer is $15-7=8$.

**Follow-up.** A point update changes every prefix that contains the point, which can require linear time with a full stored prefix array. A Fenwick tree stores overlapping power-of-two interval summaries arranged so updates and prefix queries each visit $O(\log n)$ entries. Take the difference of two prefixes for the half-open range.

## Further reading

Peter Fenwick, "A new data structure for cumulative frequency tables" (Software: Practice and Experience, 1994), introduced the binary indexed tree. Raimund Seidel and Cecilia Aragon, "Randomized search trees" (Algorithmica, 1996), analyse treaps; William Pugh, "Skip lists: a probabilistic alternative to balanced trees" (Communications of the ACM, 1990). Georgy Adelson-Velsky and Evgenii Landis (1962) introduced AVL trees; Leonidas Guibas and Robert Sedgewick, "A dichromatic framework for balanced trees" (FOCS 1978), red–black trees. Thomas Cormen et al., *Introduction to Algorithms* (4th edition, 2022), chapters 13 (red–black trees) and 17 (augmenting data structures, order-statistic trees). Jon Bentley, "Solutions to Klee's rectangle problems" (1977), is the origin of segment trees; Michael Bender and Martín Farach-Colton, "The LCA problem revisited" (LATIN 2000), present sparse tables and the RMQ–LCA connection. The CP-Algorithms articles on Fenwick trees, segment trees (including lazy propagation and persistence), sparse tables and Mo's algorithm are thorough practical references; Grant Jenks's documentation of `sortedcontainers` explains the bucketed-list design and its performance.

**Primary course material (Appendix G).** [G03: Open Data Structures (pseudocode edition)](source:G03); [G04: Competitive Programmer's Handbook](source:G04).
