# Dynamic programming: foundations and core families

A purse contains two coins with the same value. Depending on the question, you may be counting combinations of denominations, sequences of payments, or subsets of the physical coins. Those choices can give different answers even on an input of three items.

Dynamic programming starts by naming what one entry of the table means. Then determine which smaller answers are needed to fill it, which entries are already known, and how to recover a solution when a count or score alone is insufficient.

## From brute force to dynamic programming



**Start with a recursion that is obviously correct.** Define a function whose arguments describe the remaining problem and whose result is what the problem asks for. For climbing stairs (the number of ways to climb $n$ steps taking one or two at a time): $f(n)=f(n-1)+f(n-2)$, since the first move is one or two steps, with $f(0)=1$ (one way to climb nothing: do nothing) and $f(1)=1$. This recursion is correct and exponential: $f(n)$ calls $f(n-1)$ and $f(n-2)$, which call $f(n-2)$ again, and so on; the number of calls grows like the Fibonacci numbers, about $1.618^n$.

**Identify the state.** The arguments of the recursion are the state. Here the state is the single integer $n$, which takes only $n+1$ values, so the exponential tree contains only $n+1$ distinct subproblems. That is the signature of DP: **overlapping subproblems** (the same state reached many times) and **optimal substructure** (an optimal or complete answer for a state is built from answers for smaller states). If the recursion carries arguments that do not affect the future (the path taken so far, a list of choices), remove them from the state; if two situations with the same arguments can have different futures, the state is missing information and must be enlarged. Choosing the minimal sufficient state is the central skill.

**Memoize (top-down).** Store each state's result the first time it is computed (a dictionary, an array, or `functools.cache`). The running time becomes (number of states) × (work per state excluding recursive calls) (Chapter 108). Top-down is the most direct translation of the recursion, computes only the states actually needed, and handles irregular state spaces naturally; its costs are function-call overhead and Python's recursion limit.

**Tabulate (bottom-up).** Compute the states in an order in which every state's dependencies come first, filling a table. For stairs: `dp[0] = dp[1] = 1; for i in 2..n: dp[i] = dp[i-1] + dp[i-2]`. Bottom-up avoids recursion, makes the evaluation order explicit (which enables memory savings), and is usually faster in Python. Every DP is a directed acyclic graph of states (an edge from each state to the states it depends on), and bottom-up order is a topological order of that graph (Chapter 116).

**Write the five parts explicitly**, aloud in an interview: (1) the state and what its value means, in words ("`dp[i]` is the maximum amount robbed from the first $i$ houses"); (2) the transition, with a sentence justifying it as a case analysis on the last decision; (3) the base cases; (4) the evaluation order; (5) where the answer is. Most DP bugs are a mismatch between the stated meaning of `dp[i]` and the code (off-by-one between "first $i$ elements" and "ending at index $i$"), which writing the meaning prevents.

**Reconstruct the solution.** To return the optimal choices rather than the value, either store the choice made at each state (an argmax table) or, after filling the table, walk back from the answer state re-deriving which transition achieved the optimum.

**Save memory.** If each row of the table depends only on the previous row (or each state on a fixed number of previous states), keep only those: Fibonacci-like DPs need two variables, two-sequence DPs need two rows (or one row with care about update order). Reconstruction usually needs the full table, or a divide-and-conquer technique (Hirschberg's algorithm for LCS) to recover the solution in linear memory.

## One-dimensional sequence problems

**House robber.** Houses in a row with values $a_i$; no two adjacent houses can be robbed. Let `dp[i]` be the best total from the first $i$ houses. The last house is either robbed (then house $i-2$'s prefix is available) or not: $\text{dp}[i]=\max(\text{dp}[i-1],\ \text{dp}[i-2]+a_{i-1})$, with `dp[0] = 0`, `dp[1] = a[0]`. Two variables suffice. **House robber II** (houses in a circle, so the first and last are adjacent): solve the linear problem twice, excluding the first house and excluding the last, and take the maximum; a circular constraint is often broken this way into linear cases.

**Decode ways.** A string of digits encodes letters as 1–26; count decodings. `dp[i]` = number of decodings of the first $i$ characters: add `dp[i-1]` if character $i-1$ is not `0`, and `dp[i-2]` if the two characters ending at $i-1$ form a number from 10 to 26. Zeros are the source of bugs: `"06"` is not a valid two-digit code, and `"0"` alone decodes to nothing.

**Word break.** Can a string be segmented into dictionary words? `dp[i]` is true if the first $i$ characters can be segmented: true if some $j< i$ has `dp[j]` true and `s[j:i]` in the dictionary. $O(n^2)$ substring checks, or $O(nL)$ with $L$ the maximum word length, plus the cost of hashing substrings; a trie avoids rehashing (Chapter 122).

**Coin change (minimum coins).** `dp[a]` = minimum number of coins summing to $a$: $\text{dp}[a]=1+\min_{c\le a}\text{dp}[a-c]$, `dp[0] = 0`, infinity when unreachable. $O(A\cdot k)$ for amount $A$ and $k$ coin types; this is pseudo-polynomial (polynomial in the value $A$, exponential in its number of digits). Greedy fails for general coin systems (Chapter 108, Exercise 108.4).

**Coin change II (number of combinations).** Count the ways to make amount $A$, where order does not matter (1+2 and 2+1 are the same combination). The loop order decides what is counted:

```python
# fragment
dp = [1] + [0] * A
for c in coins:                   # outer loop over coins: combinations
    for a in range(c, A + 1):
        dp[a] += dp[a - c]
```

With coins in the outer loop, after processing coin $c$, `dp[a]` counts combinations using only the coins processed so far; each combination is built in a canonical order (all coins of the first type, then of the second, ...), so it is counted once. Swapping the loops (amounts outer, coins inner) counts **ordered sequences** (compositions): 1+2 and 2+1 separately, which is the answer to "number of ways to climb $A$ stairs with step sizes in `coins`". The laboratory demonstrates both.

**Perfect squares, minimum cost climbing stairs, the triangle minimum path, and counting binary strings without consecutive ones** are further one-dimensional DPs on the same pattern.

**Kadane's algorithm** (Chapter 111) is the DP "best subarray ending exactly at $i$" with $O(1)$ memory. Choosing "ending exactly at $i$" rather than "within the first $i$" is a recurring design choice: it makes the transition local (extend or restart), and the answer is the maximum over all $i$.

## Knapsack problems

![A one-array DP must preserve the intended previous-state dependency.](../diagrams/dsa-dp-iteration.pdf)

**0/1 knapsack.** Items with weights $w_i$ and values $v_i$, capacity $W$; choose a subset of maximum value with total weight at most $W$. State: `dp[i][c]` = best value using the first $i$ items with capacity $c$. The last item is either excluded or included:

```math
\text{dp}[i][c]=\max\big(\text{dp}[i-1][c],\ \text{dp}[i-1][c-w_i]+v_i\big)\quad(c\ge w_i).
```

$O(nW)$ time and memory, reducible to one row of size $W+1$. With one row, **the capacity loop must run backwards** (from $W$ down to $w_i$): then `dp[c - w_i]` still holds the previous row's value (item $i$ not yet used) when `dp[c]` is updated. A forward loop would read `dp[c - w_i]` already updated in the same pass, i.e. a state that may already include item $i$, allowing it to be taken several times: the forward loop solves the **unbounded** knapsack instead. The laboratory exhibits the difference.

**Unbounded knapsack** (each item usable any number of times): $\text{dp}[c]=\max(\text{dp}[c],\ \text{dp}[c-w_i]+v_i)$ with the capacity loop forwards. Coin change is the unbounded knapsack with "minimize count" or "count ways".

**Subset sum and partition equal subset sum.** Is there a subset with sum exactly $T$? A boolean 0/1 knapsack: `dp[t] |= dp[t - x]` for each element $x$, $t$ descending. Partition into two equal halves is subset sum with $T=\text{total}/2$. In Python, a bitset over an integer does it fast: `bits |= bits << x`, then test bit $T$ (Chapter 123).

**Target sum** (assign + or − to each number to reach a target): if $P$ is the sum of positives, $P-(\text{total}-P)=T$, so $P=(\text{total}+T)/2$, which must be a non-negative integer; count subsets with that sum by the counting version of subset sum. Reformulating a sign-assignment problem as a subset problem is a standard trick.

**Bounded knapsack** (item $i$ available $k_i$ times) is solved by binary splitting into items of multiplicities $1,2,4,\dots$ or by a monotone-queue optimization (Chapter 120).

**When $W$ is huge but values are small**, swap the roles: `dp[v]` = minimum weight to achieve value exactly $v$, $O(n\sum v)$. And when $n\le40$ with arbitrary weights, meet in the middle (Chapter 118).

### Practice with denominations and labeled objects

For amount 3 and denominations 1 and 2, there are two multisets, one using three ones and one using a one and a two. There are three sequences, 1–1–1, 1–2 and 2–1. If the denomination list contains two copies of 1, these counts stay the same. The copies specify the same unlimited supply. If the input describes individual physical coins, the copies may matter and a different problem counts subsets of those coin positions. Zero is excluded from unbounded counting because arbitrarily many zero coins could be added to any solution without changing its total.

### Count subsets when zeros change the answer

Consider three labeled items with values $[0,0,2]$. How many subsets have sum 2 if each item can be used once? You must choose the item with value 2. Either zero can be included or left out independently, giving $2\cdot2=4$ subsets. A zero is relevant to counting even when it leaves the target sum unchanged.

Let $D_i(s)$ count subsets of the first $i$ positions with sum $s$. For no items, $D_0(0)=1$ because the empty subset has sum zero, and positive sums have count zero. For the next item of value $x$, a subset of sum $s$ either omits it, contributing $D_i(s)$, or includes it, contributing $D_i(s-x)$ when $s\ge x$. These are distinct choices of positions. For $x=0$ both terms refer to the same previous count, so the new count is twice the old one.

A one-row implementation visits sums from the target down to $x$. For $x>0$, the smaller sum $s-x$ still holds its value from before the item was processed. For $x=0$, both reads use the same old value and the assignment doubles it once. In the example the count at zero moves from 1 to 2 to 4, then adding the 2 copies that count to sum 2.

```python
def count_subsets(values, target):
    counts = [1] + [0] * target
    for value in values:
        for subtotal in range(target, value - 1, -1):
            counts[subtotal] += counts[subtotal - value]
    return counts[target]

assert count_subsets([0, 0, 2], 2) == 4
assert count_subsets([1, 1], 1) == 2
assert count_subsets([], 0) == 1
assert count_subsets([0, 0], 1) == 0
```

This version assumes nonnegative integer values and a nonnegative target. It uses $O(T+1)$ table entries and $O(n(T+1))$ additions for target $T$ and $n$ items. Exact counts can be large, so those bounds count arithmetic operations without charging separately for the number of bits.

## Longest increasing subsequence

**$O(n^2)$ DP.** `dp[i]` = length of the longest strictly increasing subsequence **ending at** $i$: $\text{dp}[i]=1+\max_{j< i,\ a_j< a_i}\text{dp}[j]$ (or 1 if no such $j$). The answer is the maximum over $i$. Correctness: the element before $a_i$ in an optimal subsequence ending at $i$ is some $a_j< a_i$ with $j< i$, and the prefix ending at $j$ must itself be optimal (otherwise replace it by a longer one).

**$O(n\log n)$ by patience sorting.** Maintain an array `tails` where `tails[k]` is the smallest possible last element of an increasing subsequence of length $k+1$ found so far. For each $x$, find with binary search the first index $k$ with `tails[k] >= x` (`bisect_left`, for strictly increasing subsequences); if none, append $x$ (extending the longest subsequence), otherwise set `tails[k] = x` (a subsequence of length $k+1$ can now end with a smaller value). The length of `tails` is the LIS length. Invariant: `tails` is strictly increasing, and `tails[k]` is the minimum possible tail of an increasing subsequence of length $k+1$ among those in the processed prefix. Keeping the smallest tails is optimal because a smaller tail can be extended by anything a larger one can. `tails` is **not** itself an increasing subsequence of the input (its elements can come from different subsequences); recovering an actual LIS requires storing, for each element, its position in `tails` and a predecessor pointer. For non-decreasing subsequences, use `bisect_right`.

**Russian doll envelopes** (nest envelopes with strictly larger width and height): sort by width ascending and, for equal widths, height **descending**, then take the LIS of heights. The descending tie-break prevents two envelopes of equal width from being nested, because their heights then appear in decreasing order and cannot both be in a strictly increasing subsequence. **Number of LIS**, **largest divisible subset** and **longest chain of pairs** are variants.

## Two-sequence problems

When the input is two sequences, the state is usually a pair of prefix lengths $(i,j)$ and the transition considers the last elements of both prefixes.

**Longest common subsequence.** `dp[i][j]` = LCS length of the first $i$ characters of $a$ and the first $j$ of $b$. If $a_{i-1}=b_{j-1}$, both last characters can be matched: $\text{dp}[i][j]=\text{dp}[i-1][j-1]+1$. Otherwise at least one of them is not in the LCS: $\text{dp}[i][j]=\max(\text{dp}[i-1][j],\text{dp}[i][j-1])$. Base: an empty prefix has LCS 0. Why is matching equal last characters always safe? If $a_{i-1}=b_{j-1}$ and an optimal LCS does not match them together, then at most one of them is used; replacing that match by matching the two last characters keeps the length. $O(mn)$ time, $O(\min(m,n))$ memory for the length.

**Edit distance** (Levenshtein: minimum insertions, deletions and substitutions turning $a$ into $b$). `dp[i][j]` for prefixes: if the last characters are equal, $\text{dp}[i-1][j-1]$; otherwise $1+\min(\text{dp}[i-1][j]\ \text{(delete)},\ \text{dp}[i][j-1]\ \text{(insert)},\ \text{dp}[i-1][j-1]\ \text{(substitute)})$. Base: `dp[i][0] = i`, `dp[0][j] = j`. The case analysis is on the last operation in an optimal alignment of the two prefixes. Applications: spelling correction, DNA alignment (with scores instead of unit costs: Needleman–Wunsch for global, Smith–Waterman for local alignment), diff tools (based on LCS).

**Distinct subsequences** (number of times $t$ occurs as a subsequence of $s$): `dp[i][j]` counts occurrences of the first $j$ characters of $t$ in the first $i$ of $s$: `dp[i-1][j]` (do not use $s_{i-1}$) plus, if $s_{i-1}=t_{j-1}$, `dp[i-1][j-1]`. Base `dp[i][0] = 1`.

**Interleaving string** (can $c$ be formed by interleaving $a$ and $b$ preserving their orders?): `dp[i][j]` true if the first $i+j$ characters of $c$ interleave the first $i$ of $a$ and $j$ of $b$, from `dp[i-1][j]` if $a_{i-1}=c_{i+j-1}$ or `dp[i][j-1]` if $b_{j-1}=c_{i+j-1}$.

**Longest common substring** (contiguous) differs from subsequence: `dp[i][j]` is the length of the common suffix of the prefixes, $\text{dp}[i-1][j-1]+1$ if the characters match, else 0; the answer is the maximum entry. Suffix automata or suffix arrays solve it faster for long strings (Chapter 126).

**Regular expression matching** with `.` and `*`, and **wildcard matching** with `?` and `*`, are two-sequence DPs over (position in text, position in pattern), whose transitions encode the semantics of `*` (zero occurrences: skip the pattern element; one or more: consume a text character and stay).

### A substring ends as soon as the characters differ

Find the longest common contiguous run in a pair of sequences. Let $D[i,j]$ be the length of the common suffix of the first $i$ and $j$ items. A matching pair of final items extends the suffix for $(i-1,j-1)$ by one. A mismatch gives zero because no nonempty common suffix can end in two different items. Inspect the maximum entry over the entire table. The optimum does not have to reach either sequence's final item.

For abxcd and abyd, the longest common substring is ab, of length two. The common subsequence abd has length three because it can skip the mismatches. In the implementation, the current row starts at zero and the preceding row supplies every dependency. Its space usage is linear in the shorter sequence, and time is the product of the lengths.

```python
def common_substring_length(a, b):
    if len(b) > len(a):
        a, b = b, a
    previous = [0] * (len(b) + 1)
    best = 0
    for item in a:
        current = [0] * (len(b) + 1)
        for j, other in enumerate(b, 1):
            if item == other:
                current[j] = previous[j - 1] + 1
                best = max(best, current[j])
        previous = current
    return best

assert common_substring_length("abxcd", "abyd") == 2
assert common_substring_length("abc", "zabcx") == 3
assert common_substring_length("", "abc") == 0
```

## Grid paths

**Unique paths** in an $m\times n$ grid moving right or down: `dp[i][j] = dp[i-1][j] + dp[i][j-1]`, which equals $\binom{m+n-2}{m-1}$ (Chapter 109); with obstacles, set obstacle cells to 0. **Minimum path sum** replaces the sum by a minimum plus the cell's cost. **Maximal square** of 1s: `dp[i][j]` = side of the largest square of 1s with bottom-right corner at $(i,j)$: $1+\min(\text{dp}[i-1][j],\text{dp}[i][j-1],\text{dp}[i-1][j-1])$ if the cell is 1; the minimum is correct because a square of side $s$ ending at $(i,j)$ requires squares of side $s-1$ ending at the three neighbours. **Dungeon game** (minimum initial health to reach the princess with health always positive) must be computed **backwards** from the destination: the minimum health needed when entering a cell depends on the future, not the past, so the natural state is "minimum health needed to finish from here". Choosing the direction of the DP is part of choosing the state.

## Interval DP

When the problem is about a contiguous range and the answer for a range combines answers for sub-ranges split at some point, the state is the interval $[i,j]$, computed in order of increasing length.

**Longest palindromic subsequence**: `dp[i][j]` for the substring $s[i..j]$: if $s_i=s_j$, $\text{dp}[i+1][j-1]+2$; else $\max(\text{dp}[i+1][j],\text{dp}[i][j-1])$. (It equals the LCS of $s$ and its reverse.) **Palindromic substrings** count and **longest palindromic substring** use the boolean table `pal[i][j]` or expand around centres in $O(n^2)$ with $O(1)$ memory (Manacher's algorithm gives $O(n)$, Chapter 126). **Palindrome partitioning II** (minimum cuts so that every piece is a palindrome): `cuts[i]` = minimum cuts for the prefix ending at $i$, minimizing over palindromic last pieces, with `pal` precomputed: $O(n^2)$.

**Matrix-chain multiplication** (parenthesize a product of matrices to minimize scalar multiplications): `dp[i][j]` = minimum cost to multiply matrices $i..j$; the last multiplication splits at some $k$: $\min_k\text{dp}[i][k]+\text{dp}[k+1][j]+p_{i-1}p_kp_j$. $O(n^3)$.

**Burst balloons** (bursting balloon $i$ earns $a_{i-1}a_ia_{i+1}$ with current neighbours; maximize the total): thinking about which balloon to burst **first** fails, because the neighbours change. Think instead about which balloon in the open interval $(i,j)$ is burst **last**: its neighbours at that time are the interval's boundaries $i$ and $j$, and the two sides are independent subproblems: $\text{dp}[i][j]=\max_{i< k< j}\text{dp}[i][k]+\text{dp}[k][j]+a_ia_ka_j$, with sentinel balloons of value 1 at both ends. Choosing the "last" decision to make subproblems independent is a powerful general idea in interval DP.

**Minimum cost to cut a stick** and **optimal binary search trees** follow the same pattern; the latter admits Knuth's optimization to $O(n^2)$ (Chapter 120).

## State-machine DP

Some problems are naturally modelled as a small automaton whose state changes with each element; the DP tracks the best value in each automaton state.

**Best time to buy and sell stock** variants: with unlimited transactions, the states are "holding" and "not holding": $\text{hold}=\max(\text{hold},\ \text{free}-p)$, $\text{free}=\max(\text{free},\ \text{hold}+p)$, computed from the previous day's values. **With a cooldown** (a day of rest after selling), add a "just sold" state: $\text{sold}=\text{hold}+p$, $`\text{rest}=\max(\text{rest},\ \text{sold}_{\text{prev}})`$, and buying is allowed only from `rest`. **With a transaction fee**, subtract the fee on selling. **With at most $k$ transactions**, index the states by the number of transactions used: $\text{hold}[t]$ and $\text{free}[t]$ for $t=0..k$, $O(nk)$; when $k\ge n/2$ the limit is not binding and the unlimited version applies. Updating all states "simultaneously" from the previous day's values (with temporary copies or careful update order) is the usual implementation detail.

**Other state machines**: counting strings that avoid a pattern (states are the automaton of the pattern, Chapter 126), "paint house" (state = colour of the previous house), "student attendance record" (states = absences so far and current run of lates), and "number of ways to stay in the same place".

## Counting modulo a prime

Counting DPs often produce huge numbers, and problems ask for the count modulo $10^9+7$. Reduce after every addition and multiplication (Chapter 109); in Python this keeps numbers small and fast. Subtraction modulo $p$ is safe in Python because `%` returns non-negative values; in other languages add $p$ before reducing.

## Theory of dynamic programming

The method above (state, transition, base case, order, answer) is how dynamic programs are built. This section supplies the theory an expert interviewer probes behind it: why a recurrence over states is correct and what algebra it needs; how to recover an optimal alignment in linear space; why edit distance and the longest common subsequence are not expected to have much faster algorithms; how pseudo-polynomial time relates to NP-hardness, and how to approximate knapsack to any accuracy; and the duality theorem behind the patience-sorting algorithm for the longest increasing subsequence.

### Dynamic programming as paths in a DAG, over a semiring

Every dynamic program defines a directed acyclic graph: states are vertices, and a transition that builds state $v$ from state $u$ is an edge labelled with what the transition contributes. The evaluation order is a topological order of this DAG. A DP computes, for each state, an aggregate over all paths from the base states, and the **principle of optimality** (Bellman, 1957) is the statement that this aggregate can be computed edge by edge: the best (or total) over paths into $v$ is obtained from the best (or total) over paths into each predecessor $u$, extended by the edge $u\to v$.

The principle holds whenever the aggregation forms a **semiring**: an "addition" $\oplus$ that combines alternative paths and a "multiplication" $\otimes$ that extends a path by an edge, with $\otimes$ distributing over $\oplus$, that is, $a\otimes(b\oplus c)=(a\otimes b)\oplus(a\otimes c)$. Distributivity is exactly what lets the DP combine the alternatives at $u$ before extending them, instead of extending every path separately. Common instances are $(\min,+)$ for shortest or cheapest structures, $(\max,+)$ for longest or most valuable, $(+,\times)$ for counting, $(\lor,\land)$ for feasibility and $(\max,\times)$ for most probable derivations (the Viterbi algorithm). The same DAG solved in different semirings answers different questions, and recognising this saves work: the counting and the optimisation versions of a problem share their state design.

The semiring view also explains the most frequent counting bug. Optimisation in $(\min,+)$ tolerates a path being represented several times, because $\min$ is idempotent ($a\oplus a=a$); counting in $(+,\times)$ does not. A counting DP is correct only if every object corresponds to exactly one path. The coin-change example of the earlier section is the illustration: with amounts as states and one edge per coin, paths are *ordered* sequences of coins, so the DP counts compositions; counting combinations requires a state design in which each multiset has one path (coins processed in a fixed order, the outer loop over coins).

```python
import bisect, itertools, random

def t119_dag_dp(n_states, edges, start, plus, times, zero, one):
    """Generic DP over a DAG whose states 0..n-1 are in topological order: value of all paths from start."""
    value = [zero] * n_states
    value[start] = one
    for u in range(n_states):
        for v, label in edges.get(u, []):
            value[v] = plus(value[v], times(value[u], label))
    return value

t119_coins, t119_amount = (1, 2, 5), 12
# states are amounts; edges add one coin. Ordered sequences of coins are paths.
t119_edges = {a: [(a + c, c) for c in t119_coins if a + c <= t119_amount] for a in range(t119_amount + 1)}
t119_count = t119_dag_dp(t119_amount + 1, t119_edges, 0, lambda x, y: x + y, lambda x, c: x, 0, 1)
t119_fewest = t119_dag_dp(t119_amount + 1, t119_edges, 0, min, lambda x, c: x + 1, float('inf'), 0)
t119_feasible = t119_dag_dp(t119_amount + 1, t119_edges, 0, lambda x, y: x or y, lambda x, c: x, False, True)
t119_brute = sum(1 for k in range(t119_amount + 1) for seq in itertools.product(t119_coins, repeat=k)
                 if sum(seq) == t119_amount)
assert t119_count[t119_amount] == t119_brute
print(f'one DAG, three semirings for amount {t119_amount}: ordered ways {t119_count[t119_amount]} '
      f'(brute force {t119_brute}), fewest coins {t119_fewest[t119_amount]}, reachable {t119_feasible[t119_amount]}')
```

On the DAG whose states are amounts from 0 to 12 and whose edges add a coin of value 1, 2 or 5, the counting semiring gives 372 paths, which brute-force enumeration confirms are the ordered sequences; the $(\min,+)$ semiring gives the fewest coins (3), and the Boolean semiring gives feasibility.

### Linear-space alignment: Hirschberg's algorithm

The LCS and edit-distance tables need $O(mn)$ memory to reconstruct an optimal alignment, although the *length* needs only two rows. **Hirschberg's algorithm** (1975) reconstructs it in $O(mn)$ time and $O(m+n)$ space. Split $a$ at its middle, $a=a_1a_2$. Compute, in linear space, the last row of the LCS table of $a_1$ against every prefix of $b$, and the last row of the table of the reversed $a_2$ against every reversed suffix of $b$. Some optimal alignment pairs $a_1$ with a prefix $b[:k]$ and $a_2$ with the suffix $b[k:]$; the best split point $k$ maximises the sum of the two rows. Recurse on $(a_1,b[:k])$ and $(a_2,b[k:])$ and concatenate.

*Correctness:* every common subsequence of $a$ and $b$ splits into a part common to $a_1$ and some prefix $b[:k]$ and a part common to $a_2$ and $b[k:]$, so $\mathrm{LCS}(a,b)=\max_k\big(\mathrm{LCS}(a_1,b[:k])+\mathrm{LCS}(a_2,b[k:])\big)$, which the two rows compute for every $k$ at once. *Time:* the top level fills $mn$ cells; the two subproblems have sizes $\frac m2\times k$ and $\frac m2\times(n-k)$, filling $\frac m2n$ cells together, so the levels form the geometric series $mn(1+\frac12+\frac14+\dots)\le2mn$. Memory is the two rows plus the recursion stack. The same scheme gives linear-space edit-distance alignment and is how sequence aligners handle long genomes.

### Why alignment is quadratic: conditional lower bounds

Edit distance and LCS have resisted strongly subquadratic algorithms for fifty years. The best general improvement is a logarithmic factor: the "four Russians" technique precomputes all small blocks of the table and achieves $O(n^2/\log n)$ for constant alphabets (Masek and Paterson, 1980), and bit-parallel algorithms compute LCS rows $w$ cells at a time, $O(n^2/w)$ on a word RAM. Fine-grained complexity explains the barrier (Chapter 105): an $O(n^{2-\varepsilon})$ algorithm for edit distance would refute the strong exponential time hypothesis (Backurs and Indyk, STOC 2015), and the same holds for LCS (Abboud, Backurs and Vassilevska Williams, FOCS 2015; Bringmann and Künnemann, FOCS 2015). The reductions encode orthogonal-vectors instances as strings whose alignments must "choose" a pair of vectors. Practical speed-ups therefore change the problem: banded DP when the distance is at most $k$ ($`O(nk)`$), approximation (edit distance can be approximated within a constant factor in subquadratic time, a 2018 breakthrough by Chakraborty, Das, Goldenberg, Koucký and Saks), or filtering with hashes and seeds.

### Pseudo-polynomial time and an approximation scheme for knapsack

The 0/1 knapsack DP runs in $O(nW)$, which looks polynomial but is not: the input encodes $W$ in $\log_2W$ bits, so $nW$ is exponential in the input length. Knapsack is NP-hard (subset sum reduces to it with $v_i=w_i$), so no polynomial algorithm is expected, and the DP is called **pseudo-polynomial**: polynomial in the numeric values. Problems that stay NP-hard even when all numbers are bounded by a polynomial in $n$ (bin packing, 3-partition) are **strongly NP-hard** and have no pseudo-polynomial algorithm unless P = NP.

The DP can instead be indexed by value: let $\ell_s$ be the least weight of a subset with total value exactly $s$; this costs $O(nV)$ for total value $V$. **Value scaling** turns it into an approximation scheme (Ibarra and Kim, 1975). Given $\varepsilon>0$, discard items heavier than the capacity, let $v_{\max}$ be the largest remaining value and $K=\varepsilon v_{\max}/n$, round values down to $v_i'=\lfloor v_i/K\rfloor$, and solve the scaled problem exactly; its total scaled value is at most $n\cdot n/\varepsilon$, so the DP costs $O(n^3/\varepsilon)$, polynomial in both $n$ and $1/\varepsilon$, a **fully polynomial-time approximation scheme**. *Guarantee:* let $S$ be the set returned and $O$ an optimal set. Then

```math
\sum_{i\in S}v_i\ge K\sum_{i\in S}v_i'\ge K\sum_{i\in O}v_i'\ge\sum_{i\in O}(v_i-K)\ge\mathrm{OPT}-nK=\mathrm{OPT}-\varepsilon v_{\max}\ge(1-\varepsilon)\mathrm{OPT},
```

using, in order, rounding down, the optimality of $S$ for the scaled values, $Kv_i'>v_i-K$, $\vert O\vert\le n$, and $\mathrm{OPT}\ge v_{\max}$ (the most valuable item fits on its own). Strongly NP-hard problems cannot have such a scheme unless P = NP, which is the precise sense in which knapsack is "the easiest NP-hard problem".

```python
def t119_lcs_row(a, b, counter):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            counter[0] += 1
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev

def t119_hirschberg(a, b, counter):
    if not a or not b:
        return ''
    if len(a) == 1:
        return a if a in b else ''
    mid = len(a) // 2
    forward = t119_lcs_row(a[:mid], b, counter)
    backward = t119_lcs_row(a[mid:][::-1], b[::-1], counter)
    k = max(range(len(b) + 1), key=lambda j: forward[j] + backward[len(b) - j])
    return t119_hirschberg(a[:mid], b[:k], counter) + t119_hirschberg(a[mid:], b[k:], counter)

def t119_is_subsequence(s, t):
    it = iter(t)
    return all(ch in it for ch in s)

t119_rng = random.Random(119)
for _ in range(300):
    a = ''.join(t119_rng.choice('ACGT') for _ in range(t119_rng.randint(0, 30)))
    b = ''.join(t119_rng.choice('ACGT') for _ in range(t119_rng.randint(0, 30)))
    s = t119_hirschberg(a, b, [0])
    assert len(s) == t119_lcs_row(a, b, [0])[-1] and t119_is_subsequence(s, a) and t119_is_subsequence(s, b)
for t119_n in (200, 800):
    a = ''.join(t119_rng.choice('ACGT') for _ in range(t119_n))
    b = ''.join(t119_rng.choice('ACGT') for _ in range(t119_n))
    counter = [0]
    s = t119_hirschberg(a, b, counter)
    print(f'n={t119_n}: Hirschberg LCS length {len(s)}, cells computed {counter[0]:,} = {counter[0] / t119_n ** 2:.2f} mn '
          f'(bound 2mn), memory O(n) per row')
def t119_knapsack_exact(weights, values, capacity):
    best = [0] * (capacity + 1)
    for w, v in zip(weights, values):
        for c in range(capacity, w - 1, -1):
            best[c] = max(best[c], best[c - w] + v)
    return best[capacity]

def t119_knapsack_fptas(weights, values, capacity, eps):
    """Ibarra-Kim scaling: exact DP over scaled values; returns the true value of the chosen set."""
    items = [(w, v) for w, v in zip(weights, values) if w <= capacity]
    if not items:
        return 0
    K = eps * max(v for _, v in items) / len(items)
    scaled = [int(v // K) for _, v in items]
    top = sum(scaled)
    INF = float('inf')
    lightest = [0] + [INF] * top              # lightest[s] = minimum weight reaching scaled value s
    chosen = [frozenset()] + [None] * top
    for i, ((w, v), sv) in enumerate(zip(items, scaled)):
        for s in range(top, sv - 1, -1):
            if lightest[s - sv] + w < lightest[s]:
                lightest[s], chosen[s] = lightest[s - sv] + w, chosen[s - sv] | {i}
    best = max(s for s in range(top + 1) if lightest[s] <= capacity)
    return sum(items[i][1] for i in chosen[best])

t119_worst = {0.5: 1.0, 0.1: 1.0}
for _ in range(200):
    n = t119_rng.randint(1, 15)
    weights = [t119_rng.randint(1, 30) for _ in range(n)]
    values = [t119_rng.randint(1, 1000) for _ in range(n)]
    capacity = t119_rng.randint(1, 100)
    exact = t119_knapsack_exact(weights, values, capacity)
    for eps in t119_worst:
        approx = t119_knapsack_fptas(weights, values, capacity, eps)
        assert approx <= exact and (exact == 0 or approx >= (1 - eps) * exact)
        if exact:
            t119_worst[eps] = min(t119_worst[eps], approx / exact)
print('FPTAS worst ratio over 200 instances:', {eps: round(r, 3) for eps, r in t119_worst.items()})
```

Hirschberg's alignment has the optimal LCS length and is a common subsequence of both strings on 300 random pairs; on strings of 200 and 800 letters it computed $1.99mn$ and $2.00mn$ cells, the bound proved above. Over 200 random knapsack instances, the approximation scheme returned at least $0.89$ of the optimum with $\varepsilon=0.5$ and at least $0.977$ with $\varepsilon=0.1$, inside the guarantees $1-\varepsilon$ and typically far above them.

### Patience sorting, Mirsky's theorem and Erdős–Szekeres

The $O(n\log n)$ LIS algorithm is the greedy algorithm for a covering problem. Deal the sequence into piles: each element goes onto the leftmost pile whose top is at least the element, or starts a new pile on the right. Each pile is non-increasing. **Theorem.** The number of piles equals the length of the longest strictly increasing subsequence, and it is the minimum number of non-increasing subsequences into which the sequence can be partitioned. *Proof.* An increasing subsequence uses at most one element from each non-increasing subsequence of any partition, so its length is at most the number of parts: LIS $\le$ any partition's size $\le$ the number of piles. Conversely, when an element is placed on pile $j>1$, the top of pile $j-1$ at that moment is smaller than it (otherwise it would have gone there) and appears earlier; following these links from any element of the last pile gives an increasing subsequence with one element per pile. So the number of piles is at most the LIS, and the inequalities are equalities. $\square$ This is the dual form of Dilworth's theorem for the partial order "earlier and smaller", known as Mirsky's theorem: the longest chain equals the minimum number of antichains covering the set. The `tails` array of the earlier section is exactly the list of pile tops.

A corollary is the **Erdős–Szekeres theorem** (1935): every sequence of more than $rs$ distinct numbers has an increasing subsequence of length $r+1$ or a decreasing subsequence of length $s+1$. If the LIS has length at most $r$, there are at most $r$ piles, and some pile holds more than $s$ elements; with distinct values, a non-increasing pile is strictly decreasing.

```python
def t119_patience(seq):
    """Greedy cover by non-increasing piles; returns the piles."""
    piles, tops = [], []
    for x in seq:
        i = bisect.bisect_left(tops, x)          # leftmost pile whose top is >= x
        if i == len(piles):
            piles.append([x]); tops.append(x)
        else:
            piles[i].append(x); tops[i] = x
    return piles

def t119_lis_brute(seq):
    return max((k for k in range(len(seq) + 1) for sub in itertools.combinations(seq, k)
                if all(p < q for p, q in zip(sub, sub[1:]))), default=0)

for _ in range(300):
    seq = [t119_rng.randint(0, 6) for _ in range(t119_rng.randint(0, 10))]
    piles = t119_patience(seq)
    assert all(all(p >= q for p, q in zip(pile, pile[1:])) for pile in piles)
    assert len(piles) == t119_lis_brute(seq)
for r, s in ((3, 3), (4, 5), (6, 6)):
    for _ in range(200):
        perm = t119_rng.sample(range(1000), r * s + 1)
        longest_up = len(t119_patience(perm))
        longest_down = len(t119_patience([-x for x in perm]))
        assert longest_up > r or longest_down > s
print('patience piles = LIS on 300 sequences; Erdos-Szekeres holds on 600 permutations of length rs + 1')
```

The number of piles equals the brute-force LIS length on 300 random sequences with repeated values, every pile is non-increasing, and the Erdős–Szekeres bound holds on 600 random permutations of length $rs+1$ for three pairs $(r,s)$.

## Implementation laboratory

The laboratory implements every DP of the chapter and checks each against a brute force (exhaustive search over choices) on small random inputs; it also demonstrates the two loop-order subtleties (combinations versus compositions in coin change, and backward versus forward capacity loops in knapsack).

```python
import random, itertools, bisect, math
from functools import cache

rng = random.Random(119)

def check(fast, slow, gen, trials=500):
    for _ in range(trials):
        args = gen()
        assert fast(*args) == slow(*args), (args, fast(*args), slow(*args))

def rob(a):
    prev2 = prev1 = 0
    for x in a:
        prev2, prev1 = prev1, max(prev1, prev2 + x)
    return prev1
def rob_circle(a):
    return a[0] if len(a) == 1 else max(rob(a[1:]), rob(a[:-1])) if a else 0
def rob_brute(a, circle=False):
    best = 0
    for mask in range(1 << len(a)):
        idx = [i for i in range(len(a)) if mask >> i & 1]
        if any(j - i == 1 for i, j in zip(idx, idx[1:])):
            continue
        if circle and len(a) > 1 and 0 in idx and len(a) - 1 in idx:
            continue
        best = max(best, sum(a[i] for i in idx))
    return best
check(rob, rob_brute, lambda: ([rng.randint(0, 9) for _ in range(rng.randint(0, 10))],))
check(rob_circle, lambda a: rob_brute(a, True), lambda: ([rng.randint(0, 9) for _ in range(rng.randint(0, 10))],))

def decode_ways(s):
    dp = [1] + [0] * len(s)
    for i in range(1, len(s) + 1):
        if s[i - 1] != "0":
            dp[i] += dp[i - 1]
        if i >= 2 and 10 <= int(s[i - 2:i]) <= 26:
            dp[i] += dp[i - 2]
    return dp[-1]
def decode_brute(s):
    if not s:
        return 1
    total = 0
    if s[0] != "0":
        total += decode_brute(s[1:])
        if len(s) >= 2 and 10 <= int(s[:2]) <= 26:
            total += decode_brute(s[2:])
    return total
check(decode_ways, decode_brute, lambda: ("".join(rng.choice("0122367") for _ in range(rng.randint(0, 9))),))

def word_break(s, words):
    words, L = set(words), max(map(len, words), default=0)
    dp = [True] + [False] * len(s)
    for i in range(1, len(s) + 1):
        dp[i] = any(dp[j] and s[j:i] in words for j in range(max(0, i - L), i))
    return dp[-1]
def word_break_brute(s, words):
    return s == "" or any(s.startswith(w) and word_break_brute(s[len(w):], words) for w in words if w)
check(word_break, word_break_brute, lambda: ("".join(rng.choice("ab") for _ in range(rng.randint(0, 9))),
                                            ["".join(rng.choice("ab") for _ in range(rng.randint(1, 3))) for _ in range(3)]))

def denominations(coins, amount):
    coins = set(coins)
    if amount < 0 or any(c <= 0 for c in coins):
        raise ValueError("use positive denominations and a nonnegative amount")
    return coins

def coin_min(coins, A):
    coins = denominations(coins, A)
    dp = [0] + [math.inf] * A
    for a in range(1, A + 1):
        dp[a] = 1 + min((dp[a - c] for c in coins if c <= a), default=math.inf)
    return dp[A] if dp[A] < math.inf else -1
def coin_combinations(coins, A):
    coins = denominations(coins, A)
    dp = [1] + [0] * A
    for c in coins:
        for a in range(c, A + 1):
            dp[a] += dp[a - c]
    return dp[A]
def coin_sequences(coins, A):
    coins = denominations(coins, A)
    dp = [1] + [0] * A
    for a in range(1, A + 1):
        for c in coins:
            if c <= a:
                dp[a] += dp[a - c]
    return dp[A]
assert coin_combinations([1, 1], 1) == 1
assert coin_sequences([1, 1], 1) == 1
assert coin_combinations([], 0) == coin_sequences([], 0) == 1
assert coin_min([], 1) == -1
for solve in (coin_min, coin_combinations, coin_sequences):
    try:
        solve([0, 1], 1)
    except ValueError:
        pass
    else:
        raise AssertionError("zero is not a denomination")

def coin_brute(coins, A):
    multisets = [c for r in range(A + 1) for c in itertools.combinations_with_replacement(sorted(coins), r) if sum(c) == A]
    sequences = sum(len(set(itertools.permutations(m))) for m in multisets)
    return (min((len(m) for m in multisets), default=-1), len(multisets), sequences)
for _ in range(300):
    coins = sorted(set(rng.randint(1, 5) for _ in range(rng.randint(1, 3)))); A = rng.randint(0, 10)
    assert (coin_min(coins, A), coin_combinations(coins, A), coin_sequences(coins, A)) == coin_brute(coins, A)
print("coins [1, 2, 5], amount 5: combinations", coin_combinations([1, 2, 5], 5), "ordered sequences", coin_sequences([1, 2, 5], 5))

def knapsack_01(items, W):
    dp = [0] * (W + 1)
    for w, v in items:
        for c in range(W, w - 1, -1):          # backwards: each item at most once
            dp[c] = max(dp[c], dp[c - w] + v)
    return dp[W]
def knapsack_forward(items, W):              # the forward loop = unbounded knapsack
    dp = [0] * (W + 1)
    for w, v in items:
        for c in range(w, W + 1):
            dp[c] = max(dp[c], dp[c - w] + v)
    return dp[W]
def knapsack_brute(items, W, unbounded=False):
    if unbounded:
        @cache
        def best(c):
            return max([0] + [v + best(c - w) for w, v in items if w <= c])
        return best(W)
    return max(sum(v for w, v in s) for r in range(len(items) + 1) for s in itertools.combinations(items, r)
               if sum(w for w, v in s) <= W)
for _ in range(300):
    items = [(rng.randint(1, 6), rng.randint(1, 9)) for _ in range(rng.randint(0, 6))]; W = rng.randint(0, 12)
    assert knapsack_01(items, W) == knapsack_brute(items, W)
    assert knapsack_forward(items, W) == knapsack_brute(items, W, unbounded=True)
print("items [(3, 5)], W = 9: 0/1 backward loop", knapsack_01([(3, 5)], 9), " forward loop", knapsack_forward([(3, 5)], 9))

def target_sum_ways(nums, T):
    total = sum(nums)
    if (total + T) % 2 or abs(T) > total:
        return 0
    P = (total + T) // 2; dp = [1] + [0] * P
    for x in nums:
        for s in range(P, x - 1, -1):
            dp[s] += dp[s - x]
    return dp[P]
check(target_sum_ways, lambda nums, T: sum(sum(s * x for s, x in zip(signs, nums)) == T for signs in itertools.product((1, -1), repeat=len(nums))),
      lambda: ([rng.randint(0, 4) for _ in range(rng.randint(0, 7))], rng.randint(-6, 6)))

def can_partition(nums):
    total = sum(nums)
    if total % 2:
        return False
    bits = 1
    for x in nums:
        bits |= bits << x
    return bool(bits >> (total // 2) & 1)
check(can_partition, lambda nums: any(2 * sum(c) == sum(nums) for r in range(len(nums) + 1) for c in itertools.combinations(nums, r)),
      lambda: ([rng.randint(1, 9) for _ in range(rng.randint(0, 8))],))

def lis_quadratic(a):
    dp = [1] * len(a)
    for i in range(len(a)):
        for j in range(i):
            if a[j] < a[i]:
                dp[i] = max(dp[i], dp[j] + 1)
    return max(dp, default=0)
def lis_patience(a, strict=True):
    tails = []
    for x in a:
        k = (bisect.bisect_left if strict else bisect.bisect_right)(tails, x)
        if k == len(tails):
            tails.append(x)
        else:
            tails[k] = x
    return len(tails)
def lis_brute(a, strict=True):
    ok = (lambda c: all(x < y for x, y in zip(c, c[1:]))) if strict else (lambda c: all(x <= y for x, y in zip(c, c[1:])))
    return max((len(c) for r in range(len(a) + 1) for c in itertools.combinations(a, r) if ok(c)), default=0)
for _ in range(400):
    a = [rng.randint(0, 6) for _ in range(rng.randint(0, 10))]
    assert lis_quadratic(a) == lis_patience(a) == lis_brute(a)
    assert lis_patience(a, strict=False) == lis_brute(a, strict=False)

def max_envelopes(env):
    env = sorted(env, key=lambda e: (e[0], -e[1]))
    return lis_patience([h for _, h in env])
def envelopes_brute(env):
    best = 0
    for r in range(len(env) + 1):
        for p in itertools.permutations(env, r):
            if all(a[0] < b[0] and a[1] < b[1] for a, b in zip(p, p[1:])):
                best = max(best, r)
    return best
check(max_envelopes, envelopes_brute, lambda: ([(rng.randint(1, 4), rng.randint(1, 4)) for _ in range(rng.randint(0, 6))],), 200)

def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            cur[j] = prev[j - 1] + 1 if a[i - 1] == b[j - 1] else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]
def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = prev[j - 1] if a[i - 1] == b[j - 1] else 1 + min(prev[j], cur[j - 1], prev[j - 1])
        prev = cur
    return prev[-1]
@cache
def edit_brute(a, b):
    if not a or not b:
        return len(a) + len(b)
    if a[0] == b[0]:
        return edit_brute(a[1:], b[1:])
    return 1 + min(edit_brute(a[1:], b), edit_brute(a, b[1:]), edit_brute(a[1:], b[1:]))
def distinct_subsequences(s, t):
    dp = [1] + [0] * len(t)
    for ch in s:
        for j in range(len(t), 0, -1):          # backwards so each character of s is used once per j
            if t[j - 1] == ch:
                dp[j] += dp[j - 1]
    return dp[-1]
def interleave(a, b, c):
    if len(a) + len(b) != len(c):
        return False
    dp = [[False] * (len(b) + 1) for _ in range(len(a) + 1)]; dp[0][0] = True
    for i in range(len(a) + 1):
        for j in range(len(b) + 1):
            if i and a[i - 1] == c[i + j - 1] and dp[i - 1][j]: dp[i][j] = True
            if j and b[j - 1] == c[i + j - 1] and dp[i][j - 1]: dp[i][j] = True
    return dp[-1][-1]
rs = lambda n: "".join(rng.choice("abc") for _ in range(rng.randint(0, n)))
for _ in range(400):
    a, b = rs(7), rs(7)
    subs = lambda s: {"".join(c) for r in range(len(s) + 1) for c in itertools.combinations(s, r)}
    assert lcs(a, b) == max(len(x) for x in subs(a) & subs(b))
    assert edit_distance(a, b) == edit_brute(a, b)
    t = rs(3)
    assert distinct_subsequences(a, t) == sum(1 for c in itertools.combinations(range(len(a)), len(t)) if "".join(a[i] for i in c) == t)
    c = rs(6); x, y = rs(3), rs(3)
    def brute_il(a, b, c):
        if len(a) + len(b) != len(c): return False
        for pos in itertools.combinations(range(len(c)), len(a)):
            ai = iter(a); bi = iter(b)
            if "".join(next(ai) if k in pos else next(bi) for k in range(len(c))) == c:
                return True
        return False
    assert interleave(x, y, c) == brute_il(x, y, c)
    order = sorted(rng.sample(range(len(x) + len(y)), len(x))) if x + y else []
    xi, yi = iter(x), iter(y)
    woven = "".join(next(xi) if k in order else next(yi) for k in range(len(x) + len(y)))
    assert interleave(x, y, woven)

def maximal_square(grid):
    m, n = len(grid), len(grid[0]); dp = [[0] * (n + 1) for _ in range(m + 1)]; best = 0
    for i in range(m):
        for j in range(n):
            if grid[i][j]:
                dp[i + 1][j + 1] = 1 + min(dp[i][j + 1], dp[i + 1][j], dp[i][j]); best = max(best, dp[i + 1][j + 1])
    return best * best
def dungeon(d):
    m, n = len(d), len(d[0]); need = [[math.inf] * (n + 1) for _ in range(m + 1)]
    need[m][n - 1] = need[m - 1][n] = 1
    for i in range(m - 1, -1, -1):
        for j in range(n - 1, -1, -1):
            need[i][j] = max(1, min(need[i + 1][j], need[i][j + 1]) - d[i][j])
    return need[0][0]
for _ in range(300):
    m, n = rng.randint(1, 5), rng.randint(1, 5)
    g = [[int(rng.random() < 0.7) for _ in range(n)] for _ in range(m)]
    best = max([s * s for s in range(1, min(m, n) + 1) for i in range(m - s + 1) for j in range(n - s + 1)
                if all(g[i + a][j + b] for a in range(s) for b in range(s))], default=0)
    assert maximal_square(g) == best
    d = [[rng.randint(-6, 4) for _ in range(n)] for _ in range(m)]
    def min_health_brute():
        best = math.inf
        for moves in set(itertools.permutations("D" * (m - 1) + "R" * (n - 1))):
            i = j = 0; total = d[0][0]; lowest = total
            for mv in moves:
                i, j = (i + 1, j) if mv == "D" else (i, j + 1); total += d[i][j]; lowest = min(lowest, total)
            best = min(best, max(1, 1 - lowest))
        return best
    assert dungeon(d) == min_health_brute()

def longest_pal_subseq(s):
    n = len(s); dp = [[0] * n for _ in range(n)]
    for i in range(n - 1, -1, -1):
        dp[i][i] = 1
        for j in range(i + 1, n):
            dp[i][j] = dp[i + 1][j - 1] + 2 if s[i] == s[j] else max(dp[i + 1][j], dp[i][j - 1])
    return dp[0][n - 1] if n else 0
def min_pal_cuts(s):
    n = len(s); pal = [[False] * n for _ in range(n)]; cuts = [0] * n
    for j in range(n):
        cuts[j] = j
        for i in range(j + 1):
            if s[i] == s[j] and (j - i < 2 or pal[i + 1][j - 1]):
                pal[i][j] = True
                cuts[j] = 0 if i == 0 else min(cuts[j], cuts[i - 1] + 1)
    return cuts[-1] if n else 0
def burst_balloons(a):
    a = [1] + a + [1]; n = len(a); dp = [[0] * n for _ in range(n)]
    for length in range(2, n):
        for i in range(n - length):
            j = i + length
            dp[i][j] = max(dp[i][k] + dp[k][j] + a[i] * a[k] * a[j] for k in range(i + 1, j))
    return dp[0][n - 1]
def burst_brute(a):
    if not a:
        return 0
    return max((a[i - 1] if i else 1) * a[i] * (a[i + 1] if i + 1 < len(a) else 1) + burst_brute(a[:i] + a[i + 1:]) for i in range(len(a)))
def matrix_chain(p):
    n = len(p) - 1; dp = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            dp[i][j] = min(dp[i][k] + dp[k + 1][j] + p[i] * p[k + 1] * p[j + 1] for k in range(i, j))
    return dp[0][n - 1] if n else 0
@cache
def chain_brute(p):
    if len(p) <= 2:
        return 0
    return min(chain_brute(p[:k + 1]) + chain_brute(p[k:]) + p[0] * p[k] * p[-1] for k in range(1, len(p) - 1))
for _ in range(300):
    s = rs(8)
    assert longest_pal_subseq(s) == max((r for r in range(len(s) + 1) for c in itertools.combinations(s, r) if c == c[::-1]), default=0)
    if s:
        def cuts_brute(s):
            return 0 if s == s[::-1] else min(1 + cuts_brute(s[i:]) for i in range(1, len(s)) if s[:i] == s[:i][::-1])
        assert min_pal_cuts(s) == cuts_brute(s)
    a = [rng.randint(1, 5) for _ in range(rng.randint(0, 6))]
    assert burst_balloons(a) == burst_brute(a)
    p = tuple(rng.randint(1, 9) for _ in range(rng.randint(2, 7)))
    assert matrix_chain(list(p)) == chain_brute(p)

def stock_cooldown(prices):
    hold, sold, rest = -math.inf, -math.inf, 0
    for p in prices:
        hold, sold, rest = max(hold, rest - p), hold + p, max(rest, sold)
    return max(sold, rest)
def stock_k(prices, k):
    hold = [-math.inf] * (k + 1); free = [0] * (k + 1)
    for p in prices:
        for t in range(k, 0, -1):
            free[t] = max(free[t], hold[t] + p)
            hold[t] = max(hold[t], free[t - 1] - p)
    return max(free)
def stock_brute(prices, k=None, cooldown=False):
    @cache
    def go(i, holding, used, cool):
        if i == len(prices):
            return 0
        best = go(i + 1, holding, used, False)
        if holding:
            best = max(best, prices[i] + go(i + 1, False, used, cooldown))
        elif not cool and (k is None or used < k):
            best = max(best, -prices[i] + go(i + 1, True, used + 1, False))
        return best
    return go(0, False, 0, False)
for _ in range(300):
    prices = [rng.randint(1, 9) for _ in range(rng.randint(0, 9))]; k = rng.randint(0, 3)
    assert stock_cooldown(prices) == stock_brute(prices, cooldown=True)
    assert stock_k(prices, k) == stock_brute(prices, k=k)
print("all dynamic-programming checks pass")
```

All checks pass in the recorded run: every DP agrees with an exhaustive search on 200–500 random small inputs, including house robber in a line and a circle, decode ways with zeros, word break, the three coin-change questions (the run prints 4 combinations and 9 ordered sequences for amount 5 with coins 1, 2 and 5), the 0/1 and unbounded knapsacks (the run prints 5 for one item of weight 3 and value 5 with capacity 9 under the backward loop, and 15 under the forward loop, which takes the item three times), target sum, equal partition with a bitset, LIS by both methods and for non-strict order, Russian-doll envelopes with the descending tie-break, LCS, edit distance, distinct subsequences, interleaving, maximal square, the dungeon game computed backwards, longest palindromic subsequence, minimum palindrome cuts, burst balloons, matrix-chain ordering, and the stock problems with a cooldown and with at most $k$ transactions.

## Interview questions with model answers

**"How do you recognize a DP problem?"** The brute-force recursion revisits the same subproblems (overlapping subproblems), and optimal answers are built from optimal answers of subproblems; typical phrasings are counting ways, minimum or maximum over choices, and feasibility over sequences.

**"Top-down or bottom-up?"** Top-down is faster to derive and computes only reachable states; bottom-up avoids recursion limits and call overhead and enables memory optimization. Either is acceptable; say why you chose.

**"Why does the 0/1 knapsack loop run backwards over capacity?"** So that `dp[c - w]` still refers to the state before the current item was considered; a forward loop allows reusing the item and solves the unbounded problem.

**"Why does the coin-change combinations loop put coins outside?"** It builds combinations in a canonical coin order, counting each multiset once; amounts outside counts ordered sequences.

**"Is the `tails` array in patience sorting an LIS?"** No; it stores the minimum tail for each length, possibly from different subsequences; its length equals the LIS length.

## Hard interview questions with worked answers

**Q1. "Edit distance with $m,n$ up to $10^5$ but the answer known to be at most $k=100$."** Only cells with $|i-j|\le k$ can have values at most $k$, so compute a diagonal band of width $2k+1$: $O(k\cdot\max(m,n))$ time. (Ukkonen's and Myers' algorithms refine this to $O((m+n)k)$ and $O((m+n)D)$.)

**Q2. "Count the number of LIS (strictly increasing subsequences of maximum length)."** Alongside `dp[i]` (length of the LIS ending at $i$), keep `cnt[i]` (number of such subsequences): for each $j< i$ with $a_j< a_i$, if `dp[j] + 1 > dp[i]` then set `dp[i] = dp[j] + 1, cnt[i] = cnt[j]`, else if equal add `cnt[j]`. The answer sums `cnt[i]` over $i$ with maximal `dp[i]`. $O(n^2)$; $O(n\log n)$ with a Fenwick tree over values storing (length, count) pairs (Chapter 124).

**Q3. "The interviewer says your memoized solution is $O(n^2)$ states but runs out of memory at $n=10^4$. What do you do?"** $10^8$ states with Python objects in a dictionary or `lru_cache` need many gigabytes. Convert to bottom-up and keep only the rows that the transition needs (often two rows of $10^4$ integers), or use a NumPy array of a fixed-width integer type; if reconstruction is needed, use Hirschberg's divide and conquer or store compact choice bits.

## Exercises

**Exercise 119.1.** State the five parts (state, transition, base, order, answer) for "minimum number of perfect squares summing to $n$" and give the complexity.

*Solution.* State `dp[k]` = minimum number of squares summing to $k$; transition $\text{dp}[k]=1+\min_{s^2\le k}\text{dp}[k-s^2]$; base `dp[0] = 0`; order $k$ increasing; answer `dp[n]`. $O(n\sqrt n)$. (Lagrange's four-square theorem bounds the answer by 4, which allows an $O(\sqrt n)$ number-theoretic solution.)

**Exercise 119.2.** Explain why `distinct_subsequences` iterates $j$ backwards in its one-row form.

*Solution.* `dp[j]` must be updated from `dp[j - 1]` as it was before processing the current character of $s$; iterating $j$ upwards would use `dp[j - 1]` already updated with the same character, letting one character of $s$ match two positions of $t$. It is the same reason as the backward capacity loop of the 0/1 knapsack.

**Exercise 119.3.** Give the DP for the minimum number of coins when each coin can be used at most once, and its loop order.

*Solution.* A 0/1 knapsack minimizing count: `dp[a] = min(dp[a], dp[a - c] + 1)` for each coin, with $a$ descending.

```python
def coin_min_once(coins, A):
    dp = [0] + [math.inf] * A
    for c in coins:
        for a in range(A, c - 1, -1):
            dp[a] = min(dp[a], dp[a - c] + 1)
    return dp[A] if dp[A] < math.inf else -1
assert coin_min_once([1, 2, 5], 11) == -1 and coin_min_once([1, 2, 5, 3], 11) == 4 and coin_min_once([5, 5, 1], 10) == 2
```

**Exercise 119.4.** Count the ways to decode a digit string where `1`–`26` map to letters (`"226"` has three decodings), and handle zeros correctly.

*Solution.* `dp[i]` = number of decodings of the first $i$ digits: add `dp[i-1]` if digit $i$ is not `0` (a one-digit code), and `dp[i-2]` if the two digits ending at $i$ form a number from 10 to 26. Base `dp[0] = 1`. A `0` can only be the second digit of `10` or `20`, which the rules enforce; a string with an unmatched zero has zero decodings. $O(n)$ time, $O(1)$ memory with two variables.

```python
import random, itertools
from functools import lru_cache

def num_decodings(s):
    prev2, prev = 0, 1                        # dp[i-2], dp[i-1] with dp[0] = 1
    for i, ch in enumerate(s):
        cur = prev if ch != "0" else 0
        if i and 10 <= int(s[i - 1:i + 1]) <= 26: cur += prev2
        prev2, prev = prev, cur
    return prev if s else 0

def brute_decodings(s):
    if not s: return 1
    total = 0
    if s[0] != "0": total += brute_decodings(s[1:])
    if len(s) >= 2 and 10 <= int(s[:2]) <= 26: total += brute_decodings(s[2:])
    return total
r = random.Random(1194)
for _ in range(500):
    s = "".join(r.choice("0122367") for _ in range(r.randint(1, 10)))
    assert num_decodings(s) == brute_decodings(s)
```

**Exercise 119.5.** Find the maximum-area square of 1s in a binary matrix.

*Solution.* `dp[i][j]` = side of the largest all-ones square with bottom-right corner $(i,j)$: zero if the cell is 0, otherwise $1+\min(\text{dp}[i-1][j],\text{dp}[i][j-1],\text{dp}[i-1][j-1])$. *Why the minimum.* A square of side $s$ ending at $(i,j)$ exists exactly when squares of side $s-1$ end at the three neighbours (they overlap to cover all but the corner cell). $O(mn)$.

```python
def max_square(M):
    if not M: return 0
    n, m = len(M), len(M[0]); dp = [[0] * (m + 1) for _ in range(n + 1)]; best = 0
    for i in range(n):
        for j in range(m):
            if M[i][j]:
                dp[i + 1][j + 1] = 1 + min(dp[i][j + 1], dp[i + 1][j], dp[i][j]); best = max(best, dp[i + 1][j + 1])
    return best * best
for _ in range(300):
    M = [[1 if r.random() < 0.7 else 0 for _ in range(r.randint(1, 5))]]; M += [[1 if r.random() < 0.7 else 0 for _ in M[0]] for _ in range(r.randint(0, 4))]
    n, m = len(M), len(M[0])
    brute = max([s * s for s in range(1, min(n, m) + 1) for i in range(n - s + 1) for j in range(m - s + 1)
                 if all(M[a][b] for a in range(i, i + s) for b in range(j, j + s))], default=0)
    assert max_square(M) == brute
```

**Exercise 119.6.** House robber on a circle: houses are in a ring, adjacent houses cannot both be robbed; maximize the total.

*Solution.* The first and last houses are adjacent, so at most one of them is robbed: solve the line problem on houses $0..n-2$ and on $1..n-1$ and take the better (with $n=1$ handled separately). Each line problem is the recurrence `best[i] = max(best[i-1], best[i-2] + a_i)`.

```python
def rob_line(a):
    take = skip = 0
    for x in a: take, skip = skip + x, max(take, skip)
    return max(take, skip)
def rob_circle(a):
    if len(a) == 1: return a[0]
    return max(rob_line(a[:-1]), rob_line(a[1:]))
for _ in range(300):
    a = [r.randint(0, 9) for _ in range(r.randint(1, 10))]; n = len(a)
    brute = max(sum(a[i] for i in S) for k in range(n + 1) for S in itertools.combinations(range(n), k)
                if all((j - i) % n not in (1, n - 1) or n == 1 for i in S for j in S if i < j))
    assert rob_circle(a) == brute
```

**Exercise 119.7.** Compute the minimum path sum from the top to the bottom of a triangle of numbers, moving to adjacent numbers on the row below, using $O(n)$ extra memory.

*Solution.* Process rows from the bottom up: `best[j] = row[j] + min(best[j], best[j+1])`, overwriting a single array that starts as the last row. Bottom-up avoids the boundary cases of the top-down version and leaves the answer in `best[0]`.

```python
def triangle_min(tri):
    best = list(tri[-1])
    for row in reversed(tri[:-1]):
        best = [row[j] + min(best[j], best[j + 1]) for j in range(len(row))]
    return best[0]
for _ in range(300):
    n = r.randint(1, 7); tri = [[r.randint(-5, 9) for _ in range(i + 1)] for i in range(n)]
    def paths(i, j):
        if i == n - 1: return [tri[i][j]]
        return [tri[i][j] + s for s in paths(i + 1, j) + paths(i + 1, j + 1)]
    assert triangle_min(tri) == min(paths(0, 0))
```

**Exercise 119.8.** Count the distinct paths from the top-left to the bottom-right of a grid with obstacles, moving right or down, and explain why the answer for an empty $m\times n$ grid is $\binom{m+n-2}{m-1}$.

*Solution.* `ways[i][j] = ways[i-1][j] + ways[i][j-1]` for free cells and 0 for obstacles, with `ways[0][0] = 1` if the start is free. In an empty grid every path is a sequence of $m-1$ downs and $n-1$ rights in some order, and choosing the positions of the downs among the $m+n-2$ moves determines the path.

```python
import math
def unique_paths(G):
    n, m = len(G), len(G[0]); ways = [[0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            if G[i][j]: continue
            ways[i][j] = 1 if (i, j) == (0, 0) else (ways[i - 1][j] if i else 0) + (ways[i][j - 1] if j else 0)
    return ways[-1][-1]
for m_ in range(1, 7):
    for n_ in range(1, 7):
        assert unique_paths([[0] * n_ for _ in range(m_)]) == math.comb(m_ + n_ - 2, m_ - 1)
for _ in range(200):
    G = [[1 if r.random() < 0.2 else 0 for _ in range(r.randint(1, 5))]]; G += [[1 if r.random() < 0.2 else 0 for _ in G[0]] for _ in range(r.randint(0, 4))]
    n, m = len(G), len(G[0])
    @lru_cache(None)
    def count(i, j):
        if i >= n or j >= m or G[i][j]: return 0
        if (i, j) == (n - 1, m - 1): return 1
        return count(i + 1, j) + count(i, j + 1)
    assert unique_paths(G) == count(0, 0)
```

**Exercise 119.9.** Best time to buy and sell a stock with a cooldown of one day after each sale; maximize profit with unlimited transactions.

*Solution.* A state machine over days with three states: holding a share, just sold (cooldown next day), and free (not holding, may buy). Transitions: `hold = max(hold, free - p)`, `sold = hold + p`, `free = max(free, sold)` (using the previous day's values). The answer is `max(sold, free)` at the end. $O(n)$.

```python
def max_profit_cooldown(prices):
    hold, sold, free = float("-inf"), float("-inf"), 0
    for p in prices:
        hold, sold, free = max(hold, free - p), hold + p, max(free, sold)
    return max(sold, free, 0)
def brute_profit(prices):
    @lru_cache(None)
    def go(i, holding, cooldown):
        if i == len(prices): return 0
        best = go(i + 1, holding, False)
        if holding: best = max(best, prices[i] + go(i + 1, False, True))
        elif not cooldown: best = max(best, -prices[i] + go(i + 1, True, False))
        return best
    return go(0, False, False)
for _ in range(400):
    prices = [r.randint(1, 9) for _ in range(r.randint(0, 9))]
    assert max_profit_cooldown(prices) == brute_profit(prices)
```

## Fundamentals and follow-up

### Dynamic programming state

**Fundamentals.** Starting on stair zero, you can climb one or two steps per move. How many sequences of moves reach stair three?

**Follow-up.** Derive a recurrence for the number $W(n)$ of ways to reach stair $n$ for $n\ge0$, with explicit bases.

### Worked solutions

**Fundamentals.** The sequences are $1+1+1$, $1+2$ and $2+1$, giving three ways.

**Follow-up.** There is one empty sequence to reach zero, so $W(0)=1$. Only one move reaches one, so $W(1)=1$. For $n\ge2$, partition sequences by final move size. Removing that last move gives a bijection to sequences for stair $n-1$ or $n-2$, hence $W(n)=W(n-1)+W(n-2)$.

## Further reading

Richard Bellman, *Dynamic Programming* (1957). Thomas Cormen et al., *Introduction to Algorithms* (4th edition, 2022), chapter 14. Jeff Erickson, *Algorithms* (2019), chapter 3 ("Dynamic programming"), which develops DP from recursion exactly as this chapter does. Michael Fredman, "On computing the length of longest increasing subsequences" (Discrete Mathematics, 1975), and David Aldous and Persi Diaconis, "Longest increasing subsequences: from patience sorting to the Baik–Deift–Johansson theorem" (Bulletin of the AMS, 1999). Daniel Hirschberg, "A linear space algorithm for computing maximal common subsequences" (Communications of the ACM, 1975). Esko Ukkonen, "Algorithms for approximate string matching" (Information and Control, 1985).

**Primary course material (Appendix G).** [G01: Algorithms](source:G01); [G02: MIT 6.006 Introduction to Algorithms, Spring 2020: lecture and recitation notes](source:G02); [G04: Competitive Programmer's Handbook](source:G04).
