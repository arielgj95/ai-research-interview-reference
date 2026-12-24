# Dynamic programming: advanced state design and optimization

A route planner may need the cost of reaching a city together with the set of stops it has already visited. A tree problem may ask for the total distance from every vertex, even though a single traversal normally starts at just one. In both cases the first problem is choosing what the computation will remember.

We will build those descriptions from small examples and derive the updates they allow. Once the state and update are correct, ask where two calculations repeat work and whether a faster update preserves the same answer.

## Bitmask DP

When $n$ is small (up to about 20), a subset of $\lbrace0,\dots,n-1\rbrace$ is represented by an integer mask whose bit $i$ indicates membership, and a DP over all $2^n$ masks is feasible. Bit operations (Chapter 123) test membership (`mask >> i & 1`), add an element (`mask | 1 << i`), and enumerate subsets.

**The travelling-salesman problem (Held–Karp).** Find the shortest tour visiting $n$ cities once and returning to the start. State `dp[mask][j]` = length of the shortest path that starts at city 0, visits exactly the cities in `mask`, and ends at city $j\in\text{mask}$. Transition: the previous city $i$ is in `mask` without $j$:

```math
\text{dp}[\text{mask}][j]=\min_{i\in\text{mask}\setminus\lbrace j\rbrace }\text{dp}[\text{mask}\setminus\lbrace j\rbrace ][i]+d(i,j).
```

The answer is $\min_j\text{dp}[\text{full}][j]+d(j,0)$. $O(2^nn^2)$ time and $O(2^nn)$ memory, against $O(n!)$ for brute force: for $n=20$, about $4\times10^8$ against $2.4\times10^{18}$. The state needs both the set (to know which cities remain) and the last city (to know the cost of the next edge); neither alone suffices. The same state solves **shortest Hamiltonian path**, **shortest superstring** (with overlap lengths as edge weights), and **minimum cost to visit all nodes** in a graph (with BFS distances).

**Assignment problems.** Assign $n$ workers to $n$ jobs minimizing cost: `dp[mask]` = minimum cost of assigning the first `popcount(mask)` workers to the jobs in `mask`; the next worker is determined by the mask's size, so the state is only the mask: $O(2^nn)$. (The Hungarian algorithm solves assignment in $O(n^3)$ for any $n$, Chapter 125; bitmask DP generalizes to costs that depend on the set, such as compatibility constraints, where the Hungarian algorithm does not apply.)

**Partition into groups.** "Can the array be split into $k$ subsets of equal sum?" (Chapter 118) becomes `dp[mask]` = the current partial bucket sum modulo the target (or $-1$ if infeasible) after placing the elements in `mask` in some valid order: $O(2^nn)$. "Minimum number of sessions/workers to cover tasks", "minimum incompatibility" and "smallest sufficient team" are covered-set DPs over masks.

**Iterating over subsets of a mask.** `sub = mask; while sub: ...; sub = (sub - 1) & mask` enumerates all non-empty submasks of `mask` in decreasing order. Over all masks, the total number of (mask, submask) pairs is $3^n$ (each element is in neither, in the mask only, or in both), so DPs that split a set into two parts cost $O(3^n)$: for $n=15$, about $1.4\times10^7$.

## Digit DP

Digit DP counts integers in a range $[0,N]$ (or $[L,R]$ as $`f(R)-f(L-1)`$) satisfying a property that can be checked digit by digit: digit sum equal to $s$, no repeated digits, no two adjacent equal digits, divisibility by $k$, at most $k$ non-zero digits. Process the digits of $N$ from the most significant, with state (position, **tight** flag, property state): **tight** means the prefix chosen so far equals $N$'s prefix, so the next digit is bounded by $N$'s digit; once a smaller digit is chosen, the rest is free. A **leading-zero** flag is added when leading zeros affect the property (for "no repeated digits", the zeros in `007` are not digits of the number 7).

```python
# fragment
from functools import cache
def count_digit_sum(N, s):
    digits = list(map(int, str(N)))
    @cache
    def go(pos, tight, total):
        if total > s:
            return 0
        if pos == len(digits):
            return int(total == s)
        limit = digits[pos] if tight else 9
        return sum(go(pos + 1, tight and d == limit, total + d) for d in range(limit + 1))
    return go(0, True, 0)
```

The state space is (number of digits) × 2 × (property states), tiny compared with $N$: counting numbers up to $10^{18}$ with digit sum 50 needs about $19\times2\times51$ states. Memoizing the free (non-tight) states and reusing them across queries is a further speed-up.

## Rerooting on trees

Tree DP (Chapter 114) computes a value for the subtree of every node with respect to a fixed root. Some problems need, for every node $v$, the answer **as if $v$ were the root**: the sum of distances from $v$ to all nodes, the height of the tree rooted at $v$, the number of nodes reachable under some rule. Recomputing from each root costs $O(n^2)$. **Rerooting** computes all answers in $O(n)$ with two passes: a downward pass (postorder) computing subtree values, then an upward pass (preorder) that moves the root from a parent to a child, adjusting the answer by the change.

**Sum of distances in a tree.** Root at 0. Postorder: `size[v]` and `down[v]` = sum of distances from $v$ to nodes in its subtree, with $\text{down}[v]=\sum_c(\text{down}[c]+\text{size}[c])$. The root's answer is `down[0]`. Moving the root from $u$ to a child $c$: the `size[c]` nodes in $c$'s subtree get one step closer, the other $n-\text{size}[c]$ nodes one step farther, so

```math
\text{ans}[c]=\text{ans}[u]-\text{size}[c]+(n-\text{size}[c]).
```

A preorder pass fills all answers. The general technique, for "combine children" functions that are not invertible (a maximum rather than a sum), uses prefix and suffix combinations of children's values to exclude one child at a time.

### Move the root when edges have different lengths

Suppose a tree has three vertices on a line. The edge from 0 to 1 has length 2 and the edge from 1 to 2 has length 5. The distance between two vertices is the sum of lengths on their unique path. From 0 the total distance is $0+2+(2+5)=9$. Can we compute the other totals from that one answer?

Root the tree at 0. For an edge from a parent $u$ to its child $v$, let $s$ be the number of vertices on the child's side of the edge, including $v$, and let $w$ be the edge length. Moving from $u$ to $v$ removes $w$ from the distance to each of the $s$ vertices on that side. It adds $w$ to the distance to each of the $n-s$ other vertices. The change is $-ws+w(n-s)=w(n-2s)$. Here moving from 0 to 1 gives $9+2(3-2\cdot2)=7$. Moving from 1 to 2 gives $7+5(3-2\cdot1)=12$. A direct scan from 2 gives $(5+2)+5+0=12$.

To compute the first total, visit children before their parent. A child of subtree size $s$ contributes its own total plus $ws$ to the parent's total, because every path from the parent to that subtree first crosses the edge. Then visit parents before their children and reuse the root-move formula. Each pass examines a constant number of records per edge, so the total is linear in the number of vertices.

```python
def move_root(distance_sum, vertices, child_vertices, edge_length):
    return distance_sum + edge_length * (vertices - 2 * child_vertices)

at_middle = move_root(9, 3, 2, 2)
at_end = move_root(at_middle, 3, 1, 5)
assert (at_middle, at_end) == (7, 12)
```

## Probability and expectation DP

When a process is random, the DP state carries a probability or an expected value.

**Knight probability on a chessboard**: `dp[k][r][c]` = probability that the knight is at $(r,c)$ after $k$ moves (each of 8 moves with probability 1/8, moves off the board lost); the answer sums the final layer. $O(Kn^2)$.

**Dice sums**: the number of ways (or probability) to roll $n$ dice with $f$ faces summing to $t$ is a counting DP over (dice used, sum), with prefix sums to make each transition $O(1)$.

**Expected value by linearity and first-step analysis**: $E[\text{state}]=\text{cost}+\sum_{\text{next}}P(\text{next})\thinspace E[\text{next}]$. If states form a DAG (each step makes progress), this is an ordinary DP. If states can repeat (a random walk that can stay or return), the equations form a linear system: solve it (Gaussian elimination for small systems) or, for self-loops only, rearrange: $E=c+pE+\dots\Rightarrow E=(c+\dots)/(1-p)$. The expected number of rolls of a die until a 6 appears is $E=1+\frac56E$, so $E=6$.

**New 21 game** (draw uniform numbers from $1..W$ until reaching at least $K$; probability of ending at most $N$): $P(x)=\frac1W\sum_{j=1}^{W}P(x-j)$ for $x\le K-1+W$, with a sliding-window sum to make it $O(K+W)$. Sliding-window sums in probability DPs are the analogue of prefix sums for counting.

## Game DP

In two-player zero-sum games with perfect information, the value of a position for the player to move is the best over moves of the value for them after the opponent's best reply. Represent it as a **score difference** to avoid tracking two players: `dp[state]` = (current player's total) − (opponent's total) from this state with optimal play; a move worth $g$ leading to state $s'$ gives $g-\text{dp}[s']$.

**Stone game** (piles in a row, players alternately take a pile from either end, maximizing their total): `dp[i][j]` for piles $i..j$ is $\max(a_i-\text{dp}[i+1][j],\ a_j-\text{dp}[i][j-1])$: interval DP in $O(n^2)$. The first player wins if `dp[0][n-1] > 0`. (For an even number of piles, the first player can always guarantee at least a tie by taking all even-indexed or all odd-indexed piles, whichever sum is larger, a parity strategy worth mentioning.)

**Predict the winner**, **stone game II** (take from the front up to $2M$ piles, with suffix sums and state $`(i,M)`$), and **can I win** (choosing numbers from a pool, state = mask of used numbers, Sprague–Grundy not needed because the game is not a sum) follow the same pattern. Impartial games that decompose into sums use Grundy numbers (Chapter 109).

## Broken-profile DP

Counting tilings of an $m\times n$ grid with dominoes, or placements with local constraints, uses a DP that sweeps the grid cell by cell (or column by column) while keeping a **profile**: a bitmask describing which cells of the boundary between the processed and unprocessed parts are already covered. For domino tilings of an $m\times n$ board processed column by column, the state is the mask of cells in the current column already covered by horizontal dominoes protruding from the previous column; transitions enumerate the ways to fill the column. $O(n\cdot2^m\cdot\text{transitions})$, feasible for $m$ up to about 10–12. The number of domino tilings of an $8\times8$ board is 12,988,816, a classic check (verified in the laboratory).

## DP over automata

Counting strings of length $n$ over an alphabet that **avoid** a pattern $p$ (or contain it, by complement) uses the states of the pattern's matching automaton: the length of the longest prefix of $p$ that is a suffix of the string built so far (the KMP automaton, Chapter 126). `dp[i][k]` = number of strings of length $i$ whose current automaton state is $k<|p|$; each character moves to the automaton's next state, and reaching state $|p|$ is forbidden. $O(n|p||\Sigma|)$, and with matrix exponentiation $O(|p|^3\log n)$ for huge $n$. Multiple forbidden patterns use the Aho–Corasick automaton (Chapter 126).

## Full-string matching with a repeat operator

A pattern is a sequence of atoms. Each atom is a lowercase letter or a dot, where the dot matches any one character. An atom may be followed by one asterisk, which permits zero or more copies of that atom. A leading asterisk or consecutive asterisks is invalid. The whole pattern must consume the whole input, and the empty pattern matches only the empty string.

Parse the pattern into $m$ atoms, each with a Boolean repeat flag. Let $D[i,j]$ mean that the first $i$ text characters match the first $j$ parsed atoms. Start with $D[0,0]=$ true and $D[i,0]=$ false for $i>0$. If atom $j$ is not repeated, $D[i,j]$ is true exactly when $i>0$, the final character matches the atom, and $D[i-1,j-1]$ is true. For a repeated atom there are two possibilities. Use zero copies and take $D[i,j-1]$, or consume a matching final character and take $D[i-1,j]$, leaving the same repeated atom available. Thus even a repeated atom at the beginning can match empty text. Each dependency reduces either $i$ or $j$, so filling the table from top to bottom and left to right works.

```python
def full_match(text, pattern):
    atoms = []
    position = 0
    while position < len(pattern):
        atom = pattern[position]
        if atom != "." and not "a" <= atom <= "z":
            raise ValueError("expected a lowercase letter or dot")
        repeated = position + 1 < len(pattern) and pattern[position + 1] == "*"
        atoms.append((atom, repeated))
        position += 2 if repeated else 1

    rows = len(text) + 1
    columns = len(atoms) + 1
    dp = [[False] * columns for _ in range(rows)]
    dp[0][0] = True
    for i in range(rows):
        for j, (atom, repeated) in enumerate(atoms, start=1):
            matches = i > 0 and (atom == "." or atom == text[i - 1])
            if repeated:
                dp[i][j] = dp[i][j - 1] or (matches and dp[i - 1][j])
            else:
                dp[i][j] = matches and dp[i - 1][j - 1]
    return dp[-1][-1]

assert full_match("", "")
assert full_match("", "a*b*")
assert full_match("abbb", "a.b*")
assert full_match("b", "a*b")
assert full_match("aaaab", "a*b")
assert not full_match("ba", "a*b")
assert not full_match("a", "")
for pattern in ("*a", "a**"):
    try:
        full_match("", pattern)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid repeat operator placement")
```

For a string of length $n$, parsing takes time linear in the pattern length. The table then takes $O((n+1)(m+1))$ time and space. Since each lookup refers to the current or previous row, two rows suffice when only the match decision is needed. This grammar omits alternation, grouping and escapes. An implementation for a full regular-expression language needs a different parser and matching contract.

## Full-string matching with a wildcard

In this problem, a question mark matches one character, and a star by itself matches any sequence, including the empty sequence. A star does not repeat the preceding character. Let $D[i,j]$ say whether the first $i$ text characters match the first $j$ pattern characters. The empty prefixes match. A literal or question mark requires one matching character from the text and a match of both shorter prefixes, $D[i-1,j-1]$. A star can match nothing and use $D[i,j-1]$. It can also consume the final text character and use $D[i-1,j]$, leaving the star available to match more characters. For instance, a*b matches ab and axxb, while the repeat syntax from the preceding section interprets a*b as zero or more copies of a followed by b.

```python
def wildcard_full_match(text, pattern):
    previous = [True] + [False] * len(pattern)
    for j, symbol in enumerate(pattern, 1):
        previous[j] = symbol == "*" and previous[j - 1]

    for char in text:
        current = [False] * (len(pattern) + 1)
        for j, symbol in enumerate(pattern, 1):
            if symbol == "*":
                current[j] = current[j - 1] or previous[j]
            else:
                current[j] = (symbol == "?" or symbol == char) and previous[j - 1]
        previous = current
    return previous[-1]

assert wildcard_full_match("", "**")
assert wildcard_full_match("axxb", "a*b")
assert wildcard_full_match("ab", "?b")
assert not wildcard_full_match("b", "a*b")
assert not wildcard_full_match("", "?")
```

## Optimizations of the transition

### Sliding-window maximum (monotone queue)

If $\text{dp}[i]=a_i+\max_{i-k\le j< i}\text{dp}[j]$ (the best previous state within a window, as in "constrained subsequence sum" or "jump game VI"), maintain a monotonic deque of indices with decreasing `dp` values (Chapter 112): each transition becomes $O(1)$ amortized, $O(n)$ total instead of $O(nk)$. The bounded knapsack with $k_i$ copies of an item is optimized the same way, grouping capacities by residue modulo $w_i$.

### Convex hull trick

If $\text{dp}[i]=\min_{j< i}(\text{dp}[j]+b_j\cdot x_i)+c_i$, each previous $j$ contributes a **line** $y=b_jx+\text{dp}[j]$ evaluated at $x_i$, and the transition is a query for the minimum of a set of lines at a point. The minimum of lines is a concave piecewise-linear function (the lower envelope); lines that are never minimal can be discarded. If lines are added in order of decreasing slope and queries come in increasing $x$, a deque maintains the envelope with amortized $O(1)$ per operation; otherwise a Li Chao segment tree supports arbitrary insertions and queries in $O(\log C)$. Problems with cost terms like $(s_i-s_j)^2$ expand into this form: $(s_i-s_j)^2=s_i^2-2s_is_j+s_j^2$, so the $j$-dependent part is a line in $s_i$ with slope $-2s_j$ and intercept $\text{dp}[j]+s_j^2$.

### Divide-and-conquer optimization

For layered DPs $`\text{dp}_t[i]=\min_{j< i}(\text{dp}_{t-1}[j]+C(j,i))`$ (split $n$ items into $t$ contiguous groups with cost $C$), if the optimal split point $`\text{opt}_t(i)`$ is monotone non-decreasing in $i$ (which holds when $C$ satisfies the quadrangle inequality, e.g. squared group sums), compute $`\text{dp}_t`$ for the middle $i$ by scanning $j$ in the allowed range, then recurse on the left half with $j$ bounded above by $\text{opt}(\text{mid})$ and on the right half with $j$ bounded below by it: each layer costs $O(n\log n)$ instead of $O(n^2)$.

### Knuth's optimization

For interval DPs $\text{dp}[i][j]=\min_{i\le k< j}(\text{dp}[i][k]+\text{dp}[k+1][j])+C(i,j)$ with $C$ satisfying the quadrangle inequality and monotonicity (optimal binary search trees, merging adjacent piles with cost equal to the merged size, which is "minimum cost to merge stones" with $K=2$), the optimal split satisfies $\text{opt}[i][j-1]\le\text{opt}[i][j]\le\text{opt}[i+1][j]$, so scanning $k$ only in that range reduces $O(n^3)$ to $O(n^2)$ by a telescoping argument.

### Sum over subsets

To compute, for every mask, the sum of $f$ over all its submasks, iterating over submasks costs $O(3^n)$. The **SOS DP** (zeta transform) processes one bit at a time: for each bit $i$ and each mask with bit $i$ set, add the value of the mask without bit $i$. After all bits, each mask holds the sum over its submasks: $O(n2^n)$. Its inverse (Möbius transform) subtracts instead; supersets are handled symmetrically. Applications: counting pairs with $`a_i\thinspace\&\thinspace a_j=0`$, subset convolutions, and inclusion–exclusion over masks.

### Matrix exponentiation

Linear recurrences with constant coefficients (Fibonacci-like, counting walks of length $n$ in a small graph, the automaton DP above with fixed transitions) are matrix powers, computable in $O(k^3\log n)$ for $k$ states (Chapter 109), turning a DP over $n=10^{18}$ steps into about 60 matrix multiplications.

## Theory of the transition optimisations

The optimisations above are stated with their conditions; this section proves them, because an interviewer at a quantitative firm or a competitive-programming-heavy role will ask why the conditions suffice and how to check them. It covers the convex hull trick and the Li Chao tree, the quadrangle inequality behind the divide-and-conquer and Knuth optimisations, Lagrangian relaxation (the "aliens" or WQS technique) for constraints on the number of parts, the correctness of the subset-sum transform, matrix powers over the min-plus semiring, and absorbing Markov chains for expectation DPs with cycles.

### The convex hull trick and the Li Chao tree

A transition $\mathrm{dp}[i]=\min_j(m_jx_i+b_j)+c_i$ queries the **lower envelope** of the lines $y=m_jx+b_j$ at $x_i$. The envelope is concave and piecewise linear, and each line appears on it in at most one interval, because two lines cross at most once. If lines arrive in decreasing order of slope, a deque holds the envelope from left to right; a new line $l_3$ makes the last line $l_2$ useless when $l_3$ overtakes the line $l_1$ before it no later than $l_2$ does, that is, when the intersection of $l_1$ and $l_3$ lies at or left of that of $l_1$ and $l_2$. With integer coefficients this test is done exactly by cross-multiplication, $(b_3-b_1)(m_1-m_2)\le(b_2-b_1)(m_1-m_3)$, avoiding floating-point division. Each line enters and leaves the deque once, and with increasing queries a pointer that only moves right answers each query in $O(1)$ amortised; arbitrary queries use binary search on the deque.

When slopes arrive in arbitrary order, the **Li Chao tree** is simpler. It is a segment tree over the integer range of queries in which each node stores one line. To insert a line, compare it with the node's line at the node's midpoint and keep the better one there; the loser can be better than the winner on at most one side of the midpoint (two lines cross once), so it descends into that child only, or is discarded. A query walks from the root to the leaf of $x$ and takes the minimum of the lines on the path, which is correct by an invariant: for every $x$, some line attaining the minimum at $x$ is stored on the path from the root to the leaf of $x$, because an insertion keeps the winner at each midpoint and sends the loser only to the side where it can still win. Insertion and query cost $O(\log C)$ for a query range of size $C$.

### The quadrangle inequality and monotone splits

Consider the layered transition $`\mathrm{dp}_t[i]=\min_{j< i}\big(\mathrm{dp}_{t-1}[j]+C(j,i)\big)`$, splitting a sequence into $t$ contiguous parts. The cost satisfies the **quadrangle inequality** (QI) if $C(a,c)+C(b,d)\le C(a,d)+C(b,c)$ for all $a\le b\le c\le d$: crossing intervals cost no more than nested ones. Squared sums of non-negative values satisfy it, as do many "cost of a segment" functions that grow faster than linearly.

**Lemma.** If $C$ satisfies the QI, the largest optimal split point $\mathrm{opt}(i)$ is non-decreasing in $i$. *Proof.* Let $j< j'\le i$ and suppose $j'$ is at least as good as $j$ for $i$: $\mathrm{dp}[j']+C(j',i)\le\mathrm{dp}[j]+C(j,i)$. The QI with $a=j$, $b=j'$, $c=i$, $d=i+1$ gives $C(j,i)+C(j',i+1)\le C(j,i+1)+C(j',i)$. Adding the two inequalities and cancelling, $\mathrm{dp}[j']+C(j',i+1)\le\mathrm{dp}[j]+C(j,i+1)$: $j'$ is also at least as good as $j$ for $i+1$. So no split point smaller than $\mathrm{opt}(i)$ can be strictly better for $i+1$, and $\mathrm{opt}(i+1)\ge\mathrm{opt}(i)$. $\square$

The **divide-and-conquer optimisation** uses the lemma: compute $\mathrm{opt}$ for the middle $i$ by scanning its allowed range, then recurse on the left half with split points bounded above by it and on the right half with split points bounded below by it. At each recursion level the allowed ranges overlap only at their endpoints, so a level scans $O(n)$ candidates, and a layer costs $O(n\log n)$ instead of $O(n^2)$.

**Knuth's optimisation** concerns interval DPs $\mathrm{dp}[i][j]=\min_{i\le k< j}(\mathrm{dp}[i][k]+\mathrm{dp}[k+1][j])+C(i,j)$. Yao (1980) proved that if $C$ satisfies the QI and is monotone on inclusion ($C(b,c)\le C(a,d)$ for $a\le b\le c\le d$), then $\mathrm{dp}$ itself satisfies the QI, and consequently $\mathrm{opt}[i][j-1]\le\mathrm{opt}[i][j]\le\mathrm{opt}[i+1][j]$; the proof is an induction on interval length of the same kind as the lemma. Given the bounds, the cost is easy: for a fixed length $\ell=j-i$, the work over all $i$ is $\sum_i(\mathrm{opt}[i+1][i+\ell]-\mathrm{opt}[i][i+\ell-1]+1)$, which telescopes to $O(n)$, so the whole table costs $O(n^2)$ instead of $O(n^3)$. Before applying either optimisation in an interview, state the inequality and check it for the given cost; when the cost is defined by data (arbitrary weights), the inequality may fail and the optimisation silently returns wrong answers.

```python
import itertools, random
from fractions import Fraction

class t120_LiChao:
    """Minimum of lines y = m x + b over integer x in [lo, hi]."""
    def __init__(self, lo, hi):
        self.lo, self.hi, self.line, self.left, self.right = lo, hi, None, None, None
    def add(self, new):
        node = self
        while True:
            lo, hi = node.lo, node.hi
            if node.line is None:
                node.line = new
                return
            mid = (lo + hi) // 2
            f = lambda l, x: l[0] * x + l[1]
            if f(new, mid) < f(node.line, mid):
                node.line, new = new, node.line          # keep the winner at the midpoint
            if lo == hi:
                return
            if f(new, lo) < f(node.line, lo):            # the loser can win only on one side
                node.left = node.left or t120_LiChao(lo, mid)
                node = node.left
            elif f(new, hi) < f(node.line, hi):
                node.right = node.right or t120_LiChao(mid + 1, hi)
                node = node.right
            else:
                return
    def query(self, x):
        node, best = self, float('inf')
        while node:
            if node.line:
                best = min(best, node.line[0] * x + node.line[1])
            mid = (node.lo + node.hi) // 2
            node = node.left if x <= mid else node.right
        return best

t120_rng = random.Random(120)
for _ in range(100):
    tree, lines = t120_LiChao(-1000, 1000), []
    for _ in range(t120_rng.randint(1, 60)):
        line = (t120_rng.randint(-50, 50), t120_rng.randint(-10 ** 4, 10 ** 4))
        tree.add(line); lines.append(line)
        x = t120_rng.randint(-1000, 1000)
        assert tree.query(x) == min(m * x + b for m, b in lines)
print('Li Chao tree answers 100 random line sets exactly, lines added in arbitrary slope order')

def t120_quadrangle(C, n):
    return all(C(a, c) + C(b, d) <= C(a, d) + C(b, c)
               for a in range(n) for b in range(a, n) for c in range(b, n) for d in range(c, n))

def t120_layer_opts(prev, C, n):
    """One layer of dp[i] = min_{j<i} prev[j] + C(j, i), recording the largest argmin."""
    out, opt = [float('inf')] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        for j in range(i):
            v = prev[j] + C(j, i)
            if v <= out[i]:
                out[i], opt[i] = v, j
    return out, opt

def t120_dc_layer(prev, C, n, counter):
    out = [float('inf')] * (n + 1)
    def solve(lo, hi, opt_lo, opt_hi):
        if lo > hi:
            return
        mid = (lo + hi) // 2
        best, arg = float('inf'), opt_lo
        for j in range(opt_lo, min(mid - 1, opt_hi) + 1):
            counter[0] += 1
            v = prev[j] + C(j, mid)
            if v < best:
                best, arg = v, j
        out[mid] = best
        solve(lo, mid - 1, opt_lo, arg)
        solve(mid + 1, hi, arg, opt_hi)
    solve(1, n, 0, n - 1)
    return out

t120_n = 40
t120_vals = [t120_rng.randint(0, 20) for _ in range(t120_n)]
t120_prefix = list(itertools.accumulate(t120_vals, initial=0))
t120_C = lambda j, i: (t120_prefix[i] - t120_prefix[j]) ** 2     # squared group sum
assert t120_quadrangle(t120_C, t120_n + 1)
t120_prev = [0] + [float('inf')] * t120_n
t120_counter = [0]
for t120_layer in range(5):
    naive, opts = t120_layer_opts(t120_prev, t120_C, t120_n)
    assert all(opts[i] <= opts[i + 1] for i in range(1, t120_n))   # monotone optimal split
    fast = t120_dc_layer(t120_prev, t120_C, t120_n, t120_counter)
    assert fast[1:] == naive[1:]
    t120_prev = naive
print(f'squared group sums satisfy the quadrangle inequality; split points are monotone; '
      f'divide and conquer evaluated {t120_counter[0]} candidates against {5 * t120_n * (t120_n + 1) // 2} naive')
```

The Li Chao tree matches a brute-force minimum over all lines after every insertion in 100 random sets with lines in arbitrary order. For squared group sums on 40 random values, the quadrangle inequality holds for all quadruples, the largest optimal split is monotone in every layer, and the divide-and-conquer layers agree with the quadratic ones while evaluating 1,072 candidates instead of 4,100 over five layers.

### Lagrangian relaxation for "exactly $k$ parts"

Many problems ask for the best solution with exactly $k$ parts (groups, segments, transactions), and adding $k$ to the state multiplies the DP's cost by $k$. **Lagrangian relaxation**, known in competitive programming as the aliens trick or WQS binary search (after Wang Qinshi), removes the dimension when the optimal cost $g(k)$ is **convex** in $k$. Charge a penalty $\lambda$ per part and solve the unconstrained problem $h(\lambda)=\min_k\big(g(k)+\lambda k\big)$ with an ordinary DP that also records the number of parts used. Because $g$ is convex, for each $k$ there is a $\lambda$ (minus a slope of $g$ at $k$, a subgradient) at which $k$ is among the minimisers, and as $\lambda$ increases the minimising number of parts decreases. Binary search on $\lambda$ finds the smallest penalty whose optimum uses at most $k$ parts; at that penalty $k$ is a minimiser (ties between part counts are the reason to break ties consistently, towards fewer parts here), and $g(k)=h(\lambda)-\lambda k$. *Why this is exact:* $h(\lambda)$ is the value at $k$ of the supporting line of slope $-\lambda$ to the convex sequence $g$, and a supporting line touches the sequence at every minimiser, including $k$. The method fails without convexity: then some $k$ is never a minimiser for any $\lambda$. Convexity is often proved from the quadrangle inequality of the segment cost, and should be checked numerically when it is not obvious.

```python
def t120_exact_k(vals, k):
    prefix = list(itertools.accumulate(vals, initial=0))
    n = len(vals)
    dp = [0] + [float('inf')] * n
    for _ in range(k):
        dp = [float('inf')] + [min(dp[j] + (prefix[i] - prefix[j]) ** 2 for j in range(i)) for i in range(1, n + 1)]
    return dp[n]

def t120_penalised(vals, lam):
    """Unconstrained DP: minimise cost + lam * (number of groups); ties broken towards fewer groups."""
    prefix = list(itertools.accumulate(vals, initial=0))
    n = len(vals)
    best = [(0, 0)] + [None] * n
    for i in range(1, n + 1):
        best[i] = min((best[j][0] + (prefix[i] - prefix[j]) ** 2 + lam, best[j][1] + 1) for j in range(i))
    return best[n]

for _ in range(40):
    vals = [t120_rng.randint(1, 20) for _ in range(t120_rng.randint(2, 14))]
    n = len(vals)
    g = [t120_exact_k(vals, k) for k in range(1, n + 1)]
    assert all(g[k - 1] + g[k + 1] >= 2 * g[k] for k in range(1, n - 1))     # convex in k
    k = t120_rng.randint(1, n)
    lo, hi = 0, sum(vals) ** 2 + 1                  # find the smallest penalty whose optimum uses <= k groups
    while lo < hi:
        mid = (lo + hi) // 2
        if t120_penalised(vals, mid)[1] <= k:
            hi = mid
        else:
            lo = mid + 1
    value, _ = t120_penalised(vals, lo)
    assert value - lo * k == g[k - 1]
print('Lagrangian relaxation recovers the exact k-group optimum on 40 instances (cost convex in k, checked)')
```

On 40 random instances of splitting into groups with squared-sum cost, the exact cost $g(k)$ is convex in $k$ (checked directly), and the penalised DP with binary search on $\lambda$ recovers $g(k)$ exactly for a random $k$, using a DP without the $k$ dimension.

### The subset-sum transform, min-plus powers and absorbing chains

**Sum over subsets.** Let $f_i[m]$ be the value after processing bits $0,\dots,i-1$. The invariant is that $f_i[m]$ is the sum of $f[s]$ over the submasks $s$ of $m$ that agree with $m$ on bits $i$ and above. Initially ($i=0$) the only such $s$ is $m$. Processing bit $i$, a mask with bit $i$ set adds $f_i[m\oplus2^i]$, which covers exactly the submasks with bit $i$ cleared, while those with bit $i$ set are already counted; masks without bit $i$ are unchanged, correctly. After all $n$ bits the condition on high bits is vacuous, so $f_n[m]$ sums over all submasks: $O(n2^n)$ instead of $3^n$. Subtracting instead of adding inverts the transform (the Möbius transform), and the pair is inclusion–exclusion over the subset lattice, as Möbius inversion is over divisors (Chapter 109).

**Matrix powers over semirings.** A DP whose transition is the same linear map at every step is a matrix power, and fast exponentiation needs only associativity of the matrix product, which holds in any semiring. In the $(\min,+)$ semiring, $`(A^k)_{ij}`$ is the minimum weight of a walk with *exactly* $k$ edges from $i$ to $j$ (negative weights allowed), computed with $O(\log k)$ products of cost $O(n^3)$ each. The same idea counts walks of length $k$ in $(+,\times)$ and decides reachability in exactly $k$ steps in $(\lor,\land)$.

**Absorbing Markov chains.** An expectation DP whose states can repeat (a random walk that can return) is a linear system rather than a recursion. Order the states so that the transition matrix has the block form with $Q$ (transient to transient) and $R$ (transient to absorbing). The expected number of visits to transient state $j$ starting from $i$ is $N_{ij}$ with $N=I+Q+Q^2+\dots=(I-Q)^{-1}$, the **fundamental matrix** (the series converges because absorption is certain), so the expected number of steps to absorption is $t=N\mathbf 1$, the solution of $(I-Q)t=\mathbf 1$, and the absorption probabilities are $NR$. First-step analysis gives the same equations, $t_i=1+\sum_jQ_{ij}t_j$. For the symmetric walk on $0,\dots,N$ absorbed at both ends, the solution is $t_k=k(N-k)$, which the laboratory recovers exactly with rational arithmetic.

```python
def t120_sos(f, bits):
    g = list(f)
    for i in range(bits):
        for mask in range(1 << bits):
            if mask >> i & 1:
                g[mask] += g[mask ^ (1 << i)]
    return g
t120_f = [t120_rng.randint(-5, 5) for _ in range(1 << 10)]
t120_g = t120_sos(t120_f, 10)
assert all(t120_g[m] == sum(t120_f[s] for s in range(1 << 10) if s & m == s) for m in range(0, 1 << 10, 37))
print('sum over subsets in n 2^n steps matches direct submask sums')

def t120_minplus(A, B):
    n = len(A)
    return [[min(A[i][k] + B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

def t120_minplus_power(A, e):
    n = len(A)
    result = [[0 if i == j else float('inf') for j in range(n)] for i in range(n)]
    while e:
        if e & 1:
            result = t120_minplus(result, A)
        A, e = t120_minplus(A, A), e >> 1
    return result

def t120_exact_edges(A, s, k):
    """Bellman-Ford restricted to walks of exactly k edges."""
    n = len(A)
    dist = [0 if v == s else float('inf') for v in range(n)]
    for _ in range(k):
        dist = [min(dist[u] + A[u][v] for u in range(n)) for v in range(n)]
    return dist
t120_A = [[t120_rng.randint(-3, 9) if t120_rng.random() < 0.5 else float('inf') for _ in range(7)] for _ in range(7)]
for t120_k in (1, 5, 13, 40):
    assert t120_minplus_power(t120_A, t120_k)[0] == t120_exact_edges(t120_A, 0, t120_k)
print('min-plus matrix powers give shortest walks with exactly k edges (k = 1, 5, 13, 40)')

def t120_absorbing_steps(N):
    """Random walk on 0..N moving +-1 with probability 1/2, absorbed at 0 and N: expected steps by solving
    (I - Q) t = 1 with exact fractions."""
    m = N - 1
    M = [[Fraction(int(i == j)) - (Fraction(1, 2) if abs(i - j) == 1 else 0) for j in range(m)] + [Fraction(1)]
         for i in range(m)]
    for c in range(m):                            # Gaussian elimination
        p = next(r for r in range(c, m) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        M[c] = [x / M[c][c] for x in M[c]]
        for r in range(m):
            if r != c and M[r][c] != 0:
                M[r] = [a - M[r][c] * b for a, b in zip(M[r], M[c])]
    return [M[i][m] for i in range(m)]
t120_steps = t120_absorbing_steps(10)
assert t120_steps == [k * (10 - k) for k in range(1, 10)]
t120_sim = []
for _ in range(20000):
    x, steps = 3, 0
    while 0 < x < 10:
        x += t120_rng.choice((-1, 1)); steps += 1
    t120_sim.append(steps)
print('expected absorption times from (I - Q) t = 1:', [int(t) for t in t120_steps],
      f'; simulated from 3: {sum(t120_sim) / len(t120_sim):.2f} '
      f'(standard error {(sum((x - 21) ** 2 for x in t120_sim) / len(t120_sim)) ** 0.5 / len(t120_sim) ** 0.5:.2f}; exact 21)')
```

The subset-sum transform matches direct sums over submasks; min-plus powers for $k=1,5,13,40$ agree with Bellman–Ford restricted to walks of exactly $k$ edges on a graph with negative weights; and the linear system gives the absorption times $k(10-k)$ exactly, while 20,000 simulated walks from position 3 average 20.80 steps (standard error 0.14) against the exact 21.

## Implementation laboratory

The laboratory implements the advanced DPs and optimizations and checks each against brute force or a slower reference DP.

```python
import itertools, random, math, bisect
from functools import cache, lru_cache
from collections import deque, defaultdict

rng = random.Random(120)

def held_karp(d):
    n = len(d); FULL = 1 << n
    dp = [[math.inf] * n for _ in range(FULL)]; dp[1][0] = 0
    for mask in range(1, FULL):
        if not mask & 1:
            continue
        for j in range(n):
            if dp[mask][j] == math.inf or not mask >> j & 1:
                continue
            for k in range(n):
                if not mask >> k & 1:
                    nm = mask | 1 << k
                    dp[nm][k] = min(dp[nm][k], dp[mask][j] + d[j][k])
    return min(dp[FULL - 1][j] + d[j][0] for j in range(n)) if n > 1 else 0
for _ in range(100):
    n = rng.randint(1, 7)
    d = [[0 if i == j else rng.randint(1, 20) for j in range(n)] for i in range(n)]
    brute = min((sum(d[a][b] for a, b in zip((0,) + p, p + (0,))) for p in itertools.permutations(range(1, n))), default=0)
    assert held_karp(d) == brute

def assignment_dp(cost):
    n = len(cost); dp = [math.inf] * (1 << n); dp[0] = 0
    for mask in range(1 << n):
        w = bin(mask).count("1")
        if w == n or dp[mask] == math.inf:
            continue
        for job in range(n):
            if not mask >> job & 1:
                dp[mask | 1 << job] = min(dp[mask | 1 << job], dp[mask] + cost[w][job])
    return dp[-1]
for _ in range(100):
    n = rng.randint(1, 6); cost = [[rng.randint(0, 9) for _ in range(n)] for _ in range(n)]
    assert assignment_dp(cost) == min(sum(cost[i][p[i]] for i in range(n)) for p in itertools.permutations(range(n)))

# Submask enumeration visits 3^n (mask, submask) pairs.
n = 10
pairs = 0
for mask in range(1 << n):
    sub = mask
    while True:
        pairs += 1
        if sub == 0:
            break
        sub = (sub - 1) & mask
assert pairs == 3 ** n

# Digit DP: numbers in [0, N] with digit sum s; numbers in [1, N] with all distinct digits.
def count_digit_sum(N, s):
    digits = list(map(int, str(N)))
    @cache
    def go(pos, tight, total):
        if total > s:
            return 0
        if pos == len(digits):
            return int(total == s)
        limit = digits[pos] if tight else 9
        return sum(go(pos + 1, tight and d == limit, total + d) for d in range(limit + 1))
    return go(0, True, 0)
def count_distinct_digits(N):
    digits = list(map(int, str(N)))
    @cache
    def go(pos, tight, used, started):
        if pos == len(digits):
            return int(started)
        limit = digits[pos] if tight else 9; total = 0
        for d in range(limit + 1):
            if started and used >> d & 1:
                continue
            if not started and d == 0:
                total += go(pos + 1, tight and d == limit, used, False)     # still leading zeros
            else:
                total += go(pos + 1, tight and d == limit, used | 1 << d, True)
        return total
    return go(0, True, 0, False)
for _ in range(200):
    N = rng.randint(0, 3000); s = rng.randint(0, 20)
    assert count_digit_sum(N, s) == sum(sum(map(int, str(x))) == s for x in range(N + 1))
    assert count_distinct_digits(N) == sum(len(set(str(x))) == len(str(x)) for x in range(1, N + 1))
print("numbers up to 10^18 with digit sum 50:", count_digit_sum(10**18, 50))

# Rerooting: sum of distances in a tree.
def sum_of_distances(n, edges):
    adj = defaultdict(list)
    for u, v in edges:
        adj[u].append(v); adj[v].append(u)
    order, parent = [], [-1] * n; stack = [0]; seen = [False] * n; seen[0] = True
    while stack:
        u = stack.pop(); order.append(u)
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True; parent[v] = u; stack.append(v)
    size, down = [1] * n, [0] * n
    for u in reversed(order):                       # postorder
        if parent[u] >= 0:
            size[parent[u]] += size[u]; down[parent[u]] += down[u] + size[u]
    ans = [0] * n; ans[0] = down[0]
    for u in order:                                 # preorder: move the root to each child
        for v in adj[u]:
            if v != parent[u]:
                ans[v] = ans[u] - size[v] + (n - size[v])
    return ans
for _ in range(200):
    n = rng.randint(1, 10); edges = [(i, rng.randrange(i)) for i in range(1, n)]
    adj = defaultdict(list)
    for u, v in edges:
        adj[u].append(v); adj[v].append(u)
    def bfs_sum(s):
        dist = {s: 0}; q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1; q.append(v)
        return sum(dist.values())
    assert sum_of_distances(n, edges) == [bfs_sum(s) for s in range(n)]

# Probability DP: knight on a board, New 21 game; expected rolls until a six.
def knight_probability(n, k, r, c):
    moves = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]
    dp = [[0.0] * n for _ in range(n)]; dp[r][c] = 1.0
    for _ in range(k):
        nxt = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if dp[i][j]:
                    for di, dj in moves:
                        a, b = i + di, j + dj
                        if 0 <= a < n and 0 <= b < n:
                            nxt[a][b] += dp[i][j] / 8
        dp = nxt
    return sum(map(sum, dp))
def knight_brute(n, k, r, c):
    moves = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]
    if k == 0:
        return 1.0
    return sum(knight_brute(n, k - 1, r + a, c + b) for a, b in moves if 0 <= r + a < n and 0 <= c + b < n) / 8
for _ in range(50):
    n = rng.randint(1, 5); k = rng.randint(0, 4); r, c = rng.randrange(n), rng.randrange(n)
    assert math.isclose(knight_probability(n, k, r, c), knight_brute(n, k, r, c))

def new21(N, K, W):
    if K == 0 or N >= K - 1 + W:
        return 1.0
    P = [0.0] * (N + 1); P[0] = 1.0; window = 1.0; result = 0.0
    for x in range(1, N + 1):
        P[x] = window / W
        if x < K:
            window += P[x]
        else:
            result += P[x]
        if x - W >= 0 and x - W < K:
            window -= P[x - W]
    return result
def new21_brute(N, K, W):
    @cache
    def win(points):
        if points >= K:
            return 1.0 if points <= N else 0.0
        return sum(win(points + d) for d in range(1, W + 1)) / W
    return win(0)
for _ in range(200):
    K = rng.randint(0, 8); W = rng.randint(1, 6); N = rng.randint(0, 15)
    assert math.isclose(new21(N, K, W), new21_brute(N, K, W), abs_tol=1e-12)
sims = [next(i for i in itertools.count(1) if rng.randint(1, 6) == 6) for _ in range(60_000)]
print(f"expected rolls until a six: theory 6, simulation {sum(sims)/len(sims):.3f}")

# Game DP: stone game score difference vs minimax brute force.
def stone_game_diff(a):
    n = len(a); dp = [[0] * n for _ in range(n)]
    for i in range(n - 1, -1, -1):
        dp[i][i] = a[i]
        for j in range(i + 1, n):
            dp[i][j] = max(a[i] - dp[i + 1][j], a[j] - dp[i][j - 1])
    return dp[0][n - 1] if n else 0
@cache
def stone_brute(a):
    if not a:
        return 0
    return max(a[0] - stone_brute(a[1:]), a[-1] - stone_brute(a[:-1]))
for _ in range(300):
    a = tuple(rng.randint(1, 9) for _ in range(rng.randint(0, 9)))
    assert stone_game_diff(list(a)) == stone_brute(a)

# Broken-profile DP: domino tilings of an m x n board.
def domino_tilings(m, n):
    @cache
    def fill(col, row, cur, nxt):
        # place dominoes in column col: cur = cells of col already covered, nxt = cells of col+1 covered so far
        if row == m:
            return ways(col + 1, nxt)
        if cur >> row & 1:
            return fill(col, row + 1, cur, nxt)
        total = 0
        if col + 1 < n:
            total += fill(col, row + 1, cur, nxt | 1 << row)                # horizontal domino into the next column
        if row + 1 < m and not cur >> (row + 1) & 1:
            total += fill(col, row + 2, cur, nxt)                           # vertical domino
        return total
    @cache
    def ways(col, mask):
        if col == n:
            return int(mask == 0)
        return fill(col, 0, mask, 0)
    return ways(0, 0)
assert domino_tilings(2, 3) == 3 and domino_tilings(3, 4) == 11 and domino_tilings(8, 8) == 12_988_816
assert domino_tilings(3, 3) == 0

# Automaton DP: binary strings of length n avoiding a pattern.
def kmp_automaton(p, alphabet):
    fail = [0] * len(p); k = 0
    for i in range(1, len(p)):
        while k and p[i] != p[k]:
            k = fail[k - 1]
        if p[i] == p[k]:
            k += 1
        fail[i] = k
    def step(state, ch):
        while state and (state == len(p) or p[state] != ch):
            state = fail[state - 1]
        return state + 1 if p[state] == ch else 0
    return {(s, ch): step(s, ch) for s in range(len(p)) for ch in alphabet}
def count_avoiding(n, p, alphabet="01"):
    delta = kmp_automaton(p, alphabet); dp = [0] * len(p); dp[0] = 1
    for _ in range(n):
        nxt = [0] * len(p)
        for s, ways in enumerate(dp):
            for ch in alphabet:
                t = delta[(s, ch)]
                if t < len(p):
                    nxt[t] += ways
        dp = nxt
    return sum(dp)
for _ in range(200):
    p = "".join(rng.choice("01") for _ in range(rng.randint(1, 4))); n = rng.randint(0, 10)
    assert count_avoiding(n, p) == sum(p not in "".join(s) for s in itertools.product("01", repeat=n))

# Monotone queue: constrained subsequence sum.
def constrained_subsequence_sum(a, k):
    dp, dq, best = [0] * len(a), deque(), -math.inf
    for i, x in enumerate(a):
        dp[i] = x + max(0, dp[dq[0]] if dq else 0)
        while dq and dp[dq[-1]] <= dp[i]:
            dq.pop()
        dq.append(i)
        if dq[0] <= i - k:
            dq.popleft()
        best = max(best, dp[i])
    return best
def css_quadratic(a, k):
    dp = [0] * len(a)
    for i, x in enumerate(a):
        dp[i] = x + max([0] + [dp[j] for j in range(max(0, i - k), i)])
    return max(dp)
for _ in range(300):
    a = [rng.randint(-9, 9) for _ in range(rng.randint(1, 12))]; k = rng.randint(1, 4)
    assert constrained_subsequence_sum(a, k) == css_quadratic(a, k)

# Convex hull trick: split a sequence into segments with cost (segment sum)^2 + C per segment.
def segments_quadratic(a, C):
    P = [0] + list(itertools.accumulate(a)); n = len(a); dp = [0] + [math.inf] * n
    for i in range(1, n + 1):
        dp[i] = min(dp[j] + (P[i] - P[j]) ** 2 + C for j in range(i))
    return dp[n]
def segments_cht(a, C):
    # dp[i] = min_j (dp[j] + P[j]^2 - 2 P[j] P[i]) + P[i]^2 + C ; lines y = m x + b with m = -2 P[j], b = dp[j] + P[j]^2
    P = [0] + list(itertools.accumulate(a)); n = len(a); dp = [0] * (n + 1)
    hull = deque()                                  # slopes decreasing (P increasing for positive a), queries increasing
    def bad(l1, l2, l3):
        return (l3[1] - l1[1]) * (l1[0] - l2[0]) <= (l2[1] - l1[1]) * (l1[0] - l3[0])
    def add(m, b):
        hull.append((m, b))
        while len(hull) >= 3 and bad(hull[-3], hull[-2], hull[-1]):
            del hull[-2]
    add(0, 0)
    for i in range(1, n + 1):
        x = P[i]
        while len(hull) >= 2 and hull[1][0] * x + hull[1][1] <= hull[0][0] * x + hull[0][1]:
            hull.popleft()
        m, b = hull[0]
        dp[i] = m * x + b + x * x + C
        add(-2 * P[i], dp[i] + P[i] * P[i])
    return dp[n]
for _ in range(300):
    a = [rng.randint(1, 9) for _ in range(rng.randint(1, 15))]; C = rng.randint(0, 50)
    assert segments_cht(a, C) == segments_quadratic(a, C)

# Divide-and-conquer optimization: split into exactly t groups minimizing the sum of squared group sums.
def groups_quadratic(a, t):
    P = [0] + list(itertools.accumulate(a)); n = len(a)
    prev = [0] + [math.inf] * n
    for _ in range(t):
        cur = [math.inf] * (n + 1)
        for i in range(1, n + 1):
            cur[i] = min(prev[j] + (P[i] - P[j]) ** 2 for j in range(i))
        prev = cur
    return prev[n]
def groups_dnc(a, t):
    P = [0] + list(itertools.accumulate(a)); n = len(a)
    prev = [0] + [math.inf] * n
    for _ in range(t):
        cur = [math.inf] * (n + 1)
        def solve(lo, hi, optlo, opthi):
            if lo > hi:
                return
            mid = (lo + hi) // 2; best, arg = math.inf, optlo
            for j in range(optlo, min(mid, opthi + 1)):
                v = prev[j] + (P[mid] - P[j]) ** 2
                if v < best:
                    best, arg = v, j
            cur[mid] = best
            solve(lo, mid - 1, optlo, arg); solve(mid + 1, hi, arg, opthi)
        solve(1, n, 0, n - 1)
        prev = cur
    return prev[n]
for _ in range(300):
    a = [rng.randint(0, 9) for _ in range(rng.randint(1, 12))]; t = rng.randint(1, len(a))
    assert groups_dnc(a, t) == groups_quadratic(a, t)

# Knuth optimization: merge adjacent piles, cost = size of merged pile.
def merge_piles_cubic(a):
    n = len(a); P = [0] + list(itertools.accumulate(a)); dp = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            dp[i][j] = min(dp[i][k] + dp[k + 1][j] for k in range(i, j)) + P[j + 1] - P[i]
    return dp[0][n - 1]
def merge_piles_knuth(a):
    n = len(a); P = [0] + list(itertools.accumulate(a))
    dp = [[0] * n for _ in range(n)]; opt = [[i] * n for i in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1; best = math.inf
            for k in range(opt[i][j - 1], min(opt[i + 1][j], j - 1) + 1):
                v = dp[i][k] + dp[k + 1][j]
                if v < best:
                    best, opt[i][j] = v, k
            dp[i][j] = best + P[j + 1] - P[i]
    return dp[0][n - 1]
for _ in range(300):
    a = [rng.randint(1, 9) for _ in range(rng.randint(1, 10))]
    assert merge_piles_knuth(a) == merge_piles_cubic(a)

# Sum over subsets.
def sos(f, n):
    g = f[:]
    for i in range(n):
        for mask in range(1 << n):
            if mask >> i & 1:
                g[mask] += g[mask ^ (1 << i)]
    return g
for _ in range(50):
    n = rng.randint(0, 6); f = [rng.randint(0, 9) for _ in range(1 << n)]
    g = sos(f, n)
    assert all(g[m] == sum(f[s] for s in range(1 << n) if s & m == s) for m in range(1 << n))
print("advanced DP and optimization checks pass")
```

All checks pass in the recorded run. Held–Karp agrees with enumeration of all tours for up to 7 cities, the assignment DP with enumeration of all permutations, and submask enumeration visits exactly $3^{10}$ pairs. The digit DPs agree with direct counting up to 3,000 and count the integers up to $10^{18}$ with digit sum 50 (1,264,175,877,686,580) in a fraction of a second. Rerooting agrees with a BFS from every vertex; the knight and New 21 probabilities agree with recursive references; the simulated mean number of rolls until a six is close to 6; the stone-game difference agrees with minimax. The broken-profile DP gives 3 tilings for $2\times3$, 11 for $3\times4$, none for $3\times3$, and 12,988,816 for the $8\times8$ board. Automaton counting agrees with enumeration of all binary strings. The monotone-queue, convex-hull-trick, divide-and-conquer and Knuth optimizations each agree with their unoptimized $O(n^2)$ or $O(n^3)$ references on hundreds of random inputs, and the SOS transform agrees with direct submask summation.

## Interview questions with model answers

**"Why does Held–Karp need both the set and the last city?"** The set determines which cities remain; the last city determines the cost of the next edge. Two partial tours with the same set but different endpoints have different futures.

**"How do you count numbers up to $N$ with a digit property?"** Digit DP over positions with a tight flag (whether the prefix equals $N$'s prefix), the property's state, and a leading-zero flag if needed; memoize; answer ranges as $f(R)-f(L-1)$.

**"What is rerooting?"** Computing a tree DP for every possible root in $O(n)$: one postorder pass for subtree values and one preorder pass that moves the root from parent to child, adjusting the answer by the change in contributions.

**"When does the convex hull trick apply?"** When the transition minimizes over $j$ an expression of the form $`\text{slope}_j\cdot x_i+\text{intercept}_j`$; with monotone slopes and queries a deque gives amortized $O(1)$, otherwise a Li Chao tree gives $O(\log C)$.

**"How do you represent a two-player game's value?"** As the score difference from the perspective of the player to move, with $\text{dp}[s]=\max_{\text{moves}}(\text{gain}-\text{dp}[s'])$.

## Hard interview questions with worked answers

**Q1. "Find the minimum cost to visit all nodes of a graph (any start, revisits allowed), $n\le12$."** BFS distances between all pairs (unweighted) or Floyd–Warshall (weighted), then Held–Karp over (mask, last) with free start (initialize `dp[1 << i][i] = 0` for all $i$) and no return: $O(2^nn^2)$. Alternatively BFS directly over states (node, mask) with unit edges, $O(2^n(V+E))$.

**Q2. "Count integers in $[1,10^{18}]$ divisible by the sum of their digits."** For each possible digit sum $s$ from 1 to 162, run a digit DP with state (position, tight, current digit sum, value modulo $s$) and count numbers whose digit sum is exactly $s$ and whose remainder is 0. The state space per $s$ is about $19\cdot2\cdot163\cdot s$; total around $10^8$ elementary steps, heavy in Python but standard in C++.

**Q3. "Split an array of $n=10^5$ positive numbers into $k=100$ contiguous groups minimizing the sum of squared group sums."** The plain layered DP is $O(kn^2)=10^{12}$. The cost $(P_i-P_j)^2$ satisfies the quadrangle inequality, so divide-and-conquer optimization gives $O(kn\log n)\approx1.7\times10^8$; the convex hull trick per layer gives $O(kn)=10^7$, since slopes ($-2P_j$) and queries ($P_i$) are both monotone. An alternative with Lagrangian relaxation ("aliens trick") removes the $k$ dimension by penalizing each group and binary-searching the penalty.

## Exercises

**Exercise 120.1.** Use bitmask DP to find the shortest string that contains each of $n\le12$ given strings as a substring.

*Solution.* Remove strings contained in others; compute pairwise overlaps $o(i,j)$ (longest suffix of $i$ that is a prefix of $j$); `dp[mask][j]` = maximum total overlap of an ordering of `mask` ending with $j$; the shortest length is the total length minus the best overlap, and the string is reconstructed with parent pointers. $O(2^nn^2)$ plus overlap computation.

**Exercise 120.2.** Show that for an even number of piles in the stone game the first player never loses.

*Solution.* Colour piles alternately black and white by index. The first player can always take a pile of a chosen colour: initially both ends have different colours; after the first player takes one colour, the two exposed ends are both of the other colour, so the second player must take that colour, exposing one end of the first colour again. The first player thus collects all piles of the colour with the larger total, getting at least half.

**Exercise 120.3.** Count binary strings of length $n=10^{18}$ (modulo $10^9+7$) with no two consecutive ones.

*Solution.* States "last bit 0" and "last bit 1" with transition matrix $`\begin{pmatrix}1&1\cr 1&0\end{pmatrix}`$; the count is $F_{n+2}$, computed by matrix exponentiation in $O(\log n)$ (Chapter 109).

```python
def no_consecutive_ones(n, mod=10**9 + 7):
    def mul(A, B):
        return [[(A[0][0] * B[0][0] + A[0][1] * B[1][0]) % mod, (A[0][0] * B[0][1] + A[0][1] * B[1][1]) % mod],
                [(A[1][0] * B[0][0] + A[1][1] * B[1][0]) % mod, (A[1][0] * B[0][1] + A[1][1] * B[1][1]) % mod]]
    R, M, e = [[1, 0], [0, 1]], [[1, 1], [1, 0]], n + 2
    while e:
        if e & 1:
            R = mul(R, M)
        M = mul(M, M); e >>= 1
    return R[0][1]
assert [no_consecutive_ones(n) for n in range(1, 8)] == [sum("11" not in "".join(s) for s in itertools.product("01", repeat=n)) for n in range(1, 8)]
```

**Exercise 120.4.** Count the integers in $[0,N]$ whose decimal digits sum to a multiple of $k$, for $N\le10^{18}$ and $k\le100$.

*Solution.* Digit DP over the digits of $N$ with state (position, digit sum modulo $k$, tight), where "tight" records whether the prefix equals $N$'s prefix (so the next digit is bounded by $N$'s digit) or is already smaller (any digit allowed). Memoize the non-tight states. $O(19\cdot k\cdot10)$ transitions.

```python
import random
from functools import lru_cache

def count_digit_sum_multiple(N, k):
    digits = list(map(int, str(N)))
    @lru_cache(None)
    def go(pos, mod, tight):
        if pos == len(digits): return 1 if mod == 0 else 0
        hi = digits[pos] if tight else 9
        return sum(go(pos + 1, (mod + d) % k, tight and d == hi) for d in range(hi + 1))
    return go(0, 0, True)

r = random.Random(1204)
for _ in range(300):
    N, k = r.randint(0, 3000), r.randint(1, 12)
    assert count_digit_sum_multiple(N, k) == sum(1 for x in range(N + 1) if sum(map(int, str(x))) % k == 0)
```

**Exercise 120.5.** Minimum cost to merge stones: $n$ piles in a row, merging two adjacent piles costs their total; find the minimum total cost to merge all into one.

*Solution.* Interval DP: `cost[i][j]` = minimum cost to merge piles $i..j$ into one, equal to $\min_{i\le m< j}(\text{cost}[i][m]+\text{cost}[m+1][j])+\text{sum}(i..j)$, because the last merge combines a merged left part and a merged right part, and its cost is the total of the interval regardless of the split. $O(n^3)$; Knuth's optimization (Chapter 120) reduces it to $O(n^2)$ because the optimal split points are monotone for this cost.

```python
def merge_stones(a):
    n = len(a); P = [0]
    for x in a: P.append(P[-1] + x)
    cost = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            cost[i][j] = min(cost[i][m] + cost[m + 1][j] for m in range(i, j)) + P[j + 1] - P[i]
    return cost[0][n - 1] if n else 0
def brute_merge(a):
    if len(a) <= 1: return 0
    return min(a[i] + a[i + 1] + brute_merge(a[:i] + [a[i] + a[i + 1]] + a[i + 2:]) for i in range(len(a) - 1))
for _ in range(200):
    a = [r.randint(1, 9) for _ in range(r.randint(1, 7))]
    assert merge_stones(a) == brute_merge(a)
```

**Exercise 120.6.** Longest increasing path in a DAG where vertices have values: maximize the number of vertices on a path whose values strictly increase. Why is this DP valid even when the graph has cycles, provided values strictly increase along edges taken?

*Solution.* Restricting to edges $u\to v$ with $\text{val}(u)< \text{val}(v)$ yields an acyclic graph (values strictly increase along any path, so no path returns to its start), and the longest path in a DAG is a DP in topological order, here sorting vertices by decreasing value. The original graph's cycles are irrelevant because the usable edges cannot form one. This is Drill 128.13 in graph form.

```python
def longest_increasing_path_graph(vals, edges):
    best = {}
    for v in sorted(range(len(vals)), key=lambda v: -vals[v]):
        best[v] = 1 + max([best[w] for u, w in edges if u == v and vals[w] > vals[v]], default=0)
    return max(best.values())
for _ in range(200):
    n = r.randint(1, 7); vals = [r.randint(0, 5) for _ in range(n)]
    edges = [(u, v) for u in range(n) for v in range(n) if u != v and r.random() < 0.3]
    def dfs(u):
        return 1 + max([dfs(v) for a, v in edges if a == u and vals[v] > vals[u]], default=0)
    assert longest_increasing_path_graph(vals, edges) == max(dfs(u) for u in range(n))
```

**Exercise 120.7.** Using the convex hull trick, minimize $\text{dp}[i]=\min_{j< i}(\text{dp}[j]+(x_i-x_j)^2)+C$ for increasing $x$, in $O(n)$.

*Solution.* Expand: $\text{dp}[j]+x_j^2-2x_jx_i+x_i^2$. For fixed $j$ this is a line in $x_i$ with slope $-2x_j$ and intercept $\text{dp}[j]+x_j^2$, plus terms not depending on $j$. Slopes decrease as $j$ increases, and query points $x_i$ increase, so a deque of lines forming the lower envelope answers each query by popping lines from the front that are no longer optimal and adds each new line by popping lines from the back that it makes useless. Amortized $O(1)$ per step.

```python
def cht_dp(x, C):
    n = len(x); dp = [0] * n; hull = []                 # lines (m, b) for y = m*X + b
    def bad(l1, l2, l3):                                # l2 useless if l1 and l3 intersect left of l1-l2
        return (l3[1] - l1[1]) * (l1[0] - l2[0]) <= (l2[1] - l1[1]) * (l1[0] - l3[0])
    hull.append((-2 * x[0], dp[0] + x[0] ** 2)); head = 0
    for i in range(1, n):
        while head + 1 < len(hull) and hull[head + 1][0] * x[i] + hull[head + 1][1] <= hull[head][0] * x[i] + hull[head][1]: head += 1
        m, b = hull[head]; dp[i] = m * x[i] + b + x[i] ** 2 + C
        line = (-2 * x[i], dp[i] + x[i] ** 2)
        while len(hull) - head >= 2 and bad(hull[-2], hull[-1], line): hull.pop()
        hull.append(line)
    return dp
for _ in range(300):
    x = sorted(r.sample(range(0, 60), r.randint(1, 12))); C = r.randint(0, 30)
    dp = [0] * len(x)
    for i in range(1, len(x)): dp[i] = min(dp[j] + (x[i] - x[j]) ** 2 for j in range(i)) + C
    assert cht_dp(x, C) == dp
```

## Reference problem bank: dynamic programming

The following worked problems retain the earlier ML reference's algorithm examples in their DSA subject chapter. Use them as additional implementation and proof practice after the main treatment. Their complete executable block uses its own seeded checks.

#### The method

Dynamic programming applies when a problem decomposes into subproblems that overlap (the same subproblem recurs in many branches of a recursion) and the optimal answer is built from optimal answers to subproblems (optimal substructure). The Fibonacci recursion $f(n)=f(n-1)+f(n-2)$ makes $O(\varphi^n)$ calls but has only $n+1$ distinct subproblems; storing each answer once (memoization, top-down) or filling a table in dependency order (tabulation, bottom-up) gives $O(n)$.

**A derivation process.** (1) Define the state: what must be known about the past to solve the rest optimally, and no more. (2) Write the recurrence by considering the last decision (or the first). (3) Fix the base cases. (4) Choose an evaluation order in which every dependency is computed first. (5) Read off the answer, which may be one table entry or the best over many. (6) Reduce space when each row depends only on the previous one. (7) Reconstruct the solution, if required, by storing choices or walking back through the table. Missing information in the state gives wrong answers; irrelevant history in the state makes the table exponentially large. Memoization has cost (number of states) × (work per state), which is the complexity argument for every DP.

**Three kinds of DP.** *Boolean* DPs ask whether something is possible and combine with "or"; *counting* DPs ask how many ways and combine with sums, with the base case "one way to do nothing"; *optimization* DPs combine with max or min, with impossible states initialized to $-\infty$ or $+\infty$. Mixing these up is a common source of bugs, for example initializing an exact-fill knapsack with zeros, which silently allows unfilled capacity.

#### One-dimensional and sequence problems

**Climbing stairs and house robber.** Ways to climb $n$ stairs with steps of 1 or 2 satisfy $f(n)=f(n-1)+f(n-2)$, the Fibonacci numbers, with two variables instead of a table. Robbing houses without taking two neighbours keeps two values, the best with and without taking the current house. If the houses form a circle, the first and last cannot both be taken, so solve the line without the first and the line without the last and take the better.

**Coin change, and why loop order matters.** The minimum number of coins for amount $v$ is $d(v)=1+\min_cd(v-c)$, with $d(0)=0$ and impossible amounts at $+\infty$. Counting is subtler. With the coin loop outside and the amount loop inside, each coin is considered once in a fixed order, so each *multiset* of coins is counted once ($1+2$ and $2+1$ are the same combination). With the amount loop outside, every coin can be the last one at every amount, so ordered *sequences* are counted. Both are correct DPs for different questions; the test checks each against an enumeration of all sequences and multisets.

**Knapsack.** For 0/1 knapsack with one-dimensional table $d[c]$ (best value with capacity $c$), iterating the capacity *downward* for each item ensures that $d[c-w_i]$ still refers to the previous item set, so each item is used at most once; iterating upward lets the item be added again in the same pass, which is exactly the unbounded knapsack. The table has $(n+1)(C+1)$ entries, so the algorithm runs in $O(nC)$. This is *pseudo-polynomial*: polynomial in the numeric value $C$ but exponential in the number of bits needed to write $C$, consistent with knapsack being NP-hard.

**Subset sum with a bitset.** Represent the set of reachable sums as the bits of one integer; adding element $x$ is `reach |= reach << x`. This is the same DP as the Boolean table, but each step processes a whole row in machine words, about 64 times faster in compiled languages and dramatically faster in Python. Partition into two equal halves is subset sum with target half the total.

**Longest increasing subsequence.** The $O(n^2)$ DP sets $L_i=1+\max_{j< i,\thinspace a_j< a_i}L_j$. The $O(n\log n)$ method keeps `tails[k]`, the smallest possible tail of an increasing subsequence of length $k+1$; the array stays sorted, and each element either extends the longest run or replaces the first tail not smaller than it (binary search). Replacing keeps every length achievable with a smaller tail, which can only help later elements. For a strictly increasing subsequence use `bisect_left`; for non-decreasing, `bisect_right`. The length of `tails` is the answer; reconstructing the subsequence needs predecessor links. Russian-doll envelopes reduce to LIS after sorting by width ascending and height descending (Chapter 113).

#### Two-sequence and grid problems

**Longest common subsequence.** With $d[i][j]$ the LCS of the prefixes $a_{< i}$ and $b_{< j}$: if $a_{i-1}=b_{j-1}$, then $d[i][j]=d[i-1][j-1]+1$, otherwise $\max(d[i-1][j],d[i][j-1])$. The recurrence needs two indices because the two prefixes shrink independently. Each row depends only on the previous one, so two rows suffice for the length, but reconstruction walks back through the full table. The test checks the length against enumeration and that the reconstructed string is a common subsequence of that length.

**Edit distance.** With insertions, deletions, and substitutions of unit cost, $d[i][j]=d[i-1][j-1]$ if the characters match and otherwise $1+\min(d[i-1][j-1],d[i-1][j],d[i][j-1])$, for substitution, deletion, and insertion. In one-row form, the diagonal value $d[i-1][j-1]$ is overwritten before it is needed, so it must be saved (the code keeps the previous row). The test compares with a breadth-first search over strings reachable by single edits.

**Grid paths.** The minimum path sum moving right or down is $d[i][j]=g_{ij}+\min(d[i-1][j],d[i][j-1])$, a DP because the moves define a DAG; if moves in all four directions were allowed, the graph would have cycles and Dijkstra would be needed (Chapter 116). The largest square of ones has side $1+\min$ of the three neighbours above, left, and diagonal.

#### Interval and state-machine DPs

**Interval DP.** When the answer for a range is built from answers for subranges, iterate over ranges by increasing length. The longest palindromic subsequence of $s[i..j]$ is $2+$ that of $s[i+1..j-1]$ if the ends match, otherwise the better of dropping either end. *Burst balloons* is the classic case where the right decomposition is not obvious: choosing which balloon to burst *first* leaves two subproblems that interact through its neighbours, but choosing which balloon in $(i,j)$ to burst *last* makes its neighbours at that moment exactly $b_i$ and $b_j$, so $d[i][j]=\max_k d[i][k]+d[k][j]+b_ib_kb_j$, in $O(n^3)$. Matrix-chain multiplication and optimal binary search trees have the same structure.

**State machines.** Stock-trading problems are DPs over a small state machine: holding or not holding, and the number of transactions used, with transitions buy, sell, and wait. With at most $k$ transactions, $`\text{free}_t=\max(\text{free}_t,\text{hold}_t+p)`$ and $`\text{hold}_t=\max(\text{hold}_t,\text{free}_{t-1}-p)`$; a transaction fee subtracts on selling, and a cooldown adds a state. Writing the states and transitions explicitly prevents the off-by-one errors that ad hoc versions accumulate.

**Decode ways.** Counting decodings of a digit string into letters 1 to 26: $f(i)=[s_i\ne0]f(i-1)+[10\le s_{i-1}s_i\le26]f(i-2)$. Zeros are the trap: a lone zero cannot be decoded, and "06" is not a two-digit code. The counting base case is one way to decode the empty string.

#### Bitmask, digit, and optimized DPs

**Bitmask DP.** When the state is a subset of a small set, encode it as an integer. The travelling-salesman Held–Karp DP stores $best[S][j]$, the shortest path visiting exactly the set $S$ and ending at $j$, in $O(2^nn^2)$ instead of $O(n!)$; the last node is needed in the state because the cost of the next step depends on it. The assignment problem (each worker gets one job) needs only the set of assigned jobs, because the next worker is determined by the set's size.

**Digit DP.** To count integers in $[0,N]$ with a digit property, process the digits of $N$ from the most significant, with state (position, accumulated quantity, whether the prefix equals $N$'s prefix). The "tight" flag limits the next digit to $N$'s digit; once a smaller digit is chosen, all later digits are free.

**Weighted interval scheduling.** Earliest-finish greedy fails once intervals have weights. Sorting by end time, $best_i=\max(best_{i-1},w_i+best_{p(i)})$, where $p(i)$ is the last interval ending before interval $i$ starts, found by binary search, in $O(n\log n)$.

**Optimizing transitions.** When a transition takes a maximum over a sliding range of previous states, a monotonic deque gives it in amortized $O(1)$: for the best subsequence whose consecutive chosen indices are at most $k$ apart, $d_i=a_i+\max(0,\max_{i-k\le j< i}d_j)$, computed in $O(n)$. Binary search over a monotone array of states (as in LIS) and convex-hull tricks are other ways to speed up transitions.

**DP, greedy, backtracking, or BFS.** Use greedy when a provably safe local choice exists (Chapter 115); DP when choices interact but the future depends on a compact state; backtracking when the state cannot be compressed or all solutions must be listed (Chapter 118); BFS or Dijkstra when the subproblem graph has cycles (a DP needs an acyclic dependency order).

```python
import random, itertools, math, bisect
from functools import lru_cache
R = random.Random(6)
def check(name, fn, ref, gen, trials=300):
    for _ in range(trials):
        args = gen(); got, want = fn(*args), ref(*args)
        assert got == want, (name, args, got, want)
    print(f"{name:34s} ok ({trials} random cases against brute force)")
ri = lambda n, lo, hi: [R.randint(lo, hi) for _ in range(n)]

def climb(n):                                         # ways with steps 1 and 2: Fibonacci, O(1) space
    a, b = 1, 1
    for _ in range(n): a, b = b, a + b
    return a
def rob(a):                                           # no two adjacent
    take, skip = 0, 0
    for x in a: take, skip = skip + x, max(take, skip)
    return max(take, skip)
def rob_circular(a):                                  # first and last are adjacent: solve two linear cases
    return a[0] if len(a) == 1 else max(rob(a[1:]), rob(a[:-1]))
def rob_ref(a, circ=False):
    n = len(a); best = 0
    for m in range(1 << n):
        idx = [i for i in range(n) if m >> i & 1]
        if all(j - i > 1 for i, j in zip(idx, idx[1:])) and not (circ and n > 1 and 0 in idx and n - 1 in idx): best = max(best, sum(a[i] for i in idx))
    return best
def coin_change_min(coins, x):
    d = [0] + [math.inf] * x
    for v in range(1, x + 1):
        for c in coins:
            if c <= v and d[v - c] + 1 < d[v]: d[v] = d[v - c] + 1
    return -1 if d[x] == math.inf else d[x]
def coin_combinations(coins, x):                      # coins outer: each multiset counted once
    d = [1] + [0] * x
    for c in coins:
        for v in range(c, x + 1): d[v] += d[v - c]
    return d[x]
def coin_sequences(coins, x):                         # amount outer: ordered sequences counted
    d = [1] + [0] * x
    for v in range(1, x + 1): d[v] = sum(d[v - c] for c in coins if c <= v)
    return d[x]
def coin_ref(coins, x):
    seqs, multisets, best = 0, set(), math.inf
    def go(rem, path):
        nonlocal seqs, best
        if rem == 0: seqs += 1; multisets.add(tuple(sorted(path))); best = min(best, len(path)); return
        for c in coins:
            if c <= rem: go(rem - c, path + [c])
    go(x, []); return seqs, len(multisets), (-1 if best == math.inf else best)
def knapsack01(w, v, cap):                            # capacity loop runs backwards: each item used at most once
    d = [0] * (cap + 1)
    for wi, vi in zip(w, v):
        for c in range(cap, wi - 1, -1): d[c] = max(d[c], d[c - wi] + vi)
    return d[cap]
def knapsack_unbounded(w, v, cap):                    # forwards: an item may be reused within the same pass
    d = [0] * (cap + 1)
    for wi, vi in zip(w, v):
        for c in range(wi, cap + 1): d[c] = max(d[c], d[c - wi] + vi)
    return d[cap]
def knap_ref(w, v, cap, unbounded=False):
    best = 0; ranges = [range(cap // wi + 1) if unbounded else range(2) for wi in w]
    for k in itertools.product(*ranges):
        if sum(a * b for a, b in zip(k, w)) <= cap: best = max(best, sum(a * b for a, b in zip(k, v)))
    return best
def subset_sum_bitset(a, t):                          # bit s of 'reach' is 1 iff some subset sums to s
    reach = 1
    for x in a: reach |= reach << x
    return bool(reach >> t & 1)
def can_partition(a): s = sum(a); return s % 2 == 0 and subset_sum_bitset(a, s // 2)
def lis(a, strict=True):                              # patience sorting: tails[k] = smallest tail of an increasing run of length k+1
    tails = []
    for x in a:
        i = (bisect.bisect_left if strict else bisect.bisect_right)(tails, x)
        if i == len(tails): tails.append(x)
        else: tails[i] = x
    return len(tails)
def lis_ref(a, strict=True):
    return max([len(c) for k in range(len(a) + 1) for c in itertools.combinations(a, k) if all((x < y) if strict else (x <= y) for x, y in zip(c, c[1:]))])
def lcs(a, b):
    m, n = len(a), len(b); d = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n): d[i + 1][j + 1] = d[i][j] + 1 if a[i] == b[j] else max(d[i][j + 1], d[i + 1][j])
    i, j, out = m, n, []                              # reconstruct by walking back
    while i and j:
        if a[i - 1] == b[j - 1]: out.append(a[i - 1]); i -= 1; j -= 1
        elif d[i - 1][j] >= d[i][j - 1]: i -= 1
        else: j -= 1
    return d[m][n], "".join(reversed(out))
def is_subseq(s, t):
    it = iter(t); return all(c in it for c in s)
def lcs_ref(a, b): return max(k for k in range(min(len(a), len(b)) + 1) for c in itertools.combinations(a, k) if is_subseq(c, b))
def edit_distance(a, b):                              # one row plus the saved diagonal
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = prev[j - 1] if a[i - 1] == b[j - 1] else 1 + min(prev[j - 1], prev[j], cur[j - 1])
        prev = cur
    return prev[-1]
def edit_ref(a, b):                                   # BFS over strings reachable by single edits (small alphabet)
    from collections import deque
    alpha = sorted(set(a + b)) or ["a"]; q, seen = deque([(a, 0)]), {a}
    while q:
        s, d = q.popleft()
        if s == b: return d
        cands = [s[:i] + s[i + 1:] for i in range(len(s))] + [s[:i] + c + s[i:] for i in range(len(s) + 1) for c in alpha] + [s[:i] + c + s[i + 1:] for i in range(len(s)) for c in alpha]
        for t in cands:
            if t not in seen and len(t) <= max(len(a), len(b)) + 1: seen.add(t); q.append((t, d + 1))
def min_path_sum(g):
    m, n = len(g), len(g[0]); d = [math.inf] * n; d[0] = 0
    for i in range(m):
        for j in range(n): d[j] = g[i][j] + (0 if i == j == 0 else min(d[j], d[j - 1] if j else math.inf))
    return d[-1]
def path_ref(g):
    m, n = len(g), len(g[0]); best = math.inf
    for downs in itertools.combinations(range(m + n - 2), m - 1):
        i = j = 0; s = g[0][0]
        for k in range(m + n - 2):
            if k in downs: i += 1
            else: j += 1
            s += g[i][j]
        best = min(best, s)
    return best
def maximal_square(g):
    m, n = len(g), len(g[0]); d = [[0] * (n + 1) for _ in range(m + 1)]; best = 0
    for i in range(m):
        for j in range(n):
            if g[i][j]: d[i + 1][j + 1] = 1 + min(d[i][j], d[i][j + 1], d[i + 1][j]); best = max(best, d[i + 1][j + 1])
    return best * best
def lps(s):                                           # interval DP over substrings, by increasing length
    n = len(s); d = [[0] * n for _ in range(n)]
    for i in reversed(range(n)):
        d[i][i] = 1
        for j in range(i + 1, n): d[i][j] = d[i + 1][j - 1] + 2 if s[i] == s[j] else max(d[i + 1][j], d[i][j - 1])
    return d[0][n - 1] if n else 0
def burst_balloons(a):                                # classic interval DP: choose the LAST balloon to burst in (i, j)
    b = [1] + a + [1]; n = len(b); d = [[0] * n for _ in range(n)]
    for length in range(2, n):
        for i in range(n - length):
            j = i + length; d[i][j] = max(d[i][k] + d[k][j] + b[i] * b[k] * b[j] for k in range(i + 1, j))
    return d[0][n - 1]
def burst_ref(a):
    if not a: return 0
    return max((a[i - 1] if i else 1) * a[i] * (a[i + 1] if i + 1 < len(a) else 1) + burst_ref(a[:i] + a[i + 1:]) for i in range(len(a)))
def stock_k(prices, k):                               # state machine: hold[t] / free[t] after t buys
    hold = [-math.inf] * (k + 1); free = [0] * (k + 1)
    for p in prices:
        for t in range(1, k + 1): free[t] = max(free[t], hold[t] + p); hold[t] = max(hold[t], free[t - 1] - p)
    return max(free)
def stock_ref(prices, k):
    n = len(prices); best = 0
    for m in range(k + 1):
        for c in itertools.combinations(range(n), 2 * m):
            best = max(best, sum(prices[c[2 * t + 1]] - prices[c[2 * t]] for t in range(m)))
    return best
def stock_fee(prices, fee):
    hold, free = -math.inf, 0
    for p in prices: hold, free = max(hold, free - p), max(free, hold + p - fee)
    return free
def stock_fee_ref(prices, fee):
    @lru_cache(None)
    def f(i, holding):
        if i == len(prices): return 0 if not holding else -math.inf
        if holding: return max(f(i + 1, True), f(i + 1, False) + prices[i] - fee)
        return max(f(i + 1, False), f(i + 1, True) - prices[i])
    return f(0, False)
def decode_ways(s):                                   # '1'..'26'; zeros only inside 10 or 20
    a, b = 1, 0                                       # a = ways(i), b = ways(i - 1); ways(0) = 1
    for i in range(len(s)):
        c = (a if s[i] != "0" else 0) + (b if i and s[i - 1] != "0" and 10 <= int(s[i - 1:i + 1]) <= 26 else 0)
        a, b = c, a
    return a
def decode_ref(s):
    if not s: return 1
    t = decode_ref(s[1:]) if s[0] != "0" else 0
    if len(s) >= 2 and s[0] != "0" and int(s[:2]) <= 26: t += decode_ref(s[2:])
    return t
def tsp(d):                                           # Held-Karp: best[mask][last], O(2^n n^2)
    n = len(d); best = [[math.inf] * n for _ in range(1 << n)]; best[1][0] = 0
    for mask in range(1 << n):
        for last in range(n):
            if best[mask][last] == math.inf: continue
            for nxt in range(n):
                if not mask >> nxt & 1: m2 = mask | 1 << nxt; best[m2][nxt] = min(best[m2][nxt], best[mask][last] + d[last][nxt])
    return min(best[(1 << n) - 1][j] + d[j][0] for j in range(n)) if n > 1 else 0
def tsp_ref(d):
    n = len(d)
    return min(sum(d[p[i]][p[(i + 1) % n]] for i in range(n)) for p in ((0,) + q for q in itertools.permutations(range(1, n)))) if n > 1 else 0
def assignment(c):                                    # bitmask DP: worker i = popcount(mask)
    n = len(c); d = [math.inf] * (1 << n); d[0] = 0
    for mask in range(1 << n):
        i = bin(mask).count("1")
        if i == n: continue
        for j in range(n):
            if not mask >> j & 1: d[mask | 1 << j] = min(d[mask | 1 << j], d[mask] + c[i][j])
    return d[-1]
def count_digit_sum(N, S):                            # digit DP: numbers in [0, N] with digit sum S
    digits = list(map(int, str(N)))
    @lru_cache(None)
    def f(pos, s, tight):
        if s > S: return 0
        if pos == len(digits): return int(s == S)
        top = digits[pos] if tight else 9
        return sum(f(pos + 1, s + d, tight and d == top) for d in range(top + 1))
    return f(0, 0, True)
def weighted_intervals(iv):                           # sort by end; best[i] = max(best[i-1], w_i + best[last compatible])
    iv = sorted(iv, key=lambda t: t[1]); ends = [e for _, e, _ in iv]; best = [0]
    for i, (s, e, w) in enumerate(iv):
        j = bisect.bisect_right(ends, s, 0, i)        # intervals ending at or before s
        best.append(max(best[-1], best[j] + w))
    return best[-1]
def wi_ref(iv):
    return max(sum(w for _, _, w in c) for k in range(len(iv) + 1) for c in itertools.combinations(sorted(iv, key=lambda t: t[1]), k) if all(c[i][1] <= c[i + 1][0] for i in range(len(c) - 1)))
def max_sum_k_window_dp(a, k):                        # DP with monotonic deque: d[i] = a[i] + max(d[i-k..i-1], 0)
    from collections import deque
    d, dq, best = [0] * len(a), deque(), -math.inf
    for i, x in enumerate(a):
        while dq and dq[0] < i - k: dq.popleft()
        d[i] = x + max(0, d[dq[0]] if dq else 0); best = max(best, d[i])
        while dq and d[dq[-1]] <= d[i]: dq.pop()
        dq.append(i)
    return best
def ksub_ref(a, k):                                   # constrained subsequence sum: consecutive chosen indices differ by at most k
    n = len(a); best = -math.inf
    for m in range(1, 1 << n):
        idx = [i for i in range(n) if m >> i & 1]
        if all(j - i <= k for i, j in zip(idx, idx[1:])): best = max(best, sum(a[i] for i in idx))
    return best

check("climbing stairs", climb, lambda n: sum(math.comb(n - k, k) for k in range(n // 2 + 1)), lambda: (R.randint(0, 25),))
check("house robber", rob, rob_ref, lambda: (ri(R.randint(1, 10), 0, 9),))
check("house robber (circular)", rob_circular, lambda a: rob_ref(a, True), lambda: (ri(R.randint(1, 10), 0, 9),))
check("coin change: min / combos / sequences", lambda c, x: (coin_sequences(c, x), coin_combinations(c, x), coin_change_min(c, x)), coin_ref, lambda: (sorted(set(ri(R.randint(1, 3), 1, 5))), R.randint(0, 12)))
check("0/1 knapsack", knapsack01, knap_ref, lambda: (lambda n: (ri(n, 1, 6), ri(n, 1, 9), R.randint(0, 12)))(R.randint(1, 6)))
check("unbounded knapsack", knapsack_unbounded, lambda w, v, c: knap_ref(w, v, c, True), lambda: (lambda n: (ri(n, 1, 6), ri(n, 1, 9), R.randint(0, 12)))(R.randint(1, 4)))
check("subset sum (bitset) / partition", lambda a, t: (subset_sum_bitset(a, t), can_partition(a)), lambda a, t: (any(sum(c) == t for k in range(len(a) + 1) for c in itertools.combinations(a, k)), any(2 * sum(c) == sum(a) for k in range(len(a) + 1) for c in itertools.combinations(a, k))), lambda: (ri(R.randint(0, 8), 1, 9), R.randint(0, 30)))
check("LIS strict and non-decreasing", lambda a: (lis(a), lis(a, False)), lambda a: (lis_ref(a), lis_ref(a, False)), lambda: (ri(R.randint(0, 9), 0, 5),))
check("LCS length (+ valid reconstruction)", lambda a, b: (lambda r: (r[0], is_subseq(r[1], a) and is_subseq(r[1], b) and len(r[1]) == r[0]))(lcs(a, b)), lambda a, b: (lcs_ref(a, b), True), lambda: ("".join(R.choice("abc") for _ in range(R.randint(0, 7))), "".join(R.choice("abc") for _ in range(R.randint(0, 7)))))
check("edit distance", edit_distance, edit_ref, lambda: ("".join(R.choice("ab") for _ in range(R.randint(0, 5))), "".join(R.choice("ab") for _ in range(R.randint(0, 5)))), trials=150)
check("min path sum", min_path_sum, path_ref, lambda: (lambda m, n: ([ri(n, 0, 9) for _ in range(m)],))(R.randint(1, 4), R.randint(1, 4)))
check("maximal square", maximal_square, lambda g: max([k * k for k in range(1, min(len(g), len(g[0])) + 1) for i in range(len(g) - k + 1) for j in range(len(g[0]) - k + 1) if all(g[a][b] for a in range(i, i + k) for b in range(j, j + k))] or [0]), lambda: (lambda m, n: ([[int(R.random() < 0.7) for _ in range(n)] for _ in range(m)],))(R.randint(1, 5), R.randint(1, 5)))
check("longest palindromic subsequence", lps, lambda s: max([k for k in range(len(s) + 1) for c in itertools.combinations(s, k) if c == c[::-1]] or [0]), lambda: ("".join(R.choice("abc") for _ in range(R.randint(0, 9))),))
check("burst balloons (interval DP)", burst_balloons, burst_ref, lambda: (ri(R.randint(0, 6), 1, 5),))
check("stock with at most k transactions", stock_k, stock_ref, lambda: (ri(R.randint(0, 7), 0, 9), R.randint(1, 3)))
check("stock with fee", stock_fee, stock_fee_ref, lambda: (ri(R.randint(0, 9), 0, 9), R.randint(0, 3)))
check("decode ways", decode_ways, decode_ref, lambda: ("".join(R.choice("0121263") for _ in range(R.randint(0, 9))),))
check("TSP (Held-Karp)", tsp, tsp_ref, lambda: (lambda n: ([[0 if i == j else R.randint(1, 9) for j in range(n)] for i in range(n)],))(R.randint(1, 6)), trials=150)
check("assignment (bitmask DP)", assignment, lambda c: min(sum(c[i][p[i]] for i in range(len(c))) for p in itertools.permutations(range(len(c)))), lambda: (lambda n: ([ri(n, 0, 9) for _ in range(n)],))(R.randint(1, 6)))
check("digit DP (digit sum)", count_digit_sum, lambda N, S: sum(sum(map(int, str(x))) == S for x in range(N + 1)), lambda: (R.randint(0, 3000), R.randint(0, 20)))
check("weighted interval scheduling", weighted_intervals, wi_ref, lambda: ([(s, s + R.randint(1, 5), R.randint(1, 9)) for s in ri(R.randint(0, 7), 0, 12)],))
check("DP + monotonic deque", max_sum_k_window_dp, ksub_ref, lambda: (ri(R.randint(1, 9), -5, 5), R.randint(1, 3)))
```

Every DP matches exhaustive enumeration on random inputs: subsets for the robbers, knapsacks, subset sums, and constrained subsequences; all sequences and multisets for coin change; all subsequences for LIS, LCS, and palindromic subsequences; all monotone paths, squares, and transaction choices; all orderings for burst balloons, TSP, and assignment; direct counting for digit sums; and breadth-first search over edits for edit distance.

## Fundamentals and follow-up

### Compressing dynamic programming

**Fundamentals.** A recurrence computes each new value from only the two previous values. How many previous results need to be retained if only the final value is requested?

**Follow-up.** A 0–1 knapsack implementation stores a single table. Explain why capacities must be updated downward for an item of positive weight $w$.

### Worked solutions

**Fundamentals.** Two previous results suffice. Store them until the new result is computed, then discard the older one.

**Follow-up.** For capacity $c$, the candidate taking the current item uses the old entry for $c-w$. A downward pass has yet to modify that smaller index, so the candidate uses the previous item's table. In an upward pass the smaller entry may already include the item, allowing it to be used again in the same pass.

## Further reading

Michael Held and Richard Karp, "A dynamic programming approach to sequencing problems" (SIAM Journal, 1962). Donald Knuth, "Optimum binary search trees" (Acta Informatica, 1971), and F. Frances Yao, "Efficient dynamic programming using quadrangle inequalities" (STOC 1980). Zvi Galil and Kunsoo Park, "Dynamic programming with convexity, concavity and sparsity" (Theoretical Computer Science, 1992). Steven Halim and Felix Halim, *Competitive Programming 4* (2020), chapters on DP techniques. The cp-algorithms.com articles on the convex hull trick, divide-and-conquer DP, Knuth's optimization and SOS DP. Antti Laaksonen, *Guide to Competitive Programming* (2nd edition, 2020).

**Primary course material (Appendix G).** [G01: Algorithms](source:G01); [G04: Competitive Programmer's Handbook](source:G04).
