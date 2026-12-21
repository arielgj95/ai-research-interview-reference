# Recursion, backtracking, constraint search, and pruning

A grid contains letters, and you want to spell a word by moving between adjacent squares. A square may be used once on a path, but it can be used again when you try a different path. The search must remember which squares belong to the current attempt and release them when it backs out.

That small rule is the heart of many backtracking problems. We'll describe what a partial answer contains, which choices extend it, and why some choices can be rejected without losing a valid answer.

## The search tree

A backtracking algorithm explores an implicit **tree of partial solutions**: the root is the empty partial solution; each edge is a decision (include element $i$ or not, place a queen in column $c$, append character $x$); each node is the partial solution obtained by the decisions on its path; leaves are complete solutions or dead ends. Depth-first traversal of this tree, generated on the fly, is the algorithm. It needs memory only for the current path, $O(\text{depth})$, plus the output.

Two designs of the tree are common for subset-like problems. In the **binary** design, level $i$ decides whether element $i$ is included, giving a complete binary tree of depth $n$ with $2^n$ leaves, each a subset. In the **"next element" design**, each node chooses which element to add next among those after the last chosen one; every node (not only leaves) is a subset, and there are $2^n$ nodes. Both enumerate each subset once; the second extends naturally to combinations of a fixed size (stop at depth $k$) and to skipping duplicates.

**The template** (choose, explore, unchoose):

```python
# fragment
def backtrack(state, choices):
    if is_complete(state):
        record(copy_of(state))
        return
    for choice in choices(state):
        if not feasible(state, choice):
            continue                # prune
        apply(state, choice)        # choose
        backtrack(state, ...)       # explore
        undo(state, choice)         # unchoose: restore exactly the previous state
```

Three implementation rules prevent most bugs. **Record a copy**: the state (a list) is mutated after recording, so `results.append(path)` stores a reference that ends up empty; `results.append(path[:])` stores the solution (Chapter 106). **Undo exactly what was applied**: every `append` paired with a `pop`, every `add` to a set with a `remove`, every board cell set with a reset; asymmetric undo leaves corrupted state for sibling branches. **Alternatively, pass new state** (`backtrack(path + [x])`): simpler and immune to undo bugs, at the cost of copying ($O(n)$ per call), which is acceptable when the depth is small.

## Enumeration problems

**Subsets.** All $2^n$ subsets of distinct elements. Next-element design: at each node, record the current subset, then for each index $j$ from `start` to $n-1$, append element $j$, recurse with `start = j + 1`, pop. Time $O(n2^n)$ (there are $2^n$ subsets and copying each costs up to $n$), which is optimal for listing them. An iterative alternative doubles a list of subsets for each element, and a bitmask loop over $0..2^n-1$ maps each integer to a subset (Chapter 123).

**Subsets with duplicates** (input like `[1, 2, 2]`, output each distinct subset once). Sort the input; at a node, skip an element equal to the previous element **at the same level** (`j > start and nums[j] == nums[j - 1]`). The reasoning: at a given node, choosing the first copy or the second copy of a value as "the next element" leads to identical subtrees, so only the first is explored; but taking both copies along one path (the second as a deeper choice, with `j == start`) is allowed. This "skip duplicates at the same depth" rule recurs in combination sum II and permutations with duplicates.

**Permutations.** All $n!$ orderings of distinct elements: at each level, choose any unused element (track usage with a boolean array or a set), recurse, unmark. Time $O(n\cdot n!)$. An alternative swaps element $i$ into position `start` and recurses on `start + 1`, swapping back afterwards; it uses no extra array but produces permutations in a different order.

**Permutations with duplicates.** Sort; skip element $j$ if it equals element $j-1$ and element $j-1$ is **not** currently used. This forces equal values to be placed in their original relative order, so each distinct permutation is generated once. (The variant "skip if element $j-1$ **is** used" also produces each distinct permutation once, by forcing the reverse order, but prunes later and explores more nodes; the laboratory measures the difference.)

**Combinations** (choose $k$ of $n$): the next-element design stopped at depth $k$, with the pruning bound that at least $k-|\text{path}|$ elements must remain: iterate $j$ only up to $n-(k-|\text{path}|)$.

**Combination sum** (candidates may be reused, find all combinations summing to a target): next-element design with recursion on `j` (not `j + 1`) to allow reuse, and pruning by sorting: once a candidate exceeds the remaining target, all later (larger) candidates do too, so break. **Combination sum II** (each candidate used at most once, input with duplicates): recursion on `j + 1` plus the same-level duplicate skip. **Combination sum III** ($k$ distinct numbers from 1 to 9 summing to $n$): combinations with a sum constraint, at most $\binom{9}{k}$ leaves.

**Letter combinations of a phone number**: a product of choices, one letter per digit; $O(4^n n)$.

**Generate parentheses** (all balanced strings of $n$ pairs): append `(` if fewer than $n$ have been opened, append `)` if fewer closed than opened. These two conditions prune every invalid prefix, so every leaf is a valid string, and the number of leaves is the Catalan number $C_n=\frac1{n+1}\binom{2n}{n}$ (Chapter 109), about $4^n/(n^{3/2}\sqrt\pi)$.

## Constraint search problems

**Palindrome partitioning** (all ways to split a string into palindromic pieces): at position `start`, try every end `j` such that `s[start..j]` is a palindrome, recurse from `j + 1`. Precomputing a table `pal[i][j]` by dynamic programming ($`O(n^2)`$) makes each test $O(1)$. The number of partitions can be $2^{n-1}$ (a string of identical characters), so the output dominates.

**Word search** (does a word exist in a grid as a path of adjacent cells, each used at most once?): DFS from each cell matching the first letter, marking cells on the current path as used (temporarily overwriting the cell and restoring it on return), and stopping at the first mismatch. Worst case $O(mn\cdot3^L)$ for a word of length $L$ (after the first step, at most three directions are new). For many words at once (Word Search II), a trie of the words lets one DFS search all of them together, pruning when the current path is not a prefix of any word (Chapter 122).

**$N$-queens.** Place $n$ queens on an $n\times n$ board with no two attacking. One queen per row; at row $r$, try each column $c$ not attacked: track used columns, used "down" diagonals ($r-c$ constant) and used "up" diagonals ($r+c$ constant) in sets or boolean arrays, so each test is $O(1)$. A bitmask version (Chapter 123) represents the three sets as integers and finds available columns with bit operations, which is several times faster. The number of solutions for $n=8$ is 92; the search explores far fewer than $n^n$ placements thanks to pruning.

**Sudoku.** Fill empty cells so that each row, column and box contains 1–9 once. Plain backtracking over empty cells in order works but can be slow; two improvements make it fast: maintain candidate sets per row, column and box (bitmasks), and choose next the empty cell with the **fewest candidates** (the minimum-remaining-values heuristic), which fails fast on dead ends and often leaves cells with a single candidate (forced moves). Sudoku is an instance of **exact cover**, which Knuth's Algorithm X with dancing links solves generally.

**Restore IP addresses** (insert three dots into a digit string to form valid addresses): four levels; each segment has one to three digits, value at most 255, and no leading zero unless it is exactly "0". Prune when the remaining digits cannot fill the remaining segments (more than three per segment or fewer than one).

**Partition into $k$ equal-sum subsets** (decide whether an array can be split into $k$ groups of equal sum): the target is $\text{sum}/k$, which must be an integer and at least the maximum element. Fill buckets one at a time: sort descending (large elements first fail fast), try to place each element into a bucket, and apply two prunings: skip a bucket whose current sum equals that of a previously tried bucket at the same level (placing the element into either gives symmetric subtrees), and if an element fails to fit into an **empty** bucket, stop (all empty buckets are equivalent). With memoization over the bitmask of used elements, the search becomes a $O(n2^n)$ dynamic program (Chapter 120). **Matchsticks to square** is the case $k=4$.

**Expression add operators** (insert `+`, `-`, `*` between digits to reach a target): the state carries the value so far and the value of the last multiplicative term, so that a `*` can undo the last term's addition: new value $=\text{value}-\text{last}+\text{last}\times x$. Numbers with leading zeros are forbidden (except "0" itself).

**Word break II** (all sentences formed by splitting a string into dictionary words): backtracking with memoization of the list of sentences for each suffix; without memoization, strings like `"aaaa...ab"` with dictionary `{a, aa, aaa}` cause exponential repeated work on suffixes that have no solution. The number of output sentences can itself be exponential.

### Practice with two copies of the same value

Generate unique subsets of $(1,1,2)$. Give the two ones distinct positions temporarily. At the root, choosing the second one would produce the same result as choosing the first, so skip the second at that level. After choosing the first one, the second is the first available choice at the next level. Taking it makes $(1,1)$, which should appear. The six subsets are the empty subset, $(1)$, $(1,1)$, $(2)$, $(1,2)$ and $(1,1,2)$. A rule that skips equal neighbors everywhere would lose the subsets containing two ones. A skip based on equality and the index being greater than the current level's start index avoids that error.

## Complexity of backtracking

The running time is (number of nodes visited) times (work per node). Without pruning, the number of nodes follows from the tree's shape: $2^n$ for subsets, $n!$ for permutations (more precisely $\sum_k n!/(n-k)!\approx e\cdot n!$ nodes), $b^d$ for a tree of branching factor $b$ and depth $d$. Work per node includes copying the solution at leaves, often $O(n)$. When the output itself is exponential, the algorithm is **output-sensitive**: generating all subsets in $O(n2^n)$ is optimal because the output has that size. Pruning reduces the visited nodes but rarely changes the worst-case bound, and its effect is best measured empirically, which is what the laboratory does.

Stating backtracking complexity in an interview: "There are at most $\binom{n}{k}$ leaves, each costing $O(k)$ to copy, and internal nodes are at most $k$ times the leaves, so $O(k\binom nk)$." Or for $N$-queens: "At most $n!$ placements since each row's queen takes a distinct column, and diagonal pruning cuts this substantially; the exact count is not known in closed form."

### Give each path its own set of used squares

Take a one-row board containing A, B and A. The word ABA succeeds by moving from left to right. ABAB fails, because after reaching the final A the only adjacent B is already part of that path. Starting the search from the rightmost A is a new attempt. The earlier attempt must leave its squares available again.

Keep a set of coordinates belonging to the current path. A call adds its square after checking bounds, membership and the next character, then removes the square when the call ends. On a successful branch the cleanup still runs before control returns to the caller. Keeping path membership outside the board also allows symbols such as the number sign to be searched as ordinary characters. Define the empty word as already matched, including on an empty board.

For a word of length $L$ on an $m$-by-$`n`$ board, there are $mn$ possible starting squares and at most four choices for the first move. After that, the square just used to arrive is already part of the path, leaving at most three choices per move. The search can still have exponential time in $L$, with $O(L)$ space for the path and the recursive calls. A quick failure when $L>mn$ avoids searching for a path longer than the board can hold. The implementation and checks appear together in the laboratory.

## Pruning, ordering, and memoization

**Feasibility pruning** abandons a partial solution that violates a constraint (a queen attacked, a sum exceeding the target, an unbalanced parenthesis).

**Bound pruning** abandons a partial solution that cannot complete: not enough elements left to reach size $k$, remaining capacity too small for the remaining items, a lower bound on the remaining cost exceeding the best solution found (branch and bound, below).

**Ordering** tries decisions most likely to fail first (most constrained variable: the Sudoku cell with fewest candidates; largest elements first in partition problems), so that dead ends are detected near the root, where cutting a branch saves the most work. For finding a single solution, trying the most promising value first (least constraining value) helps find it sooner.

**Symmetry breaking** avoids exploring equivalent states: the same-level duplicate skip, the "equal bucket sums" skip, fixing the first queen to the left half of the board and doubling the count (with care for the middle column when $n$ is odd).

**Memoization** applies when different paths reach the same **subproblem**, a state from which the future does not depend on how it was reached: the remaining suffix in word break, the set of used elements in partitioning, the position and remaining target in counting combinations. Storing the result for each such state turns the exponential tree into a graph of distinct states, often polynomial or $O(2^n)$ instead of $O(n!)$. Recognizing this transition from "search" to "dynamic programming" is one of the most valuable skills in the subject (Chapter 119). Memoization requires that the result depend only on the state's key, not on the path; if a partial solution must be output, memoize the set of completions per state (word break II) rather than a single value.

## Branch and bound

For optimization problems (minimize cost, maximize value) solved by search, **branch and bound** keeps the best complete solution found so far (the incumbent) and prunes any partial solution whose **optimistic bound** (a lower bound on the cost of any completion, for minimization) cannot beat the incumbent. The quality of the bound decides everything: for 0/1 knapsack, the fractional-knapsack value of the remaining items (Chapter 121) is an upper bound on the achievable value; for the travelling-salesman problem, the cost of a minimum spanning tree of the unvisited cities plus connections. Exploring the most promising branch first (best-first search with a priority queue) finds good incumbents early, which strengthens pruning. Integer-programming solvers are sophisticated branch-and-bound engines with linear-programming relaxations as bounds.

## Meet in the middle

When the search space is $2^n$ with $n$ around 40, too large to enumerate ($10^{12}$) but its square root is small ($10^6$), split the input into two halves, enumerate all $2^{n/2}$ partial results of each half, and combine them with sorting or hashing. **Subset sum** (is there a subset with sum exactly $T$?) or **closest subset sum**: compute all subset sums of each half, sort one list, and for each sum $s$ of the other half binary-search for $T-s$ (or the closest value): $O(2^{n/2}n)$ time and $O(2^{n/2})$ memory. The same idea counts 4-sum tuples from four lists in $O(n^2)$ by pairing sums of two lists, and underlies bidirectional search (Chapter 116).

## Iterative deepening

**Iterative deepening depth-first search** (IDDFS) runs depth-limited DFS with limits $1,2,3,\dots$ until a solution is found. It finds a shallowest solution, like BFS, with DFS's $O(d)$ memory; the repeated work is a constant factor for trees with branching factor $b\ge2$, because the last level dominates ($\sum_{i\le d}b^i\approx b^d\frac{b}{b-1}$). **IDA\*** adds a heuristic cost bound and is the standard method for puzzles like the 15-puzzle where BFS's memory is prohibitive.

## Theory of search

Backtracking is exponential in the worst case, and an expert interviewer's follow-ups probe what can still be said: how large is this search tree, without exploring it? What does constraint propagation buy, and at what cost? Is there a general algorithm for "choose pieces that cover everything exactly once"? Why does iterative deepening with a heuristic return an optimal answer? And why should we not expect a polynomial algorithm at all? This section answers each, with a laboratory for the computational claims.

### Estimating the size of a search tree

Before running a long search, one would like to know how long it will take. **Knuth's estimator** (1975) samples the tree with random probes. Starting at the root, repeatedly move to a uniformly random child until a leaf is reached; if the nodes along the probe have $d_0,d_1,\dots,d_{k-1}$ children, the estimate is

```math
X=1+d_0+d_0d_1+d_0d_1d_2+\dots+d_0d_1\cdots d_{k-1}.
```

**Theorem.** $X$ is an unbiased estimator of the number of nodes in the tree. *Proof.* Write $X$ as a sum over the nodes of the tree: a node $v$ at depth $j$ contributes $d_0d_1\cdots d_{j-1}$ (the branching factors of its ancestors) if the probe passes through $v$, and 0 otherwise. The probe passes through $v$ with probability $1/(d_0d_1\cdots d_{j-1})$, because at each ancestor it chooses the correct child out of $d_i$. So each node contributes exactly 1 in expectation, and by linearity $\mathbb E[X]$ is the number of nodes. $\square$ The same argument estimates any additive cost (time per node, number of solutions at the leaves). The estimator's weakness is variance: in unbalanced trees, rare probes into large subtrees carry huge weights, so many probes may be needed. Averaging $p$ independent probes reduces the standard deviation by $\sqrt p$, and the spread across probes is itself a useful warning that the tree is irregular.

```python
import itertools, random, statistics

def t118_queen_children(n, placed):
    row = len(placed)
    return [c for c in range(n)
            if all(c != pc and abs(c - pc) != row - pr for pr, pc in enumerate(placed))]

def t118_count_nodes(n, placed=()):
    return 1 + sum(t118_count_nodes(n, placed + (c,)) for c in t118_queen_children(n, placed))

def t118_knuth_estimate(n, rng):
    """One random root-to-leaf probe: 1 + d1 + d1 d2 + ... (Knuth, 1975)."""
    estimate, weight, placed = 1, 1, ()
    while True:
        children = t118_queen_children(n, placed)
        if not children:
            return estimate
        weight *= len(children)
        estimate += weight
        placed += (rng.choice(children),)

t118_rng = random.Random(118)
for t118_n in (8, 9, 10):
    exact = t118_count_nodes(t118_n)
    probes = [t118_knuth_estimate(t118_n, t118_rng) for _ in range(2000)]
    mean, sd = statistics.mean(probes), statistics.stdev(probes)
    print(f'{t118_n}-queens: exact {exact:,} nodes; mean of 2,000 probes {mean:,.0f} '
          f'(standard error {sd / len(probes) ** 0.5:,.0f}); one probe has relative sd {sd / mean:.2f}')
```

For 8, 9 and 10 queens, the mean of 2,000 probes (2,068, 8,416 and 35,661) is within about one standard error of the exact node counts (2,057, 8,394 and 35,539), as unbiasedness requires. A single probe has a relative standard deviation of 0.51 to 0.64 here; the growth with $n$ shows the trees becoming more irregular.

### Constraint propagation: arc consistency

A **constraint satisfaction problem** has variables with finite domains and constraints on tuples of variables. Backtracking assigns variables one at a time; **propagation** removes values that cannot appear in any solution, before and during the search. For binary constraints, a variable $x$ is **arc consistent** with respect to $y$ if every value in $D(x)$ has a supporting value in $D(y)$ satisfying the constraint between them. The **AC-3** algorithm (Mackworth, 1977) maintains a queue of arcs $(x,y)$, removes unsupported values from $D(x)$, and when $D(x)$ shrinks, re-queues every arc $(z,x)$ whose support may have been lost. With $e$ constraints and domains of size $d$, each arc is re-queued at most $d$ times (once per value removed from the domain at its head), and each revision costs $O(d^2)$, so AC-3 runs in $O(ed^3)$; AC-4 and later algorithms reach the optimal $O(ed^2)$. Propagation is sound (it never removes a value that appears in a solution) but incomplete: an arc-consistent problem may still have no solution, so search is still needed. **Maintaining arc consistency** after each assignment (MAC), combined with the minimum-remaining-values rule (branch on the variable with the smallest domain), is the standard design of practical solvers.

For Sudoku, every constraint is "two peers differ". A value $a$ of $x$ has a support in $y$ unless $D(y)=\lbrace a\rbrace$, so arc consistency amounts to removing each decided cell's value from its peers' domains, repeatedly, which is the "naked single" rule that human solvers use.

```python
def t118_random_sudoku(rng, blanks):
    grid = [[0] * 9 for _ in range(9)]
    def fill(k):
        if k == 81:
            return True
        r, c = divmod(k, 9)
        digits = list(range(1, 10)); rng.shuffle(digits)
        for d in digits:
            if all(grid[r][j] != d for j in range(9)) and all(grid[i][c] != d for i in range(9)) and \
               all(grid[i][j] != d for i in range(r // 3 * 3, r // 3 * 3 + 3) for j in range(c // 3 * 3, c // 3 * 3 + 3)):
                grid[r][c] = d
                if fill(k + 1):
                    return True
                grid[r][c] = 0
        return False
    fill(0)
    for k in rng.sample(range(81), blanks):
        grid[k // 9][k % 9] = 0
    return grid

t118_peers = {(r, c): {(i, j) for i in range(9) for j in range(9) if (i, j) != (r, c) and
                       (i == r or j == c or (i // 3, j // 3) == (r // 3, c // 3))} for r in range(9) for c in range(9)}

def t118_ac3(domains):
    """Arc consistency for all-different constraints between peers; returns False on a wipe-out."""
    queue = [(x, y) for x in domains for y in t118_peers[x]]
    while queue:
        x, y = queue.pop()
        if len(domains[y]) == 1 and domains[y] <= domains[x]:     # revise: a value of x needs a support in y
            domains[x] = domains[x] - domains[y]
            if not domains[x]:
                return False
            queue.extend((z, x) for z in t118_peers[x] if z != y)
    return True

def t118_solve(grid, propagate):
    nodes = 0
    def consistent(cell, d, assignment):
        return all(assignment.get(p) != d for p in t118_peers[cell])
    def plain(assignment, cells):
        nonlocal nodes
        nodes += 1
        if not cells:
            return dict(assignment)
        cell = cells[0]
        for d in range(1, 10):
            if consistent(cell, d, assignment):
                assignment[cell] = d
                result = plain(assignment, cells[1:])
                if result:
                    return result
                del assignment[cell]
        return None
    def mac(domains):
        nonlocal nodes
        nodes += 1
        if not t118_ac3(domains):
            return None
        open_cells = [x for x in domains if len(domains[x]) > 1]
        if not open_cells:
            return {x: next(iter(v)) for x, v in domains.items()}
        cell = min(open_cells, key=lambda x: len(domains[x]))    # minimum remaining values
        for d in sorted(domains[cell]):
            trial = dict(domains); trial[cell] = {d}
            result = mac(trial)
            if result:
                return result
        return None
    given = {(r, c): grid[r][c] for r in range(9) for c in range(9) if grid[r][c]}
    if propagate:
        solution = mac({(r, c): ({grid[r][c]} if grid[r][c] else set(range(1, 10))) for r in range(9) for c in range(9)})
    else:
        solution = plain(dict(given), [(r, c) for r in range(9) for c in range(9) if not grid[r][c]])
    assert all(solution[x] != solution[p] for x in solution for p in t118_peers[x])
    return nodes

for t118_blanks in (45, 55, 60):
    plain_nodes, mac_nodes = [], []
    for _ in range(5):
        puzzle = t118_random_sudoku(t118_rng, t118_blanks)
        plain_nodes.append(t118_solve(puzzle, False))
        mac_nodes.append(t118_solve(puzzle, True))
    print(f'{t118_blanks} blanks: plain backtracking median {statistics.median(plain_nodes):,.0f} nodes; '
          f'arc consistency + MRV median {statistics.median(mac_nodes):,.0f} nodes')
```

On random puzzles with 45, 55 and 60 blank cells (five each, generated by blanking a random completed grid), plain backtracking in row order used a median of 173, 926 and 718 nodes, while MAC with minimum remaining values used 2, 12 and 22. Most of the work moved from search to propagation; the median hides a large spread for plain backtracking, whose cost depends on where the early cells' wrong guesses are detected.

### Exact cover and Algorithm X

Many puzzles are instances of **exact cover**: given a universe of items and a family of subsets (rows), choose rows that cover every item exactly once. Sudoku (324 items: each cell filled, each digit once per row, column and box), $N$-queens (with optional items for diagonals), polyomino tilings and some scheduling problems all reduce to it, and exact cover is NP-complete (it is one of Karp's 21 problems, 1972). **Algorithm X** (Knuth, 2000) is the natural backtracking for it: choose an uncovered item, preferably the one with the fewest rows covering it (minimum remaining values again); for each row covering it, select the row, delete every item it covers and every row that conflicts with it, recurse, and restore. **Dancing links** is Knuth's implementation technique, in which deletions from doubly linked lists are undone in reverse order in $O(1)$ each by remembering the removed node's neighbours (`x.left.right = x.right` is undone by `x.left.right = x`). In Python, dictionaries of sets express the same algorithm compactly, with the undo performed by re-adding removed rows in reverse order.

```python
def t118_algorithm_x(columns, rows, counter):
    """Knuth's Algorithm X with dictionaries: columns maps each item to the set of rows covering it."""
    if not columns:
        yield []
        return
    counter[0] += 1
    item = min(columns, key=lambda c: len(columns[c]))           # fewest candidates first
    for r in list(columns[item]):
        removed = []
        for j in rows[r]:                                         # cover every item of row r
            for i in columns[j]:
                for k in rows[i]:
                    if k != j:
                        columns[k].discard(i)
            removed.append((j, columns.pop(j)))
        for rest in t118_algorithm_x(columns, rows, counter):
            yield [r] + rest
        for j, block in reversed(removed):                        # uncover in reverse order
            columns[j] = block
            for i in block:
                for k in rows[i]:
                    if k != j:
                        columns[k].add(i)

def t118_exact_covers_brute(universe, rows):
    names = list(rows)
    return sum(1 for size in range(len(names) + 1) for subset in itertools.combinations(names, size)
               if sorted(x for r in subset for x in rows[r]) == sorted(universe))

for _ in range(200):
    universe = list(range(t118_rng.randint(1, 7)))
    rows = {f'r{i}': t118_rng.sample(universe, t118_rng.randint(1, len(universe))) for i in range(t118_rng.randint(1, 9))}
    columns = {x: {r for r in rows if x in rows[r]} for x in universe}
    assert len(list(t118_algorithm_x(columns, rows, [0]))) == t118_exact_covers_brute(universe, rows)
print('Algorithm X counts the same exact covers as brute force on 200 random instances')
```

Algorithm X counts exactly the same number of exact covers as an exhaustive search over all subsets of rows on 200 random small instances.

### Iterative deepening with a heuristic

**IDA\*** (Korf, 1985) is iterative deepening on $f=g+h$ rather than on depth: each iteration is a depth-first search that prunes nodes with $f$ above a threshold, and the next threshold is the smallest $f$ value that exceeded the current one. With an admissible heuristic it returns an optimal solution: by induction over iterations, the threshold never exceeds the optimal cost $C^\ast$ while no solution has been found (along an optimal path every node has $f\le C^\ast$, so an iteration with threshold at least $C^\ast$ finds a solution of cost at most the threshold, and thresholds increase to exactly the smallest values that occur), and the first solution found has cost equal to the threshold, which is at most $C^\ast$. It uses memory linear in the depth, which is why it solves the 15-puzzle where A\* exhausts memory, at the price of re-expanding nodes when many distinct $f$ values occur.

### Why exponential search is expected

Backtracking algorithms for these problems are exponential because the problems are NP-hard in general: generalised Sudoku on $n^2\times n^2$ grids is NP-complete (Yato and Seta, 2003), as are exact cover and graph colouring. The **exponential time hypothesis** (Impagliazzo and Paturi, 2001), that 3-SAT on $n$ variables cannot be solved in $2^{o(n)}$ time, implies that many of these problems also need $2^{\Omega(n)}$ time for natural size measures, so pruning, ordering and propagation improve the base of the exponent or the constant, not the exponential nature. That is the honest answer to "can you make this backtracking polynomial?", and the reason the interview version of such problems states small bounds ($n\le12$ queens, a single $9\times9$ Sudoku). Chapter 127 develops the reductions.

## Implementation laboratory

The laboratory implements the chapter's searches and checks them against independent generators (`itertools`) or brute force, counts visited nodes to show the effect of pruning choices, and compares meet in the middle with brute force.

```python
import itertools, random, bisect
from collections import Counter

rng = random.Random(118)

def subsets(nums):
    res, path = [], []
    def go(start):
        res.append(path[:])
        for j in range(start, len(nums)):
            path.append(nums[j]); go(j + 1); path.pop()
    go(0)
    return res

def subsets_with_dup(nums):
    nums, res, path = sorted(nums), [], []
    def go(start):
        res.append(path[:])
        for j in range(start, len(nums)):
            if j > start and nums[j] == nums[j - 1]:
                continue                          # same value at the same level: identical subtree
            path.append(nums[j]); go(j + 1); path.pop()
    go(0)
    return res

def permutations_unique(nums, rule="prev_unused"):
    nums, res, path, used = sorted(nums), [], [], [False] * len(nums)
    nodes = 0
    def go():
        nonlocal nodes
        nodes += 1
        if len(path) == len(nums):
            res.append(path[:]); return
        for j in range(len(nums)):
            if used[j]:
                continue
            if j > 0 and nums[j] == nums[j - 1] and (not used[j - 1] if rule == "prev_unused" else used[j - 1]):
                continue
            used[j] = True; path.append(nums[j]); go(); path.pop(); used[j] = False
    go()
    return res, nodes

def combination_sum(cands, target):
    cands, res, path = sorted(cands), [], []
    def go(start, remaining):
        if remaining == 0:
            res.append(path[:]); return
        for j in range(start, len(cands)):
            if cands[j] > remaining:
                break                             # sorted: later candidates are larger
            path.append(cands[j]); go(j, remaining - cands[j]); path.pop()
    go(0, target)
    return res

def combination_sum2(cands, target):
    cands, res, path = sorted(cands), [], []
    def go(start, remaining):
        if remaining == 0:
            res.append(path[:]); return
        for j in range(start, len(cands)):
            if j > start and cands[j] == cands[j - 1]:
                continue
            if cands[j] > remaining:
                break
            path.append(cands[j]); go(j + 1, remaining - cands[j]); path.pop()
    go(0, target)
    return res

for _ in range(300):
    nums = [rng.randint(1, 4) for _ in range(rng.randint(0, 7))]
    distinct = list(dict.fromkeys(nums))
    assert sorted(map(tuple, subsets(distinct))) == sorted(c for r in range(len(distinct) + 1) for c in itertools.combinations(distinct, r))
    expected = {tuple(sorted(c)) for r in range(len(nums) + 1) for c in itertools.combinations(nums, r)}
    got = [tuple(s) for s in subsets_with_dup(nums)]
    assert len(got) == len(set(got)) and set(got) == expected
    perms_a, _ = permutations_unique(nums[:6]); perms_b, _ = permutations_unique(nums[:6], "prev_used")
    assert sorted(map(tuple, perms_a)) == sorted(map(tuple, perms_b)) == sorted(set(itertools.permutations(nums[:6])))
    cands = list({rng.randint(2, 7) for _ in range(rng.randint(1, 4))}); t = rng.randint(1, 15)
    brute = {tuple(sorted(c)) for r in range(1, t // min(cands) + 1) for c in itertools.combinations_with_replacement(cands, r) if sum(c) == t}
    assert sorted(map(tuple, combination_sum(cands, t))) == sorted(brute)
    c2 = [rng.randint(1, 5) for _ in range(rng.randint(1, 7))]; t2 = rng.randint(1, 10)
    brute2 = {tuple(sorted(c)) for r in range(1, len(c2) + 1) for c in itertools.combinations(c2, r) if sum(c) == t2}
    got2 = [tuple(x) for x in combination_sum2(c2, t2)]
    assert len(got2) == len(set(got2)) and set(got2) == brute2

_, n_prev_unused = permutations_unique([1, 1, 1, 2, 2, 3, 3])
_, n_prev_used = permutations_unique([1, 1, 1, 2, 2, 3, 3], "prev_used")
print(f"permutations of [1,1,1,2,2,3,3]: nodes visited with 'skip if previous unused' {n_prev_unused}, "
      f"with 'skip if previous used' {n_prev_used}")

def generate_parentheses(n):
    res = []
    def go(s, opened, closed):
        if len(s) == 2 * n:
            res.append(s); return
        if opened < n: go(s + "(", opened + 1, closed)
        if closed < opened: go(s + ")", opened, closed + 1)
    go("", 0, 0)
    return res
import math
for n in range(0, 9):
    gp = generate_parentheses(n)
    assert len(gp) == math.comb(2 * n, n) // (n + 1) and len(set(gp)) == len(gp)

def palindrome_partitions(s):
    n = len(s); pal = [[False] * n for _ in range(n)]
    for i in range(n - 1, -1, -1):
        for j in range(i, n):
            pal[i][j] = s[i] == s[j] and (j - i < 2 or pal[i + 1][j - 1])
    res, path = [], []
    def go(start):
        if start == n:
            res.append(path[:]); return
        for j in range(start, n):
            if pal[start][j]:
                path.append(s[start:j + 1]); go(j + 1); path.pop()
    go(0)
    return res
for _ in range(200):
    s = "".join(rng.choice("ab") for _ in range(rng.randint(1, 8)))
    brute = []
    for cuts in range(1 << (len(s) - 1)):
        pieces, last = [], 0
        for i in range(1, len(s)):
            if cuts >> (i - 1) & 1:
                pieces.append(s[last:i]); last = i
        pieces.append(s[last:])
        if all(p == p[::-1] for p in pieces):
            brute.append(pieces)
    assert sorted(palindrome_partitions(s)) == sorted(brute)

def word_search(board, word):
    if not word:
        return True
    if not board or not board[0]:
        return False
    rows, cols = len(board), len(board[0])
    if len(word) > rows * cols:
        return False
    used = set()

    def visit(row, col, position):
        if not (0 <= row < rows and 0 <= col < cols):
            return False
        square = (row, col)
        if square in used or board[row][col] != word[position]:
            return False
        if position == len(word) - 1:
            return True
        used.add(square)
        try:
            return any(visit(row + dr, col + dc, position + 1)
                       for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)))
        finally:
            used.remove(square)

    return any(visit(row, col, 0) for row in range(rows) for col in range(cols))

board = [list("ABCE"), list("SFCS"), list("ADEE")]
original = [row.copy() for row in board]
for word, expected in [("ABCCED", True), ("SEE", True), ("ABCB", False)]:
    assert word_search(board, word) == expected
    assert board == original

assert word_search([list("ABA")], "ABA")
assert not word_search([list("ABA")], "ABAB")
assert not word_search([list("#A"), list("BC")], "#A#")
assert word_search([list("#A")], "#A")
assert word_search([], "")
assert not word_search([], "A")

def n_queens(n):
    count, cols, d1, d2 = 0, set(), set(), set()
    def go(r):
        nonlocal count
        if r == n:
            count += 1; return
        for c in range(n):
            if c in cols or r - c in d1 or r + c in d2:
                continue
            cols.add(c); d1.add(r - c); d2.add(r + c)
            go(r + 1)
            cols.remove(c); d1.remove(r - c); d2.remove(r + c)
    go(0)
    return count
def n_queens_bits(n):
    full = (1 << n) - 1
    def go(cols, d1, d2):
        if cols == full:
            return 1
        total, avail = 0, full & ~(cols | d1 | d2)
        while avail:
            bit = avail & -avail; avail ^= bit
            total += go(cols | bit, ((d1 | bit) << 1) & full, (d2 | bit) >> 1)
        return total
    return go(0, 0, 0)
known = [1, 1, 0, 0, 2, 10, 4, 40, 92, 352]
assert [n_queens(n) for n in range(10)] == known == [n_queens_bits(n) if n else 1 for n in range(10)]

def solve_sudoku(board):
    rows = [set() for _ in range(9)]; cols = [set() for _ in range(9)]; boxes = [set() for _ in range(9)]
    empty = []
    for r in range(9):
        for c in range(9):
            v = board[r][c]
            if v == 0:
                empty.append((r, c))
            else:
                rows[r].add(v); cols[c].add(v); boxes[r // 3 * 3 + c // 3].add(v)
    def candidates(r, c):
        return set(range(1, 10)) - rows[r] - cols[c] - boxes[r // 3 * 3 + c // 3]
    def go():
        if not empty:
            return True
        i = min(range(len(empty)), key=lambda k: len(candidates(*empty[k])))   # fewest candidates first
        r, c = empty.pop(i)
        for v in candidates(r, c):
            board[r][c] = v; rows[r].add(v); cols[c].add(v); boxes[r // 3 * 3 + c // 3].add(v)
            if go():
                return True
            board[r][c] = 0; rows[r].remove(v); cols[c].remove(v); boxes[r // 3 * 3 + c // 3].remove(v)
        empty.insert(i, (r, c))
        return False
    return go()
puzzle = [[5,3,0,0,7,0,0,0,0],[6,0,0,1,9,5,0,0,0],[0,9,8,0,0,0,0,6,0],[8,0,0,0,6,0,0,0,3],[4,0,0,8,0,3,0,0,1],
          [7,0,0,0,2,0,0,0,6],[0,6,0,0,0,0,2,8,0],[0,0,0,4,1,9,0,0,5],[0,0,0,0,8,0,0,7,9]]
assert solve_sudoku(puzzle)
assert all(sorted(row) == list(range(1, 10)) for row in puzzle)
assert all(sorted(puzzle[r][c] for r in range(9)) == list(range(1, 10)) for c in range(9))
assert all(sorted(puzzle[br + i][bc + j] for i in range(3) for j in range(3)) == list(range(1, 10)) for br in (0, 3, 6) for bc in (0, 3, 6))

def restore_ip(s):
    res = []
    def go(start, parts):
        if len(parts) == 4:
            if start == len(s):
                res.append(".".join(parts))
            return
        remaining = len(s) - start; need = 4 - len(parts)
        if remaining < need or remaining > 3 * need:
            return                                            # bound pruning
        for L in (1, 2, 3):
            seg = s[start:start + L]
            if len(seg) == L and (seg == "0" or (seg[0] != "0" and int(seg) <= 255)):
                go(start + L, parts + [seg])
    go(0, [])
    return res
assert sorted(restore_ip("25525511135")) == ["255.255.11.135", "255.255.111.35"]
assert restore_ip("0000") == ["0.0.0.0"] and sorted(restore_ip("101023")) == sorted(["1.0.10.23", "1.0.102.3", "10.1.0.23", "10.10.2.3", "101.0.2.3"])

def can_partition_k(nums, k, prune=True):
    total = sum(nums)
    if total % k:
        return False, 0
    target = total // k; nums = sorted(nums, reverse=True)
    if nums and nums[0] > target:
        return False, 0
    buckets, nodes = [0] * k, 0
    def go(i):
        nonlocal nodes
        nodes += 1
        if i == len(nums):
            return True
        tried = set()
        for b in range(k):
            if buckets[b] + nums[i] > target:
                continue
            if prune and buckets[b] in tried:
                continue                                      # symmetric bucket
            tried.add(buckets[b])
            buckets[b] += nums[i]
            if go(i + 1):
                return True
            buckets[b] -= nums[i]
            if prune and buckets[b] == 0:
                break                                         # failed in an empty bucket: all empty ones fail
        return False
    return go(0), nodes
def brute_partition_k(nums, k):
    total = sum(nums)
    if total % k:
        return False
    return any(all(sum(x for x, g in zip(nums, assign) if g == b) == total // k for b in range(k))
               for assign in itertools.product(range(k), repeat=len(nums)))
for _ in range(200):
    nums = [rng.randint(1, 6) for _ in range(rng.randint(1, 7))]; k = rng.randint(1, 3)
    assert can_partition_k(nums, k)[0] == brute_partition_k(nums, k)
hard = [7, 5, 11, 11, 7, 12, 11, 7, 11, 7, 4, 8, 11, 12]          # sum divisible by 4, but no partition exists
print("partition into 4 with pruning:", can_partition_k(hard, 4, True), " without:", can_partition_k(hard, 4, False))

def add_operators(num, target):
    res = []
    def go(i, expr, value, last):
        if i == len(num):
            if value == target:
                res.append(expr)
            return
        for j in range(i + 1, len(num) + 1):
            s = num[i:j]
            if len(s) > 1 and s[0] == "0":
                break
            x = int(s)
            if i == 0:
                go(j, s, x, x)
            else:
                go(j, expr + "+" + s, value + x, x)
                go(j, expr + "-" + s, value - x, -x)
                go(j, expr + "*" + s, value - last + last * x, last * x)
    go(0, "", 0, 0)
    return res
for num, t in [("123", 6), ("232", 8), ("105", 5), ("00", 0), ("3456237490", 9191)]:
    got = add_operators(num, t)
    assert all(eval(e) == t for e in got)
    assert len(got) == sum(1 for ops in itertools.product(["", "+", "-", "*"], repeat=len(num) - 1)
                           if (lambda e: all(not (len(p) > 1 and p[0] == "0") for p in e.replace("+", " ").replace("-", " ").replace("*", " ").split()) and eval(e) == t)
                           ("".join(d + o for d, o in zip(num, list(ops) + [""]))))

# Meet in the middle: closest subset sum to a target.
def closest_subset_sum(nums, target):
    half = len(nums) // 2
    def sums(arr):
        out = [0]
        for x in arr:
            out += [s + x for s in out]
        return out
    left, right = sums(nums[:half]), sorted(sums(nums[half:]))
    best = abs(target)
    for s in left:
        i = bisect.bisect_left(right, target - s)
        for j in (i - 1, i):
            if 0 <= j < len(right):
                best = min(best, abs(target - s - right[j]))
    return best
for _ in range(200):
    nums = [rng.randint(-20, 20) for _ in range(rng.randint(1, 12))]; t = rng.randint(-50, 50)
    brute = min(abs(t - sum(c)) for r in range(len(nums) + 1) for c in itertools.combinations(nums, r))
    assert closest_subset_sum(nums, t) == brute
print("backtracking, constraint search, pruning and meet-in-the-middle checks pass")
```

In the recorded run every search agrees with its independent reference: subsets, subsets with duplicates (each distinct subset exactly once), both duplicate-skipping rules for permutations, combination sums I and II, Catalan counts for generated parentheses, palindrome partitions against enumeration of all cut sets, word search with the board restored afterwards, the known $N$-queens counts for $n\le9$ by both the set and the bitmask versions, a valid Sudoku solution, the IP-address examples, partition into $k$ equal subsets against exhaustive assignment, expression add operators against exhaustive operator insertion (with the leading-zero rule), and meet in the middle against brute-force subset sums. The node counts printed by the run quantify two pruning choices: the "skip if the previous equal element is unused" rule visited 650 nodes for the permutations of `[1,1,1,2,2,3,3]` against 2,083 for the alternative rule, because it cuts duplicate branches at the first level where they appear; and on an infeasible instance of 14 numbers whose sum is divisible by 4 (so the whole tree must be explored to prove that no partition exists), the two symmetry prunings in the $k$-partition search reduced the visited nodes from 550,245 to 4,010, a factor of about 137. On feasible instances the effect can be nil, because the first branch tried may already succeed, which is why pruning is evaluated on hard and infeasible inputs.

## Interview questions with model answers

**"Why must you append a copy of the path to the results?"** The path list is mutated by later appends and pops; appending it directly stores a reference to the one list, which ends empty.

**"How do you avoid duplicate subsets when the input has duplicates?"** Sort, and at each recursion level skip an element equal to the previous one at the same level (`j > start and nums[j] == nums[j-1]`); choosing either copy first produces identical subtrees.

**"What is the complexity of generating all permutations?"** $n!$ leaves, $O(n)$ to copy each, and about $e\cdot n!$ nodes in total: $O(n\cdot n!)$, optimal for listing them.

**"How would you speed up a Sudoku solver?"** Track candidates per row, column and box (bitmasks), choose the cell with the fewest candidates first, propagate forced moves, or reduce to exact cover with dancing links.

**"When does backtracking become dynamic programming?"** When distinct paths reach the same state and the future depends only on that state; memoizing results per state removes the repeated subtrees.

## Hard interview questions with worked answers

**Q1. "Count the number of valid $N$-queens placements for $n=14$ in under a second in Python."** The set-based version is too slow; the bitmask version with the symmetry of reflecting the first row (count placements with the first queen in the left half, double, and add the middle column separately for odd $n$) is fast enough in a compiled language and borderline in Python; precomputed lowest-bit extraction (`avail & -avail`) and integer shifts keep each node to a few operations. The answer for $n=14$ is 365,596.

**Q2. "Given a list of words and a grid, find all words in the grid."** One DFS per word costs $O(W\cdot mn\cdot3^L)$. Build a trie of the words and run one DFS from each cell, following trie edges; prune when the current cell's letter is not a child of the current trie node, and remove found words from the trie (or mark leaves) so the search does not repeat them; delete trie nodes that become empty to prune further (Chapter 122).

**Q3. "Partition $n=40$ integers into two subsets minimizing the difference of their sums, values up to $10^{12}$."** Dynamic programming over sums is impossible with such values; $2^{40}$ enumeration is too slow. Meet in the middle: enumerate subset sums of each half ($2^{20}$ each, about $10^6$), sort one side, and for each sum of the other half binary-search the value closest to $\text{total}/2-s$: $O(2^{20}\cdot20)$.

## Exercises

**Exercise 118.1.** Generate all subsets of size exactly $k$ of $1..n$ with the bound pruning described in the text, and count the nodes visited with and without it for $n=20$, $k=3$.

*Solution.*

```python
def combine(n, k, prune):
    res, path, nodes = [], [], 0
    def go(start):
        nonlocal nodes
        nodes += 1
        if len(path) == k:
            res.append(path[:]); return
        hi = n - (k - len(path)) + 1 if prune else n
        for j in range(start, hi + 1):
            path.append(j); go(j + 1); path.pop()
    go(1)
    return res, nodes
(r1, n1), (r2, n2) = combine(20, 3, True), combine(20, 3, False)
assert sorted(map(tuple, r1)) == sorted(map(tuple, r2)) == list(itertools.combinations(range(1, 21), 3))
assert n1 < n2
```

Without pruning, branches that cannot reach size $k$ (starting too late) are explored to their end; the bound removes them, and the node counts confirm it.

**Exercise 118.2.** Explain why word break II needs memoization while generating parentheses does not.

*Solution.* In word break, different split points lead to the same suffix, whose completions are recomputed on each path; if the suffix has no completion, this repeated failure is exponential. In generate parentheses, every node of the search tree corresponds to a distinct prefix, so no state is reached twice; every leaf is a distinct output.

**Exercise 118.3.** Design a backtracking search for the minimum number of colours needed to colour a graph's vertices so that adjacent vertices differ, and name two prunings.

*Solution.* Try $c=1,2,\dots$; for each $c$, assign colours vertex by vertex (highest degree first), each vertex taking a colour not used by its coloured neighbours. Prunings: symmetry breaking (a vertex may use at most one colour beyond the largest colour used so far, since unused colours are interchangeable); and choosing the vertex with the most distinct colours among its neighbours next (DSATUR ordering). Lower bound: the size of any clique found.

**Exercise 118.4.** Return all distinct permutations of a list that may contain duplicates, without generating duplicates and filtering them.

*Solution.* Sort the list; at each depth, try each unused element, skipping an element equal to the previous one when the previous one is unused at this depth (its copy was already tried in this position). This choose-the-first-unused-copy rule makes equal elements appear in a fixed relative order, so each distinct permutation is produced exactly once. $`O(n\cdot\#\text{permutations})`$.

```python
import random, itertools

def perm_unique(a):
    a = sorted(a); used = [False] * len(a); out, cur = [], []
    def go():
        if len(cur) == len(a): out.append(cur[:]); return
        for i in range(len(a)):
            if used[i] or (i and a[i] == a[i - 1] and not used[i - 1]): continue
            used[i] = True; cur.append(a[i]); go(); cur.pop(); used[i] = False
    go(); return out

r = random.Random(1184)
for _ in range(200):
    a = [r.randint(0, 2) for _ in range(r.randint(0, 6))]; got = perm_unique(a)
    assert len(got) == len(set(map(tuple, got))) and set(map(tuple, got)) == set(itertools.permutations(a))
```

**Exercise 118.5.** Combination sum II: find all unique combinations of candidates (each used at most once, candidates may repeat) that sum to a target.

*Solution.* Sort; recurse with a start index; at each level, skip a candidate equal to the previous one at the same level (`i > start and c[i] == c[i-1]`), and stop the loop when a candidate exceeds the remaining target (sorted order makes later ones larger). Each combination is generated once, in non-decreasing order.

```python
def combo_sum2(c, target):
    c = sorted(c); out = []
    def go(start, rem, cur):
        if rem == 0: out.append(cur[:]); return
        for i in range(start, len(c)):
            if i > start and c[i] == c[i - 1]: continue
            if c[i] > rem: break
            cur.append(c[i]); go(i + 1, rem - c[i], cur); cur.pop()
    go(0, target, []); return out
for _ in range(200):
    c = [r.randint(1, 6) for _ in range(r.randint(0, 8))]; T = r.randint(1, 12)
    want = {tuple(sorted(comb)) for k in range(len(c) + 1) for comb in itertools.combinations(c, k) if sum(comb) == T}
    got = combo_sum2(c, T)
    assert len(got) == len(want) and {tuple(g) for g in got} == want
```

**Exercise 118.6.** Partition an array into $k$ subsets with equal sums ($n\le16$). Give a backtracking solution with pruning and a bitmask DP, and compare.

*Solution.* The target is $S/k$ (impossible if $S$ is not divisible by $k$ or some element exceeds $S/k$). Backtracking assigns elements in decreasing order to buckets, skipping a bucket whose current sum equals that of a bucket already tried (symmetry) and stopping when an element does not fit; it is fast in practice. The bitmask DP stores, for each set of used elements, the fill level of the current bucket (`dp[mask] = sum(mask) % target` if reachable), in $O(n2^n)$ guaranteed. The DP's guarantee matters when an adversary can make backtracking explore many symmetric states.

```python
def can_partition_k(a, k):
    S = sum(a)
    if S % k or max(a) > S // k: return False
    T = S // k; a = sorted(a, reverse=True); buckets = [0] * k
    def go(i):
        if i == len(a): return True
        tried = set()
        for b in range(k):
            if buckets[b] + a[i] <= T and buckets[b] not in tried:
                tried.add(buckets[b]); buckets[b] += a[i]
                if go(i + 1): return True
                buckets[b] -= a[i]
        return False
    return go(0)
def can_partition_k_dp(a, k):
    S = sum(a)
    if S % k: return False
    T = S // k; n = len(a); dp = [-1] * (1 << n); dp[0] = 0
    for mask in range(1 << n):
        if dp[mask] < 0: continue
        for i in range(n):
            if not mask >> i & 1 and dp[mask] + a[i] <= T:
                dp[mask | 1 << i] = (dp[mask] + a[i]) % T
    return dp[-1] == 0
for _ in range(300):
    a = [r.randint(1, 6) for _ in range(r.randint(1, 9))]; k = r.randint(1, 4)
    def brute():
        for labels in itertools.product(range(k), repeat=len(a)):
            sums = [0] * k
            for x, l in zip(a, labels): sums[l] += x
            if len(set(sums)) == 1: return True
        return False
    want = brute() if len(a) <= 7 else can_partition_k_dp(a, k)
    assert can_partition_k(a, k) == can_partition_k_dp(a, k) == want
```

**Exercise 118.7.** Count the ways to place $n$ non-attacking queens for $n=1..10$ and explain why the column, "down"-diagonal and "up"-diagonal sets make each test $O(1)$.

*Solution.* Queens attack along columns and along the two diagonals, characterized by $r-c$ (constant on a down-diagonal) and $r+c$ (constant on an up-diagonal). Placing one queen per row and recording the occupied column, $r-c$ and $r+c$ values in sets makes "is this square attacked?" three set lookups. The counts are 1, 0, 0, 2, 10, 4, 40, 92, 352, 724 (Chapter 123 has the bitmask version).

```python
def n_queens_count(n):
    cols, d1, d2 = set(), set(), set()
    def go(row):
        if row == n: return 1
        total = 0
        for c in range(n):
            if c in cols or row - c in d1 or row + c in d2: continue
            cols.add(c); d1.add(row - c); d2.add(row + c); total += go(row + 1)
            cols.remove(c); d1.remove(row - c); d2.remove(row + c)
        return total
    return go(0)
assert [n_queens_count(n) for n in range(1, 11)] == [1, 0, 0, 2, 10, 4, 40, 92, 352, 724]
```

**Exercise 118.8.** Solve a Sudoku by backtracking and describe two pruning rules that reduce the search by orders of magnitude.

*Solution.* Keep, for each row, column and box, the set of digits used. Choose the empty cell with the fewest candidates (the **most constrained variable** heuristic) rather than the next cell in reading order, and fill forced cells (a single candidate) before branching. Both reduce branching: the first makes failures appear early, the second removes choices that have only one option. On the classic puzzle used in the laboratory, the most-constrained-first rule needed 52 recursive calls and reading order 4,209, about eighty times as many.

```python
def solve_sudoku(board, mrv=True):
    rows = [set() for _ in range(9)]; cols = [set() for _ in range(9)]; boxes = [set() for _ in range(9)]; empty = []
    for i in range(9):
        for j in range(9):
            v = board[i][j]
            if v: rows[i].add(v); cols[j].add(v); boxes[i // 3 * 3 + j // 3].add(v)
            else: empty.append((i, j))
    calls = 0
    def cands(i, j): return [d for d in range(1, 10) if d not in rows[i] and d not in cols[j] and d not in boxes[i // 3 * 3 + j // 3]]
    def go():
        nonlocal calls
        calls += 1
        todo = [(i, j) for i, j in empty if not board[i][j]]
        if not todo: return True
        i, j = min(todo, key=lambda c: len(cands(*c))) if mrv else todo[0]
        for d in cands(i, j):
            board[i][j] = d; rows[i].add(d); cols[j].add(d); boxes[i // 3 * 3 + j // 3].add(d)
            if go(): return True
            board[i][j] = 0; rows[i].remove(d); cols[j].remove(d); boxes[i // 3 * 3 + j // 3].remove(d)
        return False
    ok = go(); return ok, calls
puzzle = ["53..7....", "6..195...", ".98....6.", "8...6...3", "4..8.3..1", "7...2...6", ".6....28.", "...419..5", "....8..79"]
b1 = [[int(c) if c != "." else 0 for c in row] for row in puzzle]; b2 = [row[:] for row in b1]
ok1, calls_mrv = solve_sudoku(b1, True); ok2, calls_plain = solve_sudoku(b2, False)
assert ok1 and ok2 and b1 == b2
assert all(sorted(row) == list(range(1, 10)) for row in b1) and all(sorted(col) == list(range(1, 10)) for col in zip(*b1))
print("sudoku recursive calls: most-constrained-first", calls_mrv, "reading order", calls_plain)
```

## Reference problem bank: backtracking and tries

The following worked problems retain the earlier ML reference's algorithm examples in their DSA subject chapter. Use them as additional implementation and proof practice after the main treatment. Their complete executable block uses its own seeded checks.

#### Backtracking

Backtracking builds candidate solutions incrementally and abandons a partial candidate as soon as it cannot be completed. It is depth-first search over an implicit tree whose nodes are partial solutions, and its efficiency comes entirely from pruning: brute force enumerates every leaf, backtracking cuts subtrees that violate a constraint or cannot beat the best solution found. The template is: if the partial solution is complete, record it; otherwise, for each choice consistent with the constraints, apply it, recurse, and undo it. The undo must exactly reverse the apply; most backtracking bugs are an undo that misses some state (a flag, a count, a board cell) or code that records a reference to the mutable path instead of a copy.

**Subsets, permutations, and combinations.** Subsets decide, for each element, exclude or include ($2^n$ leaves). Permutations choose any unused element next, tracked by a `used` array ($n!$ leaves). Combinations choose elements in increasing index order, starting after the last chosen, so each set is produced once ($\binom nk$ leaves). The difference between `used` and `start` is the difference between ordered and unordered output. Pruning combinations stops when too few elements remain to reach size $k$. With duplicate values, sort the input and skip a value equal to its predecessor at the same depth: for permutations, skip $a_i$ if $a_{i-1}=a_i$ and $a_{i-1}$ is unused (so equal values are always used in order); for combination sums without reuse, skip $a_i$ if $i>\text{start}$ and $a_i=a_{i-1}$, because choosing either copy at this depth leads to identical subtrees.

**Combination sum.** With positive candidates and unlimited reuse, recurse with the same start index (reuse allowed) and break out of the loop when the candidate exceeds the remaining target; sorting makes the break valid, and positivity guarantees termination and correctness of the break. With zero or negative candidates, the remaining target no longer bounds the search, and the problem may have infinitely many solutions.

**Generating parentheses.** Add `(` while fewer than $n$ are open and `)` while fewer are closed than opened. Every prefix generated is valid, so no leaf is wasted; the number of results is the Catalan number $\frac1{n+1}\binom{2n}n$, which the test checks for $n\le9$.

**Palindrome partitioning.** Choose the next piece $s[i..j]$ if it is a palindrome and recurse from $j+1$. Precomputing the table $pal[i][j]=(s_i=s_j)\wedge pal[i+1][j-1]$ in $O(n^2)$ makes each check $O(1)$.

**Word search.** Search from each cell, marking the cell as used on the current path and restoring it afterwards; without the restore, a cell used by one failed path is unavailable to others, and some words are missed. Pruning by character frequency (the board must contain enough of each letter) and starting from the rarer end of the word help on adversarial inputs.

**N-Queens with bitmasks.** Place one queen per row. Three bitmasks record attacked columns and the two diagonal directions; the free positions in the current row are $\lnot(\text{cols}\lor d_1\lor d_2)$ restricted to $n$ bits, the lowest free position is `free & -free`, and moving to the next row shifts the diagonal masks by one in opposite directions. The test reproduces the known solution counts 1, 0, 0, 2, 10, 4, 40, 92, 352, 724 for $n=1,\dots,10$.

**Sudoku.** Keep bitmasks of the digits used in each row, column, and box, so the candidates of a cell are the complement of their union. Choosing the *most constrained* cell (the one with fewest candidates) first is crucial: it detects dead ends early and keeps the branching factor small. The first draft of the solver in this chapter selected the cell with the *fewest* used digits, the least constrained one, and did not finish a standard puzzle in ten minutes; choosing the most constrained cell solved it in milliseconds. Constraint propagation (filling forced cells repeatedly) reduces the search further.

**Partition into $k$ equal subsets and colouring.** Assign elements to buckets, largest first, so that infeasible branches overflow early; two buckets with the same current sum are interchangeable, so trying only one of them removes symmetric branches, a large saving. Graph colouring assigns colours vertex by vertex, checking neighbours. Both are NP-hard, and the pruning and symmetry breaking determine what is practical.

**Branch and bound.** For optimization, keep the best complete solution and prune any partial solution whose optimistic bound cannot beat it. The bound must be optimistic (never worse than the best completion), or optimal solutions are pruned; a fractional-knapsack relaxation is the standard bound for 0/1 knapsack.

**Memoization inside backtracking.** If the future depends only on a small part of the history, memoize on that part and the search becomes dynamic programming: word break depends only on the current index, so `ok(i)` is computed once per index, in $O(n^2)$ substring checks, instead of exponentially often. If the future depends on the whole path (which cells are used in word search), memoization is not available.

**Complexity.** Backtracking is analysed by counting nodes in the search tree times the work per node: $O(n2^n)$ for subsets (copying each), $O(n\cdot n!)$ for permutations, $O(4^n/\sqrt n)$ for parentheses. When the output itself is exponential, no algorithm can do better than its size; backtracking is the right method when every solution must be listed or when the problem is NP-hard and pruning makes typical instances fast.

#### Tries

A trie stores strings as paths from a root, one character per edge; a node marks where a word ends and can carry counts. Insertion and lookup of a word of length $L$ cost $O(L)$, independent of the number of stored words, and every prefix query costs $O(|p|)$. A hash set gives $O(L)$ word lookup too (hashing reads the whole string), but cannot answer prefix queries without scanning. Children are stored in a dictionary (flexible) or a fixed array of 26 entries (faster, more memory). Each node in the code keeps the number of words passing through it, which answers "how many words start with $p$" and makes deletion straightforward: decrement counts along the path and remove the first node whose count drops to zero, since no other word uses the rest of that path. Enumerating children in sorted order lists words lexicographically. The first version of the trie in this chapter used the key `"$"` as the end marker and enumerated children by keys of length one, which made the marker look like a child; marker keys must not collide with alphabet symbols.

**Applications.** *Replace words* with their shortest root: walk the trie along each word and stop at the first word end. *Word search II*, finding all dictionary words on a board: one DFS from every cell, guided by a trie of all words, abandons a path as soon as its prefix is not in the trie, instead of searching for each word separately; storing the full word at its terminal node avoids rebuilding it, and deleting exhausted branches prunes later searches. *Autocomplete* combines a trie with per-node top-$`k`$ lists. A bitwise trie over the binary digits of integers finds the maximum XOR pair in $O(n\cdot\text{bits})$ (Chapter 124). The Aho–Corasick automaton adds failure links to a trie so that all occurrences of many patterns are found in one pass over a text.

```python
import random, itertools, math
from functools import lru_cache
R = random.Random(5)
def check(name, fn, ref, gen, trials=200):
    for _ in range(trials):
        args = gen(); got, want = fn(*args), ref(*args)
        assert got == want, (name, args, got, want)
    print(f"{name:34s} ok ({trials} random cases against brute force)")
ri = lambda n, lo, hi: [R.randint(lo, hi) for _ in range(n)]

def subsets(a):
    out, cur = [], []
    def go(i):
        if i == len(a): out.append(cur[:]); return
        go(i + 1); cur.append(a[i]); go(i + 1); cur.pop()          # exclude, then include and undo
    go(0); return sorted(out)
def permutations(a):                                  # 'used' flags: any unused element may come next
    out, cur, used = [], [], [False] * len(a)
    def go():
        if len(cur) == len(a): out.append(tuple(cur)); return
        for i in range(len(a)):
            if used[i] or (i and a[i] == a[i - 1] and not used[i - 1]): continue   # skip duplicate branches (a sorted)
            used[i] = True; cur.append(a[i]); go(); cur.pop(); used[i] = False
    a = sorted(a); go(); return out
def combinations(n, k):                               # 'start' index: elements in increasing order, each set once
    out, cur = [], []
    def go(start):
        if len(cur) == k: out.append(tuple(cur)); return
        for x in range(start, n - (k - len(cur)) + 1):                 # prune: enough elements must remain
            cur.append(x); go(x + 1); cur.pop()
    go(0); return out
def combination_sum(cands, target):                   # positive candidates, unlimited reuse
    out, cur = [], []
    def go(start, rem):
        if rem == 0: out.append(tuple(cur)); return
        for i in range(start, len(cands)):
            if cands[i] > rem: break                  # sorted and positive: later candidates are larger
            cur.append(cands[i]); go(i, rem - cands[i]); cur.pop()   # i, not i + 1: reuse allowed
    cands = sorted(set(cands)); go(0, target); return out
def combination_sum_ref(cands, target):
    cands = sorted(set(cands)); out = set()
    def go(i, rem, cur):
        if rem == 0: out.add(tuple(cur)); return
        if i == len(cands) or rem < 0: return
        go(i, rem - cands[i], cur + [cands[i]]); go(i + 1, rem, cur)
    go(0, target, []); return sorted(out)
def combination_sum2(cands, target):                  # each element once, duplicates in input, unique combinations
    out, cur = [], []
    def go(start, rem):
        if rem == 0: out.append(tuple(cur)); return
        for i in range(start, len(cands)):
            if i > start and cands[i] == cands[i - 1]: continue        # same value at the same depth: same subtree
            if cands[i] > rem: break
            cur.append(cands[i]); go(i + 1, rem - cands[i]); cur.pop()
    cands = sorted(cands); go(0, target); return out
def generate_parens(n):
    out = []
    def go(s, open_, close):
        if len(s) == 2 * n: out.append(s); return
        if open_ < n: go(s + "(", open_ + 1, close)
        if close < open_: go(s + ")", open_, close + 1)                # only valid prefixes are generated
    go("", 0, 0); return out
def palindrome_partitions(s):
    n = len(s); pal = [[False] * n for _ in range(n)]
    for i in reversed(range(n)):
        for j in range(i, n): pal[i][j] = s[i] == s[j] and (j - i < 2 or pal[i + 1][j - 1])
    out, cur = [], []
    def go(i):
        if i == n: out.append(tuple(cur)); return
        for j in range(i, n):
            if pal[i][j]: cur.append(s[i:j + 1]); go(j + 1); cur.pop()
    go(0); return sorted(out)
def palindrome_partitions_ref(s):
    out = []
    for k in range(len(s)):
        for c in itertools.combinations(range(1, len(s)), k):
            parts = [s[i:j] for i, j in zip((0,) + c, c + (len(s),))]
            if all(p == p[::-1] for p in parts): out.append(tuple(parts))
    return sorted(out)
# Compare the word_search implementation from the earlier laboratory with an exhaustive oracle.
def word_search_ref(board, word):
    m, n = len(board), len(board[0]); cells = [(i, j) for i in range(m) for j in range(n)]
    for p in itertools.permutations(cells, len(word)):
        if all(board[i][j] == c for (i, j), c in zip(p, word)) and all(abs(p[t][0] - p[t + 1][0]) + abs(p[t][1] - p[t + 1][1]) == 1 for t in range(len(p) - 1)): return True
    return False
def n_queens(n):                                      # bitmasks of attacked columns and diagonals
    full = (1 << n) - 1
    def go(cols, d1, d2):
        if cols == full: return 1
        cnt, free = 0, full & ~(cols | d1 | d2)
        while free:
            bit = free & -free; free ^= bit
            cnt += go(cols | bit, (d1 | bit) << 1 & full, (d2 | bit) >> 1)
        return cnt
    return go(0, 0, 0)
def sudoku(grid):                                     # constraint bitmasks + most-constrained cell first
    rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9; empty = []
    for i in range(9):
        for j in range(9):
            v = grid[i][j]
            if v: b = 1 << v; rows[i] |= b; cols[j] |= b; boxes[i // 3 * 3 + j // 3] |= b
            else: empty.append((i, j))
    def go():
        if not empty: return True
        k = max(range(len(empty)), key=lambda k: bin(rows[empty[k][0]] | cols[empty[k][1]] | boxes[empty[k][0] // 3 * 3 + empty[k][1] // 3]).count("1"))
        empty[k], empty[-1] = empty[-1], empty[k]; i, j = empty.pop(); bx = i // 3 * 3 + j // 3   # most used values = fewest candidates
        used = rows[i] | cols[j] | boxes[bx]
        for v in range(1, 10):
            if not used >> v & 1:
                b = 1 << v; rows[i] |= b; cols[j] |= b; boxes[bx] |= b; grid[i][j] = v
                if go(): return True
                rows[i] ^= b; cols[j] ^= b; boxes[bx] ^= b; grid[i][j] = 0
        empty.append((i, j)); return False
    return go()
def can_partition_k(a, k):                            # equal-sum buckets; sort descending, skip symmetric empty buckets
    s = sum(a)
    if s % k: return False
    t = s // k; a = sorted(a, reverse=True)
    if a and a[0] > t: return False
    buckets = [0] * k
    def go(i):
        if i == len(a): return True
        seen = set()
        for b in range(k):
            if buckets[b] + a[i] <= t and buckets[b] not in seen:     # equal bucket sums are interchangeable
                seen.add(buckets[b]); buckets[b] += a[i]
                if go(i + 1): return True
                buckets[b] -= a[i]
        return False
    return go(0)
def can_partition_k_ref(a, k):
    s = sum(a)
    if s % k: return False
    return any(all(sum(a[i] for i in range(len(a)) if lab[i] == b) == s // k for b in range(k)) for lab in itertools.product(range(k), repeat=len(a)))
def colorable(n, E, c):
    col = [-1] * n; g = [[] for _ in range(n)]
    for u, v in E: g[u].append(v); g[v].append(u)
    def go(u):
        if u == n: return True
        for x in range(c):
            if all(col[v] != x for v in g[u]):
                col[u] = x
                if go(u + 1): return True
                col[u] = -1
        return False
    return go(0)
def word_break(s, words):                             # backtracking + memo on the start index
    words = set(words)
    @lru_cache(None)
    def ok(i): return i == len(s) or any(s[i:j] in words and ok(j) for j in range(i + 1, len(s) + 1))
    return ok(0)

class Trie:
    def __init__(s): s.root = {}
    def insert(s, w):
        x = s.root
        for c in w: x = x.setdefault(c, {}); x["#count"] = x.get("#count", 0) + 1   # words passing through
        x["_end"] = x.get("_end", 0) + 1
    def _node(s, w):
        x = s.root
        for c in w:
            if c not in x: return None
            x = x[c]
        return x
    def search(s, w): x = s._node(w); return bool(x and x.get("_end"))
    def count_prefix(s, p): x = s._node(p); return 0 if x is None else x.get("#count", 0)   # words with prefix p (p non-empty)
    def delete(s, w):
        if not s.search(w): return False
        x = s.root
        for c in w:
            nxt = x[c]; nxt["#count"] -= 1
            if nxt["#count"] == 0: del x[c]; return True   # the rest of the path is used by no other word
            x = nxt
        x["_end"] -= 1; return True
    def words(s):                                     # lexicographic enumeration by DFS over sorted children
        out = []
        def go(x, pre):
            out.extend([pre] * x.get("_end", 0))
            for c in sorted(k for k in x if len(k) == 1): go(x[c], pre + c)
        go(s.root, ""); return out
def replace_words(roots, sentence):
    t = Trie()
    for r in roots: t.insert(r)
    out = []
    for w in sentence.split():
        x, rep = t.root, w
        for i, c in enumerate(w):
            if c not in x: break
            x = x[c]
            if x.get("_end"): rep = w[:i + 1]; break
        out.append(rep)
    return " ".join(out)
def word_search_ii(board, words):                     # one DFS over the board guided by a trie of all words
    root = {}
    for w in words:
        x = root
        for c in w: x = x.setdefault(c, {})
        x["$"] = w
    m, n, found = len(board), len(board[0]), set()
    def go(i, j, x):
        c = board[i][j]
        if c not in x: return
        nxt = x[c]
        if "$" in nxt: found.add(nxt["$"])
        board[i][j] = "#"
        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= a < m and 0 <= b < n and board[a][b] != "#": go(a, b, nxt)
        board[i][j] = c
        if not any(k != "$" for k in nxt) and "$" not in nxt: del x[c]   # prune exhausted branches
    for i in range(m):
        for j in range(n): go(i, j, root)
    return sorted(found)

check("subsets", subsets, lambda a: sorted(list(c) for k in range(len(a) + 1) for c in itertools.combinations(a, k)), lambda: (ri(R.randint(0, 6), 0, 9),))
check("permutations (with duplicates)", permutations, lambda a: sorted(set(itertools.permutations(sorted(a)))), lambda: (ri(R.randint(0, 6), 0, 2),))
check("combinations (pruned)", combinations, lambda n, k: list(itertools.combinations(range(n), k)), lambda: (lambda n: (n, R.randint(0, n)))(R.randint(0, 8)))
check("combination_sum (reuse)", combination_sum, combination_sum_ref, lambda: (ri(R.randint(1, 4), 1, 8), R.randint(1, 15)))
check("combination_sum2 (no reuse)", combination_sum2, lambda c, t: sorted(set(tuple(sorted(x)) for k in range(len(c) + 1) for x in itertools.combinations(c, k) if sum(x) == t)), lambda: (ri(R.randint(0, 8), 1, 5), R.randint(1, 10)))
check("generate_parens (Catalan count)", lambda n: len(generate_parens(n)), lambda n: math.comb(2 * n, n) // (n + 1), lambda: (R.randint(0, 9),), trials=10)
check("palindrome_partitions", palindrome_partitions, palindrome_partitions_ref, lambda: ("".join(R.choice("ab") for _ in range(R.randint(1, 8))),))
check("word_search", lambda b, w: word_search([r[:] for r in b], w), word_search_ref, lambda: ([[R.choice("ab") for _ in range(3)] for _ in range(3)], "".join(R.choice("ab") for _ in range(R.randint(1, 4)))))
print("N-queens solutions n = 1..10:", [n_queens(n) for n in range(1, 11)])
puzzle = [list(map(int, r)) for r in ["530070000", "600195000", "098000060", "800060003", "400803001", "700020006", "060000280", "000419005", "000080079"]]
ok = sudoku(puzzle)
valid = ok and all(sorted(r) == list(range(1, 10)) for r in puzzle) and all(sorted(c) == list(range(1, 10)) for c in zip(*puzzle)) and all(sorted(puzzle[i][j] for i in range(a, a + 3) for j in range(b, b + 3)) == list(range(1, 10)) for a in (0, 3, 6) for b in (0, 3, 6))
print(f"sudoku solved and valid: {valid}")
check("partition into k equal subsets", can_partition_k, can_partition_k_ref, lambda: (ri(R.randint(1, 7), 1, 6), R.randint(1, 3)))
check("graph colouring", colorable, lambda n, E, c: any(all(col[u] != col[v] for u, v in E) for col in itertools.product(range(c), repeat=n)), lambda: (lambda n: (n, [(u, v) for u in range(n) for v in range(u + 1, n) if R.random() < 0.5], R.randint(1, 3)))(R.randint(1, 6)))
check("word_break (memo)", word_break, lambda s, ws: any("".join(p) == s for k in range(len(s) + 1) for p in itertools.product(ws, repeat=k)), lambda: ("".join(R.choice("ab") for _ in range(R.randint(0, 7))), list({"".join(R.choice("ab") for _ in range(R.randint(1, 3))) for _ in range(3)})))
for _ in range(200):
    t, bag = Trie(), []
    for _ in range(30):
        w = "".join(R.choice("abc") for _ in range(R.randint(1, 4)))
        if R.random() < 0.6: t.insert(w); bag.append(w)
        elif w in bag: assert t.delete(w); bag.remove(w)
        else: assert not t.delete(w)
        p = "".join(R.choice("abc") for _ in range(R.randint(1, 3)))
        assert t.search(w) == (w in bag) and t.count_prefix(p) == sum(b.startswith(p) for b in bag)
    assert t.words() == sorted(bag)
print(f"{'trie insert/search/delete/prefix':34s} ok (200 random operation sequences)")
print(replace_words(["cat", "bat", "rat"], "the cattle was rattled by the battery"))
check("word_search_ii (trie pruning)", lambda b, ws: word_search_ii([r[:] for r in b], ws), lambda b, ws: sorted(w for w in set(ws) if word_search([r[:] for r in b], w)), lambda: ([[R.choice("abc") for _ in range(3)] for _ in range(3)], ["".join(R.choice("abc") for _ in range(R.randint(1, 5))) for _ in range(6)]))
```

The enumeration functions match `itertools` and brute-force enumeration; combination sums, palindrome partitions, word search, $k$-way partition, colouring, and word break match exhaustive search; the trie matches a list of words under 200 random sequences of insertions, deletions, and queries; word search II matches running single-word search for each word. The Sudoku solution is checked for validity in every row, column, and box.

## Fundamentals and follow-up

### Backtracking and state restoration

**Fundamentals.** How many bit strings have length three if each position can independently be zero or one?

**Follow-up.** Generate all size-two subsets of $\lbrace1,2,3,4\rbrace$ without duplicates. Explain how your recursive state ensures uniqueness.

### Worked solutions

**Fundamentals.** Each of three positions has two choices. Multiplying gives $2^3=8$ strings.

**Follow-up.** Store the chosen increasing prefix and the smallest allowed next element. After choosing $i$, recur with next element at least $i+1$ and undo the choice after returning. Each valid subset has a unique increasing order, so it appears on exactly one path. Prune when fewer remaining elements are available than slots to fill.

## Further reading

Donald Knuth, "Dancing links" (2000), and *The Art of Computer Programming*, volume 4B (2022), on backtracking, exact cover and Algorithm X. Stuart Russell and Peter Norvig, *Artificial Intelligence: A Modern Approach* (4th edition, 2020), chapter 6 (constraint satisfaction, MRV, forward checking) and chapter 3 (iterative deepening, IDA*). Richard Korf, "Depth-first iterative-deepening: an optimal admissible tree search" (Artificial Intelligence, 1985). Ellis Horowitz and Sartaj Sahni, "Computing partitions with applications to the knapsack problem" (Journal of the ACM, 1974), the origin of meet in the middle for subset sum. Jeff Erickson, *Algorithms* (2019), chapter 2 (backtracking).

**Primary course material (Appendix G).** [G01: Algorithms](source:G01); [G04: Competitive Programmer's Handbook](source:G04).
