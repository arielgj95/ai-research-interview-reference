# Union–find, minimum spanning trees, and advanced connectivity

As edges arrive in an undirected graph, groups of connected vertices merge. If the question is whether two vertices already belong to the same group, you can often answer without traversing the entire graph again. Union–find keeps one representative for each group and changes those representatives as groups merge.

The same idea helps when building a minimum-cost network. Think about which edges join separate groups, which would add a cycle, and what the answer should be when the full graph is disconnected.

## Union–find

The structure represents each set as a rooted tree whose root is the set's representative. Each element stores its parent; a root is its own parent. `find(x)` follows parents to the root; `union(a, b)` makes the root of one tree a child of the root of the other.

**The naive version** can build tall trees: unioning elements in a chain ($\text{union}(1,2)$, $\text{union}(2,3)$, ...) and always attaching the first root under the second can produce a path of length $n$, making `find` cost $O(n)$.

**Union by size (or rank).** Always attach the root of the smaller tree under the root of the larger. Then a tree of height $h$ has at least $2^h$ elements: by induction, the height of the merged tree increases only when two trees are attached and the smaller one's height increases by one; the smaller tree has at most half the merged size, so every time an element's depth increases, the size of its tree at least doubles, which can happen at most $\log_2 n$ times. Hence the height is at most $\log_2 n$, and `find` costs $O(\log n)$. Union by rank (an upper bound on the height) gives the same bound.

**Path compression.** During `find(x)`, make every node on the path from $x$ to the root point directly to the root. Subsequent finds on those nodes take one step. Variants: full compression (a second pass, or recursion), and **path halving** (make every node on the path point to its grandparent, in one pass), which has the same asymptotic guarantee and is simpler iteratively.

**Combined bound.** With both union by size (or rank) and path compression, any sequence of $m$ operations on $n$ elements costs $O(m\thinspace\alpha(n))$, where $\alpha$ is the inverse Ackermann function, which grows so slowly that $\alpha(n)\le4$ for every $n$ that could occur in practice (Tarjan, 1975). The operations are therefore effectively constant time amortized. The proof is beyond interview scope; the statement, and the simpler $O(\log n)$ bound for union by size alone, are what interviewers expect.

```python
# fragment
class DSU:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n
        self.components = n
    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]   # path halving
            x = self.parent[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False                                    # already connected
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.components -= 1
        return True
```

Returning whether a union merged two sets is useful: a `False` return on an edge means the edge closes a cycle. Maintaining the number of components and the size of each set costs nothing extra.

**When elements are not integers**, map them to indices with a dictionary, or use dictionaries for `parent` and `size` keyed by the elements themselves, creating entries on first sight.

**What union–find cannot do**: delete elements or split sets (the structure only merges), answer queries about directed reachability (it represents an equivalence relation, which is symmetric), or enumerate paths. Deletions can sometimes be handled offline by reversing time (process the operations backwards, so deletions become insertions) or by rollback (below).

## Applications

**Number of connected components / provinces**: union each edge; the answer is the remaining number of sets. Equivalent to a DFS count, but online.

**Redundant connection** (a tree plus one extra edge; find the edge to remove): the first edge whose endpoints are already connected closes the cycle.

**Graph valid tree**: $n-1$ edges and no union returning `False`.

**Number of islands II** (land cells are added one at a time; report the number of islands after each addition): each new land cell is a new set; union it with each adjacent land cell; the component count after each step is the answer. $O(k\thinspace\alpha(mn))$ for $k$ additions, where a BFS per addition would be quadratic.

**Accounts merge** (accounts with names and emails; accounts sharing an email belong to the same person): union all emails of each account with the account's first email; then group emails by root, sort, and attach the name. The elements are emails, mapped to indices.

**Satisfiability of equality equations** (`a==b`, `b!=c`, ...): union the variables of all equalities first, then check that no inequality joins two variables in the same set. Processing equalities before inequalities is the key; mixing them in input order gives wrong answers.

**Smallest string with swaps** (positions that can be swapped any number of times, given as pairs): positions connected through swap pairs can be permuted arbitrarily (any permutation is a product of transpositions along a connected graph), so within each component, sort the characters and assign them to the sorted positions.

**Longest consecutive sequence** can also be solved by unioning $v$ with $v+1$ when both are present and taking the largest set size.

**Kruskal's algorithm** (below) uses union–find to test whether an edge connects two different trees.

### Weighted union–find

Some problems attach a **relative value** to each element with respect to its set's root: the ratio of a variable to its root's value in "evaluate division" ($a/b=2$, $b/c=3$, query $a/c$), the parity of an element relative to its root (for 2-colouring incrementally: is the graph still bipartite after each edge?), or the offset of a position relative to its root. Store `weight[x]` = value of $x$ relative to `parent[x]`; `find` with path compression multiplies (or adds, or XORs) weights along the path so that afterwards `weight[x]` is relative to the root. `union(a, b, w)` meaning "$`a`$ relative to $b$ is $w$" attaches root $r_a$ under root $r_b$ with the weight that makes the relation hold: if $a=w_a\cdot r_a$, $b=w_b\cdot r_b$ and $a=w\cdot b$, then $r_a=\frac{w\thinspace w_b}{w_a}r_b$. A query between $x$ and $y$ in the same set is the ratio of their weights relative to the common root. Contradictory relations are detected when both are already in one set and the stored ratio disagrees.

### Union–find with rollback

If operations must be undone in last-in-first-out order (offline dynamic connectivity, backtracking searches that add edges), drop path compression (which makes many changes) and keep union by size, which changes one parent and one size per union; push those changes on a stack and pop to undo. `find` costs $O(\log n)$. This supports divide-and-conquer over time for offline problems with edge deletions.

### Offline queries sorted by a threshold

A powerful pattern: when queries ask "are $u$ and $v$ connected using only edges with weight below $t_q$?", sort the queries by $t_q$ and the edges by weight; sweep through queries in increasing threshold, adding all edges with weight below the threshold to the union–find before answering. Each edge is added once: $O((E+Q)\log(E+Q))$ for sorting plus near-constant per operation. "Checking existence of edge-length-limited paths", "number of good paths", and minimax-path queries use it. The same idea answers "the smallest threshold at which $u$ and $v$ become connected" for many pairs, through the minimum spanning tree.

### Reconnect a network by moving spare cables

Suppose a cable can be removed and reinstalled between any two computers. Inside each connected component, keep a spanning tree and count the remaining cables as spare. With $n$ computers, $c$ components and $m$ cables, those trees keep $n-c$ cables, leaving $m-n+c$ spares. Connecting the $c$ components takes exactly $c-1$ moves if there are enough spares. Each move can lower the component count by at most one, and that bound is reached by connecting two different components every time. Thus the answer is $c-1$ when $m\ge n-1$, and impossible otherwise. A triangle plus one isolated vertex has one spare and needs one move. Two separate single-edge components have no spare. Counting components alone would give the wrong answer in the second case.

### Keep edges at the threshold out of a strict query

Three vertices have edges $0$–$`1`$ of weight 2, $1$–$`2`$ of weight 5 and $0$–$`2`$ of weight 8. Ask whether vertices 0 and 2 can be joined using only edges whose weight is strictly below a limit $t$. At $t=5$, only the weight-2 edge qualifies, so 2 is separate. At $t=6$, the weight-5 edge qualifies as well, so the path through 1 connects them. If the rule were “at most $t$,” the same path would qualify at $t=5$.

For many queries, sort them by increasing limit. Maintain a union–find of the eligible edges as you go. Before answering the current query, add every remaining edge with weight below its limit. Since the next limit can only be larger, all previous edges remain eligible. The first unprocessed edge has weight at least the current limit. Equal limits leave the same set of edges available, so repeated queries agree. Keep the original query positions so answers can be returned in input order.

Each edge is considered once by the sweep. Sorting the edges and queries costs $O(E\log(E+1)+Q\log(Q+1))$, with the union and connectivity tests added afterward. A query from a vertex to itself succeeds through the empty path under the usual reachability contract.

## Minimum spanning trees

A **spanning tree** of a connected undirected graph is a subset of $V-1$ edges connecting all vertices without cycles. A **minimum spanning tree** (MST) minimizes the total edge weight. Applications: designing networks (cables, roads, pipes) at minimum cost, clustering (removing the $k-1$ heaviest MST edges gives the $k$-clustering that maximizes the minimum distance between clusters, single-linkage clustering), and approximation algorithms (the MST gives a 2-approximation for the metric travelling-salesman problem).

**The cut property.** For any **cut** (a partition of the vertices into two non-empty sets $S$ and $V\setminus S$), a minimum-weight edge crossing the cut belongs to some MST; if it is the unique minimum, it belongs to every MST. *Proof by exchange*: let $e$ be a minimum crossing edge and $T$ an MST not containing it. Adding $e$ to $T$ creates a cycle, which must cross the cut a second time, through some edge $f\ne e$. Removing $f$ gives a spanning tree $T'=T+e-f$ with weight $w(T)+w(e)-w(f)\le w(T)$, since $w(e)\le w(f)$. So $T'$ is an MST containing $e$.

**The cycle property.** For any cycle, a maximum-weight edge on it (if unique) belongs to no MST: removing it from any spanning tree containing it and adding a lighter edge of the cycle reconnects the tree more cheaply.

**Kruskal's algorithm** sorts edges by weight and adds each edge that joins two different components (tested with union–find), skipping edges that would close a cycle. Correctness: when Kruskal adds an edge $e=(u,v)$, consider the cut between $u$'s current component and the rest; $e$ is a lightest edge crossing it (any lighter crossing edge would have been examined earlier and added, merging the components), so by the cut property $e$ belongs to an MST containing the edges chosen so far (a standard induction). Time $O(E\log E)$, dominated by sorting. If the graph is disconnected, Kruskal produces a minimum spanning **forest**, and the number of edges added reveals it.

**Prim's algorithm** grows a single tree from a start vertex, repeatedly adding the lightest edge from the tree to a vertex outside it (the cut property with $S$ = current tree). With a binary heap of candidate edges and lazy deletion (skip edges to vertices already in the tree), $O(E\log V)$. On **dense graphs** (complete graphs given as point sets, such as "minimum cost to connect all points" with Manhattan distances), the $O(V^2)$ array version without a heap is faster: keep, for each vertex outside the tree, the cheapest edge to the tree, and scan all of them to choose the next vertex. Prim's algorithm resembles Dijkstra's but its key is the single connecting edge's weight, not the path distance from the start; confusing the two is a common mistake.

**Borůvka's algorithm** collects a cheapest outgoing edge for each current component, then merges those candidates with union–find, rejecting edges whose endpoints have already become connected. Equal weights require this cycle filtering or a globally consistent total tie order. In an equal-weight triangle, independent choices AB, BC and CA are all locally cheapest but cannot all be inserted into a forest. Every nonisolated component chooses an outgoing edge, so after merging, each new nonisolated component contains at least two old components. The unresolved component count within each connected part therefore at least halves per round, giving $O(E\log V)$. Isolated completed components remain unchanged. The rounds parallelize, but candidate publication does not remove the tie/forest invariant.

**Uniqueness.** If all edge weights are distinct, the MST is unique (by the cut property, every MST edge is the unique minimum of some cut). With ties, several MSTs may exist, all with the same weight.

**Minimax paths and the MST.** For any two vertices, the path between them in an MST minimizes the maximum edge weight among all paths between them (the **bottleneck** or minimax path, Chapter 116). So the minimum threshold at which $u$ and $v$ become connected, in the offline-threshold pattern above, is the largest edge on their MST path, which can be answered for many pairs with LCA techniques on the tree (Chapter 125).

**Critical and pseudo-critical edges.** An edge is **critical** if every MST contains it (removing it increases the MST weight or disconnects the graph) and **pseudo-critical** if some but not all MSTs contain it (forcing it in gives the same weight, and it is not critical). With $E$ small, test each edge with two Kruskal runs: $O(E^2\alpha)$ after sorting. A faster method uses the cycle property on groups of equal-weight edges with bridge finding (Chapter 125).

**Second-best MST.** Add each non-tree edge $(u,v)$ and remove the heaviest tree edge on the tree path between $u$ and $v$; the best such swap gives the second-best MST. With $O(V^2)$ precomputation of path maxima (or binary lifting), $O(V^2)$ or $O(E\log V)$.

### Practice with a disconnected graph

Vertices 0 and 1 are connected by an edge of weight 4. Vertex 2 is isolated. Kruskal accepts the only edge and returns it as the minimum spanning forest, with vertex 2 a one-vertex component. The graph has no spanning tree. The laboratory signals this by returning a missing tree cost along with the forest. Prim started from vertex 0 can reach only 0 and 1, so it too reports no tree. To compute a forest with Prim, restart in each unvisited component. The implementations use an empty-cost convention of zero for a graph with no vertices. State that convention separately from the disconnected-graph result.

## Advanced connectivity, briefly

Beyond components, connectivity questions include: which edges are **bridges** (their removal disconnects the graph), which vertices are **articulation points**, what are the **strongly connected components** of a directed graph, and how many edge-disjoint paths connect two vertices. These are solved by DFS with discovery times and low-link values (Tarjan's algorithms) and by maximum flow, treated in Chapter 125. Union–find handles the incremental (insert-only) case of undirected connectivity; fully dynamic connectivity with deletions requires sophisticated structures (link–cut trees, Euler-tour trees) that are rarely asked beyond naming them.

### Connectivity queries after edge removals

A union–find structure supports adding an edge by merging two components. Removing an edge is harder because it may split one component into two. If the entire list of queries and deletions is available in advance, reverse the timeline. Build the graph that remains after all deletions, then undo each deletion by adding its edge. At the point where a query is encountered in reverse, the structure contains exactly the edges that were present when the query was asked. Processing the answers in reverse restores their original order.

In the code, each edge has a unique position in the input list. Two parallel edges are therefore independent deletions. The operation list deletes an edge at most once and never inserts an edge in forward time. If forward operations include arbitrary insertions as well, this reversal alone is insufficient.

```python
def connectivity_after_deletions(n, edges, operations):
    parent = list(range(n))
    sizes = [1] * n

    def find(vertex):
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = parent[vertex]
        return vertex

    def join(u, v):
        u, v = find(u), find(v)
        if u == v:
            return
        if sizes[u] < sizes[v]:
            u, v = v, u
        parent[v] = u
        sizes[u] += sizes[v]

    deleted = {op[1] for op in operations if op[0] == "delete"}
    for edge_id, (u, v) in enumerate(edges):
        if edge_id not in deleted:
            join(u, v)

    reversed_answers = []
    for op in reversed(operations):
        if op[0] == "delete":
            join(*edges[op[1]])
        else:
            reversed_answers.append(find(op[1]) == find(op[2]))
    return reversed_answers[::-1]

parallel_edges = [(0, 1), (0, 1), (1, 2)]
queries = [("query", 0, 2), ("delete", 0), ("query", 0, 2),
           ("delete", 1), ("query", 0, 2)]
assert connectivity_after_deletions(3, parallel_edges, queries) == [True, True, False]
assert connectivity_after_deletions(1, [], [("query", 0, 0)]) == [True]
```

## Theory of union–find and spanning trees

The earlier sections prove the logarithmic height bound for union by size and the cut and cycle properties. This section proves the near-constant amortised bound for union–find with both heuristics (in the $\log^\ast n$ form, which fits on a whiteboard), states the exact bound and its lower bound, bounds the rounds of Borůvka's algorithm, proves the minimax property of minimum spanning trees, and adds the directed version of the problem, the minimum arborescence. A short account of what is known about the complexity of the minimum spanning tree closes the section.

### Path compression with union by rank: an $O(\log^\ast n)$ amortised bound

Use **union by rank**: each root has a rank, initially 0; linking makes the root of smaller rank a child of the other, and equal ranks increase the new root's rank by one. Ranks are not changed by path compression, so they are upper bounds on heights rather than heights. Three facts follow directly. (a) Along any path to a root, ranks strictly increase: a node becomes a child only of a root of larger rank (or of equal rank that is then incremented), and compression only makes a node point to an ancestor, of even larger rank. (b) A root of rank $r$ has at least $2^r$ nodes in its tree, by induction (rank $r$ is created only by linking two trees of rank $r-1$), and when it stops being a root its subtree no longer changes. (c) Hence at most $n/2^r$ nodes ever have rank $r$ (their rank-$`r`$ subtrees are disjoint), and every rank is at most $\log_2n$.

Let $\log^\ast n$ be the number of times $\log_2$ must be applied to $n$ to reach at most 1; it is at most 5 for every $n\le2^{65536}$. Group the ranks by the tower function $t_0=0$, $t_{g}=2^{t_{g-1}}$: rank $r$ is in group $g$ if $t_{g-1}< r\le t_g$. There are at most $\log^\ast n+1$ groups.

Consider one `find` and charge each step of the path, a node $x$ whose parent pointer is followed, as follows. If $x$ is the root or a child of the root, or if the parent of $x$ has rank in a higher group than $x$, charge the step to the `find` itself; by fact (a), ranks increase along the path, so group changes happen at most $\log^\ast n+1$ times and each `find` pays $O(\log^\ast n)$. Otherwise charge the step to $x$. Compression then gives $x$ a new parent, the root, whose rank is strictly larger than that of its old parent. A node $x$ in group $g$ can therefore be charged at most $t_g-t_{g-1}\le t_g$ times before the rank of its parent leaves group $g$, after which $x$ is never charged again. By fact (c), group $g$ contains at most $\sum_{r>t_{g-1}}n/2^r\le n/2^{t_{g-1}}=n/t_g$ nodes, so the total charge to nodes in group $g$ is at most $n$, and over all groups at most $n(\log^\ast n+1)$. A sequence of $m$ operations therefore costs $O((m+n)\log^\ast n)$. $\square$

The argument is due to Hopcroft and Ullman (1973). Tarjan (1975) sharpened it to $O(m\thinspace\alpha(m,n))$, where $\alpha$ is an inverse of Ackermann's function, using a finer charging scheme; Tarjan and van Leeuwen (1984) proved the same bound for path halving and path splitting. The bound is tight: Fredman and Saks (1989) proved an $\Omega(\alpha)$ amortised lower bound per operation in the cell-probe model, which covers every data structure for the problem, not only linked forests. Path compression alone, without union by rank, costs $O(m\log_{1+m/n}n)$ in the worst case, and union by rank alone costs $\Theta(\log n)$ per `find` in the worst case.

```python
import itertools, math, random
from collections import Counter

class t117_UF:
    def __init__(self, n, by_rank, compress):
        self.parent, self.rank = list(range(n)), [0] * n
        self.by_rank, self.compress, self.hops, self.finds = by_rank, compress, 0, 0
    def find(self, x):
        self.finds += 1
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
            self.hops += 1
        if self.compress:
            while self.parent[x] != root:
                self.parent[x], x = root, self.parent[x]
        return root
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.by_rank and self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a                       # without by_rank, the second root always goes under the first
        if self.by_rank and self.rank[a] == self.rank[b]:
            self.rank[a] += 1

t117_rng = random.Random(117)
t117_n = 1 << 12
def t117_workload(uf, kind):
    if kind == 'chain':                          # union(i, 0): naive linking builds a path
        for i in range(1, t117_n):
            uf.union(i, 0)
        for _ in range(t117_n):
            uf.find(0)
    else:
        for _ in range(4 * t117_n):
            if t117_rng.random() < 0.5:
                uf.union(t117_rng.randrange(t117_n), t117_rng.randrange(t117_n))
            else:
                uf.find(t117_rng.randrange(t117_n))
for kind in ('chain', 'random'):
    row = []
    for label, by_rank, compress in (('neither', False, False), ('rank only', True, False),
                                     ('compression only', False, True), ('both', True, True)):
        uf = t117_UF(t117_n, by_rank, compress)
        t117_workload(uf, kind)
        row.append(f'{label} {uf.hops / uf.finds:.2f}')
        if by_rank:
            counts = Counter(uf.rank[x] for x in range(t117_n))
            assert max(counts) <= math.log2(t117_n)
            assert all(c <= t117_n / 2 ** r for r, c in counts.items())
    print(f'{kind:6s} workload, parent hops per find: ' + '; '.join(row))
print('rank facts hold: maximum rank <= log2 n and at most n / 2^r nodes of rank r')
```

On a chain of unions that builds a path when neither heuristic is used, on 4,096 elements a `find` from the bottom follows 2,047 pointers on average; either heuristic reduces this to about one. On a random mix of unions and finds, the averages are 198 hops with neither heuristic, 1.43 with rank only, 1.95 with compression only and 0.83 with both, and the rank facts (maximum rank at most $\log_2n$, at most $n/2^r$ nodes of rank $r$) hold for every run that uses ranks.

### Borůvka's rounds, the minimax property and the arborescence

**Borůvka needs at most $\lceil\log_2V\rceil$ rounds.** In each round every component that has an outgoing edge selects its cheapest one, and the selected edges are added (with the tie-breaking of the earlier section). Each such component merges with at least one other, so the number of components that can still grow at least halves per round, and after $\lceil\log_2V\rceil$ rounds every connected component of the graph is a single tree. Each round costs $O(E\thinspace\alpha(V))$ with union–find, so the algorithm runs in $O(E\log V)$; its rounds are independent across components, which is why Borůvka's algorithm is the basis of parallel and distributed MST algorithms and of the randomised linear-time algorithm below.

**The minimax property.** In a minimum spanning tree $T$, the largest edge on the tree path between $u$ and $v$ is no larger than the largest edge on any $u$–$`v`$ path in the graph. *Proof.* Let $e$ be a largest edge on the tree path. Removing $e$ splits $T$ into two parts, with $u$ and $v$ on different sides. Any $u$–$`v`$ path $P$ in the graph crosses this cut by some edge $f$. If $w(f)< w(e)$, then $T-e+f$ would be a spanning tree lighter than $T$; so $w(f)\ge w(e)$, and the largest edge on $P$ is at least $w(e)$. $\square$ So the MST answers every bottleneck query of the offline-threshold pattern, and one tree serves all $\binom V2$ pairs.

**Minimum arborescence.** For a directed graph with a root $r$, an **arborescence** is a set of edges in which every vertex other than $r$ has exactly one incoming edge and is reachable from $r$. Greedy rules for undirected trees fail, because the cut property does not hold for directed cuts. The **Chu–Liu/Edmonds algorithm** (1965, 1967) works as follows. Every non-root vertex selects its cheapest incoming edge. If the selected edges form no cycle, they are an optimal arborescence: every arborescence must contain one incoming edge per vertex, and these are the cheapest. Otherwise contract a cycle $C$ into one vertex, and give every edge $(u,v)$ entering the cycle at $v$ the new weight $`w(u,v)-w(\text{selected edge into }v)`$. An arborescence of the contracted graph corresponds to one of the original graph that uses all cycle edges except the one into $v$, and its cost is the contracted cost plus the weight of the whole cycle; this correspondence preserves the order of costs, and some optimal arborescence has this form (an optimal arborescence enters $C$ at least once, and replacing its other edges into $C$ by cycle edges cannot increase its cost, because cycle edges are the cheapest entering their heads). Recursing and expanding gives the optimum in $O(VE)$ time; Gabow, Galil, Spencer and Tarjan (1986) reduced this to $O(E+V\log V)$. The adjustment of entering weights is the same "pay the difference" reweighting that potentials perform in Johnson's algorithm.

```python
def t117_boruvka_rounds(n, edges):
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    rounds, total = 0, 0
    while True:
        best = {}
        for i, (u, v, w) in enumerate(edges):
            a, b = find(u), find(v)
            if a != b:
                for c in (a, b):
                    if c not in best or (w, i) < best[c]:
                        best[c] = (w, i)
        if not best:
            return rounds, total
        rounds += 1
        for w, i in set(best.values()):
            a, b = find(edges[i][0]), find(edges[i][1])
            if a != b:
                parent[a] = b
                total += w

def t117_kruskal_weight(n, edges):
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    total = 0
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        a, b = find(u), find(v)
        if a != b:
            parent[a] = b
            total += w
    return total

t117_worst = 0
for _ in range(200):
    n = t117_rng.randint(2, 300)
    edges = [(t117_rng.randrange(n), t117_rng.randrange(n), t117_rng.randint(1, 50)) for _ in range(3 * n)]
    rounds, weight = t117_boruvka_rounds(n, edges)
    assert weight == t117_kruskal_weight(n, edges) and rounds <= math.ceil(math.log2(n))
    t117_worst = max(t117_worst, rounds / math.ceil(math.log2(n)))
print(f'Boruvka: minimum forest weight matches Kruskal; rounds at most ceil(log2 V), largest ratio {t117_worst:.2f}')

def t117_mst_edges(n, edges):
    parent, tree = list(range(n)), []
    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        a, b = find(u), find(v)
        if a != b:
            parent[a] = b
            tree.append((u, v, w))
    return tree

def t117_bottleneck(n, edges, s, t):
    """Smallest W such that s and t are connected using edges of weight <= W."""
    for W in sorted({w for _, _, w in edges}):
        parent = list(range(n))
        def find(x):
            while parent[x] != x:
                x = parent[x]
            return x
        for u, v, w in edges:
            if w <= W:
                parent[find(u)] = find(v)
        if find(s) == find(t):
            return W
    return math.inf

for _ in range(150):
    n = t117_rng.randint(2, 12)
    edges = [(i, t117_rng.randrange(i), t117_rng.randint(1, 20)) for i in range(1, n)]     # connected
    edges += [(t117_rng.randrange(n), t117_rng.randrange(n), t117_rng.randint(1, 20)) for _ in range(n)]
    tree = t117_mst_edges(n, edges)
    adj = {i: [] for i in range(n)}
    for u, v, w in tree:
        adj[u].append((v, w)); adj[v].append((u, w))
    s = t117_rng.randrange(n)
    best = {s: 0}
    stack = [s]
    while stack:
        u = stack.pop()
        for v, w in adj[u]:
            if v not in best:
                best[v] = max(best[u], w); stack.append(v)
    for t in range(n):
        if t != s:
            assert best[t] == t117_bottleneck(n, edges, s, t)
print('the maximum edge on every MST path equals the bottleneck distance (150 random graphs)')
def t117_chu_liu(n, root, edges):
    """Minimum-weight arborescence rooted at root; edges are (u, v, w). Returns the weight or None."""
    total = 0
    while True:
        best_in = [None] * n
        for u, v, w in edges:
            if u != v and v != root and (best_in[v] is None or w < best_in[v][1]):
                best_in[v] = (u, w)
        if any(best_in[v] is None for v in range(n) if v != root):
            return None                                   # some vertex is unreachable
        component, seen, cycles = [-1] * n, [-1] * n, 0
        for v in range(n):
            if v != root:
                total += best_in[v][1]
            x = v
            while x != root and seen[x] != v and component[x] == -1:
                seen[x] = v
                x = best_in[x][0]
            if x != root and component[x] == -1:          # found a new cycle through x
                y = best_in[x][0]
                while y != x:
                    component[y] = cycles
                    y = best_in[y][0]
                component[x] = cycles
                cycles += 1
        if cycles == 0:
            return total
        for v in range(n):
            if component[v] == -1:
                component[v] = cycles
                cycles += 1
        edges = [(component[u], component[v], w - best_in[v][1]) for u, v, w in edges
                 if component[u] != component[v] and v != root]   # entering edges pay the difference
        n, root = cycles, component[root]

def t117_arborescence_brute(n, root, edges):
    choices = [[(u, w) for u, x, w in edges if x == v and u != v] for v in range(n)]
    best = None
    for pick in itertools.product(*[choices[v] for v in range(n) if v != root]):
        parent = {v: p for v, p in zip([v for v in range(n) if v != root], pick)}
        ok = True
        for v in parent:                                    # every vertex must reach the root
            x, steps = v, 0
            while x != root and steps <= n:
                x, steps = parent[x][0], steps + 1
            ok &= x == root
        if ok:
            weight = sum(w for _, w in parent.values())
            best = weight if best is None else min(best, weight)
    return best

for _ in range(300):
    n = t117_rng.randint(1, 6)
    edges = [(t117_rng.randrange(n), t117_rng.randrange(n), t117_rng.randint(-3, 9)) for _ in range(t117_rng.randint(0, 12))]
    assert t117_chu_liu(n, 0, edges) == t117_arborescence_brute(n, 0, edges)
print('Chu-Liu/Edmonds equals brute force on 300 random directed graphs (negative weights allowed)')
```

Borůvka's forests have the same weight as Kruskal's on 200 random multigraphs, and the number of rounds never exceeds $\lceil\log_2V\rceil$ (in the worst case it reached the bound exactly). The maximum edge on the MST path equals the bottleneck distance for every pair in 150 random graphs, and the contraction algorithm matches a brute-force search over all choices of incoming edges on 300 random directed graphs, including negative weights and graphs with unreachable vertices.

### How fast can a minimum spanning tree be computed?

Kruskal and Prim run in $O(E\log V)$, and Prim with a Fibonacci heap in $O(E+V\log V)$, which is linear for dense graphs. For sparse graphs, three results define the frontier. Karger, Klein and Tarjan (1995) gave a randomised algorithm with **expected linear time**: Borůvka steps shrink the graph, a random half of the edges is sampled recursively, and edges that are provably not in the MST ("heavy" with respect to the sample's forest, by the cycle property) are discarded using a linear-time verification algorithm. Chazelle (2000) gave a deterministic $O(E\thinspace\alpha(E,V))$ algorithm based on the soft heap. Pettie and Ramachandran (2002) gave a deterministic algorithm that is provably optimal, its running time equal to the decision-tree complexity of the problem, but that complexity is unknown: it is between linear and $O(E\thinspace\alpha(E,V))$. Whether the minimum spanning tree can be found in deterministic linear time is therefore open. For graphs that change, fully dynamic connectivity and MST are maintained in polylogarithmic amortised time per update (Holm, de Lichtenberg and Thorup, 2001), well beyond interview scope but useful to know when a design question involves edge deletions.

## Implementation laboratory

The laboratory implements union–find variants and spanning-tree algorithms, checks them against independent references (BFS components, brute-force spanning trees), and measures the effect of union by size and path compression on tree depth.

```python
import random, itertools, heapq, math
from collections import defaultdict, deque

rng = random.Random(117)

class DSU:
    def __init__(self, n, by_size=True, compress=True):
        self.parent, self.size, self.components = list(range(n)), [1] * n, n
        self.by_size, self.compress, self.steps = by_size, compress, 0
    def find(self, x):
        while self.parent[x] != x:
            self.steps += 1
            if self.compress:
                self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.by_size and self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra; self.size[ra] += self.size[rb]; self.components -= 1
        return True

def bfs_components(n, edges):
    adj = defaultdict(list)
    for u, v in edges:
        adj[u].append(v); adj[v].append(u)
    seen, comps = set(), 0
    for s in range(n):
        if s not in seen:
            comps += 1; seen.add(s); q = deque([s])
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v); q.append(v)
    return comps

for _ in range(500):
    n = rng.randint(1, 12); edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(0, 15))]
    d = DSU(n)
    for u, v in edges:
        d.union(u, v)
    assert d.components == bfs_components(n, edges)
    for u, v in itertools.combinations(range(n), 2):
        assert (d.find(u) == d.find(v)) == (bfs_components(n, edges + [(u, v)]) == d.components)

# Depth and work: adversarial chain of unions followed by finds of every element.
n = 50_000
for label, by_size, compress in [("naive", False, False), ("union by size", True, False),
                                 ("path compression", False, True), ("both", True, True)]:
    d = DSU(n, by_size, compress)
    for i in range(1, n):
        d.union(i, i - 1) if not by_size else d.union(i - 1, i)   # naive: hang the old root under the new element
    d.steps = 0
    order = list(range(n)); rng.shuffle(order)
    for x in order[:5000]:
        d.find(x)
    print(f"{label:17s}: {d.steps / 5000:10.1f} parent steps per find (5,000 random finds, n = {n:,})")

# Redundant connection; equations; accounts merge.
def redundant_connection(edges):
    d = DSU(len(edges) + 1)
    for u, v in edges:
        if not d.union(u, v):
            return [u, v]
assert redundant_connection([[1, 2], [1, 3], [2, 3]]) == [2, 3]

def equations_possible(eqs):
    d = DSU(26)
    for e in eqs:
        if e[1] == "=":
            d.union(ord(e[0]) - 97, ord(e[3]) - 97)
    return all(d.find(ord(e[0]) - 97) != d.find(ord(e[3]) - 97) for e in eqs if e[1] == "!")
assert not equations_possible(["a==b", "b!=a"]) and equations_possible(["b==a", "a==b"])
assert not equations_possible(["a!=c", "a==b", "b==c"])          # inequality listed first: must still be caught

def accounts_merge(accounts):
    index, owner = {}, {}
    for acc in accounts:
        for e in acc[1:]:
            index.setdefault(e, len(index)); owner[e] = acc[0]
    d = DSU(len(index))
    for acc in accounts:
        for e in acc[2:]:
            d.union(index[acc[1]], index[e])
    groups = defaultdict(list)
    for e, i in index.items():
        groups[d.find(i)].append(e)
    return sorted([owner[es[0]]] + sorted(es) for es in groups.values())
res = accounts_merge([["John", "a@x", "b@x"], ["John", "c@x"], ["John", "b@x", "d@x"], ["Mary", "m@x"]])
assert res == [["John", "a@x", "b@x", "d@x"], ["John", "c@x"], ["Mary", "m@x"]]

def smallest_string_with_swaps(s, pairs):
    d = DSU(len(s))
    for a, b in pairs:
        d.union(a, b)
    groups = defaultdict(list)
    for i in range(len(s)):
        groups[d.find(i)].append(i)
    out = list(s)
    for idx in groups.values():
        for i, ch in zip(sorted(idx), sorted(s[i] for i in idx)):
            out[i] = ch
    return "".join(out)
def brute_swaps(s, pairs):
    seen, best, q = {s}, s, deque([s])
    while q:
        t = q.popleft(); best = min(best, t)
        for a, b in pairs:
            l = list(t); l[a], l[b] = l[b], l[a]; u = "".join(l)
            if u not in seen:
                seen.add(u); q.append(u)
    return best
for _ in range(200):
    s = "".join(rng.choice("abc") for _ in range(rng.randint(1, 6)))
    pairs = [tuple(rng.sample(range(len(s)), 2)) for _ in range(rng.randint(0, 4))] if len(s) > 1 else []
    assert smallest_string_with_swaps(s, pairs) == brute_swaps(s, pairs)

# Weighted union-find: evaluate division.
class WeightedDSU:
    def __init__(self):
        self.parent, self.w = {}, {}                  # w[x] = value(x) / value(parent[x])
    def add(self, x):
        if x not in self.parent:
            self.parent[x], self.w[x] = x, 1.0
    def find(self, x):
        if self.parent[x] != x:
            root = self.find(self.parent[x])
            self.w[x] *= self.w[self.parent[x]]
            self.parent[x] = root
        return self.parent[x]
    def union(self, a, b, ratio):                     # value(a) / value(b) = ratio
        self.add(a); self.add(b)
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb
            self.w[ra] = ratio * self.w[b] / self.w[a]
    def query(self, a, b):
        if a not in self.parent or b not in self.parent or self.find(a) != self.find(b):
            return -1.0
        return self.w[a] / self.w[b]

wd = WeightedDSU()
for (a, b), r in zip([("a", "b"), ("b", "c"), ("x", "y")], [2.0, 3.0, 4.0]):
    wd.union(a, b, r)
for (a, b), expected in [(("a", "c"), 6.0), (("b", "a"), 0.5), (("a", "e"), -1.0), (("a", "a"), 1.0), (("x", "a"), -1.0)]:
    assert math.isclose(wd.query(a, b), expected)

# Offline threshold queries: is there a path from u to v using only edges with weight < limit?
def limited_paths(n, edges, queries):
    edges = sorted(edges, key=lambda e: e[2]); order = sorted(range(len(queries)), key=lambda i: queries[i][2])
    d = DSU(n); ans = [False] * len(queries); k = 0
    for i in order:
        u, v, limit = queries[i]
        while k < len(edges) and edges[k][2] < limit:
            d.union(edges[k][0], edges[k][1]); k += 1
        ans[i] = d.find(u) == d.find(v)
    return ans
for _ in range(300):
    n = rng.randint(2, 7); edges = [(rng.randrange(n), rng.randrange(n), rng.randint(1, 9)) for _ in range(rng.randint(0, 10))]
    queries = [(rng.randrange(n), rng.randrange(n), rng.randint(1, 10)) for _ in range(5)]
    expected = [bfs_components(n, [(a, b) for a, b, w in edges if w < lim] + [(u, v)]) ==
                bfs_components(n, [(a, b) for a, b, w in edges if w < lim]) for u, v, lim in queries]
    assert limited_paths(n, edges, queries) == expected

# Minimum spanning trees: Kruskal, Prim (heap), Prim (dense O(V^2)), against brute force.
strict_edges = [(0, 1, 2), (1, 2, 5), (0, 2, 8)]
strict_queries = [(0, 2, 6), (0, 2, 5), (0, 2, 6), (2, 2, 0)]
assert limited_paths(3, strict_edges, strict_queries) == [True, False, True, True]


def kruskal(n, edges):
    if n == 0:
        return 0, []
    d, total, used = DSU(n), 0, []
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        if d.union(u, v):
            total += w; used.append((u, v, w))
    return (total, used) if len(used) == n - 1 else (None, used)

def prim(n, edges):
    if n == 0:
        return 0
    adj = defaultdict(list)
    for u, v, w in edges:
        adj[u].append((w, v)); adj[v].append((w, u))
    in_tree, total, heap = {0}, 0, list(adj[0]); heapq.heapify(heap)
    while heap and len(in_tree) < n:
        w, v = heapq.heappop(heap)
        if v in in_tree:
            continue                                   # stale: v joined through a cheaper edge
        in_tree.add(v); total += w
        for e in adj[v]:
            if e[1] not in in_tree:
                heapq.heappush(heap, e)
    return total if len(in_tree) == n else None

def prim_dense(points):                              # complete graph, Manhattan distances
    n = len(points)
    if n == 0:
        return 0
    best = [math.inf] * n; best[0] = 0; used = [False] * n; total = 0
    for _ in range(n):
        u = min((i for i in range(n) if not used[i]), key=best.__getitem__)
        used[u] = True; total += best[u]
        for v in range(n):
            if not used[v]:
                d = abs(points[u][0] - points[v][0]) + abs(points[u][1] - points[v][1])
                if d < best[v]:
                    best[v] = d
    return total

def brute_mst(n, edges):
    best = None
    for subset in itertools.combinations(edges, n - 1):
        if bfs_components(n, [(u, v) for u, v, _ in subset]) == 1:
            w = sum(e[2] for e in subset); best = w if best is None else min(best, w)
    return best

for _ in range(300):
    n = rng.randint(1, 6)
    edges = [(u, v, rng.randint(1, 9)) for u in range(n) for v in range(u + 1, n) if rng.random() < 0.6]
    expected = brute_mst(n, edges) if n > 1 else 0
    total, _ = kruskal(n, edges)
    assert total == expected == prim(n, edges)
for _ in range(100):
    pts = [(rng.randint(0, 20), rng.randint(0, 20)) for _ in range(rng.randint(1, 8))]
    complete = [(i, j, abs(pts[i][0] - pts[j][0]) + abs(pts[i][1] - pts[j][1])) for i in range(len(pts)) for j in range(i + 1, len(pts))]
    assert prim_dense(pts) == kruskal(len(pts), complete)[0]

assert kruskal(0, []) == (0, [])
assert prim(0, []) == prim_dense([]) == 0
assert kruskal(3, [(0, 1, 4)]) == (None, [(0, 1, 4)])
assert prim(3, [(0, 1, 4)]) is None

# Minimax property: the MST path minimizes the maximum edge on any path.
for _ in range(200):
    n = rng.randint(2, 6)
    edges = [(u, v, rng.randint(1, 20)) for u in range(n) for v in range(u + 1, n) if rng.random() < 0.7]
    total, tree = kruskal(n, edges)
    if total is None:
        continue
    tadj = defaultdict(list)
    for u, v, w in tree:
        tadj[u].append((v, w)); tadj[v].append((u, w))
    def tree_path_max(s, t):
        stack = [(s, -1, 0)]
        while stack:
            u, p, m = stack.pop()
            if u == t:
                return m
            for v, w in tadj[u]:
                if v != p:
                    stack.append((v, u, max(m, w)))
    s, t = rng.sample(range(n), 2)
    best = min(w for w in sorted({e[2] for e in edges}) if
               bfs_components(n, [(a, b) for a, b, ww in edges if ww <= w] + [(s, t)]) ==
               bfs_components(n, [(a, b) for a, b, ww in edges if ww <= w]))
    assert tree_path_max(s, t) == best
print("union-find, weighted DSU, offline queries and MST checks pass")
```

All checks pass in the recorded run. The union–find structure reproduces BFS component counts and pairwise connectivity on 500 random graphs. On an adversarial chain of 50,000 unions, the average number of parent steps per `find` over 5,000 random finds was about 25,000 for the naive structure (the chain is a single path, so a random element is on average halfway down it); 1.0 for union by size alone (each union attaches a single element under the large root, so the tree is a star; the $\log_2 n\approx16$ bound is an upper limit that this sequence does not approach); 12.2 for path compression alone (the first finds walk long paths and flatten them, after which finds are short); and 1.0 with both. The applications agree with independent references: redundant connection, equality equations (including an inequality listed before the equalities that make it fail), accounts merge, smallest string with swaps (against BFS over all reachable strings), weighted division queries, and offline threshold queries (against recomputing components for each query). Kruskal's algorithm, Prim's heap version and Prim's dense version agree with brute-force enumeration of all spanning trees, and the MST path between two vertices achieves the minimum possible bottleneck among all paths, as the minimax property states.

### Tie-safe Boruvka rounds and a forest certificate

The following implementation imposes a global `(weight, edge index)` order and still checks every proposed merge with union–find. The order can be interpreted as an infinitesimal deterministic perturbation of equal weights; it chooses one valid minimum forest without changing its original-weight cost. A component never chooses an edge internal to itself. Candidate edges repeated by their two endpoint components are deduplicated, and no accepted edge joins two already connected sets. Thus every accepted prefix is a forest.

An equal-weight triangle is a necessary adversarial example: arbitrary independent choices can propose its three edges, whereas the accepted result must contain exactly two. A disconnected graph needs a minimum forest rather than a fabricated edge joining its components. Comparing original-weight cost with Kruskal checks optimality on the examples; checking forest size and connectivity separately catches a cost-matching cyclic result.

```python
def boruvka_forest(n, edges):
    d = DSU(n)
    chosen = []
    while True:
        best = {}
        for index, (u, v, weight) in enumerate(edges):
            a, b = d.find(u), d.find(v)
            if a == b:
                continue
            key = (weight, index, u, v)
            for component in (a, b):
                if component not in best or key < best[component]:
                    best[component] = key
        merged = 0
        for weight, index, u, v in sorted(set(best.values())):
            if d.union(u, v):
                chosen.append((u, v, weight))
                merged += 1
        if merged == 0:
            return sum(weight for u, v, weight in chosen), chosen

for p117_n, p117_edges in [
    (3, [(0, 1, 1), (1, 2, 1), (2, 0, 1)]),
    (5, [(0, 1, 1), (1, 2, 1), (2, 0, 1), (3, 4, 1)])]:
    p117_cost, p117_forest = boruvka_forest(p117_n, p117_edges)
    p117_check = DSU(p117_n)
    assert all(p117_check.union(u, v) for u, v, weight in p117_forest)
    p117_original = DSU(p117_n)
    for u, v, weight in p117_edges:
        p117_original.union(u, v)
    for u in range(p117_n):
        for v in range(p117_n):
            assert ((p117_check.find(u) == p117_check.find(v)) ==
                    (p117_original.find(u) == p117_original.find(v)))
    p117_kruskal_edges = kruskal(p117_n, p117_edges)[1]
    assert p117_cost == sum(weight for u, v, weight in p117_kruskal_edges)
    assert len(p117_forest) == len(p117_kruskal_edges)
print('Equal-weight Boruvka rounds: acyclic minimum forests and connectivity pass')
```


## Interview questions with model answers

**"What is the complexity of union–find?"** With union by size or rank and path compression, $O(\alpha(n))$ amortized per operation, effectively constant; with union by size alone, $O(\log n)$ worst case per operation.

**"Why does union by size bound the height by $\log n$?"** An element's depth increases only when its tree is attached under a tree at least as large, which at least doubles the size of the tree containing it; this can happen at most $\log_2 n$ times.

**"Kruskal or Prim?"** Kruskal ($`O(E\log E)`$) for sparse graphs given as edge lists; Prim with a heap ($`O(E\log V)`$) for adjacency lists; Prim's $O(V^2)$ array version for dense or complete graphs.

**"State and prove the cut property."** A minimum edge across any cut is in some MST: in an MST without it, adding it creates a cycle that crosses the cut again through an edge at least as heavy; swapping gives a spanning tree no heavier.

**"Can union–find detect cycles in a directed graph?"** No: it models undirected connectivity; use DFS colouring or Kahn's algorithm.

## Hard interview questions with worked answers

**Q1. "Edges are removed from a graph one at a time; after each removal, report the number of components."** Union–find cannot delete, so process offline in reverse: start from the graph with all removed edges absent, add edges in reverse order of removal, and record the component count before each addition; reversing the recorded counts gives the answers. $O((E+Q)\alpha)$.

**Q2. "Given points in the plane, find the minimum $d$ such that, connecting every pair within distance $d$, all points are connected."** The answer is the largest edge of the Euclidean MST (minimax property). With $n$ up to a few thousand, Prim's $O(n^2)$ on the complete graph; for larger $n$, the Euclidean MST is a subgraph of the Delaunay triangulation, giving $O(n\log n)$ (Chapter 126).

**Q3. "Maintain whether a graph remains bipartite as edges are added."** Weighted union–find with parity: `w[x]` is the parity of $x$ relative to its parent; an edge $(u,v)$ requires different colours: if $u$ and $v$ are in different sets, union them with the parity that makes $\text{par}(u)\oplus\text{par}(v)=1$; if in the same set and their parities relative to the root are equal, the edge closes an odd cycle and the graph stops being bipartite.

## Exercises

**Exercise 117.1.** Count the number of operations needed to make a network of $n$ computers connected, where you may move cables (each existing cable can be moved once).

*Solution.* If there are fewer than $n-1$ cables, it is impossible ($-1$). Otherwise, the answer is (number of components) $-1$: redundant cables (those closing cycles, of which there are at least components $-1$) can be moved to join components.

**Exercise 117.2.** Prove that if all edge weights are distinct, the MST is unique.

*Solution.* Suppose $T_1\ne T_2$ are MSTs; let $e$ be the lightest edge in their symmetric difference, say $e\in T_1$. Adding $e$ to $T_2$ creates a cycle containing an edge $f\notin T_1$ (otherwise the cycle would be in $T_1$). $f$ is in the symmetric difference, so $w(f)>w(e)$ (distinct weights, $e$ lightest). Then $T_2+e-f$ is a spanning tree lighter than $T_2$, a contradiction.

**Exercise 117.3.** Implement "number of islands II" and give its complexity.

*Solution.*

```python
def islands_ii(m, n, positions):
    d = DSU(m * n); land = set(); out = []; count = 0
    for r, c in positions:
        if (r, c) not in land:
            land.add((r, c)); count += 1
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if (rr, cc) in land and d.union(r * n + c, rr * n + cc):
                    count -= 1
        out.append(count)
    return out
assert islands_ii(3, 3, [(0, 0), (0, 1), (1, 2), (2, 1), (1, 1)]) == [1, 1, 2, 3, 1]
```

$O(mn+k\thinspace\alpha(mn))$ for $k$ positions, including the initialization of the structure.

**Exercise 117.4.** Merge accounts: each account is a name and a list of emails; two accounts belong to the same person if they share an email. Return the merged accounts with sorted emails.

*Solution.* Union–find over emails: union every email of an account with the account's first email; then group emails by root and attach the name. Sharing is transitive through chains of accounts, which union–find handles without building the account graph explicitly. $O(E\alpha(E)+E\log E)$ for $E$ emails including the final sort.

```python
import random
from collections import defaultdict

def accounts_merge(accounts):
    p, name = {}, {}
    def find(x):
        p.setdefault(x, x)
        while p[x] != x: p[x] = p[p[x]]; x = p[x]
        return x
    for acc in accounts:
        for e in acc[1:]: name[e] = acc[0]; p[find(e)] = find(acc[1])
    groups = defaultdict(list)
    for e in name: groups[find(e)].append(e)
    return sorted([name[root]] + sorted(es) for root, es in groups.items())

def merge_brute(accounts):
    sets = [set(a[1:]) for a in accounts]; names = [a[0] for a in accounts]; changed = True
    while changed:
        changed = False
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                if sets[i] & sets[j]:
                    sets[i] |= sets[j]; del sets[j]; del names[j]; changed = True; break
            if changed: break
    return sorted([n] + sorted(s) for n, s in zip(names, sets))
r = random.Random(1174)
for _ in range(300):
    accs = []
    for _ in range(r.randint(1, 5)):
        person = r.choice("AB"); accs.append([person] + r.sample([f"{person}{k}@x" for k in range(4)], r.randint(1, 3)))
    assert accounts_merge(accs) == merge_brute(accs)
```

**Exercise 117.5.** In a graph that was a tree plus one extra undirected edge, find the edge whose removal restores a tree (if several, the last one in the input).

*Solution.* Add edges in order to a union–find structure; the first edge whose endpoints are already connected closes the unique cycle. Is it the *last* cycle edge in the input? Every edge of the cycle except the last one added connects two different components when it is processed, so the first edge found connected is the last cycle edge in input order. $O(n\alpha(n))$.

```python
def redundant_connection(edges):
    p = list(range(len(edges) + 1))
    def find(x):
        while p[x] != x: p[x] = p[p[x]]; x = p[x]
        return x
    for u, v in edges:
        a, b = find(u), find(v)
        if a == b: return (u, v)
        p[a] = b

def is_tree(n, es):
    p = list(range(n + 1))
    def find(x):
        while p[x] != x: x = p[x]
        return x
    for u, v in es:
        a, b = find(u), find(v)
        if a == b: return False
        p[a] = b
    return True
for _ in range(300):
    n = r.randint(3, 9); tree = [(v, r.randint(1, v - 1)) for v in range(2, n + 1)]
    u, v = r.sample(range(1, n + 1), 2)
    if (u, v) in tree or (v, u) in tree: continue
    edges = tree + [(u, v)]; r.shuffle(edges)
    want = [e for e in edges if is_tree(n, [f for f in edges if f != e])][-1]
    assert redundant_connection(edges) == want
```

**Exercise 117.6.** Connect all points in the plane with minimum total Manhattan distance, for $n\le1000$.

*Solution.* An MST of the complete graph. Kruskal would sort $n^2/2$ edges; Prim's algorithm with an array of best distances and no heap runs in $O(n^2)$ time and $O(n)$ memory, which is optimal for a dense graph. (For very large $n$, Manhattan MSTs can be built from $O(n)$ candidate edges found by sweeping octants.)

```python
def manhattan_mst(pts):
    n = len(pts); in_tree = [False] * n; best = [float("inf")] * n; best[0] = 0; total = 0
    for _ in range(n):
        u = min((i for i in range(n) if not in_tree[i]), key=lambda i: best[i]); in_tree[u] = True; total += best[u]
        for v in range(n):
            if not in_tree[v]:
                d = abs(pts[u][0] - pts[v][0]) + abs(pts[u][1] - pts[v][1])
                if d < best[v]: best[v] = d
    return total

def kruskal_total(pts):
    n = len(pts); p = list(range(n))
    def find(x):
        while p[x] != x: x = p[x]
        return x
    edges = sorted((abs(a[0] - b[0]) + abs(a[1] - b[1]), i, j) for i, a in enumerate(pts) for j, b in enumerate(pts) if i < j)
    total = 0
    for w, i, j in edges:
        a, b = find(i), find(j)
        if a != b: p[a] = b; total += w
    return total
for _ in range(200):
    pts = [(r.randint(-20, 20), r.randint(-20, 20)) for _ in range(r.randint(1, 15))]
    assert manhattan_mst(pts) == kruskal_total(pts)
```

**Exercise 117.7.** Prove the cycle property: for any cycle, an edge strictly heavier than all other edges of the cycle belongs to no MST.

*Solution.* Suppose an MST $T$ contains such an edge $e$. Removing $e$ splits $T$ into two components; the rest of the cycle is a path joining $e$'s endpoints, so some other cycle edge $f$ crosses between the two components. $T-e+f$ is a spanning tree lighter than $T$, contradicting minimality. (With ties, the conclusion becomes "some MST avoids $e$".) The same exchange underlies Kruskal's rejection of cycle-closing edges.

**Exercise 117.8.** A union–find structure uses union by size but no path compression. Show that `find` costs $O(\log n)$, and give a sequence of unions that attains depth $\log_2n$.

*Solution.* A node's depth grows only when its tree is attached under a tree at least as large, which at least doubles the size of its tree; sizes are at most $n$, so depth is at most $\log_2n$. Attaining it: union pairs of singletons, then pairs of the resulting size-2 trees, and so on (a binomial-tree construction); after $\log_2n$ rounds the deepest node is at depth $\log_2n$.

```python
def depth_after_binomial_unions(k):
    n = 2 ** k; parent = list(range(n)); size = [1] * n
    def find(x):
        d = 0
        while parent[x] != x: x = parent[x]; d += 1
        return x, d
    step = 1
    while step < n:
        for i in range(0, n, 2 * step):
            a, _ = find(i); b, _ = find(i + step)
            if size[a] < size[b]: a, b = b, a
            parent[b] = a; size[a] += size[b]
        step *= 2
    return max(find(x)[1] for x in range(n))
assert [depth_after_binomial_unions(k) for k in range(1, 9)] == list(range(1, 9))
```

## Fundamentals and follow-up

### Disjoint sets and spanning trees

**Fundamentals.** Initially the sets are $\lbrace1\rbrace,\lbrace2\rbrace,\lbrace3\rbrace$. After joining 1 with 2, and then 2 with 3, how many components remain?

**Follow-up.** In a triangle, edges AB, BC and AC have weights 1, 2 and 4. Run Kruskal's algorithm and justify skipping the last edge.

### Worked solutions

**Fundamentals.** One component remains. The second operation connects the component containing 1 and 2 to the component containing 3.

**Follow-up.** Sorted order is AB, BC, AC. Select AB and BC because each joins different existing components. AC now connects vertices already joined by a path, so including it creates a cycle. Every spanning tree of the triangle uses two edges, and the selected two have the smallest total weight.

## Further reading

Robert Tarjan, "Efficiency of a good but not linear set union algorithm" (Journal of the ACM, 1975), and Robert Tarjan and Jan van Leeuwen, "Worst-case analysis of set union algorithms" (Journal of the ACM, 1984). Joseph Kruskal, "On the shortest spanning subtree of a graph and the traveling salesman problem" (Proceedings of the AMS, 1956). Robert Prim, "Shortest connection networks and some generalizations" (Bell System Technical Journal, 1957). Thomas Cormen et al., *Introduction to Algorithms* (4th edition, 2022), chapters 19 (disjoint sets) and 21 (minimum spanning trees). Jeff Erickson, *Algorithms* (2019), chapter 7.

**Primary course material (Appendix G).** [G01: Algorithms](source:G01); [G04: Competitive Programmer's Handbook](source:G04).
