# Advanced tree and graph algorithms: ancestors, decompositions, components, matching and flow

A project can be assigned to several reviewers, but each reviewer can take only one project. Filling the first available slot can strand a project that has fewer choices. Reassigning an earlier project may make room for both.

That kind of hidden dependency appears throughout this chapter. We will make the structure explicit, whether it is a path in a tree, a directed component, or an alternating chain of assignments that can be changed together.

## Euler tours: subtrees as intervals



Run a DFS from the root and record the time `tin[v]` when $v$ is entered and `tout[v]` when it is left, incrementing a counter only on entry. Then the subtree of $v$ consists of exactly the vertices $u$ with $\text{tin}[v]\le\text{tin}[u]< \text{tout}[v]$, because DFS enters all descendants of $v$ after entering $v$ and before leaving it, and enters no other vertex in that time. Listing vertices by entry time **flattens** the tree into an array in which every subtree is a contiguous interval. Consequences:

Three consequences follow. The **ancestor test** takes $O(1)$ time: $u$ is an ancestor of $v$ (or equal to it) if and only if $\text{tin}[u]\le\text{tin}[v]$ and $\text{tout}[v]\le\text{tout}[u]$. **Subtree sums with updates** become range queries: a Fenwick tree over the flattened array answers "sum of the values in the subtree of $v$" and "add to the value of $v$" in $O(\log n)$, and "add $x$ to every vertex of the subtree of $v$" is a range update. **Path-to-root sums** become prefix sums: adding $x$ at position `tin[v]` and $-x$ at position `tout[v]` makes the prefix sum up to `tin[u]` equal to the sum of the values of the ancestors of $u$ (including $u$), because exactly the ancestors' intervals contain `tin[u]`.

A second kind of Euler tour, which writes a vertex every time the DFS returns to it ($2n-1$ entries), is used for LCA below.

## Lowest common ancestors

The **lowest common ancestor** $\text{lca}(u,v)$ of two vertices in a rooted tree is the deepest vertex that is an ancestor of both. Distances follow from it: $d(u,v)=\text{depth}(u)+\text{depth}(v)-2\thinspace\text{depth}(\text{lca}(u,v))$, and the path from $u$ to $v$ goes up to the LCA and down. With one query, walking up from the deeper vertex is $O(n)$. With many queries, preprocessing pays off.

**Binary lifting.** Store `up[k][v]`, the ancestor $2^k$ levels above $v$ (or the root if that goes past it), computed by `up[k][v] = up[k-1][up[k-1][v]]` in $O(n\log n)$. To compute $\text{lca}(u,v)$: first lift the deeper vertex by the depth difference, decomposing the difference into powers of two (one jump per set bit); if the vertices are now equal, that is the LCA. Otherwise, for $k$ from the largest down to 0, if `up[k][u] != up[k][v]`, jump both. Invariant: $u$ and $v$ are at the same depth and below the LCA, and after the loop they are children of the LCA (every jump that would reach or pass the LCA makes the two ancestors equal and is refused, and the refused jumps sum to "one level less than the distance to the LCA"); the answer is `up[0][u]`. Each query is $O(\log n)$. The same table answers "the $k$-th ancestor of $v$" in $O(\log n)$, and storing the maximum edge weight along each jump answers "the maximum edge on the path from $u$ to $v$", which is what the minimax-path and "is this edge in some MST" questions of Chapter 117 require.

**Euler tour and range-minimum queries.** Record the vertex sequence of the full Euler tour ($2n-1$ entries) with their depths, and the first occurrence of each vertex. Between the first occurrences of $u$ and $v$, the tour visits the path between them and the subtrees hanging off it, and the shallowest vertex visited is the LCA. So $\text{lca}(u,v)$ is the minimum-depth entry in an interval: a sparse table (Chapter 124) answers it in $O(1)$ after $O(n\log n)$ preprocessing. **Tarjan's offline LCA** answers a batch of queries during one DFS with union–find, in nearly linear time; it is worth naming when queries are known in advance.

## Heavy–light decomposition

Binary lifting handles path *aggregates* only for static values. To support **updates** on vertices or edges together with path queries ("set the weight of edge $e$", "maximum weight on the path from $u$ to $v$"), heavy–light decomposition (HLD) cuts the tree into chains so that every root-to-vertex path crosses $O(\log n)$ chains, and lays each chain out contiguously in an array managed by a segment tree.

For each vertex, the **heavy child** is the child with the largest subtree; the edge to it is heavy and the other child edges are light. Heavy edges form vertex-disjoint **chains**. *Claim:* any root-to-vertex path contains at most $\log_2n$ light edges. *Proof:* crossing a light edge from $p$ to child $c$ means $c$'s subtree is not the largest among $p$'s children, so $\text{size}(c)\le\text{size}(p)/2$; the subtree size at least halves at each light edge, and it starts at $n$. Laying out vertices by a DFS that visits the heavy child first makes each chain a contiguous interval of positions. A path query between $u$ and $v$ repeatedly takes the vertex whose chain head is deeper, queries the interval from its chain head to it, and jumps to the parent of the chain head, until both are on the same chain; then it queries the interval between them. There are $O(\log n)$ intervals, each an $O(\log n)$ segment-tree query: $O(\log^2n)$ per path query or update. Subtree queries still work because the heavy-first DFS order is also an Euler-tour order.

## Centroid decomposition

A **centroid** of a tree is a vertex whose removal leaves components of size at most $n/2$. Every tree has one: start anywhere and move to a neighbour whose component (when the current vertex is removed) has more than $n/2$ vertices; there is at most one such neighbour, the walk cannot return, and it stops at a centroid. **Centroid decomposition** removes a centroid, recurses on each component, and links the components' centroids as children in a "centroid tree" of depth $O(\log n)$. Every path in the original tree passes through the centroid of the smallest component containing both endpoints, so **path counting** problems (the number of pairs at distance exactly $k$, or at most $k$) are solved by counting, for each centroid, the paths through it (combining depth counts of its components, subtracting pairs within the same component), for $O(n\log n)$ or $O(n\log^2n)$ total. A second classic use answers "distance from $v$ to the nearest marked vertex" under marking updates, by storing at each centroid the best distance to a marked vertex in its component and walking up the $O(\log n)$ centroid ancestors of $v$. Centroid decomposition is a competitive-programming technique; at most firms naming it and explaining why depth is logarithmic is sufficient.

## Depth-first search with low-link values

Many structural properties of graphs follow from a single DFS that records discovery times. For an undirected graph, DFS classifies edges as **tree edges** and **back edges** (to an ancestor); there are no cross edges, because a vertex reachable from the current one is discovered before the DFS leaves it. Define

```math
\text{low}(v)=\min\Big(\text{tin}(v),\ \min_{\text{back edges }(w,x),\ w\text{ in subtree}(v)}\text{tin}(x)\Big),
```

the earliest discovery time reachable from $v$'s subtree using one back edge. It is computed in the same DFS: $\text{low}(v)$ is the minimum of $\text{tin}(v)$, the times of $v$'s back-edge neighbours, and the low values of its children.

**Bridges.** A tree edge $(p,c)$ is a **bridge** (its removal disconnects the graph) if and only if $\text{low}(c)>\text{tin}(p)$. *Proof.* If some back edge from $c$'s subtree reaches $p$ or above, then removing $(p,c)$ leaves the subtree connected to the rest through that back edge. Conversely, if no back edge from the subtree reaches $p$ or above, every edge leaving the subtree is the tree edge $(p,c)$ (there are no cross edges), so its removal disconnects the subtree. Back edges are never bridges, since they lie on a cycle. With parallel edges, the DFS must skip only the specific edge it arrived by (track the edge identifier, not the parent vertex), or a doubled edge will be wrongly reported as a bridge.

**Articulation points.** A non-root vertex $p$ is an articulation point (cut vertex) if it has a child $c$ with $\text{low}(c)\ge\text{tin}(p)$: no back edge from $c$'s subtree climbs above $p$, so removing $p$ separates that subtree. The root is an articulation point if and only if it has at least two DFS children (any edge between their subtrees would have made one a descendant of the other). Maximal sets of edges with no articulation point between them are the **biconnected components**, found by keeping a stack of edges during the DFS.

These answer infrastructure questions directly: "which network links are critical" (bridges), "which servers' failure disconnects the network" (articulation points). The LeetCode problem "critical connections in a network" is the bridge algorithm.

### Practice with parallel edges

Vertices 0 and 1 are connected by two roads with different identifiers. One more road connects 1 and 2. Either parallel road can be removed while all vertices remain connected. The road from 1 to 2 is a bridge, and vertex 1 is an articulation point. If DFS reaches vertex 1 from vertex 0, it skips the arrival edge. The other edge to vertex 0 is still visible and sets $\mathrm{low}(1)=\mathrm{tin}(0)$ after the subtree is processed. This equality is why the arrival edge does not satisfy the strict bridge test. Skipping every edge to the parent vertex would incorrectly classify it as a bridge.

## Strongly connected components

In a directed graph, $u$ and $v$ are **strongly connected** if each is reachable from the other; the equivalence classes are the **strongly connected components** (SCCs). Contracting each SCC to a vertex gives the **condensation**, which is a DAG (a cycle among components would merge them). Many directed-graph problems become DAG problems on the condensation: the minimum number of edges to add to make a graph strongly connected (for a condensation with more than one vertex, $`\max(\#\text{sources},\#\text{sinks})`$), whether all vertices can be reached from one vertex (exactly one source component), and longest paths with cycles collapsed.

**Kosaraju's algorithm.** First DFS on $G$, recording vertices in order of finishing time. Then DFS on the reversed graph $G^R$, taking start vertices in decreasing finishing time; each DFS tree of the second pass is one SCC. *Why.* For two components $C$ and $C'$ with an edge from $C$ to $C'$ in $G$, the latest finishing time in $C$ exceeds the latest in $C'$ (if the first pass enters $C$ first, it reaches all of $C'$ before finishing $C$; if it enters $C'$ first, it finishes $C'$ before ever reaching $C$, which is not reachable from $C'$). So the second pass starts in a component that is a source of the condensation of $G$, which is a sink in $G^R$, and its DFS in $G^R$ cannot leave the component. Removing it and repeating the argument proves the claim. $O(V+E)$.

**Tarjan's algorithm** finds SCCs in one DFS with a stack: each vertex gets `tin` and `low`, where `low` here considers only edges to vertices still on the stack; a vertex with `low[v] == tin[v]` is the root of an SCC, and the vertices above it on the stack form the component. It emits components in reverse topological order of the condensation. Both algorithms need an iterative DFS in Python for large graphs (Chapter 116).

## 2-SAT

A **2-SAT** instance is a conjunction of clauses, each the OR of two literals ($x_i$ or $\lnot x_i$). It is solvable in linear time, unlike 3-SAT. Build the **implication graph**: a vertex for each literal, and for each clause $(a\lor b)$ the edges $\lnot a\to b$ and $\lnot b\to a$ (if $a$ is false, $b$ must be true, and vice versa). The instance is unsatisfiable if and only if some variable $x$ has $x$ and $\lnot x$ in the same SCC (each implies the other, so neither value is consistent). Otherwise, assign $x$ true if the component of $x$ comes after the component of $\lnot x$ in a topological order of the condensation (with Tarjan's numbering, if $x$'s component index is smaller). *Why the assignment is consistent:* the graph is **skew-symmetric** (an edge $a\to b$ implies the edge $\lnot b\to\lnot a$), and choosing for each variable the literal later in topological order never makes a true literal imply a false one. 2-SAT models problems with pairwise exclusions and binary choices: "each of $n$ teams plays at home or away, with constraints on pairs", "place one of two labels for each point without overlap", and scheduling with "at least one of these two" constraints.

## Network flow

A **flow network** is a directed graph with a capacity $c(u,v)\ge0$ on each edge, a source $s$ and a sink $t$. A **flow** assigns $f(u,v)$ with $0\le f(u,v)\le c(u,v)$ such that, at every vertex other than $s$ and $t$, inflow equals outflow (conservation). The **value** is the net flow out of $s$. The maximum-flow problem asks for the largest value.

![Matching primal and cut certificates prove a flow optimum.](../diagrams/dsa-flow-cut.svg)

**Residual graph.** For a flow $f$, the residual capacity of $(u,v)$ is $c(u,v)-f(u,v)$ (room to push more) and of the reverse edge $(v,u)$ is $f(u,v)$ (room to cancel). An **augmenting path** is an $s$–$`t`$ path in the residual graph with positive capacities; pushing the bottleneck amount along it increases the flow value and keeps the flow feasible. Reverse edges are essential: they let a later path redirect flow that an earlier path sent the wrong way, which is why a greedy "find any path and saturate it" without reverse edges can get stuck below the maximum.

**Cuts and the max-flow min-cut theorem.** An $s$–$`t`$ **cut** $(S,T)$ partitions the vertices with $s\in S$, $t\in T$; its capacity is the sum of capacities of edges from $S$ to $T$. For any flow and any cut, the flow value equals the net flow across the cut, which is at most the cut's capacity (weak duality). **Theorem.** The following are equivalent: (1) $f$ is a maximum flow; (2) the residual graph has no augmenting path; (3) the value of $f$ equals the capacity of some cut. *Proof of (2)⇒(3).* Let $S$ be the set of vertices reachable from $s$ in the residual graph; $t\notin S$. Every edge from $S$ to $T$ is saturated (otherwise its head would be reachable) and every edge from $T$ to $S$ carries zero flow (otherwise the reverse residual edge would make its tail reachable). So the net flow across $(S,T)$ equals its capacity, and the flow value equals the cut capacity. (3)⇒(1) follows from weak duality, and (1)⇒(2) because an augmenting path would increase the flow. The proof also gives an algorithm for the **minimum cut**: after computing a maximum flow, the vertices reachable from $s$ in the residual graph form the source side.

**Ford–Fulkerson** augments along any path; with integer capacities it terminates (each augmentation adds at least 1) with an **integral** maximum flow, which is the property that makes flow useful for combinatorial problems. Its running time depends on the flow value. **Edmonds–Karp** chooses shortest augmenting paths by BFS; the distance from $s$ to each vertex in the residual graph never decreases, and each edge can be the bottleneck $O(V)$ times, giving $O(VE)$ augmentations and $O(VE^2)$ time. **Dinic's algorithm** builds the BFS level graph and sends a **blocking flow** (augmenting along level-increasing paths with a DFS and per-vertex edge pointers, so that dead edges are not retried) per phase; there are at most $V$ phases, and $O(V^2E)$ time in general, $O(E\sqrt V)$ on unit-capacity bipartite graphs. Dinic's is the algorithm to implement when one is needed.

**Applications.** The skill is recognizing the reduction.

**Disjoint paths.** With unit capacities, the maximum number of edge-disjoint paths from $s$ to $t$ equals the minimum number of edges whose removal disconnects $t$ from $s$ (Menger's theorem, a special case of max-flow min-cut). For vertex-disjoint paths, each vertex is split into an "in" and an "out" vertex joined by a unit-capacity edge, so that at most one path passes through it.

**Matching and assignment with capacities.** Bipartite matching is a flow from a source to every left vertex, along the original edges from left to right, and from every right vertex to a sink, all with unit capacity; an integral maximum flow is a maximum matching. If workers have capacities and tasks have demands, the capacities move onto the source and sink edges, and feasibility is the question whether the maximum flow equals the total demand.

**Project selection (maximum-weight closure).** Projects have profits, possibly negative, and prerequisites; we want a set closed under prerequisites with maximum total profit. Connect $s$ to each profitable project with capacity equal to its profit, each costly project to $t$ with capacity equal to its cost, and add prerequisite edges with infinite capacity. The maximum profit is the sum of the positive profits minus the minimum cut. The infinite edges ensure that no finite cut takes a project without its prerequisites, and a cut's capacity counts exactly the profits forgone plus the costs paid. Image segmentation and other binary labelling problems with pairwise penalties reduce to minimum cuts in the same way.

## Bipartite matching

A **matching** is a set of edges with no shared vertex. In a bipartite graph, a maximum matching can be found by augmenting paths directly, without building a flow network: an **augmenting path** alternates between non-matching and matching edges and starts and ends at unmatched vertices; flipping it increases the matching by one. **Berge's theorem**: a matching is maximum if and only if no augmenting path exists. **Kuhn's algorithm** tries, for each left vertex, a DFS for an augmenting path, in $O(VE)$; it is short:

```python
# fragment
def try_kuhn(u, seen):
    for v in adj[u]:
        if v not in seen:
            seen.add(v)
            if match_right.get(v) is None or try_kuhn(match_right[v], seen):
                match_right[v] = u
                return True
    return False
```

**Hopcroft–Karp** finds a maximal set of shortest vertex-disjoint augmenting paths per phase, with $O(\sqrt V)$ phases, for $O(E\sqrt V)$. **König's theorem**: in a bipartite graph, the size of a maximum matching equals the size of a minimum **vertex cover** (a set of vertices touching every edge); the cover is constructed from the residual reachability after the matching. Matching models "assign each job to a qualified worker", "pair students to projects", "place the maximum number of non-attacking rooks on allowed squares" (rows to columns), and "minimum path cover of a DAG" (which equals $V$ minus the maximum matching between out-copies and in-copies of vertices).

### Make room by moving an earlier assignment

Project A can go to reviewer X or Y. Project B can go only to X. Start with A assigned to X. Project B wants X, so try moving the current occupant A. Reviewer Y is free and can take A. Move A to Y, then give X to B. The total rises from one assignment to two.

Draw the path B → X → A → Y. The edge from B to X is unused. The step from X back to A follows an existing match in reverse. The step from A to Y is unused. This is an augmenting path: its edges alternate between unused and used, and it starts and ends at unmatched vertices. Along the path, remove the old match A–X and add B–X and A–Y. There is one more newly used edge than removed edge. Interior vertices exchange one match for one match, and each endpoint gains a match.

The search marks reviewers already considered in this attempt so it cannot cycle between matched pairs. Start with a fresh set for the next unmatched project, since earlier searches may have changed the assignments. If the requirements include prices or preferences, state the objective before choosing the algorithm. The example maximizes the number of assignments. [Princeton Algorithms, augmenting-path matching](https://algs4.cs.princeton.edu/code/edu/princeton/cs/algs4/BipartiteMatching.java.html)

## Minimum-cost flow and the assignment problem

When edges also have **costs** per unit of flow, the **minimum-cost flow** problem asks for a flow of a given value (or a maximum flow) of minimum total cost. The **successive shortest paths** algorithm repeatedly augments along a cheapest $s$–$`t`$ path in the residual graph, where a reverse residual edge has the negated cost (cancelling flow refunds its cost). Optimality follows from the fact that a flow is minimum-cost for its value if and only if its residual graph has no negative-cost cycle, and augmenting along a shortest path preserves that property. Shortest paths with negative residual costs need Bellman–Ford, or Dijkstra with **potentials** (Johnson's reweighting): with $\pi(v)$ the previous distances, the reduced costs $c(u,v)+\pi(u)-\pi(v)$ are non-negative on residual edges.

The **assignment problem** (match $n$ workers to $n$ jobs minimizing total cost) is the min-cost perfect matching in a complete bipartite graph. The **Hungarian algorithm** solves it in $O(n^3)$ by maintaining dual potentials $u_i$, $v_j$ with $u_i+v_j\le c_{ij}$ and growing a matching on the "tight" edges (where equality holds); when no augmenting path exists among tight edges, it adjusts the potentials by the minimum slack, creating a new tight edge. The duality is the LP duality of the assignment polytope, whose vertices are integral (permutation matrices). For interviews, the expected knowledge is: bitmask DP for $n\le20$ (Chapter 120), min-cost flow or the Hungarian algorithm for larger $n$, and `scipy.optimize.linear_sum_assignment` in practice. The ride-matching design of Chapter 100 uses exactly this.
## Theory of flows, matchings and cuts

The sections above prove the max-flow min-cut theorem and give the reductions. This section proves the running-time bounds that make augmenting-path algorithms polynomial, derives the classical matching theorems (Hall, König, Dilworth) from max-flow min-cut, proves the optimality of the Hungarian algorithm by duality, proves Karger's randomised minimum-cut algorithm and the correctness of the 2-SAT algorithm, and states where maximum flow stands in 2026.

### Why shortest augmenting paths are polynomial

Ford–Fulkerson with arbitrary augmenting paths may need as many augmentations as the flow value, and with irrational capacities it may not terminate. **Edmonds and Karp** (1972) choose a shortest augmenting path (fewest edges), found by BFS, and this alone bounds the number of augmentations by $O(VE)$.

*Lemma (monotone distances).* Let $d(v)$ be the BFS distance from $s$ to $v$ in the residual graph. Augmenting along a shortest path never decreases any $d(v)$. *Proof.* Augmentation removes the saturated edges of the path and may add reverse edges $(v,u)$ for path edges $(u,v)$, which satisfy $d(v)=d(u)+1$. A new edge therefore goes from a vertex at distance $d(u)+1$ to one at $d(u)$, backwards in the BFS layering, and cannot create a shortcut; edges that disappear cannot shorten anything. So every residual path still needs at least as many edges as before. $\square$

*Theorem.* Edmonds–Karp performs at most $VE/2$ augmentations, so it runs in $O(VE^2)$. *Proof.* Each augmentation saturates at least one **critical** edge $(u,v)$ of its path, with $d(v)=d(u)+1$ at that time. Before $(u,v)$ can be critical again, flow must be pushed back along $(v,u)$, which requires $(v,u)$ on a shortest path, so $d'(u)=d'(v)+1\ge d(v)+1=d(u)+2$ by the lemma. Each time an edge is critical, the distance of its tail has grown by at least 2, and distances are at most $V$, so each of the $E$ edges (counting a pair of opposite residual edges together) is critical at most $V/2$ times. $\square$

**Dinic's algorithm** (1970) augments along *all* shortest paths at once: it builds the BFS level graph, finds a **blocking flow** in it (a flow that saturates some edge of every $s$–$`t`$ path in the level graph) by repeated depth-first searches that advance a per-vertex pointer, and repeats. After a blocking flow, every remaining shortest path in the old level graph is broken, so $d(t)$ strictly increases, and there are at most $V-1$ phases; a blocking flow costs $O(VE)$, giving $O(V^2E)$. On unit-capacity networks, two counting arguments (Even and Tarjan, 1975) bound the phases by $O(\sqrt E)$, and for bipartite matching by $O(\sqrt V)$: after $\sqrt V$ phases every augmenting path has length above $\sqrt V$, the remaining flow decomposes into vertex-disjoint augmenting paths, and at most $\sqrt V$ of them fit. This gives the $O(E\sqrt V)$ of Hopcroft–Karp.

### Matching theorems from max-flow min-cut

**König's theorem.** In a bipartite graph, the size of a maximum matching equals the size of a minimum vertex cover. *Proof.* In the unit network $s\to L\to R\to t$, give the middle edges infinite capacity. A minimum cut $(S,T)$ has finite capacity, so it cuts no middle edge, and the vertices $C=(L\cap T)\cup(R\cap S)$ form a vertex cover: an edge $(l,r)$ with $l\in L\cap S$ and $r\in R\cap T$ would be a cut middle edge. The cut's capacity is $\vert L\cap T\vert+\vert R\cap S\vert=\vert C\vert$, and by max-flow min-cut it equals the maximum matching. Conversely every cover is at least every matching, since matching edges are disjoint and each needs a cover vertex. $\square$ The residual graph after the flow constructs the cover: $S$ is the set of vertices reachable from $s$.

**Hall's theorem.** A bipartite graph has a matching that saturates $L$ if and only if $\vert N(A)\vert\ge\vert A\vert$ for every $A\subseteq L$. Necessity is clear. For sufficiency, a minimum vertex cover $C$ has size at least $\vert L\vert$: the vertices $A=L\setminus C$ have all their neighbours in $C\cap R$, so $\vert C\vert=\vert L\vert-\vert A\vert+\vert C\cap R\vert\ge\vert L\vert-\vert A\vert+\vert N(A)\vert\ge\vert L\vert$, and König gives a matching of that size.

**Dilworth's theorem.** In a finite partial order, the minimum number of chains covering all elements equals the maximum size of an antichain. The cover side reduces to matching: split each element $x$ into $x_\text{out}$ and $x_\text{in}$ and join $x_\text{out}$ to $y_\text{in}$ when $x< y$. A matching of size $k$ links elements into chains (each matched edge from $x$ to $y$ places $y$ right after $x$ in a chain), so $n-k$ chains cover the order, and a maximum matching gives a minimum chain cover. The equality with the largest antichain follows from König's theorem applied to this graph. The theorem is the dual of Mirsky's (Chapter 119), and it solves "minimum number of paths covering a DAG" and scheduling problems with precedence.

```python
import itertools, math, random
from collections import deque

def t125_flow_network(n, arcs):
    cap = [[0] * n for _ in range(n)]
    for u, v, c in arcs:
        cap[u][v] += c
    return cap

def t125_edmonds_karp(n, arcs, s, t):
    cap, flow, augmentations = t125_flow_network(n, arcs), 0, 0
    while True:
        parent = [-1] * n
        parent[s] = s
        queue = deque([s])
        while queue and parent[t] == -1:
            u = queue.popleft()
            for v in range(n):
                if parent[v] == -1 and cap[u][v] > 0:
                    parent[v] = u
                    queue.append(v)
        if parent[t] == -1:
            return flow, augmentations, [v for v in range(n) if parent[v] != -1]   # min-cut side S
        bottleneck, v = math.inf, t
        while v != s:
            bottleneck = min(bottleneck, cap[parent[v]][v]); v = parent[v]
        v = t
        while v != s:
            cap[parent[v]][v] -= bottleneck; cap[v][parent[v]] += bottleneck; v = parent[v]
        flow += bottleneck
        augmentations += 1

def t125_dinic_phases(n, arcs, s, t):
    cap, flow, phases = t125_flow_network(n, arcs), 0, 0
    while True:
        level = [-1] * n
        level[s] = 0
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for v in range(n):
                if level[v] < 0 and cap[u][v] > 0:
                    level[v] = level[u] + 1; queue.append(v)
        if level[t] < 0:
            return flow, phases
        phases += 1
        nxt = [0] * n
        def push(u, f):
            if u == t:
                return f
            while nxt[u] < n:
                v = nxt[u]
                if cap[u][v] > 0 and level[v] == level[u] + 1:
                    got = push(v, min(f, cap[u][v]))
                    if got:
                        cap[u][v] -= got; cap[v][u] += got
                        return got
                nxt[u] += 1
            return 0
        while True:
            f = push(s, math.inf)
            if not f:
                break
            flow += f

t125_rng = random.Random(125)
t125_worst_ratio = 0
for _ in range(150):
    n = t125_rng.randint(2, 12)
    arcs = [(t125_rng.randrange(n), t125_rng.randrange(n), t125_rng.randint(1, 20)) for _ in range(t125_rng.randint(1, 40))]
    arcs = [(u, v, c) for u, v, c in arcs if u != v]
    flow, aug, S = t125_edmonds_karp(n, arcs, 0, n - 1)
    assert flow == sum(c for u, v, c in arcs if u in S and v not in S)              # max flow = cut capacity
    assert flow == t125_dinic_phases(n, arcs, 0, n - 1)[0]
    E = len({(u, v) for u, v, _ in arcs})
    if n >= 5 and E:
        t125_worst_ratio = max(t125_worst_ratio, aug / (n * E / 2))
print(f'Edmonds-Karp and Dinic agree on 150 random networks; flow equals the residual cut; '
      f'augmentations on networks of 5 or more vertices reached at most {t125_worst_ratio:.3f} of the VE/2 bound')
for t125_side in (50, 200):
    left, right = range(1, t125_side + 1), range(t125_side + 1, 2 * t125_side + 1)
    sink = 2 * t125_side + 1
    arcs = [(0, u, 1) for u in left] + [(v, sink, 1) for v in right] + \
           [(u, v, 1) for u in left for v in right if t125_rng.random() < 3 / t125_side]
    flow, phases = t125_dinic_phases(sink + 1, arcs, 0, sink)
    print(f'unit bipartite graph with {2 * t125_side} vertices: matching {flow}, Dinic phases {phases} '
          f'(2 sqrt(V) = {2 * math.sqrt(2 * t125_side + 2):.0f})')
def t125_max_matching(adj, n_left):
    match_r = {}
    def augment(u, seen):
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                if v not in match_r or augment(match_r[v], seen):
                    match_r[v] = u
                    return True
        return False
    return sum(augment(u, set()) for u in range(n_left))

# Left side A, B and right side X, Y.
assert t125_max_matching([[0, 1], [0]], 2) == 2
assert t125_max_matching([[0], [0]], 2) == 1

for _ in range(200):                                   # Dilworth: minimum chain cover = n - maximum matching
    n = t125_rng.randint(1, 7)
    points = [(t125_rng.randint(0, 4), t125_rng.randint(0, 4)) for _ in range(n)]
    less = lambda a, b: points[a] != points[b] and points[a][0] <= points[b][0] and points[a][1] <= points[b][1] and a != b
    order = lambda a, b: less(a, b) or (points[a] == points[b] and a < b)          # break ties into a partial order
    adj = {u: [v for v in range(n) if order(u, v)] for u in range(n)}
    cover = n - t125_max_matching(adj, n)
    antichain = max(len(c) for k in range(n + 1) for c in itertools.combinations(range(n), k)
                    if not any(order(a, b) or order(b, a) for a, b in itertools.combinations(c, 2)))
    assert cover == antichain
print("Dilworth: minimum chain cover by matching equals the largest antichain on 200 random posets")
```

Edmonds–Karp and Dinic compute the same maximum flow on 150 random networks, and the flow equals the capacity of the cut formed by the vertices reachable in the final residual graph. On networks with five or more vertices, the augmentation count never exceeded 15% of the $VE/2$ bound, which is a worst case. On random unit-capacity bipartite graphs with 100 and 400 vertices, Dinic's algorithm needed only 4 and 7 phases, well below $2\sqrt V$. The minimum chain cover computed by matching equals the largest antichain, found by brute force, on 200 random partial orders.

### The Hungarian algorithm is optimal: duality

The assignment problem is the linear program of minimising $\sum_{ij}c_{ij}x_{ij}$ over doubly stochastic $x$; its dual maximises $\sum_iu_i+\sum_jv_j$ subject to $u_i+v_j\le c_{ij}$. For any perfect matching $M$ and feasible duals, $\sum_{(i,j)\in M}c_{ij}\ge\sum_{(i,j)\in M}(u_i+v_j)=\sum_iu_i+\sum_jv_j$ (weak duality). The Hungarian algorithm maintains feasible duals and a matching that uses only **tight** edges ($u_i+v_j=c_{ij}$), growing the matching by augmenting paths of tight edges and, when none exists, changing the duals by the smallest slack $\delta$ on the boundary of the search tree, which keeps feasibility and makes at least one new edge tight. When the matching is perfect, every matched edge is tight, so its cost equals the dual objective, and by weak duality it is optimal: **complementary slackness** is the certificate. With the successive-shortest-path implementation, each of $n$ phases costs $O(n^2)$, so $O(n^3)$ in total. The duals are potentials in the sense of Johnson's algorithm (Chapter 116): the reduced costs $c_{ij}-u_i-v_j$ are non-negative, which is why Dijkstra's algorithm can find the augmenting paths, and the same mechanism drives min-cost flow by successive shortest paths.

### Global minimum cut: Karger's contraction

A **global minimum cut** of an undirected graph splits its vertices into two non-empty parts with the fewest crossing edges. It can be found by $V-1$ max-flow computations, or deterministically by Stoer–Wagner in $O(VE+V^2\log V)$. **Karger's algorithm** (1993) is a few lines: repeatedly pick a uniformly random edge and contract it (merge its endpoints, keeping parallel edges and deleting loops) until two vertices remain, and return the edges between them.

*Theorem.* A run returns a particular minimum cut $C$ with probability at least $2/(n(n-1))$. *Proof.* Let $k=\vert C\vert$. Every vertex has degree at least $k$ (otherwise its edges would form a smaller cut), so a graph with $m$ vertices has at least $mk/2$ edges, and the probability that a random edge belongs to $C$ is at most $2/m$. The run returns $C$ if no edge of $C$ is contracted in the $n-2$ steps, which happens with probability at least

```math
\prod_{m=3}^{n}\Big(1-\frac2m\Big)=\prod_{m=3}^{n}\frac{m-2}{m}=\frac{2}{n(n-1)}.\qquad\square
```

Repeating $\binom n2\ln n$ times and keeping the smallest cut fails with probability at most $1/n$. The theorem also bounds the number of minimum cuts by $\binom n2$, since the events of returning different cuts are disjoint, and a cycle on $n$ vertices has exactly that many, so the bound is tight. Karger and Stein's recursive variant raises the success probability to $\Omega(1/\log n)$ per run, for $O(n^2\log^3n)$ total.

```python
def t125_assignment(cost):
    """Hungarian method with potentials (successive shortest augmenting paths), O(n^3)."""
    n = len(cost)
    INF = math.inf
    u, v, p, way = [0] * (n + 1), [0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [INF] * (n + 1), [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
    assign = {p[j] - 1: j - 1 for j in range(1, n + 1)}
    total = sum(cost[i][assign[i]] for i in range(n))
    for i in range(n):                                       # dual feasibility and complementary slackness
        for j in range(n):
            assert u[i + 1] + v[j + 1] <= cost[i][j] + 1e-9
        assert abs(u[i + 1] + v[assign[i] + 1] - cost[i][assign[i]]) < 1e-9
    return total, sum(u[1:]) + sum(v[1:])

for _ in range(100):
    n = t125_rng.randint(1, 6)
    cost = [[t125_rng.randint(-10, 30) for _ in range(n)] for _ in range(n)]
    total, dual = t125_assignment(cost)
    brute = min(sum(cost[i][perm[i]] for i in range(n)) for perm in itertools.permutations(range(n)))
    assert total == brute == dual
print('Hungarian: assignment cost equals brute force and the dual objective (zero duality gap) on 100 matrices')
def t125_karger_once(n, edges, rng):
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    components = n
    order = edges[:]
    rng.shuffle(order)                     # contracting edges in random order = Karger's process
    for u, v in order:
        if components == 2:
            break
        a, b = find(u), find(v)
        if a != b:
            parent[a] = b; components -= 1
    side = frozenset(x for x in range(n) if find(x) == find(0))
    return sum(find(u) != find(v) for u, v in edges), side

def t125_min_cut_brute(n, edges):
    return min(sum((mask >> u & 1) != (mask >> v & 1) for u, v in edges) for mask in range(1, (1 << n) - 1))

for t125_n in (6, 10, 14):
    while True:
        edges = [(u, v) for u in range(t125_n) for v in range(u + 1, t125_n) if t125_rng.random() < 0.4]
        if len(edges) >= t125_n and t125_min_cut_brute(t125_n, edges) > 0:
            break
    best = t125_min_cut_brute(t125_n, edges)
    trials = 3000
    hits = sum(t125_karger_once(t125_n, edges, t125_rng)[0] == best for _ in range(trials))
    print(f'Karger, n={t125_n}: one contraction run finds the minimum cut ({best}) in {hits / trials:.3f} of runs; '
          f'guarantee 2/(n(n-1)) = {2 / (t125_n * (t125_n - 1)):.3f}')
    assert hits / trials >= 2 / (t125_n * (t125_n - 1))
t125_cycle_n = 8                                       # a cycle has n(n-1)/2 minimum cuts: the bound is tight for each
t125_cycle = [(i, (i + 1) % t125_cycle_n) for i in range(t125_cycle_n)]
t125_hits = sum(t125_karger_once(t125_cycle_n, t125_cycle, t125_rng)[1] == frozenset({0, 5, 6, 7}) for _ in range(20000))
print(f'cycle on 8 vertices: one particular minimum cut found in {t125_hits / 20000:.4f} of 20,000 runs; '
      f'2/(n(n-1)) = {2 / 56:.4f}')
```

On random graphs, one contraction run finds a minimum cut far more often than the guarantee (0.81, 0.43 and 0.47 of runs for 6, 10 and 14 vertices, against 0.067, 0.022 and 0.011), because such graphs have a vertex of minimum degree that is rarely touched. On a cycle of 8 vertices, where the bound is tight, a particular minimum cut is returned in 3.68% of 20,000 runs, against $`2/(n(n-1))=3.57\%`$. Hungarian assignments equal the brute-force optimum and the dual objective on every random matrix, with dual feasibility and complementary slackness asserted.

### 2-SAT, proved

In the implication graph, a clause $a\lor b$ gives the edges $\lnot a\to b$ and $\lnot b\to a$, and the graph is **skew-symmetric**: there is a path from $x$ to $y$ if and only if there is one from $\lnot y$ to $\lnot x$. *Theorem.* The formula is satisfiable if and only if no variable $x$ has $x$ and $\lnot x$ in the same strongly connected component. *Necessity:* paths are chains of implications, so a component containing both forces $x\Rightarrow\lnot x$ and $\lnot x\Rightarrow x$, a contradiction. *Sufficiency:* order the components topologically, and set each variable to true if the component of $x$ comes after that of $\lnot x$. Suppose a clause $a\lor b$ is violated, so $a$ and $b$ are both false: the component of $\lnot a$ comes after that of $a$, and that of $\lnot b$ after that of $b$. The edge $\lnot a\to b$ puts $b$ at or after $\lnot a$, and the edge $\lnot b\to a$ puts $a$ at or after $\lnot b$; chaining, $a$ is at or after $\lnot b$, which is after $b$, which is at or after $\lnot a$, which is after $a$: a contradiction. $\square$ Tarjan's algorithm numbers components in reverse topological order, so the rule becomes: set $x$ true when its component number is smaller than that of $\lnot x$.

```python
def t125_two_sat(n, clauses):
    """Literals are +i / -i for variable i in 1..n. Returns an assignment or None."""
    node = lambda lit: 2 * (abs(lit) - 1) + (lit < 0)
    graph = [[] for _ in range(2 * n)]
    for a, b in clauses:                           # (a or b): not a -> b, not b -> a
        graph[node(-a)].append(node(b)); graph[node(-b)].append(node(a))
    index, low, on_stack, stack, comp, counter = [None] * (2 * n), [0] * (2 * n), [False] * (2 * n), [], [None] * (2 * n), [0, 0]
    def strongconnect(v):
        index[v] = low[v] = counter[0]; counter[0] += 1
        stack.append(v); on_stack[v] = True
        for w in graph[v]:
            if index[w] is None:
                strongconnect(w); low[v] = min(low[v], low[w])
            elif on_stack[w]:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            while True:
                w = stack.pop(); on_stack[w] = False; comp[w] = counter[1]
                if w == v:
                    break
            counter[1] += 1
    for v in range(2 * n):
        if index[v] is None:
            strongconnect(v)
    if any(comp[2 * i] == comp[2 * i + 1] for i in range(n)):
        return None
    # Tarjan numbers components in reverse topological order: take x true if comp[x] < comp[not x]
    return [comp[2 * i] < comp[2 * i + 1] for i in range(n)]

for _ in range(500):
    n = t125_rng.randint(1, 7)
    clauses = [(t125_rng.choice([-1, 1]) * t125_rng.randint(1, n), t125_rng.choice([-1, 1]) * t125_rng.randint(1, n))
               for _ in range(t125_rng.randint(1, 3 * n))]
    sat = lambda assign: all(any((lit > 0) == assign[abs(lit) - 1] for lit in clause) for clause in clauses)
    brute = any(sat(a) for a in itertools.product([False, True], repeat=n))
    got = t125_two_sat(n, clauses)
    assert (got is not None) == brute and (got is None or sat(got))
print('2-SAT via strongly connected components agrees with brute force on 500 random formulas')
```

The SCC-based solver agrees with brute force on satisfiability for 500 random formulas, and every assignment it returns satisfies its formula.

### Maximum flow in 2026

For decades the best maximum-flow algorithms were combinatorial, with push–relabel (Goldberg and Tarjan, 1988) the practical standard and bounds near $O(VE)$ (Orlin, 2013). Chen, Kyng, Liu, Peng, Probst Gutenberg and Sachdeva (FOCS 2022) gave an algorithm for maximum flow and minimum-cost flow with integer capacities in **almost-linear time**, $E^{1+o(1)}$, using interior-point methods with dynamic data structures, and later work made it deterministic. These algorithms are not practical implementations, but they change the answer to "what is the complexity of max flow?": essentially linear. For interviews, Dinic's algorithm with the bounds above remains the right tool.


## Implementation laboratory

The laboratory implements each algorithm and checks it against `networkx` (version 3.2) or `scipy` on random graphs and trees, or against brute force where the reference library does not apply.

```python
import random, itertools, sys, math
from collections import defaultdict, deque
import networkx as nx
from scipy.optimize import linear_sum_assignment
import numpy as np

rng = random.Random(125)
sys.setrecursionlimit(10000)

def random_tree(n):
    parent = [-1] + [rng.randrange(i) for i in range(1, n)]
    adj = [[] for _ in range(n)]
    for v in range(1, n):
        adj[parent[v]].append(v); adj[v].append(parent[v])
    return adj

def euler_and_lifting(adj, root=0):
    n = len(adj); LOG = max(1, n.bit_length())
    up = [[root] * n for _ in range(LOG)]; depth = [0] * n
    tin = [0] * n; tout = [0] * n; order = []; timer = 0
    stack = [(root, root, iter(adj[root]))]; tin[root] = 0; order.append(root); timer = 1
    while stack:
        v, p, it = stack[-1]
        nxt = next(it, None)
        if nxt is None:
            tout[v] = timer; stack.pop(); continue
        if nxt == p:
            continue
        up[0][nxt] = v; depth[nxt] = depth[v] + 1
        tin[nxt] = timer; timer += 1; order.append(nxt)
        stack.append((nxt, v, iter(adj[nxt])))
    for k in range(1, LOG):
        for v in range(n):
            up[k][v] = up[k - 1][up[k - 1][v]]
    return up, depth, tin, tout, order

def lca(up, depth, u, v):
    if depth[u] < depth[v]: u, v = v, u
    diff = depth[u] - depth[v]; k = 0
    while diff:
        if diff & 1: u = up[k][u]
        diff >>= 1; k += 1
    if u == v: return u
    for k in reversed(range(len(up))):
        if up[k][u] != up[k][v]:
            u, v = up[k][u], up[k][v]
    return up[0][u]

for _ in range(40):
    n = rng.randint(1, 120); adj = random_tree(n)
    up, depth, tin, tout, order = euler_and_lifting(adj)
    G = nx.Graph([(u, v) for u in range(n) for v in adj[u]]); G.add_nodes_from(range(n))
    T = nx.bfs_tree(G, 0)
    pairs = [(rng.randrange(n), rng.randrange(n)) for _ in range(60)]
    ref = dict(nx.tree_all_pairs_lowest_common_ancestor(T, root=0, pairs=pairs))
    for u, v in pairs:
        w = lca(up, depth, u, v)
        assert w == ref[(u, v)]
        assert depth[u] + depth[v] - 2 * depth[w] == nx.shortest_path_length(G, u, v)
    for v in range(n):                    # subtree = contiguous tin interval
        sub = {u for u in range(n) if tin[v] <= tin[u] < tout[v]}
        assert sub == {v} | nx.descendants(T, v)
print("Euler tour and binary-lifting LCA agree with networkx")
```

Heavy–light decomposition with a segment tree for path maxima under vertex updates, checked against walking the path explicitly; the number of chains crossed per query is recorded against the $\log_2n$ bound:

```python
class HLD:
    def __init__(self, adj, values, root=0):
        n = len(adj); self.parent = [-1] * n; self.depth = [0] * n; self.size = [1] * n
        order = []; stack = [root]; seen = [False] * n; seen[root] = True
        while stack:
            v = stack.pop(); order.append(v)
            for w in adj[v]:
                if not seen[w]:
                    seen[w] = True; self.parent[w] = v; self.depth[w] = self.depth[v] + 1; stack.append(w)
        for v in reversed(order):
            if self.parent[v] >= 0: self.size[self.parent[v]] += self.size[v]
        self.heavy = [-1] * n
        for v in order:
            kids = [w for w in adj[v] if w != self.parent[v]]
            if kids: self.heavy[v] = max(kids, key=lambda w: self.size[w])
        self.head = [0] * n; self.pos = [0] * n; cur = 0
        stack = [root]
        while stack:                            # heavy-first DFS order: chains are contiguous
            h = stack.pop(); v = h
            while v != -1:
                self.head[v] = h; self.pos[v] = cur; cur += 1
                for w in adj[v]:
                    if w != self.parent[v] and w != self.heavy[v]: stack.append(w)
                v = self.heavy[v]
        self.n = n; self.t = [float("-inf")] * (2 * n)
        for v in range(n): self.set(v, values[v])
    def set(self, v, x):
        i = self.pos[v] + self.n; self.t[i] = x; i >>= 1
        while i: self.t[i] = max(self.t[2 * i], self.t[2 * i + 1]); i >>= 1
    def _q(self, l, r):                         # max over positions [l, r]
        res = float("-inf"); l += self.n; r += self.n + 1
        while l < r:
            if l & 1: res = max(res, self.t[l]); l += 1
            if r & 1: r -= 1; res = max(res, self.t[r])
            l >>= 1; r >>= 1
        return res
    def path_max(self, u, v):
        res, chains = float("-inf"), 0
        while self.head[u] != self.head[v]:
            if self.depth[self.head[u]] < self.depth[self.head[v]]: u, v = v, u
            res = max(res, self._q(self.pos[self.head[u]], self.pos[u])); u = self.parent[self.head[u]]; chains += 1
        if self.depth[u] > self.depth[v]: u, v = v, u
        return max(res, self._q(self.pos[u], self.pos[v])), chains + 1

worst = 0
for _ in range(30):
    n = rng.randint(1, 300); adj = random_tree(n); vals = [rng.randint(-100, 100) for _ in range(n)]
    h = HLD(adj, vals)
    G = nx.Graph([(u, v) for u in range(n) for v in adj[u]]); G.add_nodes_from(range(n))
    for _ in range(100):
        if rng.random() < 0.3:
            v = rng.randrange(n); vals[v] = rng.randint(-100, 100); h.set(v, vals[v])
        u, v = rng.randrange(n), rng.randrange(n)
        got, chains = h.path_max(u, v)
        assert got == max(vals[x] for x in nx.shortest_path(G, u, v))
        light_bound = 2 * max(1, n).bit_length()           # at most log2(n) light edges per side
        assert chains <= light_bound + 1
        worst = max(worst, chains)
print("HLD path maxima agree with explicit paths; most chains crossed in one query:", worst)
```

Bridges, articulation points, strongly connected components (both algorithms), and 2-SAT against brute force:

```python
def bridges_and_cuts(n, edges):
    adj = [[] for _ in range(n)]
    for i, (u, v) in enumerate(edges):
        adj[u].append((v, i)); adj[v].append((u, i))
    tin = [-1] * n; low = [0] * n; timer = 0; bridges = set(); cuts = set()
    for root in range(n):
        if tin[root] != -1: continue
        tin[root] = low[root] = timer; timer += 1; children = 0
        stack = [(root, -1, iter(adj[root]))]
        while stack:
            v, pe, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                stack.pop()
                if stack:
                    p = stack[-1][0]; low[p] = min(low[p], low[v])
                    if low[v] > tin[p]: bridges.add(pe)
                    if low[v] >= tin[p] and p != root: cuts.add(p)
                continue
            w, ei = nxt
            if ei == pe: continue                       # skip only the arriving edge (parallel edges)
            if tin[w] == -1:
                tin[w] = low[w] = timer; timer += 1
                if v == root: children += 1
                stack.append((w, ei, iter(adj[w])))
            else:
                low[v] = min(low[v], tin[w])
        if children >= 2: cuts.add(root)
    return bridges, cuts

for _ in range(150):
    n = rng.randint(1, 14)
    edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(0, 2 * n))]
    edges = [(u, v) for u, v in edges if u != v]
    br, cu = bridges_and_cuts(n, edges)
    M = nx.MultiGraph(); M.add_nodes_from(range(n)); M.add_edges_from(edges)
    comps = nx.number_connected_components(M)
    for i in range(len(edges)):                          # brute force: remove each edge
        H = nx.MultiGraph(); H.add_nodes_from(range(n)); H.add_edges_from(e for j, e in enumerate(edges) if j != i)
        assert (i in br) == (nx.number_connected_components(H) > comps)
    for v in range(n):                                   # brute force: remove each vertex
        H = M.copy(); H.remove_node(v)
        is_cut = nx.number_connected_components(H) > comps - (1 if M.degree(v) == 0 else 0)
        assert (v in cu) == is_cut

def kosaraju(n, edges):
    g = [[] for _ in range(n)]; gr = [[] for _ in range(n)]
    for u, v in edges: g[u].append(v); gr[v].append(u)
    seen = [False] * n; order = []
    for s in range(n):
        if seen[s]: continue
        seen[s] = True; stack = [(s, iter(g[s]))]
        while stack:
            v, it = stack[-1]; w = next(it, None)
            if w is None: order.append(v); stack.pop()
            elif not seen[w]: seen[w] = True; stack.append((w, iter(g[w])))
    comp = [-1] * n; c = 0
    for s in reversed(order):
        if comp[s] != -1: continue
        comp[s] = c; stack = [s]
        while stack:
            v = stack.pop()
            for w in gr[v]:
                if comp[w] == -1: comp[w] = c; stack.append(w)
        c += 1
    return comp, c

def tarjan_scc(n, edges):
    g = [[] for _ in range(n)]
    for u, v in edges: g[u].append(v)
    index = [-1] * n; low = [0] * n; on = [False] * n; st = []; comp = [-1] * n; t = 0; c = 0
    for s in range(n):
        if index[s] != -1: continue
        index[s] = low[s] = t; t += 1; st.append(s); on[s] = True
        stack = [(s, iter(g[s]))]
        while stack:
            v, it = stack[-1]; w = next(it, None)
            if w is not None:
                if index[w] == -1:
                    index[w] = low[w] = t; t += 1; st.append(w); on[w] = True; stack.append((w, iter(g[w])))
                elif on[w]:
                    low[v] = min(low[v], index[w])
                continue
            stack.pop()
            if stack: low[stack[-1][0]] = min(low[stack[-1][0]], low[v])
            if low[v] == index[v]:
                while True:
                    x = st.pop(); on[x] = False; comp[x] = c
                    if x == v: break
                c += 1                                   # components emitted in reverse topological order
    return comp, c

def same_partition(comp, n, ref_sets):
    groups = defaultdict(set)
    for v in range(n): groups[comp[v]].add(v)
    return sorted(map(sorted, groups.values())) == sorted(map(sorted, ref_sets))

for _ in range(200):
    n = rng.randint(1, 25); edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(0, 3 * n))]
    D = nx.DiGraph(); D.add_nodes_from(range(n)); D.add_edges_from(edges)
    ref = list(nx.strongly_connected_components(D))
    ck, _ = kosaraju(n, edges); ct, _ = tarjan_scc(n, edges)
    assert same_partition(ck, n, ref) and same_partition(ct, n, ref)
    for u, v in edges:                                    # Tarjan numbering is reverse topological
        assert ct[u] >= ct[v]

def two_sat(nvars, clauses):
    """Literal 2i is x_i, 2i+1 is not x_i; clause (a, b) means a or b."""
    edges = []
    for a, b in clauses:
        edges.append((a ^ 1, b)); edges.append((b ^ 1, a))
    comp, _ = tarjan_scc(2 * nvars, edges)
    assign = []
    for i in range(nvars):
        if comp[2 * i] == comp[2 * i + 1]: return None
        assign.append(comp[2 * i] < comp[2 * i + 1])     # x_i true if its component comes later topologically
    return assign

for _ in range(400):
    nv = rng.randint(1, 6)
    cl = [(rng.randrange(2 * nv), rng.randrange(2 * nv)) for _ in range(rng.randint(0, 3 * nv))]
    sat = lambda asg: all((asg[a // 2] ^ (a & 1)) or (asg[b // 2] ^ (b & 1)) for a, b in cl)
    brute = any(sat(list(bits)) for bits in itertools.product([False, True], repeat=nv))
    res = two_sat(nv, cl)
    assert (res is not None) == brute and (res is None or sat(res))
print("bridges, articulation points, SCCs (Kosaraju, Tarjan) and 2-SAT pass")
```

Maximum flow with Dinic's algorithm, the minimum cut from residual reachability, bipartite matching (Kuhn), minimum-cost flow with successive shortest paths, and the assignment problem:

```python
class Dinic:
    def __init__(self, n):
        self.n = n; self.g = [[] for _ in range(n)]
    def add(self, u, v, c):
        self.g[u].append([v, c, len(self.g[v])]); self.g[v].append([u, 0, len(self.g[u]) - 1])
    def maxflow(self, s, t):
        flow = 0
        while True:
            level = [-1] * self.n; level[s] = 0; q = deque([s])
            while q:
                u = q.popleft()
                for v, c, _ in self.g[u]:
                    if c > 0 and level[v] < 0: level[v] = level[u] + 1; q.append(v)
            if level[t] < 0: return flow
            ptr = [0] * self.n
            def dfs(u, pushed):
                if u == t: return pushed
                while ptr[u] < len(self.g[u]):
                    e = self.g[u][ptr[u]]; v, c, rev = e
                    if c > 0 and level[v] == level[u] + 1:
                        d = dfs(v, min(pushed, c))
                        if d:
                            e[1] -= d; self.g[v][rev][1] += d; return d
                    ptr[u] += 1
                return 0
            while True:
                f = dfs(s, float("inf"))
                if not f: break
                flow += f
    def min_cut_side(self, s):
        seen = {s}; q = deque([s])
        while q:
            u = q.popleft()
            for v, c, _ in self.g[u]:
                if c > 0 and v not in seen: seen.add(v); q.append(v)
        return seen

for _ in range(150):
    n = rng.randint(2, 12); s, t = 0, n - 1
    caps = defaultdict(int)
    for _ in range(rng.randint(0, 4 * n)):
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v: caps[(u, v)] += rng.randint(1, 10)
    D = Dinic(n); G = nx.DiGraph(); G.add_nodes_from(range(n))
    for (u, v), c in caps.items(): D.add(u, v, c); G.add_edge(u, v, capacity=c)
    f = D.maxflow(s, t)
    assert f == nx.maximum_flow_value(G, s, t)
    S = D.min_cut_side(s)
    assert t not in S and f == sum(c for (u, v), c in caps.items() if u in S and v not in S)

def kuhn(nl, nr, adj):
    match_r = [-1] * nr
    def tryk(u, seen):
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                if match_r[v] == -1 or tryk(match_r[v], seen):
                    match_r[v] = u; return True
        return False
    return sum(tryk(u, [False] * nr) for u in range(nl)), match_r

for _ in range(200):
    nl, nr = rng.randint(1, 9), rng.randint(1, 9)
    adj = [[v for v in range(nr) if rng.random() < 0.3] for _ in range(nl)]
    size, match_r = kuhn(nl, nr, adj)
    B = nx.Graph(); B.add_nodes_from(("L", u) for u in range(nl)); B.add_nodes_from(("R", v) for v in range(nr))
    B.add_edges_from((("L", u), ("R", v)) for u in range(nl) for v in adj[u])
    ref = nx.bipartite.maximum_matching(B, top_nodes=[("L", u) for u in range(nl)])
    assert size == len(ref) // 2
    assert all(v in adj[u] for v, u in enumerate(match_r) if u != -1)
    assert len({u for u in match_r if u != -1}) == size
    cover = nx.bipartite.to_vertex_cover(B, ref, top_nodes=[("L", u) for u in range(nl)])
    assert len(cover) == size                          # Konig's theorem

def min_cost_flow(n, edges, s, t, need):
    """Successive shortest paths with Bellman-Ford; returns (flow, cost)."""
    g = [[] for _ in range(n)]
    for u, v, cap, cost in edges:
        g[u].append([v, cap, cost, len(g[v])]); g[v].append([u, 0, -cost, len(g[u]) - 1])
    flow = cost = 0
    while flow < need:
        dist = [float("inf")] * n; dist[s] = 0; prev = [None] * n
        for _ in range(n):
            changed = False
            for u in range(n):
                if dist[u] == float("inf"): continue
                for i, (v, cap, c, _) in enumerate(g[u]):
                    if cap > 0 and dist[u] + c < dist[v]:
                        dist[v] = dist[u] + c; prev[v] = (u, i); changed = True
            if not changed: break
        if dist[t] == float("inf"): break
        push, v = need - flow, t
        while v != s:
            u, i = prev[v]; push = min(push, g[u][i][1]); v = u
        v = t
        while v != s:
            u, i = prev[v]; g[u][i][1] -= push; g[v][g[u][i][3]][1] += push; v = u
        flow += push; cost += push * dist[t]
    return flow, cost

for _ in range(100):
    n = rng.randint(2, 9); s, t = 0, n - 1; edges = []
    G = nx.DiGraph(); G.add_nodes_from(range(n))
    for _ in range(rng.randint(1, 3 * n)):
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v and not G.has_edge(u, v):
            cap, c = rng.randint(1, 6), rng.randint(0, 9)
            edges.append((u, v, cap, c)); G.add_edge(u, v, capacity=cap, weight=c)
    fmax = nx.maximum_flow_value(G, s, t)
    flow, cost = min_cost_flow(n, edges, s, t, fmax)
    ref = nx.max_flow_min_cost(G, s, t)
    assert flow == fmax and cost == nx.cost_of_flow(G, ref)

for _ in range(100):
    k = rng.randint(1, 7); C = [[rng.randint(0, 20) for _ in range(k)] for _ in range(k)]
    edges = [(0, 1 + i, 1, 0) for i in range(k)] + [(1 + k + j, 1 + 2 * k, 1, 0) for j in range(k)]
    edges += [(1 + i, 1 + k + j, 1, C[i][j]) for i in range(k) for j in range(k)]
    _, cost = min_cost_flow(2 * k + 2, edges, 0, 2 * k + 1, k)
    r, c = linear_sum_assignment(np.array(C))
    brute = min(sum(C[i][p[i]] for i in range(k)) for p in itertools.permutations(range(k))) if k <= 6 else None
    assert cost == int(np.array(C)[r, c].sum()) and (brute is None or brute == cost)
print("Dinic max flow, min cut, Kuhn matching (Konig), min-cost flow and assignment pass")
```

All checks pass in the recorded run. The binary-lifting LCA agrees with `networkx` on 2,400 random queries, and the distance formula agrees with BFS distances. The heavy–light decomposition never crossed more chains than the $\log_2n$ bound allows; on random trees of up to 300 vertices the largest number of chains crossed by a single query was 8, against a bound of 19 for a path made of two upward halves (random trees are shallow and their heavy chains long, so the worst case is not approached). The bridge and articulation-point routine agrees with brute-force removal on multigraphs with parallel edges, which is the case that breaks implementations that skip the parent vertex instead of the arriving edge. Dinic's flow values equal `networkx`'s, and the cut read off the residual graph has capacity equal to the flow on every instance, which is the max-flow min-cut theorem observed numerically.

## Interview questions with model answers

**"How do you answer many LCA queries on a static tree?"** Binary lifting: $O(n\log n)$ preprocessing, $O(\log n)$ per query, and it also gives $k$-th ancestors and path maxima. Or an Euler tour with a sparse table for $O(1)$ queries. Offline, Tarjan's algorithm with union–find.

**"What is a bridge, and how do you find all bridges in linear time?"** An edge whose removal disconnects its component. One DFS computing discovery times and low values; tree edge $(p,c)$ is a bridge if and only if $\text{low}(c)>\text{tin}(p)$, meaning no back edge from $c$'s subtree reaches $p$ or above. Skip the arriving edge by identifier to handle parallel edges.

**"Explain Kosaraju's algorithm and why the second pass is on the reversed graph."** The first pass orders vertices by finishing time; the vertex finishing last lies in a source component of the condensation. In the reversed graph, that component is a sink, so a DFS from it stays inside it and discovers exactly one SCC; repeating in decreasing finishing order peels components one at a time.

**"State the max-flow min-cut theorem and explain how you get the cut."** The maximum flow value equals the minimum capacity of an $s$–$`t`$ cut. After computing a maximum flow, the set of vertices reachable from $s$ in the residual graph is the source side of a minimum cut: all edges leaving it are saturated and all entering it are empty.

**"Why do flow algorithms need reverse edges?"** An early augmenting path may route flow through an edge that blocks a better arrangement; the reverse residual edge allows a later path to cancel that flow. Without it, augmenting greedily can stop below the maximum.

**"How do you find a maximum bipartite matching?"** Augmenting paths: Kuhn's DFS per left vertex in $O(VE)$ or Hopcroft–Karp in $O(E\sqrt V)$; or a unit-capacity flow network solved by Dinic. A matching is maximum exactly when no augmenting path exists (Berge).

**"How would you assign $n$ drivers to $n$ riders to minimize total pickup time for $n=500$?"** The assignment problem: Hungarian algorithm $O(n^3)$, about $10^8$ elementary steps, or min-cost flow; in Python, `scipy.optimize.linear_sum_assignment`. Bitmask DP is only for $n\le20$.

## Hard interview questions with worked answers

**Q1. "A network of $n$ servers and $m$ links. Report every link whose failure partitions the network, in $O(n+m)$, for $n=10^5$ in Python."** The bridge algorithm with an iterative DFS (recursion would exceed Python's limit on long paths), tracking edge identifiers. The laboratory's `bridges_and_cuts` is iterative and handles parallel links, which must not be reported as bridges because one copy survives the failure of the other.

```python
br, cu = bridges_and_cuts(4, [(0, 1), (1, 2), (2, 0), (1, 3)])
assert br == {3} and cu == {1}
br2, _ = bridges_and_cuts(2, [(0, 1), (0, 1)])
assert br2 == set()
```

**Q2. "Each of $n$ people must be scheduled into the morning or the afternoon; some pairs must not be in the same slot, and some pairs must not both be in the afternoon. Is it possible?"** Two-valued choices with pairwise constraints: 2-SAT. Let $x_i$ mean "morning". "Not in the same slot" is $(x_i\lor x_j)\land(\lnot x_i\lor\lnot x_j)$; "not both in the afternoon" is $(x_i\lor x_j)$. Build the implication graph and check that no $x_i$ shares an SCC with $\lnot x_i$; read off an assignment from the topological order. Linear time. If the constraints involved three-way choices, the problem would be 3-colouring, which is NP-hard (Chapter 127), and that contrast is worth stating.

```python
MORNING = lambda i: 2 * i
AFTERNOON = lambda i: 2 * i + 1
clauses = [(MORNING(0), MORNING(1)), (AFTERNOON(0), AFTERNOON(1)), (MORNING(1), MORNING(2))]
asg = two_sat(3, clauses)
assert asg is not None and asg[0] != asg[1] and (asg[1] or asg[2])
assert two_sat(1, [(MORNING(0), MORNING(0)), (AFTERNOON(0), AFTERNOON(0))]) is None
```

**Q3. "Projects have profits (some negative, meaning costs) and prerequisite relations. Choose a set closed under prerequisites with maximum profit."** Maximum-weight closure as a minimum cut: source to each profitable project with its profit as capacity, each costly project to the sink with its cost, infinite-capacity edges from each project to its prerequisites. A finite cut corresponds to a closed set (taking a project without its prerequisite would cut an infinite edge), and its capacity equals (profit forgone) + (costs paid), so the best profit is the total positive profit minus the minimum cut.

```python
def max_closure(profit, prereq):
    n = len(profit); s, t = n, n + 1; D = Dinic(n + 2); INF = 10 ** 9
    for i, p in enumerate(profit):
        if p > 0: D.add(s, i, p)
        elif p < 0: D.add(i, t, -p)
    for a, b in prereq: D.add(a, b, INF)            # choosing a requires b
    return sum(p for p in profit if p > 0) - D.maxflow(s, t)
for _ in range(200):
    n = rng.randint(1, 8); profit = [rng.randint(-10, 10) for _ in range(n)]
    prereq = [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(0, n))]
    best = 0
    for mask in range(1 << n):
        if all(not (mask >> a & 1) or (mask >> b & 1) for a, b in prereq):
            best = max(best, sum(profit[i] for i in range(n) if mask >> i & 1))
    assert max_closure(profit, prereq) == best
```

**Q4. "Find the minimum number of paths that cover all vertices of a DAG, each vertex on exactly one path."** Each path of length $k$ vertices uses $k-1$ edges, so minimizing the number of paths means maximizing the number of edges used, subject to each vertex having at most one chosen outgoing and one chosen incoming edge. That is a bipartite matching between "out" copies and "in" copies of vertices, and the answer is $n-$(maximum matching). If paths may share vertices, first take the transitive closure.

```python
def min_path_cover(n, edges):
    adj = [[] for _ in range(n)]
    for u, v in edges: adj[u].append(v)
    return n - kuhn(n, n, adj)[0]
assert min_path_cover(4, [(0, 1), (1, 2), (0, 3)]) == 2
for _ in range(100):
    n = rng.randint(1, 7); edges = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < 0.3]
    best = n
    for k in range(len(edges) + 1):
        for chosen in itertools.combinations(edges, k):
            outs = [u for u, _ in chosen]; ins = [v for _, v in chosen]
            if len(set(outs)) == k and len(set(ins)) == k: best = min(best, n - k)
    assert min_path_cover(n, edges) == best
```

**Q5. "Given a tree with weighted edges and $q$ queries 'maximum edge weight on the path from $u$ to $v$', with no updates, answer each in $O(\log n)$."** Binary lifting with a second table `mx[k][v]` holding the maximum edge weight along the $2^k$ edges above $v$: `mx[k][v] = max(mx[k-1][v], mx[k-1][up[k-1][v]])`. During the LCA computation, take the maximum of the `mx` values of every jump. With updates, heavy–light decomposition with a segment tree over edge weights (stored at the child endpoint) gives $O(\log^2n)$. This is the query that decides whether a new edge improves an MST: it does if and only if its weight is less than the maximum on the tree path between its endpoints.

```python
def path_max_lifting(n, wedges, queries):
    adj = [[] for _ in range(n)]
    for u, v, w in wedges: adj[u].append((v, w)); adj[v].append((u, w))
    LOG = max(1, n.bit_length()); up = [[0] * n for _ in range(LOG)]; mx = [[float("-inf")] * n for _ in range(LOG)]
    depth = [0] * n; seen = [False] * n; seen[0] = True; stack = [0]
    while stack:
        v = stack.pop()
        for w, wt in adj[v]:
            if not seen[w]:
                seen[w] = True; up[0][w] = v; mx[0][w] = wt; depth[w] = depth[v] + 1; stack.append(w)
    for k in range(1, LOG):
        for v in range(n):
            up[k][v] = up[k - 1][up[k - 1][v]]; mx[k][v] = max(mx[k - 1][v], mx[k - 1][up[k - 1][v]])
    out = []
    for u, v in queries:
        best = float("-inf")
        if depth[u] < depth[v]: u, v = v, u
        d, k = depth[u] - depth[v], 0
        while d:
            if d & 1: best = max(best, mx[k][u]); u = up[k][u]
            d >>= 1; k += 1
        if u != v:
            for k in reversed(range(LOG)):
                if up[k][u] != up[k][v]:
                    best = max(best, mx[k][u], mx[k][v]); u, v = up[k][u], up[k][v]
            best = max(best, mx[0][u], mx[0][v])
        out.append(best)
    return out
for _ in range(30):
    n = rng.randint(2, 80); adjt = random_tree(n)
    wedges = [(u, v, rng.randint(1, 100)) for u in range(n) for v in adjt[u] if u < v]
    G = nx.Graph(); G.add_weighted_edges_from(wedges)
    qs = [(rng.randrange(n), rng.randrange(n)) for _ in range(50)]
    got = path_max_lifting(n, wedges, qs)
    for (u, v), g in zip(qs, got):
        p = nx.shortest_path(G, u, v)
        assert g == max((G[a][b]["weight"] for a, b in zip(p, p[1:])), default=float("-inf"))
```

## Exercises

**Exercise 125.1.** Prove that a tree has at most two centroids, and that if it has two, they are adjacent.

*Solution.* Suppose $c_1\ne c_2$ are centroids. Removing $c_1$ leaves a component $A$ containing $c_2$ with $|A|\le n/2$; removing $c_2$ leaves a component $B$ containing $c_1$ with $|B|\le n/2$. Every vertex is in $A$ or $B$ (a vertex not in $A$ is separated from $c_2$ by $c_1$, so it is on $c_1$'s side when $c_2$ is removed), and $A\cup B$ covers all $n$ vertices with $|A|+|B|\le n$, so the sets are disjoint and each has exactly $n/2$ vertices. If a third vertex lay on the path between them, it would be in both sets. So $c_1$ and $c_2$ are adjacent, and any third centroid would contradict the same argument applied to a non-adjacent pair.

**Exercise 125.2.** Why does Kosaraju's algorithm fail if the second pass uses the original graph instead of the reversed one?

*Solution.* The vertex with the latest finishing time lies in a source component of the condensation. In the original graph, a DFS from a source component reaches every component downstream of it, so it would merge several SCCs into one tree. In the reversed graph, that component is a sink, and the DFS stays inside it.

**Exercise 125.3.** Give a graph and a DFS order for which "skip the parent vertex" instead of "skip the arriving edge" reports a non-bridge as a bridge.

*Solution.* Two vertices joined by two parallel edges. The DFS arrives at vertex 1 from vertex 0 by edge $e_1$; skipping the parent vertex 0 also skips the second edge $e_2$, so $\text{low}(1)=\text{tin}(1)>\text{tin}(0)$ and $e_1$ is reported as a bridge, although removing it leaves $e_2$. The laboratory's second assertion in Q1 checks this case.

**Exercise 125.4.** Show that for an integer-capacity network, the Edmonds–Karp algorithm returns an integral flow, and explain why integrality matters for matching.

*Solution.* Initially all flows are 0. Each augmentation pushes the bottleneck residual capacity, which is a difference of integers, so all flows stay integers. A maximum flow in the matching network is therefore a 0/1 assignment on the unit edges, which corresponds to a set of edges with each vertex used at most once: a matching. Without integrality, a fractional flow would not define a matching.

**Exercise 125.5.** Model as a flow problem: $n$ students each list acceptable projects; project $j$ accepts at most $c_j$ students; every student must get exactly one project. How do you decide feasibility, and how do you output the assignment?

*Solution.* Source to each student with capacity 1, student to each acceptable project with capacity 1, project $j$ to sink with capacity $c_j$. Feasible if and only if the maximum flow equals $n$. The assignment is read from the student–project edges carrying flow.

```python
def assign(n, accept, cap):
    m = len(cap); s, t = n + m, n + m + 1; D = Dinic(n + m + 2)
    for i in range(n): D.add(s, i, 1)
    for i in range(n):
        for j in accept[i]: D.add(i, n + j, 1)
    for j in range(m): D.add(n + j, t, cap[j])
    if D.maxflow(s, t) < n: return None
    return [next(v - n for v, c, _ in D.g[i] if n <= v < n + m and c == 0) for i in range(n)]
res = assign(3, [[0], [0, 1], [1]], [1, 2])
assert res == [0, 1, 1]
assert assign(3, [[0], [0], [0]], [2]) is None
```

**Exercise 125.6.** A grid has some blocked cells. What is the maximum number of $1\times2$ dominoes that can be placed on free cells without overlap?

*Solution.* Colour cells like a chessboard; every domino covers one black and one white cell, so placements are matchings in the bipartite graph between free black and free white cells, with edges between adjacent cells. Maximum bipartite matching gives the answer. Without the bipartite structure (general graphs), matching needs Edmonds' blossom algorithm.

```python
def dominoes(grid):
    R, C = len(grid), len(grid[0]); black = [(r, c) for r in range(R) for c in range(C) if grid[r][c] == "." and (r + c) % 2 == 0]
    white = {(r, c): i for i, (r, c) in enumerate((r, c) for r in range(R) for c in range(C) if grid[r][c] == "." and (r + c) % 2 == 1)}
    adj = [[white[(r + dr, c + dc)] for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (r + dr, c + dc) in white] for r, c in black]
    return kuhn(len(black), len(white), adj)[0]
assert dominoes(["..", ".."]) == 2 and dominoes(["...", ".#.", "..."]) == 4 and dominoes([".#.", "#.#"]) == 0
```

**Exercise 125.7.** Prove the claim used in HLD that the subtree size at least halves across each light edge, and deduce the $O(\log^2n)$ path-query bound.

*Solution.* If $c$ is a light child of $p$, the heavy child $h$ satisfies $\text{size}(h)\ge\text{size}(c)$, and $\text{size}(p)\ge1+\text{size}(h)+\text{size}(c)>2\thinspace\text{size}(c)$. A path from the root to $v$ crosses light edges at subtrees whose sizes at least halve each time, starting from at most $n$, so it crosses at most $\log_2n$ of them, hence it meets at most $\log_2n+1$ chains. A $u$–$`v`$ path is two such upward paths, so $O(\log n)$ chain intervals, each a segment-tree query of $O(\log n)$.

**Exercise 125.8.** For a DAG condensation with $a$ source components and $b$ sink components ($a,b\ge1$, more than one component), argue that at least $\max(a,b)$ edges must be added to make the graph strongly connected.

*Solution.* In a strongly connected graph every component of the original condensation must have an incoming edge from outside (otherwise nothing else reaches it) and an outgoing one. A source component has no incoming edges, so each of the $a$ sources needs a new incoming edge; each new edge provides one incoming endpoint, so at least $a$ edges are needed; symmetrically at least $b$. (That $\max(a,b)$ always suffices is a theorem of Eswaran and Tarjan, 1976, with a constructive pairing of sinks to sources.)

**Exercise 125.9.** Compute the number of pairs of vertices at distance exactly $k$ in a tree with $n=10^4$ vertices. Compare an $O(nk)$ DP with centroid decomposition.

*Solution.* DP: `cnt[v][d]` = number of vertices in $v$'s subtree at depth $d$ below $v$, for $d\le k$. When merging a child's array into $v$'s, count pairs whose depths sum to $k$ across the two before merging. $O(nk)$ time; fine for small $k$. Centroid decomposition counts, at each centroid, pairs through it from different components using depth counts, $O(n\log n)$ total independent of $k$. The DP is easier to write and adequate unless $k$ is large.

```python
def pairs_at_distance(adj, k):
    n = len(adj); parent = [-1] * n; order = []; seen = [False] * n; seen[0] = True; st = [0]
    while st:
        v = st.pop(); order.append(v)
        for w in adj[v]:
            if not seen[w]: seen[w] = True; parent[w] = v; st.append(w)
    cnt = [None] * n; total = 0
    for v in reversed(order):
        acc = [1] + [0] * k
        for w in adj[v]:
            if w == parent[v]: continue
            child = [0] + cnt[w][:k]                  # depths shift by one through the edge
            total += sum(acc[d] * child[k - d] for d in range(k + 1))
            acc = [a + b for a, b in zip(acc, child)]
        cnt[v] = acc
    return total
for _ in range(50):
    n = rng.randint(1, 40); adj = random_tree(n); k = rng.randint(1, 6)
    G = nx.Graph([(u, v) for u in range(n) for v in adj[u]]); G.add_nodes_from(range(n))
    d = dict(nx.all_pairs_shortest_path_length(G))
    assert pairs_at_distance(adj, k) == sum(1 for u in range(n) for v in range(u + 1, n) if d[u][v] == k)
```

**Exercise 125.10.** Show that the minimum vertex cover of a bipartite graph can be computed from a maximum matching, and explain why this does not contradict the NP-hardness of vertex cover in general graphs.

*Solution.* König's theorem: from a maximum matching, let $Z$ be the vertices reachable from unmatched left vertices by alternating paths; the cover is (left vertices not in $Z$) ∪ (right vertices in $Z$), of size equal to the matching. This uses bipartiteness (alternating paths respect the sides); in general graphs, odd cycles break the equality (a triangle has maximum matching 1 and minimum vertex cover 2), and vertex cover is NP-hard. The laboratory checks $|\text{cover}|=|\text{matching}|$ on random bipartite graphs.


## Additional algorithm contracts and counterexamples

### Choose an algebra before choosing a range structure

A prefix sum answers a static range sum by subtraction because addition has an inverse. A range minimum cannot generally be recovered from two prefix minima: the minimum of an earlier prefix may hide every value in the requested interval. A segment tree requires an associative combine operation and an identity; commutativity is unnecessary if left and right order is preserved. This supports sums, minima, maximum-subarray summaries, matrix products and function composition. An iterative query needs separate left and right accumulators for a noncommutative combine. Combining both in arbitrary encounter order can reverse operations.

Lazy propagation needs more than a monoid for values. An update tag must act on a node summary, tags must compose in chronological order, and the action must distribute over combination. For range addition with range sums, the summary includes segment length: adding $d$ changes the sum by $d\ell$. Assignment followed by addition differs from addition followed by assignment. Represent a combined affine update as $x\mapsto ax+b$. Applying $(a_2,b_2)$ after $(a_1,b_1)$ gives $(a_2a_1,a_2b_1+b_2)$. A sum transforms to $aS+b\ell$. This derives both the update function and the composition order instead of memorizing special cases.

A Fenwick tree uses the binary decomposition of a prefix, storing an aggregate over a suffix of length equal to an index's least significant set bit. Prefix queries and point additions take logarithmic time. Subtracting two prefix sums answers a range sum. The simple subtraction trick needs an inverse. Some Fenwick variants support restricted monotone minimum updates, but arbitrary minimum replacement does not follow from the sum implementation. A sparse table answers static idempotent queries such as minimum using two possibly overlapping power-of-two blocks; overlapping blocks would double-count a sum. State these algebraic distinctions when asked why one structure fits.

#### Persistence: keep the path, share the rest

Suppose training jobs need the aggregate for an older configuration version while new versions are being edited. A persistent segment tree creates a new root for each point update. Only nodes on the updated root-to-leaf path change; other subtrees are immutable and shared. Build costs $O(n)$ nodes, each point update creates $O(\log n)$ nodes, and each range query visits $O(\log n)$ relevant boundary nodes. With $q$ updates, storage is $O(n+q\log n)$. Mutating a shared node corrupts history, which is why persistence is an ownership discipline as well as an algorithm.

Persistent frequency trees also answer order statistics. Coordinate-compress values, construct one version per array prefix, and subtract subtree counts from roots $r$ and $l$ to represent the multiset in $l,r)$. To find its element of rank $k$, compute the difference in left-subtree counts; descend left if that count is at least $k$, otherwise descend right with $k$ reduced by the count. This takes $O(\log U)$ after preprocessing, where $U$ is the distinct-value count. Negative frequencies or $k$ outside the represented range invalidate the descent.

### Connectivity changes: online difficulty, offline structure

Union-find maintains connected components as edges are added. Union by size makes a root move only into a component at least twice as large, so its depth is at most logarithmic without path compression. With path compression, a sequence has near-constant amortized inverse-Ackermann cost, but undo becomes harder because a find operation changes many parent pointers. A rollback DSU deliberately avoids path compression and records each changed parent and size. A snapshot is the history length; rollback restores records until that length is reached. Each successful union changes constant state, and each find is logarithmic.

For offline insertions and deletions, convert every edge's active lifetime into a half-open time interval $[l,r)$. Add that edge to the $O(\log T)$ nodes whose time-segment-tree intervals partition its lifetime. Depth-first traverse the time tree: take a DSU snapshot, add the node's edges, answer leaf-time connectivity questions, then roll back. At a leaf, the DSU contains exactly edges active at that time. With $K$ edge lifetimes, total union/find work is $O(K\log T\log V)$ under union-by-size without compression, plus queries. Distinct parallel edge instances need counts or separate lifetimes; deleting one copy must not remove the others.

Directed strong components require a different object. Collapsing SCCs yields a DAG, useful for dependency analysis and two-satisfiability. For an undirected bridge algorithm, compare low-link values to discovery times and track the incoming edge identity. Skipping every edge to the parent vertex breaks correctness with parallel edges, since a second parallel edge is a valid alternate route. Tree rerooting similarly needs two messages per edge, representing the contribution from each side. Heavy-light decomposition maps a tree path to logarithmically many contiguous chain segments; a segment tree then makes typical path queries $O(\log^2 V)$. A tree path has an order, so directional queries need reversal-aware summaries.

### Matching and flow: derive the reduction and its certificate

A matching assigns at most one right item to each left item and vice versa. Choosing an arbitrary locally available partner can block another left item with only one option. An augmenting path alternates unmatched and matched edges; flipping it increases matching size by one. If no augmenting path exists, a larger matching cannot exist: the symmetric difference with a hypothetical larger matching would contain an augmenting path. A simple DFS-based bipartite matching implementation is $O(VE)$ in the usual bound; Hopcroft–Karp groups shortest augmentations into phases for $O(E\sqrt V)$.

Reduce bipartite matching to flow by adding source-to-left edges of capacity one, left-to-right compatibility edges of capacity one, and right-to-sink edges of capacity one. Integer capacities admit an integral maximum flow, so selected compatibility edges represent assignments. Capacities greater than one model multiple slots. An assignment with costs additionally needs min-cost flow or another weighted assignment algorithm; maximizing cardinality does not minimize cost. General non-bipartite matching needs blossom machinery rather than coloring the input and hoping it is bipartite.

For a directed network with nonnegative capacities, residual capacity records how much a flow can increase on an edge or decrease by traversing its reverse. Reverse edges permit earlier choices to be corrected. Repeated shortest augmenting paths by BFS give Edmonds–Karp and a capacity-independent $O(VE^2)$ time bound. When no residual source-to-sink path exists, let $S$ be the residual-reachable vertices. Every original edge from $S$ to its complement is saturated and every original reverse-direction contribution crossing back is zero in the net-flow accounting. The current flow equals that cut's capacity. Every feasible flow is bounded by every cut, so equality certifies optimality.

This certificate is useful in an interview. If a scheduling reduction returns value 7 but the interviewer asks whether 8 might be possible, show a cut of capacity 7. Specify whether capacities model per-time-slot constraints or total constraints; a network that ignores time may assign one machine to overlapping jobs. Lower bounds on edges require balancing vertex demands and a feasibility construction before maximizing additional flow. The retained [graph algorithms cover the surrounding reductions.

### Strings, geometry, and numeric exactness

KMP's prefix function stores the longest proper prefix that is also a suffix for each pattern prefix. After a mismatch, the next plausible match length is the border of the previous border; shorter lengths not in this chain cannot work. The candidate length increases at most once per input character and decreases through prior progress, giving linear total time. The Z algorithm instead stores prefix-match lengths starting at each position and reuses a known rightmost matching interval. Aho–Corasick builds a trie of many patterns and failure links that represent suffix states; reporting matches costs time proportional to the output count as well as the input length. Rolling hashes make equality testing fast but probabilistic unless collisions are resolved by an exact comparison. Two hashes reduce risk under a specified model; they do not prove collision impossibility.

Suffix arrays sort suffixes and LCP arrays encode adjacent shared-prefix lengths. These support repeated-substring and many substring queries after preprocessing. A suffix automaton represents equivalence classes of substrings by end positions; its state is more subtle than a trie node. For a hard interview, choose one exact preprocessing method you can derive and implement; consult the full string chapters for the other representations. In Unicode tasks, clarify whether a character means a code point or a user-perceived grapheme cluster; normalization and case folding change the matching specification.

For integer planar points, orientation is the sign of

```math
(b_x-a_x)(c_y-a_y)-(b_y-a_y)(c_x-a_x).
```

It indicates which side of the directed line $a\to b$ contains $c$. Python integers make this predicate exact for integer inputs; fixed-width products can overflow. With floating coordinates, a fixed epsilon is not a universal robust predicate: rescaling can change the result. Either specify application tolerances or use adaptive/exact predicates where combinatorial correctness matters. Segment intersection must separately handle collinear overlap and endpoint inclusion.

The monotone-chain convex hull sorts unique points lexicographically and builds lower and upper chains. When the last two chain points and a new point make a non-left turn, remove the middle point: it cannot be an extreme vertex of the lower envelope. Each point is pushed and popped at most once after sorting, so time is $O(n\log n)$. Popping on orientation at most zero removes collinear boundary points; popping only on negative turns preserves them and needs careful duplicate handling. State the required output convention for an all-collinear input. Closest pair uses divide-and-conquer with a strip argument: after separating pairs already covered within each half, only a constant number of next points in vertical order need checking inside the width-$`2d`$ strip. That packing argument, not merely recursion, gives the linear combine step.

### Randomized, streaming, and external-memory reasoning

Reservoir sampling keeps a uniformly random sample of $k$ items from a stream with unknown final length. Store the first $k$. At stream index $i$ using one-based counting, choose a uniform integer in $[0,i)$; replace that slot if it is below $k$. A new item is included with probability $k/i$. An old item had probability $k/(i-1)$ before the step and survives with probability $1-1/i$, so its new probability is $k/i$. Joint uniformity follows by induction over subsets, not solely from equal marginal probabilities. A distributed merge needs reservoir sizes and population counts; uniformly choosing one shard's reservoir biases toward small shards.

A Bloom filter uses $m$ bits and $h$ hashes. Under the usual independent-uniform approximation, after $n$ inserted keys a bit remains zero with probability approximately $e^{-hn/m}$, and the false-positive rate is approximately $(1-e^{-hn/m})^h$. Optimizing gives $h\approx(m/n)\ln2$. It has no false negatives under insert-only semantics and intact bits; deleting by clearing bits violates that guarantee. Count-Min Sketch estimates nonnegative frequencies by taking the minimum over hashed counters; collisions only increase estimates. Signed updates remove that one-sided reasoning. HyperLogLog estimates distinct counts through leading-zero statistics; its error, hash assumptions, merge compatibility and small-cardinality corrections must be specified. An approximate summary is a poor substitute for exact authorization or billing state.

When data exceeds memory, count block transfers as well as CPU operations. External mergesort reads sorted runs and performs a buffered multiway merge; fan-in is limited by buffers and open-file constraints. Reading one random disk block per comparison can dominate an algorithm with excellent RAM complexity. Similarly, a heap-based top-$`k`$ method holds $O(k)$ items and processes $n$ values in $O(n\log k)$ time, while sorting all values may be simpler if they already fit in memory. Data scale changes the relevant cost model.

### Optimized DP and limits of exact computation

Start from a correct recurrence and then prove the optimization's conditions. Divide-and-conquer DP optimization uses monotonicity of the optimal split point. Knuth optimization needs stronger interval-cost conditions and narrows each split search using neighboring optima. The convex-hull trick exploits linear transition functions; a deque implementation additionally needs the correct slope and query ordering, while a Li Chao tree supports broader orders at logarithmic domain cost. Applying an optimization because a recurrence resembles a familiar formula can silently delete the true optimum. Produce either a theorem with its assumptions or an explicit verification of the necessary monotonicity for the given cost.

Meet-in-the-middle reduces an exhaustive $2^n$ subset search to two enumerations of about $2^{n/2}$, then joins their summaries. Pseudopolynomial subset-sum DP is polynomial in the numeric target but not necessarily in its bit length. Parameterized methods make exponential dependence explicit in a small structural parameter. NP-completeness of a general problem does not rule out exact algorithms for a restricted instance family, good heuristics, approximation guarantees, or exponential algorithms that fit the actual constraints. Conversely, an interview request for a universally polynomial exact solver to an NP-hard optimization problem needs a discussion of restrictions rather than invented complexity.

### Implementation laboratory

These small reference implementations favor auditable contracts. Flow is checked against every source-side cut on random small graphs, persistence against independently copied arrays, rollback against prior components, and the hull against interior and collinear cases. They are exact correctness checks, not large-scale performance benchmarks.

```python
from collections import deque
from dataclasses import dataclass
import itertools, random

@dataclass(frozen=True)
class SumNode:
    total: int
    left: object = None
    right: object = None

def build_sum(a, lo, hi):
    if hi - lo == 1:
        return SumNode(a[lo])
    mid = (lo + hi) // 2
    x, y = build_sum(a, lo, mid), build_sum(a, mid, hi)
    return SumNode(x.total + y.total, x, y)

def set_sum(node, lo, hi, index, value):
    if not lo <= index < hi:
        raise IndexError(index)
    if hi - lo == 1:
        return SumNode(value)
    mid = (lo + hi) // 2
    x, y = node.left, node.right
    if index < mid:
        x = set_sum(x, lo, mid, index, value)
    else:
        y = set_sum(y, mid, hi, index, value)
    return SumNode(x.total + y.total, x, y)

def query_sum(node, lo, hi, ql, qr):
    if qr <= lo or hi <= ql:
        return 0
    if ql <= lo and hi <= qr:
        return node.total
    mid = (lo + hi) // 2
    return (query_sum(node.left, lo, mid, ql, qr)
            + query_sum(node.right, mid, hi, ql, qr))

class RollbackDSU:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n
        self.history = []
    def find(self, x):
        while self.parent[x] != x:
            x = self.parent[x]
        return x
    def snapshot(self):
        return len(self.history)
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.history.append((b, a, self.size[a]))
        self.parent[b] = a
        self.size[a] += self.size[b]
        return True
    def rollback(self, snapshot):
        if not 0 <= snapshot <= len(self.history):
            raise ValueError('invalid snapshot')
        while len(self.history) > snapshot:
            b, a, old_size = self.history.pop()
            self.parent[b], self.size[a] = b, old_size

def max_flow(n, edges, source, sink):
    if not (0 <= source < n and 0 <= sink < n):
        raise ValueError("source and sink must be valid vertices")
    if source == sink:
        raise ValueError('distinct source and sink required')
    # Residual matrix aggregates parallel arcs; reverse capacity includes
    # cancellation and any original arc in the opposite direction.
    capacity = [[0] * n for _ in range(n)]
    for u, v, c in edges:
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError("edge endpoint is outside the graph")
        if c < 0:
            raise ValueError('negative capacity')
        capacity[u][v] += c
    residual = [row[:] for row in capacity]
    value = 0
    while True:
        parent = [-1] * n
        parent[source] = source
        queue = deque([source])
        while queue and parent[sink] == -1:
            u = queue.popleft()
            for v, c in enumerate(residual[u]):
                if c > 0 and parent[v] == -1:
                    parent[v] = u
                    queue.append(v)
        if parent[sink] == -1:
            return value, {v for v in range(n) if parent[v] != -1}
        v, delta = sink, None
        while v != source:
            u = parent[v]
            delta = residual[u][v] if delta is None else min(delta, residual[u][v])
            v = u
        v = sink
        while v != source:
            u = parent[v]
            residual[u][v] -= delta
            residual[v][u] += delta
            v = u
        value += delta

def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])

assert max_flow(3, [(0, 1, 2), (0, 1, 3), (1, 0, 7), (1, 2, 4)], 0, 2)[0] == 4
try:
    max_flow(3, [], -1, 2)
except ValueError:
    pass
else:
    raise AssertionError("expected an invalid source")

def hull(points):
    p = sorted(set(points))
    if len(p) <= 1:
        return p
    def chain(seq):
        out = []
        for x in seq:
            while len(out) >= 2 and cross(out[-2], out[-1], x) <= 0:
                out.pop()
            out.append(x)
        return out
    return chain(p)[:-1] + chain(reversed(p))[:-1]

rng = random.Random(69)
arrays = [[rng.randrange(-9, 10) for _ in range(13)]]
roots = [build_sum(arrays[0], 0, 13)]
for _ in range(60):
    old = rng.randrange(len(roots))
    index, value = rng.randrange(13), rng.randrange(-20, 21)
    a = arrays[old][:]
    a[index] = value
    arrays.append(a)
    roots.append(set_sum(roots[old], 0, 13, index, value))
for root, a in zip(roots, arrays):
    for l in range(14):
        for r in range(l, 14):
            assert query_sum(root, 0, 13, l, r) == sum(a[l:r])

dsu = RollbackDSU(5)
s0 = dsu.snapshot()
dsu.union(0, 1)
s1 = dsu.snapshot()
dsu.union(1, 2)
assert dsu.find(0) == dsu.find(2)
dsu.rollback(s1)
assert dsu.find(0) == dsu.find(1) != dsu.find(2)
dsu.rollback(s0)
assert len({dsu.find(i) for i in range(5)}) == 5

for _ in range(120):
    n = rng.randrange(2, 7)
    edges = [(u, v, rng.randrange(5)) for u in range(n)
             for v in range(n) if u != v and rng.random() < .3]
    value, cut = max_flow(n, edges, 0, n-1)
    cuts = []
    for mask in range(1 << (n-2)):
        side = {0} | {i+1 for i in range(n-2) if mask >> i & 1}
        cuts.append(sum(c for u, v, c in edges if u in side and v not in side))
    assert value == min(cuts)
    assert value == sum(c for u, v, c in edges if u in cut and v not in cut)
assert hull([(0,0),(1,0),(2,0)]) == [(0,0),(2,0)]
assert set(hull([(0,0),(2,0),(2,2),(0,2),(1,1)])) == {(0,0),(2,0),(2,2),(0,2)}
print('61 persistent versions; rollback; 120 exhaustive-cut flow checks; hull: pass')
```

The matrix implementation scans all $V$ destinations when expanding a vertex, so its memory is $O(V^2)$ and one BFS is $O(V^2)$ rather than $O(E)$ on sparse graphs. Consequently its general time bound is $O(V^3E)$ using the $O(VE)$ augmentation bound. Use adjacency lists with paired residual edges to obtain the usual $O(VE^2)$ Edmonds–Karp bound stated above. This distinction matters: the mathematical algorithm and its concrete representation have different sparse-graph costs.

### Exercises with solutions

**Exercise 125.R1 (tag order).** Apply $x\mapsto2x+3$ and then $x\mapsto5x-1$ to a segment of length 4 and sum 10. **Solution.** Composition is $x\mapsto10x+14$, so the new sum is $10(10)+14(4)=156$. Reversing composition gives $10x+1$ and sum 104, demonstrating why a lazy-tag order bug can pass commutative-addition tests.

**Exercise 125.R2 (historical ownership).** A persistent tree copies the root but mutates its existing left child. What test detects the error? **Solution.** Query the changed index through an older root and compare with that version's original array. The older answer must remain unchanged. Test branching from an old version, not only a linear sequence of newest-version updates.

**Exercise 125.R3 (rollback no-op).** Must a failed union append a history record? **Solution.** Not when snapshots store history lengths, as above; no state changed. A different interface that promises to undo exactly one attempted union per call needs a no-op marker. State which operation is being counted.

**Exercise 125.R4 (matching trap).** Left vertices $a,b$ have allowed partners $a:\lbrace1,2\rbrace$ and $b:\lbrace1\rbrace$. Explain an augmenting path after choosing $a\to1$. **Solution.** Follow $b\to1\to a\to2$, reversing the matched middle edge. The resulting matching is $b\to1,a\to2$ of size two. A greedy algorithm without reassignment gets stuck at one.

**Exercise 125.R5 (minimum cut).** Source edges to $a,b$ have capacities 4 and 3; edges $a\to t,b\to t$ have capacities 2 and 8, with no other edges. **Solution.** Send 2 through $a$ and 3 through $b$, totaling 5. The cut with source side $\lbrace s,a\rbrace$ has capacity $3+2=5$, certifying that 6 is impossible.

**Exercise 125.R6 (boundary convention).** What hull should the laboratory return for four collinear distinct points? **Solution.** Only the two extreme endpoints. Popping on zero orientation deliberately excludes intermediate boundary points. If the interface asks for every boundary point, change both the turn rule and duplicate/all-collinear handling and test the new convention.

**Exercise 125.R7 (reservoir merge).** Two shards contain 10 and 990 items and each provides one uniform sampled item. How do you choose one global sample? **Solution.** Choose the first shard's sample with probability $10/1000$ and the second with probability $990/1000$. Every original item then has probability $1/1000$. Choosing the two samples equally overrepresents the small shard by a factor of 50.

**Exercise 125.R8 (Bloom sizing).** Estimate bits per key for false-positive target 1%, with optimal hashing. **Solution.** $m/n=-\ln(.01)/(\ln2)^2\approx9.59$ bits per key, and $h\approx6.64$, so about seven hashes. This is an approximation under the model, not a guarantee against adversarial hash behavior or corrupted state.

**Exercise 125.R9 (pseudo-polynomial).** Why is an $O(nW)$ subset-sum algorithm not polynomial in the ordinary input length? **Solution.** Writing target $W$ in binary uses $O(\log W)$ bits. Increasing that length by one can double $W$ and hence double the runtime. It may still be ideal when the numerical target is small.

**Exercise 125.R10 (DP optimization challenge).** An interviewer proposes restricting split points because they were monotone in ten random examples. Is that a proof? **Solution.** No. Derive the relevant inequality or structural theorem for the cost, or keep the correct unrestricted recurrence. Exhaustive small counterexample search is useful evidence for debugging, but cannot establish the condition for unbounded inputs. Explain the reliable baseline and the optimization's conditional status.

## Fundamentals and follow-up

### Flow and cut bounds

**Fundamentals.** A source has two outgoing edges of capacities 3 and 4. What upper bound do they place on total flow from the source?

**Follow-up.** Find the maximum flow through two disjoint directed paths from source to sink with edge capacities $(3,2)$ and $(4,5)$. Give a cut certifying optimality.

### Worked solutions

**Fundamentals.** At most seven units can leave the source on those edges. This upper bound holds regardless of capacity farther downstream.

**Follow-up.** Send 2 on the first path and 4 on the second, respecting both edges of each path. Put the source and the first path's intermediate vertex on the source side, and the second intermediate vertex and sink on the other side. The crossing capacities are 2 and 4. No flow can exceed their sum, so 6 is optimal.

## Further reading

Robert Tarjan, "Depth-first search and linear graph algorithms" (SIAM Journal on Computing, 1972), introduced low-link values, bridges, articulation points and the one-pass SCC algorithm; Micha Sharir, "A strong-connectivity algorithm and its applications in data flow analysis" (1981), presents the two-pass algorithm usually attributed to Kosaraju. Bengt Aspvall, Michael Plass and Robert Tarjan, "A linear-time algorithm for testing the truth of certain quantified Boolean formulas" (Information Processing Letters, 1979), solves 2-SAT. Lester Ford and Delbert Fulkerson, "Maximal flow through a network" (1956); Jack Edmonds and Richard Karp (1972); Yefim Dinitz (1970). John Hopcroft and Richard Karp, "An $n^{5/2}$ algorithm for maximum matchings in bipartite graphs" (1973). Harold Kuhn, "The Hungarian method for the assignment problem" (1955). Daniel Sleator and Robert Tarjan, "A data structure for dynamic trees" (1983), is the origin of heavy–light ideas. Michael Bender and Martín Farach-Colton, "The LCA problem revisited" (2000). Kleinberg and Tardos, *Algorithm Design*, chapter 7 (network flow and its applications, including project selection and image segmentation), is the clearest textbook treatment of reductions to flow. The CP-Algorithms articles on LCA, HLD, centroid decomposition, 2-SAT, Dinic and min-cost flow are practical references.

**Primary course material (Appendix G).** [G01: Algorithms](source:G01); [G04: Competitive Programmer's Handbook](source:G04).
