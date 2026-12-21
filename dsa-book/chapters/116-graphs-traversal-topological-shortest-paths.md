# Graphs: traversal, topological order, shortest paths, and grids

A map has junctions and roads. A build system has jobs and prerequisites. Both can be described as a graph, with a vertex for each thing and an edge for each connection. The meaning of an edge decides which algorithm fits. A one-way road changes reachability, and a travel time changes what it means for a route to be shortest.

When you draw a small graph, also write down the question the search must answer. Finding one route, counting equally short routes, and ordering work by prerequisites each require different information from the traversal.

## Vocabulary

A graph $G=(V,E)$ is **directed** if edges have a direction ($u\to v$) and **undirected** otherwise. It is **weighted** if edges carry numbers (lengths, costs, capacities). A **path** is a sequence of vertices joined by edges; it is **simple** if no vertex repeats. A **cycle** is a path that returns to its start. An undirected graph is **connected** if every pair of vertices is joined by a path; its maximal connected subgraphs are its **connected components**. A directed graph is **strongly connected** if every vertex can reach every other; it is a **DAG** (directed acyclic graph) if it has no directed cycle. The **degree** of a vertex is its number of incident edges (in-degree and out-degree for directed graphs). In a graph with $n$ vertices, $m\le n(n-1)/2$ (undirected, simple); a graph is **sparse** if $m$ is close to $n$ and **dense** if $m$ is close to $n^2$. Complexity is always expressed in both $V$ and $E$ (Chapter 108).

## Representations

An **adjacency list** stores, for each vertex, the list of its neighbours (with weights if any): $O(V+E)$ memory, iteration over a vertex's neighbours in time proportional to its degree, and an edge-existence test in $O(\deg)$ (or $O(1)$ expected with sets). In Python, a `defaultdict(list)` built from an edge list, or a list of lists when vertices are $0..n-1$. For an undirected graph, add each edge in both directions; forgetting the reverse edge is a common bug.

An **adjacency matrix** stores an $n\times n$ table of edge indicators or weights: $O(V^2)$ memory, $O(1)$ edge tests, $O(V)$ to list a vertex's neighbours. It suits dense graphs and algorithms that are naturally cubic (Floyd–Warshall).

**Implicit graphs** are never stored: the neighbours of a state are generated on demand. Grids (neighbours are adjacent cells), puzzles (neighbours are states one move away), and word ladders (neighbours are words differing in one letter) are implicit graphs, often too large to build but small enough to explore partially.

## Depth-first search

DFS explores as far as possible along each branch before backtracking: from a vertex, visit an unvisited neighbour, recursively, and return when no unvisited neighbour remains. A `visited` set ensures each vertex is processed once, so DFS runs in $O(V+E)$: each vertex is entered once and each adjacency list scanned once (each undirected edge twice). It uses $O(V)$ memory for the visited set and up to $O(V)$ for the stack.

The recursive form is natural; the iterative form uses an explicit stack, which is necessary in Python when the graph can have long paths (a path of $10^5$ vertices exceeds the recursion limit, Chapter 106). The two forms can visit vertices in different orders: the recursive version processes the first neighbour's entire subtree before looking at the second neighbour, while a simple iterative version that pushes all neighbours at once does not reproduce the recursive pre- and postorder exactly. When the order matters (topological sorting by finishing times, low-link computations in Chapter 125), the iterative version must emulate the recursion by keeping, for each vertex on the stack, an iterator over its remaining neighbours.

DFS answers reachability (is $t$ reachable from $s$?), finds connected components, detects cycles, produces topological orders and solves many backtracking problems on implicit graphs. It does **not** find shortest paths in general: it may reach a vertex by a long detour first.

## Breadth-first search

BFS explores vertices in order of their distance (in edges) from the source, using a FIFO queue. It visits all vertices at distance 1, then all at distance 2, and so on.

```python
# fragment
from collections import deque

def bfs(adj, s):
    dist = {s: 0}
    queue = deque([s])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if v not in dist:        # mark when enqueued, not when dequeued
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist
```

**Correctness: BFS computes shortest path lengths in unweighted graphs.** Claim: vertices are dequeued in non-decreasing order of `dist`, the queue holds at most two distinct distance values ($d$ and $d+1$) at any time, and when a vertex is first discovered, `dist` equals its true distance $\delta$. By induction on $k$, assume every vertex at true distance at most $k$ is discovered with the correct value, and that all of them are dequeued before any vertex with `dist` larger than $k$. Take $v$ with $\delta(v)=k+1$. A vertex adjacent to $v$ has true distance at least $k$ (otherwise $\delta(v)$ would be at most $k$), so no vertex dequeued while vertices at distance less than $k$ are being processed can discover $v$. Some neighbour $u$ of $v$ has $\delta(u)=k$ (its predecessor on a shortest path), so $v$ is discovered while the vertices at distance $k$ are being dequeued, by one of them, and receives `dist[v]` $=k+1$. Vertices discovered then are appended after all vertices at distance $k$, which keeps the dequeue order non-decreasing.

**Marking when enqueued** (rather than when dequeued) ensures each vertex enters the queue once. Marking on dequeue lets a vertex be enqueued once per discovering neighbour, which is still correct for distances but can multiply the queue size by the degree and, on dense graphs, turn $O(V+E)$ into much worse memory use.

**Reconstructing a path**: record `parent[v] = u` when $v$ is discovered, then follow parents back from the target and reverse.

### Check two search frontiers in a word ladder

Words are adjacent when they have the same length and differ in exactly one character. Shortest path length here counts words, including both endpoints. Start a breadth-first frontier at each endpoint and expand one whole level at a time, choosing the smaller current frontier. Store the number of edges from the appropriate endpoint for each visited word. An edge that reaches a word visited from the other side gives a complete path. Take the smallest candidate total among meetings in the current expansion. Every shorter complete path would already have connected the two explored depth ranges, so the first level that meets suffices. For directed graphs, expansion from the goal needs predecessor edges. Word transformations are symmetric.

Return zero if there is no path. A word equal to the starting word needs no transformation and yields length one. In other cases the target must be among the permitted words.

```python
def word_ladder_bidirectional(start, target, words):
    if start == target:
        return 1
    allowed = {word for word in words if len(word) == len(start)}
    if target not in allowed:
        return 0
    allowed.add(start)
    letters = sorted(set("".join(allowed)))
    frontier, other_frontier = {start}, {target}
    distances, other_distances = {start: 0}, {target: 0}

    while frontier and other_frontier:
        if len(frontier) > len(other_frontier):
            frontier, other_frontier = other_frontier, frontier
            distances, other_distances = other_distances, distances
        following = set()
        best = None
        for word in frontier:
            next_distance = distances[word] + 1
            for i, current in enumerate(word):
                for replacement in letters:
                    if replacement == current:
                        continue
                    neighbor = word[:i] + replacement + word[i + 1:]
                    if neighbor not in allowed:
                        continue
                    if neighbor in other_distances:
                        path_words = next_distance + other_distances[neighbor] + 1
                        best = path_words if best is None else min(best, path_words)
                    if neighbor not in distances:
                        distances[neighbor] = next_distance
                        following.add(neighbor)
        if best is not None:
            return best
        frontier = following
    return 0

assert word_ladder_bidirectional("hit", "cog", ["hot", "dot", "dog", "lot", "log", "cog"]) == 5
assert word_ladder_bidirectional("a", "a", []) == 1
assert word_ladder_bidirectional("a", "b", ["b"]) == 2
assert word_ladder_bidirectional("aaa", "bbb", ["bbb"]) == 0
```

### Return every shortest word ladder

For the length-only problem, it is enough to remember the distance to each word. To list all shortest paths, also remember every predecessor from the previous layer. If one path first reaches a word from a vertex at distance $d$, assign the new word distance $d+1$. If another vertex at distance $d$ reaches the same word, keep that predecessor too. A later edge from a greater distance cannot be part of a shortest path to the word. When the target is first discovered, finish processing its predecessor layer, then stop expanding deeper paths. Backtrack from the target along the predecessor links. Each link reduces distance by one, so even if the original graph has cycles, the predecessor links cannot loop.

For hit to cog, a dictionary containing hot, dot, dog, lot, log and cog gives two shortest ladders. They share hot, diverge at the next step, and meet again at cog. Recording only the first predecessor of cog loses one answer. A target equal to the start gives one path containing just that word.

```python
from collections import defaultdict, deque

def all_shortest_word_ladders(start, target, words):
    if start == target:
        return [[start]]
    allowed = {word for word in words if len(word) == len(start)}
    if target not in allowed:
        return []
    allowed.add(start)

    buckets = defaultdict(list)
    for word in sorted(allowed):
        for i in range(len(word)):
            buckets[i, word[:i], word[i + 1:]].append(word)
    distance = {start: 0}
    predecessors = defaultdict(list)
    pending = deque([start])
    target_distance = None
    while pending:
        word = pending.popleft()
        next_distance = distance[word] + 1
        if target_distance is not None and next_distance > target_distance:
            break
        for i in range(len(word)):
            for neighbor in buckets[i, word[:i], word[i + 1:]]:
                if neighbor not in distance:
                    distance[neighbor] = next_distance
                    pending.append(neighbor)
                if distance[neighbor] == next_distance:
                    predecessors[neighbor].append(word)
                    if neighbor == target:
                        target_distance = next_distance

    if target not in distance:
        return []

    def paths_to(word):
        if word == start:
            yield [start]
        else:
            for prev in predecessors[word]:
                for prefix in paths_to(prev):
                    yield prefix + [word]

    return list(paths_to(target))

assert sorted(all_shortest_word_ladders(
    "hit", "cog", ["hot", "dot", "dog", "lot", "log", "cog"]
)) == [["hit", "hot", "dot", "dog", "cog"], ["hit", "hot", "lot", "log", "cog"]]
assert all_shortest_word_ladders("a", "a", []) == [["a"]]
assert all_shortest_word_ladders("aa", "bb", ["bb"]) == []
```

The work includes building and scanning the neighbor buckets and storing the qualifying predecessor edges. It also includes listing the paths themselves. Their number can be exponential in the shortest-path length, so returning them all needs output-sensitive time and space. This small reference uses recursive reconstruction and list copies. A streaming interface with an explicit stack and a reusable path buffer is appropriate when paths are deep or the caller cannot store them all.

### Count shortest paths without counting longer routes

Suppose an unweighted directed graph has edges A → B, A → C, B → D, C → D and B → C. A path's length is its number of edges. From A to D, the routes A → B → D and A → C → D both have length two. A → B → C → D has length three. How can breadth-first search count the first two paths while ignoring the third?

Keep a distance and a path count for each reached vertex. Begin with distance zero and count one at A. The count of one represents the path containing only A. When an edge first reaches a vertex, set its distance to the parent's distance plus one and copy the parent's count. When another parent reaches it with the same candidate distance, add that parent's count. The paths through different last edges are disjoint. Any edge that would increase the already known distance contributes nothing. Here B and C both have distance one. B → C would reach C at distance two, so it leaves C's count alone. The two edges into D both propose distance two, so D's count is two.

```python
from collections import deque

def shortest_path_counts(graph, source):
    distance, ways = {source: 0}, {source: 1}
    queue = deque([source])
    while queue:
        vertex = queue.popleft()
        next_distance = distance[vertex] + 1
        for neighbor in graph.get(vertex, ()):
            if neighbor not in distance:
                distance[neighbor] = next_distance
                ways[neighbor] = 0
                queue.append(neighbor)
            if distance[neighbor] == next_distance:
                ways[neighbor] += ways[vertex]
    return distance, ways

distance, ways = shortest_path_counts({"A": ["B", "C"], "B": ["D", "C"], "C": ["D"]}, "A")
assert (distance["D"], ways["D"]) == (2, 2)
assert (distance["C"], ways["C"]) == (1, 1)
assert shortest_path_counts({}, "A") == ({"A": 0}, {"A": 1})
```

The queue processes every distance-$`d`$ vertex before any distance-$`(d+1)`$ vertex. That is why a parent's count is complete before its outgoing edges are processed. Each reachable edge is examined once. The $O(V+E)$ bound counts arithmetic operations; storing exact counts can require more bits on large graphs. If parallel edges represent the same route, deduplicate them before counting.

## Connected components and cycles

**Counting components** in an undirected graph: run DFS or BFS from each unvisited vertex; each run discovers one component. $O(V+E)$. Union–find (Chapter 117) does the same incrementally as edges arrive.

**Cycle detection in an undirected graph**: during DFS, an edge to an already-visited vertex that is not the parent of the current vertex closes a cycle. (Parallel edges between the same pair count as a cycle; handle them by tracking the edge used rather than the parent vertex, if they can occur.) Alternatively, union–find reports a cycle when an edge joins two vertices already in the same component.

**Cycle detection in a directed graph** needs more than a visited set: reaching an already-visited vertex does not imply a cycle, because the vertex may have been fully explored through another branch (in the graph $a\to b$, $a\to c$, $c\to b$, DFS from $a$ visits $b$, then via $c$ reaches $b$ again, without any cycle). The standard method colours vertices: **white** (unvisited), **grey** (on the current DFS path, still being explored), **black** (finished). An edge to a **grey** vertex is a back edge to an ancestor on the current path, which closes a cycle; an edge to a black vertex does not. Kahn's algorithm (below) detects cycles too: a directed graph is acyclic if and only if repeatedly removing vertices of in-degree zero removes all vertices.

## Grids as graphs

A grid of $m\times n$ cells is a graph whose vertices are cells and whose edges join cells sharing a side (4-connectivity) or also a corner (8-connectivity). It has $O(mn)$ vertices and edges, so traversals cost $O(mn)$. Neighbours are generated with a list of direction offsets and bounds checks. A visited set of `(row, col)` pairs, a boolean matrix, or overwriting the grid itself (marking land as water once visited) prevents revisiting; overwriting saves memory but destroys the input, so ask whether that is allowed.

**Number of islands**: each DFS or BFS from an unvisited land cell marks one island. **Max area of island**: the DFS returns the count. **Flood fill**: recolour the component of the start cell (if the new colour equals the old colour, return immediately, otherwise the traversal never terminates when it uses the colour itself as the visited marker).

**Surrounded regions** (capture regions of `O` not connected to the border) inverts the question: instead of testing each region for border contact, start a traversal from every border `O`, marking the safe cells; everything else unmarked is captured. **Pacific Atlantic water flow** similarly starts from each ocean's border cells and traverses "uphill" (to neighbours of equal or greater height), and the answer is the intersection of the two reachable sets. Reversing the direction of the search, from the targets rather than from each source, turns many quadratic solutions into linear ones.

**Multi-source BFS.** When the question is the distance from each cell to the nearest of several sources (rotting oranges spreading minute by minute, distance to the nearest zero in a binary matrix, distance to the nearest gate), put **all** sources in the queue initially with distance 0. The BFS then expands in layers of increasing distance from the set of sources, and each cell is reached first from its nearest source. Correctness follows from the single-source proof applied to a virtual super-source connected to all sources by zero-length edges. Running a separate BFS from each source would cost $O(k\thinspace mn)$.

### Two grid directions and a shared queue

Water can travel from a cell to an adjacent cell of no greater height. To find the cells that can reach both oceans, run the search backward. Start one search on the top and left edges, the other at the bottom and right edges. Each traversal can move uphill or stay at the same height, because that is the reverse of an allowed water step. Take the intersection of the two visited sets. Each ocean needs a separate visited set. If they share one, reaching a cell from the first ocean can prevent it from being marked for the second.

For a grid of rooms, walls and gates, put every gate into one BFS queue at distance zero. Update only unvisited rooms. The first time a room is reached, the layer number is its minimum distance to any gate. Walls are blocked and rooms unreachable from all gates keep the initial infinity value.

```python
from collections import deque

def four_neighbors(r, c, rows, cols):
    for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
        if 0 <= rr < rows and 0 <= cc < cols:
            yield rr, cc

def cells_reaching_both_oceans(heights):
    if not heights or not heights[0]:
        return set()
    rows, cols = len(heights), len(heights[0])

    def uphill(starts):
        visited = set(starts)
        queue = deque(visited)
        while queue:
            r, c = queue.popleft()
            for nr, nc in four_neighbors(r, c, rows, cols):
                if (nr, nc) not in visited and heights[nr][nc] >= heights[r][c]:
                    visited.add((nr, nc))
                    queue.append((nr, nc))
        return visited

    first = [(0, c) for c in range(cols)] + [(r, 0) for r in range(rows)]
    second = [(rows - 1, c) for c in range(cols)] + [(r, cols - 1) for r in range(rows)]
    return uphill(first) & uphill(second)

def fill_gate_distances(rooms):
    if not rooms or not rooms[0]:
        return
    rows, cols = len(rooms), len(rooms[0])
    queue = deque((r, c) for r in range(rows) for c in range(cols) if rooms[r][c] == 0)
    while queue:
        r, c = queue.popleft()
        for nr, nc in four_neighbors(r, c, rows, cols):
            if rooms[nr][nc] == float("inf"):
                rooms[nr][nc] = rooms[r][c] + 1
                queue.append((nr, nc))

assert cells_reaching_both_oceans([[1, 2], [4, 3]]) == {(0, 1), (1, 0), (1, 1)}
unreached = float("inf")
room_fixture = [[0, -1, unreached], [unreached, -1, unreached], [unreached, unreached, -1]]
fill_gate_distances(room_fixture)
assert room_fixture == [[0, -1, unreached], [1, -1, unreached], [2, 3, -1]]
```

Both algorithms take time linear in the number of grid cells and may store a queue or visited set of that size. The room routine changes the supplied grid. Clone its rows first if the caller needs both the old and new states.

### Count island shapes under translation

Two islands have the same shape when translating one makes its land cells coincide with the other. Rotation and reflection are different unless the problem explicitly allows them. For each four-neighbor component, choose its lexicographically first cell as an anchor. Subtract that cell's row and column from each occupied position. A translation changes every position and the anchor by the same amount, so the set of offsets is unchanged. Equal offset sets also imply that aligning the anchors makes every cell coincide. Store each offset set once.

```python
def distinct_islands_translation(grid):
    seen = set()
    shapes = set()
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    for r in range(rows):
        for c in range(cols):
            if not grid[r][c] or (r, c) in seen:
                continue
            seen.add((r, c))
            pending = [(r, c)]
            offsets = set()
            while pending:
                rr, cc = pending.pop()
                offsets.add((rr - r, cc - c))
                for nr, nc in four_neighbors(rr, cc, rows, cols):
                    if grid[nr][nc] and (nr, nc) not in seen:
                        seen.add((nr, nc))
                        pending.append((nr, nc))
            shapes.add(frozenset(offsets))
    return len(shapes)

shape_grid = [[1, 1, 0, 1, 1, 0, 0],
              [0, 0, 0, 0, 0, 0, 1],
              [0, 0, 0, 0, 0, 0, 1]]
assert distinct_islands_translation(shape_grid) == 2
assert distinct_islands_translation([]) == 0
```

## Bipartite graphs

A graph is **bipartite** if its vertices can be split into two sets with every edge between the sets; equivalently, if it can be 2-coloured. Test it by BFS or DFS colouring each component: give the start colour 0, each neighbour the opposite colour, and report failure if an edge joins two vertices of the same colour. A graph is bipartite **if and only if it has no odd cycle**: an odd cycle cannot be 2-coloured (colours alternate around the cycle and an odd length returns to the start with the wrong colour), and conversely, if BFS colouring fails on an edge $(u,v)$ with $u$ and $v$ at the same BFS depth parity, the two BFS-tree paths to their lowest common ancestor plus the edge form an odd cycle. "Possible bipartition" (split people into two groups so that no pair of people who dislike each other is together) is exactly this test.

### Clone a graph with cycles

A graph clone must preserve which references point to the same vertex. Memoize by the identity of the original node, not by its label, because two nodes may have the same label. Record a vertex's clone before exploring its neighbors. That lets an edge back to a visited vertex reuse the clone instead of starting another traversal. Preserve neighbor order and repeated edges if they are part of the interface. In this example, a node can also have an edge to itself.

```python
class GraphVertex:
    def __init__(self, value):
        self.value = value
        self.neighbors = []

def clone_component(root):
    if root is None:
        return None
    clones = {id(root): GraphVertex(root.value)}
    queue = deque([root])
    while queue:
        node = queue.popleft()
        copy_node = clones[id(node)]
        for neighbor in node.neighbors:
            key = id(neighbor)
            if key not in clones:
                clones[key] = GraphVertex(neighbor.value)
                queue.append(neighbor)
            copy_node.neighbors.append(clones[key])
    return clones[id(root)]

first_node, second_node = GraphVertex(7), GraphVertex(7)
first_node.neighbors = [second_node, first_node, second_node]
second_node.neighbors = [first_node]
copied = clone_component(first_node)
assert copied is not first_node and copied.neighbors[0] is not second_node
assert copied.neighbors[0] is copied.neighbors[2]
assert copied.neighbors[0].neighbors[0] is copied
assert copied.neighbors[1] is copied
```

## Topological sorting

A **topological order** of a directed graph lists its vertices so that every edge goes from an earlier vertex to a later one: an order of tasks that respects dependencies. It exists if and only if the graph is a DAG: a cycle forces each of its vertices to come before the next, which is impossible, and every DAG has a vertex of in-degree zero (otherwise following incoming edges backwards forever would revisit a vertex, giving a cycle), which can be placed first and removed, by induction.

**Kahn's algorithm** turns that proof into code: compute in-degrees; put all vertices of in-degree zero in a queue; repeatedly remove one, append it to the order, and decrement the in-degrees of its successors, enqueueing those that reach zero. If the order contains all vertices, it is a topological order; otherwise the remaining vertices contain a cycle. $O(V+E)$. Using a min-heap instead of a queue gives the lexicographically smallest order.

**DFS-based topological sort**: a vertex is finished (coloured black) only after all its successors are finished, so listing vertices in **reverse order of finishing time** gives a topological order, while grey-vertex detection reports cycles.

**Course schedule** problems are topological sorting: can all courses be taken (is the prerequisite graph acyclic?), and in which order. **Alien dictionary** (recover the letter order from a sorted list of words in an unknown alphabet) builds edges from the first differing letter of each adjacent pair of words, then sorts topologically; the trap is a word followed by its own proper prefix (`"abc"` before `"ab"`), which makes the input invalid.

**Dynamic programming on DAGs.** Because a topological order processes every vertex after all its predecessors, any recurrence over predecessors can be evaluated in that order: longest path in a DAG (which is NP-hard in general graphs but linear in DAGs), number of paths from $s$ to $t$, earliest completion time of tasks with durations (the critical path), shortest paths with negative weights in a DAG. Memoized DFS computes the same quantities in reverse topological order. Chapter 119 notes that every dynamic program is a DAG of subproblems.

## Shortest paths

The shortest-path algorithm depends on the edge weights:

| Edge weights | Algorithm | Time |
|---|---|---|
| none (unit) | BFS | $O(V+E)$ |
| 0 or 1 | 0–1 BFS with a deque | $O(V+E)$ |
| non-negative | Dijkstra with a binary heap | $O((V+E)\log V)$ |
| any, DAG | relax in topological order | $O(V+E)$ |
| any, possibly negative, single source | Bellman–Ford | $O(VE)$ |
| any, all pairs | Floyd–Warshall | $O(V^3)$ |

**0–1 BFS.** With weights 0 and 1, use a deque: when relaxing an edge of weight 0, push the neighbour to the front; of weight 1, to the back. The deque then holds at most two distance values in order, as BFS's queue does, and each vertex is finalized when first popped with its final distance (it may be pushed more than once; skip outdated entries). Problems with "free" and "costly" moves (minimum obstacles to remove, minimum cost to make a path valid by changing arrow directions) are 0–1 BFS.

**Dijkstra's algorithm.** Maintain tentative distances; repeatedly take the unfinalized vertex with the smallest tentative distance, finalize it, and relax its outgoing edges ($`\text{dist}[v]\leftarrow\min(\text{dist}[v],\text{dist}[u]+w(u,v))`$). With a binary heap and lazy deletion (push a new entry on every improvement; skip popped entries whose distance is larger than the recorded one), each edge causes at most one push: $O((V+E)\log V)$.

*Correctness (for non-negative weights).* Invariant: when a vertex $u$ is popped with a non-stale entry, $\text{dist}[u]=\delta(u)$. Suppose not, and let $u$ be the first vertex popped with $\text{dist}[u]>\delta(u)$. Consider a shortest path from $s$ to $u$ and the first vertex $y$ on it that is not yet finalized, with predecessor $x$ on the path finalized (correctly, by minimality of $u$). When $x$ was finalized, the edge $(x,y)$ was relaxed, so $\text{dist}[y]=\delta(y)$. Since weights are non-negative, $\delta(y)\le\delta(u)< \text{dist}[u]$, so $y$ would have been popped before $u$: a contradiction. The argument uses non-negativity in $\delta(y)\le\delta(u)$; with a negative edge after $y$ the inequality fails, and Dijkstra can finalize a vertex too early. Example: edges $s\to a$ (2), $s\to b$ (3), $b\to a$ ($-2$); Dijkstra finalizes $a$ at distance 2, but the path through $b$ has length 1. A subtlety: the lazy-deletion implementation, which skips only entries whose distance is outdated and never marks vertices as finished, re-pushes $a$ when its distance improves and returns the correct value on this example. It has then stopped being Dijkstra's algorithm. With negative edges it becomes a label-correcting method that can reprocess vertices exponentially many times in the worst case, so correctness with negative weights still requires Bellman–Ford, or Johnson's reweighting for all pairs.

**Bellman–Ford** relaxes every edge $V-1$ times. After iteration $i$, $\text{dist}[v]$ is at most the length of the shortest path to $v$ using at most $i$ edges; since a shortest path without negative cycles has at most $V-1$ edges, $V-1$ iterations suffice. A further iteration that still improves some distance proves a **negative cycle** reachable from the source (in which case shortest paths are undefined). $O(VE)$. **Cheapest flights within $k$ stops** is Bellman–Ford limited to $k+1$ iterations, where each iteration must relax from a **copy** of the previous iteration's distances; otherwise a distance updated in the current iteration propagates further in the same iteration, allowing paths with more edges than allowed.

**Floyd–Warshall** computes all-pairs distances with a dynamic program over intermediate vertices: $d_k(i,j)=\min(d_{k-1}(i,j),\ d_{k-1}(i,k)+d_{k-1}(k,j))$, where $d_k$ allows intermediate vertices among the first $k$. The three nested loops must have $k$ outermost; the table can be updated in place. $O(V^3)$ time, $O(V^2)$ memory; a negative diagonal entry reveals a negative cycle. For sparse graphs with non-negative weights, running Dijkstra from every vertex is faster, $O(V(V+E)\log V)$.

**Variants of the objective.** Dijkstra's argument works for any path cost that is monotone along paths: the **minimax path** (minimize the maximum edge weight along the path, as in "path with minimum effort" or "swim in rising water") uses $\max(\text{dist}[u],w)$ instead of $\text{dist}[u]+w$; the **maximum-probability path** multiplies probabilities in $[0,1]$ and maximizes (or adds negative logarithms and minimizes). Minimax paths can also be found by binary search on the threshold with a BFS, or by adding edges in increasing weight order with union–find until source and target connect (the minimax path lies in the minimum spanning tree, Chapter 117).

**A\* search** speeds up a single-pair search with a **heuristic** $h(v)$ estimating the remaining distance to the target, ordering the heap by $\text{dist}[v]+h(v)$. If $h$ is **admissible** (never overestimates) and **consistent** ($`h(u)\le w(u,v)+h(v)`$), A* finds shortest paths and finalizes each vertex once; with $h=0$ it is Dijkstra. On grids, the Manhattan distance is a consistent heuristic for 4-directional unit moves.

**Bidirectional BFS** searches from the source and the target simultaneously and stops when the frontiers meet; with branching factor $b$ and distance $d$, it explores about $2b^{d/2}$ states instead of $b^d$, which matters for word ladders and puzzles. Always expand the smaller frontier.

### Why the weight condition changes the algorithm

Start with edges from $s$ to $a$ of weight 2, from $s$ to $b$ of weight 3, and from $b$ to $a$ of weight $-2$. A tentative distance is the total cost of the best path found so far. Immediately after processing $s$, the two tentative distances are 2 and 3. If an algorithm accepts the first popped distance to $a$ as final, it returns 2. Yet the path through $b$ costs $3-2=1$.

With nonnegative edge weights, the cost along a path is nondecreasing. To see the consequence, suppose a still-unexplored path could reach $a$ at less than 2. Its first unprocessed vertex would have path cost at most the path's final cost, hence less than 2. Its predecessor has already been processed, so this cheaper prefix would already have supplied a heap entry with priority below 2. The negative edge in the example invalidates precisely that step. The prefix to $b$ is more expensive than the complete improvement to $a$.

### Practice with a free edge and a paid edge

A graph has edges $s\to a$ of cost 1, $s\to b$ of cost 0 and $b\to a$ of cost 0. Ordinary BFS finds a one-edge route to $a$ and can report cost 1, whereas the two-edge route through $b$ costs 0. In 0–1 BFS, relax both edges from $s$. Put $b$ at the front of the deque because its edge costs zero and put $a$ at the back. Expanding $b$ improves $a$ from cost 1 to 0 and puts the improved entry at the front. That is why marking $a$ final when it first enters the deque would be wrong. If you store distances with queued entries, ignore the entry with cost 1 when it eventually reaches the front.

### Dijkstra without a heap

For a dense graph, it can be simpler to find the next vertex by scanning the distance array. Mark the best unvisited vertex final and relax its outgoing edges. Finding the minimum takes $O(V)$ per vertex, and relaxation scans each outgoing edge once, for total time $O(V^2+E)$ and $O(V)$ extra space. The same nonnegative-weight argument used for heap-based Dijkstra applies, because both select a vertex of minimum tentative distance. Stop when every unvisited vertex still has infinite tentative distance.

```python
def dijkstra_scan(adjacency, source):
    size = len(adjacency)
    distances = [float("inf")] * size
    distances[source] = 0
    done = [False] * size
    for _ in range(size):
        u = min((v for v in range(size) if not done[v]), key=distances.__getitem__)
        if distances[u] == float("inf"):
            break
        done[u] = True
        for v, weight in adjacency[u]:
            distances[v] = min(distances[v], distances[u] + weight)
    return distances

assert dijkstra_scan([[(1, 5), (2, 0)], [], [(1, 2)], []], 0) == [0, 2, 0, float("inf")]
```

## State-space search

Many problems are shortest-path problems on a graph of **states** that the problem never mentions. *Open the lock* (four wheels, deadends, minimum turns to reach a target code): states are the $10^4$ codes, edges are single-wheel turns, BFS. *Word ladder*: states are words; generating neighbours by trying all one-letter substitutions and checking a set costs $O(L\cdot26)$ per word, better than comparing against all words; intermediate "wildcard" patterns (`h*t`) group words as an alternative. *Sliding puzzle*: states are board configurations encoded as strings or tuples. *Shortest path to collect all keys*: the state must include which keys have been collected, so it is (cell, bitmask of keys), and BFS runs over $mn\cdot2^k$ states. The general lesson: **the state must contain everything that determines the future**; if two situations with the same position but different keys are merged into one state, the search becomes wrong.

### Practice with a shortest path and a limited resource

A graph has unit-length moves from $s$ to $a$ and $s$ to $b$, and from $b$ to $a$. The direct move from $s$ to $a$ consumes one battery charge. The route through $b$ consumes none. The only exit from $a$ to $t$ consumes one charge, and the traveler starts with one. If the search marks only vertex $a$ as visited, the direct route can prevent it from considering the later arrival through $b$. The direct route cannot reach $t$.

A BFS state is the pair of current vertex and remaining charge. Start from $(s,1)$. The direct move reaches $(a,0)$ and the route through $b$ reaches $(a,1)$. The first state cannot use the exit, while the second reaches $(t,0)$ in three moves. With initial integer budget $B$, there are at most $V(B+1)$ states for a graph of $V$ vertices. Mark states when enqueuing them and stop when the first target state is dequeued, since every move costs one in the shortest-path objective. If edges have different travel times, use a weighted shortest-path algorithm on the same expanded state space.

### Practice with one half-price edge

A directed graph has nonnegative integer travel prices. You can pay half price on at most one edge. To keep half units exact, scale all costs by two. A full-price traversal of an edge of price $w$ then adds $2w$, and a discounted traversal adds $w$. A state is $(v,u)$, where $v$ is the current vertex and $u$ records whether the coupon has already been used. Normal transitions keep $u$ unchanged. A discount transition moves from unused to used. All transition costs are nonnegative, so Dijkstra can stop at the first state that reaches the destination. If the coupon must be used, only destination states with $u=1$ qualify. If the rules round prices, specify how that rounding works before choosing units.

```python
from fractions import Fraction
from heapq import heappop, heappush

def cheapest_with_coupon(adjacency, source, target):
    distance = [[float("inf"), float("inf")] for _ in adjacency]
    distance[source][0] = 0
    heap = [(0, source, 0)]
    while heap:
        cost, vertex, used = heappop(heap)
        if cost != distance[vertex][used]:
            continue
        if vertex == target:
            return Fraction(cost, 2)
        for neighbor, price in adjacency[vertex]:
            full = cost + 2 * price
            if full < distance[neighbor][used]:
                distance[neighbor][used] = full
                heappush(heap, (full, neighbor, used))
            if not used:
                discounted = cost + price
                if discounted < distance[neighbor][1]:
                    distance[neighbor][1] = discounted
                    heappush(heap, (discounted, neighbor, 1))
    return None

assert cheapest_with_coupon([[(1, 3), (2, 11)], [(2, 4)], []], 0, 2) == 5
assert cheapest_with_coupon([[(1, 3)], []], 0, 1) == Fraction(3, 2)
assert cheapest_with_coupon([[], []], 0, 1) is None
assert cheapest_with_coupon([[]], 0, 0) == 0
```

## Euler paths

An **Euler path** uses every edge exactly once. In an undirected connected graph, it exists if and only if zero or two vertices have odd degree (an Euler circuit, returning to the start, requires zero); in a directed graph, if and only if at most one vertex has out-degree one more than in-degree (the start), at most one has in-degree one more than out-degree (the end), all others are balanced, and the edges are connected. **Hierholzer's algorithm** builds it in $O(E)$: walk from the start, always taking an unused edge, until stuck; the vertex where one gets stuck is appended to the path in post-order, and the walk backtracks to the most recent vertex with unused edges. **Reconstruct itinerary** (use all airline tickets once, lexicographically smallest itinerary) is Hierholzer's algorithm with neighbours visited in sorted order, using a min-heap or reverse-sorted lists as stacks.

## Theory of graph search

BFS and Dijkstra's algorithm are proved above. This section proves the structural theorems of depth-first search that cycle detection and topological sorting rely on, Johnson's reweighting for all-pairs shortest paths with negative edges, the optimality conditions of A*, the in-place correctness of Floyd–Warshall, and Euler's theorem with Hierholzer's algorithm, and it closes with what is known about the complexity of single-source shortest paths, which changed in 2024 and 2025.

### The structure of depth-first search

Run DFS on a directed graph, restarting from every undiscovered vertex, and record for each vertex $u$ its discovery time $d(u)$ and finishing time $f(u)$ from one clock.

**Parenthesis theorem.** For any two vertices $u$ and $v$, the intervals $[d(u),f(u)]$ and $[d(v),f(v)]$ are either disjoint or nested, and they are nested exactly when one vertex is a descendant of the other in the DFS forest. *Proof.* Suppose $d(u)< d(v)$. If $d(v)< f(u)$, then $v$ was discovered while $u$ was on the stack (grey), so $v$ is a descendant of $u$, and DFS finishes $v$ before returning to $u$: $f(v)< f(u)$, nested. Otherwise $d(v)>f(u)$, and the intervals are disjoint. $\square$

**White-path theorem.** $v$ is a descendant of $u$ if and only if, at time $d(u)$, there is a path from $u$ to $v$ consisting entirely of undiscovered (white) vertices. *Proof.* Descendants are discovered after $u$ and before $u$ finishes, so the tree path from $u$ to $v$ is white at $d(u)$. Conversely, suppose a white path exists but some vertex on it does not become a descendant; take the first such vertex $w$ and its predecessor $x$ on the path, which is a descendant (or $u$ itself). DFS scans the edge $x\to w$ before finishing $x$; at that moment $w$ is either still white, so it becomes a child of $x$, or it was discovered after $d(u)$ and before $f(x)\le f(u)$, so by the parenthesis theorem it is a descendant of $u$. Either way, a contradiction. $\square$

**Edge classification.** Each edge $u\to v$ is a *tree* edge (it discovered $v$), a *back* edge ($v$ is an ancestor of $u$, grey when scanned), a *forward* edge ($v$ is a non-child descendant, black, with $`d(u)< d(v)`$) or a *cross* edge ($v$ is black and $d(v)< d(u)$, in another subtree or tree). Two consequences are the basis of Chapter 116's algorithms. *A directed graph has a cycle if and only if DFS finds a back edge*: a back edge closes a cycle with the tree path; conversely, if a cycle exists, let $v$ be its first vertex discovered and $u$ its predecessor on the cycle; by the white-path theorem $u$ becomes a descendant of $v$, so the edge $u\to v$ goes to an ancestor, a back edge. *In a DAG, every edge $`u\to v`$ has* $`f(v)<f(u)`$: for tree, forward and cross edges this follows from the interval relations, and there are no back edges; hence listing vertices by decreasing finishing time is a topological order. In undirected graphs, DFS produces only tree and back edges, because an edge to a finished vertex would have been explored from that vertex while it was on the stack.

A related fact answers a standard follow-up: a DAG has a **unique** topological order if and only if consecutive vertices of its order are joined by edges, that is, it has a Hamiltonian path. If two consecutive vertices $x,y$ of an order are not adjacent, swapping them gives another valid order; if all consecutive pairs are adjacent, those edges force the order.

```python
import heapq, itertools, math, random
from collections import defaultdict

def t116_dfs_times(n, adj):
    """Iterative DFS over all vertices; returns discovery, finish and edge classes."""
    d, f, clock, kinds = [None] * n, [None] * n, 0, {}
    for s in range(n):
        if d[s] is not None:
            continue
        d[s] = clock; clock += 1
        stack = [(s, iter(adj[s]))]
        while stack:
            u, it = stack[-1]
            for v in it:
                if d[v] is None:
                    kinds[(u, v)] = 'tree'
                    d[v] = clock; clock += 1
                    stack.append((v, iter(adj[v])))
                    break
                elif f[v] is None:
                    kinds[(u, v)] = 'back'           # v is grey: an ancestor on the stack
                elif d[u] < d[v]:
                    kinds[(u, v)] = 'forward'
                else:
                    kinds[(u, v)] = 'cross'
            else:
                f[u] = clock; clock += 1
                stack.pop()
    return d, f, kinds

def t116_has_cycle_brute(n, edges):
    indeg = [0] * n
    for u, v in edges:
        indeg[v] += 1
    queue, seen = [v for v in range(n) if indeg[v] == 0], 0
    adj = defaultdict(list)
    for u, v in edges:
        adj[u].append(v)
    while queue:
        u = queue.pop(); seen += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    return seen < n

t116_rng = random.Random(116)
t116_counts = defaultdict(int)
for _ in range(500):
    n = t116_rng.randint(1, 12)
    edges = list({(t116_rng.randrange(n), t116_rng.randrange(n)) for _ in range(t116_rng.randint(0, 25))})
    edges = [(u, v) for u, v in edges if u != v]
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    d, f, kinds = t116_dfs_times(n, adj)
    for u, v in itertools.combinations(range(n), 2):          # parenthesis theorem
        a, b = sorted([(d[u], f[u]), (d[v], f[v])])
        assert b[1] < a[1] or a[1] < b[0]                        # nested or disjoint
    for (u, v), kind in kinds.items():
        t116_counts[kind] += 1
        if kind in ('tree', 'forward'):
            assert d[u] < d[v] < f[v] < f[u]
        elif kind == 'back':
            assert d[v] <= d[u] < f[u] <= f[v]
        else:
            assert d[v] < f[v] < d[u] < f[u]                    # cross edges point to finished, earlier intervals
    assert any(k == 'back' for k in kinds.values()) == t116_has_cycle_brute(n, edges)
print('parenthesis theorem and edge classification hold on 500 random digraphs; edge kinds:', dict(t116_counts))
```

On 500 random directed graphs, every pair of intervals is nested or disjoint, every edge satisfies the interval relation of its class (1,563 tree, 828 back, 252 forward and 1,017 cross edges), and a back edge is found exactly when Kahn's algorithm reports a cycle.

### All pairs with negative edges: Johnson's reweighting

Dijkstra's algorithm fails with negative edges: with edges $s\to a$ of weight 2, $s\to b$ of weight 3 and $b\to a$ of weight $-2$, it finalises $a$ at distance 2 before discovering the path of length 1 through $b$. Bellman–Ford handles negative edges but costs $O(VE)$ per source. **Johnson's algorithm** (1977) computes all-pairs distances with one Bellman–Ford run and $V$ Dijkstra runs. Add a new vertex $q$ with zero-weight edges to every vertex, run Bellman–Ford from $q$ to get $h(v)=\delta(q,v)$ (and detect negative cycles), and reweight every edge as

```math
w'(u,v)=w(u,v)+h(u)-h(v).
```

Two facts make this work. *The new weights are non-negative*: by the triangle inequality for shortest distances, $h(v)\le h(u)+w(u,v)$. *Shortest paths are unchanged*: for any path $s=v_0,\dots,v_k=t$, the new length telescopes, $\sum_iw'(v_{i-1},v_i)=\sum_iw(v_{i-1},v_i)+h(s)-h(t)$, so every $s$–$`t`$ path changes by the same constant $h(s)-h(t)$, and the order of path lengths is preserved. Dijkstra on $w'$ from each source then gives $\delta(s,t)=\delta'(s,t)-h(s)+h(t)$. The total cost is $O(VE+VE\log V)$ with a binary heap, better than Floyd–Warshall's $O(V^3)$ on sparse graphs. The function $h$ is a **potential**, the same object as the dual variables of the Hungarian algorithm and the reduced costs of min-cost flow (Chapter 125), and the same telescoping argument appears there.

### A* search: when it is optimal

A* orders the frontier by $f(v)=g(v)+h(v)$, where $g$ is the best known distance from the source and $h$ estimates the remaining distance to the goal. A heuristic is **admissible** if $h(v)\le\delta(v,\text{goal})$ for all $v$, and **consistent** if $h(u)\le w(u,v)+h(v)$ for every edge and $h(\text{goal})=0$; consistency implies admissibility (sum along a shortest path).

*Admissible implies optimal* (when A* may reopen closed vertices and stops when it pops the goal). Suppose A* pops the goal with cost $C>\delta^\ast$, the optimum. At that moment some vertex $v$ on an optimal path is on the frontier with $g(v)=\delta(s,v)$ (the first not-yet-closed vertex of the path; its predecessor was closed with its exact distance, by induction along the path). Then $f(v)=\delta(s,v)+h(v)\le\delta(s,v)+\delta(v,\text{goal})=\delta^\ast< C$, so $v$ would have been popped before the goal, a contradiction.

*Consistent implies no reopening.* Along any edge, $f(v)=g(u)+w(u,v)+h(v)\ge g(u)+h(u)=f(u)$, so $f$ never decreases along paths, and the values popped are non-decreasing. This is Dijkstra's algorithm on the reweighted graph $w'(u,v)=w(u,v)-h(u)+h(v)\ge0$, Johnson's reweighting with $-h$ as potential, so each vertex is popped once with its exact distance. With an admissible but inconsistent heuristic, A* remains optimal but may pop a vertex before its distance is final and must reopen it, which can cost more expansions than Dijkstra; with an inadmissible heuristic (for example, an overestimate used to speed up search), A* may return a suboptimal path, and weighted A* with $h$ multiplied by $1+\varepsilon$ guarantees a cost at most $(1+\varepsilon)$ times the optimum.

```python
def t116_bellman_ford(n, edges, source):
    dist = [math.inf] * n
    dist[source] = 0
    for _ in range(n - 1):
        for u, v, w in edges:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
    return dist

def t116_dijkstra(n, adj, source):
    dist, pq = [math.inf] * n, [(0, source)]
    dist[source] = 0
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            if d + w < dist[v]:
                dist[v] = d + w
                heapq.heappush(pq, (dist[v], v))
    return dist

def t116_johnson(n, edges):
    h = t116_bellman_ford(n + 1, edges + [(n, v, 0) for v in range(n)], n)[:n]
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        assert w + h[u] - h[v] >= 0                     # reweighted edges are non-negative
        adj[u].append((v, w + h[u] - h[v]))
    return [[d - h[s] + h[t] if d < math.inf else math.inf
             for t, d in enumerate(t116_dijkstra(n, adj, s))] for s in range(n)]

def t116_floyd_warshall(n, edges):
    d = [[0 if i == j else math.inf for j in range(n)] for i in range(n)]
    for u, v, w in edges:
        d[u][v] = min(d[u][v], w)
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if d[i][k] + d[k][j] < d[i][j]:
                    d[i][j] = d[i][k] + d[k][j]
    return d

t116_negative = 0
for _ in range(200):
    n = t116_rng.randint(1, 10)
    potential = [t116_rng.randint(-20, 20) for _ in range(n)]       # w = c + p(u) - p(v): no negative cycles
    edges = []
    for _ in range(t116_rng.randint(0, 30)):
        u, v = t116_rng.randrange(n), t116_rng.randrange(n)
        edges.append((u, v, t116_rng.randint(0, 9) + potential[u] - potential[v]))
    t116_negative += sum(w < 0 for _, _, w in edges)
    assert t116_johnson(n, edges) == t116_floyd_warshall(n, edges)
print(f"Johnson's algorithm equals Floyd-Warshall on 200 graphs containing {t116_negative} negative edges")
def t116_grid_search(grid, start, goal, h):
    """Best-first search on f = g + h with reopening; returns cost, expansions, reopenings."""
    rows, cols = len(grid), len(grid[0])
    g, pq, closed, expansions, reopen = {start: 0}, [(h(start), 0, start)], set(), 0, 0
    while pq:
        f, cost, u = heapq.heappop(pq)
        if cost > g[u]:
            continue
        if u == goal:
            return cost, expansions, reopen
        if u in closed:
            reopen += 1
        closed.add(u)
        expansions += 1
        r, c = u
        for v in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= v[0] < rows and 0 <= v[1] < cols and grid[v[0]][v[1]] != '#':
                step = 6 if grid[v[0]][v[1]] in '89' else 1      # most cells cost 1, some 6
                if cost + step < g.get(v, math.inf):
                    g[v] = cost + step
                    heapq.heappush(pq, (cost + step + h(v), cost + step, v))
    return math.inf, expansions, reopen

t116_size = 60
t116_grid = [''.join('#' if t116_rng.random() < 0.2 else str(t116_rng.randint(0, 9)) for _ in range(t116_size))
             for _ in range(t116_size)]
t116_grid[0] = '0' + t116_grid[0][1:]
t116_grid[-1] = t116_grid[-1][:-1] + '0'
t116_goal = (t116_size - 1, t116_size - 1)
t116_manhattan = lambda u: abs(u[0] - t116_goal[0]) + abs(u[1] - t116_goal[1])
t116_inconsistent = lambda u: t116_manhattan(u) if (u[0] + u[1]) % 2 else 0   # admissible, not consistent
for t116_name, t116_h in (('Dijkstra (h = 0)', lambda u: 0), ('A*, Manhattan', t116_manhattan),
                          ('A*, admissible but inconsistent', t116_inconsistent),
                          ('A*, 3 x Manhattan (inadmissible)', lambda u: 3 * t116_manhattan(u))):
    cost, expansions, reopen = t116_grid_search(t116_grid, (0, 0), t116_goal, t116_h)
    print(f'{t116_name:34s} cost {cost}, expansions {expansions}, reopened {reopen}')
```

Johnson's algorithm agrees with Floyd–Warshall on 200 random graphs containing 749 negative edges (generated as non-negative costs shifted by random potentials, which guarantees no negative cycles), and every reweighted edge is non-negative. On a 60 by 60 grid where most cells cost 1 and some cost 6, Dijkstra expanded 2,863 cells; A* with the consistent Manhattan heuristic found the same optimal cost (137) with 1,487 expansions and no reopening; an admissible but inconsistent heuristic (Manhattan on half the cells, zero on the others) found the optimum with 1,635 expansions and 12 reopenings; and three times the Manhattan distance expanded only 179 cells but returned a path of cost 161, 18% above optimal, within the factor 3 that weighted A* guarantees.

### Floyd–Warshall in place

The dynamic program $d_k(i,j)=\min(d_{k-1}(i,j),d_{k-1}(i,k)+d_{k-1}(k,j))$ needs two layers in principle, but the implementation updates one table in place. This is safe because, during iteration $k$, the entries $d(i,k)$ and $d(k,j)$ that the update reads do not change: updating $d(i,k)$ would require $d(i,k)+d(k,k)< d(i,k)$, that is, $d(k,k)<0$, which happens only if a negative cycle passes through $k$. So, without negative cycles, the in-place table at the end of iteration $k$ equals $d_k$. The order of loops matters for a different reason: with $k$ innermost, the recurrence would combine values that have not yet used the intermediate vertices they need.

### Euler's theorem and Hierholzer's algorithm

**Theorem.** A connected undirected graph (ignoring isolated vertices) has an Euler circuit if and only if every vertex has even degree; a connected directed graph has one if and only if every vertex has equal in-degree and out-degree. *Necessity:* a circuit enters and leaves each vertex the same number of times. *Sufficiency, by Hierholzer's algorithm (1873):* start at any vertex and follow unused edges until stuck. With even degrees, the walk can only get stuck at its start (every other vertex entered still has an unused edge to leave by), so it is a closed trail. If edges remain, some vertex on the trail has an unused edge (by connectivity); start a new closed trail there and splice it into the first. Repeating uses every edge. The stack-based implementation performs the splicing implicitly: it walks forward pushing vertices, and when a vertex has no unused edges it pops it onto the output; the output, reversed, is the circuit. Each edge is pushed and popped once, so the algorithm runs in $O(V+E)$. For an Euler path with two odd-degree vertices, start at one of them; the "reconstruct itinerary" interview problem is the directed case with a lexicographic tie-breaking rule.

```python
def t116_hierholzer(n, edges, directed):
    adj = [[] for _ in range(n)]
    for i, (u, v) in enumerate(edges):
        adj[u].append((v, i))
        if not directed:
            adj[v].append((u, i))
    used, stack, circuit = [False] * len(edges), [edges[0][0]], []
    while stack:
        u = stack[-1]
        while adj[u] and used[adj[u][-1][1]]:
            adj[u].pop()
        if adj[u]:
            v, i = adj[u].pop()
            used[i] = True
            stack.append(v)
        else:
            circuit.append(stack.pop())
    return circuit[::-1]

def t116_valid_circuit(circuit, edges, directed):
    remaining = defaultdict(int)
    for u, v in edges:
        remaining[(u, v) if directed else frozenset((u, v))] += 1
    for a, b in zip(circuit, circuit[1:]):
        key = (a, b) if directed else frozenset((a, b))
        if remaining[key] == 0:
            return False
        remaining[key] -= 1
    return circuit[0] == circuit[-1] and all(c == 0 for c in remaining.values())

for _ in range(300):
    directed = t116_rng.random() < 0.5
    n = t116_rng.randint(2, 8)
    walk = [0]
    for _ in range(t116_rng.randint(2, 20)):              # a random closed walk is Eulerian by construction
        walk.append(t116_rng.randrange(n))
    walk.append(0)
    edges = [(a, b) for a, b in zip(walk, walk[1:]) if a != b]
    if not edges:
        continue
    t116_rng.shuffle(edges)
    edges = [(u, v) if directed or t116_rng.random() < 0.5 else (v, u) for u, v in edges]
    if directed:                                          # restore orientation of the walk
        edges = [(a, b) for a, b in zip(walk, walk[1:]) if a != b]
        t116_rng.shuffle(edges)
    circuit = t116_hierholzer(n, edges, directed)
    assert t116_valid_circuit(circuit, edges, directed)
print('Hierholzer finds an Euler circuit on 300 random Eulerian graphs, directed and undirected')
```

On 300 random Eulerian graphs built from random closed walks, half directed and half undirected, with multiple edges allowed, the stack-based algorithm returns a closed walk that uses every edge exactly once.

### How fast can single-source shortest paths be?

Dijkstra's algorithm with a Fibonacci heap runs in $O(E+V\log V)$. If the algorithm must output the vertices *in order of distance*, this is optimal for comparison-based algorithms: a star with the source at the centre and edges of weights $x_1,\dots,x_n$ makes the distance order the sorted order of the $x_i$, so $\Omega(V\log V)$ comparisons are needed. Two recent results sharpened the picture. Haeupler, Hladík, Rozhoň, Tarjan and Tětek (FOCS 2024, [arXiv:2311.11793](https://arxiv.org/abs/2311.11793)) proved that Dijkstra's algorithm with a heap having a working-set property is **universally optimal** for the distance-ordering problem: for every fixed graph, it is optimal for the worst choice of edge weights on that graph, not only for the worst graph. And Duan, Mao, Mao, Shu and Yin (STOC 2025, [arXiv:2504.17033](https://arxiv.org/abs/2504.17033)) gave a deterministic $O(E\log^{2/3}V)$ algorithm for directed graphs with non-negative real weights in the comparison–addition model, which computes the *distances* without sorting the vertices and so breaks the "sorting barrier" for sparse graphs. Neither replaces Dijkstra's algorithm in practice or in interviews; together they explain precisely what the $V\log V$ term in Dijkstra's bound is paying for.

## Recognition summary

| The question asks... | Model and algorithm |
|---|---|
| can I reach, how many groups, is there a cycle? | DFS or BFS; components; colours for directed cycles |
| fewest steps, unweighted | BFS (multi-source if several starts) |
| fewest steps where some moves are free | 0–1 BFS |
| cheapest path, non-negative costs | Dijkstra |
| cheapest with at most $k$ edges, or negative costs | Bellman–Ford (copy per iteration for the limit) |
| all-pairs distances on a small graph | Floyd–Warshall |
| order respecting dependencies | topological sort (Kahn or DFS) |
| best value over a DAG of dependencies | DP in topological order |
| split into two groups with constraints | bipartite colouring |
| use every edge once | Euler path, Hierholzer |
| position plus collected items, toggles, keys | BFS over composite states |

## Implementation laboratory

The laboratory implements the algorithms of the chapter and verifies them on random graphs against independent references: Floyd–Warshall against Bellman–Ford and Dijkstra, BFS against unit-weight Dijkstra, topological orders against the definition, cycle detection against the existence of a topological order, bipartiteness against brute-force 2-colouring, and Euler paths against the edge multiset.

```python
import heapq, random, itertools
from collections import deque, defaultdict

rng = random.Random(116)
INF = float("inf")

def random_graph(n, p, directed, wmin=1, wmax=9):
    edges = []
    for u in range(n):
        for v in range(n):
            if u != v and (directed or u < v) and rng.random() < p:
                edges.append((u, v, rng.randint(wmin, wmax)))
    return edges

def adjacency(n, edges, directed):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        if not directed:
            adj[v].append((u, w))
    return adj

def bfs_dist(adj, s):
    dist = [INF] * len(adj); dist[s] = 0; q = deque([s])
    while q:
        u = q.popleft()
        for v, _ in adj[u]:
            if dist[v] == INF:
                dist[v] = dist[u] + 1; q.append(v)
    return dist

def zero_one_bfs(adj, s):
    dist = [INF] * len(adj); dist[s] = 0; dq = deque([(0, s)])
    while dq:
        d, u = dq.popleft()
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            if d + w < dist[v]:
                dist[v] = d + w
                (dq.appendleft if w == 0 else dq.append)((dist[v], v))
    return dist

def dijkstra(adj, s):
    dist = [INF] * len(adj); dist[s] = 0; heap = [(0, s)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            if d + w < dist[v]:
                dist[v] = d + w; heapq.heappush(heap, (dist[v], v))
    return dist

def bellman_ford(n, edges, s, directed=True, max_edges=None):
    dist = [INF] * n; dist[s] = 0
    arcs = edges if directed else edges + [(v, u, w) for u, v, w in edges]
    rounds = n - 1 if max_edges is None else max_edges
    for _ in range(rounds):
        prev = dist[:]                       # copy: limits each round to one more edge
        for u, v, w in arcs:
            if prev[u] + w < dist[v]:
                dist[v] = prev[u] + w
    negative_cycle = max_edges is None and any(dist[u] + w < dist[v] for u, v, w in arcs)
    return dist, negative_cycle

def floyd_warshall(n, edges, directed=True):
    d = [[0 if i == j else INF for j in range(n)] for i in range(n)]
    for u, v, w in edges:
        d[u][v] = min(d[u][v], w)
        if not directed:
            d[v][u] = min(d[v][u], w)
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if d[i][k] + d[k][j] < d[i][j]:
                    d[i][j] = d[i][k] + d[k][j]
    return d

for _ in range(300):
    n = rng.randint(1, 8); directed = rng.random() < 0.5
    edges = random_graph(n, rng.random(), directed)
    adj = adjacency(n, edges, directed); fw = floyd_warshall(n, edges, directed)
    for s in range(n):
        assert dijkstra(adj, s) == fw[s] == bellman_ford(n, edges, s, directed)[0]
        unit = [(u, v, 1) for u, v, _ in edges]
        assert bfs_dist(adj, s) == floyd_warshall(n, unit, directed)[s]
        zo = [(u, v, rng.randint(0, 1)) for u, v, _ in edges]
        assert zero_one_bfs(adjacency(n, zo, directed), s) == floyd_warshall(n, zo, directed)[s]

# Dijkstra fails with a negative edge; Bellman-Ford handles it and detects negative cycles.
def dijkstra_textbook(adj, s):                      # finalized vertices are never reopened
    dist = [INF] * len(adj); dist[s] = 0; done = [False] * len(adj); heap = [(0, s)]
    while heap:
        d, u = heapq.heappop(heap)
        if done[u]:
            continue
        done[u] = True
        for v, w in adj[u]:
            if not done[v] and d + w < dist[v]:
                dist[v] = d + w; heapq.heappush(heap, (dist[v], v))
    return dist
neg = [(0, 1, 2), (0, 2, 3), (2, 1, -2)]
assert dijkstra_textbook(adjacency(3, neg, True), 0)[1] == 2      # wrong: finalized a too early
assert dijkstra(adjacency(3, neg, True), 0)[1] == 1                # lazy re-push happens to repair it
assert bellman_ford(3, neg, 0)[0][1] == 1
assert bellman_ford(3, [(0, 1, 1), (1, 2, -3), (2, 1, 1)], 0)[1] is True

# Cheapest flight with at most k stops: Bellman-Ford limited to k+1 edges vs enumeration of walks.
def brute_k_stops(n, edges, s, t, k):
    best = INF
    def go(u, cost, used):
        nonlocal best
        if u == t:
            best = min(best, cost)
        if used == k + 1:
            return
        for a, b, w in edges:
            if a == u:
                go(b, cost + w, used + 1)
    go(s, 0, 0)
    return best
for _ in range(300):
    n = rng.randint(2, 6); edges = random_graph(n, 0.5, True); k = rng.randint(0, 3)
    s, t = rng.sample(range(n), 2)
    assert bellman_ford(n, edges, s, True, max_edges=k + 1)[0][t] == brute_k_stops(n, edges, s, t, k)

# Topological sort (Kahn), directed cycle detection by colours, DAG longest path.
def kahn(n, edges):
    indeg = [0] * n; adj = [[] for _ in range(n)]
    for u, v, _ in edges:
        adj[u].append(v); indeg[v] += 1
    q = deque(i for i in range(n) if indeg[i] == 0); order = []
    while q:
        u = q.popleft(); order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order if len(order) == n else None

def has_directed_cycle(n, edges):
    adj = [[] for _ in range(n)]
    for u, v, _ in edges:
        adj[u].append(v)
    color = [0] * n                                   # 0 white, 1 grey, 2 black
    for s in range(n):
        if color[s]:
            continue
        stack = [(s, iter(adj[s]))]; color[s] = 1
        while stack:
            u, it = stack[-1]
            v = next(it, None)
            if v is None:
                color[u] = 2; stack.pop()
            elif color[v] == 1:
                return True                           # back edge to a vertex on the current path
            elif color[v] == 0:
                color[v] = 1; stack.append((v, iter(adj[v])))
    return False

for _ in range(500):
    n = rng.randint(1, 8); edges = random_graph(n, rng.random() * 0.6, True)
    order = kahn(n, edges)
    assert (order is None) == has_directed_cycle(n, edges)
    if order is not None:
        pos = {v: i for i, v in enumerate(order)}
        assert all(pos[u] < pos[v] for u, v, _ in edges)
        # longest path in the DAG by DP in topological order, against brute force over permutations of vertices
        longest = [0] * n
        for u in order:
            for a, b, w in edges:
                if a == u:
                    longest[b] = max(longest[b], longest[u] + w)
        def brute_longest(v, memo={}):
            return max([0] + [brute_longest(a) + w for a, b, w in edges if b == v])
        assert all(longest[v] == brute_longest(v) for v in range(n))

# Alien dictionary.
def alien_order(words):
    letters = {c for w in words for c in w}; edges = set()
    for a, b in zip(words, words[1:]):
        for x, y in zip(a, b):
            if x != y:
                edges.add((x, y)); break
        else:
            if len(a) > len(b):
                return None                           # a word before its own prefix: invalid
    idx = {c: i for i, c in enumerate(sorted(letters))}
    order = kahn(len(idx), [(idx[x], idx[y], 0) for x, y in edges])
    return None if order is None else "".join(sorted(letters)[i] for i in order)
for _ in range(300):
    alphabet = rng.sample("abcde", rng.randint(1, 5))
    rank = {c: i for i, c in enumerate(alphabet)}
    words = sorted({"".join(rng.choice(alphabet) for _ in range(rng.randint(1, 3))) for _ in range(rng.randint(1, 6))},
                   key=lambda w: [rank[c] for c in w])
    order = alien_order(words)
    pos = {c: i for i, c in enumerate(order)}
    assert sorted(words, key=lambda w: [pos[c] for c in w]) == words
assert alien_order(["abc", "ab"]) is None

# Bipartite check against brute force.
def is_bipartite(n, edges):
    color = [-1] * n; adj = adjacency(n, edges, False)
    for s in range(n):
        if color[s] != -1:
            continue
        color[s] = 0; q = deque([s])
        while q:
            u = q.popleft()
            for v, _ in adj[u]:
                if color[v] == -1:
                    color[v] = 1 - color[u]; q.append(v)
                elif color[v] == color[u]:
                    return False
    return True
for _ in range(400):
    n = rng.randint(1, 8); edges = random_graph(n, rng.random() * 0.5, False)
    brute = any(all(m >> u & 1 != m >> v & 1 for u, v, _ in edges) for m in range(1 << n))
    assert is_bipartite(n, edges) == brute

# Grids: islands, multi-source BFS (distance to nearest zero), surrounded regions.
def num_islands(grid):
    m, n = len(grid), len(grid[0]); seen = set(); count = 0
    for i in range(m):
        for j in range(n):
            if grid[i][j] == 1 and (i, j) not in seen:
                count += 1; stack = [(i, j)]; seen.add((i, j))
                while stack:
                    r, c = stack.pop()
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < m and 0 <= cc < n and grid[rr][cc] == 1 and (rr, cc) not in seen:
                            seen.add((rr, cc)); stack.append((rr, cc))
    return count

def nearest_zero(grid):
    m, n = len(grid), len(grid[0]); dist = [[INF] * n for _ in range(m)]; q = deque()
    for i in range(m):
        for j in range(n):
            if grid[i][j] == 0:
                dist[i][j] = 0; q.append((i, j))
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < m and 0 <= cc < n and dist[rr][cc] == INF:
                dist[rr][cc] = dist[r][c] + 1; q.append((rr, cc))
    return dist

def grid_dsu_islands(grid):                         # independent reference: union-find over land cells
    m, n = len(grid), len(grid[0]); parent = {}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i in range(m):
        for j in range(n):
            if grid[i][j]:
                parent[(i, j)] = (i, j)
    for (i, j) in list(parent):
        for rr, cc in ((i + 1, j), (i, j + 1)):
            if (rr, cc) in parent:
                parent[find((i, j))] = find((rr, cc))
    return len({find(x) for x in parent})

for _ in range(300):
    m, n = rng.randint(1, 6), rng.randint(1, 6)
    grid = [[int(rng.random() < 0.5) for _ in range(n)] for _ in range(m)]
    assert num_islands(grid) == grid_dsu_islands(grid)
    if any(0 in row for row in grid):
        d = nearest_zero(grid)
        zeros = [(i, j) for i in range(m) for j in range(n) if grid[i][j] == 0]
        assert all(d[i][j] == min(abs(i - a) + abs(j - b) for a, b in zeros) for i in range(m) for j in range(n))

# State-space BFS: open the lock.
def open_lock(deadends, target):
    dead = set(deadends)
    if "0000" in dead:
        return -1
    dist = {"0000": 0}; q = deque(["0000"])
    while q:
        s = q.popleft()
        if s == target:
            return dist[s]
        for i in range(4):
            for step in (1, -1):
                t = s[:i] + str((int(s[i]) + step) % 10) + s[i + 1:]
                if t not in dist and t not in dead:
                    dist[t] = dist[s] + 1; q.append(t)
    return -1
assert open_lock(["0201", "0101", "0102", "1212", "2002"], "0202") == 6
assert open_lock(["8887", "8889", "8878", "8898", "8788", "8988", "7888", "9888"], "8888") == -1

# Minimax path (path with minimum effort) by modified Dijkstra vs threshold search.
def min_effort(h):
    m, n = len(h), len(h[0]); best = [[INF] * n for _ in range(m)]; best[0][0] = 0; heap = [(0, 0, 0)]
    while heap:
        e, r, c = heapq.heappop(heap)
        if e > best[r][c]:
            continue
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < m and 0 <= cc < n:
                ne = max(e, abs(h[rr][cc] - h[r][c]))
                if ne < best[rr][cc]:
                    best[rr][cc] = ne; heapq.heappush(heap, (ne, rr, cc))
    return best[-1][-1]
def min_effort_threshold(h):
    m, n = len(h), len(h[0])
    def ok(t):
        seen = {(0, 0)}; st = [(0, 0)]
        while st:
            r, c = st.pop()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < m and 0 <= cc < n and (rr, cc) not in seen and abs(h[rr][cc] - h[r][c]) <= t:
                    seen.add((rr, cc)); st.append((rr, cc))
        return (m - 1, n - 1) in seen
    return next(t for t in range(0, 11) if ok(t))
for _ in range(200):
    m, n = rng.randint(1, 5), rng.randint(1, 5)
    h = [[rng.randint(0, 10) for _ in range(n)] for _ in range(m)]
    assert min_effort(h) == min_effort_threshold(h)

# Euler path (Hierholzer) for itinerary reconstruction.
def itinerary(tickets, start="JFK"):
    graph = defaultdict(list)
    for a, b in sorted(tickets, reverse=True):
        graph[a].append(b)                              # reverse-sorted: pop() yields the smallest
    route, stack = [], [start]
    while stack:
        while graph[stack[-1]]:
            stack.append(graph[stack[-1]].pop())
        route.append(stack.pop())
    return route[::-1]
r = itinerary([["MUC", "LHR"], ["JFK", "MUC"], ["SFO", "SJC"], ["LHR", "SFO"]])
assert r == ["JFK", "MUC", "LHR", "SFO", "SJC"]
r = itinerary([["JFK", "SFO"], ["JFK", "ATL"], ["SFO", "ATL"], ["ATL", "JFK"], ["ATL", "SFO"]])
assert r == ["JFK", "ATL", "JFK", "SFO", "ATL", "SFO"]
print("graph traversal, ordering, shortest-path, grid and Euler checks pass")
```

All checks pass in the recorded run: on 300 random graphs (directed and undirected), Dijkstra, Bellman–Ford and Floyd–Warshall agree on every source, BFS agrees with Floyd–Warshall on unit weights and 0–1 BFS on weights in $\lbrace0,1\rbrace$; on the negative-edge example the textbook Dijkstra (with finalized vertices) returns 2 where the true distance is 1, the lazy-deletion version happens to return 1 by reprocessing $a$, and Bellman–Ford returns 1; a negative cycle is detected; the $k$-stops Bellman–Ford with per-round copies agrees with exhaustive enumeration of walks with at most $k+1$ edges; Kahn's algorithm returns a valid topological order exactly when the colour-based DFS finds no cycle, and DAG longest paths by topological DP agree with a recursive reference; the alien-dictionary order sorts the generated word lists correctly and rejects a word preceding its own prefix; BFS colouring agrees with brute-force 2-colouring; island counts agree with an independent union–find count; multi-source BFS distances to the nearest zero agree with Manhattan distances (the grid has no obstacles, so they coincide); the lock puzzle returns the known answers; the minimax Dijkstra agrees with a threshold search; and Hierholzer's algorithm reconstructs the lexicographically smallest itineraries of the two classic examples.

## Interview questions with model answers

**"Why does BFS give shortest paths but DFS does not?"** BFS dequeues vertices in non-decreasing order of distance, so a vertex is first discovered from a vertex one step closer to the source; DFS can reach a vertex first by a long detour.

**"Why can't Dijkstra handle negative edges?"** Its correctness relies on every extension of a path being at least as long, so that the smallest tentative distance is final; a negative edge discovered later can shorten the path to an already finalized vertex.

**"How do you detect a cycle in a directed graph?"** DFS with three colours (an edge to a grey vertex on the current path is a back edge), or Kahn's algorithm (if not all vertices are removed, there is a cycle).

**"How do you compute distances from every cell to the nearest gate?"** Multi-source BFS from all gates at once: each cell is first reached from its nearest gate; $O(mn)$.

**"In the cheapest-flights-within-$`k`$-stops problem, why copy the distance array each round?"** Without the copy, an improvement made in round $i$ can be relaxed further in the same round, producing paths with more edges than the round count allows.

## Hard interview questions with worked answers

**Q1. "Find the shortest path in a grid where you can eliminate at most $k$ obstacles."** The state is (row, column, obstacles eliminated so far), with up to $mn(k+1)$ states; BFS over states with unit moves, where moving into an obstacle increments the count if it stays at most $k$. Optimization: if $k\ge m+n-2$, the Manhattan distance is achievable. Keeping, for each cell, the minimum eliminations with which it was reached prunes dominated states.

**Q2. "Given a list of equations like $a/b=2.0$, answer queries $x/y$."** Build a weighted directed graph with edges $a\to b$ of weight 2 and $b\to a$ of weight $0.5$; a query is the product of weights along any path from $x$ to $y$ (all paths agree if the equations are consistent), found by DFS or BFS; $-1$ if either variable is unknown or they are disconnected. Union–find with weights (storing each node's ratio to its root) answers queries in near-constant time after preprocessing (Chapter 117).

**Q3. "Your Dijkstra implementation in Python times out on a graph with $10^6$ edges. What do you check?"** Whether stale entries are skipped (otherwise each pop relaxes edges again), whether the graph is built as adjacency lists rather than scanning an edge list per vertex, whether distances are stored in a list indexed by vertex rather than a dictionary keyed by tuples, whether heap entries are tuples of numbers (cheap comparisons) rather than objects, and whether the problem's weights allow BFS or 0–1 BFS instead. Also confirm $O((V+E)\log V)$ is within budget: $10^6\times20$ heap operations is feasible but slow in Python.

## Exercises

**Exercise 116.1.** Given $n$ courses and prerequisite pairs, return any valid order or an empty list if impossible.

*Solution.* Kahn's algorithm on edges prerequisite → course; return the order if it has length $n$, else an empty list. $O(V+E)$.

**Exercise 116.2.** In a network of $n$ nodes with directed weighted edges, how long does a signal sent from node $k$ take to reach all nodes?

*Solution.* Dijkstra from $k$; the answer is the maximum distance, or $-1$ if some node is unreachable.

```python
def network_delay(times, n, k):
    adj = [[] for _ in range(n + 1)]
    for u, v, w in times:
        adj[u].append((v, w))
    d = dijkstra(adj, k)[1:]
    return max(d) if max(d) < INF else -1
assert network_delay([[2, 1, 1], [2, 3, 1], [3, 4, 1]], 4, 2) == 2
```

**Exercise 116.3.** Explain why a word ladder search with bidirectional BFS explores fewer states, quantitatively.

*Solution.* With branching factor $b$ and shortest distance $d$, one-directional BFS explores about $b^d$ states; two searches meeting in the middle explore about $2b^{d/2}$. With $b=50$ and $d=6$: $1.6\times10^{10}$ against $2.5\times10^5$, ignoring overlaps and the finite dictionary, which caps both.

**Exercise 116.4.** In a grid of 0s (water) and 1s (land) with exactly two islands, find the minimum number of water cells to flip to connect them.

*Solution.* Find one island by DFS and put all its cells in a queue as the sources of a multi-source BFS through water; the first time the BFS reaches a land cell of the other island, the number of BFS layers crossed (minus one) is the number of flips. $O(mn)$. Starting the BFS from a single cell would be wrong, because the shortest bridge can start anywhere on the island.

```python
from collections import deque
import random

def shortest_bridge(G):
    n, m = len(G), len(G[0]); dirs = ((1, 0), (-1, 0), (0, 1), (0, -1))
    start = next((i, j) for i in range(n) for j in range(m) if G[i][j])
    first = {start}; st = [start]
    while st:
        i, j = st.pop()
        for di, dj in dirs:
            a, b = i + di, j + dj
            if 0 <= a < n and 0 <= b < m and G[a][b] and (a, b) not in first: first.add((a, b)); st.append((a, b))
    dist = {c: 0 for c in first}; q = deque(first)
    while q:
        i, j = q.popleft()
        for di, dj in dirs:
            a, b = i + di, j + dj
            if 0 <= a < n and 0 <= b < m and (a, b) not in dist:
                if G[a][b]: return dist[(i, j)]
                dist[(a, b)] = dist[(i, j)] + 1; q.append((a, b))

r = random.Random(1164)
def islands(G):
    n, m = len(G), len(G[0]); seen = set(); comps = []
    for i in range(n):
        for j in range(m):
            if G[i][j] and (i, j) not in seen:
                comp = set(); st = [(i, j)]; seen.add((i, j))
                while st:
                    x, y = st.pop(); comp.add((x, y))
                    for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                        if 0 <= a < n and 0 <= b < m and G[a][b] and (a, b) not in seen: seen.add((a, b)); st.append((a, b))
                comps.append(comp)
    return comps
tested = 0
while tested < 150:
    G = [[1 if r.random() < 0.3 else 0 for _ in range(5)] for _ in range(4)]; comps = islands(G)
    if len(comps) != 2: continue
    want = min(abs(a[0] - b[0]) + abs(a[1] - b[1]) - 1 for a in comps[0] for b in comps[1])
    assert shortest_bridge(G) == want; tested += 1
```

The brute force uses the fact that, in an otherwise empty grid between two islands, the cheapest bridge is a monotone path of Manhattan length; this holds because every water cell can be flipped, so no obstacle forces a detour.

**Exercise 116.5.** Decide whether a set of equations and inequations over variables (`a==b`, `b!=c`, ...) is satisfiable.

*Solution.* Union all variables joined by `==`; then the system is satisfiable if and only if no `!=` relates two variables in the same set. Equalities are transitive, so the sets are exactly the classes forced equal, and any inequality between different classes can be satisfied by giving each class a distinct value. Union–find gives near-linear time; a graph search per class works too.

```python
def equations_possible(eqs):
    p = {}
    def find(x):
        p.setdefault(x, x)
        while p[x] != x: p[x] = p[p[x]]; x = p[x]
        return x
    for e in eqs:
        if e[1:3] == "==": p[find(e[0])] = find(e[3])
    return all(find(e[0]) != find(e[3]) for e in eqs if e[1:3] == "!=")

import itertools
for _ in range(300):
    eqs = [r.choice("abc") + r.choice(["==", "!="]) + r.choice("abc") for _ in range(r.randint(1, 5))]
    brute = any(all((v[e[0]] == v[e[3]]) == (e[1:3] == "==") for e in eqs)
                for vals in itertools.product(range(3), repeat=3) for v in [dict(zip("abc", vals))])
    assert equations_possible(eqs) == brute
```

**Exercise 116.6.** Find the cheapest flight from $s$ to $t$ with at most $k$ stops, and explain why plain Dijkstra on vertices is wrong.

*Solution.* The constraint makes the number of edges part of the state: a more expensive path to a vertex with fewer edges can be the only one that still reaches $t$ within the limit, so a vertex cannot be finalized by cost alone. Bellman–Ford limited to $k+1$ rounds, relaxing from a copy of the previous round's distances, computes the cheapest path with at most $k+1$ edges in $O(kE)$; Dijkstra on (vertex, edges used) states also works.

```python
def cheapest_k_stops(n, flights, s, t, k):
    dist = [float("inf")] * n; dist[s] = 0
    for _ in range(k + 1):
        prev = dist[:]
        for u, v, w in flights:
            if prev[u] + w < dist[v]: dist[v] = prev[u] + w
    return dist[t] if dist[t] < float("inf") else -1

def brute_flights(n, flights, s, t, k):
    best = float("inf")
    def go(u, cost, edges):
        nonlocal best
        if u == t: best = min(best, cost)
        if edges == k + 1: return
        for a, b, w in flights:
            if a == u: go(b, cost + w, edges + 1)
    go(s, 0, 0); return best if best < float("inf") else -1
for _ in range(300):
    n = r.randint(2, 5); flights = [(r.randrange(n), r.randrange(n), r.randint(1, 9)) for _ in range(r.randint(1, 8))]
    flights = [f for f in flights if f[0] != f[1]]; k = r.randint(0, 2)
    assert cheapest_k_stops(n, flights, 0, n - 1, k) == brute_flights(n, flights, 0, n - 1, k)
```

**Exercise 116.7.** In a grid where moving between adjacent cells costs the absolute difference of their heights, find a path from the top-left to the bottom-right minimizing the maximum single-step cost.

*Solution.* A bottleneck (minimax) path. Dijkstra with the path cost defined as the maximum edge so far works, because the maximum is monotone along a path. Alternatives: binary search on the threshold with BFS, or adding edges in increasing order with union–find until the corners are connected (the minimax path lies in the minimum spanning tree, Chapter 117).

```python
def min_effort(H):
    n, m = len(H), len(H[0]); best = {(0, 0): 0}; pq = [(0, 0, 0)]
    while pq:
        d, i, j = heapq.heappop(pq)
        if (i, j) == (n - 1, m - 1): return d
        if d > best[(i, j)]: continue
        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= a < n and 0 <= b < m:
                nd = max(d, abs(H[a][b] - H[i][j]))
                if nd < best.get((a, b), float("inf")): best[(a, b)] = nd; heapq.heappush(pq, (nd, a, b))

import heapq
for _ in range(200):
    H = [[r.randint(0, 9) for _ in range(r.randint(1, 4))]]; H += [[r.randint(0, 9) for _ in H[0]] for _ in range(r.randint(0, 3))]
    n, m = len(H), len(H[0])
    def reachable(T):
        seen = {(0, 0)}; st = [(0, 0)]
        while st:
            i, j = st.pop()
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= a < n and 0 <= b < m and (a, b) not in seen and abs(H[a][b] - H[i][j]) <= T: seen.add((a, b)); st.append((a, b))
        return (n - 1, m - 1) in seen
    assert min_effort(H) == min(T for T in range(10) if reachable(T))
```

**Exercise 116.8.** Return all nodes from which every path leads to a terminal node (no cycle is reachable): the "eventually safe" nodes.

*Solution.* Reverse the graph and run Kahn's algorithm from the terminal nodes (out-degree zero in the original graph): a node becomes safe when all its successors are safe, which is when its remaining out-degree reaches zero. Nodes never processed can reach a cycle. Equivalently, a three-colour DFS marks nodes on or leading to cycles. $O(V+E)$.

```python
def safe_nodes(graph):
    n = len(graph); rev = [[] for _ in range(n)]; out = [len(g) for g in graph]
    for u, g in enumerate(graph):
        for v in g: rev[v].append(u)
    q = deque(u for u in range(n) if out[u] == 0); safe = [False] * n
    while q:
        v = q.popleft(); safe[v] = True
        for u in rev[v]:
            out[u] -= 1
            if out[u] == 0: q.append(u)
    return [u for u in range(n) if safe[u]]

for _ in range(300):
    n = r.randint(1, 7); graph = [[v for v in range(n) if r.random() < 0.25] for _ in range(n)]
    def reaches_cycle(u):
        # u is unsafe iff some node reachable from u lies on a cycle
        reach = {u}; st = [u]
        while st:
            x = st.pop()
            for y in graph[x]:
                if y not in reach: reach.add(y); st.append(y)
        def on_cycle(x):
            seen = set(); st = list(graph[x])
            while st:
                y = st.pop()
                if y == x: return True
                if y not in seen: seen.add(y); st.extend(graph[y])
            return False
        return any(on_cycle(x) for x in reach)
    assert safe_nodes(graph) == [u for u in range(n) if not reaches_cycle(u)]
```

## Reference problem bank: graphs

The following worked problems retain the earlier ML reference's algorithm examples in their DSA subject chapter. Use them as additional implementation and proof practice after the main treatment. Their complete executable block uses its own seeded checks.

#### Modelling and traversal

Many problems become graph problems once nodes and edges are named: grid cells with neighbouring cells, words with one-letter edits, courses with prerequisites, accounts sharing an e-mail, states of a puzzle with legal moves. Before choosing an algorithm, decide whether edges are directed, whether they are weighted (and whether weights can be negative), whether the graph is given explicitly or generated on the fly, and what a node must contain to make the problem Markov (Chapter 128 returns to state design). Adjacency lists cost $O(V+E)$ space and are the default; adjacency matrices cost $O(V^2)$ and suit dense graphs and Floyd–Warshall.

**Breadth-first search** explores nodes in order of their distance in edges, so it finds shortest paths in unweighted graphs. Mark a node visited when it is *enqueued*, not when it is dequeued; marking late lets the same node enter the queue many times, which is still correct but can blow up time and memory on dense graphs. Parent pointers recorded at enqueue time reconstruct a shortest path. **Depth-first search**, recursive or with an explicit stack, explores as deep as possible first and is the basis of cycle detection, topological sorting, and strongly connected components. Both run in $O(V+E)$: every node is processed once and every edge examined once per direction.

**Connected components and flood fill.** Repeated traversal from unvisited nodes labels the components; on a grid, the number of islands is the number of traversals started. Union–find (below) answers the same question incrementally as edges arrive.

**Multi-source BFS.** To find, for every cell, the distance to the nearest source (rotting oranges, walls and gates), put all sources into the queue at distance 0. This is equivalent to adding a super-source connected to every source and runs in one $O(V+E)$ pass instead of one BFS per source. Problems such as "which cells can reach both oceans" reverse the direction: search from the boundary inward, once per ocean, and intersect.

**Cycles and bipartiteness.** In an undirected graph, DFS finds a cycle when it meets a visited node that is not the parent it came from; the parent check matters because the edge back to the parent is not a cycle. Alternatively, union–find detects the first edge whose endpoints are already connected. In a directed graph, use three colours: unvisited, on the current DFS path, finished. An edge to a node on the current path is a back edge and closes a cycle; an edge to a finished node is not, which is why one "visited" flag is insufficient for directed graphs. A graph is bipartite exactly when it has no odd cycle, and two-colouring by BFS either succeeds or finds an edge whose endpoints received the same colour, which exposes an odd cycle.

#### Union–find

A disjoint-set union structure maintains a partition under `union` and `find`. Each set is a tree with its representative at the root. *Union by size* attaches the smaller tree under the larger, so a node's depth increases only when its tree at least doubles, giving depth $O(\log n)$. *Path compression* (or path halving, as in the code) shortens paths during `find`. With both, a sequence of $m$ operations costs $O(m\thinspace \alpha(n))$, where $\alpha$ is the inverse Ackermann function, below 5 for any practical $n$. Union–find solves redundant-connection problems (the first edge that closes a cycle), counts components online, and is the core of Kruskal's algorithm.

#### Topological order and DAGs

A topological order lists the nodes of a directed graph so that every edge goes forward; it exists exactly when the graph has no directed cycle. **Kahn's algorithm** repeatedly removes a node of in-degree zero. If fewer than $V$ nodes are output, the remaining nodes all have positive in-degree within the remaining subgraph, which forces a cycle (follow incoming edges backward until a node repeats), so Kahn's algorithm also detects cycles. The order is unique exactly when the queue never holds more than one node. **DFS topological sort** outputs nodes in reverse order of completion: when $u$ finishes, every node reachable from $u$ has finished, so $u$ precedes them all.

**Dynamic programming on a DAG.** Processing nodes in topological order means every predecessor is final before a node is processed. Shortest and longest paths ($best_v=\max_{u\to v}best_u+w_{uv}$), the number of paths from $s$ to $t$, and the earliest finishing times of a project (the critical path method) are all one pass over the order, in $O(V+E)$. Longest path is easy on DAGs and NP-hard on general graphs.

#### Shortest paths

**Dijkstra's algorithm** applies to nonnegative weights. It settles nodes in order of distance: when the node $u$ with the smallest tentative distance is popped, no other path can reach it more cheaply, because any other path leaves the settled set through some node whose tentative distance is already at least $d(u)$ and adds nonnegative weights. With a binary heap and *lazy deletion*, relaxing an edge pushes a new entry rather than decreasing a key, and entries whose distance exceeds the node's current best are skipped as stale; the cost is $O((V+E)\log V)$. A negative edge breaks the argument, since a later path can become cheaper after a node is settled. With all weights equal, Dijkstra reduces to BFS. With weights in $\lbrace0,1\rbrace$, *0-1 BFS* uses a deque, pushing zero-weight neighbours to the front and unit-weight neighbours to the back, which keeps the deque sorted by distance and runs in $O(V+E)$.

**Bellman–Ford** relaxes every edge $V-1$ times. After round $k$, every distance is at most the length of the best path with at most $k$ edges, and a shortest path without negative cycles has at most $V-1$ edges. A relaxation that still succeeds in a $V$-th round proves a negative cycle reachable from the source. The cost is $O(VE)$. Restricting the number of rounds answers "cheapest path with at most $k$ stops" (copy the distance array each round so one round uses only paths from the previous round).

**Floyd–Warshall** computes all-pairs distances in $O(V^3)$. Its dynamic-programming meaning: after the outer loop has processed $k$, $d_{ij}$ is the shortest path from $i$ to $j$ whose intermediate nodes all lie in $\lbrace0,\dots,k\rbrace$; adding node $k$ either does not help or splits the path into $i\to k$ and $k\to j$, both using earlier intermediates. The loop over $k$ must be outermost.

**Choosing.** Unweighted: BFS. Weights in $\lbrace0,1\rbrace$: 0-1 BFS. Nonnegative weights: Dijkstra. Negative weights or a bounded number of edges: Bellman–Ford. DAG: topological-order dynamic programming, with any weights. All pairs on a small dense graph: Floyd–Warshall. The tests compare Dijkstra, Bellman–Ford, and Floyd–Warshall with one another and check every reconstructed path.

#### Spanning trees, components, and Euler paths

**Minimum spanning trees.** *Kruskal* sorts edges by weight and adds each edge that joins two components, using union–find, in $O(E\log E)$. It is correct by the *cut property*: for any cut of the graph, a lightest edge crossing it belongs to some minimum spanning tree, since exchanging it for a heavier crossing edge on the tree path would not increase the weight. When Kruskal adds an edge, that edge is a lightest one crossing the cut between its endpoint's component and the rest. *Prim* grows one tree from a start node, always adding the lightest edge leaving it, with a heap, in $O(E\log V)$. Prim and Dijkstra have the same structure but different keys: Prim uses the weight of the connecting edge, Dijkstra the total distance from the source. The test compares both with a brute force over all edge subsets.

**Strongly connected components.** In a directed graph, $u$ and $v$ are strongly connected if each reaches the other. *Tarjan's algorithm* runs one DFS, assigning discovery indices and computing `low[u]`, the smallest index reachable from $u$'s subtree through at most one back edge to a node still on the stack. A node with `low[u] == index[u]` is the root of a component, which is popped from the stack. Kosaraju's algorithm runs DFS on the graph and then on the reversed graph in decreasing finishing time. Condensing each component to one node yields a DAG, on which the DAG techniques apply. In undirected graphs, connected components suffice.

**Euler paths.** A path using every edge exactly once exists in a connected directed graph when every node has equal in- and out-degree (a circuit) or exactly one node has one more out-edge (the start) and one has one more in-edge (the end). In an undirected graph the condition is zero or two nodes of odd degree. *Hierholzer's algorithm* walks unused edges until stuck, then backtracks, appending nodes to the output as they are finished; the reversed output is an Euler path, in $O(E)$. Reconstructing an itinerary from tickets, with the lexicographically smallest route, sorts each adjacency list and always takes the smallest unused edge. A Hamiltonian path (visiting every *node* once) is NP-hard and needs backtracking or bitmask dynamic programming (Sections 6 and 7).

#### State-space search

**Word ladder.** Nodes are words, and edges connect words differing in one letter. Generating neighbours by comparing all word pairs costs $O(N^2L)$; indexing words by wildcard patterns ("h\*t") finds neighbours in $O(L)$ lookups per word. BFS gives the shortest transformation length, and bidirectional BFS from both ends reduces the explored frontier when the branching factor is large (Chapter 128).

**Extended states.** When the problem has a resource, the node must include it. A grid path that may remove up to $k$ obstacles is a BFS over (cell, removals left), with $O(mnk)$ states. The shortest walk visiting every node of a small graph is a BFS over (current node, set of visited nodes), with the set stored as a bitmask, in $O(2^nn^2)$. A state that dominates another (same cell, more removals left) makes the dominated one unnecessary, which can prune the search further. Cloning a graph needs a map from original to copy nodes, created when a node is first seen, so that cycles do not cause infinite recursion or duplicate copies.

```python
import random, heapq, math, itertools, sys
from collections import deque, defaultdict
sys.setrecursionlimit(10000)
R = random.Random(4)
def rand_graph(n, p, directed=False, wmax=None):
    E = []
    for u in range(n):
        for v in range(n):
            if u != v and (directed or u < v) and R.random() < p: E.append((u, v, R.randint(0 if wmax == "01" else 1, 1 if wmax == "01" else (wmax or 1))))
    return E
def adj(n, E, directed=False):
    g = [[] for _ in range(n)]
    for u, v, w in E:
        g[u].append((v, w))
        if not directed: g[v].append((u, w))
    return g

def bfs_path(g, s, t):                                # unweighted shortest path with parent pointers; mark visited when enqueued
    par = {s: None}; q = deque([s])
    while q:
        u = q.popleft()
        if u == t: break
        for v, _ in g[u]:
            if v not in par: par[v] = u; q.append(v)
    if t not in par: return None
    path = [t]
    while par[path[-1]] is not None: path.append(par[path[-1]])
    return path[::-1]
def components(n, g):
    comp, c = [-1] * n, 0
    for s in range(n):
        if comp[s] < 0:
            st = [s]; comp[s] = c
            while st:
                u = st.pop()
                for v, _ in g[u]:
                    if comp[v] < 0: comp[v] = c; st.append(v)
            c += 1
    return c
def islands(grid):
    m, n = len(grid), len(grid[0]); seen = set(); cnt = 0
    for i in range(m):
        for j in range(n):
            if grid[i][j] and (i, j) not in seen:
                cnt += 1; st = [(i, j)]; seen.add((i, j))
                while st:
                    a, b = st.pop()
                    for x, y in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                        if 0 <= x < m and 0 <= y < n and grid[x][y] and (x, y) not in seen: seen.add((x, y)); st.append((x, y))
    return cnt
class DSU:
    def __init__(s, n): s.p, s.sz = list(range(n)), [1] * n
    def find(s, x):
        while s.p[x] != x: s.p[x] = s.p[s.p[x]]; x = s.p[x]      # path halving
        return x
    def union(s, a, b):
        a, b = s.find(a), s.find(b)
        if a == b: return False
        if s.sz[a] < s.sz[b]: a, b = b, a                       # union by size
        s.p[b] = a; s.sz[a] += s.sz[b]; return True
def has_cycle_undirected(n, E): d = DSU(n); return any(not d.union(u, v) for u, v, _ in E)
def has_cycle_directed(n, g):                         # colours: 0 unvisited, 1 on the current DFS path, 2 finished
    col = [0] * n
    def dfs(u):
        col[u] = 1
        for v, _ in g[u]:
            if col[v] == 1 or (col[v] == 0 and dfs(v)): return True
        col[u] = 2; return False
    return any(col[u] == 0 and dfs(u) for u in range(n))
def bipartite(n, g):
    col = [-1] * n
    for s in range(n):
        if col[s] < 0:
            col[s] = 0; q = deque([s])
            while q:
                u = q.popleft()
                for v, _ in g[u]:
                    if col[v] < 0: col[v] = col[u] ^ 1; q.append(v)
                    elif col[v] == col[u]: return False
    return True
def rotting(grid):                                    # multi-source BFS from all rotten cells at once
    m, n = len(grid), len(grid[0]); q = deque(); fresh = 0
    for i in range(m):
        for j in range(n):
            if grid[i][j] == 2: q.append((i, j, 0))
            fresh += grid[i][j] == 1
    g = [row[:] for row in grid]; t = 0
    while q:
        a, b, t = q.popleft()
        for x, y in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
            if 0 <= x < m and 0 <= y < n and g[x][y] == 1: g[x][y] = 2; fresh -= 1; q.append((x, y, t + 1))
    return t if fresh == 0 else -1
def kahn(n, g):
    indeg = [0] * n
    for u in range(n):
        for v, _ in g[u]: indeg[v] += 1
    q = deque(u for u in range(n) if indeg[u] == 0); order = []
    while q:
        u = q.popleft(); order.append(u)
        for v, _ in g[u]:
            indeg[v] -= 1
            if indeg[v] == 0: q.append(v)
    return order if len(order) == n else None         # fewer than n nodes output means a cycle
def dag_longest(n, g, order):
    best = [0] * n
    for u in order:
        for v, w in g[u]: best[v] = max(best[v], best[u] + w)
    return max(best)
def count_paths_dag(n, g, order, s, t):
    ways = [0] * n; ways[s] = 1
    for u in order:
        for v, _ in g[u]: ways[v] += ways[u]
    return ways[t]
def dijkstra(n, g, s):
    dist = [math.inf] * n; dist[s] = 0; par = [None] * n; h = [(0, s)]
    while h:
        d, u = heapq.heappop(h)
        if d > dist[u]: continue                      # stale entry: u was already settled with a smaller distance
        for v, w in g[u]:
            if d + w < dist[v]: dist[v] = d + w; par[v] = u; heapq.heappush(h, (dist[v], v))
    return dist, par
def bfs01(n, g, s):                                   # weights in {0, 1}: deque, 0-edges to the front
    dist = [math.inf] * n; dist[s] = 0; dq = deque([s])
    while dq:
        u = dq.popleft()
        for v, w in g[u]:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                (dq.appendleft if w == 0 else dq.append)(v)
    return dist
def bellman_ford(n, E, s):                            # handles negative edges; detects negative cycles
    dist = [math.inf] * n; dist[s] = 0
    for _ in range(n - 1):
        for u, v, w in E:
            if dist[u] + w < dist[v]: dist[v] = dist[u] + w
    neg = any(dist[u] + w < dist[v] for u, v, w in E)
    return dist, neg
def floyd(n, E, directed=True):
    d = [[0 if i == j else math.inf for j in range(n)] for i in range(n)]
    for u, v, w in E:
        d[u][v] = min(d[u][v], w)
        if not directed: d[v][u] = min(d[v][u], w)
    for k in range(n):                                # d[i][j] after round k: shortest path using intermediates {0..k}
        for i in range(n):
            for j in range(n):
                if d[i][k] + d[k][j] < d[i][j]: d[i][j] = d[i][k] + d[k][j]
    return d
def kruskal(n, E):
    d = DSU(n); return sum(w for u, v, w in sorted(E, key=lambda e: e[2]) if d.union(u, v))
def prim(n, g):
    seen = [False] * n; h = [(0, 0)]; tot = 0
    while h:
        w, u = heapq.heappop(h)
        if seen[u]: continue
        seen[u] = True; tot += w
        for v, wv in g[u]:
            if not seen[v]: heapq.heappush(h, (wv, v))
    return tot
def mst_ref(n, E):                                    # brute force over edge subsets of size n - 1
    best = math.inf
    for c in itertools.combinations(E, n - 1):
        d = DSU(n)
        if all(d.union(u, v) for u, v, _ in c): best = min(best, sum(w for *_, w in c))
    return best
def tarjan(n, g):
    idx, low, on, st, out, counter = [None] * n, [0] * n, [False] * n, [], [], [0]
    def dfs(u):
        idx[u] = low[u] = counter[0]; counter[0] += 1; st.append(u); on[u] = True
        for v, _ in g[u]:
            if idx[v] is None: dfs(v); low[u] = min(low[u], low[v])
            elif on[v]: low[u] = min(low[u], idx[v])
        if low[u] == idx[u]:                          # u is the root of an SCC
            comp = []
            while True:
                v = st.pop(); on[v] = False; comp.append(v)
                if v == u: break
            out.append(frozenset(comp))
    for u in range(n):
        if idx[u] is None: dfs(u)
    return set(out)
def scc_ref(n, E):
    d = floyd(n, E)
    return set(frozenset(v for v in range(n) if d[u][v] < math.inf and d[v][u] < math.inf) for u in range(n))
def itinerary(tickets):                               # Hierholzer: lexicographically smallest Euler path from "A"
    g = defaultdict(list)
    for a, b in sorted(tickets, reverse=True): g[a].append(b)
    out, st = [], ["A"]
    while st:
        while g[st[-1]]: st.append(g[st[-1]].pop())
        out.append(st.pop())
    return out[::-1]
def itinerary_ref(tickets):
    for p in sorted(set(itertools.permutations(tickets))):
        if p[0][0] == "A" and all(p[i][1] == p[i + 1][0] for i in range(len(p) - 1)): return ["A"] + [b for _, b in p]
    return None
def word_ladder(begin, end, words):                   # BFS over words; neighbours by wildcard patterns
    words = set(words)
    if end not in words: return 0
    pat = defaultdict(list)
    for w in words | {begin}:
        for i in range(len(w)): pat[w[:i] + "*" + w[i + 1:]].append(w)
    q, seen = deque([(begin, 1)]), {begin}
    while q:
        w, d = q.popleft()
        if w == end: return d
        for i in range(len(w)):
            for v in pat[w[:i] + "*" + w[i + 1:]]:
                if v not in seen: seen.add(v); q.append((v, d + 1))
    return 0
def grid_k_elims(grid, k):                            # BFS over (cell, eliminations left)
    m, n = len(grid), len(grid[0]); q = deque([(0, 0, k, 0)]); seen = {(0, 0, k)}
    while q:
        a, b, r, d = q.popleft()
        if (a, b) == (m - 1, n - 1): return d
        for x, y in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
            if 0 <= x < m and 0 <= y < n:
                rr = r - grid[x][y]
                if rr >= 0 and (x, y, rr) not in seen: seen.add((x, y, rr)); q.append((x, y, rr, d + 1))
    return -1
def visit_all(n, g):                                  # shortest walk visiting all nodes: BFS over (node, visited mask)
    full = (1 << n) - 1; q = deque((u, 1 << u, 0) for u in range(n)); seen = {(u, 1 << u) for u in range(n)}
    while q:
        u, mask, d = q.popleft()
        if mask == full: return d
        for v, _ in g[u]:
            s = (v, mask | 1 << v)
            if s not in seen: seen.add(s); q.append((v, s[1], d + 1))
    return -1

def run(name, trials, body):
    for _ in range(trials): body()
    print(f"{name:34s} ok ({trials} random graphs)")
def b1():
    n = R.randint(1, 8); E = rand_graph(n, 0.3); g = adj(n, E); D = floyd(n, E, False)
    s, t = R.randrange(n), R.randrange(n); p = bfs_path(g, s, t)
    assert (p is None) == (D[s][t] == math.inf) and (p is None or (len(p) - 1 == D[s][t] and all(any(v == p[i + 1] for v, _ in g[p[i]]) for i in range(len(p) - 1))))
    assert components(n, g) == len({frozenset(v for v in range(n) if D[u][v] < math.inf) for u in range(n)})
    assert has_cycle_undirected(n, E) == (len(E) > n - components(n, g))
    assert bipartite(n, g) == any(all(c[u] != c[v] for u, v, _ in E) for c in itertools.product((0, 1), repeat=n))   # brute force over 2-colourings
run("BFS path, components, cycles, bipartite", 300, b1)
def b2():
    n = R.randint(1, 7); E = rand_graph(n, 0.3, directed=True); g = adj(n, E, True); order = kahn(n, g)
    D = floyd(n, E)
    cyc = any(D[u][v] < math.inf and D[v][u] < math.inf for u, v, _ in E) or False
    assert (order is None) == has_cycle_directed(n, g) == cyc
    if order:
        pos = {u: i for i, u in enumerate(order)}; assert all(pos[u] < pos[v] for u, v, _ in E)
        assert dag_longest(n, g, order) == max(len(p) - 1 for k in range(1, n + 1) for p in itertools.permutations(range(n), k) if all(any(v == p[i + 1] for v, _ in g[p[i]]) for i in range(len(p) - 1)))
        s, t = R.randrange(n), R.randrange(n)
        def paths(u):
            return 1 if u == t else sum(paths(v) for v, _ in g[u])
        assert count_paths_dag(n, g, order, s, t) == paths(s)
    assert tarjan(n, g) == scc_ref(n, E)
run("topological sort, DAG DP, SCC", 300, b2)
def b3():
    n = R.randint(1, 8); E = rand_graph(n, 0.4, directed=True, wmax=9); g = adj(n, E, True); s = R.randrange(n)
    D = floyd(n, E); dist, par = dijkstra(n, g, s); assert dist == D[s] and dist == bellman_ford(n, E, s)[0]
    for t in range(n):
        if dist[t] < math.inf:
            p, x = [t], t
            while par[x] is not None: x = par[x]; p.append(x)
            assert p[-1] == s and sum(min(w for v, w in g[p[i + 1]] if v == p[i]) for i in range(len(p) - 1)) == dist[t]
    E01 = rand_graph(n, 0.4, directed=True, wmax="01"); assert bfs01(n, adj(n, E01, True), s) == floyd(n, E01)[s]
    En = [(u, v, R.randint(-3, 6)) for u, v, _ in rand_graph(n, 0.3, directed=True)]
    dist, neg = bellman_ford(n, En, s); F = floyd(n, En)
    if not any(F[i][i] < 0 for i in range(n)): assert not neg and dist == F[s]
run("Dijkstra, 0-1 BFS, Bellman-Ford, Floyd", 300, b3)
def b4():
    n = R.randint(2, 6); E = rand_graph(n, 0.6, wmax=9); g = adj(n, E)
    if components(n, g) == 1: assert kruskal(n, E) == prim(n, g) == mst_ref(n, E)
run("MST: Kruskal = Prim = brute force", 300, b4)
def b5():
    cities = "ABCD"; path = ["A"] + [R.choice(cities) for _ in range(R.randint(1, 6))]
    tickets = [(path[i], path[i + 1]) for i in range(len(path) - 1)]; R.shuffle(tickets)
    assert itinerary(tickets) == itinerary_ref(tickets)
run("itinerary (Hierholzer)", 300, b5)
def b6():
    m, n = R.randint(1, 4), R.randint(1, 4); grid = [[int(R.random() < 0.35) for _ in range(n)] for _ in range(m)]; grid[0][0] = grid[-1][-1] = 0
    k = R.randint(0, 2)
    def ref():
        cells = [(i, j) for i in range(m) for j in range(n) if grid[i][j]]; best = math.inf
        for r in range(min(k, len(cells)) + 1):
            for c in itertools.combinations(cells, r):
                g2 = [row[:] for row in grid]
                for i, j in c: g2[i][j] = 0
                d = grid_k_elims(g2, 0); best = min(best, d if d >= 0 else math.inf)
        return -1 if best == math.inf else best
    assert grid_k_elims(grid, k) == ref()
    g3 = [[R.choice([0, 1, 1, 2]) for _ in range(n)] for _ in range(m)]
    def rot_ref():
        g = [row[:] for row in g3]; t = 0
        while True:
            new = [(i, j) for i in range(m) for j in range(n) if g[i][j] == 1 and any(0 <= x < m and 0 <= y < n and g[x][y] == 2 for x, y in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)))]
            if not new: break
            for i, j in new: g[i][j] = 2
            t += 1
        return t if all(v != 1 for row in g for v in row) else -1
    assert rotting(g3) == rot_ref()
    g4 = [[int(R.random() < 0.5) for _ in range(n)] for _ in range(m)]
    cells = [(i, j) for i in range(m) for j in range(n) if g4[i][j]]; d = DSU(m * n)
    for i, j in cells:
        for x, y in ((i + 1, j), (i, j + 1)):
            if x < m and y < n and g4[x][y]: d.union(i * n + j, x * n + y)
    assert islands(g4) == len({d.find(i * n + j) for i, j in cells})
run("grid BFS: eliminations, rotting, islands", 300, b6)
def b7():
    n = R.randint(1, 6); E = rand_graph(n, 0.5); g = adj(n, E)
    if components(n, g) == 1:
        D = floyd(n, E, False)
        ref = min(sum(D[p[i]][p[i + 1]] for i in range(n - 1)) for p in itertools.permutations(range(n))) if n > 1 else 0
        assert visit_all(n, g) == ref
run("visit all nodes (bitmask BFS)", 300, b7)
words = ["hot", "dot", "dog", "lot", "log", "cog"]
print("word ladder hit -> cog:", word_ladder("hit", "cog", words), "words (BFS layers)")
```

Each group runs on 300 random graphs. BFS paths, components, and the cycle test are checked against Floyd–Warshall distances and the forest edge count; bipartiteness against all $2^n$ colourings; topological orders by checking every edge, longest paths and path counts by enumeration; Tarjan's components against mutual reachability; Dijkstra, 0-1 BFS, and Bellman–Ford against Floyd–Warshall, with every reconstructed path's weight verified; Kruskal and Prim against all spanning edge subsets; the itinerary against all ticket permutations; grid searches against explicit simulation and obstacle-removal enumeration; and the visit-all search against all node orderings. All pass.

## Fundamentals and follow-up

### Breadth-first search and weights

**Fundamentals.** In an unweighted graph, node A has an edge to B and B has an edge to C, with no direct A-to-C edge. What is C's distance from A in edges?

**Follow-up.** Show why breadth-first search by edge count can fail with nonnegative edge weights.

### Worked solutions

**Fundamentals.** The path A, B, C has two edges, and no length-one path is available. The distance is two.

**Follow-up.** Give A-to-C weight 10 and A-to-B and B-to-C each weight 1. The direct path has fewer edges but cost 10, versus cost 2 on the two-edge route. Dijkstra's algorithm processes tentative total costs in increasing order for these nonnegative weights.

## Further reading

Thomas Cormen et al., *Introduction to Algorithms* (4th edition, 2022), chapters 20–23 (elementary graph algorithms, single-source and all-pairs shortest paths). Edsger Dijkstra, "A note on two problems in connexion with graphs" (Numerische Mathematik, 1959). Arthur Kahn, "Topological sorting of large networks" (Communications of the ACM, 1962). Peter Hart, Nils Nilsson and Bertram Raphael, "A formal basis for the heuristic determination of minimum cost paths" (IEEE Transactions on Systems Science and Cybernetics, 1968), introducing A*. Robert Sedgewick and Kevin Wayne, *Algorithms* (4th edition, 2011), chapter 4. Jeff Erickson, *Algorithms* (2019), chapters 5–9.

**Primary course material (Appendix G).** [G01: Algorithms](source:G01); [G02: MIT 6.006 Introduction to Algorithms, Spring 2020: lecture and recitation notes](source:G02); [G04: Competitive Programmer's Handbook](source:G04).
