# Graphs: traversal, topological order, shortest paths, and grids

A map has junctions and roads. A build system has jobs and prerequisites. Both can be described as a graph, with a vertex for each thing and an edge for each connection. The meaning of an edge decides which algorithm fits. A one-way road changes reachability, and a travel time changes what it means for a route to be shortest.

When you draw a small graph, also write down the question the search must answer. Finding one route, counting equally short routes, and ordering work by prerequisites each require different information from the traversal.

## Vocabulary

A **graph** consists of **vertices** (also called nodes) and **edges**, each of which joins two vertices. We write $G=(V,E)$. In an **undirected** graph an edge can be used in both directions, like an ordinary road. In a **directed** graph an edge $u\to v$ leads only from $u$ to $v$, like a one-way road. In a **weighted** graph each edge carries a number, for example a length or a price.

A **path** is a sequence of vertices in which each is joined to the next by an edge. It is **simple** if no vertex occurs twice. A **cycle** is a path that returns to its start without using an edge twice. The **degree** of a vertex is its number of edges. In a directed graph we count separately the edges that arrive, the **in-degree**, and those that leave, the **out-degree**.

An undirected graph is **connected** if there is a path between any two vertices. Otherwise it falls into separate pieces, its **connected components**. A directed graph is **strongly connected** if every vertex can reach every other along the directions of the edges. A directed graph without a directed cycle is called a **DAG**, for *directed acyclic graph*.

A graph with $n$ vertices, no repeated edges and no edge from a vertex to itself has $m\le n(n-1)/2$ edges if it is undirected. It is **dense** if $m$ is of the order of $n^2$ and **sparse** if $m$ is of the order of $n$. A road map is sparse, since a junction has only a few roads however large the country is.

Here $V$ is the set of vertices and $E$ the set of edges. Inside a complexity bound, the same letters stand for how many there are, so $O(V+E)$ means "proportional to the number of vertices plus the number of edges". The bound $m\le n(n-1)/2$ is a count of pairs: each of the $n$ vertices can be joined to $n-1$ others, and this counts every edge twice, once from each end.

Most of the chapter uses one small graph, with six vertices and five edges:

```text
  0 --- 1
  |     |
  2 --- 3 --- 4       5
```

The degrees of vertices 0 to 5 are 2, 2, 2, 3, 1, 0. They add up to 10, twice the number of edges, because each edge adds one to the degree at both of its ends. There are two connected components: vertices 0 to 4, and vertex 5 alone. There is one cycle, 0, 1, 3, 2, 0. If we direct every edge from the smaller number to the larger, we get $0\to1$, $0\to2$, $1\to3$, $2\to3$, $3\to4$. That directed graph has no directed cycle, so it is a DAG, although the undirected graph has a cycle.

## Representations

There are three ways to give a graph to a program. An **adjacency list** stores, for each vertex, the list of its neighbours, with the weights if there are any. It needs $O(V+E)$ memory. Going through the neighbours of a vertex takes time proportional to their number, which is what a traversal needs. To test whether a certain edge exists, we have to search a list, or store sets instead of lists. In Python, use a list of lists if the vertices are numbered from 0, and a `defaultdict(list)` otherwise. In an undirected graph, enter every edge twice, once for each end. Forgetting the second entry is a common mistake.

An **adjacency matrix** is a table with one row and one column per vertex. The entry in row $u$ and column $v$ says whether the edge from $u$ to $v$ exists, or gives its weight. Testing an edge takes $O(1)$. The table needs $O(V^2)$ memory, and listing the neighbours of a vertex means reading a whole row, even if it has only one neighbour. The matrix is a good choice for dense graphs and for the Floyd–Warshall algorithm below.

An **implicit graph** is not stored at all. A function produces the neighbours of a vertex when they are needed. In a grid, the neighbours are the adjacent cells. In a puzzle, they are the positions that one move leads to. In a word game, they are the words that differ in one letter. Such graphs are often far too large to store, but a search may need to see only a small part.

For the undirected example, the adjacency list and the first rows of the matrix are:

```text
0: 1, 2            row 0:  0 1 1 0 0 0
1: 0, 3            row 1:  1 0 0 1 0 0
2: 0, 3            row 2:  1 0 0 1 0 0
3: 1, 2, 4         row 3:  0 1 1 0 1 0
4: 3               row 4:  0 0 0 1 0 0
5: (none)          row 5:  0 0 0 0 0 0
```

The list has ten entries, two for each edge. The matrix has 36, most of them zero. The difference grows quickly. With $10^5$ vertices and $5\cdot10^5$ edges, the list has $10^6$ entries, while the matrix would have $10^{10}$ and would not fit in the memory of an ordinary machine. Note vertex 5. A dictionary built only from the edge list never mentions it, so a component count based on the dictionary's keys would miss it. Create an entry for every vertex first.

## Depth-first search

**Depth-first search** (DFS) goes forward as long as it can and turns back only when it has to. At a vertex, it looks for a neighbour not yet visited and continues from there. When there is none, it returns to the vertex it came from and looks for the next unvisited neighbour. A set `visited` makes sure that no vertex is processed twice, which would otherwise happen forever on a cycle.

Each vertex is entered once, and its list of neighbours is read once. All lists together have $E$ entries in a directed graph and $2E$ in an undirected one. The total time is therefore $O(V+E)$. The memory is $O(V)$ for the visited set and for the vertices on the current path.

DFS can be written with recursion or with a stack of our own. The second is needed in Python when a path can be long, because the recursion limit is about 1,000 calls (Chapter 106).

There is a trap in the second form. A short version often seen takes a vertex from the stack and puts *all* its unvisited neighbours on it at once. This visits every reachable vertex, and it is fine for questions such as "is $t$ reachable?". But it does not finish the vertices in the same order as the recursion does, and topological sorting relies on this order. To imitate the recursion exactly, keep for each vertex on the stack the place reached in its list of neighbours, and continue from that place when the search returns to it.

Both forms are short. In the iterative one below, each stack entry is an iterator that remembers which neighbours are still to be tried.

```python
def dfs_recursive(adj, start):
    order, seen = [], set()
    def visit(u):
        seen.add(u); order.append(u)
        for v in adj[u]:
            if v not in seen: visit(v)
    visit(start)
    return order

def dfs_iterative(adj, start):
    order, finished, seen = [start], [], {start}
    stack = [(start, iter(adj[start]))]
    while stack:
        u, neighbours = stack[-1]
        for v in neighbours:               # continues where it stopped last time
            if v not in seen:
                seen.add(v); order.append(v)
                stack.append((v, iter(adj[v])))
                break
        else:                              # no unvisited neighbour is left
            stack.pop(); finished.append(u)
    return order, finished

six_graph = [[1, 2], [0, 3], [0, 3], [1, 2, 4], [3], []]
assert dfs_recursive(six_graph, 0) == [0, 1, 3, 2, 4]
assert dfs_iterative(six_graph, 0) == ([0, 1, 3, 2, 4], [2, 4, 3, 1, 0])
```

Follow it by hand from vertex 0. Go to 1, the first neighbour. From 1, vertex 0 is already visited, so go to 3. From 3, vertex 1 is visited, so go to 2. Vertex 2 has only visited neighbours: it is finished, and we return to 3. From 3 go to 4, which is finished at once. Then 3, 1 and 0 finish in that order. The search reached vertex 2 by the route 0, 1, 3, 2 with three edges, although 0 and 2 are neighbours. This is a concrete case of DFS not finding a shortest path.

DFS answers whether one vertex can be reached from another. It finds connected components and cycles, and it gives topological orders. Backtracking (Chapter 118) is DFS on an implicit graph. It does **not** find shortest paths in general, as the example has just shown.

## Breadth-first search

**Breadth-first search** (BFS) visits the vertices in order of their distance from the start, where distance means the number of edges. First come all vertices at distance 1, then all at distance 2, and so on, like a wave spreading on water. The tool is a **queue**: vertices leave it in the order in which they entered. So all vertices found from distance 1 wait behind all vertices at distance 1.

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

Here is the queue on the six-vertex example, starting from vertex 0.

| dequeued | newly discovered | queue afterwards, with distances |
|---|---|---|
| start | 0 | 0 (0) |
| 0 | 1, 2 | 1 (1), 2 (1) |
| 1 | 3 | 2 (1), 3 (2) |
| 2 | none | 3 (2) |
| 3 | 4 | 4 (3) |
| 4 | none | empty |

When 2 is dequeued, its neighbour 3 already has a distance and is left alone. The distances in the queue are always sorted, and never more than one apart. Vertex 5 never appears, so it is unreachable from 0. The proof below shows that these two observations hold for every graph.

**Why the distances are correct.** Let $\delta(v)$ be the true distance of $v$ from the start, that is, the smallest number of edges on any path. We want to show that BFS records exactly this number. We go through the distances one after another, by induction. The statement for $k$ is: *all vertices with true distance at most $`k`$ get the right value, and they leave the queue before any vertex farther away.*

For $k=0$ this is clear, because only the start has distance 0, and it leaves the queue first. Now suppose that the statement holds for $k$, and take a vertex $v$ with $\delta(v)=k+1$.

*It is not found too early.* If a neighbour of $v$ had distance less than $k$, then $v$ would have distance at most $k$. So no vertex processed before distance $k$ has an edge to $v$.

*It is found at the right time.* A shortest path to $v$ has a last vertex $u$ before $v$, and $\delta(u)=k$. By assumption, $u$ is taken from the queue with the right value. If $v$ has not been found by another vertex at distance $k$ already, it is found now. In both cases it receives $k+1$.

*The order continues.* All vertices at distance $k+1$ are added while vertices at distance $k$ are being processed. They are therefore in the queue before any vertex at distance $k+2$, which can be found only later. This proves the statement for $k+1$. $\square$

In plain words: the search finishes everything at distance 0, then everything at distance 1, and so on. A vertex at distance $k+1$ has a neighbour at distance $k$ and none closer than that. So it cannot be found early, and it cannot be missed once distance $k$ is processed. In the example, vertex 3 has distance 2 because its neighbours at distance 1 are 1 and 2 and it is not a neighbour of 0. The proof fails if edges have different lengths, because then "one more edge" no longer means "one more unit of distance".

**Mark a vertex when it enters the queue**, not when it leaves. Otherwise a vertex can enter several times. Suppose that the start is joined to 100 vertices, and each of these is joined to $t$. When the first of them is processed, $t$ enters the queue. If $t$ is not marked, the second puts it there again, and in the end $t$ is in the queue 100 times. The distances stay correct, but the queue can grow to the number of edges and not only the number of vertices.

**Reconstructing a path**: record `parent[v] = u` when $v$ is discovered, then follow parents back from the target and reverse.

In the example, `parent` is 0 for vertices 1 and 2, 1 for vertex 3, and 3 for vertex 4. From 4 we read 4, 3, 1, 0, and reversed this is the path 0, 1, 3, 4 with three edges, which matches the distance 3. The start has no parent, which stops the walk. If the target was never discovered, there is no path; test for this before following parents.

### Check two search frontiers in a word ladder

In a word ladder, one letter is changed at a time, and every intermediate word must be in a given list. Two words are neighbours if they have the same length and differ in exactly one position. The task is the length of the shortest ladder, counted here in words including both ends.

An ordinary BFS from the start works. A faster way searches from both ends. Keep two groups of words, the *frontiers*: the words reached last from the start and the words reached last from the target. In each round, take the smaller frontier and extend all its words by one step. If a new word has already been reached from the other side, the two parts together form a complete ladder.

Finish the round before answering and take the smallest total found, because the first meeting is not always the best one within the round. A later round cannot give a shorter ladder. Before this round, all words up to some distance $p$ from the start and up to $q$ from the target were known without meeting, so every ladder has more than $p+q$ steps, and the round finds one with $p+q+1$ if it exists. In a directed graph, the search from the target must follow the edges backwards. Changing a letter can be undone, so words need no such care.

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

To list *all* shortest ladders, it is not enough to remember one way of reaching each word. Remember every **predecessor** that lies on a shortest path. Suppose that a word is first reached from a word at distance $d$, so it gets the distance $d+1$. If later another word at distance $d$ also leads to it, store that one as a second predecessor. An edge from a word at distance $d+1$ or more belongs to a longer route and is ignored.

When the target appears for the first time, finish the current layer, since other words of this layer may also lead to it. Then stop. Now walk back from the target through the stored predecessors, and at each word try all of them. Every step back lowers the distance by one, so the walk cannot run in a circle, even if the original graph has cycles.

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

The number of shortest ladders can grow exponentially with their length. If each of ten steps offers two independent choices, there are $2^{10}=1{,}024$ ladders. No algorithm can list them without spending time on each, so the time is measured relative to the size of the output. The search itself remains cheap. If the ladders are long or numerous, it is better to produce them one by one than to store all of them.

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

**Counting components.** Go through all vertices of an undirected graph. Whenever one is not yet visited, start a DFS or BFS from it and add one to the count. The traversal marks exactly the component of that vertex, so each component is counted once. The total time is $O(V+E)$, because the traversals share the visited set. If edges arrive one by one and the count is needed after each, use union–find (Chapter 117).

**Cycles in an undirected graph.** During a DFS, look at each neighbour of the current vertex. If it was visited before and is not the vertex we just came from, there are two different ways to reach it, and together they form a cycle. If two vertices may be joined by two separate edges, those two edges form a cycle too. In that case, remember the *edge* by which we came and not the vertex. Union–find offers another method: if a new edge joins two vertices that are already connected, it closes a cycle.

**Cycles in a directed graph.** Here a visited vertex is not yet a sign of a cycle. Two roads can lead to the same place without any way back. What matters is whether the vertex we have met is still *being explored*. Give each vertex one of three colours. **White** means not visited. **Grey** means that its exploration has started but not finished, so it lies on the path from the start of the search to the current vertex. **Black** means finished. An edge to a grey vertex closes a cycle: the path leads from that vertex to us, and the edge leads back. An edge to a black vertex does not.

Kahn's algorithm below gives a second test. It removes vertices without incoming edges again and again. The graph has no cycle exactly when everything can be removed.

Trace the graph $a\to b$, $a\to c$, $c\to b$. Start at $a$ (grey). Visit $b$ (grey); it has no outgoing edge, so it becomes black. Visit $c$ (grey) and look at $c\to b$: $b$ is black, so there is no cycle through this edge. Then $c$ and $a$ become black. Now add $b\to c$. Start at $a$, go to $b$, then to $c$, and look at $c\to b$: this time $b$ is grey, which means that we came to $c$ *from* $b$ and are now going back to it. The cycle is $b,c,b$. Grey means "we are still inside this vertex's call", and that is the information a single visited mark lacks.

For an undirected graph the parent test is needed for a similar reason. On a single edge 0–1, the search goes from 0 to 1 and then sees 0 again, which is the same edge and not a cycle.

## Grids as graphs

A grid with $m$ rows and $n$ columns is a graph with $mn$ vertices, the cells. Two cells are neighbours if they share a side, and in some problems also if they share only a corner. Each cell has at most 4 or 8 neighbours, so the number of edges is $O(mn)$, and a traversal takes $O(mn)$ time. The graph is not stored. From a cell $(r,c)$ we go to $(r+1,c)$, $(r-1,c)$, $(r,c+1)$ and $(r,c-1)$ and skip those outside the grid.

To remember the visited cells, use a set or a second table. Some solutions save this memory by overwriting the grid, for example turning land into water once it has been counted. This destroys the input, so ask first whether that is allowed.

**Number of islands** asks for the number of connected components of land cells. Scan the grid, and start a traversal at every land cell not yet marked. For the **largest island**, let the traversal return the number of cells it marked. **Flood fill** gives a new colour to all cells connected to a start cell that have the same colour. It has one trap. If the new colour equals the old one, a cell looks unvisited even after it was painted, and the traversal never ends. Check for this case first.

Take this grid, where 1 is land:

```text
1 1 0
0 1 0
1 0 1
```

Scan it row by row. The first land cell, (0,0), starts a traversal that marks (0,0), (0,1) and (1,1). Later (2,0) and (2,2) are still unmarked, and each starts a traversal of its own. So there are 3 islands, of areas 3, 1 and 1. If diagonal contact also counted, (1,1) would touch both corner cells, and there would be a single island. Ask which rule applies before coding.

**Surrounded regions.** Some cells contain `O` and others `X`. Every group of `O` that does not touch the border is captured and turned into `X`. Consider

```text
X X X X
X O O X
X X O X
X O X X
```

We could examine each group and ask whether it touches the border. It is simpler to ask the opposite question: which cells are safe? Start a traversal from every `O` on the border and mark what it reaches. Here the only such cell is the one in the last row, and it has no neighbour `O`, so it alone is safe. All unmarked `O`, the group of three in the middle, are captured. Each cell is visited once.

This is a useful habit. When many starting points ask the same question about a few targets, search backwards from the targets.

**Multi-source BFS.** When the question is the distance from each cell to the nearest of several sources (rotting oranges spreading minute by minute, distance to the nearest zero in a binary matrix, distance to the nearest gate), put **all** sources in the queue initially with distance 0. The BFS then expands in layers of increasing distance from the set of sources, and each cell is reached first from its nearest source. Correctness follows from the single-source proof applied to a virtual super-source connected to all sources by zero-length edges. Running a separate BFS from each source would cost $O(k\thinspace mn)$.

A single row shows the effect. The cells are `0 1 1 1 1 0`, and we want the distance to the nearest 0. The queue starts with both ends, at distance 0. The first layer reaches the cells next to them, at distance 1, and the second layer reaches the two middle cells. The result is `0 1 2 2 1 0`. Two separate searches would each have crossed the whole row, and we would then have needed the minimum of the two results. In the bound $O(k\thinspace mn)$, $k$ is the number of sources, which can itself be proportional to $mn$.

### Two grid directions and a shared queue

In the problem **Pacific Atlantic water flow**, each cell has a height. Water flows from a cell to a neighbour that is not higher. The Pacific touches the top and left edges, and the Atlantic the bottom and right edges. Which cells can send water to both? A search from every cell would repeat the same work many times. So search backwards from each ocean, and move only to cells that are at least as high. The answer consists of the cells reached by both searches.

A single row shows the idea. Let the heights be 1, 2, 4, 3, 2, with one ocean at the left end and the other at the right end. From the left we climb over 1, 2, 4 and stop, since 3 is lower than 4. From the right we climb over 2, 3, 4 and stop. Only the cell with height 4, the summit, is in both sets. The two searches need separate visited sets. With a shared one, the second search would find the summit already marked and would not count it.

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

When do two islands have the same shape? The usual rule is that one can be shifted onto the other, without turning or mirroring it. We need a description of an island that does not change under a shift. Take its first cell in reading order (top row first, then left to right) as the **anchor**, and write down for every cell how many rows and columns it is away from the anchor. An island with the cells (2,3), (2,4), (3,3) becomes (0,0), (0,1), (1,0). The same island at (5,1), (5,2), (6,1) gives the same list. If the lists are equal, putting one anchor on the other makes all cells match, so the shapes are equal. Store each list in a set, and count its members.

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

A graph is **bipartite** if its vertices can be divided into two groups so that every edge goes from one group to the other and none stays inside a group. An example is a graph of applicants and jobs, with an edge for each application. We can also say that the vertices can be painted in two colours so that neighbours always differ.

To test this, start at any vertex and give it colour 0. Its neighbours must have colour 1, their neighbours colour 0, and so on. Each colour is forced, so there is nothing to try out. If an edge joins two vertices of the same colour, the graph is not bipartite. Repeat this for every component. The problem *possible bipartition* is exactly this test: divide people into two groups so that no two who dislike each other are together.

**Theorem.** A graph is bipartite if and only if it has no cycle with an odd number of edges. One direction is easy. Going around a cycle, the colours alternate, and after an odd number of steps we return to the start with the wrong colour. For the other direction we show that a failed test always reveals an odd cycle. The example and the short argument after it do this.

On the six-vertex example, colour 0 with colour 0, then 1 and 2 with colour 1, then 3 with colour 0, then 4 with colour 1. No edge joins equal colours, so this component is bipartite with groups $\lbrace0,3\rbrace$ and $\lbrace1,2,4\rbrace$. Now add the edge 1–2. Both ends have colour 1, so the test fails. The two tree paths from 1 and from 2 up to their common ancestor 0 have one edge each, and with the new edge they form the cycle 0, 1, 2 of length $1+1+1=3$.

The length is odd in general, for the following reason. Let $p$ and $q$ be the lengths of the two tree paths up to the common ancestor. The two ends have the same colour, so their depths are both even or both odd, and the depths differ from $p$ and $q$ by the same number, the depth of the ancestor. Hence $p$ and $q$ are both even or both odd, $p+q$ is even, and the cycle length $p+q+1$ is odd.

### Clone a graph with cycles

To clone a graph means to build a copy with new vertices that are connected in the same way. The difficulty is that a vertex can be reached along several paths, but must be copied only once. Keep a dictionary from each original vertex to its copy. Use the vertex object itself as the key and not its label, since two vertices may have the same label.

The order of two steps is important: enter the copy in the dictionary *before* going to the neighbours. Take two vertices A and B that are joined to each other. We copy A and go to B, and from B we see A again. If the copy of A is in the dictionary, B uses it, and we are done. If not, we would copy A again, then B again, without end.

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

Suppose that an edge $u\to v$ means that $u$ must be done before $v$. A **topological order** is a list of all vertices in which every edge points from an earlier to a later one. It is an order in which the tasks can be done.

**A topological order exists if and only if the graph has no directed cycle.** If there is a cycle, each of its vertices would have to come before the next, and so finally before itself, which is impossible. Now suppose that there is no cycle. Then some vertex has no incoming edge. To see this, start anywhere and walk backwards along incoming edges. If every vertex had one, we could walk forever. But there are only finitely many vertices, so we would meet one a second time, and that would be a cycle. Put the vertex without incoming edges first in the list and remove it. The remaining graph has no cycle either, so we can repeat the step until nothing is left.

**Kahn's algorithm** carries out this proof. Count the incoming edges of every vertex, and put all vertices with count zero in a queue. Take a vertex from the queue and append it to the order. For each of its outgoing edges, lower the count of the vertex at the other end by one. If a count becomes zero, that vertex enters the queue. Every edge is handled once, so the time is $O(V+E)$.

At the end, compare the length of the order with the number of vertices. If some are missing, each of them still has an incoming edge from another missing one, so there is a cycle among them. If several orders are possible and the alphabetically smallest is wanted, replace the queue by a min-heap.

```python
from collections import deque

def kahn_order(n, edges):
    adj, missing = [[] for _ in range(n)], [0] * n
    for u, v in edges:                     # u must come before v
        adj[u].append(v); missing[v] += 1
    queue = deque(v for v in range(n) if missing[v] == 0)
    order = []
    while queue:
        u = queue.popleft(); order.append(u)
        for v in adj[u]:
            missing[v] -= 1                # one prerequisite of v is done
            if missing[v] == 0: queue.append(v)
    return order if len(order) == n else None     # None: there is a cycle

assert kahn_order(6, [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]) == [0, 5, 1, 2, 3, 4]
assert kahn_order(3, [(0, 1), (1, 2), (2, 1)]) is None
```

Read the in-degree as "number of unfinished prerequisites". For the directed six-vertex example the counts of vertices 0 to 5 start at 0, 1, 1, 2, 1, 0. The queue starts with 0 and 5. Removing 0 lowers the counts of 1 and 2 to zero, so both enter the queue. Removing 5 changes nothing. Removing 1 lowers the count of 3 from 2 to 1: it must still wait. Removing 2 lowers it to 0, then 3 is removed, and then 4. In the second call, 1 and 2 wait for each other, neither count reaches zero, and only one of the three vertices is output.

**Topological sort with DFS.** DFS finishes a vertex only after everything reachable from it has been finished. So if we write down each vertex at the moment it finishes, a vertex always comes after its successors. Reversing the list puts it before them, as required. If the search meets a grey vertex, there is a cycle and no order exists.

On the same directed graph, DFS from 0 goes to 1, 3 and 4. The finishing order begins 4, 3, 1. Then 2 is visited from 0; its successor 3 is already finished, so 2 finishes, and then 0. Finally 5 is visited and finishes. The finishing order is 4, 3, 1, 2, 0, 5, and the reversed order 5, 0, 2, 1, 3, 4 is valid: every edge points to the right. It differs from Kahn's order, and both are correct. Listing the vertices in the order they are *discovered* would be wrong in general. In the graph with edges $0\to1$, $0\to2$, $2\to1$, the discovery order is 0, 1, 2, which breaks $2\to1$.

**Course schedule** problems ask whether all courses can be taken, given their prerequisites, and in which order. The first question is whether the graph has a cycle, and the second is topological sorting.

**Alien dictionary** hides the graph. We get a list of words sorted according to an unknown alphabet, and we must find the order of the letters. Compare each word with the next one. The first position at which they differ gives one edge between two letters. Then sort topologically. There is one trap: if a word is followed by its own beginning, such as "abc" before "ab", no alphabet can produce this list, because a shorter word always comes first. The input is then invalid.

As an example of the second problem, take the sorted words "wrt", "wrf", "er", "ett", "rftt". Compare neighbours and stop at the first difference. "wrt" and "wrf" give t before f. "wrf" and "er" give w before e. "er" and "ett" give r before t. "ett" and "rftt" give e before r. The edges $w\to e\to r\to t\to f$ form a chain, so the alphabet order is w, e, r, t, f. Letters after the first difference say nothing, exactly as in an ordinary dictionary. Letters that occur in some word but in no edge must still be added as vertices.

**Computing values along a DAG.** Many quantities at a vertex can be computed from the same quantities at the vertices with an edge to it. If we go through the vertices in topological order, these are always ready. In this way we can count the paths from $s$ to every vertex, find shortest paths even with negative weights, and find the *longest* path. The last is remarkable, because in graphs with cycles no efficient algorithm for the longest simple path is known (the problem is NP-hard, Chapter 127). Chapter 119 shows that every dynamic program can be seen in this way.

Suppose that the vertices 0 to 4 of the directed example are tasks that take 3, 2, 4, 1 and 2 days, and that any number of tasks can run at the same time. A task starts when its last prerequisite ends. The finishing days are therefore 3 for task 0, $3+2=5$ for task 1, $3+4=7$ for task 2, $\max(5,7)+1=8$ for task 3, and $8+2=10$ for task 4. The path 0, 2, 3, 4 determines the total: a delay of one day on any of its tasks delays the project, while task 1 can slip by two days without effect. That path is the critical path. For the number of paths from 0 to 4, replace the maximum by a sum: 1, 1, 1, $1+1=2$, 2.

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

**0–1 BFS.** Suppose that every edge costs 0 or 1, for example because some moves are free. BFS is not correct any more, since a path with more edges can be cheaper. But a small change repairs it. Use a **deque**, a queue that accepts entries at both ends. When an edge of cost 0 improves a neighbour, the neighbour has the same distance as the current vertex, so put it at the *front*. After an edge of cost 1, put it at the *back*. The entries stay sorted by distance, with at most two different values, just as in ordinary BFS. So no heap is needed, and the time is $O(V+E)$. A vertex may be entered twice, and an entry that is out of date is skipped. Typical problems ask for the smallest number of walls to remove on the way, or the smallest number of arrows to turn.

**Dijkstra's algorithm.** Maintain tentative distances; repeatedly take the unfinalized vertex with the smallest tentative distance, finalize it, and relax its outgoing edges ($`\text{dist}[v]\leftarrow\min(\text{dist}[v],\text{dist}[u]+w(u,v))`$). With a binary heap and lazy deletion (push a new entry on every improvement; skip popped entries whose distance is larger than the recorded one), each edge causes at most one push: $O((V+E)\log V)$.

```python
import heapq

def dijkstra_heap(adj, source):            # adj[u] = list of (v, weight), weight >= 0
    dist = {source: 0}
    heap = [(0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]: continue           # stale entry: a better one came first
        for v, w in adj[u]:
            if d + w < dist.get(v, float("inf")):
                dist[v] = d + w
                heapq.heappush(heap, (d + w, v))
    return dist

roads = {"s": [("a", 4), ("b", 1)], "a": [("c", 1)], "b": [("a", 2), ("c", 5)], "c": []}
assert dijkstra_heap(roads, "s") == {"s": 0, "a": 3, "b": 1, "c": 4}
```

To **relax** an edge $u\to v$ means to ask whether going to $u$ first and then along this edge is better than the best route to $v$ known so far. The example has the roads $s\to a$ of length 4, $s\to b$ of length 1, $b\to a$ of length 2, $a\to c$ of length 1 and $b\to c$ of length 5.

| popped | what happens | heap afterwards |
|---|---|---|
| 0, s | a gets 4, b gets 1 | (1,b), (4,a) |
| 1, b | a improves to $1+2=3$, c gets $1+5=6$ | (3,a), (4,a), (6,c) |
| 3, a | c improves to $3+1=4$ | (4,a), (4,c), (6,c) |
| 4, a | stale, since a has distance 3 | (4,c), (6,c) |
| 4, c | no outgoing edges | (6,c) |
| 6, c | stale | empty |

The best route to $c$ is $s,b,a,c$ with length 4. It has the most edges of the three routes. The first distance recorded for $a$ was 4, so a tentative value can still change; only a value that has been *popped* is final.

**Why it is correct.** Let $\delta(v)$ be the true shortest distance of $v$ from the source $s$. We claim that when a vertex is finalized, its recorded distance is the true one. Suppose that this fails, and let $u$ be the *first* vertex for which it fails. Its recorded distance is then too large, $\text{dist}[u]>\delta(u)$.

Take a true shortest path from $s$ to $u$. Follow it from $s$ and stop at the first vertex $y$ that is not yet finalized when $u$ is popped. The vertex $x$ just before $y$ on the path is finalized. It was finalized before $u$, so its distance is right. When it was finalized, its edge to $y$ was relaxed, and this gave $y$ the distance along the shortest path. So $\text{dist}[y]=\delta(y)$.

Now compare $y$ with $u$. On the path, $y$ comes before $u$ or is equal to it, and the edges between them have non-negative weight. So

```math
\text{dist}[y]=\delta(y)\le\delta(u)<\text{dist}[u].
```

The vertex $y$ therefore had a smaller entry in the heap than $u$, and it would have been popped first. This contradicts the choice of $u$. $\square$

**Where negative weights break it.** The step $\delta(y)\le\delta(u)$ is false if an edge after $y$ is negative. Take the edges $s\to a$ of weight 2, $s\to b$ of weight 3 and $b\to a$ of weight $-2$. Dijkstra finalizes $a$ at distance 2, but the route through $b$ has length 1.

A detail that interviewers like: the code above does not mark vertices as finished. It only skips entries that are out of date. On this example it puts $a$ in the heap again when $b$ improves it, and it ends with the right value 1. But then a vertex is no longer finished when it is popped, and the time bound is lost: with negative edges, vertices can be processed exponentially many times. Use Bellman–Ford if negative weights can occur.

The idea of the proof in the example: when $a$ is popped with distance 3, could a cheaper route exist? Any other route has to leave the finished set $\lbrace s,b\rbrace$ by some edge, and the first vertex it reaches outside has a tentative distance of at least 3, because 3 was the smallest entry in the heap. The rest of the route costs at least 0. So the route costs at least 3. Both steps are needed, and the second is the one that a negative edge destroys.

**Bellman–Ford** also works with negative weights. It does not choose a clever order. It relaxes *every* edge once, and repeats this $V-1$ times. After $i$ rounds, every shortest path with at most $i$ edges has been found, and possibly some longer ones. A shortest path never needs more than $V-1$ edges if there is no negative cycle, as shown below. The time is $O(VE)$.

A **negative cycle** is a cycle whose weights have a negative sum. Going round it again and again makes the route cheaper without limit, so no shortest path exists. To detect one, run one more round. If some distance still improves, there is a negative cycle that can be reached from the source.

**Cheapest flight with at most $`k`$ stops** is the same method with $k+1$ rounds, because $k$ stops mean $k+1$ flights. Here each round must read the distances from a *copy* made before the round. Otherwise a value improved in this round is used again in the same round, and a route can become longer than allowed.

Take $s\to a$ of weight 2, $s\to b$ of weight 3, $b\to a$ of weight $-2$ and $a\to t$ of weight 4, and suppose that the edge list happens to be in the worst order: $a\to t$, $b\to a$, $s\to a$, $s\to b$.

| after round | $s$ | $a$ | $b$ | $t$ |
|---|---|---|---|---|
| 0 | 0 | $\infty$ | $\infty$ | $\infty$ |
| 1 | 0 | 2 | 3 | $\infty$ |
| 2 | 0 | 1 | 3 | 6 |
| 3 | 0 | 1 | 3 | 5 |

The shortest path to $t$ is $s,b,a,t$, with $3-2+4=5$. It has three edges, and in this order one edge of it becomes effective per round, so all $V-1=3$ rounds are needed. A lucky order can finish earlier, and an implementation may stop as soon as a round changes nothing.

Why at most $V-1$ edges? A path with $V$ edges visits $V+1$ vertices, so some vertex occurs twice and the part between is a cycle. If no cycle has negative cost, removing the cycle does not make the path longer in cost. So some shortest path has no repeated vertex.

The copy in the flights problem matters even in a tiny case. The flights are $s\to a$ for 1, $a\to t$ for 1 and $s\to t$ for 5, with no stops allowed, which means one round. Relaxing in place, in this order, sets $a$ to 1 and then immediately $t$ to 2. That is a route with one stop. With a copy, the second relaxation still sees $a=\infty$, and the answer is 5.

**Floyd–Warshall** finds the shortest distances between *all* pairs of vertices. Number the vertices $1,\dots,V$. Let $d_k(i,j)$ be the length of the shortest path from $i$ to $j$ whose *intermediate* vertices, those between the two ends, all have numbers at most $k$. For $k=0$ no intermediate vertex is allowed, so $d_0(i,j)$ is the weight of the direct edge, or $\infty$ if there is none. When vertex $k$ becomes available, there are two possibilities. Either the best path does not use it, or it goes from $i$ to $k$ and then from $k$ to $j$:

```math
d_k(i,j)=\min\bigl(d_{k-1}(i,j),\ d_{k-1}(i,k)+d_{k-1}(k,j)\bigr).
```

After $k=V$, all vertices are allowed and the distances are final. The code has three nested loops, and $k$ must be the outermost, because $d_k$ needs the complete table $d_{k-1}$. One table is enough, as shown in the theory section. The time is $O(V^3)$ and the memory $O(V^2)$. If a diagonal entry becomes negative, that vertex lies on a negative cycle. For a sparse graph with non-negative weights, it is faster to run Dijkstra once from every vertex.

Take three vertices with edges $0\to1$ of weight 3, $1\to2$ of weight 2, $0\to2$ of weight 10 and $2\to0$ of weight 1. Allowing vertex 0 in the middle gives $2\to1$ by way of 0, at cost $1+3=4$. Allowing also vertex 1 improves $0\to2$ from 10 to $3+2=5$. Allowing also vertex 2 gives $1\to0$ at cost $2+1=3$. The recurrence says only this: a best route either avoids vertex $k$, or goes to $k$ once and leaves it once, and both halves use only earlier intermediate vertices. It passes $k$ once because, without negative cycles, returning to $k$ never helps.

**Other ways to measure a path.** Dijkstra's proof needs only one property: making a path longer never makes its value better. So the sum can be replaced. In a **minimax** problem, the value of a path is its *largest* step, and we want this to be small. An example is a hike on which the steepest single step should be as small as possible. Replace `dist[u] + w` by `max(dist[u], w)`. For the **most reliable path**, each edge works with some probability, and the value of a path is the product. Always pop the largest value first.

Minimax problems have two other solutions, and an interviewer may ask for them. One is to binary search on the allowed step and test with BFS whether the target can be reached (Chapter 113). The other adds edges in order of increasing weight, with union–find, until start and target are connected (Chapter 117).

Two small cases make this concrete. For the minimax path, one route has steps 5, 1, 1 and another has steps 3, 3, 3. The sums are 7 and 9, so the ordinary shortest path is the first. The largest steps are 5 and 3, so the minimax path is the second. For probabilities, two links that work with probability 0.9 each give $0.9\cdot0.9=0.81$, which is better than a direct link with 0.8. Multiplying by a number of at most 1 can never increase a probability, just as adding a non-negative length can never shorten a route. This is the property that the proof uses.

**A\* search** speeds up a single-pair search with a **heuristic** $h(v)$ estimating the remaining distance to the target, ordering the heap by $\text{dist}[v]+h(v)$. If $h$ is **admissible** (never overestimates) and **consistent** ($`h(u)\le w(u,v)+h(v)`$), A* finds shortest paths and finalizes each vertex once; with $h=0$ it is Dijkstra. On grids, the Manhattan distance is a consistent heuristic for 4-directional unit moves.

A corridor shows why this helps. The cells are numbered $-3$ to 3, the start is 0, the goal is 3, and each step costs 1. Dijkstra treats both directions alike and visits $-1$ and $-2$ as well as 1 and 2 before it reaches the goal. A* uses $h(v)=3-v$, the number of steps still needed. Going right, $\text{dist}+h$ stays at 3: it is $1+2$ at cell 1 and $2+1$ at cell 2. Going left, it is already $1+4=5$ at cell $-1$. So the left side waits in the heap and is never expanded.

**Bidirectional BFS** searches from the start and from the target at the same time, until the two searches meet. Suppose that every vertex has $b$ new neighbours and that the target is $d$ steps away. A single search looks at about $b^d$ vertices. Two searches of depth $d/2$ look at about $2b^{d/2}$. For $b=10$ and $d=6$ that is 2,000 instead of 1,000,000. Extend the smaller side first. The target must be known in advance, and we must be able to walk the edges backwards from it.

### Why the weight condition changes the algorithm

Start with edges from $s$ to $a$ of weight 2, from $s$ to $b$ of weight 3, and from $b$ to $a$ of weight $-2$. A tentative distance is the total cost of the best path found so far. Immediately after processing $s$, the two tentative distances are 2 and 3. If an algorithm accepts the first popped distance to $a$ as final, it returns 2. Yet the path through $b$ costs $3-2=1$.

With weights that are not negative, this cannot happen. Every other route to $a$ first has to reach some vertex outside the finished ones, and the heap says that this alone costs at least 2. The rest of the route costs at least 0. In the example the second step fails. Reaching $b$ costs 3, more than 2, but the rest of the route costs $-2$, and the total is only 1.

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

Many problems are shortest-path problems although they do not mention a graph. The vertices are the possible **states** of a situation, and the edges are the allowed moves.

In *Open the lock*, a lock has four wheels with ten digits each. A state is a code such as 0129, so there are $10^4$ states. A move turns one wheel by one step, which gives eight neighbours. Forbidden codes are removed, and BFS finds the smallest number of moves. In *Word ladder*, the states are words. To find the neighbours of a word with $L$ letters, replace each letter by each of the 26 letters and look up the result in a set. That is $26L$ lookups, usually far fewer than comparing the word with every other. In a *sliding puzzle*, a state is the arrangement of all tiles, stored as a string or a tuple so that it can be put in a set.

**The state must contain everything that matters for the future.** Consider the corridor `a . @ . A`. We start at `@`, the key `a` is at the left end, and the locked door `A` at the right end is the goal. The solution is to go two steps left, take the key, and go four steps right, six moves in all. A search that marks only cells as visited fails: on the way back, all cells are already marked. The cell alone is not a complete state. The state is the cell together with the set of keys we hold, and coming back to the same cell with a new key is a new state. With $k$ keys there are $2^k$ possible sets, usually stored as the bits of a number (Chapter 123), and at most $mn\cdot2^k$ states in a grid.

### Practice with a shortest path and a limited resource

A graph has unit-length moves from $s$ to $a$ and $s$ to $b$, and from $b$ to $a$. The direct move from $s$ to $a$ consumes one battery charge. The route through $b$ consumes none. The only exit from $a$ to $t$ consumes one charge, and the traveler starts with one. If the search marks only vertex $a$ as visited, the direct route can prevent it from considering the later arrival through $b$. The direct route cannot reach $t$.

So take as the state the pair of the vertex and the remaining charge. Start from $(s,1)$. The direct move leads to $(a,0)$, and the route through $b$ leads to $(a,1)$. From $(a,0)$ the exit cannot be used. From $(a,1)$ it leads to $(t,0)$, after three moves in total. If we start with $B$ charges, the charge has $B+1$ possible values, and there are at most $V(B+1)$ states. Every move counts as one, so BFS on the states gives the smallest number of moves. If the moves had different durations, we would run Dijkstra on the same states.

### Practice with one half-price edge

A coupon halves the price of one flight of your choice. What is the cheapest journey? The future depends on two things: where we are, and whether the coupon is still available. So a state is $(v,u)$, where $v$ is the vertex and $u$ is 0 before the coupon is used and 1 afterwards. From $(v,0)$ we can take a flight at full price and stay at $u=0$, or at half price and move to $u=1$. From $(v,1)$ only the full price is possible.

Half of an odd price is not a whole number. To avoid rounding errors, count in half units: a flight of price $w$ costs $2w$ at full price and $w$ with the coupon. Divide the result by two at the end. All costs are non-negative, so Dijkstra applies, and the answer is the cheaper of the two states at the destination. If the coupon *must* be used, only the state with $u=1$ counts.

Choosing the cheapest full-price route first and then applying the coupon to it is wrong. Suppose that one route costs $3+3+3=9$ and a direct edge costs 10. With the coupon, the first route costs $1.5+3+3=7.5$, and the direct edge costs 5. In the doubled units, these are 15 and 10. The coupon changes which route is best, so its use has to be part of the search.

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

An **Euler path** uses every *edge* of a graph exactly once; vertices may be visited repeatedly. If it ends where it began, it is an **Euler circuit**. The task of drawing a figure without lifting the pen is an example.

Whether one exists can be read from the degrees. Every time the path passes through a vertex, it uses two of its edges, one to arrive and one to leave. Only at the start and at the end can a single edge be left over. So a connected undirected graph has an Euler path exactly when zero or two vertices have odd degree. With zero, the path is a circuit. With two, it starts at one of them and ends at the other. Take the triangle 0, 1, 2 with an additional edge from 2 to 3. The degrees are 2, 2, 3, 1. The path must start or end at 2 and 3, for example 2, 0, 1, 2, 3.

In a directed graph, arrivals and departures must balance. For a circuit, every vertex has as many incoming as outgoing edges. For a path that is not a circuit, the start has one more outgoing edge, the end has one more incoming edge, and all others are balanced.

**Hierholzer's algorithm** finds the path in $O(E)$ time. Walk along unused edges until you are stuck. Write down the vertex where you are stuck, go one step back, and if there are unused edges there, walk on. In the end, reverse what was written down. **Reconstruct itinerary** asks for a journey that uses all flight tickets, and among several possible ones for the alphabetically smallest. It is the same algorithm, where the next destination is always the alphabetically smallest one left.

Take the tickets JFK→KUL, JFK→NRT and NRT→JFK. The greedy walk takes KUL first because it is alphabetically smaller, and it is stuck with two tickets unused. Hierholzer's algorithm does not discard this. KUL has no unused ticket, so it is the *end* of the journey: write it down and go back to JFK. From JFK go to NRT and then to JFK, where no ticket is left. Write JFK, NRT, JFK while going back. The written list is KUL, JFK, NRT, JFK, and reversed it is the itinerary JFK, NRT, JFK, KUL. Writing vertices when they are *left for the last time*, and not when they are reached, is what makes the dead end harmless.

## Theory of graph search

This section explains why the algorithms work. It starts with the times at which DFS enters and leaves the vertices, which justify the cycle test and topological sorting. Then come Johnson's method for all pairs with negative edges, the conditions under which A* is correct, the reason why Floyd–Warshall needs only one table, and Euler's theorem. The last part says what is known about the fastest possible shortest-path algorithm.

### The structure of depth-first search

Run DFS on a directed graph, restarting from every undiscovered vertex, and record for each vertex $u$ its discovery time $d(u)$ and finishing time $f(u)$ from one clock.

On the directed six-vertex example the clock gives these times. Each start or finish advances the clock by one.

| vertex | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| start $d$ | 1 | 2 | 8 | 3 | 4 | 11 |
| finish $f$ | 10 | 7 | 9 | 6 | 5 | 12 |

The interval of 4, $[4,5]$, lies inside that of 3, $[3,6]$, which lies inside $[2,7]$ and $[1,10]$. This nesting is the chain 0, 1, 3, 4 of the search. The intervals of 1 and 2, $[2,7]$ and $[8,9]$, are disjoint, because neither was reached from the other. The edge $2\to3$ goes from $[8,9]$ to the earlier interval $[3,6]$: it is a cross edge in the classification below. The other four edges are tree edges. On every edge the finishing time decreases, for example from 9 to 6 on $2\to3$.

**Parenthesis theorem.** The intervals $[d(u),f(u)]$ and $[d(v),f(v)]$ of two vertices either lie apart, or one lies inside the other. The second happens exactly when one vertex is a descendant of the other in the tree formed by the search. The name comes from brackets in a formula, which behave in the same way.

*Proof.* Let $u$ be the vertex discovered first. There are two cases. If $u$ is already finished when $v$ is discovered, the intervals lie apart. If $u$ is not finished, then $v$ is discovered during the call of $u$, directly or inside other calls that $u$ has started. So $v$ is a descendant of $u$. All calls started inside a call end before it does, so $f(v)< f(u)$, and the interval of $v$ lies inside that of $u$. $\square$

**White-path theorem.** A vertex $v$ becomes a descendant of $u$ if and only if, at the moment $u$ is discovered, there is a path from $u$ to $v$ on which all vertices are still undiscovered (white), apart from $u$ itself.

*If $`v`$ is a descendant*, look at the path in the search tree from $u$ to $v$. All vertices on it are discovered after $u$, so at the time $d(u)$ they were white.

*If there is a white path*, suppose that some vertex on it does not become a descendant of $u$, and let $w$ be the first one. The vertex $x$ before $w$ on the path is a descendant of $u$ or $u$ itself. Before $x$ is finished, DFS looks at the edge $x\to w$. If $w$ is still white at that time, it becomes a child of $x$, and so a descendant of $u$. If $w$ is no longer white, it was discovered after $u$, since it was white at $d(u)$, and before $x$ finished. So it was discovered while $u$ was not finished, and by the parenthesis theorem it is a descendant of $u$. Both cases contradict the choice of $w$. $\square$

**Edge classification.** Each edge $u\to v$ is a *tree* edge (it discovered $v$), a *back* edge ($v$ is an ancestor of $u$, grey when scanned), a *forward* edge ($v$ is a non-child descendant, black, with $`d(u)< d(v)`$) or a *cross* edge ($v$ is black and $d(v)< d(u)$, in another subtree or tree). Two consequences are the basis of this chapter's algorithms. *A directed graph has a cycle if and only if DFS finds a back edge*: a back edge closes a cycle with the tree path; conversely, if a cycle exists, let $v$ be its first vertex discovered and $u$ its predecessor on the cycle; by the white-path theorem $u$ becomes a descendant of $v$, so the edge $u\to v$ goes to an ancestor, a back edge. *In a DAG, every edge $`u\to v`$ has* $`f(v)< f(u)`$: for tree, forward and cross edges this follows from the interval relations, and there are no back edges; hence listing vertices by decreasing finishing time is a topological order. In undirected graphs, DFS produces only tree and back edges, because an edge to a finished vertex would have been explored from that vertex while it was on the stack.

A common follow-up is: when is the topological order **unique**? The answer is: exactly when each vertex of the order has an edge to the next one. If two neighbours $x,y$ in the order are not joined by an edge, we can exchange them, and the order is still valid, so there are at least two. If every neighbouring pair is joined, each edge forces its two vertices into this order, and nothing can be moved. With the edges $0\to1$, $1\to2$, $0\to2$ the only order is 0, 1, 2. Without the edge $1\to2$, the order 0, 2, 1 is valid too. In Kahn's algorithm, the order is unique if the queue never holds more than one vertex.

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

The laboratory tested these statements on 500 random directed graphs. Every pair of intervals was nested or apart, and every edge satisfied the relation of its class. There were 1,563 tree edges, 828 back edges, 252 forward edges and 1,017 cross edges. A back edge was found exactly when Kahn's algorithm reported a cycle. Such a test does not replace the proof, but it would have revealed a mistake in the code or in the statement.

### All pairs with negative edges: Johnson's reweighting

We want the distances between all pairs of vertices in a sparse graph that has some negative edges but no negative cycle. Bellman–Ford from every vertex takes $O(V^2E)$. Dijkstra from every vertex would be faster, but negative edges are not allowed. **Johnson's algorithm** (1977) first changes the weights so that none is negative, in a way that does not change which paths are shortest. Then it runs Dijkstra.

The idea is to give each vertex $v$ a number $h(v)$, like a height above sea level. Add a new vertex $q$ with an edge of weight 0 to every other vertex, and run Bellman–Ford once from $q$. Let $h(v)$ be the resulting distance from $q$ to $v$. Because of the direct edge of weight 0, $h(v)$ is at most 0. If there is a negative cycle, Bellman–Ford reports it here, and we stop. Now give every edge the new weight

```math
w'(u,v)=w(u,v)+h(u)-h(v).
```

*The new weights are not negative.* One way to go from $q$ to $v$ is to go to $u$ first and then along the edge. The shortest way cannot be longer than this, so $h(v)\le h(u)+w(u,v)$. Bringing $h(v)$ to the other side gives $w'(u,v)\ge0$.

*The shortest paths stay the same.* Take a path $v_0,v_1,\dots,v_k$ and add up its new weights:

```math
\begin{aligned}
\sum_{i=1}^{k}w'(v_{i-1},v_i)
&=\sum_{i=1}^{k}\bigl[w(v_{i-1},v_i)+h(v_{i-1})-h(v_i)\bigr]\\
&=\sum_{i=1}^{k}w(v_{i-1},v_i)+h(v_0)-h(v_k).
\end{aligned}
```

In the sum, each $h$ of a vertex inside the path appears once with a plus and once with a minus, so they cancel. Only the two ends remain. All paths from $v_0$ to $v_k$ therefore change by the *same* amount, and the shortest one is still the shortest. After Dijkstra, we subtract $h(v_0)-h(v_k)$ to get the true distance.

The total time is $O(VE)$ for Bellman–Ford and $O(V(V+E)\log V)$ for the $V$ runs of Dijkstra. On sparse graphs this is better than the $O(V^3)$ of Floyd–Warshall. A function $h$ used in this way is called a **potential**. The same idea appears in the algorithms for matching and for flows with costs (Chapter 125).

Check it on the negative-edge example: $s\to a$ of weight 2, $s\to b$ of weight 3, $b\to a$ of weight $-2$. From $q$, all vertices are at distance 0 except $a$, which is reached through $b$ at $0-2=-2$. So $h(s)=h(b)=0$ and $h(a)=-2$. The new weights are $2+0+2=4$ for $s\to a$, $3+0-0=3$ for $s\to b$, and $-2+0+2=0$ for $b\to a$. All are non-negative, so Dijkstra may be used. It finds distance $3+0=3$ to $a$. Undo the shift: $3-h(s)+h(a)=3-0-2=1$, the true distance.

The word *telescopes* means that neighbouring terms cancel. On the path $s,b,a$ the shift is $[h(s)-h(b)]+[h(b)-h(a)]$. The two terms with $h(b)$ cancel, and only $h(s)-h(a)$ is left. The same happens on every path between the same ends. Adding one large constant to every edge, which looks simpler, does not work: a path with more edges would receive the constant more often.

### A* search: when it is optimal

A* always continues with the vertex that has the smallest value

```math
f(v)=g(v)+h(v),
```

where $g(v)$ is the best known distance from the start to $v$ and $h(v)$ is an estimate of the distance that is still ahead, from $v$ to the goal. So $f(v)$ estimates the length of a whole route through $v$. How good must the estimate be? Two conditions are used. Let $\delta(v,\text{goal})$ be the true remaining distance.

The estimate is **admissible** if it is never too large: $h(v)\le\delta(v,\text{goal})$ for every $v$. It is **consistent** if it is 0 at the goal and never drops along an edge by more than the edge's length:

```math
h(u)\le w(u,v)+h(v)\qquad\text{for every edge }u\to v.
```

For moves on a grid, the Manhattan distance (rows plus columns still to go) has both properties. A single step costs 1 and changes it by at most 1.

Consistency is the stronger condition. Follow a shortest path from $v$ to the goal, with the edge lengths $w_1,\dots,w_k$. Each edge lowers $h$ by at most its length, and at the end $h$ is 0. So $h(v)\le w_1+\cdots+w_k=\delta(v,\text{goal})$, which is admissibility.

**An admissible estimate gives a shortest path**, provided that A* stops when it pops the goal, and that it may return to a vertex if it finds a better way to it. Suppose that A* pops the goal with a cost $C$ larger than the true optimum $\delta^\ast$. Take a shortest path from the start to the goal. Some vertex on it is still waiting in the heap; let $v$ be the first one. All vertices before it have been processed with their true distances, so $g(v)$ is the true distance $\delta(s,v)$. Then

```math
f(v)=\delta(s,v)+h(v)\le\delta(s,v)+\delta(v,\text{goal})=\delta^\ast< C.
```

The first inequality is admissibility, and the equality holds because $v$ lies on a shortest path. So $v$ has a smaller value than the goal and would have been popped before it, a contradiction.

**A consistent estimate means that no vertex is processed twice.** Go from $u$ along an edge to $v$. The new value is

```math
f(v)=g(u)+w(u,v)+h(v)\ge g(u)+h(u)=f(u),
```

where the inequality is exactly consistency. So $f$ never decreases along a path. There is another way to see this. Define new weights $w'(u,v)=w(u,v)-h(u)+h(v)$. Consistency says that they are not negative, and by the cancellation argument above they do not change which paths are shortest. A* with $h$ is nothing else than Dijkstra with the weights $w'$, so each vertex has its true distance when it is popped.

If the estimate is admissible but not consistent, the result is still optimal, but a vertex may have to be processed again, as in the example below. If the estimate is sometimes too large, the result may be longer than necessary. This can be a deliberate choice. **Weighted A\*** multiplies an admissible $h$ by a factor $1+\varepsilon$. It usually looks at fewer vertices, and the path it finds is at most $1+\varepsilon$ times as long as the shortest.

Here is a case where reopening is needed. The edges are $s\to a$ of weight 1, $a\to b$ of weight 1, $s\to b$ of weight 3 and $b\to g$ of weight 3, and the goal is $g$. The best route is $s,a,b,g$ with cost 5. Take $h(a)=4$ and $h=0$ elsewhere. This is admissible, since the true remaining distance from $a$ is 4. It is not consistent on $a\to b$, because $4>1+0$. A* pops $s$, and then sees $f(a)=1+4=5$ and $f(b)=3+0=3$. It pops $b$ with cost 3, although the best cost of $b$ is 2, and gives $g$ the cost 6. Then it pops $a$ and finds the better route to $b$. If $b$ may be reopened, the result is 5. If closed vertices are never revisited, the result is 6, which is wrong.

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

The laboratory compared Johnson's algorithm with Floyd–Warshall on 200 random graphs with 749 negative edges in total. The distances agreed, and no new weight was negative. The graphs were made by shifting non-negative weights with random potentials, which guarantees that there is no negative cycle.

It also ran four searches on a grid of 60 by 60 cells, where most cells cost 1 to enter and some cost 6:

| Search | Cells processed | Processed again | Cost of the path |
|---|---:|---:|---:|
| Dijkstra | 2,863 | 0 | 137 |
| A* with the Manhattan distance (consistent) | 1,487 | 0 | 137 |
| A* with an admissible but inconsistent estimate | 1,635 | 12 | 137 |
| A* with three times the Manhattan distance | 179 | – | 161 |

The inconsistent estimate uses the Manhattan distance on half of the cells and 0 on the others. The last search is much faster, but its path is 18% longer than the shortest. The theory guarantees only that it is at most three times as long. These are results for one grid, not general factors.

### Floyd–Warshall in place

The dynamic program $d_k(i,j)=\min(d_{k-1}(i,j),d_{k-1}(i,k)+d_{k-1}(k,j))$ needs two layers in principle, but the implementation updates one table in place. This is safe because, during iteration $k$, the entries $d(i,k)$ and $d(k,j)$ that the update reads do not change: updating $d(i,k)$ would require $d(i,k)+d(k,k)< d(i,k)$, that is, $d(k,k)<0$, which happens only if a negative cycle passes through $k$. So, without negative cycles, the in-place table at the end of iteration $k$ equals $d_k$. The order of loops matters for a different reason: with $k$ innermost, the recurrence would combine values that have not yet used the intermediate vertices they need.

To see the damage from a wrong loop order, take four vertices and the edges $0\to3$, $3\to2$, $2\to1$, each of weight 1. The distance from 0 to 1 is 3. With $i$ outermost, $j$ next and $k$ innermost, the pair $(0,1)$ is handled first and only once. At that moment neither $d(0,2)$ nor $d(3,1)$ is known, so every candidate is infinite, and the entry stays infinite.

### Euler's theorem and Hierholzer's algorithm

**Theorem.** A connected undirected graph has an Euler circuit if and only if every vertex has even degree. A connected directed graph has one if and only if every vertex has as many incoming as outgoing edges. (Vertices without any edge are ignored.)

*The condition is necessary.* Each time the circuit visits a vertex, it arrives on one edge and leaves on another. All edges are used, so they are grouped in pairs.

*The condition is sufficient.* We build the circuit, following Hierholzer (1873). First, start at any vertex and follow unused edges until there is none to continue. Where can we get stuck? Suppose we have just arrived at a vertex $x$ that is not the start. Every earlier visit to $x$ used two edges, and the arrival has used one more, so an odd number of its edges is used. Its degree is even, so at least one is left, and we can go on. We can therefore only get stuck at the start, and the walk is closed.

Second, suppose that some edges are still unused. Because the graph is connected, one of them touches a vertex $y$ of the walk. In the part of the graph that is left, all degrees are still even, since the walk used an even number of edges at every vertex. So we can start a second closed walk at $y$ and insert it into the first one at that place. Repeat this until no edge is left. For directed graphs the argument is the same, with arrivals and departures counted separately. $\square$

The version with a stack does the inserting automatically. It walks forward and puts vertices on the stack. A vertex without unused edges is taken off and written to the output. When the walk continues from a vertex further down in the stack, the second closed walk is written between the parts of the first. Each edge is put on the stack and taken off once, so the time is $O(V+E)$. If two vertices have odd degree, start at one of them.

A small case of the splicing: vertices 0 to 4, with the two triangles 0, 1, 2 and 0, 3, 4 sharing vertex 0. The degrees are 4, 2, 2, 2, 2, all even. The walk 0, 1, 2, 0 returns to its start with three edges unused. Vertex 0 is on the walk and still has unused edges, so make the second round trip 0, 3, 4, 0 there and insert it: 0, 1, 2, 0, 3, 4, 0. If a vertex had odd degree, say 3, a circuit would have to use its edges in pairs, one to arrive and one to leave, and one edge would be left over.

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

With a Fibonacci heap (Chapter 115), Dijkstra's algorithm runs in $O(E+V\log V)$. Can we do better? It depends on what must be computed.

**If the vertices must be listed in order of distance, no.** Take a star: a source in the centre with an edge of weight $x_i$ to each of $n$ other vertices. Listing them by distance means sorting the numbers $x_1,\dots,x_n$, and sorting by comparisons takes at least about $n\log n$ steps (Chapter 113). This explains the term $V\log V$. In 2024 a stronger statement was proved. The star is only one graph, and one may ask whether Dijkstra wastes time on others. Haeupler, Hladík, Rozhoň, Tarjan and Tětek (FOCS 2024, [arXiv:2311.11793](https://arxiv.org/abs/2311.11793)) showed that with a suitable heap it does not. Up to a constant factor, no algorithm is better on *any* fixed graph when the weights are chosen in the worst way for it. This property is called **universal optimality**. A suitable heap is one in which an entry that was added recently can be removed cheaply.

**If only the distances are needed, yes.** Nobody has asked for the sorted order, so its cost can perhaps be avoided. Duan, Mao, Mao, Shu and Yin (STOC 2025, [arXiv:2504.17033](https://arxiv.org/abs/2504.17033)) gave an algorithm for directed graphs with non-negative real weights that takes $O(E\log^{2/3}V)$. The algorithm uses the weights only by adding and comparing them. When $E$ is close to $V$, this is less than $V\log V$, so it is faster than sorting the vertices.

Both results are theoretical, and Dijkstra's algorithm with a simple binary heap remains the normal choice in practice and in interviews. They are useful as an answer to the question "what does the logarithm in Dijkstra's running time pay for?": it pays for the sorted order.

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

This section collects further worked problems, with one long program that implements and tests them all. Use it for more practice after the main treatment. Some topics return here in a shorter form, so that you can check whether you remember them.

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

**Euler paths.** A path using every edge exactly once exists in a connected directed graph when every node has equal in- and out-degree (a circuit) or exactly one node has one more out-edge (the start) and one has one more in-edge (the end). In an undirected graph the condition is zero or two nodes of odd degree. *Hierholzer's algorithm* walks unused edges until stuck, then backtracks, appending nodes to the output as they are finished; the reversed output is an Euler path, in $O(E)$. Reconstructing an itinerary from tickets, with the lexicographically smallest route, sorts each adjacency list and always takes the smallest unused edge. A Hamiltonian path (visiting every *node* once) is NP-hard and needs backtracking or bitmask dynamic programming (Chapters 118 and 120).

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

## Graded practice: graphs

The first exercises need only the definitions and a pencil. The later ones are at interview level. Their themes are common in published question collections, but no company is named because we have not confirmed where a given question was asked. For every problem, first say what a vertex is, what an edge is, and whether edges have a direction and a cost. This usually decides the algorithm.

### Warm-up

**Exercise 116.9.** An undirected graph has vertices 0 to 5 and edges 0–1, 1–2, 0–2 and 3–4. Give the adjacency list, the degrees, the number of components, and say whether the graph has a cycle and whether it is bipartite.

*Solution.* The list is 0: 1, 2; 1: 0, 2; 2: 1, 0; 3: 4; 4: 3; 5: empty. The degrees are 2, 2, 2, 1, 1, 0, and their sum 8 is twice the number of edges. There are three components: $\lbrace0,1,2\rbrace$, $\lbrace3,4\rbrace$ and $\lbrace5\rbrace$. The vertices 0, 1, 2 form a cycle of length 3. This length is odd, so the graph is not bipartite.

**Exercise 116.10.** The directed edges are $A\to B$, $A\to C$, $B\to D$, $C\to D$, $C\to E$, $D\to F$, $E\to F$. Neighbours are taken in alphabetical order. Give the BFS order with distances from $A$, the DFS order, and a topological order obtained from the DFS.

*Solution.* BFS gives $A$ (0), $B$ (1), $C$ (1), $D$ (2), $E$ (2), $F$ (3). DFS gives $A,B,D,F,C,E$. The vertices finish in the order $F,D,B,E,C,A$, and reversing this gives the topological order $A,C,E,B,D,F$. Check two edges: $C\to D$ and $E\to F$ both point to the right.

**Exercise 116.11.** Run Dijkstra by hand from $S$ on the edges $S\to A$ (7), $S\to B$ (2), $B\to A$ (3), $A\to C$ (1), $B\to C$ (8), $C\to D$ (2). Which heap entries become stale?

*Solution.* Pop $S$ with 0: $A$ gets 7 and $B$ gets 2. Pop $B$ with 2: $A$ improves to $2+3=5$, and $C$ gets $2+8=10$. Pop $A$ with 5: $C$ improves to $5+1=6$. Pop $C$ with 6: $D$ gets 8. Pop $A$ with 7: stale. Pop $D$ with 8. Pop $C$ with 10: stale. The final distances of $S,A,B,C,D$ are 0, 5, 2, 6, 8.

**Exercise 116.12.** Name the algorithm and its cost: (a) the fewest underground stops between two stations; (b) the cheapest sequence of flights; (c) an order for installing packages; (d) the minutes until a fire that starts in several cells has reached the whole grid; (e) the fewest walls to break to leave a maze; (f) whether currency exchanges can produce a profit in a circle.

*Solution.* (a) BFS, $O(V+E)$. (b) Dijkstra, since prices are not negative, $O((V+E)\log V)$. (c) Topological sorting, $O(V+E)$. (d) Multi-source BFS, $O(mn)$. (e) 0–1 BFS, where entering a wall costs 1 and entering a free cell costs 0, $O(mn)$. (f) Bellman–Ford on negative logarithms, $O(VE)$; Exercise 116.18 explains the logarithms.

**Exercise 116.13 (coding).** In a town of $n$ people, a list of pairs $(a,b)$ says that $a$ trusts $b$. The judge trusts nobody and is trusted by everybody else. Find the judge or return $-1$.

*Solution.* A person is a vertex and trust is a directed edge. The judge has out-degree 0 and in-degree $n-1$. Count "trusted by" minus "trusts" for each person. The largest possible value is $n-1$, and it is reached only when the person is trusted by all others and trusts nobody. Two judges are impossible, because each would have to trust the other. The time is $O(n+m)$ for $m$ distinct pairs.

```python
import random as _g116r
_g116rng = _g116r.Random(116)

def g116_judge(n, trust):
    score = [0] * n
    for a, b in trust:
        score[a] -= 1; score[b] += 1
    for person in range(n):
        if score[person] == n - 1: return person
    return -1

for _ in range(400):
    n = _g116rng.randint(1, 4)
    pairs = [(a, b) for a in range(n) for b in range(n) if a != b and _g116rng.random() < 0.6]
    judges = [j for j in range(n) if all((j, x) not in pairs for x in range(n))
              and all((x, j) in pairs for x in range(n) if x != j)]
    assert g116_judge(n, pairs) == (judges[0] if judges else -1)
```

**Exercise 116.14 (debugging).** This function should say whether a directed graph has a cycle. Find an input on which it is wrong, and repair it.

```python
# fragment
def has_cycle(adj):
    seen = set()
    def go(u):
        if u in seen: return True
        seen.add(u)
        return any(go(v) for v in adj[u])
    return any(u not in seen and go(u) for u in range(len(adj)))
```

*Solution.* Take the edges $0\to1$, $0\to2$, $2\to1$. The function visits 1 through 0, then reaches 1 again through 2 and reports a cycle, although there is none. Being visited is not enough: the vertex must be on the *current path*. Keep three states. Set the state to 1 on entry and to 2 on leaving. Return `True` only when the search meets a vertex in state 1, and skip vertices in state 2.

```python
def g116_has_cycle(adj):
    state = [0] * len(adj)                 # 0 new, 1 on the current path, 2 finished
    def go(u):
        state[u] = 1
        for v in adj[u]:
            if state[v] == 1 or (state[v] == 0 and go(v)): return True
        state[u] = 2
        return False
    return any(state[u] == 0 and go(u) for u in range(len(adj)))

for _ in range(400):
    n = _g116rng.randint(1, 6)
    E = [(a, b) for a in range(n) for b in range(n) if a != b and _g116rng.random() < 0.25]
    adj = [[b for a, b in E if a == u] for u in range(n)]
    assert g116_has_cycle(adj) == (kahn_order(n, E) is None)
```

### Interview level

**Exercise 116.15 (coding).** In a grid, 0 is empty, 1 is a fresh orange and 2 a rotten one. Each minute, fresh oranges next to a rotten one become rotten. Return the number of minutes until none is fresh, or $-1$ if this never happens.

*Solution.* All rotten oranges enter the queue at time 0. The time at which an orange rots is its distance to the nearest rotten one, walking only over oranges. The answer is the largest such time. Count the fresh oranges at the start and lower the count for each one reached; if some remain, return $-1$. If there was no fresh orange at all, the answer is 0, even when there is no rotten one either. The cost is $O(mn)$.

```python
from collections import deque

def g116_rot(grid):
    rows, cols = len(grid), len(grid[0])
    time = {(r, c): 0 for r in range(rows) for c in range(cols) if grid[r][c] == 2}
    fresh = sum(row.count(1) for row in grid)
    queue, last = deque(time), 0
    while queue:
        r, c = queue.popleft()
        for a, b in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= a < rows and 0 <= b < cols and grid[a][b] == 1 and (a, b) not in time:
                time[a, b] = last = time[r, c] + 1
                fresh -= 1; queue.append((a, b))
    return last if fresh == 0 else -1

def g116_rot_slow(grid):                   # simulate minute by minute
    g, minutes = [row[:] for row in grid], 0
    while any(1 in row for row in g):
        new = [(r, c) for r in range(len(g)) for c in range(len(g[0])) if g[r][c] == 1 and any(
            0 <= a < len(g) and 0 <= b < len(g[0]) and g[a][b] == 2
            for a, b in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)))]
        if not new: return -1
        for r, c in new: g[r][c] = 2
        minutes += 1
    return minutes

for _ in range(300):
    cols = _g116rng.randint(1, 4)
    grid = [[_g116rng.choice((0, 1, 1, 2)) for _ in range(cols)] for _ in range(_g116rng.randint(1, 4))]
    assert g116_rot(grid) == g116_rot_slow(grid)
```

**Exercise 116.16 (coding).** There are $n$ courses with prerequisites, and in one semester you may take any number of courses whose prerequisites are finished. What is the smallest number of semesters? Return $-1$ if it is impossible.

*Solution.* Run Kahn's algorithm in layers. The first layer contains all courses without prerequisites, and removing it reveals the second layer. The number of layers is also the number of vertices on a longest path. It cannot be smaller, because the courses of one path need different semesters. The layers achieve it, because a course enters layer $k$ only when one of its prerequisites is in layer $k-1$; following these back gives a path with $k$ courses. A follow-up limits the number of courses in a semester. Taking any available courses is then no longer always best, and the problem is NP-hard in general; for about 15 courses, use a bitmask of finished courses (Chapter 120).

```python
def g116_semesters(n, edges):
    adj, missing = [[] for _ in range(n)], [0] * n
    for u, v in edges: adj[u].append(v); missing[v] += 1
    layer, taken, semesters = [v for v in range(n) if not missing[v]], 0, 0
    while layer:
        semesters += 1; taken += len(layer); following = []
        for u in layer:
            for v in adj[u]:
                missing[v] -= 1
                if not missing[v]: following.append(v)
        layer = following
    return semesters if taken == n else -1

for _ in range(300):
    n = _g116rng.randint(1, 6); label = _g116rng.sample(range(n), n)
    E = [(label[a], label[b]) for a in range(n) for b in range(a + 1, n) if _g116rng.random() < 0.35]
    longest = lambda v: 1 + max((longest(b) for a, b in E if a == v), default=0)
    assert g116_semesters(n, E) == max(map(longest, range(n)))
assert g116_semesters(2, [(0, 1), (1, 0)]) == -1
```

**Exercise 116.17 (coding).** A road network has positive travel times. How many different shortest routes lead from vertex 0 to vertex $n-1$?

*Solution.* Combine Dijkstra with a count per vertex. When a strictly better distance to $v$ is found through $u$, forget the old routes: the count of $v$ becomes the count of $u$. When the same distance is found again, add the count of $u$. A vertex passes on its count only when it is popped with its final distance. At that moment the count is complete, because every predecessor on a shortest route has a strictly smaller distance and has been popped before. The word *strictly* uses positive weights. With an edge of weight 0 between two vertices at the same distance, this order is not guaranteed. The count can grow exponentially, which is why such questions often ask for the result modulo $10^9+7$.

```python
import heapq

def g116_count_routes(n, roads):
    adj = [[] for _ in range(n)]
    for u, v, w in roads: adj[u].append((v, w)); adj[v].append((u, w))
    dist, ways, heap = [float("inf")] * n, [0] * n, [(0, 0)]
    dist[0], ways[0] = 0, 1
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]: continue
        for v, w in adj[u]:
            if d + w < dist[v]:
                dist[v], ways[v] = d + w, ways[u]
                heapq.heappush(heap, (d + w, v))
            elif d + w == dist[v]:
                ways[v] += ways[u]
    return ways[n - 1]

for _ in range(300):
    n = _g116rng.randint(1, 6)
    roads = [(a, b, _g116rng.randint(1, 3)) for a in range(n) for b in range(a + 1, n) if _g116rng.random() < 0.6]
    lengths = []
    def walk(u, seen, total):
        if u == n - 1: lengths.append(total); return
        for a, b, w in roads:
            for x, y in ((a, b), (b, a)):
                if x == u and y not in seen: walk(y, seen | {y}, total + w)
    walk(0, {0}, 0)
    assert g116_count_routes(n, roads) == (lengths.count(min(lengths)) if lengths else 0)
```

**Exercise 116.18 (coding).** A table gives exchange rates: one unit of currency $i$ buys $r_{ij}$ units of currency $j$. Decide whether some circle of exchanges ends with more money than it started with.

*Solution.* Following a circle multiplies the rates, and there is a profit when the product is larger than 1. Shortest-path algorithms add, so take logarithms, which turn products into sums. For a circle of three exchanges,

```math
r_{12}\thinspace r_{23}\thinspace r_{31}>1
\iff \log r_{12}+\log r_{23}+\log r_{31}>0
\iff (-\log r_{12})+(-\log r_{23})+(-\log r_{31})<0 .
```

The first step holds because the logarithm is increasing and $\log1=0$. The second multiplies by $-1$, which reverses the inequality. So a profitable circle is a **negative cycle** for the weights $-\log r_{ij}$. For example, rates 0.9, 1.2 and 0.95 have the product 1.026, a profit of 2.6%.

Run Bellman–Ford with *all* distances starting at 0. This is the same as adding a source with an edge of weight 0 to every currency, so that no cycle can be missed because it is unreachable. There is a negative cycle exactly when an improvement is still possible after $n$ rounds. Rounding errors can make a product of exactly 1 look slightly larger, so require an improvement of more than a small tolerance. The time is $O(n^3)$, since there are about $n^2$ exchanges. In practice, fees must be included in the rates.

```python
import math

def g116_arbitrage(rate, tol=1e-9):
    n = len(rate); dist = [0.0] * n
    for _ in range(n + 1):
        changed = False
        for i in range(n):
            for j in range(n):
                if dist[i] - math.log(rate[i][j]) < dist[j] - tol:
                    dist[j] = dist[i] - math.log(rate[i][j]); changed = True
        if not changed: return False
    return True

from itertools import permutations as _g116perm
_g116seen = set()
for _ in range(300):
    n = _g116rng.randint(2, 4); value = [_g116rng.uniform(0.5, 2) for _ in range(n)]
    rate = [[1.0 if i == j else value[i] / value[j] * _g116rng.uniform(0.9, 1.01) for j in range(n)] for i in range(n)]
    best = max(math.prod(rate[c[k]][c[(k + 1) % len(c)]] for k in range(len(c)))
               for size in range(2, n + 1) for c in _g116perm(range(n), size))
    if abs(best - 1) > 1e-6:
        assert g116_arbitrage(rate) == (best > 1); _g116seen.add(best > 1)
assert _g116seen == {True, False}
consistent = [[1, 2, 6], [1 / 2, 1, 3], [1 / 6, 1 / 3, 1]]
assert not g116_arbitrage(consistent)
```

**Exercise 116.19 (coding).** A grid has a start `@`, walls `#`, free cells `.`, keys such as `a`, and doors such as `A`, which can be entered only with the matching key. What is the smallest number of moves that collects all keys?

*Solution.* The cell alone does not describe the situation, because a door may be open or closed depending on the keys held. A state is (row, column, set of keys). Store the set as a number in which bit $i$ is 1 when key $i$ is held. Every move costs 1, so BFS over states is right, and the first state with all bits set gives the answer. With $k$ keys there are at most $mn2^k$ states. Returning to a cell with *more* keys is a new state and must be allowed. This is what makes it possible to walk into a side corridor for a key and come back.

```python
def g116_all_keys(grid):
    rows, cols = len(grid), len(grid[0])
    cells = {(r, c): grid[r][c] for r in range(rows) for c in range(cols)}
    start = next(p for p, ch in cells.items() if ch == '@')
    full = sum(1 << (ord(ch) - 97) for ch in cells.values() if ch.islower())
    queue, seen = deque([(start, 0, 0)]), {(start, 0)}
    while queue:
        (r, c), keys, moves = queue.popleft()
        if keys == full: return moves
        for p in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            ch = cells.get(p, '#')
            if ch == '#' or (ch.isupper() and not keys >> (ord(ch) - 65) & 1): continue
            held = keys | 1 << (ord(ch) - 97) if ch.islower() else keys
            if (p, held) not in seen:
                seen.add((p, held)); queue.append((p, held, moves + 1))
    return -1

def g116_keys_slow(grid):                  # try every order of picking up the keys
    where = {ch: (r, c) for r, row in enumerate(grid) for c, ch in enumerate(row)}
    names, best = [ch for ch in where if ch.islower()], float("inf")
    def distance(a, b, held):
        dist, queue = {a: 0}, deque([a])
        while queue:
            r, c = queue.popleft()
            for x, y in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= x < len(grid) and 0 <= y < len(grid[0]) and (x, y) not in dist:
                    ch = grid[x][y]
                    if ch != '#' and (not ch.isupper() or ch.lower() in held):
                        dist[x, y] = dist[r, c] + 1; queue.append((x, y))
        return dist.get(b, float("inf"))
    for order in _g116perm(names):
        total, at, held = 0, where['@'], set()
        for ch in order: total += distance(at, where[ch], held); at = where[ch]; held.add(ch)
        best = min(best, total)
    return best if best < float("inf") else -1

for _ in range(300):
    rows, cols = _g116rng.randint(2, 4), _g116rng.randint(3, 4)
    flat = list('@abAB') + [_g116rng.choice('..#') for _ in range(rows * cols - 5)]
    _g116rng.shuffle(flat)
    grid = [''.join(flat[r * cols:(r + 1) * cols]) for r in range(rows)]
    assert g116_all_keys(grid) == g116_keys_slow(grid)
```

**Exercise 116.20 (coding).** Every cell of a grid holds an arrow, `R`, `L`, `D` or `U`. Following an arrow is free, and leaving a cell in another direction costs 1, because the arrow must be changed. Find the smallest cost of a route from the top-left to the bottom-right corner.

*Solution.* Each cell has an edge to each neighbour, of weight 0 in the direction of its arrow and 1 otherwise. This is the 0–1 BFS of the chapter. A cell is final when it is taken out of the deque for the first time, and later copies are skipped. A best route visits a cell at most once, so changing "the arrow of a cell" and paying for "leaving a cell" are the same thing. The cost is $O(mn)$, against $O(mn\log(mn))$ for Dijkstra.

```python
def g116_arrows(grid):
    rows, cols = len(grid), len(grid[0])
    step = {'R': (0, 1), 'L': (0, -1), 'D': (1, 0), 'U': (-1, 0)}
    dist, done, dq = {(0, 0): 0}, set(), deque([(0, 0)])
    while dq:
        r, c = cell = dq.popleft()
        if cell in done: continue
        done.add(cell)
        for arrow, (dr, dc) in step.items():
            v, w = (r + dr, c + dc), int(arrow != grid[r][c])
            if 0 <= v[0] < rows and 0 <= v[1] < cols and dist[cell] + w < dist.get(v, float("inf")):
                dist[v] = dist[cell] + w
                dq.append(v) if w else dq.appendleft(v)
    return dist[rows - 1, cols - 1]

for _ in range(200):
    rows, cols = _g116rng.randint(1, 4), _g116rng.randint(1, 4)
    grid = [''.join(_g116rng.choice('RLDU') for _ in range(cols)) for _ in range(rows)]
    d = [[0 if r == c == 0 else 99 for c in range(cols)] for r in range(rows)]
    for _ in range(rows * cols):           # Bellman-Ford as an independent check
        for r in range(rows):
            for c in range(cols):
                for a, (x, y) in dict(R=(r, c + 1), L=(r, c - 1), D=(r + 1, c), U=(r - 1, c)).items():
                    if 0 <= x < rows and 0 <= y < cols: d[x][y] = min(d[x][y], d[r][c] + (a != grid[r][c]))
    assert g116_arrows(grid) == d[-1][-1]
```

**Exercise 116.21 (coding).** The $n$ cities are joined by $n-1$ one-way roads that would form a tree if the directions were ignored. What is the smallest number of roads to reverse so that every city can reach city 0?

*Solution.* In a tree there is exactly one route between a city and city 0, so every road on it must point towards 0. Each road therefore has one correct direction, and the answer is the number of roads that point the wrong way. Walk from city 0 over all roads in both directions. A road used along its own direction leads *away* from 0 and must be reversed, so it costs 1. A road used against its direction costs 0. The time is $O(n)$.

```python
def g116_reorder(n, roads):
    adj = [[] for _ in range(n)]
    for u, v in roads: adj[u].append((v, 1)); adj[v].append((u, 0))
    total, stack, seen = 0, [0], {0}
    while stack:
        for v, cost in adj[stack.pop()]:
            if v not in seen: seen.add(v); total += cost; stack.append(v)
    return total

for _ in range(150):
    n = _g116rng.randint(1, 6)
    roads = [(v, _g116rng.randrange(v)) for v in range(1, n)]
    roads = [e if _g116rng.random() < 0.5 else e[::-1] for e in roads]
    best = n
    for mask in range(1 << (n - 1)):
        flipped = [(v, u) if mask >> i & 1 else (u, v) for i, (u, v) in enumerate(roads)]
        reach = {0}
        for _ in range(n): reach |= {u for u, v in flipped if v in reach}
        if len(reach) == n: best = min(best, bin(mask).count('1'))
    assert g116_reorder(n, roads) == best
```

**Exercise 116.22 (coding).** You may choose any vertex of an undirected tree as its root. Which choices give the smallest height?

*Solution.* Trying every root with BFS costs $O(n^2)$. Instead, remove all leaves at once, then all new leaves, and so on, until one or two vertices remain. Why does this work? The vertex farthest from any vertex $v$ is always a leaf, since from a non-leaf one could walk one step farther. When at least three vertices are left, removing all leaves therefore shortens the greatest distance from every remaining vertex by exactly 1. So the comparison between remaining vertices does not change, and the best ones stay. A removed leaf is never best, because its only neighbour is closer to all other vertices. At the end, one vertex is the only best root, or two neighbours are equally good. The idea is Kahn's algorithm with degree 1 in place of in-degree 0, and the cost is $O(n)$.

```python
def g116_centres(n, edges):
    if n == 1: return [0]
    adj = [set() for _ in range(n)]
    for u, v in edges: adj[u].add(v); adj[v].add(u)
    leaves, left = [v for v in range(n) if len(adj[v]) == 1], n
    while left > 2:
        left -= len(leaves); following = []
        for leaf in leaves:
            u = adj[leaf].pop(); adj[u].remove(leaf)
            if len(adj[u]) == 1: following.append(u)
        leaves = following
    return sorted(leaves)

for _ in range(300):
    n = _g116rng.randint(1, 9)
    E = [(v, _g116rng.randrange(v)) for v in range(1, n)]
    both = [[b for a, b in E if a == u] + [a for a, b in E if b == u] for u in range(n)]
    def height(root):
        level, seen, h = [root], {root}, -1
        while level:
            h += 1; level = [v for u in level for v in both[u] if v not in seen and not seen.add(v)]
        return h
    H = [height(v) for v in range(n)]
    assert g116_centres(n, E) == [v for v in range(n) if H[v] == min(H)]
```

**Exercise 116.23 (coding, hard).** Run Dijkstra from the source and from the target at the same time. When may the search stop? Show that stopping at the first vertex finished by both sides can be wrong.

*Solution.* Take the undirected edges $`s\leftrightarrow x`$ (5), $`x\leftrightarrow t`$ (5), $`s\leftrightarrow a`$ (3), $`a\leftrightarrow b`$ (3) and $`b\leftrightarrow t`$ (3). The forward search finishes $s$ and $a$, then $x$ at distance 5, before $b$ at 6. The backward search likewise finishes $t$, $b$, then $x$ at 5. So $x$ is the first vertex finished by both, and it gives the route length 10. The best route is $s,a,b,t$ with length 9.

Keep the best complete route seen so far, $\mu$. Update it whenever an edge is examined whose other end already has a distance from the opposite side: here the edge between $a$ and $b$ gives $3+3+3=9$. Let $d_f$ and $d_b$ be the smallest keys in the two heaps. Stop when $d_f+d_b\ge\mu$. The reason is this. Suppose that a route is shorter than $\mu$, so its length is less than $d_f+d_b$. Every vertex at distance less than $d_f$ from $s$ has been finished by the forward side, and the same holds for the backward side. Walk along the route and take the last vertex $u$ with distance from $s$ less than $d_f$. The next vertex is at distance at least $d_f$ from $s$, so less than $d_b$ remains from there to $t$, and the backward side has finished it. Both ends of this edge have been finished, so the edge has already been used to update $\mu$, and $\mu$ is not larger than the route. This contradicts the assumption. If the route has no next vertex, then the forward side has already finished $t$ itself, and again $\mu$ is not larger. In the example, both smallest keys are 5 after $a$ and $b$ are finished, and $5+5\ge9$, so the search stops without expanding $x$.

```python
def g116_two_sided(adj, s, t):             # undirected, positive weights
    if s == t: return 0
    dist, done = [{s: 0}, {t: 0}], [set(), set()]
    heaps, best = [[(0, s)], [(0, t)]], float("inf")
    while heaps[0] and heaps[1] and heaps[0][0][0] + heaps[1][0][0] < best:
        side = 0 if heaps[0][0][0] <= heaps[1][0][0] else 1
        d, u = heapq.heappop(heaps[side])
        if u in done[side]: continue
        done[side].add(u)
        for v, w in adj[u]:
            if v in dist[1 - side]: best = min(best, d + w + dist[1 - side][v])
            if d + w < dist[side].get(v, float("inf")):
                dist[side][v] = d + w; heapq.heappush(heaps[side], (d + w, v))
    return best

g116_trap = {'s': [('x', 5), ('a', 3)], 'x': [('s', 5), ('t', 5)], 'a': [('s', 3), ('b', 3)],
             'b': [('a', 3), ('t', 3)], 't': [('x', 5), ('b', 3)]}
assert g116_two_sided(g116_trap, 's', 't') == 9
for _ in range(500):
    n = _g116rng.randint(1, 8); adj = [[] for _ in range(n)]
    for a in range(n):
        for b in range(a + 1, n):
            if _g116rng.random() < 0.4:
                w = _g116rng.randint(1, 9); adj[a].append((b, w)); adj[b].append((a, w))
    assert g116_two_sided(adj, 0, n - 1) == dijkstra_heap(adj, 0).get(n - 1, float("inf"))
```

**Exercise 116.24.** "Our map has 20 million junctions. Dijkstra answers a route request in several seconds. How would you make it fast?"

*Solution.* First measure how many vertices are expanded, and stop as soon as the target is popped. Dijkstra grows a disc around the start. On a road map, two discs of half the radius have about half the area of one full disc, so the two-sided search of the previous exercise saves about a factor of 2. That is useful but not enough.

A* with straight-line distance divided by the highest speed limit is admissible, but weak when most roads are slower. A better estimate uses **landmarks**. Choose a few junctions $L$ and store the distance from each of them to every junction in advance. For an undirected map, the triangle inequality $d(L,t)\le d(L,v)+d(v,t)$ can be rearranged to $d(v,t)\ge d(L,t)-d(L,v)$. The right side needs only two table lookups and never overestimates. Take the largest value over the landmarks. For example, if $d(L,t)=50$ and $d(L,v)=20$, then at least 30 remains from $v$.

For answers in well under a millisecond, production systems do more work in advance. In **contraction hierarchies**, junctions are ordered by importance and removed one at a time. When removing a junction would destroy a shortest route between two of its neighbours, a shortcut edge with the same length is added. A query then searches only upwards in importance from both ends and expands typically hundreds of junctions, not millions. The price is preprocessing, which must be repeated or repaired when travel times change. So say how live traffic is handled: customize the weights at regular intervals on a fixed structure, or use the slower method in areas that have just changed. A cache helps for popular pairs, but not for the many pairs that occur once.

The next block recomputes the small examples of this chapter, so that a wrong digit in the text would stop it.

```python
def g116_check_examples():
    inf = float("inf")
    six = [[1, 2], [0, 3], [0, 3], [1, 2, 4], [3], []]
    assert [len(a) for a in six] == [2, 2, 2, 3, 1, 0]
    queue, dist, rows = deque([0]), {0: 0}, []
    while queue:
        u = queue.popleft(); new = [v for v in six[u] if v not in dist]
        for v in new: dist[v] = dist[u] + 1; queue.append(v)
        rows.append((u, new, list(queue)))
    assert rows == [(0, [1, 2], [1, 2]), (1, [3], [2, 3]), (2, [], [3]), (3, [4], [4]), (4, [], [])]
    assert dist == {0: 0, 1: 1, 2: 1, 3: 2, 4: 3}
    D = [[1, 2], [3], [3], [4], [], []]; clock, t = [0], {}
    def go(u):
        clock[0] += 1; t[u] = [clock[0]]
        for v in D[u]:
            if v not in t: go(v)
        clock[0] += 1; t[u].append(clock[0])
    for u in range(6):
        if u not in t: go(u)
    assert [t[u] for u in range(6)] == [[1, 10], [2, 7], [8, 9], [3, 6], [4, 5], [11, 12]]
    assert sorted(range(6), key=lambda u: -t[u][1]) == [5, 0, 2, 1, 3, 4]
    days, end = [3, 2, 4, 1, 2], []
    for v in range(5): end.append(days[v] + max((end[u] for u in range(v) if v in D[u]), default=0))
    assert end == [3, 5, 7, 8, 10]
    roads = {"s": [("a", 4), ("b", 1)], "a": [("c", 1)], "b": [("a", 2), ("c", 5)], "c": []}
    heap, best, log = [(0, 's')], {'s': 0}, []
    while heap:
        d, u = heapq.heappop(heap)
        if d == best[u]:
            for v, w in roads[u]:
                if d + w < best.get(v, inf): best[v] = d + w; heapq.heappush(heap, (d + w, v))
        log.append(((d, u), sorted(heap)))
    assert log == [((0, 's'), [(1, 'b'), (4, 'a')]), ((1, 'b'), [(3, 'a'), (4, 'a'), (6, 'c')]),
                   ((3, 'a'), [(4, 'a'), (4, 'c'), (6, 'c')]), ((4, 'a'), [(4, 'c'), (6, 'c')]),
                   ((4, 'c'), [(6, 'c')]), ((6, 'c'), [])]
    d, table = dict(s=0, a=inf, b=inf, t=inf), []
    for _ in range(3):
        for u, v, w in (('a', 't', 4), ('b', 'a', -2), ('s', 'a', 2), ('s', 'b', 3)): d[v] = min(d[v], d[u] + w)
        table.append([d[x] for x in 'sabt'])
    assert table == [[0, 2, 3, inf], [0, 1, 3, 6], [0, 1, 3, 5]]
    def fw(n, E, inner=False):
        d = [[0 if i == j else E.get((i, j), inf) for j in range(n)] for i in range(n)]
        for x in range(n):
            for y in range(n):
                for z in range(n):
                    i, j, k = (x, y, z) if inner else (y, z, x)
                    d[i][j] = min(d[i][j], d[i][k] + d[k][j])
        return d
    assert fw(3, {(0, 1): 3, (1, 2): 2, (0, 2): 10, (2, 0): 1}) == [[0, 3, 5], [3, 0, 2], [1, 4, 0]]
    chain = {(0, 3): 1, (3, 2): 1, (2, 1): 1}
    assert fw(4, chain)[0][1] == 3 and fw(4, chain, inner=True)[0][1] == inf
    def astar(reopen):
        G = {'s': [('a', 1), ('b', 3)], 'a': [('b', 1)], 'b': [('g', 3)], 'g': []}
        h, g, heap, closed = {'s': 0, 'a': 4, 'b': 0, 'g': 0}, {'s': 0}, [(0, 's', 0)], set()
        while heap:
            f, u, c = heapq.heappop(heap)
            if c > g[u] or (u in closed and not reopen): continue
            if u == 'g': return c
            closed.add(u)
            for v, w in G[u]:
                if c + w < g.get(v, inf): g[v] = c + w; heapq.heappush(heap, (c + w + h[v], v, c + w))
    assert (astar(True), astar(False)) == (5, 6)
    words, before = ["wrt", "wrf", "er", "ett", "rftt"], []
    for a, b in zip(words, words[1:]): before.append(next((x, y) for x, y in zip(a, b) if x != y))
    assert before == [('t', 'f'), ('w', 'e'), ('r', 't'), ('e', 'r')]
    assert words == sorted(words, key=lambda w: ["wertf".index(c) for c in w])
    G = {'S': [('A', 7), ('B', 2)], 'B': [('A', 3), ('C', 8)], 'A': [('C', 1)], 'C': [('D', 2)], 'D': []}
    assert dijkstra_heap(G, 'S') == {'S': 0, 'A': 5, 'B': 2, 'C': 6, 'D': 8}
    X = dict(A='BC', B='D', C='DE', D='F', E='F', F='')
    order, done = [], []
    def visit(u):
        order.append(u)
        for v in X[u]:
            if v not in order: visit(v)
        done.append(u)
    visit('A')
    assert order == list('ABDFCE') and done == list('FDBECA')
    assert abs(0.9 * 1.2 * 0.95 - 1.026) < 1e-12 and abs(0.9 * 0.9 - 0.81) < 1e-12
    assert min(3 + 3 + 1.5, 10 / 2) == 5 and 3 + 3 + 3 < 10
    corridor, seen_s, layer, steps = 'a.@.A', {(2, 0)}, [(2, 0)], 0
    while not any(p == 4 for p, _ in layer):
        nxt = []
        for p, key in layer:
            for q in (p - 1, p + 1):
                if 0 <= q < 5 and (corridor[q] != 'A' or key):
                    s2 = (q, 1 if corridor[q] == 'a' else key)
                    if s2 not in seen_s: seen_s.add(s2); nxt.append(s2)
        layer = nxt; steps += 1
    assert steps == 6 and 2 * 10 ** 3 == 2000
    tri = [(0, 1), (1, 2), (2, 0), (2, 3)]; way = [2, 0, 1, 2, 3]
    assert sorted(tuple(sorted(p)) for p in zip(way, way[1:])) == sorted(tuple(sorted(p)) for p in tri)
    def climb(h): 
        got = [0]
        while got[-1] + 1 < len(h) and h[got[-1] + 1] >= h[got[-1]]: got.append(got[-1] + 1)
        return set(got)
    hs = [1, 2, 4, 3, 2]
    assert climb(hs) & {4 - i for i in climb(hs[::-1])} == {2}
    from itertools import permutations as _pm
    orders = lambda E: [p for p in _pm(range(3)) if all(p.index(a) < p.index(b) for a, b in E)]
    assert orders([(0, 1), (1, 2), (0, 2)]) == [(0, 1, 2)] and orders([(0, 1), (0, 2)]) == [(0, 1, 2), (0, 2, 1)]
    assert round(161 / 137, 2) == 1.18
    return 'small examples confirmed'

print(g116_check_examples())
```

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
