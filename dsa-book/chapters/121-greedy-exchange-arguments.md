# Greedy algorithms and exchange arguments

A greedy algorithm commits to a choice while a problem is still partly unsolved. For example, it might book the meeting that ends first, then consider what still fits. Before trusting the rule, look for a reason why that first choice leaves enough room for an optimal answer.

The examples here show two ways to build that reason. One changes an optimal solution to include the greedy choice without making it worse. The other shows that every competing solution must obey a bound and that the greedy choices reach it.

## Two ways to prove a greedy algorithm

**Exchange argument.** Take any optimal solution $O$ and the greedy solution $G$. If they differ, find the first point where they differ and show that $O$ can be modified, by exchanging part of it for the greedy choice, into another solution $O'$ that is still feasible and no worse, and agrees with $G$ for longer. By induction, some optimal solution agrees with $G$ entirely, so $G$ is optimal. The key step is the exchange, and the proof must check both feasibility and cost of $O'$.

**Greedy stays ahead.** Define a measure of progress after $k$ steps and show by induction that the greedy solution's measure is at least as good as any other solution's after the same number of steps. Then show that this implies the greedy solution's final value is optimal. For interval scheduling: after choosing $k$ intervals, the greedy's $k$-th interval ends no later than the $k$-th interval of any other compatible set; hence the greedy can always continue when another solution can, and selects at least as many intervals.

**Counterexamples first.** Before proving a greedy rule, try to break it with two or three items chosen adversarially: make the locally attractive choice block two better ones, or make an item that looks bad be essential. The random-testing harness (Chapter 105) automates this against a brute force; using it in preparation builds intuition for which rules fail.

## Interval scheduling

**Maximum number of non-overlapping intervals (activity selection).** Use positive-length half-open intervals, so jobs that meet at a boundary are compatible. Sort by end time; select an interval if it starts at or after the end of the last selected one. *Proof (exchange).* Let $g_1$ be the interval that ends first. In any optimal solution, replace its first interval $o_1$ by $g_1$: $g_1$ ends no later than $o_1$, so it does not overlap $o_2$ (which starts at or after $o_1$ ends); the size is unchanged. Repeating on the intervals that start after $g_1$ ends gives the result.

Three plausible rules fail, each with a two- or three-interval counterexample: **earliest start** (one long interval starting first blocks many short ones: $[0,10]$, $[1,2]$, $[3,4]$); **shortest interval** (a short interval overlapping two long compatible ones: $[0,5]$, $[6,10]$, $[4,7]$); **fewest conflicts** (fails on a more elaborate instance with a central interval having few conflicts but blocking an optimal chain). The laboratory finds counterexamples for each automatically.

**Interval partitioning** (minimum number of rooms to schedule all intervals) is solved by sorting by start time and assigning each interval to any free room, opening a new room when none is free (Chapters 113 and 115). The number of rooms equals the **depth**, the maximum number of intervals overlapping at a point, which is clearly a lower bound; the greedy never opens a room unless all existing rooms are busy at that start time, which proves it matches the bound.

**Minimum arrows to burst balloons** and **minimum number of points to stab all intervals** use activity selection: shoot at the end of the earliest-ending interval; all intervals overlapping it that start before its end are burst. The number of arrows equals the maximum number of pairwise disjoint intervals.

**Weighted interval scheduling** (maximize total weight rather than count) is **not** greedy: a heavy interval may overlap several light ones whose sum is larger, or vice versa. It is a DP: sort by end, `dp[i] = max(dp[i-1], w_i + dp[p(i)])` with $p(i)$ the last interval ending before interval $i$ starts, found by binary search; $O(n\log n)$.

### Practice when two jobs touch

Three jobs occupy $[1,3)$, $[3,5)$ and $[2,4)$, where the endpoint on the right is excluded. Select the first job because it finishes at 3. The second job starts at 3 and is compatible with it. The middle job overlaps both. If the job intervals include both endpoints, the first two share time 3 and cannot be selected together. Under that contract the largest compatible set has one job. In the half-open case accept a job whose start is at least the previous finish. In the closed case it must be strictly later. Weighted jobs give a separate problem. If the middle job is worth 10 and the outer jobs are worth 4 each, the two-job schedule has greater cardinality while the middle job alone has greater value.

## Scheduling

**Minimizing maximum lateness.** Job $i$ has processing time $t_i$, deadline $d_i$ and completion time $C_i$. Its lateness is $C_i-d_i$, which can be negative. Tardiness is $\max(0,C_i-d_i)$. If all jobs are available at time zero and must run without interruption on one machine, sorting by increasing deadline minimizes maximum lateness and therefore also minimizes maximum tardiness.

To prove it, take an adjacent pair with the later-deadline job first. Swap the pair. The earlier-deadline job now finishes sooner, so its lateness cannot increase. The later-deadline job finishes when the earlier one used to finish. Its lateness at that time is no greater than the earlier job's old lateness, because its deadline is later. Other completion times are unchanged. Repeating the swap removes every inverted pair without increasing maximum lateness. This argument uses the fact that both jobs are available at the start of the pair. With release times, the swap could be infeasible.

**Minimizing total (or average) completion time** on one machine: **shortest processing time first**. Swapping an adjacent pair where the longer job comes first reduces the sum of completion times by the difference of their lengths. With weights, **Smith's rule** orders by $t_i/w_i$ ascending (equivalently $w_i/t_i$ descending); the same adjacent-swap argument shows any other order can be improved. These rules justify the "single-threaded CPU" simulation of Chapter 115.

**Deadline scheduling with a heap (course schedule III).** Courses with durations and last days; maximize the number taken, one at a time. Sort by deadline; take each course, pushing its duration onto a max-heap and adding it to the elapsed time; if the elapsed time exceeds the current deadline, remove the longest course taken so far. Exchange argument: among any set of courses that can all be completed, replacing a longer course by a shorter one keeps feasibility; so when over the deadline, dropping the longest is never worse. $O(n\log n)$.

## Fractional knapsack

Items can be taken fractionally; maximize value within capacity $W$. Sort by value per unit weight $v_i/w_i$ descending; take items fully until the next does not fit, then take the fraction that fills the capacity. *Exchange proof.* If an optimal solution takes less of a high-ratio item and more of a lower-ratio item, moving weight from the lower-ratio item to the higher one increases (or keeps) the value. The same rule fails for the **0/1 knapsack**: capacity 50, items (weight 10, value 60), (20, 100), (30, 120). By ratio, greedy takes the first two (value 160) and cannot fit the third; the optimum takes the second and third (value 220). The fractional relaxation's value is, however, an upper bound for the 0/1 problem, which is how it is used in branch and bound (Chapter 118).

## Jumps, stations, and candies

**Jump game** (can you reach the last index, where `nums[i]` is the maximum jump from $i$?): track the farthest reachable index while scanning; if the current index exceeds it, you are stuck. *Proof*: every index up to `farthest` is reachable (reachability is contiguous: if you can reach $j$, you can reach every index before $j$ by a shorter jump from the same position or earlier), so the scan computes exactly the reachable set.

**Jump game II** (minimum number of jumps): a BFS by layers in disguise. All indices reachable with $k$ jumps form a contiguous range; the next range ends at the farthest index reachable from the current one. Scan, tracking the end of the current layer and the farthest reach; when the scan passes the current layer's end, increment the jump count and move the layer end to the farthest reach. $O(n)$. The BFS view proves optimality.

**Gas station** (a circular route with gas $g_i$ and cost $c_i$ to the next station; find a start from which the car can complete the circuit): if $\sum g_i< \sum c_i$, impossible. Otherwise scan with a running tank; whenever the tank becomes negative at station $i$, no station from the current start up to $i$ can be a valid start (each would arrive at $i$ with no more gas than the current start did, since the current start reached every intermediate station with a non-negative tank), so restart from $i+1$. The final start is valid because the total surplus is non-negative and the deficit before the start is compensated by the surplus after it. $O(n)$.

**Candy** (children in a row with ratings; each gets at least one candy, and a child with a higher rating than a neighbour gets more than that neighbour; minimize the total): two passes. Left to right, give each child one more than the left neighbour if rated higher, else one; right to left, raise each child to one more than the right neighbour if rated higher. The result satisfies both constraints, and each value is the length of the longest strictly decreasing run ending at or starting from the child, which is a lower bound; hence it is optimal.

## Pairing and ordering with sorting

**Assign cookies** (maximize the number of children satisfied, child $i$ needs a cookie of size at least $g_i$): sort both; give each child, in increasing order of greed, the smallest cookie that satisfies them (two pointers). Exchange: giving a larger cookie than necessary to a child can only hurt later children.

**Boats to save people** (each boat carries at most two people with total weight at most the limit; minimize boats): sort; pair the heaviest remaining person with the lightest if they fit, otherwise the heaviest goes alone. Exchange argument: the heaviest person must share a boat with someone light enough, and the lightest person is the best candidate, since any partner that fits with the heaviest also fits with anyone else.

**Partition labels** (split a string into as many pieces as possible so that each letter appears in at most one piece): record each letter's last occurrence; scan, extending the current piece's end to the last occurrence of each letter seen; cut when the scan reaches the end. Each cut is forced, and cutting as soon as allowed maximizes the number of pieces.

**Queue reconstruction by height** (people described by height $h$ and the number $k$ of people in front with height at least $h$): sort by height descending and $k$ ascending, then insert each person at index $k$. Taller people are placed first, so when a person is inserted, everyone already in the queue is at least as tall, and inserting at position $k$ puts exactly $k$ of them in front; later (shorter) insertions do not change that count. $O(n^2)$ with list insertion, $O(n\log n)$ with an order-statistic structure.

**Largest number from concatenation** (Chapter 113) and **remove $k$ digits** (Chapter 112) are greedy with custom orders and monotonic stacks.

### Find the earliest place a string can be split

Split a string into as many contiguous pieces as possible while keeping every occurrence of each character in a single piece. For $s=\mathrm{abacbdde}$, the first piece must include both copies of a, so it reaches at least index 2, using zero-based indices. Before that point we encounter b at index 1. Its last occurrence is at index 4, so extend the required end to 4. The c at index 3 already has its last occurrence inside this region. After scanning index 4, all characters started so far end by index 4, so close the first piece there.

Start again at index 5. The two d characters require you to reach index 6. The e at index 7 can form the final one-character piece. The lengths are 5, 2 and 1. The proof follows the boundary calculation. Every time you see a character, any valid piece containing that position must extend through its last occurrence. Once the scan catches the required end, the prefix through that end is a valid piece. Splitting there leaves the maximum freedom for the rest: any optimal partition with a longer first piece can split that piece at this same boundary without dividing the occurrences of a character.

```python
def partition_lengths(text):
    last = {char: i for i, char in enumerate(text)}
    lengths = []
    start = end = 0
    for i, char in enumerate(text):
        end = max(end, last[char])
        if i == end:
            lengths.append(end - start + 1)
            start = i + 1
    return lengths

assert partition_lengths("abacbdde") == [5, 2, 1]
assert partition_lengths("aaaa") == [4]
assert partition_lengths("") == []
```

The two scans take expected linear time with dictionary lookups. The dictionary stores one entry per distinct character.

## Greedy with a heap

When the set of available options changes as choices are made, a heap provides the current best option.

**IPO / maximize capital.** Projects have a capital requirement and a profit; starting with capital $w$, choose at most $k$ projects (one at a time, capital increases by profit) to maximize final capital. Sort projects by requirement; at each step push all newly affordable projects onto a max-heap by profit and take the most profitable. Exchange: at any step, taking a less profitable affordable project instead never helps, since capital only grows and more projects become affordable with more capital.

**Minimum number of refuelling stops.** A car with initial fuel passes stations along a road; minimize stops to reach the target. Drive as far as possible; each station passed is pushed onto a max-heap of fuel amounts; when the fuel runs out before the next station or target, retroactively "stop" at the passed station with the most fuel (pop the heap). If the heap is empty, the target is unreachable. Exchange: among passed stations, refuelling at the largest one extends reach the most.

**Huffman coding, task scheduling and reorganizing strings** (Chapter 115) are further heap-driven greedy algorithms; **Dijkstra's and Prim's algorithms** (Chapters 116 and 117) are greedy algorithms whose proofs are exchange-style arguments on paths and cuts.

## When greedy is guaranteed: matroids

A **matroid** is a finite set $E$ with a family of "independent" subsets that contains the empty set, is closed under taking subsets, and satisfies the **exchange property**: if $A$ and $B$ are independent with $|A|<|B|$, some element of $B\setminus A$ can be added to $A$ keeping it independent. Examples: linearly independent sets of vectors; forests in a graph (the **graphic matroid**); sets of at most $k$ elements; sets of tasks that can all meet their deadlines (scheduling unit tasks with deadlines and penalties).

**Theorem (Rado–Edmonds).** For every non-negative weight function, the greedy algorithm that scans elements in decreasing weight and adds each element that keeps the set independent finds a maximum-weight independent set, if and only if the independence system is a matroid. Kruskal's algorithm is this theorem for the graphic matroid (with weights negated for a minimum spanning tree). The theorem explains why greedy works for spanning trees and unit-task scheduling, and why it fails for the 0/1 knapsack, whose feasible sets (subsets within capacity) violate the exchange property. In interviews, the matroid characterization is a strong answer to "why does greedy work here?" when the structure fits.

### Save ladders for the largest climbs

You move forward through buildings of known heights. An uphill move of $d$ needs either $d$ bricks or one ladder. Downhill and level moves are free. After considering any prefix, the cheapest use of bricks assigns ladders to its largest positive climbs. If a smaller climb has a ladder and a larger one is paid with bricks, swapping their payment methods saves the difference and leaves all moves feasible.

Keep the ladder-covered climbs in a min-heap. Insert each new climb as if it used a ladder. If the heap now has more entries than available ladders, remove its smallest climb and pay for that one in bricks. If the brick budget goes negative, even the cheapest allocation for this prefix is infeasible. Return the index before that step.

```python
from heapq import heappop, heappush

def furthest_building(heights, bricks, ladders):
    if not heights:
        return -1
    ladder_climbs = []
    for i, (start, end) in enumerate(zip(heights, heights[1:])):
        climb = end - start
        if climb <= 0:
            continue
        heappush(ladder_climbs, climb)
        if len(ladder_climbs) > ladders:
            bricks -= heappop(ladder_climbs)
            if bricks < 0:
                return i
    return len(heights) - 1

assert furthest_building([4, 2, 7, 6, 9, 14, 12], 5, 1) == 4
assert furthest_building([0, 1, 5], 1, 1) == 2
assert furthest_building([0, 1, 5], 0, 0) == 0
assert furthest_building([], 5, 1) == -1
```

### Choose projects that unlock later work

Suppose you can choose at most $k$ projects, each at most once. A project can start if current capital meets its requirement. Finishing adds its nonnegative profit to capital, and the requirement is a threshold, not a cost deducted on completing the project. Choosing the most profitable affordable project at each step is safe under these rules. Exchanging a lower-profit affordable project for a higher-profit one never lowers current capital. Future projects from the original schedule remain affordable, and if the higher-profit project was already in that schedule, the earlier lower-profit one can move to that position. A change to the problem that charges costs or introduces mutual exclusions needs a different argument.

Sort the projects by their requirements and move each newly affordable profit into a max-heap. Since capital never falls, once a project is affordable it stays eligible until selected. If the heap is empty, the process cannot unlock another project.

```python
from heapq import heappop, heappush

def maximize_capital(projects, initial_capital, limit):
    if limit < 0:
        raise ValueError("project limit must be nonnegative")
    projects = sorted(projects)
    if any(profit < 0 for _, profit in projects):
        raise ValueError("this exercise assumes nonnegative profits")
    capital = initial_capital
    affordable = []
    cursor = 0
    for _ in range(limit):
        while cursor < len(projects) and projects[cursor][0] <= capital:
            _, profit = projects[cursor]
            heappush(affordable, -profit)
            cursor += 1
        if not affordable:
            break
        capital -= heappop(affordable)
    return capital

assert maximize_capital([(0, 1), (0, 2), (2, 5)], 0, 2) == 7
assert maximize_capital([(4, 100)], 0, 2) == 0
assert maximize_capital([(0, 2), (0, 2)], 0, 1) == 2
assert maximize_capital([], 3, 0) == 3
```

## When greedy fails

| Problem | Tempting greedy | Counterexample | Correct method |
|---|---|---|---|
| 0/1 knapsack | best value per weight | capacity 50; (10, 60), (20, 100), (30, 120) | DP (Chapter 119) |
| coin change, coins {1, 3, 4} | largest coin first | amount 6: greedy 4+1+1, optimal 3+3 | DP |
| weighted interval scheduling | heaviest first / earliest end | heavy interval overlapping two medium ones | DP with binary search |
| longest path in a graph | always take the longest edge | almost any graph | NP-hard in general; DP on DAGs |
| travelling salesman | nearest neighbour | adversarial point sets, arbitrarily bad ratio in general metrics | Held–Karp (exact, small $n$), approximation |
| set cover | pick the set covering most uncovered elements | not optimal; within a factor $\ln n$ of optimal | ILP, approximation (Chapter 127) |

Coin systems for which the largest-coin-first rule is optimal for every amount are called **canonical**; the US and euro coin systems are canonical, $\lbrace1,3,4\rbrace$ is not. Testing canonicality is possible in polynomial time (Pearson's algorithm) and, for small systems, by checking all amounts up to the sum of the two largest coins against the DP.

## Theory of greedy algorithms

The exchange and stays-ahead arguments above prove individual greedy algorithms. This section gives the general theory an expert is expected to know: the matroid theorem with both directions proved, which explains exactly when "sort by weight and take what fits" is optimal; a scheduling problem that is a matroid in disguise; and the guarantees greedy algorithms keep when they are not optimal, for set cover, $k$-center and submodular maximisation, each with a matching hardness result. It closes with the bounded check for greedy coin systems.

### The matroid theorem, both directions

An **independence system** is a finite set $E$ with a family $\mathcal I$ of subsets that contains $\emptyset$ and is closed under subsets. It is a **matroid** if it also has the exchange property: for independent $A,B$ with $\vert A\vert< \vert B\vert$, some $b\in B\setminus A$ makes $A\cup\lbrace b\rbrace$ independent. The greedy algorithm scans elements in non-increasing weight and adds each element that keeps the set independent.

**Theorem (Rado 1957, Edmonds 1971).** For an independence system, the greedy algorithm finds a maximum-weight independent set for every non-negative weight function if and only if the system is a matroid.

*If.* Let greedy choose $g_1,g_2,\dots,g_k$ in order (so with non-increasing weights) and let $o_1,\dots,o_m$ be an optimal set sorted the same way. All maximal independent sets of a matroid have the same size (if $\vert A\vert< \vert B\vert$, exchange extends $A$), and greedy's set is maximal among positive-weight elements, so it suffices to show $w(g_i)\ge w(o_i)$ for each $i\le m$. Suppose not, and let $i$ be the first index with $w(g_i)< w(o_i)$. The sets $A=\lbrace g_1,\dots,g_{i-1}\rbrace$ and $B=\lbrace o_1,\dots,o_i\rbrace$ are independent with $\vert B\vert>\vert A\vert$, so some $o_j\in B\setminus A$ keeps $A\cup\lbrace o_j\rbrace$ independent. Its weight is at least $w(o_i)>w(g_i)$, so greedy considered $o_j$ before $g_i$, at a moment when its chosen set was a subset of $A$; adding $o_j$ to that subset kept it independent (subsets of independent sets are independent), so greedy would have taken $o_j$, a contradiction.

*Only if.* Suppose the exchange property fails for some $A,B$ with $\vert A\vert< \vert B\vert$: no element of $B\setminus A$ extends $A$. Give weight $1+\varepsilon$ to the elements of $A$, weight 1 to those of $B\setminus A$, and 0 to the rest, with $0< \varepsilon<1/\vert A\vert$. Greedy takes all of $A$ first and then cannot add any element of $B\setminus A$, so its weight is $(1+\varepsilon)\vert A\vert< \vert A\vert+1\le\vert B\vert$, which $B$ achieves. $\square$

The examples follow. Forests of a graph form the **graphic matroid**, and Kruskal's algorithm is the theorem (with weights negated or reversed for a minimum spanning tree). Linearly independent sets of vectors form a matroid, which is why the greedy XOR basis of Chapter 123 maximises. Matchings in a graph are *not* a matroid: in a path $a$–$`b`$–$`c`$–$`d`$ with weights 2, 3, 2, greedy takes the middle edge (weight 3) and stops, while the two outer edges weigh 4. Matchings in a bipartite graph are the intersection of two matroids (each vertex on one side matched at most once), and **matroid intersection** is solvable in polynomial time by augmenting paths, which is the general theory behind bipartite matching (Chapter 125).

**Scheduling unit jobs with deadlines.** Jobs take one time unit each and have deadlines $d_i$ and profits $p_i$; a set of jobs is independent if all can finish by their deadlines. This is a matroid. Write $N_t(S)$ for the number of jobs of $S$ with deadline at most $t$; a set is schedulable exactly when $N_t(S)\le t$ for every $t$ (schedule in deadline order). Let $A,B$ be schedulable with $\vert A\vert< \vert B\vert$, and let $t^\ast$ be the largest $t\ge0$ with $N_t(B)\le N_t(A)$. Then $B$ has more jobs than $A$ with deadlines after $t^\ast$, so some $x\in B\setminus A$ has deadline $d_x>t^\ast$. Adding $x$ to $A$ changes $N_t$ only for $t\ge d_x>t^\ast$, where $N_t(A)< N_t(B)$ by the choice of $t^\ast$, so $N_t(A\cup\lbrace x\rbrace)\le N_t(B)\le t$. Greedy by profit is therefore optimal, and a union–find over time slots (assign each job to the latest free slot before its deadline) implements the independence test in near-constant time per job.

```python
import itertools, math, random

def t121_greedy(elements, weight, independent):
    chosen = []
    for e in sorted(elements, key=weight, reverse=True):
        if weight(e) > 0 and independent(chosen + [e]):
            chosen.append(e)
    return chosen

def t121_best(elements, weight, independent):
    return max(sum(map(weight, s)) for k in range(len(elements) + 1)
               for s in itertools.combinations(elements, k) if independent(list(s)))

def t121_forest(edges):                                   # graphic matroid
    parent = {}
    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    for u, v in edges:
        a, b = find(u), find(v)
        if a == b:
            return False
        parent[a] = b
    return True

def t121_schedulable(jobs):                               # unit jobs (deadline, profit): scheduling matroid
    deadlines = sorted(d for d, _ in jobs)
    return all(d >= i + 1 for i, d in enumerate(deadlines))

def t121_matching(edges):                                 # not a matroid in general
    ends = [x for e in edges for x in e]
    return len(ends) == len(set(ends))

t121_rng = random.Random(121)
t121_failures = {'graphic': 0, 'scheduling': 0, 'matching': 0}
for _ in range(300):
    n = t121_rng.randint(2, 5)
    edges = list({tuple(sorted(t121_rng.sample(range(n), 2))) for _ in range(t121_rng.randint(1, 7))})
    wts = {e: t121_rng.randint(1, 9) for e in edges}
    jobs = [(t121_rng.randint(1, 4), t121_rng.randint(1, 9), i) for i in range(t121_rng.randint(1, 7))]
    cases = [('graphic', edges, wts.get, t121_forest),
             ('scheduling', jobs, lambda j: j[1], lambda s: t121_schedulable([(d, p) for d, p, _ in s])),
             ('matching', edges, wts.get, t121_matching)]
    for name, elements, w, ind in cases:
        if sum(map(w, t121_greedy(elements, w, ind))) != t121_best(elements, w, ind):
            t121_failures[name] += 1
print('instances where greedy is not optimal (300 each):', t121_failures)
assert t121_failures['graphic'] == t121_failures['scheduling'] == 0 and t121_failures['matching'] > 0
```

Over 300 random instances each, greedy is optimal for every forest instance and every deadline-scheduling instance, as the theorem requires, and fails on 14 matching instances, the system that is not a matroid.

### When greedy is not optimal: approximation guarantees

**Set cover.** Choose sets of minimum total cost covering a universe of $n$ elements. Greedy repeatedly takes the set with the lowest cost per newly covered element. *Theorem (Johnson 1974; Chvátal 1979):* its cost is at most $H_n=1+\frac12+\dots+\frac1n\le1+\ln n$ times the optimum. *Proof by pricing.* When greedy takes a set $S$ covering $k$ new elements, charge each of them the price $c(S)/k$; the prices sum to greedy's cost. Fix a set $T$ of the optimal cover and order its elements by the time greedy covers them. When the $j$-th from the end is covered, at least $j$ elements of $T$ are still uncovered, so $T$ itself offers a ratio of at most $c(T)/j$, and greedy's chosen ratio, which is that element's price, is at most $c(T)/j$. Summing over the elements of $T$, their prices total at most $c(T)H_{\vert T\vert}$; summing over the sets of the optimal cover (which together contain every element) bounds greedy's cost by $H_n\cdot\mathrm{OPT}$. $\square$ The bound is essentially the best possible: approximating set cover within $(1-\varepsilon)\ln n$ is NP-hard (Feige, 1998, under a slightly stronger assumption; Dinur and Steurer, 2014, under P $\ne$ NP).

**$k$-center.** Choose $k$ centres minimising the largest distance from any point to its nearest centre, in a metric space. **Farthest-first traversal** (Gonzalez, 1985) starts anywhere and repeatedly adds the point farthest from the current centres. *Theorem:* its radius $r$ is at most twice the optimum. *Proof.* Let $p$ be the point farthest from the $k$ chosen centres, at distance $r$. Each centre, when chosen, was at distance at least $r$ from the earlier ones (distances to the nearest centre only shrink as centres are added), so the $k$ centres and $p$ are $k+1$ points pairwise at least $r$ apart. Two of them share a cluster of the optimal solution, and by the triangle inequality through that cluster's centre, $r\le2\thinspace\mathrm{OPT}$. $\square$ No polynomial algorithm achieves $2-\varepsilon$ unless P = NP (Hsu and Nemhauser, 1979), so this simple greedy is optimal among efficient algorithms.

**Submodular maximisation.** A set function $f$ is **submodular** if adding an element helps a smaller set at least as much as a larger one: $f(S\cup\lbrace x\rbrace)-f(S)\ge f(T\cup\lbrace x\rbrace)-f(T)$ for $S\subseteq T$. Coverage (how many elements a family of sets covers), facility location, influence in networks and the diversity objectives of retrieval are submodular. For monotone submodular $f$ and a cardinality constraint $k$, greedy (add the element with the largest marginal gain, $k$ times) achieves at least $(1-1/e)\approx0.632$ of the optimum (Nemhauser, Wolsey and Fisher, 1978). *Proof.* Let $S_i$ be greedy's set after $i$ steps and $O$ an optimal set. By monotonicity and submodularity, $f(O)\le f(S_i\cup O)\le f(S_i)+\sum_{o\in O}\big(f(S_i\cup\lbrace o\rbrace)-f(S_i)\big)\le f(S_i)+k\big(f(S_{i+1})-f(S_i)\big)$, since greedy's gain is at least the gain of each $o$. So the gap $\delta_i=f(O)-f(S_i)$ satisfies $\delta_{i+1}\le(1-1/k)\delta_i$, and $\delta_k\le(1-1/k)^k\delta_0\le f(O)/e$. $\square$ For maximum coverage the factor $1-1/e$ is the best possible in polynomial time unless P = NP (Feige, 1998).

```python
def t121_greedy_set_cover(universe, sets, cost):
    covered, total = set(), 0
    while covered != universe:
        best = min((s for s in sets if sets[s] - covered), key=lambda s: cost[s] / len(sets[s] - covered))
        covered |= sets[best]
        total += cost[best]
    return total

def t121_optimal_set_cover(universe, sets, cost):
    names = list(sets)
    return min(sum(cost[s] for s in pick) for k in range(1, len(names) + 1)
               for pick in itertools.combinations(names, k) if set().union(*(sets[s] for s in pick)) == universe)

t121_worst_cover = 0
for _ in range(150):
    n = t121_rng.randint(2, 8)
    universe = set(range(n))
    sets = {i: set(t121_rng.sample(range(n), t121_rng.randint(1, n))) for i in range(t121_rng.randint(2, 8))}
    sets['all'] = set(universe)
    cost = {s: t121_rng.randint(1, 10) for s in sets}
    ratio = t121_greedy_set_cover(universe, sets, cost) / t121_optimal_set_cover(universe, sets, cost)
    assert ratio <= sum(1 / i for i in range(1, n + 1)) + 1e-9
    t121_worst_cover = max(t121_worst_cover, ratio)
# the classic bad instance: two halves of cost 1 + eps against sets of sizes 2, 4, 8, ... of cost 1
t121_k = 6
t121_n = 2 * (2 ** t121_k - 1)
t121_U = set(range(t121_n))
t121_sets, t121_start = {'top': set(range(0, t121_n, 2)), 'bottom': set(range(1, t121_n, 2))}, 0
for j in range(t121_k):
    size = 2 ** (j + 1)
    t121_sets[f'block{j}'] = set(range(t121_start, t121_start + size)); t121_start += size
t121_cost = {s: 1 for s in t121_sets}
t121_cost['top'] = t121_cost['bottom'] = 1.01
print(f'set cover: worst greedy/optimal over 150 random instances {t121_worst_cover:.3f}; '
      f'on the classic instance greedy pays {t121_greedy_set_cover(t121_U, t121_sets, t121_cost):.2f} '
      f'against 2.02, with H_n = {sum(1 / i for i in range(1, t121_n + 1)):.2f}')
def t121_farthest_first(points, k):
    centers = [points[0]]
    while len(centers) < k:
        centers.append(max(points, key=lambda p: min(math.dist(p, c) for c in centers)))
    return max(min(math.dist(p, c) for c in centers) for p in points)

def t121_kcenter_opt(points, k):
    return min(max(min(math.dist(p, c) for c in cs) for p in points) for cs in itertools.combinations(points, k))

t121_worst_center = 0
for _ in range(100):
    points = [(t121_rng.random(), t121_rng.random()) for _ in range(t121_rng.randint(3, 9))]
    k = t121_rng.randint(1, 3)
    r = t121_farthest_first(points, k) / max(t121_kcenter_opt(points, k), 1e-12)
    assert r <= 2 + 1e-9
    t121_worst_center = max(t121_worst_center, r)

def t121_max_coverage_greedy(sets, k):
    covered = set()
    for _ in range(k):
        covered |= max(sets, key=lambda s: len(s - covered))
    return len(covered)

t121_worst_coverage = 1
for _ in range(150):
    sets = [set(t121_rng.sample(range(15), t121_rng.randint(1, 7))) for _ in range(t121_rng.randint(3, 8))]
    k = t121_rng.randint(1, 3)
    best = max(len(set().union(*c)) for c in itertools.combinations(sets, k))
    ratio = t121_max_coverage_greedy(sets, k) / best
    assert ratio >= 1 - 1 / math.e
    t121_worst_coverage = min(t121_worst_coverage, ratio)
print(f'k-center: worst farthest-first/optimal {t121_worst_center:.3f} (bound 2); '
      f'max coverage: worst greedy/optimal {t121_worst_coverage:.3f} (bound 1 - 1/e = {1 - 1 / math.e:.3f})')
```

On 150 random set-cover instances, greedy is never worse than a factor 1.667 of the exhaustive optimum, inside $H_n$. On the classic bad instance, with two "half" sets of cost 1.01 and disjoint blocks of sizes $2,4,8,\dots,64$ of cost 1, greedy takes all six blocks (cost 6) while the optimum takes the two halves (2.02); the ratio grows like $\frac12\log_2n$ as the blocks are extended. Farthest-first traversal is within a factor 1.941 of the optimal $k$-centre radius on 100 instances (bound 2), and greedy maximum coverage achieves at least 0.900 of the optimum on 150 instances, far above the worst-case $1-1/e$.

### Greedy coin systems

A coin system is **canonical** if the largest-coin-first rule is optimal for every amount. Testing it by comparing greedy with the DP for all amounts needs a bound on where a counterexample can first appear. Kozen and Zaks (1994) proved that if a system $1=c_1< c_2< \dots< c_n$ is not canonical, its smallest counterexample $x$ satisfies $c_3+1< x< c_{n-1}+c_n$, so checking amounts below $c_{n-1}+c_n$ with the DP decides canonicity in $O(n(c_{n-1}+c_n))$, pseudo-polynomial time. Pearson (2005) gave a polynomial $O(n^3)$ test that examines only $O(n^2)$ candidate amounts built from the greedy representations of $c_i-1$. The point for interviews: "greedy works for these coins" is a property to check, not to assume, and the check has a small, provable range.

```python
def t121_greedy_coins(coins, amount):
    count = 0
    for c in sorted(coins, reverse=True):
        count += amount // c; amount %= c
    return count

def t121_dp_coins(coins, limit):
    best = [0] + [math.inf] * limit
    for a in range(1, limit + 1):
        best[a] = 1 + min(best[a - c] for c in coins if c <= a)
    return best

t121_systems = 0
for _ in range(400):
    coins = sorted({1} | set(t121_rng.sample(range(2, 40), t121_rng.randint(1, 4))))
    limit = 4 * coins[-1]
    best = t121_dp_coins(coins, limit)
    bad = [a for a in range(1, limit + 1) if t121_greedy_coins(coins, a) != best[a]]
    if bad:
        t121_systems += 1
        bound = coins[-1] + coins[-2]               # Kozen and Zaks: a smallest counterexample lies below it
        assert bad[0] < bound
print(f'{t121_systems} of 400 random coin systems are non-canonical; in every one the smallest '
      f'counterexample is below the sum of the two largest coins')
```

Of 400 random coin systems with up to five coins below 40, 273 are not canonical, and in every one the first amount where greedy loses is below the sum of the two largest coins, as the Kozen–Zaks theorem guarantees.

## Implementation laboratory

The laboratory implements the chapter's greedy algorithms, verifies each against brute force, and automatically searches for counterexamples to the incorrect rules discussed in the text.

```python
import random, itertools, heapq, bisect
from functools import cache

rng = random.Random(121)

def rand_intervals(n_max=6, span=12):
    out = []
    for _ in range(rng.randint(0, n_max)):
        s = rng.randint(0, span); out.append((s, s + rng.randint(1, 5)))
    return out

def max_compatible(iv):
    best = 0
    for r in range(len(iv) + 1):
        for c in itertools.combinations(sorted(iv), r):
            if all(a[1] <= b[0] for a, b in zip(c, c[1:])):
                best = max(best, r)
    return best

def greedy_select(iv, key):
    chosen, end = 0, float("-inf")
    for s, e in sorted(iv, key=key):
        if s >= end:
            chosen += 1; end = e
    return chosen

def fewest_conflicts(iv):
    remaining, chosen = list(iv), 0
    while remaining:
        conflicts = lambda x: sum(1 for y in remaining if y is not x and x[0] < y[1] and y[0] < x[1])
        x = min(remaining, key=lambda x: (conflicts(x), x[1]))
        chosen += 1
        remaining = [y for y in remaining if not (x[0] < y[1] and y[0] < x[1])]
    return chosen

rules = {"earliest end": lambda iv: greedy_select(iv, key=lambda t: t[1]),
         "earliest start": lambda iv: greedy_select(iv, key=lambda t: t[0]),
         "shortest": lambda iv: greedy_select(iv, key=lambda t: t[1] - t[0])}
counterexamples = {}
for _ in range(4000):
    iv = rand_intervals()
    opt = max_compatible(iv)
    for name, rule in rules.items():
        if rule(iv) != opt and name not in counterexamples:
            counterexamples[name] = (iv, rule(iv), opt)
    assert rules["earliest end"](iv) == opt
for name in ("earliest start", "shortest"):
    iv, got, opt = counterexamples[name]
    print(f"'{name}' fails on {sorted(iv)}: greedy {got}, optimal {opt}")
# 'fewest conflicts' needs a larger instance; the classic counterexample:
classic = [(0, 2), (3, 5), (6, 8), (9, 11), (1, 4), (1, 4), (1, 4), (7, 10), (7, 10), (7, 10), (4, 7)]
print(f"'fewest conflicts' on the classic instance: greedy {fewest_conflicts(classic)}, optimal {max_compatible(classic)}")
assert fewest_conflicts(classic) < max_compatible(classic)

def min_arrows(iv):
    arrows, end = 0, float("-inf")
    for s, e in sorted(iv, key=lambda t: t[1]):
        if s > end:                                  # closed intervals: touching balloons share an arrow
            arrows += 1; end = e
    return arrows
for _ in range(500):
    iv = rand_intervals(5)
    points = sorted({x for s, e in iv for x in (s, e)})
    brute = min((r for r in range(len(points) + 1) for c in itertools.combinations(points, r)
                 if all(any(s <= p <= e for p in c) for s, e in iv)), default=0)
    assert min_arrows(iv) == brute

def max_lateness(jobs, order):
    t = worst = 0
    for i in order:
        t += jobs[i][0]; worst = max(worst, t - jobs[i][1])
    return worst
for _ in range(400):
    jobs = [(rng.randint(1, 5), rng.randint(1, 15)) for _ in range(rng.randint(1, 6))]
    edf = sorted(range(len(jobs)), key=lambda i: jobs[i][1])
    assert max_lateness(jobs, edf) == min(max_lateness(jobs, p) for p in itertools.permutations(range(len(jobs))))
    w = [rng.randint(1, 5) for _ in jobs]
    smith = sorted(range(len(jobs)), key=lambda i: jobs[i][0] / w[i])
    def weighted_completion(order):
        t = total = 0
        for i in order:
            t += jobs[i][0]; total += w[i] * t
        return total
    assert weighted_completion(smith) == min(weighted_completion(p) for p in itertools.permutations(range(len(jobs))))

def schedule_courses(courses):
    taken, elapsed = [], 0
    for duration, last in sorted(courses, key=lambda c: c[1]):
        heapq.heappush(taken, -duration); elapsed += duration
        if elapsed > last:
            elapsed += heapq.heappop(taken)          # drop the longest course so far
    return len(taken)
def courses_brute(courses):
    best = 0
    for r in range(len(courses) + 1):
        for c in itertools.combinations(courses, r):
            t, ok = 0, True
            for d, last in sorted(c, key=lambda x: x[1]):   # EDF is optimal for a fixed set
                t += d
                if t > last:
                    ok = False; break
            if ok:
                best = max(best, r)
    return best
for _ in range(400):
    courses = [(rng.randint(1, 6), rng.randint(1, 15)) for _ in range(rng.randint(0, 7))]
    assert schedule_courses(courses) == courses_brute(courses)

def fractional_knapsack(items, W):
    value = 0.0
    for w, v in sorted(items, key=lambda t: t[1] / t[0], reverse=True):
        take = min(w, W); value += v * take / w; W -= take
        if W == 0:
            break
    return value
def knapsack01(items, W):
    return max(sum(v for w, v in c) for r in range(len(items) + 1) for c in itertools.combinations(items, r) if sum(w for w, v in c) <= W)
items = [(10, 60), (20, 100), (30, 120)]
greedy_01 = 0; cap = 50
for w, v in sorted(items, key=lambda t: t[1] / t[0], reverse=True):
    if w <= cap:
        greedy_01 += v; cap -= w
print(f"0/1 knapsack, capacity 50: ratio greedy {greedy_01}, optimal {knapsack01(items, 50)}, fractional bound {fractional_knapsack(items, 50):.0f}")
for _ in range(300):
    its = [(rng.randint(1, 6), rng.randint(1, 9)) for _ in range(rng.randint(1, 6))]; W = rng.randint(1, 12)
    assert fractional_knapsack(its, W) >= knapsack01(its, W) - 1e-9

def can_jump(nums):
    far = 0
    for i, x in enumerate(nums):
        if i > far:
            return False
        far = max(far, i + x)
    return True
def min_jumps(nums):
    jumps, end, far = 0, 0, 0
    for i in range(len(nums) - 1):
        far = max(far, i + nums[i])
        if i == end:
            if far <= i:
                return -1
            jumps += 1; end = far
    return jumps
def jumps_bfs(nums):
    dist = {0: 0}; q = [0]
    for u in q:
        for v in range(u + 1, min(len(nums), u + nums[u] + 1)):
            if v not in dist:
                dist[v] = dist[u] + 1; q.append(v)
    return dist.get(len(nums) - 1, -1)
for _ in range(500):
    nums = [rng.randint(0, 3) for _ in range(rng.randint(1, 10))]
    assert can_jump(nums) == (jumps_bfs(nums) != -1)
    assert min_jumps(nums) == jumps_bfs(nums)

def gas_station(gas, cost):
    if sum(gas) < sum(cost):
        return -1
    start = tank = 0
    for i in range(len(gas)):
        tank += gas[i] - cost[i]
        if tank < 0:
            start, tank = i + 1, 0
    return start
def gas_brute(gas, cost):
    n = len(gas)
    for s in range(n):
        tank, ok = 0, True
        for k in range(n):
            i = (s + k) % n; tank += gas[i] - cost[i]
            if tank < 0:
                ok = False; break
        if ok:
            return s
    return -1
for _ in range(500):
    n = rng.randint(1, 7); gas = [rng.randint(0, 5) for _ in range(n)]; cost = [rng.randint(0, 5) for _ in range(n)]
    g = gas_station(gas, cost)
    assert (g == -1) == (gas_brute(gas, cost) == -1)
    if g != -1:
        assert gas_brute(gas[g:] + gas[:g], cost[g:] + cost[:g]) == 0     # the returned start works

def candy(r):
    c = [1] * len(r)
    for i in range(1, len(r)):
        if r[i] > r[i - 1]:
            c[i] = c[i - 1] + 1
    for i in range(len(r) - 2, -1, -1):
        if r[i] > r[i + 1]:
            c[i] = max(c[i], c[i + 1] + 1)
    return sum(c)
def candy_brute(r):
    best = None
    for c in itertools.product(range(1, len(r) + 1), repeat=len(r)):
        if all((r[i] <= r[i - 1] or c[i] > c[i - 1]) and (r[i - 1] <= r[i] or c[i - 1] > c[i]) for i in range(1, len(r))):
            best = sum(c) if best is None else min(best, sum(c))
    return best
for _ in range(200):
    r = [rng.randint(0, 3) for _ in range(rng.randint(1, 6))]
    assert candy(r) == candy_brute(r)

def boats(people, limit):
    people = sorted(people); i, j, count = 0, len(people) - 1, 0
    while i <= j:
        if people[i] + people[j] <= limit:
            i += 1
        j -= 1; count += 1
    return count
@cache
def boats_brute(people, limit):
    if not people:
        return 0
    p = list(people); first = p.pop(0); best = 1 + boats_brute(tuple(p), limit)
    for k in range(len(p)):
        if first + p[k] <= limit:
            best = min(best, 1 + boats_brute(tuple(p[:k] + p[k + 1:]), limit))
    return best
for _ in range(300):
    limit = rng.randint(3, 9); ppl = tuple(sorted(rng.randint(1, limit) for _ in range(rng.randint(0, 7))))
    assert boats(list(ppl), limit) == boats_brute(ppl, limit)

def partition_labels(s):
    last = {c: i for i, c in enumerate(s)}; out, start, end = [], 0, 0
    for i, c in enumerate(s):
        end = max(end, last[c])
        if i == end:
            out.append(end - start + 1); start = i + 1
    return out
for _ in range(300):
    s = "".join(rng.choice("abcd") for _ in range(rng.randint(1, 9)))
    best = 1
    for cuts in range(1 << (len(s) - 1)):
        pieces, last_cut = [], 0
        for i in range(1, len(s)):
            if cuts >> (i - 1) & 1:
                pieces.append(s[last_cut:i]); last_cut = i
        pieces.append(s[last_cut:])
        if all(not (set(a) & set(b)) for a, b in itertools.combinations(pieces, 2)):
            best = max(best, len(pieces))
    assert len(partition_labels(s)) == best

def reconstruct_queue(people):
    out = []
    for h, k in sorted(people, key=lambda p: (-p[0], p[1])):
        out.insert(k, (h, k))
    return out
for _ in range(200):
    heights = [rng.randint(1, 5) for _ in range(rng.randint(1, 7))]
    queue = [(h, sum(1 for g in heights[:i] if g >= h)) for i, h in enumerate(heights)]
    shuffled = queue[:]; rng.shuffle(shuffled)
    assert reconstruct_queue(shuffled) == queue

def max_capital(k, w, profits, capital):
    projects = sorted(zip(capital, profits)); heap, i = [], 0
    for _ in range(k):
        while i < len(projects) and projects[i][0] <= w:
            heapq.heappush(heap, -projects[i][1]); i += 1
        if not heap:
            break
        w -= heapq.heappop(heap)
    return w
def capital_brute(k, w, profits, capital):
    best = w
    def go(w, used, left):
        nonlocal best
        best = max(best, w)
        if left == 0:
            return
        for j in range(len(profits)):
            if not used >> j & 1 and capital[j] <= w:
                go(w + profits[j], used | 1 << j, left - 1)
    go(w, 0, k)
    return best
for _ in range(300):
    n = rng.randint(1, 6); profits = [rng.randint(0, 5) for _ in range(n)]; capital = [rng.randint(0, 6) for _ in range(n)]
    k, w = rng.randint(1, 4), rng.randint(0, 3)
    assert max_capital(k, w, profits, capital) == capital_brute(k, w, profits, capital)

def min_refuel_stops(target, fuel, stations):
    heap, stops, i, reach = [], 0, 0, fuel
    while reach < target:
        while i < len(stations) and stations[i][0] <= reach:
            heapq.heappush(heap, -stations[i][1]); i += 1
        if not heap:
            return -1
        reach -= heapq.heappop(heap); stops += 1
    return stops
def refuel_brute(target, fuel, stations):
    best = -1
    for r in range(len(stations) + 1):
        for c in itertools.combinations(stations, r):
            reach, ok = fuel, True
            for pos, f in c:
                if pos > reach:
                    ok = False; break
                reach += f
            if ok and reach >= target:
                return r
    return best
for _ in range(300):
    target = rng.randint(1, 30); fuel = rng.randint(1, 15)
    stations = sorted((rng.randint(1, target - 1) if target > 1 else 1, rng.randint(1, 10)) for _ in range(rng.randint(0, 5)))
    assert min_refuel_stops(target, fuel, stations) == refuel_brute(target, fuel, stations)

def greedy_coins(coins, amount):
    count = 0
    for c in sorted(coins, reverse=True):
        count += amount // c; amount %= c
    return count if amount == 0 else -1
def dp_coins(coins, amount):
    dp = [0] + [float("inf")] * amount
    for a in range(1, amount + 1):
        dp[a] = 1 + min((dp[a - c] for c in coins if c <= a), default=float("inf"))
    return dp[amount]
def is_canonical(coins):
    return all(greedy_coins(coins, a) == dp_coins(coins, a) for a in range(1, sum(sorted(coins)[-2:]) + 1))
assert is_canonical([1, 5, 10, 25]) and is_canonical([1, 2, 5, 10, 20, 50, 100, 200]) and not is_canonical([1, 3, 4])
print("greedy algorithm checks pass")
```

In the recorded run, the earliest-end rule agrees with brute force on 4,000 random interval sets, while the search finds counterexamples for "earliest start" and "shortest interval" (printed with the greedy and optimal counts), and the classic instance defeats "fewest conflicts". Every other greedy algorithm agrees with an exhaustive reference: minimum arrows, earliest-deadline-first for maximum lateness and Smith's rule for weighted completion time (against all permutations), deadline course scheduling with the heap, jump games (against BFS), gas station (the returned start works, and none exists exactly when brute force finds none), candy, boats, partition labels, queue reconstruction, maximum capital, and refuelling stops. The 0/1 knapsack example prints the ratio greedy's 160 against the optimum 220 and the fractional bound 240, and the fractional value is an upper bound for the 0/1 optimum on all random instances. The canonicality test confirms that the US and euro coin systems are canonical and $\lbrace1,3,4\rbrace$ is not.

## Interview questions with model answers

**"How do you prove a greedy algorithm correct?"** By an exchange argument (transform any optimal solution into the greedy one step by step without making it worse) or by showing the greedy stays ahead of any other solution at every step; and before that, by trying to break the rule with small counterexamples.

**"Why sort by end time for activity selection?"** The interval that ends first leaves the most room; replacing the first interval of any optimal solution with it keeps the solution feasible and the same size.

**"Why does greedy fail for 0/1 knapsack but work for fractional knapsack?"** Fractional items allow exchanging weight continuously from lower- to higher-ratio items; with indivisible items, a high-ratio item can leave unusable capacity. In matroid terms, knapsack-feasible sets lack the exchange property.

**"Explain the gas station algorithm's restart rule."** If the tank goes negative at station $i$ starting from $s$, every start between $s$ and $i$ arrives at $i$ with at most the same fuel, so all fail; restart at $i+1$. With total gas at least total cost, the final candidate succeeds.

**"Is Jump Game II greedy or BFS?"** Both views coincide: indices reachable in $k$ jumps form a contiguous range, so BFS by layers reduces to tracking the current range's end and the farthest reach.

## Hard interview questions with worked answers

**Q1. "Minimize the number of intervals to remove so that the remaining ones do not overlap, but each interval has a weight and you minimize the total removed weight."** Equivalent to maximizing the kept weight: weighted interval scheduling, a DP over intervals sorted by end with binary search for the last compatible interval, $O(n\log n)$. Greedy by end time is wrong with weights.

**Q2. "A scheduler must assign $n$ unit-time tasks with deadlines and penalties for missing them; minimize total penalty."** Unit tasks with deadlines form a matroid (a set is independent if all its tasks can be scheduled on time), so greedy by decreasing penalty, adding a task if the set remains schedulable (checkable with union–find on time slots, assigning each task to the latest free slot before its deadline), is optimal. $O(n\log n)$.

**Q3. "Two machines, jobs with processing times: minimize the makespan. Does 'assign each job to the less loaded machine' work?"** Not optimally: it is the list-scheduling heuristic, which can be off by a factor up to $3/2$ for two machines; sorting jobs by decreasing time first (LPT) improves the worst-case factor to $7/6$, but the exact problem is partition, which is NP-hard (solvable by subset-sum DP for moderate total time, Chapter 119).

## Exercises

**Exercise 121.1.** Give a counterexample showing that "always jump as far as possible" is not optimal for Jump Game II.

*Solution.* `nums = [2, 3, 1, 1, 4]`: jumping as far as possible from index 0 lands on index 2 (value 1), then 3, then 4: three jumps. Jumping to index 1 (value 3) reaches index 4 directly: two jumps. The correct greedy chooses the jump that maximizes the next reach, which the layered scan does.

**Exercise 121.2.** Prove that shortest-processing-time-first minimizes the sum of completion times.

*Solution.* In any order, if a longer job $a$ immediately precedes a shorter job $b$ (with $t_a>t_b$) and both start at time $T$, their completion times sum to $(T+t_a)+(T+t_a+t_b)$; swapping gives $(T+t_b)+(T+t_b+t_a)$, smaller by $t_a-t_b>0$, and other jobs' completion times are unchanged. So any order with an inversion can be improved; the order without inversions (SPT) is optimal.

**Exercise 121.3.** For the "assign cookies" problem, show by exchange that giving each child the smallest sufficient cookie is optimal.

*Solution.* Process children in increasing greed. Suppose an optimal assignment gives the least greedy child $c$ a cookie $x$ larger than the smallest sufficient cookie $y$. If $y$ is unused, swap $x$ for $y$; if $y$ is given to another child $d$, then $d$ is at least as greedy as $c$ (children are processed in increasing greed) and is satisfied by $y$, so $d$ is also satisfied by $x\ge y$; swap the cookies of $c$ and $d$: $c$ gets $y$ (sufficient), $d$ gets $x\ge y$ (sufficient). The number of satisfied children is unchanged, and the assignment now agrees with greedy on $c$; induct.

**Exercise 121.4.** Given a string, partition it into as many parts as possible so that each letter appears in at most one part, and prove the greedy rule.

*Solution.* Record each letter's last occurrence. Scan with the current part's end set to the maximum last occurrence of the letters seen in the part; when the scan reaches that end, close the part. *Proof.* Any valid partition must keep each letter's first and last occurrences in the same part, so the part containing position 0 must extend at least to the greedy end; closing exactly there is feasible (no letter inside reappears later) and leaves the most room, and induction on the remaining suffix completes the argument (a "greedy stays ahead" proof). $O(n)$.

```python
import random, itertools

def partition_labels(s):
    last = {c: i for i, c in enumerate(s)}; out, start, end = [], 0, 0
    for i, c in enumerate(s):
        end = max(end, last[c])
        if i == end: out.append(end - start + 1); start = i + 1
    return out

def brute_parts(s):
    best = 0
    for cuts in itertools.product([0, 1], repeat=max(0, len(s) - 1)):
        parts, cur = [], s[0]
        for c, ch in zip(cuts, s[1:]):
            if c: parts.append(cur); cur = ch
            else: cur += ch
        parts.append(cur)
        if all(not (set(p) & set(q)) for i, p in enumerate(parts) for q in parts[i + 1:]): best = max(best, len(parts))
    return best
r = random.Random(1214)
for _ in range(300):
    s = "".join(r.choice("abcd") for _ in range(r.randint(1, 10)))
    assert len(partition_labels(s)) == brute_parts(s) and sum(partition_labels(s)) == len(s)
```

**Exercise 121.5.** Minimum number of platforms (or meeting rooms) for given arrival and departure times, solved greedily by sorting the two lists separately. Why is it valid to sort arrivals and departures independently?

*Solution.* The number of platforms in use at time $t$ is (arrivals up to $t$) minus (departures before $t$), which depends only on the two multisets of times, not on which arrival pairs with which departure. Merging the two sorted lists and tracking the count gives the maximum overlap, which equals the minimum number of platforms (the greedy assignment never needs more, Chapter 113). With a departure and an arrival at the same instant, the convention (does the train leave before the next arrives?) decides the tie order and must be stated.

```python
def min_platforms(arr, dep):
    a, d = sorted(arr), sorted(dep); i = j = cur = best = 0
    while i < len(a):
        if a[i] < d[j]: cur += 1; best = max(best, cur); i += 1     # departures at the same time go first
        else: cur -= 1; j += 1
    return best
for _ in range(300):
    trains = [(s, s + r.randint(1, 5)) for s in (r.randint(0, 12) for _ in range(r.randint(1, 8)))]
    want = max(sum(1 for s, e in trains if s <= t < e) for t in range(0, 20))
    assert min_platforms([s for s, _ in trains], [e for _, e in trains]) == want
```

**Exercise 121.6.** You have coins of value 1, 3 and 4. Show by counterexample that the greedy algorithm (largest coin first) is not optimal for this system, and find the smallest counterexample automatically.

*Solution.* For 6, greedy takes $4+1+1$ (three coins) while $3+3$ uses two. A system is **canonical** when greedy is optimal for every amount; Kozen and Zaks showed that if a counterexample exists, one exists below the sum of the two largest coins, so checking amounts up to that bound with a DP decides canonicity.

```python
def greedy_coins(coins, x):
    n = 0
    for c in sorted(coins, reverse=True): n += x // c; x %= c
    return n if x == 0 else None
def optimal_coins(coins, x):
    dp = [0] + [float("inf")] * x
    for v in range(1, x + 1): dp[v] = min((dp[v - c] + 1 for c in coins if c <= v), default=float("inf"))
    return dp[x]
def smallest_counterexample(coins):
    bound = sum(sorted(coins)[-2:]) if len(coins) > 1 else 1
    return next((x for x in range(1, bound + 1) if greedy_coins(coins, x) != optimal_coins(coins, x)), None)
assert smallest_counterexample([1, 3, 4]) == 6
assert smallest_counterexample([1, 5, 10, 25]) is None
for _ in range(200):
    coins = sorted({1} | set(r.sample(range(2, 15), r.randint(1, 3))))
    ce = smallest_counterexample(coins)
    full = next((x for x in range(1, 120) if greedy_coins(coins, x) != optimal_coins(coins, x)), None)
    assert ce == full                    # nothing smaller is missed, and none beyond the bound up to 120
```

**Exercise 121.7.** Two-city scheduling: $2n$ people, each with a cost to fly to city A and to city B; send exactly $n$ to each city at minimum total cost. Prove that sorting by $a_i-b_i$ is optimal.

*Solution.* Start by sending everyone to B (cost $\sum b_i$); choosing a set $S$ of $n$ people for A changes the cost by $\sum_{i\in S}(a_i-b_i)$, which is minimized by choosing the $n$ smallest differences. The exchange view: if someone in A has a larger difference than someone in B, swapping them lowers or keeps the cost. $O(n\log n)$.

```python
def two_city(costs):
    s = sorted(costs, key=lambda c: c[0] - c[1]); n = len(costs) // 2
    return sum(a for a, _ in s[:n]) + sum(b for _, b in s[n:])
for _ in range(300):
    n = r.randint(1, 4); costs = [(r.randint(1, 30), r.randint(1, 30)) for _ in range(2 * n)]
    brute = min(sum(costs[i][0] if i in S else costs[i][1] for i in range(2 * n)) for S in map(set, itertools.combinations(range(2 * n), n)))
    assert two_city(costs) == brute
```

**Exercise 121.8.** Huffman coding: prove that merging the two least frequent symbols first yields an optimal prefix code, and compute the optimal total encoded length.

*Solution.* *Exchange step.* In some optimal tree, the two least frequent symbols are siblings at the maximum depth: swapping a deepest leaf with a least frequent symbol does not increase the cost (a less frequent symbol moves deeper), and a deepest leaf always has a sibling in a full binary tree. Merging them into one symbol of combined frequency reduces the problem by one symbol, and the cost of any tree for the reduced problem plus the combined frequency equals the cost of the corresponding full tree; induction completes the proof. The total encoded length equals the sum of the merged weights over all merges.

```python
import heapq
def huffman_cost(freq):
    h = list(freq); heapq.heapify(h); total = 0
    while len(h) > 1:
        a, b = heapq.heappop(h), heapq.heappop(h); total += a + b; heapq.heappush(h, a + b)
    return total
def best_prefix_code_cost(freq):
    # brute force over full binary trees: recursively split the multiset into two nonempty groups
    from functools import lru_cache
    @lru_cache(None)
    def cost(items):
        if len(items) == 1: return 0
        best = float("inf"); items_l = list(items); n = len(items_l)
        for mask in range(1, (1 << n) - 1):
            if not mask & 1: continue                         # symmetry: first item on the left
            left = tuple(sorted(items_l[i] for i in range(n) if mask >> i & 1))
            right = tuple(sorted(items_l[i] for i in range(n) if not mask >> i & 1))
            best = min(best, cost(left) + cost(right) + sum(items))
        return best
    return cost(tuple(sorted(freq)))
for _ in range(100):
    freq = [r.randint(1, 20) for _ in range(r.randint(2, 6))]
    assert huffman_cost(freq) == best_prefix_code_cost(freq)
```

## Fundamentals and follow-up

### Greedy interval selection

**Fundamentals.** Schedule the most half-open intervals on one machine from $[0,6),[1,2),[2,3)$. Which intervals should be chosen?

**Follow-up.** Explain the exchange argument for choosing the available interval with earliest finish.

### Worked solutions

**Fundamentals.** Choose $[1,2)$ and $[2,3)$. They meet at a boundary without overlapping under half-open semantics. The long interval overlaps both.

**Follow-up.** Let $g$ be an earliest-finishing interval and let $o$ be the first interval in an optimal schedule. Replacing $o$ by $g$ keeps later intervals feasible because $g$ finishes no later than $o$. Thus an optimum begins with $g$. Apply the same reasoning to the remaining intervals that start at or after its finish time.

## Further reading

Jon Kleinberg and Éva Tardos, *Algorithm Design* (2005), chapter 4 (greedy algorithms, "greedy stays ahead" and exchange arguments, scheduling to minimize lateness). Thomas Cormen et al., *Introduction to Algorithms* (4th edition, 2022), chapter 15 (greedy algorithms and matroids). Jack Edmonds, "Matroids and the greedy algorithm" (Mathematical Programming, 1971). Wayne Smith, "Various optimizers for single-stage production" (Naval Research Logistics Quarterly, 1956). David Pearson, "A polynomial-time algorithm for the change-making problem" (Operations Research Letters, 2005). Ronald Graham, "Bounds on multiprocessing timing anomalies" (SIAM Journal on Applied Mathematics, 1969), for list scheduling and LPT.

**Primary course material (Appendix G).** [G01: Algorithms](source:G01); [G04: Competitive Programmer's Handbook](source:G04).
