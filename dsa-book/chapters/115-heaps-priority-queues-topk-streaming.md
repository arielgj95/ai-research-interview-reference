# Heaps, priority queues, top-k, streaming, and multiway merge

A scheduler needs the next task to run. A score stream needs the largest few values seen so far. Neither task requires maintaining a fully sorted list. A heap keeps enough order to find one extreme quickly and to adjust when an item arrives or leaves.

Start by deciding what should come out first, including ties. Then ask how updates are represented and whether the physical entries still in the heap agree with the live items the caller expects.

A **priority queue** is the job: add items, and always take out the most urgent one. An ordinary queue takes out the *oldest* item instead. A **heap** is the usual way to do the job. The two words are often used as if they meant the same, but a priority queue could also be built from a sorted list or a search tree. The chapter first builds the heap by hand, then uses it in five patterns: keeping the best $k$ items, merging sorted lists, following a median, simulating time, and undoing a choice that turned out badly.

## The binary heap

A **binary min-heap** is a complete binary tree (every level full except possibly the last, which is filled from the left) satisfying the **heap property**: every node's key is at most its children's keys. Consequently the minimum is at the root. The heap property says nothing about the order between siblings or between different subtrees, so a heap is **not sorted**: the second smallest element is one of the root's children, but the third could be anywhere in the top three levels.

A complete tree is stored in an array without pointers: the root at index 0, the children of index $i$ at $2i+1$ and $2i+2$, the parent of $i$ at $\lfloor(i-1)/2\rfloor$. Completeness guarantees that the array has no holes and that the height is $\lfloor\log_2 n\rfloor$.

Here is a heap with six keys, first as a tree and then as a list.

```text
            2                 index:  0  1  2  3  4  5
          /   \               key:    2  5  3  9  6  8
         5     3
        / \   /
       9   6 8
```

Reading the tree level by level gives the list. Check the index rule on the key 5 at index 1: its children are at $2\cdot1+1=3$ and $2\cdot1+2=4$, which hold 9 and 6. The key 6 at index 4 has its parent at $\lfloor3/2\rfloor=1$, which is right. The list is not sorted: 5 comes before 3, and 9 before 6. That is allowed, because 5 and 3 are siblings and no rule relates them.

**Insertion** (push) appends the new key at the end of the array, which keeps the tree complete but may violate the heap property between the new node and its parent; **sift up** swaps it with its parent while it is smaller. Only the path from the new leaf to the root is affected, so push costs $O(\log n)$.

Push 1 into the heap above. It goes to the end, at index 6. Its parent is at $\lfloor5/2\rfloor=2$ and holds 3, which is larger, so they change places. The key 1 is now at index 2. Its parent is the root, 2, which is also larger, so they change places too. The list went through these states:

```text
[2, 5, 3, 9, 6, 8, 1]     appended
[2, 5, 1, 9, 6, 8, 3]     swapped with parent 3
[1, 5, 2, 9, 6, 8, 3]     swapped with parent 2, now at the root
```

Why is the other child of a changed node still in order? When 1 replaces 2 at the root, the root becomes *smaller*. Its other child, 5, was at least 2, so it is certainly at least 1. A sift up can therefore never damage a neighbouring subtree.

**Removing the minimum** (pop) takes the root's key, moves the last element of the array to the root, shrinks the array, and **sifts down**: swap the node with its smaller child while it is larger than that child. Choosing the *smaller* child is essential: swapping with the larger one would place the larger child above the smaller, violating the property. Pop costs $O(\log n)$.

Pop from the heap we just built. The answer is 1. The last key, 3, moves to the root:

```text
[3, 5, 2, 9, 6, 8]        last key moved to the root
[2, 5, 3, 9, 6, 8]        swapped with the smaller child, 2
```

The children of the root are 5 and 2. The smaller one, 2, moves up. If we had moved 5 up instead, it would now be the parent of 2, and the heap would be broken. At index 2 the key 3 has only one child, 8, and 3 is smaller, so the process stops. Why move the *last* key? Removing any other position would leave a hole, and the array would no longer describe a complete tree.

**Peek** returns `heap[0]` in $O(1)$. **Searching** for an arbitrary key costs $O(n)$, because the heap property gives no guidance about which subtree contains it; a heap is not a search structure. **Decreasing a key** costs $O(\log n)$ by sifting up, provided the element's position is known (requiring an auxiliary position map); `heapq` does not support it, which is why Dijkstra's algorithm in Python uses lazy deletion instead (below and Chapter 116).

**Building a heap in linear time.** Inserting $n$ elements one by one costs $O(n\log n)$. **Heapify** instead sifts down every internal node from the last one to the root. A node at height $h$ sifts down at most $h$ levels, and there are at most $\lceil n/2^{h+1}\rceil$ nodes at height $h$, so the total work is

```math
\sum_{h=0}^{\lfloor\log_2 n\rfloor}\Big\lceil\frac{n}{2^{h+1}}\Big\rceil\thinspace O(h)=O\Big(n\sum_{h\ge0}\frac{h}{2^{h}}\Big)=O(n),
```

because $\sum_{h\ge0}h/2^h=2$. The intuition: most nodes are near the bottom and sift down only a little; the few nodes near the top that can sift far are few. Inserting one by one does the opposite (most insertions are at the bottom and may sift all the way up), which is why it is slower.

Let us go through this step by step. The **height** of a node here is the number of edges down to the deepest leaf below it, so a leaf has height 0 and the root has the largest height.

Take a full tree with 15 nodes. It has 8 leaves, 4 nodes of height 1, 2 nodes of height 2 and 1 root of height 3. Heapify moves each node down by at most its height, so it needs at most $8\cdot0+4\cdot1+2\cdot2+1\cdot3=11$ swaps. Inserting one by one moves each node *up* by at most its depth. The 8 nodes of the last level have depth 3, so the bound is $1\cdot0+2\cdot1+4\cdot2+8\cdot3=34$. The large group of nodes at the bottom is cheap in the first method and expensive in the second. This is the whole difference.

For the infinite sum, write $S=\frac12+\frac24+\frac38+\frac4{16}+\cdots$. Half of it is $\frac S2=\frac14+\frac28+\frac3{16}+\cdots$. Subtract term by term, matching equal denominators: $S-\frac S2=\frac12+\frac14+\frac18+\cdots=1$. So $S=2$. The rounding up in the formula adds at most one node per height, and therefore at most $1+2+\cdots+\lfloor\log_2n\rfloor$ extra work. That grows like $(\log n)^2$, which is far below $n$.

Here is heapify on the list 9, 4, 7, 1, 2, 6. The last node with a child is at index $\lfloor6/2\rfloor-1=2$, so we start there and go back to index 0.

| index | what happens | list afterwards |
|---|---|---|
| 2 | 7 is larger than its child 6: swap | 9, 4, 6, 1, 2, 7 |
| 1 | 4 is larger than its smaller child 1: swap | 9, 1, 6, 4, 2, 7 |
| 0 | 9 swaps with 1, then with 2 | 1, 2, 6, 4, 9, 7 |

Starting from the bottom matters. A sift down is correct only when both subtrees below the node are already heaps. Going backwards guarantees this. Going forwards does not: the first step would repair the root using children that may still change.

**Heapsort** builds a max-heap and repeatedly swaps the root with the last element of the heap region and sifts down: $O(n\log n)$ worst case, in place, not stable. Its scattered memory accesses make it slower than quicksort and merge sort in practice, so it is used where the worst-case guarantee and constant memory matter (as introsort's fallback, Chapter 113).

As an example, the list 9, 4, 7, 1, 2, 6 is already a max-heap. Swap the root 9 with the last key 6, and close off the last place: 6, 4, 7, 1, 2 | 9. Sift 6 down, and the heap part becomes 7, 4, 6, 1, 2. Swap 7 with 2 and close off another place: 2, 4, 6, 1 | 7, 9. Sift down to get 6, 4, 2, 1 | 7, 9. The sorted part on the right grows by one key per round. A *max*-heap is used because the largest remaining key belongs in the last open place.

## Python's `heapq`

`heapq` operates on a plain list kept in heap order: `heappush(h, x)`, `heappop(h)`, `heapify(h)` (in place, linear time), `heappushpop(h, x)` (push then pop, faster than the two calls and returns `x` immediately if it is smaller than the root), `heapreplace(h, x)` (pop then push: the returned value may be smaller than `x`), `nsmallest(k, it)` and `nlargest(k, it)` (which use a bounded heap internally and are $`O(n\log k)`$), and `merge(*sorted_iterables)` (a lazy $k$-way merge).

The two combined operations are easy to confuse. The difference shows when the new value is the smallest of all. In this block the heap holds 3, 5 and 4, and the new value is 1.

```python
import heapq
h = [3, 5, 4]
assert heapq.heappushpop(h, 1) == 1 and h == [3, 5, 4]      # push first: 1 comes straight back
h = [3, 5, 4]
assert heapq.heapreplace(h, 1) == 3 and h == [1, 5, 4]      # pop first: 3 leaves, 1 stays
```

Use `heappushpop` when the new value has to compete with the old ones, as in top-$`k`$. Use `heapreplace` when the old root must leave in any case, for example when a list in a merge moves on to its next element.

Pitfalls, each a common interview bug:

**Min-heap only.** For a max-heap, push negated keys: `heappush(h, -x)`, and negate on pop. For tuples, negate the priority field: `(-count, item)`.

For example, pushing $-4$, $-9$ and $-7$ and then popping gives $-9$. Negate it again to get 9, the largest value. A common slip is to negate when pushing and to forget it when *comparing*: with negated keys, "the new value is larger than the root" reads `x > -h[0]`. From Python 3.14, `heapq` also has separate max-heap functions such as `heappush_max`. In an interview, negation is safer, because it works in every version.

**Tuples compare lexicographically.** `(priority, item)` compares `item` when priorities are equal. If items are not comparable (dictionaries, custom objects without `__lt__`, `None` mixed with numbers), Python raises `TypeError` at the first tie. Insert a tie-breaking counter: `(priority, next(counter), item)`, which also makes the order among equal priorities first-in-first-out (stable).

The error appears only when two priorities are equal, so a quick test with different priorities passes. This is what makes it dangerous.

```python
from itertools import count
h = [(2, {"job": "a"})]
heapq.heappush(h, (1, {"job": "b"}))              # fine: 1 and 2 already decide
try:
    heapq.heappush(h, (1, {"job": "c"})); failed = False
except TypeError:                                 # 1 == 1, so Python compares two dictionaries
    failed = True
assert failed

ticket, h = count(), []
for priority, job in ((1, "b"), (1, "c"), (0, "d")):
    heapq.heappush(h, (priority, next(ticket), {"job": job}))
assert [heapq.heappop(h)[2]["job"] for _ in range(3)] == ["d", "b", "c"]
```

**The list is not sorted.** Iterating over the heap list or reading `h[1]` as "the second smallest" is wrong; only `h[0]` is meaningful.

**`heapify` mutates its argument** and returns `None`.

**Using a heap where a deque or sorting suffices.** If priorities are only 0 and 1, a deque (0–1 BFS) is faster; if all items are known in advance and processed once in order, sorting is simpler; if only the minimum of a sliding window is needed, a monotonic deque gives $O(1)$ amortized (Chapter 112).

## Top-k selection with a bounded heap

To find the $k$ largest elements of a collection of $n$, keep a **min-heap of size $k$** containing the $k$ largest seen so far. For each new element, if the heap has fewer than $k$ elements, push it; otherwise, if it is larger than the heap's minimum (the smallest of the current top $k$), replace the minimum with it (`heappushpop` or `heapreplace`). Invariant: after processing a prefix of the input, the heap contains the $k$ largest elements of that prefix. The heap's root is then the $k$-th largest. The direction is the classic source of confusion: for the $k$ **largest**, use a **min**-heap, because the element to evict when a better one arrives is the smallest of the kept candidates.

Cost: $O(n\log k)$ time and $O(k)$ memory, and it works on **streams** (the input need not be stored) and when $k\ll n$. Alternatives: sorting, $O(n\log n)$, simplest when $n$ is small or the whole order is needed; quickselect, expected $O(n)$, best for a single query on an array that fits in memory and can be modified (Chapter 113); `heapify` the whole array and pop $k$ times, $O(n+k\log n)$.

**Kth largest element in a stream** keeps the size-$`k`$ min-heap and answers each query with the root: $O(\log k)$ per added element.

**Top $k$ frequent elements**: count with a `Counter` in $O(n)$, then select the $k$ most frequent of the $u$ distinct values with a size-$`k`$ heap ($`O(u\log k)`$), or with **bucket sort** by frequency (frequencies are between 1 and $n$, so an array of $n+1$ buckets, read from the highest, gives $`O(n)`$). Ties need a stated rule.

Take the list 4, 4, 4, 6, 6, 9 and $k=2$. The counts are 3 for the value 4, 2 for 6 and 1 for 9. With buckets, position 3 holds the value 4, position 2 holds 6 and position 1 holds 9. Read from the highest position and stop after two values: 4, 6. No sorting is needed, because a count is a small integer and can be used directly as a position.

**$K$ closest points to the origin**: compare squared distances (no square root, Chapter 106), keep a size-$`k`$ max-heap by squared distance (push negated distances), or use quickselect.

**Find $k$ pairs with the smallest sums** from two sorted arrays: the pair $(i,j)$'s successors in sum order are $(i+1,j)$ and $(i,j+1)$, so a heap initialized with $(a_i+b_0,i,0)$ for the first $k$ values of $i$, expanding $(i,j)$ to $(i,j+1)$ when popped, generates pairs in increasing order of sum with $O(k\log k)$ work. This "frontier expansion" pattern also finds the $k$-th smallest element of a sorted matrix (Chapter 113 gave the binary-search alternative).

Take $a=[1,7]$ and $b=[2,4,6]$. Think of one sorted row of sums for each element of $a$: $1+2$, $1+4$, $1+6$ in the first row and $7+2$, $7+4$, $7+6$ in the second. The heap holds one sum from each row, the first that has not been used.

| popped | pushed | heap afterwards |
|---|---|---|
| start | 3 and 9 | 3, 9 |
| 3 | 5, from the same row | 5, 9 |
| 5 | 7, from the same row | 7, 9 |
| 7 | nothing, the row is finished | 9 |

The three smallest sums are 3, 5, 7. Why can nothing be missed? Each row is sorted, so every unused sum is at least the entry of its row in the heap, and the root is the smallest of these entries. Why are $k$ rows enough? The first $k$ rows begin with $k$ sums that are at most every sum in row $k+1$. This is merging sorted lists, the next section, with rows that are computed when needed.

### Practice with a heap of size two

Read the stream 4, 1, 4, 3. Keep the two largest observations, including repeats. After the first two values the heap contains 1 and 4, with 1 at the root. The next 4 replaces 1. The final 3 cannot replace the root, which is now 4. Return 4 and 4. If the task asks for distinct values instead, the result must be 4 and 3. Ask which interpretation applies before deciding what belongs in the heap. The observation-based laboratory returns an empty list for k equal to zero and all observations if the stream ends before k items arrive.

## Multiway merge

**Merging $k$ sorted lists** with $N$ elements in total: a heap holds the current head of each list, keyed by value (with the list index as a tie-breaker, since list nodes are not comparable). Pop the smallest, append it to the output, push the next element of the same list. Each element is pushed and popped once: $O(N\log k)$. Scanning all $k$ heads at each step would cost $O(Nk)$. An alternative is divide and conquer: merge the lists in pairs, then the results in pairs, for $\log k$ rounds each touching all $N$ elements, also $O(N\log k)$, without a heap.

Merge the lists 1, 4 and 1, 3 and 2, 6, which we number 0, 1 and 2. A heap entry is (value, list number).

| popped | next from that list | heap afterwards |
|---|---|---|
| start | | (1, 0), (1, 1), (2, 2) |
| (1, 0) | 4 | (1, 1), (2, 2), (4, 0) |
| (1, 1) | 3 | (2, 2), (3, 1), (4, 0) |
| (2, 2) | 6 | (3, 1), (4, 0), (6, 2) |
| (3, 1) | none | (4, 0), (6, 2) |

Then 4 and 6 follow. The output is 1, 1, 2, 3, 4, 6. The heap never holds more than three entries, however long the lists are. This is why the method also works for files that are too large for memory.

Applications: **external sorting** (sort chunks that fit in memory, write them to disk, and merge them with a heap; each pass reads and writes every element once), merging sorted log files by timestamp, merging posting lists in search engines, and the "smallest range covering at least one element from each of $k$ lists" problem: keep one pointer per list in a heap of current values along with the current maximum; the range $[\text{heap minimum},\text{current maximum}]$ covers all lists; advance the list holding the minimum, updating the maximum, until some list is exhausted; the smallest range seen is the answer, in $O(N\log k)$.

Try the smallest range on the lists 1, 5 and 4, 8 and 3, 9. At the start the pointers are at 1, 4 and 3. The smallest is 1 and the largest is 4, so the first range is $[1,4]$ with width 3. Only moving the pointer at the *smallest* value can help: if any other pointer moves, 1 stays the lower end and the upper end cannot fall. Move from 1 to 5. The values are 5, 4, 3 and the range is $[3,5]$ with width 2. Move from 3 to 9: the range is $[4,9]$. Move from 4 to 8: the range is $[5,9]$. The first list has now no next element, so stop. The answer is $[3,5]$. The current maximum needs no second heap, because values only ever increase as the pointers move.

### Merge linked lists in pairs

Suppose each input is a sorted linked list and the inputs have disjoint nodes that the caller lets you relink. Merge adjacent pairs of lists, then pair their results, until one remains. Merging a pair means advancing one head whenever its node is appended. At every step the next value is the smaller head value, because every later value in a list is at least its head. With $k$ lists and $N$ total nodes, there are at most $\lceil\log_2 k\rceil$ rounds and each round touches at most $N$ nodes. Empty lists require no node work. The queue of list heads uses $O(k)$ references. If the caller wants the original list links preserved, create new nodes when appending.

```python
class MergeNode:
    def __init__(self, value=0, next_node=None):
        self.value = value
        self.next = next_node

def merge_linked_pair(a, b):
    head = tail = MergeNode()
    while a is not None and b is not None:
        if a.value <= b.value:
            tail.next, a = a, a.next
        else:
            tail.next, b = b, b.next
        tail = tail.next
    tail.next = a if a is not None else b
    return head.next

def merge_linked_lists(heads):
    round_heads = list(heads)
    while len(round_heads) > 1:
        round_heads = [
            merge_linked_pair(round_heads[i], round_heads[i + 1])
            if i + 1 < len(round_heads) else round_heads[i]
            for i in range(0, len(round_heads), 2)
        ]
    return round_heads[0] if round_heads else None

left_head = MergeNode(1, MergeNode(3))
right_head = MergeNode(1, MergeNode(2))
merged_head = merge_linked_lists([left_head, None, right_head])
observed_nodes = []
while merged_head is not None:
    observed_nodes.append(merged_head.value)
    merged_head = merged_head.next
assert observed_nodes == [1, 1, 2, 3]
assert merge_linked_lists([]) is None
```

## The two-heap median

To maintain the median of a stream, keep the smaller half of the elements in a **max-heap** (`low`) and the larger half in a **min-heap** (`high`), with the invariants that every element of `low` is at most every element of `high` and that the sizes differ by at most one (with `low` allowed one more). The median is the top of `low` (odd count) or the average of both tops (even count). To add $x$: push it into `low`, then move `low`'s maximum to `high` (this restores the ordering invariant, since the moved element is the largest of `low`), then, if `high` has become larger than `low`, move `high`'s minimum back. Each insertion costs $O(\log n)$, each median query $O(1)$.

Read the values 5, 2, 8, 1. The two halves after each step are:

| new value | `low` | `high` | median |
|---|---|---|---|
| 5 | 5 | empty | 5 |
| 2 | 2 | 5 | $(2+5)/2=3.5$ |
| 8 | 2, 5 | 8 | 5 |
| 1 | 1, 2 | 5, 8 | $(2+5)/2=3.5$ |

Look at the third step in detail. The value 8 is first pushed into `low`, which then holds 2 and 8. Its maximum, 8, moves to `high`, which then holds 5 and 8. Now `high` is larger than `low`, so its minimum, 5, moves back. The detour through `low` looks wasteful, but it removes a decision. We never ask to which half the new value belongs, so there is no comparison with an empty heap to get wrong.

Why it works: the ordering invariant means `low`'s maximum and `high`'s minimum are the two middle elements of the sorted order; the size invariant places them at the median positions.

**Sliding-window median** requires deleting the element that leaves the window, which heaps do not support directly. **Lazy deletion** records elements to delete in a dictionary of counts and discards them only when they reach the top of a heap; the size bookkeeping must count only valid elements. Each window step costs $O(\log n)$ amortized. A balanced tree or `SortedList` with $O(\log n)$ deletion is simpler where available (Chapter 124).

Here is a case where the leaving element cannot be removed at once. The values are 1, 5, 9, 6 and the window has length 3. After three values, `low` holds 1, 5 and `high` holds 9, so the median is 5. Now 6 arrives and 1 leaves. The value 6 is larger than the top of `low`, so it goes to `high`, which holds 6, 9. The value 1 is in `low`, but it is not at the top. We cannot reach it. So we write "delete one copy of 1" in the dictionary and reduce the *live* size of `low` from 2 to 1.

The live sizes are now 1 and 2, so 6 moves from `high` to `low`. The list for `low` contains three entries, 1, 5, 6, of which two are live, and the median of 5, 9, 6 is its top, 6. If we had balanced with `len(low)`, we would have seen two entries on each side, moved nothing, and reported 5. This is the usual bug in this problem.

## Lazy deletion and stale entries

Heaps cannot efficiently delete or update an arbitrary element. The standard workaround is to push a new entry when a priority changes and to **skip stale entries** when they are popped: an entry is stale if its priority no longer matches the authoritative value stored elsewhere (a `dist` dictionary in Dijkstra's algorithm, a "current version" counter per item, an "expiry" map in a cache, or a deletion-count dictionary). The heap may grow to the number of pushes rather than the number of live items, which costs at most a logarithmic factor in time and extra memory proportional to the updates. Forgetting the staleness check is a subtle bug: the algorithm processes outdated entries and can produce wrong answers (in Dijkstra, relaxing edges from a node with an outdated distance is harmless for correctness but wastes work; in a scheduler, executing a cancelled task is wrong).

### Recognize a stale entry after a priority returns to its old value

A scheduler inserts task A at priority 2, changes it to 5, and later changes it back to 2. The heap may contain all three entries. A check that compares only the popped priority with the current priority cannot tell the first priority-2 entry from the current one. This matters when updates join the end of the tie queue, or when an entry carries an outdated payload.

Give each push a unique ticket. Keep the current ticket in a dictionary keyed by task ID. The heap orders by priority and then ticket, with smaller numbers first. An entry can run only if its ticket is still the task's current one. When A returns to priority 2 after B arrived at that priority, the old A entry is discarded and B runs first.

```python
from heapq import heappop, heappush
from itertools import count

def run_scheduled_updates(updates):
    tickets = count()
    pending, current = [], {}
    for task, priority in updates:
        ticket = next(tickets)
        current[task] = ticket
        heappush(pending, (priority, ticket, task))
    order = []
    while pending:
        _, ticket, task = heappop(pending)
        if current.get(task) == ticket:
            order.append(task)
            del current[task]
    return order

assert run_scheduled_updates([("A", 2), ("A", 5), ("B", 2), ("A", 2)]) == ["B", "A"]
assert run_scheduled_updates([]) == []
```

Every pushed entry may eventually need one pop, so the cost depends on the number of updates as well as the number of tasks. If a long-lived queue accumulates too many obsolete entries, rebuild the heap from live tickets and include the rebuilding cost in the design.

## Event simulation and scheduling

Simulations process events in time order; a heap of (time, sequence number, event) gives the next event in $O(\log n)$.

**Meeting Rooms II with a heap**: sort meetings by start; keep a min-heap of end times of meetings in progress; for each meeting, if the earliest end is at or before its start, reuse that room (`heapreplace`); otherwise allocate a new room (push). The heap's size at the end is the number of rooms (Chapter 113 gave the sweep-line alternative). Whether a meeting ending at $t$ frees its room for one starting at $t$ is decided by `<=` versus `<`.

For the meetings 1–4, 2–5 and 4–6, the first gets a new room and the heap is 4. At time 2 the earliest end is 4, which is later, so a second room is needed and the heap is 4, 5. At time 4 the earliest end is 4, so that room is reused and its end becomes 6. Two rooms are enough. Notice that only the *earliest* end has to be examined. If the room that frees first is still busy, all others are busy too.

**Single-threaded CPU**: tasks have arrival times and durations; the CPU, when idle, takes the available task with the shortest duration (ties by index). Sort tasks by arrival; keep a heap of available tasks by (duration, index); advance time to the next arrival if the heap is empty. This is the shortest-processing-time scheduling rule, which minimizes average completion time for tasks available together (an exchange argument, Chapter 121).

```python
def cpu_order(tasks):
    """tasks[i] = (arrival, duration); returns the order in which the tasks run."""
    arrivals = sorted((a, d, i) for i, (a, d) in enumerate(tasks))
    available, order, now, p = [], [], 0, 0
    while p < len(arrivals) or available:
        if not available: now = max(now, arrivals[p][0])       # idle: jump to the next arrival
        while p < len(arrivals) and arrivals[p][0] <= now:
            _, d, i = arrivals[p]; heapq.heappush(available, (d, i)); p += 1
        d, i = heapq.heappop(available)
        now += d; order.append(i)
    return order

assert cpu_order([(1, 2), (2, 4), (3, 2), (4, 1)]) == [0, 2, 3, 1]
```

Follow the example. At time 1 only task 0 is available, and it runs until 3. By then tasks 1 and 2 have arrived, with durations 4 and 2. Task 2 is shorter and runs until 5. Meanwhile task 3 has arrived, with duration 1, so it runs next, and task 1 is last. There are two orders at work: tasks *enter* the heap by arrival time and *leave* it by duration. Putting all tasks into one heap at the start is a common mistake, because it could run a task that has not arrived yet. The program jumps over idle time. Adding 1 to the clock in a loop would be correct but slow when arrivals are far apart.

**Task scheduler** (tasks with a cooldown $n$ between identical tasks; minimize total time including idle slots): the heap simulation repeatedly runs the most frequent available tasks, putting each into a cooldown queue with its next available time. The closed form, derived from the most frequent task: if the maximum frequency is $f$ and $m$ tasks have that frequency, the answer is $\max(\text{number of tasks},\ (f-1)(n+1)+m)$, because the most frequent tasks define $f-1$ frames of length $n+1$ plus a final partial frame of length $m$, and other tasks fill idle slots or extend frames. The formula is a good example of replacing a simulation with a counting argument; the laboratory checks it against the simulation.

Two examples show the two cases. For `AAABBB` with cooldown 2, both tasks occur $f=3$ times, so $m=2$. The schedule is `A B _ A B _ A B`: two frames of length 3 and a last frame with 2 tasks, $2\cdot3+2=8$ units, two of them idle. For `AAABBBCCDD` with the same cooldown, the formula's second part is still 8, but there are 10 tasks, so the answer is 10. The extra tasks fill the idle places and then make the frames longer. For instance, `A B C D A B C D A B` has no idle place, and equal letters are four apart, which is more than enough.

**Reorganize string** (rearrange so that no two adjacent characters are equal): repeatedly place the most frequent remaining character that differs from the previous one, using a max-heap of counts and holding back the last used character for one step. It is impossible exactly when the most frequent character occurs more than $\lceil n/2\rceil$ times.

The limit $\lceil n/2\rceil$ comes from drawing the places. In a string of length 5, letters that must not touch can use at most the places 1, 3 and 5, which is three places. In `aaab` the letter `a` occurs 3 times and only 2 places are allowed, so it is impossible. For `aab`, place `a` and hold it back, place `b`, release `a` and place it: `aba`. Holding back the last letter for one step is what keeps equal letters apart.

**Huffman coding** builds an optimal prefix code: repeatedly merge the two least frequent symbols (or subtrees) into a new node with the sum of their frequencies, until one tree remains. A min-heap makes each merge $O(\log n)$, so the construction is $O(n\log n)$. Optimality follows from an exchange argument: in some optimal tree, the two least frequent symbols are siblings at the deepest level. **Connecting ropes with minimum cost** (merging costs the sum of lengths) is the same greedy.

Take four symbols that occur 5, 2, 1 and 1 times. Merge the two smallest: $1+1=2$. The weights are now 5, 2, 2. Merge $2+2=4$, which leaves 5 and 4. Merge $5+4=9$. The first symbol was merged once, so its code has one bit. The second was merged twice, and the last two three times. The codes can be `0`, `10`, `110` and `111`. The message needs $5\cdot1+2\cdot2+1\cdot3+1\cdot3=15$ bits. This is also the sum of the merged weights, $2+4+9$, because each merge adds one bit to every occurrence of the symbols below it. A code with two bits for every symbol would need 18.

In a **prefix code** no codeword is the beginning of another one. So the bits can be read from left to right without separators: `110100` can only mean `110`, `10`, `0`.

### Build a skyline when two buildings meet

A building of height $h>0$ occupies $[l,r)$. At coordinate $x$, the skyline height is the greatest height among buildings with $l\le x< r$, or zero if none are active. Sort the distinct start and end coordinates. At each coordinate, insert all starting buildings into a heap ordered by height, then remove expired buildings from the top until the remaining top is active. Expired entries farther down can stay there because they do not influence the maximum. Emit a point only when the height changes. Processing all starts and expirations at the same coordinate before emitting avoids a fictitious vertical drop between adjacent buildings of equal height.

Take the buildings $(1,5,3)$, $(3,7,5)$ and $(7,8,5)$, written as left, right, height.

| coordinate | heap, highest first | highest active | emitted |
|---|---|---|---|
| 1 | 3 until 5 | 3 | (1, 3) |
| 3 | 5 until 7; 3 until 5 | 5 | (3, 5) |
| 5 | 5 until 7; 3 until 5 (expired, but below the top) | 5 | nothing |
| 7 | 5 until 8 | 5 | nothing |
| 8 | empty | 0 | (8, 0) |

At coordinate 7 one building ends and another of the same height begins. If we removed the old one and reported before adding the new one, the output would contain a false drop to zero. At coordinate 5 an expired entry stays in the heap and does no harm.

Every building enters and leaves the heap at most once. With $n$ buildings, sorting the event coordinates and maintaining the heap take $O(n\log n)$ time and $O(n)$ space. The final right edge emits the return to ground height.

```python
from heapq import heappop, heappush

def skyline(buildings):
    starts = {}
    coordinates = set()
    for left, right, height in buildings:
        if left >= right or height <= 0:
            raise ValueError("use positive-width, positive-height buildings")
        starts.setdefault(left, []).append((-height, right))
        coordinates.update((left, right))

    active = []
    previous_height = 0
    answer = []
    for x in sorted(coordinates):
        for entry in starts.get(x, ()):
            heappush(active, entry)
        while active and active[0][1] <= x:
            heappop(active)
        height = -active[0][0] if active else 0
        if height != previous_height:
            answer.append((x, height))
            previous_height = height
    return answer

assert skyline([(0, 2, 4), (2, 3, 4)]) == [(0, 4), (3, 0)]
assert skyline([(0, 2, 4), (1, 3, 5), (1, 4, 2)]) == [(0, 4), (1, 5), (3, 2), (4, 0)]
assert skyline([]) == []
```

## Two heaps that pass items along: waiting and available

Many scheduling problems have two orders at the same time. An item first has to *become possible*, and only then do we want the *best possible* one. One heap, or a sorted list, orders the waiting items by the moment at which they become possible. A second heap orders the available items by value. Items move from the first to the second and never back. The CPU problem above was the first example. This section gives a second one, and then a different idea that also uses a heap: taking back a choice.

**Choosing projects with limited capital.** You start with a capital of $w$ and may finish at most $k$ projects, one after the other. Project $i$ needs a capital of $c_i$ to start and then adds a profit of $p_i\ge0$. The capital is not spent, only required. What is the largest final capital?

Let $w=1$, $k=2$, and let the projects be $(c,p)=(1,2)$, $(1,3)$, $(4,6)$ and $(9,20)$. With capital 1, the first two are possible. Take the larger profit, 3, and the capital becomes 4. Now the third project is possible as well. The available profits are 2 and 6. Take 6, and the capital becomes 10. The two projects are used up, so the answer is 10. The last project would now be possible, but there is no turn left.

```python
def final_capital(k, w, projects):
    waiting = sorted(projects)                    # by required capital
    available, p = [], 0                          # max-heap of profits (negated)
    for _ in range(k):
        while p < len(waiting) and waiting[p][0] <= w:
            heapq.heappush(available, -waiting[p][1]); p += 1
        if not available: break                   # nothing can be started, now or later
        w -= heapq.heappop(available)
    return w

assert final_capital(2, 1, [(1, 2), (1, 3), (4, 6), (9, 20)]) == 10
assert final_capital(3, 0, [(1, 5)]) == 0
```

*Why taking the largest available profit is right.* Suppose an optimal plan starts with another project $q$, whose profit is not larger than that of the greedy choice $g$. If $g$ is not in the plan at all, replace $q$ by $g$. If $g$ comes later in the plan, exchange the two. In both cases the first step gives at least as much capital as before. From then on the capital is never lower than in the old plan, so every later project can still be started. The final result is at least as good. Repeat the argument for the next step. Each project enters and leaves the heap at most once, so the time is $O(n\log n)$.

**Taking back a choice.** Sometimes it is not clear when a choice is made whether it was a good one. A heap can remember the choices so that the worst of them can be exchanged later. Suppose you walk along a row of buildings. To climb to a higher building you need either one ladder, which works for any height, or as many bricks as the height difference. How far can you get? Ladders should be used for the largest climbs, but we do not know which climbs are the largest until we have seen them all.

So use a ladder for every climb at first, and keep these climbs in a min-heap. When there are more climbs than ladders, take the *smallest* climb out of the heap and pay for it with bricks instead. At every moment the ladders cover the largest climbs seen so far, which is the best use for exactly this prefix of the row. When the bricks run out, no assignment could have gone further.

```python
def furthest_building(heights, bricks, ladders):
    by_ladder = []                                # min-heap: climbs covered by ladders
    for i in range(len(heights) - 1):
        climb = heights[i + 1] - heights[i]
        if climb > 0:
            heapq.heappush(by_ladder, climb)
            if len(by_ladder) > ladders:
                bricks -= heapq.heappop(by_ladder)
                if bricks < 0: return i
    return len(heights) - 1

assert furthest_building([4, 2, 7, 6, 9, 14], bricks=5, ladders=1) == 4
```

In the example the climbs are 5, 3 and 5. The first gets the ladder. At the second, the heap holds 3 and 5, so 3 is paid with bricks and 2 bricks remain. At the third, the heap holds 5 and 5. One of them must be paid with 5 bricks, which is impossible, so the walk ends at index 4. This is the bounded top-$`k`$ heap in a new role: the heap holds the $k$ largest climbs, and whatever falls out of it is paid for in another way.

## Theory of priority queues

The binary heap's bounds are proved above. An expert interviewer goes further: what the heap's arity buys, why no priority queue can make both insertion and deletion of the minimum constant time, what Fibonacci heaps achieve and why, how often a bounded top-$`k`$ heap actually changes, and why Huffman's algorithm is optimal and how close it comes to the entropy. This section answers each, with a laboratory per result.

### The arity of a heap

In a $d$-ary heap each node has $d$ children, the height is $\lceil\log_d n\rceil$, and the two sifts have different costs: sifting up compares a node only with its parent, at most $\log_dn$ comparisons, while sifting down must find the smallest of $d$ children at each level, $d-1$ comparisons, plus one with the node itself, at most $d\log_dn$ in total. Larger $d$ therefore makes insertion and decrease-key cheaper and extraction more expensive. Dijkstra's algorithm performs up to $E$ decrease-keys (or pushes) and $V$ extractions, so with a $d$-ary heap it costs $O(E\log_dV+Vd\log_dV)$, and choosing $d\approx\max(2,E/V)$ balances the terms at $O(E\log_{E/V}V)$, which is linear for dense graphs where $E=V^{1+\varepsilon}$. Four-ary heaps are also faster than binary heaps on real hardware for a different reason: the children of a node sit in one cache line.

The children of index $i$ are at $di+1,\dots,di+d$, which for $d=2$ gives the familiar rule. To see where $d\approx E/V$ comes from, set the two costs equal: $E\log_dV=Vd\log_dV$. The logarithm cancels, and $d=E/V$ remains, the average number of edges per vertex. With a million keys, a binary heap has about 20 levels and a 4-ary heap about 10. A sift up in the 4-ary heap makes at most 10 comparisons instead of 20. A sift down makes at most $4\cdot10=40$, the same as $2\cdot20$ in the binary heap. So $d=4$ gains on pushes and loses nothing on pops, at least when we count comparisons.

```python
import heapq, itertools, math, random

class t115_DaryHeap:
    def __init__(self, d):
        self.d, self.a, self.comparisons = d, [], 0
    def push(self, x):
        a = self.a
        a.append(x)
        i = len(a) - 1
        while i > 0:
            p = (i - 1) // self.d
            self.comparisons += 1
            if a[p] <= a[i]:
                break
            a[p], a[i] = a[i], a[p]
            i = p
    def pop(self):
        a = self.a
        top, last = a[0], a.pop()
        if a:
            a[0], i = last, 0
            while True:
                first = self.d * i + 1
                if first >= len(a):
                    break
                best = first
                for c in range(first + 1, min(first + self.d, len(a))):
                    self.comparisons += 1
                    if a[c] < a[best]:
                        best = c
                self.comparisons += 1
                if a[i] <= a[best]:
                    break
                a[i], a[best] = a[best], a[i]
                i = best
        return top

t115_rng = random.Random(115)
t115_n = 50_000
for t115_name, t115_pushes in (('pop-heavy: n pushes, n pops', t115_n), ('push-heavy: 8n pushes, n pops', 8 * t115_n)):
    row = []
    for d in (2, 4, 8, 16):
        h = t115_DaryHeap(d)
        for _ in range(t115_pushes):
            h.push(t115_rng.random())
        for _ in range(t115_n):
            h.pop()
        row.append(f'd={d}: {h.comparisons / (t115_pushes + t115_n):.2f}')
    print(t115_name, '| comparisons per operation |', ', '.join(row))
```

With equal numbers of pushes and pops of random keys, comparisons per operation rise with $d$ (14.3 for $d=2$, 14.6 for $d=4$, 19.5 for $d=8$, 30.0 for $d=16$), because the extractions dominate. With eight pushes per pop, $d=4$ is cheapest (5.4 against 5.9 for $d=2$), as the analysis predicts when insertions dominate. Random insertions sift up only about a constant number of levels on average, which is why the push-heavy costs are low for every $d$.

### A lower bound for priority queues

Any comparison-based priority queue can sort: insert the $n$ elements, then extract the minimum $n$ times. Sorting needs $\Omega(n\log n)$ comparisons in the worst case and on average (Chapter 108), so $n$ insertions plus $n$ extractions must cost $\Omega(n\log n)$, and the amortised cost of insert plus extract-min is $\Omega(\log n)$. A priority queue can make one of the two constant time (Fibonacci heaps make insertion $O(1)$ amortised), but not both. The same argument rules out "find the minimum and delete any element, both in constant time" for comparison-based structures, a common false claim in design interviews.

Put in numbers: sorting a million keys by comparisons needs at least $\log_2(10^6!)\approx18.5$ million comparisons in the worst case. If both operations took, say, at most 5 comparisons, a million insertions and extractions would sort with 10 million, which is impossible. The argument does not say *which* operation must be slow. An unsorted list has constant insertion and slow extraction, and a sorted list the opposite.

### Fibonacci heaps: what they achieve and why

A **Fibonacci heap** (Fredman and Tarjan, 1987) supports insertion, finding the minimum, merging two heaps and decreasing a key in $O(1)$ amortised time, and extraction of the minimum in $O(\log n)$ amortised time. With it, Dijkstra's algorithm runs in $O(E+V\log V)$ and Prim's algorithm likewise, the best comparison-based bounds for those algorithms on general graphs.

The structure is a list of heap-ordered trees, and the design is lazy. Insertion adds a one-node tree to the root list. Extraction removes the minimum root, adds its children to the root list, and then **consolidates**: it links roots of equal degree (the larger key becomes a child of the smaller) until all roots have distinct degrees. Decrease-key lowers a key and, if heap order is violated, **cuts** the node from its parent and makes it a root; to keep trees bushy, a parent that loses a second child is cut too (the **cascading cut**, tracked by a mark bit).

*Amortised analysis.* Take the potential $\Phi=t+2m$, with $t$ the number of trees and $m$ the number of marked nodes. Insertion costs $O(1)$ and raises $\Phi$ by 1. A decrease-key that triggers $c$ cascading cuts does $O(c+1)$ work; it adds $c+1$ trees and unmarks at least $c-1$ nodes while marking at most one, so $\Delta\Phi\le(c+1)+2(2-c)=5-c$, and the amortised cost is $O(1)$, because the potential released by unmarking pays for the cascade. Extraction with $D$ the maximum degree adds at most $D$ children to the root list and then performs one link per tree that disappears; the actual cost is $O(D+t)$ and afterwards at most $D+1$ trees remain, so the amortised cost is $O(D)$.

If potentials are new to you, think of $\Phi$ as a savings account. An operation that creates a tree or a mark also pays a coin or two into the account. A later expensive operation removes trees or marks and is paid from these coins. The **amortised cost** is the actual cost plus the change of the account. Since the account starts at zero and never becomes negative, the total amortised cost is at least the total actual cost.

A marked node is worth two coins for a reason. When it is cut in a cascade, one coin pays for the work of the cut, and the other is the coin that every tree in the root list must carry.

*Why the degree is logarithmic.* Let $x$ be any node and $y_1,\dots,y_k$ its children in the order they were linked to it. When $y_i$ was linked, $x$ had at least $i-1$ children, and linking only joins equal degrees, so $y_i$ had degree at least $i-1$; since then $y_i$ has lost at most one child (a second loss would have cut it), so its degree is at least $i-2$. By induction, a node of degree $k$ has a subtree of at least $F_{k+2}\ge\varphi^k$ nodes, where $F$ are the Fibonacci numbers and $\varphi=(1+\sqrt5)/2$: the subtree contains $x$, $y_1$, and subtrees of sizes at least $F_i$ for $i=2,\dots,k$, and $1+1+\sum_{i=2}^{k}F_i=F_{k+2}$. Hence $D\le\log_\varphi n\approx1.44\log_2n$, which gives the structure its name.

Write the smallest possible subtree sizes as a table. A node without children has size 1. For degree 1, the child may have degree 0, so the size is 2. For degree 2, the second child had degree at least 1 when it was linked, but may have lost one child since, so it may have size 1, and the total is 3. For degree 3, the third child still has degree at least 1, hence size at least 2: the total is $1+1+1+2=5$. For degree 4 we add a child of degree at least 2, hence size at least 3: 8. The sizes 1, 2, 3, 5, 8 are Fibonacci numbers, and they grow by a factor of about 1.618 per degree. So a node with a large degree needs exponentially many nodes below it.

*In practice.* Fibonacci heaps have large constant factors (several pointers per node, poor locality), and binary or four-ary heaps with lazy deletion are faster for Dijkstra on most real graphs. **Pairing heaps** (Fredman, Sedgewick, Sleator and Tarjan, 1986), a single heap-ordered tree with a simple two-pass merging rule, are fast in practice and achieve $O(\log n)$ amortised extraction; the exact amortised cost of their decrease-key has resisted analysis, with a lower bound of $\Omega(\log\log n)$ (Fredman, 1999) showing that it cannot be constant. A 2024 result connects the theory to practice in a different way: Haeupler, Hladík, Rozhoň, Tarjan and Tětek showed that Dijkstra's algorithm with a heap that has a "working-set" property is universally optimal, that is, optimal on every graph structure, not only in the worst case (Chapter 116).

```python
class t115_FibNode:
    __slots__ = ('key', 'item', 'parent', 'children', 'mark')
    def __init__(self, key, item):
        self.key, self.item, self.parent, self.children, self.mark = key, item, None, [], False

class t115_FibHeap:
    """Fibonacci heap with operation counts (links and cuts) and the potential t + 2m."""
    def __init__(self):
        self.roots, self.min, self.size, self.links, self.cuts, self.max_degree = [], None, 0, 0, 0, 0
    def push(self, key, item):
        node = t115_FibNode(key, item)
        self.roots.append(node)
        if self.min is None or key < self.min.key:
            self.min = node
        self.size += 1
        return node
    def pop(self):
        z = self.min
        for c in z.children:
            c.parent, c.mark = None, False
            self.roots.append(c)
        self.roots.remove(z)
        self.size -= 1
        by_degree = {}
        for node in self.roots:                       # consolidate: link trees of equal degree
            while len(node.children) in by_degree:
                other = by_degree.pop(len(node.children))
                if other.key < node.key:
                    node, other = other, node
                other.parent = node
                node.children.append(other)
                self.links += 1
            by_degree[len(node.children)] = node
        self.roots = list(by_degree.values())
        self.max_degree = max([self.max_degree] + list(by_degree))
        self.min = min(self.roots, key=lambda r: r.key) if self.roots else None
        return z.key, z.item
    def decrease(self, node, key):
        node.key = key
        parent = node.parent
        if parent is not None and key < parent.key:
            self._cut(node)
            while parent.parent is not None and parent.mark:   # cascading cuts
                grand = parent.parent
                self._cut(parent)
                parent = grand
            if parent.parent is not None:
                parent.mark = True
        if key < self.min.key:
            self.min = node
    def _cut(self, node):
        node.parent.children.remove(node)
        node.parent, node.mark = None, False
        self.roots.append(node)
        self.cuts += 1

def t115_dijkstra_fib(adj, source):
    heap, handle, dist = t115_FibHeap(), {}, {}
    for v in adj:
        handle[v] = heap.push(0 if v == source else math.inf, v)
    while heap.size:
        d, u = heap.pop()
        if d == math.inf:
            break
        dist[u] = d
        for v, w in adj[u]:
            if v not in dist and d + w < handle[v].key:
                heap.decrease(handle[v], d + w)
    return dist, heap

def t115_dijkstra_heapq(adj, source):
    dist, pq = {}, [(0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if u in dist:
            continue
        dist[u] = d
        for v, w in adj[u]:
            if v not in dist:
                heapq.heappush(pq, (d + w, v))
    return dist

t115_phi = (1 + 5 ** 0.5) / 2
for t115_V, t115_E in ((2000, 20000), (5000, 100000)):
    adj = {v: [] for v in range(t115_V)}
    for _ in range(t115_E):
        u, v = t115_rng.randrange(t115_V), t115_rng.randrange(t115_V)
        adj[u].append((v, t115_rng.randint(1, 1000)))
    dist, heap = t115_dijkstra_fib(adj, 0)
    assert dist == t115_dijkstra_heapq(adj, 0)
    print(f'V={t115_V}, E={t115_E}: links {heap.links}, cuts {heap.cuts}, '
          f'max degree {heap.max_degree} (log_phi V = {math.log(t115_V, t115_phi):.1f})')
```

The Fibonacci-heap Dijkstra agrees with a `heapq` implementation on both random graphs. The maximum degree reached was 11 and 12, below the bound $\log_\varphi V$ (15.8 and 17.7). The work is dominated by links (18,874 and 52,371) with comparatively few cuts (2,525 and 7,649), and the number of links is bounded by the number of trees ever created, which the potential argument charges to insertions and cuts.

### How often does a top-$`k`$ heap change?

The bounded heap of the earlier section costs $O(n\log k)$ in the worst case. On input in random order it is much cheaper, because late elements rarely enter. The $t$-th element ($t>k$) replaces the heap's minimum exactly when it is among the $k$ largest of the first $t$ elements, which for a uniformly random order has probability $k/t$. By linearity of expectation, the expected number of replacements is

Why $k/t$? In a random order, every one of the first $t$ elements is equally likely to be the one that came last. Exactly $k$ of these $t$ elements belong to the $k$ largest. So the last one belongs to them with probability $k/t$. For $k=1$ and four elements, the expected number of new records after the first element is $\frac12+\frac13+\frac14=\frac{13}{12}$, about one. For $k=10$ and $n=10^6$, the sum is about $10\ln(10^5)\approx115$. Only about 115 of a million elements touch the heap. All others are rejected after one comparison with the root.

```math
\sum_{t=k+1}^{n}\frac kt=k(H_n-H_k)\approx k\ln\frac nk,
```

where $H_m=1+\frac12+\cdots+\frac1m\approx\ln m+0.577$ is the harmonic number. So the expected running time is $O(n+k\log k\cdot\log(n/k))$: linear in $n$ for fixed $k$. On increasing input every element replaces the minimum and the worst case is reached; on decreasing input none does. The same calculation (with $k=1$) gives the expected number of times the running maximum changes, $H_n-1\approx\ln n$, the "records" of Chapter 109.

```python
def t115_topk_replacements(stream, k):
    heap, replacements = [], 0
    for x in stream:
        if len(heap) < k:
            heapq.heappush(heap, x)
        elif x > heap[0]:
            heapq.heapreplace(heap, x)
            replacements += 1
    return replacements

t115_n = 100_000
for t115_k in (10, 100, 1000):
    trials = [t115_topk_replacements([t115_rng.random() for _ in range(t115_n)], t115_k) for _ in range(5)]
    predicted = t115_k * (sum(1 / t for t in range(t115_k + 1, t115_n + 1)))
    print(f'k={t115_k:5d}: mean replacements {sum(trials) / 5:,.0f}, k(H_n - H_k) = {predicted:,.0f}; '
          f'increasing input: {t115_topk_replacements(range(t115_n), t115_k):,}')
```

On 100,000 random values, the mean replacement counts (91, 704 and 4,641 for $k=10$, 100 and 1,000) match $k(H_n-H_k)$ (92, 690 and 4,605), while increasing input forces $n-k$ replacements.

### Huffman coding: optimality and the entropy bounds

**Optimality.** Let the symbols have frequencies $f_1\le f_2\le\dots\le f_n$. The cost of a prefix code is $L=\sum_if_i\ell_i$, where $\ell_i$ is the depth of symbol $i$ in the code tree. Two lemmas give the proof.

*Lemma 1 (exchange).* Some optimal tree has symbols 1 and 2 as siblings at the maximum depth. In an optimal tree, every internal node has two children (otherwise contracting a one-child node shortens codes), so the deepest level contains two sibling leaves $a$ and $b$. Swapping symbol 1 with $a$ changes the cost by $(f_a-f_1)(\ell_1-\ell_a)\le0$, because $f_1\le f_a$ and $\ell_1\le\ell_a$; similarly for symbol 2 and $b$. The result is still optimal.

*Lemma 2 (reduction).* Replace symbols 1 and 2 by one symbol of frequency $f_1+f_2$. Any tree $T'$ for the reduced alphabet becomes a tree $T$ for the original by splitting that leaf into two children, and $L(T)=L(T')+f_1+f_2$, because both symbols are one level deeper than their merged leaf. The correspondence goes both ways for trees in which 1 and 2 are siblings. So minimising $L(T)$ over such trees is minimising $L(T')$, and by Lemma 1 the restriction loses nothing.

Huffman's algorithm merges the two least frequent symbols and recurses on the reduced alphabet, so by induction on $n$ it is optimal. $\square$

The first lemma can be read as a trade. Suppose a symbol that occurs 10 times sits at depth 3, and one that occurs 2 times at depth 1. Together they cost $30+2=32$ bits. After exchanging them, they cost $10+6=16$. Moving the frequent symbol up never costs more than moving the rare one down.

**Entropy bounds.** With probabilities $p_i=f_i/\sum_jf_j$ and entropy $H=-\sum_ip_i\log_2p_i$, every prefix code has average length $\bar L=\sum_ip_i\ell_i\ge H$, and Huffman's code has $\bar L< H+1$. The lower bound: the lengths of a prefix code satisfy Kraft's inequality $\sum_i2^{-\ell_i}\le1$ (Chapter 108), and Gibbs' inequality, $\sum_ip_i\log_2(p_i/q_i)\ge0$ for any sub-probability vector $q$, applied to $q_i=2^{-\ell_i}$, gives $\sum_ip_i\ell_i\ge-\sum_ip_i\log_2p_i$. The upper bound: the lengths $\ell_i=\lceil\log_2(1/p_i)\rceil$ satisfy Kraft's inequality (since $2^{-\ell_i}\le p_i$), so a prefix code with these lengths exists (the Shannon code), and its average length is less than $\sum_ip_i(\log_2(1/p_i)+1)=H+1$; Huffman's code is optimal, so it is no longer. The extra bit per symbol is unavoidable for single-symbol codes on skewed distributions (a two-symbol alphabet needs one bit per symbol however small $H$ is), which is why arithmetic coding and asymmetric numeral systems, which code sequences rather than symbols, approach $H$ arbitrarily closely.

Check the bounds on the example with frequencies 5, 2, 1, 1. The average length is $15/9\approx1.667$ bits. The entropy is $H=\frac59\log_2\frac95+\frac29\log_2\frac92+2\cdot\frac19\log_29\approx0.471+0.482+0.704=1.658$ bits. So Huffman's code is above the entropy by less than 0.01 bit. Kraft's sum for the lengths 1, 2, 3, 3 is $\frac12+\frac14+\frac18+\frac18=1$, so no codeword could be made shorter without lengthening another. Now take two symbols with probabilities 0.99 and 0.01. The entropy is about 0.08 bits, but each symbol needs at least one whole bit. This is the case in which coding single symbols is wasteful.

```python
def t115_huffman_lengths(freqs):
    counter = itertools.count()
    heap = [(f, next(counter), [i]) for i, f in enumerate(freqs)]
    heapq.heapify(heap)
    lengths = [0] * len(freqs)
    while len(heap) > 1:
        f1, _, s1 = heapq.heappop(heap)
        f2, _, s2 = heapq.heappop(heap)
        for i in s1 + s2:
            lengths[i] += 1                     # every merge pushes its leaves one level deeper
        heapq.heappush(heap, (f1 + f2, next(counter), s1 + s2))
    return lengths

def t115_best_prefix_code(freqs):
    """Exhaustive search over codeword lengths satisfying Kraft's inequality."""
    n, best = len(freqs), math.inf
    for lengths in itertools.product(range(1, n), repeat=n):
        if sum(2.0 ** -l for l in lengths) <= 1:
            best = min(best, sum(f * l for f, l in zip(freqs, lengths)))
    return best

for _ in range(30):
    n = t115_rng.randint(2, 6)
    freqs = [t115_rng.randint(1, 30) for _ in range(n)]
    huff = sum(f * l for f, l in zip(freqs, t115_huffman_lengths(freqs)))
    assert huff == t115_best_prefix_code(freqs)
print('Huffman cost equals the exhaustive optimum on 30 random alphabets of up to 6 symbols')
for _ in range(3):
    freqs = [t115_rng.expovariate(1) ** 3 for _ in range(200)]
    total = sum(freqs)
    p = [f / total for f in freqs]
    H = -sum(q * math.log2(q) for q in p)
    L = sum(q * l for q, l in zip(p, t115_huffman_lengths(freqs)))
    assert H <= L < H + 1
    print(f'200 symbols: entropy {H:.4f} bits, Huffman average length {L:.4f} bits')
```

On 30 random alphabets of up to six symbols, the Huffman cost equals the minimum of $\sum_if_i\ell_i$ over all integer length vectors satisfying Kraft's inequality, found by exhaustive search. On three 200-symbol distributions, the Huffman average length exceeds the entropy by 0.030 to 0.045 bits, inside the proven interval $[H,H+1)$ and close to its lower end, as is typical when no symbol is very probable.

## Heaps compared with other structures

| Need | Best structure | Costs |
|---|---|---|
| repeated minimum with insertions | binary heap | push and pop $O(\log n)$, peek $O(1)$ |
| minimum and maximum, arbitrary deletion, predecessor and successor | balanced BST or sorted list (Chapter 124) | $O(\log n)$ each |
| $k$-th element once, array in memory | quickselect | expected $O(n)$ |
| top $k$ of a stream | size-$`k`$ heap | $O(n\log k)$ time, $O(k)$ memory |
| all elements in order, once | sorting | $O(n\log n)$ |
| minimum of a sliding window | monotonic deque (Chapter 112) | $O(1)$ amortized |
| priorities in a small integer range | bucket queue (array of lists) | $O(1)$ per operation plus scanning |
| shortest paths with 0/1 weights | deque (0–1 BFS, Chapter 116) | $O(V+E)$ |

Heaps appear constantly with greedy algorithms (Chapter 121), because a greedy algorithm repeatedly takes the best available option, and "best available" in a changing set is exactly what a priority queue provides: Dijkstra's and Prim's algorithms (Chapters 116 and 117), Huffman coding, interval scheduling variants, and the scheduling problems above.

## Implementation laboratory

The laboratory implements a binary heap from scratch and checks it against `heapq`, counts the work of heapify against repeated insertion, and tests the heap patterns of the chapter against brute force.

```python
import heapq, random, itertools, statistics
from collections import Counter, deque

rng = random.Random(115)

class MinHeap:
    def __init__(self, items=()):
        self.a = list(items); self.swaps = 0
        for i in range(len(self.a) // 2 - 1, -1, -1):     # heapify: sift down internal nodes, bottom-up
            self._down(i)
    def _up(self, i):
        a = self.a
        while i > 0:
            p = (i - 1) // 2
            if a[i] < a[p]:
                a[i], a[p] = a[p], a[i]; self.swaps += 1; i = p
            else:
                break
    def _down(self, i):
        a, n = self.a, len(self.a)
        while True:
            l, r, smallest = 2 * i + 1, 2 * i + 2, i
            if l < n and a[l] < a[smallest]: smallest = l
            if r < n and a[r] < a[smallest]: smallest = r
            if smallest == i:
                return
            a[i], a[smallest] = a[smallest], a[i]; self.swaps += 1; i = smallest
    def push(self, x):
        self.a.append(x); self._up(len(self.a) - 1)
    def pop(self):
        a = self.a; top = a[0]; last = a.pop()
        if a:
            a[0] = last; self._down(0)
        return top
    def __len__(self): return len(self.a)

def is_heap(a):
    return all(a[(i - 1) // 2] <= a[i] for i in range(1, len(a)))

for _ in range(500):
    xs = [rng.randint(0, 50) for _ in range(rng.randint(0, 30))]
    h = MinHeap(xs); assert is_heap(h.a)
    ops_ref = xs[:]; heapq.heapify(ops_ref)
    for _ in range(20):
        if h.a and rng.random() < 0.5:
            assert h.pop() == heapq.heappop(ops_ref)
        else:
            v = rng.randint(0, 50); h.push(v); heapq.heappush(ops_ref, v)
        assert is_heap(h.a)
    assert sorted(h.a) == sorted(ops_ref)

# Work of heapify versus n insertions, on worst-case (descending) input.
for n in [1_000, 10_000, 100_000]:
    data = list(range(n, 0, -1))
    built = MinHeap(data)
    inserted = MinHeap()
    for x in data:
        inserted.push(x)
    print(f"n={n:>7}: heapify swaps {built.swaps:>8,} ({built.swaps/n:.2f} per element); "
          f"insert one-by-one swaps {inserted.swaps:>9,} ({inserted.swaps/n:.2f} per element)")

# Top-k with a bounded min-heap, and k-th largest in a stream.
def top_k(stream, k):
    if k < 0:
        raise ValueError("k cannot be negative")
    if k == 0:
        return []
    heap = []
    for x in stream:
        if len(heap) < k:
            heapq.heappush(heap, x)
        elif x > heap[0]:
            heapq.heapreplace(heap, x)
    return sorted(heap, reverse=True)
for _ in range(500):
    xs = [rng.randint(-20, 20) for _ in range(rng.randint(1, 30))]; k = rng.randint(1, len(xs))
    assert top_k(iter(xs), k) == sorted(xs, reverse=True)[:k]

assert top_k(iter([1]), 0) == []
assert top_k(iter([]), 5) == []
assert top_k(iter([2, 1, 2]), 5) == [2, 2, 1]

def top_k_frequent(nums, k):
    if k < 0:
        raise ValueError("k cannot be negative")
    if k == 0:
        return []
    counts = Counter(nums); buckets = [[] for _ in range(len(nums) + 1)]
    for v, c in counts.items():
        buckets[c].append(v)
    out = []
    for c in range(len(nums), 0, -1):
        for v in sorted(buckets[c]):                     # tie rule: smaller value first
            out.append(v)
            if len(out) == k:
                return out
    return out
for _ in range(500):
    xs = [rng.randint(0, 6) for _ in range(rng.randint(1, 20))]; k = rng.randint(1, len(set(xs)))
    expected = [v for v, _ in sorted(Counter(xs).items(), key=lambda t: (-t[1], t[0]))[:k]]
    assert top_k_frequent(xs, k) == expected
assert top_k_frequent([7, 7], 0) == []
assert top_k_frequent([2, 1, 2, 1], 3) == [1, 2]

def k_smallest_pairs(a, b, k):
    if not a or not b:
        return []
    heap = [(a[i] + b[0], i, 0) for i in range(min(k, len(a)))]; heapq.heapify(heap); out = []
    while heap and len(out) < k:
        s, i, j = heapq.heappop(heap); out.append(s)
        if j + 1 < len(b):
            heapq.heappush(heap, (a[i] + b[j + 1], i, j + 1))
    return out
for _ in range(500):
    a = sorted(rng.randint(0, 9) for _ in range(rng.randint(0, 6)))
    b = sorted(rng.randint(0, 9) for _ in range(rng.randint(0, 6))); k = rng.randint(1, 10)
    assert k_smallest_pairs(a, b, k) == sorted(x + y for x in a for y in b)[:k]

# k-way merge and smallest covering range.
def merge_k(lists):
    heap = [(lst[0], i, 0) for i, lst in enumerate(lists) if lst]; heapq.heapify(heap); out = []
    while heap:
        v, i, j = heapq.heappop(heap); out.append(v)
        if j + 1 < len(lists[i]):
            heapq.heappush(heap, (lists[i][j + 1], i, j + 1))
    return out
def smallest_range(lists):
    heap = [(lst[0], i, 0) for i, lst in enumerate(lists)]; heapq.heapify(heap)
    hi = max(v for v, _, _ in heap); best = (heap[0][0], hi)
    while True:
        lo, i, j = heapq.heappop(heap)
        if hi - lo < best[1] - best[0]:
            best = (lo, hi)
        if j + 1 == len(lists[i]):
            return best
        nxt = lists[i][j + 1]; hi = max(hi, nxt); heapq.heappush(heap, (nxt, i, j + 1))
for _ in range(400):
    lists = [sorted(rng.randint(0, 20) for _ in range(rng.randint(0, 5))) for _ in range(rng.randint(1, 5))]
    assert merge_k(lists) == sorted(itertools.chain(*lists))
    nonempty = [l for l in lists if l]
    if nonempty:
        lo, hi = smallest_range(nonempty)
        width = min(max(c) - min(c) for c in itertools.product(*nonempty))
        assert hi - lo == width and all(any(lo <= x <= hi for x in l) for l in nonempty)

# Two-heap running median.
class RunningMedian:
    def __init__(self):
        self.low, self.high = [], []                 # low: max-heap via negation; high: min-heap
    def add(self, x):
        heapq.heappush(self.low, -x)
        heapq.heappush(self.high, -heapq.heappop(self.low))
        if len(self.high) > len(self.low):
            heapq.heappush(self.low, -heapq.heappop(self.high))
    def median(self):
        if len(self.low) > len(self.high):
            return -self.low[0]
        return (-self.low[0] + self.high[0]) / 2
for _ in range(300):
    rm, seen = RunningMedian(), []
    for _ in range(rng.randint(1, 25)):
        x = rng.randint(-10, 10); rm.add(x); seen.append(x)
        assert rm.median() == statistics.median(seen)

# Sliding-window median with lazy deletion.
def sliding_median(nums, k):
    low, high, delayed, out = [], [], Counter(), []
    low_size = high_size = 0
    def prune(heap, sign):
        while heap and delayed[sign * heap[0]]:
            delayed[sign * heap[0]] -= 1; heapq.heappop(heap)
    def balance():
        nonlocal low_size, high_size
        if low_size > high_size + 1:
            heapq.heappush(high, -heapq.heappop(low)); low_size -= 1; high_size += 1; prune(low, -1)
        elif low_size < high_size:
            heapq.heappush(low, -heapq.heappop(high)); high_size -= 1; low_size += 1; prune(high, 1)
    for i, x in enumerate(nums):
        if not low or x <= -low[0]:
            heapq.heappush(low, -x); low_size += 1
        else:
            heapq.heappush(high, x); high_size += 1
        balance()
        if i >= k:
            old = nums[i - k]; delayed[old] += 1
            if old <= -low[0]:
                low_size -= 1
                if old == -low[0]: prune(low, -1)
            else:
                high_size -= 1
                if old == high[0]: prune(high, 1)
            balance()
        if i >= k - 1:
            out.append(-low[0] if k % 2 else (-low[0] + high[0]) / 2)
    return out
for _ in range(400):
    nums = [rng.randint(0, 9) for _ in range(rng.randint(1, 15))]; k = rng.randint(1, len(nums))
    assert sliding_median(nums, k) == [statistics.median(nums[i:i + k]) for i in range(len(nums) - k + 1)]

# Task scheduler: formula versus simulation.
def task_time_formula(tasks, n):
    counts = Counter(tasks); f = max(counts.values()); m = sum(c == f for c in counts.values())
    return max(len(tasks), (f - 1) * (n + 1) + m)
def task_time_simulation(tasks, n):
    heap = [-c for c in Counter(tasks).values()]; heapq.heapify(heap)
    cooling, t = deque(), 0                          # (time available, negative remaining count)
    while heap or cooling:
        t += 1
        if heap:
            c = heapq.heappop(heap) + 1
            if c:
                cooling.append((t + n, c))
        if cooling and cooling[0][0] == t:
            heapq.heappush(heap, cooling.popleft()[1])
    return t
for _ in range(500):
    tasks = [rng.choice("ABCD") for _ in range(rng.randint(1, 12))]; n = rng.randint(0, 3)
    assert task_time_formula(tasks, n) == task_time_simulation(tasks, n)

def reorganize(s):
    heap = [(-c, ch) for ch, c in Counter(s).items()]; heapq.heapify(heap)
    out, held = [], None
    while heap:
        c, ch = heapq.heappop(heap); out.append(ch)
        if held:
            heapq.heappush(heap, held)
        held = (c + 1, ch) if c + 1 < 0 else None
    return "".join(out) if len(out) == len(s) else ""
for _ in range(500):
    s = "".join(rng.choice("aab c"[:3]) for _ in range(rng.randint(1, 9)))
    r = reorganize(s)
    possible = max(Counter(s).values()) <= (len(s) + 1) // 2
    assert (r != "") == possible
    if r:
        assert sorted(r) == sorted(s) and all(x != y for x, y in zip(r, r[1:]))

def huffman_cost(freqs):
    heap = list(freqs); heapq.heapify(heap); cost = 0
    while len(heap) > 1:
        a, b = heapq.heappop(heap), heapq.heappop(heap); cost += a + b; heapq.heappush(heap, a + b)
    return cost
def brute_merge_cost(freqs):
    if len(freqs) <= 1:
        return 0
    return min(freqs[i] + freqs[j] + brute_merge_cost([f for k, f in enumerate(freqs) if k not in (i, j)] + [freqs[i] + freqs[j]])
               for i in range(len(freqs)) for j in range(i + 1, len(freqs)))
for _ in range(150):
    fr = [rng.randint(1, 9) for _ in range(rng.randint(1, 6))]
    assert huffman_cost(fr) == brute_merge_cost(fr)
print("heap, top-k, merge, median, scheduling and Huffman checks pass")
```

In the recorded run the hand-written heap agrees with `heapq` under random operation sequences and preserves the heap property after every operation. On descending input (the worst case for a min-heap), heapify performed about one swap per element at every size (0.99 to 1.00; for this input the count is close to the bound implied by $\sum_h h/2^{h+1}=1$), while inserting one element at a time performed a number of swaps per element that grows like $\log_2 n$ (about 8 at $n=1{,}000$ and 15 at $n=100{,}000$, as printed by the run), confirming the $O(n)$ versus $O(n\log n)$ analysis. All pattern implementations agree with brute force: bounded top-$`k`$, bucket-sorted top-$`k`$ frequent with a fixed tie rule, frontier expansion for the smallest pair sums, $k$-way merging, the smallest covering range (checked against all combinations of one element per list), the two-heap running median, the sliding-window median with lazy deletion, the task-scheduler formula against simulation, string reorganization including the impossibility condition, and Huffman's greedy merge cost against exhaustive search over merge orders.

## Interview questions with model answers

**"Why is heap construction $O(n)$?"** Bottom-up sift-down costs each node its height; there are about $n/2^{h+1}$ nodes of height $h$, and $\sum_h h\thinspace n/2^{h+1}=O(n)$.

**"To find the $k$ largest elements, min-heap or max-heap?"** A min-heap of size $k$: its root is the smallest of the current top $k$ and is evicted when a larger element arrives. $O(n\log k)$ time, $O(k)$ memory.

**"Why does `heapq` raise `TypeError` with `(priority, node)` tuples?"** Equal priorities make Python compare the nodes, which are not orderable. Add a counter: `(priority, next(counter), node)`.

**"How do you update a priority in a heap that does not support decrease-key?"** Push a new entry with the new priority and skip stale entries when popped, checking against an authoritative record.

**"Heap or balanced tree?"** A heap if only the minimum (or maximum) is needed; a balanced tree (or sorted list) if arbitrary deletion, both extremes, or order queries (predecessor, rank) are needed.

## Hard interview questions with worked answers

**Q1. "Design a data structure for the median of a stream where elements can also be removed by value."** Two heaps with lazy deletion (a dictionary of pending deletions, valid-size counters, pruning when a deleted element reaches a top, and rebalancing by valid sizes), $O(\log n)$ amortized per operation; or an order-statistic tree or `SortedList` with $O(\log n)$ insertion, deletion and rank access, which is simpler to get right.

**Q2. "You receive $10^{10}$ numbers on a stream and must report the $10^6$ largest at the end, with memory for $2\times10^6$ numbers."** A size-$`10^6`$ min-heap: $O(N\log k)$ time with $N=10^{10}$ and $\log k\approx20$, about $2\times10^{11}$ elementary operations, which is too slow in Python but feasible in a compiled language, especially since most elements are rejected after a single comparison with the heap's minimum once the heap holds large values (for random input, the expected number of insertions is about $k\ln(N/k)$, far less than $N$). An alternative with better constants keeps an unsorted buffer of size $2k$ and, when it fills, runs quickselect to keep the top $k$: $O(N)$ amortized.

**Q3. "Merge $k$ sorted files that do not fit in memory into one sorted file. Analyse the input–output cost."** Read a block from each file into memory, merge with a heap of current heads, write output blocks; each element is read once and written once, so the cost is $O(N)$ input–output plus $O(N\log k)$ comparisons. If $k$ exceeds the number of input buffers that fit in memory, merge in several passes of fan-in $k'$ (about $\log_{k'}k$ passes), the standard external merge sort analysis (Chapter 127).

## Exercises

**Exercise 115.1.** Show that the second-largest element of a max-heap is one of the root's children, and that the third-largest is within the first three levels.

*Solution.* Every element other than the root is at most its parent, so the largest element below the root is at most the root and is the largest among the root's descendants; any element below a child is at most that child, so the maximum of everything except the root is attained at a child. The third-largest is either the other child of the root or a child of the second-largest, so it lies within depth 2.

**Exercise 115.2.** Implement "last stone weight": repeatedly smash the two heaviest stones; if they differ, the difference remains. Return the final weight (or 0).

*Solution.*

```python
def last_stone(stones):
    h = [-s for s in stones]; heapq.heapify(h)
    while len(h) > 1:
        a, b = -heapq.heappop(h), -heapq.heappop(h)
        if a != b:
            heapq.heappush(h, -(a - b))
    return -h[0] if h else 0
assert last_stone([2, 7, 4, 1, 8, 1]) == 1 and last_stone([1, 1]) == 0
```

**Exercise 115.3.** Explain why Meeting Rooms II with a heap is correct: why is the heap size at the end the minimum number of rooms?

*Solution.* Processing meetings by start time, the heap holds the end times of rooms whose last meeting may still be running; a new meeting reuses the room that frees earliest if it is free, otherwise needs a new room. A new room is allocated only when every existing room is busy at the new meeting's start, i.e. when the new meeting overlaps one meeting in each existing room; at that moment, the number of simultaneous meetings equals the number of rooms, so no schedule can use fewer. The heap's size is never reduced, so it equals the maximum overlap.

**Exercise 115.4.** Find the $k$-th smallest element in the union of $m$ sorted lists without merging them all.

*Solution.* A min-heap seeded with the first element of each list; pop $k$ times, pushing the successor of each popped element from its list. $O(m+k\log m)$. When $k$ is large and the values are integers in a known range, binary search on the value with a count of elements $\le x$ per list (binary search in each list) costs $O(m\log n\log W)$ and does not depend on $k$.

```python
import heapq, random

def kth_of_lists(lists, k):
    heap = [(l[0], i, 0) for i, l in enumerate(lists) if l]; heapq.heapify(heap)
    for _ in range(k - 1):
        _, i, j = heapq.heappop(heap)
        if j + 1 < len(lists[i]): heapq.heappush(heap, (lists[i][j + 1], i, j + 1))
    return heap[0][0]

r = random.Random(1154)
for _ in range(300):
    lists = [sorted(r.randint(0, 30) for _ in range(r.randint(0, 6))) for _ in range(r.randint(1, 4))]
    allv = sorted(x for l in lists for x in l)
    if allv:
        k = r.randint(1, len(allv)); assert kth_of_lists(lists, k) == allv[k - 1]
```

**Exercise 115.5.** Rearrange a string so that no two adjacent characters are equal, or report that it is impossible.

*Solution.* Impossible exactly when some character occurs more than $\lceil n/2\rceil$ times (it would need more slots than the alternate positions provide). Otherwise, greedily place the most frequent remaining character that differs from the previous one, using a max-heap of counts: pop the top; if it equals the previous character, pop the next one instead and push the first back. A simpler construction sorts characters by frequency and fills even indices, then odd ones. $O(n\log\sigma)$.

```python
from collections import Counter
def reorganize(s):
    heap = [(-c, ch) for ch, c in Counter(s).items()]; heapq.heapify(heap); out = []
    while heap:
        c, ch = heapq.heappop(heap)
        if out and out[-1] == ch:
            if not heap: return ""
            c2, ch2 = heapq.heappop(heap); out.append(ch2)
            if c2 + 1: heapq.heappush(heap, (c2 + 1, ch2))
            heapq.heappush(heap, (c, ch))
        else:
            out.append(ch)
            if c + 1: heapq.heappush(heap, (c + 1, ch))
    return "".join(out)

for _ in range(400):
    s = "".join(r.choice("aab") for _ in range(r.randint(1, 10)))
    t = reorganize(s); possible = max(Counter(s).values()) <= (len(s) + 1) // 2
    assert (t != "") == possible
    if t: assert sorted(t) == sorted(s) and all(t[i] != t[i - 1] for i in range(1, len(t)))
```

**Exercise 115.6.** Given tasks with cooldown $n$ (the same task must be separated by at least $n$ intervals), find the minimum number of intervals to run them all, idle intervals allowed.

*Solution.* Let $f$ be the maximum frequency and $c$ the number of tasks with that frequency. The most frequent tasks force $f-1$ blocks of length $n+1$ followed by a final block of $c$ tasks, giving the lower bound $(f-1)(n+1)+c$; the total number of tasks is another lower bound. Filling the blocks greedily with the other tasks achieves the larger of the two, so the answer is $\max(\text{len(tasks)},(f-1)(n+1)+c)$. A heap simulation gives the same result and the schedule itself.

```python
def least_interval(tasks, n):
    cnt = Counter(tasks); f = max(cnt.values()); c = sum(1 for v in cnt.values() if v == f)
    return max(len(tasks), (f - 1) * (n + 1) + c)

def simulate_schedule(tasks, n):
    cnt = Counter(tasks); last = {}; t = 0
    while cnt:
        ready = [x for x in cnt if t - last.get(x, -10**9) > n]
        if ready:
            x = max(ready, key=lambda y: (cnt[y], y)); cnt[x] -= 1; last[x] = t
            if not cnt[x]: del cnt[x]
        t += 1
    return t
for _ in range(400):
    tasks = [r.choice("ABCD") for _ in range(r.randint(1, 12))]; n = r.randint(0, 3)
    assert least_interval(tasks, n) == simulate_schedule(tasks, n)
```

**Exercise 115.7.** Maintain the median of a stream with `add` and `median` in $O(\log n)$ and $O(1)$, and prove that the two-heap invariant gives the median.

*Solution.* A max-heap `low` and a min-heap `high` with every element of `low` at most every element of `high`, and sizes equal or `low` larger by one. Then the elements of `low` are exactly the $\lceil n/2\rceil$ smallest, so the median is the top of `low` (odd $n$) or the average of the two tops (even $n$). To add, push to `low`, move `low`'s top to `high` (restoring the order invariant), and if `high` became larger, move its top back (restoring the size invariant). Each step is a constant number of heap operations.

```python
class StreamMedian:
    def __init__(self): self.low, self.high = [], []
    def add(self, x):
        heapq.heappush(self.low, -x); heapq.heappush(self.high, -heapq.heappop(self.low))
        if len(self.high) > len(self.low): heapq.heappush(self.low, -heapq.heappop(self.high))
    def median(self):
        return float(-self.low[0]) if len(self.low) > len(self.high) else (-self.low[0] + self.high[0]) / 2
for _ in range(200):
    sm, seen = StreamMedian(), []
    for _ in range(30):
        x = r.randint(-20, 20); sm.add(x); seen.append(x); s = sorted(seen); n = len(s)
        assert sm.median() == (float(s[n // 2]) if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2)
```

**Exercise 115.8.** Find the $k$ points closest to the origin among $n$ points, and compare a size-$`k`$ max-heap with quickselect.

*Solution.* A max-heap of size $k$ keyed by squared distance keeps the $k$ best seen so far: $O(n\log k)$ time and $O(k)$ memory, and it works on a stream. Quickselect partitions around random pivots and finds the $k$ closest in expected $O(n)$ time, but needs all points in memory and has a quadratic worst case without randomization. Squared distances avoid square roots and stay exact with integer coordinates.

```python
def k_closest_points(pts, k):
    heap = []
    for x, y in pts:
        d = x * x + y * y
        if len(heap) < k: heapq.heappush(heap, (-d, x, y))
        elif -heap[0][0] > d: heapq.heapreplace(heap, (-d, x, y))
    return sorted(x * x + y * y for _, x, y in heap)
for _ in range(300):
    pts = [(r.randint(-9, 9), r.randint(-9, 9)) for _ in range(r.randint(1, 15))]; k = r.randint(1, len(pts))
    assert k_closest_points(pts, k) == sorted(x * x + y * y for x, y in pts)[:k]
```

**Exercise 115.9.** Show that building a heap by inserting elements one at a time costs $\Theta(n\log n)$ in the worst case, while bottom-up heapify costs $O(n)$.

*Solution.* Inserting an increasing sequence into a max-heap makes each new element sift up to the root, costing $\lfloor\log_2i\rfloor$ swaps for the $i$-th insertion, and $\sum_{i=1}^n\lfloor\log_2i\rfloor=\Theta(n\log n)$. Bottom-up heapify sifts down from the last internal node; a node at height $h$ costs at most $h$ swaps and there are at most $\lceil n/2^{h+1}\rceil$ such nodes, so the total is at most $\sum_hh\thinspace n/2^{h+1}\le n$. The laboratory counts swaps for both methods on increasing inputs.

```python
def insert_swaps(a):
    h, swaps = [], 0
    for x in a:
        h.append(x); i = len(h) - 1
        while i and h[(i - 1) // 2] < h[i]: h[(i - 1) // 2], h[i] = h[i], h[(i - 1) // 2]; i = (i - 1) // 2; swaps += 1
    return swaps
def heapify_swaps(a):
    h, n, swaps = list(a), len(a), 0
    for i in range(n // 2 - 1, -1, -1):
        j = i
        while True:
            c = 2 * j + 1
            if c >= n: break
            if c + 1 < n and h[c + 1] > h[c]: c += 1
            if h[c] <= h[j]: break
            h[c], h[j] = h[j], h[c]; j = c; swaps += 1
    return swaps
import math
for n in (2 ** 10, 2 ** 14):
    a = list(range(n))
    assert insert_swaps(a) == sum(int(math.log2(i)) for i in range(1, n + 1))
    assert heapify_swaps(a) <= n
```

## Reference problem bank: heaps, intervals, and greedy algorithms

This section collects further worked problems, with one long program that implements and tests them all. Use it for more practice after the main treatment. Some topics return here in a shorter form, so that you can check whether you remember them.

#### Heaps

**The array heap.** A binary min-heap stores a complete binary tree in an array, with the children of index $i$ at $2i+1$ and $2i+2$ and the parent at $\lfloor(i-1)/2\rfloor$. The invariant is that every parent is at most its children, so the minimum is at index 0. Insertion appends and *sifts up* (swap with the parent while smaller); removing the minimum moves the last element to the root and *sifts down* (swap with the smaller child while larger). Both cost $O(\log n)$, the height of the tree.

**Heapify is $O(n)$.** Building a heap by sifting down every internal node from the last one to the root costs, for a node of height $h$, $O(h)$. A heap of $n$ nodes has at most $\lceil n/2^{h+1}\rceil$ nodes of height $h$, so the total is $\sum_hn\thinspace h/2^{h+1}\le n\sum_{h\ge0}h/2^{h+1}=n$, since $\sum_{h\ge0}h/2^h=2$. Building by $n$ insertions costs $O(n\log n)$. Python's `heapq` implements a min-heap on a list; a max-heap stores negated keys, and ties in tuples compare the next field, so a unique counter in the tuple avoids comparing incomparable payloads.

**Top $k$ and $k$-way merges.** The $k$ most frequent elements: count, then keep a min-heap of size $k$ over the counts, evicting the smallest when it overflows, in $O(n\log k)$; bucket sort by count achieves $O(n)$. Merging $k$ sorted lists keeps the current head of each list in a heap: $O(N\log k)$ for $N$ elements in total. The $k$ smallest sums $a_i+b_j$ of two sorted arrays form an implicit matrix sorted along rows and columns; seed the heap with $(i,0)$ for the first $k$ rows and, when $(i,j)$ is popped, push $(i,j+1)$. The heap holds the frontier of a best-first search, and the cost is $O(k\log k)$.

**Running median with two heaps.** A max-heap holds the smaller half and a min-heap the larger half, with sizes equal or the max-heap one larger. Then the median is the max-heap top (odd count) or the average of the two tops (even). Inserting by first pushing into the max-heap and moving its top to the min-heap keeps every element of the lower half at most every element of the upper half; a rebalancing move restores the size condition. Each insertion is $O(\log n)$ and each query $O(1)$.

**Sliding-window median and lazy deletion.** A heap cannot delete an arbitrary element efficiently. Instead, record the element as dead in a counter, adjust the size bookkeeping, and discard dead elements when they reach a heap top. The structure then counts only live elements toward balance, which is the subtle part: the balance variable must track live elements in each heap, not heap lengths. Each element is pushed and popped a constant number of times, so the total is $O(n\log n)$. A sorted container (a balanced BST or `SortedList`) supports deletion directly and is often simpler.

**Heap or balanced BST.** A heap gives $O(1)$ access to one extreme and $O(\log n)$ insert and delete-min; a balanced BST gives ordered iteration, predecessor and successor queries, and arbitrary deletion, all in $O(\log n)$. Use a heap when only the extreme matters.

#### Intervals and sweep lines

**Merging intervals.** Sort by start; an interval overlaps the last merged one exactly when its start is at most that one's end, and then it extends it. Sorting by start suffices because, once sorted, an interval that does not overlap the current merged block cannot overlap any earlier block either (their ends are at most the current block's end). Inserting a new interval into a sorted, disjoint list is a single linear pass: copy intervals ending before it, merge those overlapping it, copy the rest.

**Meeting rooms.** Whether one room suffices: sort by start and check that each meeting starts after the previous one ends. The minimum number of rooms equals the maximum number of meetings in progress at any time. A *sweep line* turns each meeting into a $+1$ event at its start and a $-1$ event at its end, sorts the events, and tracks the running count. The tie rule encodes the interval semantics: for half-open meetings $[s,e)$, an end at time $t$ must be processed before a start at $t$, which sorting the pairs $(t,-1)$ before $(t,+1)$ achieves. The heap version sorts meetings by start and keeps the end times of rooms in use in a min-heap, reusing the room that frees earliest. Car pooling and maximum population are the same sweep with weighted events, and a difference array is the sweep on a discrete time axis.

**Interval scheduling: earliest finish first.** To choose the most pairwise non-overlapping intervals, repeatedly take the interval that finishes earliest among those compatible with the choices so far. *Staying-ahead proof.* Let the greedy choices be $g_1,g_2,\dots$ and an optimal solution $o_1,o_2,\dots$, both sorted by finish time. By induction, $\mathrm{finish}(g_r)\le\mathrm{finish}(o_r)$ for every $r$: it holds for $r=1$ by the greedy rule, and if it holds for $r$, then $o_{r+1}$ starts after $o_r$ finishes, hence after $g_r$ finishes, so $o_{r+1}$ was available to the greedy algorithm, which picked something finishing no later. Therefore the greedy algorithm never runs out of compatible intervals before the optimum does, and it selects at least as many. Sorting by start time or by length fails: a long interval starting first can block many short ones. The minimum number of arrows to burst closed-interval balloons is the same algorithm: an arrow at the earliest end point hits every balloon that contains that point.

#### Greedy algorithms and their proofs

A greedy algorithm makes a locally best choice and never revisits it. It is correct only if some optimal solution is consistent with every greedy choice, which needs a proof: an *exchange argument* (an optimal solution can be transformed into the greedy one without getting worse) or *staying ahead* (the greedy partial solution is at least as good as any other at every step). Before trusting a greedy rule, search for a counterexample on small inputs; for coin change with coins $\lbrace1,3,4\rbrace$ and amount 6, taking the largest coin first gives $4+1+1$ (three coins) while $3+3$ uses two, so coin change needs dynamic programming (Chapter 120). Greedy is optimal for canonical coin systems such as $\lbrace1,5,10,25\rbrace$, and more generally on matroids, where the exchange property holds by definition; the minimum spanning tree (Chapter 116) is the standard example.

**Jump Game.** Whether the last index is reachable: track the furthest reachable index; failing to reach the current index means failure. The minimum number of jumps is a breadth-first search in disguise: the indices reachable with $j$ jumps form a contiguous range, and the next range extends to the furthest point reachable from it, so counting range boundaries gives the minimum in $O(n)$.

**Gas station.** If total gas is at least total cost, a solution exists. Scanning from station 0, whenever the tank goes negative at station $i$, no station between the current start and $i$ can be the start either: starting from any of them, the tank would arrive at $i$ with no more fuel than it had from the current start, since the dropped prefix had a nonnegative running total. So the start moves to $i+1$, and the scan is $O(n)$.

**Partition labels.** Extend the current part to the last occurrence of every character seen in it; when the scan reaches the part's end, close it. Each part is as small as possible given that a character's occurrences must stay together, which maximizes the number of parts.

**Task scheduler.** With cooldown $n$ between equal tasks, let $f_{\max}$ be the highest frequency and $c$ the number of tasks attaining it. The schedule needs at least $(f_{\max}-1)(n+1)+c$ slots: $f_{\max}-1$ full frames of length $n+1$ starting with each most frequent task, plus a final frame with those $c$ tasks. It also needs at least as many slots as tasks. The answer is the maximum of the two, achieved by filling frames with other tasks and placing idle slots only when needed. The test compares the formula with a greedy simulation that always runs the most frequent available task.

**Reorganizing a string.** No two adjacent characters may be equal. It is feasible exactly when the most frequent character occurs at most $\lceil n/2\rceil$ times: necessary because the copies of that character need separators between them, and sufficient because placing characters in decreasing frequency at even and then odd positions works. The heap solution places the most frequent character other than the one just placed.

**Huffman coding.** Repeatedly merging the two smallest weights minimizes total merge cost (connecting ropes) and builds an optimal prefix code. The exchange argument: in some optimal tree, the two least frequent symbols are siblings at the deepest level, since swapping a deeper, more frequent symbol with a shallower, less frequent one never increases the cost.

**Pairing problems.** Assigning cookies to children: sort both and give each child the smallest cookie that satisfies them. Boats of capacity $L$ carrying at most two people: sort, and pair the heaviest remaining person with the lightest if they fit; otherwise the heaviest goes alone, since nobody else could share with them.

**Deadlines and profits.** Unit-time jobs with deadlines and profits: process jobs by deadline, keep the chosen profits in a min-heap, and when the heap holds more jobs than the current deadline allows, drop the least profitable. Any set of jobs is schedulable exactly when, for every $d$, at most $d$ of them have deadline at most $d$, and the heap maintains this while keeping the most profitable feasible set (the jobs form a matroid). The same "keep the best $k$ under a constraint that grows" pattern appears in maximizing team performance and in the IPO problem.

**Smallest range covering $k$ sorted lists.** Keep one pointer per list and a heap of current elements; the range from the heap minimum to the current maximum covers all lists. Advancing the list with the minimum is the only move that can shrink the range, and the search stops when some list is exhausted.

**Greedy or dynamic programming.** If the problem has optimal substructure and a provably safe greedy choice, greedy suffices; if choices interact (weighted intervals, coin change, knapsack), use dynamic programming. A useful checklist for a greedy proposal: state the choice rule; prove that some optimal solution makes that choice (exchange) or that greedy stays ahead; show that the remaining problem has the same form; and test against brute force on small inputs.

```python
import heapq, random, itertools, bisect, math
from collections import Counter
R = random.Random(2)
def check(name, fn, ref, gen, trials=300):
    for _ in range(trials):
        args = gen(); got, want = fn(*args), ref(*args)
        assert got == want, (name, args, got, want)
    print(f"{name:34s} ok ({trials} random cases against brute force)")
ri = lambda n, lo, hi: [R.randint(lo, hi) for _ in range(n)]

class MinHeap:                                        # array heap: children of i at 2i+1, 2i+2
    def __init__(s, items=()):
        s.a = list(items)
        for i in reversed(range(len(s.a) // 2)): s._down(i)        # bottom-up heapify: O(n)
    def _up(s, i):
        a = s.a
        while i and a[(i - 1) // 2] > a[i]: a[(i - 1) // 2], a[i] = a[i], a[(i - 1) // 2]; i = (i - 1) // 2
    def _down(s, i):
        a, n = s.a, len(s.a)
        while True:
            m = i
            for c in (2 * i + 1, 2 * i + 2):
                if c < n and a[c] < a[m]: m = c
            if m == i: return
            a[i], a[m] = a[m], a[i]; i = m
    def push(s, x): s.a.append(x); s._up(len(s.a) - 1)
    def pop(s):
        a = s.a; a[0], a[-1] = a[-1], a[0]; x = a.pop()
        if a: s._down(0)
        return x
def heap_sort(xs): h = MinHeap(xs); return [h.pop() for _ in range(len(xs))]
def top_k_frequent(a, k):                             # heap of size k: O(n log k); ties broken by value for determinism
    return sorted(x for _, x in heapq.nlargest(k, ((c, -x) for x, c in Counter(a).items())) for x in [-x])
def top_k_frequent_ref(a, k): return sorted(x for x, _ in sorted(Counter(a).items(), key=lambda t: (-t[1], t[0]))[:k])
def k_way_merge(lists):
    h = [(l[0], i, 0) for i, l in enumerate(lists) if l]; heapq.heapify(h); out = []
    while h:
        v, i, j = heapq.heappop(h); out.append(v)
        if j + 1 < len(lists[i]): heapq.heappush(h, (lists[i][j + 1], i, j + 1))
    return out
def k_smallest_pairs(a, b, k):                        # frontier search over the implicit sorted matrix a[i] + b[j]
    if not a or not b: return []
    h = [(a[i] + b[0], i, 0) for i in range(min(k, len(a)))]; heapq.heapify(h); out = []
    while h and len(out) < k:
        s, i, j = heapq.heappop(h); out.append(s)
        if j + 1 < len(b): heapq.heappush(h, (a[i] + b[j + 1], i, j + 1))
    return out
class RunningMedian:                                  # max-heap 'lo' (negated) holds the smaller half; len(lo) - len(hi) in {0, 1}
    def __init__(s): s.lo, s.hi = [], []
    def add(s, x):
        heapq.heappush(s.lo, -x); heapq.heappush(s.hi, -heapq.heappop(s.lo))       # route through lo so the halves stay ordered
        if len(s.hi) > len(s.lo): heapq.heappush(s.lo, -heapq.heappop(s.hi))
    def median(s): return -s.lo[0] if len(s.lo) > len(s.hi) else (-s.lo[0] + s.hi[0]) / 2
def sliding_median(a, k):                             # two heaps with lazy deletion
    lo, hi, dead, out = [], [], Counter(), []
    bal = 0                                           # (valid in lo) - (valid in hi)
    def prune(h, sign):
        while h and dead[sign * h[0]]: dead[sign * h[0]] -= 1; heapq.heappop(h)
    for i, x in enumerate(a):
        if not lo or x <= -lo[0]: heapq.heappush(lo, -x); bal += 1
        else: heapq.heappush(hi, x); bal -= 1
        if i >= k:
            y = a[i - k]; dead[y] += 1
            if y <= -lo[0]: bal -= 1
            else: bal += 1
            prune(lo, -1); prune(hi, 1)
        while bal > 1: heapq.heappush(hi, -heapq.heappop(lo)); bal -= 2; prune(lo, -1)
        while bal < 0: heapq.heappush(lo, -heapq.heappop(hi)); bal += 2; prune(hi, 1)
        if i >= k - 1: out.append(-lo[0] if k % 2 else (-lo[0] + hi[0]) / 2)
    return out
def med(v): v = sorted(v); n = len(v); return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2

def merge_intervals(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out
def merge_ref(iv):
    pts = set()
    for s, e in iv: pts.update(range(2 * s, 2 * e + 1))          # doubled grid so touching intervals [1,2],[2,3] merge
    out, cur = [], None
    for p in sorted(pts):
        if cur and p == cur[1] + 1: cur[1] = p
        else:
            if cur: out.append(cur)
            cur = [p, p]
    if cur: out.append(cur)
    return [[s // 2, e // 2] for s, e in out]
def min_rooms(iv):                                    # sweep: ends before starts at equal times for half-open intervals
    ev = sorted([(s, 1) for s, e in iv] + [(e, -1) for s, e in iv]); cur = best = 0
    for _, d in ev: cur += d; best = max(best, cur)
    return best
def min_rooms_heap(iv):
    h = []
    for s, e in sorted(iv):
        if h and h[0] <= s: heapq.heapreplace(h, e)
        else: heapq.heappush(h, e)
    return len(h)
def min_rooms_ref(iv): return max([sum(s <= t < e for s, e in iv) for t in range(0, 30)] or [0])
def max_nonoverlapping(iv):                           # earliest finish first
    cnt, end = 0, -math.inf
    for s, e in sorted(iv, key=lambda t: t[1]):
        if s >= end: cnt += 1; end = e
    return cnt
def max_nonoverlapping_ref(iv):
    return max(k for k in range(len(iv) + 1) for c in itertools.combinations(sorted(iv), k) if all(c[i][1] <= c[i + 1][0] for i in range(k - 1)))
def min_arrows(iv):                                   # closed intervals: an arrow at the earliest end hits every interval containing it
    cnt, end = 0, -math.inf
    for s, e in sorted(iv, key=lambda t: t[1]):
        if s > end: cnt += 1; end = e
    return cnt
def min_arrows_ref(iv):
    pts = sorted({e for _, e in iv})
    for k in range(len(iv) + 1):
        for c in itertools.combinations(pts, k):
            if all(any(s <= p <= e for p in c) for s, e in iv): return k
def can_jump(a):
    reach = 0
    for i, x in enumerate(a):
        if i > reach: return False
        reach = max(reach, i + x)
    return True
def min_jumps(a):                                     # BFS by layers: [l, r] is the set reachable with 'jumps' jumps
    jumps, end, far = 0, 0, 0
    for i in range(len(a) - 1):
        far = max(far, i + a[i])
        if i == end: jumps += 1; end = far
    return jumps
def jumps_ref(a):
    n = len(a); d = [0] + [math.inf] * (n - 1)
    for i in range(n):
        for j in range(i + 1, min(n, i + a[i] + 1)): d[j] = min(d[j], d[i] + 1)
    return d[-1]
def gas_station(gas, cost):
    if sum(gas) < sum(cost): return -1
    start, tank = 0, 0
    for i in range(len(gas)):
        tank += gas[i] - cost[i]
        if tank < 0: start, tank = i + 1, 0           # no station in (start, i] can be a valid start either
    return start
def gas_ref(gas, cost):
    n = len(gas)
    for s in range(n):
        t = 0
        for k in range(n):
            t += gas[(s + k) % n] - cost[(s + k) % n]
            if t < 0: break
        else: return s
    return -1
def partition_labels(s):
    last = {c: i for i, c in enumerate(s)}; out, start, end = [], 0, 0
    for i, c in enumerate(s):
        end = max(end, last[c])
        if i == end: out.append(end - start + 1); start = i + 1
    return out
def task_scheduler(tasks, n):                         # lower bound (fmax - 1)(n + 1) + #max, and len(tasks)
    c = Counter(tasks); fmax = max(c.values()); nmax = sum(v == fmax for v in c.values())
    return max(len(tasks), (fmax - 1) * (n + 1) + nmax)
def task_scheduler_sim(tasks, n):                     # greedy simulation: most remaining first, with cooldown queue
    c = Counter(tasks); h = [-v for v in c.values()]; heapq.heapify(h); t = 0; wait = []
    while h or wait:
        t += 1
        if h:
            v = heapq.heappop(h) + 1
            if v: wait.append((t + n, v))
        if wait and wait[0][0] == t: heapq.heappush(h, wait.pop(0)[1])
    return t
def reorganize(s):                                    # feasible iff max count <= ceil(n / 2)
    c = Counter(s); h = [(-v, ch) for ch, v in c.items()]; heapq.heapify(h); out = []; prev = None
    while h:
        v, ch = heapq.heappop(h); out.append(ch)
        if prev: heapq.heappush(h, prev)
        prev = (v + 1, ch) if v + 1 else None
    return "".join(out) if not prev else ""
def connect_ropes(r):                                 # Huffman: always merge the two smallest
    h = list(r); heapq.heapify(h); cost = 0
    while len(h) > 1: x = heapq.heappop(h) + heapq.heappop(h); cost += x; heapq.heappush(h, x)
    return cost
def ropes_ref(r):
    from functools import lru_cache
    @lru_cache(None)
    def f(t):
        if len(t) <= 1: return 0
        return min(t[i] + t[j] + f(tuple(sorted(t[:i] + t[i + 1:j] + t[j + 1:] + (t[i] + t[j],)))) for i in range(len(t)) for j in range(i + 1, len(t)))
    return f(tuple(sorted(r)))
def coin_greedy(coins, x):
    n = 0
    for c in sorted(coins, reverse=True): n += x // c; x %= c
    return n if x == 0 else math.inf
def coin_dp(coins, x):
    d = [0] + [math.inf] * x
    for v in range(1, x + 1): d[v] = min([d[v - c] + 1 for c in coins if c <= v] or [math.inf])
    return d[x]
def boats(people, limit):                             # pair heaviest with lightest if possible
    p = sorted(people); i, j, n = 0, len(p) - 1, 0
    while i <= j:
        if p[i] + p[j] <= limit: i += 1
        j -= 1; n += 1
    return n
def boats_ref(people, limit):
    from functools import lru_cache
    @lru_cache(None)
    def f(rem):
        if not rem: return 0
        x, rest = rem[0], rem[1:]; best = 1 + f(rest)
        for k in range(len(rest)):
            if x + rest[k] <= limit: best = min(best, 1 + f(rest[:k] + rest[k + 1:]))
        return best
    return f(tuple(sorted(people)))
def smallest_range(lists):                            # heap over the current element of each list; track the maximum
    h = [(l[0], i, 0) for i, l in enumerate(lists)]; heapq.heapify(h); hi = max(v for v, _, _ in h); best = (-math.inf, math.inf)
    while True:
        lo, i, j = heapq.heappop(h)
        if hi - lo < best[1] - best[0]: best = (lo, hi)
        if j + 1 == len(lists[i]): return best
        nv = lists[i][j + 1]; hi = max(hi, nv); heapq.heappush(h, (nv, i, j + 1))
def smallest_range_ref(lists):
    vals = sorted(set(v for l in lists for v in l)); best = (-math.inf, math.inf)
    for a in vals:
        for b in vals:
            if b >= a and all(any(a <= v <= b for v in l) for l in lists) and b - a < best[1] - best[0]: best = (a, b)
    return best
def job_sequencing(jobs):                             # (deadline, profit), unit time: take jobs by deadline, keep the best profits in a min-heap
    h = []
    for d, p in sorted(jobs):
        heapq.heappush(h, p)
        if len(h) > d: heapq.heappop(h)               # too many jobs for this deadline: drop the least profitable
    return sum(h)
def job_ref(jobs):
    best = 0
    for k in range(len(jobs) + 1):
        for c in itertools.combinations(jobs, k):
            ds = sorted(d for d, _ in c)
            if all(ds[i] >= i + 1 for i in range(len(ds))): best = max(best, sum(p for _, p in c))
    return best

check("heap sort with array heap", heap_sort, sorted, lambda: (ri(R.randint(0, 15), -9, 9),))
check("top_k_frequent", top_k_frequent, top_k_frequent_ref, lambda: (lambda a: (a, R.randint(1, len(set(a)))))(ri(R.randint(1, 15), 0, 6)))
check("k_way_merge", k_way_merge, lambda ls: sorted(sum(ls, [])), lambda: ([sorted(ri(R.randint(0, 5), 0, 20)) for _ in range(R.randint(0, 5))],))
check("k_smallest_pairs (sums)", k_smallest_pairs, lambda a, b, k: sorted(x + y for x in a for y in b)[:k], lambda: (sorted(ri(R.randint(0, 5), 0, 20)), sorted(ri(R.randint(0, 5), 0, 20)), R.randint(1, 10)))
for _ in range(300):
    rm, seq = RunningMedian(), []
    for x in ri(R.randint(1, 15), -9, 9): rm.add(x); seq.append(x); assert rm.median() == med(seq)
print(f"{'running median (two heaps)':34s} ok (300 random streams)")
check("sliding_median (lazy deletion)", sliding_median, lambda a, k: [med(a[i:i + k]) for i in range(len(a) - k + 1)], lambda: (lambda a: (a, R.randint(1, len(a))))(ri(R.randint(1, 14), 0, 6)))
check("merge_intervals", merge_intervals, merge_ref, lambda: ([sorted(ri(2, 0, 12)) for _ in range(R.randint(0, 6))],))
check("min_rooms (sweep)", min_rooms, min_rooms_ref, lambda: ([(s, s + R.randint(1, 6)) for s in ri(R.randint(0, 7), 0, 20)],))
check("min_rooms (heap)", min_rooms_heap, min_rooms_ref, lambda: ([(s, s + R.randint(1, 6)) for s in ri(R.randint(0, 7), 0, 20)],))
check("max_nonoverlapping (earliest end)", max_nonoverlapping, max_nonoverlapping_ref, lambda: ([(s, s + R.randint(1, 5)) for s in ri(R.randint(0, 7), 0, 15)],))
check("min_arrows", min_arrows, min_arrows_ref, lambda: ([sorted(ri(2, 0, 12)) for _ in range(R.randint(0, 6))],))
check("can_jump", can_jump, lambda a: jumps_ref(a) < math.inf, lambda: (ri(R.randint(1, 9), 0, 3),))
check("min_jumps", min_jumps, jumps_ref, lambda: ([R.randint(1, 3) for _ in range(R.randint(1, 10))],))
check("gas_station", gas_station, gas_ref, lambda: (ri(5, 0, 5), ri(5, 0, 5)))
check("partition_labels", partition_labels, lambda s: [len(p) for p in next(p for k in range(len(s), 0, -1) for c in itertools.combinations(range(1, len(s)), k - 1) for p in [[s[i:j] for i, j in zip((0,) + c, c + (len(s),))]] if all(set(p[x]).isdisjoint(p[y]) for x in range(len(p)) for y in range(x + 1, len(p))))], lambda: ("".join(R.choice("abcd") for _ in range(R.randint(1, 9))),))
check("task_scheduler (formula vs simulation)", task_scheduler, task_scheduler_sim, lambda: ("".join(R.choice("ABCD") for _ in range(R.randint(1, 12))), R.randint(0, 3)))
for _ in range(300):
    s = "".join(R.choice("aabc") for _ in range(R.randint(1, 10))); t = reorganize(s)
    feasible = max(Counter(s).values()) <= (len(s) + 1) // 2
    assert (t != "") == feasible and (not t or (sorted(t) == sorted(s) and all(t[i] != t[i + 1] for i in range(len(t) - 1))))
print(f"{'reorganize_string':34s} ok (300 random strings; feasibility = max count <= ceil(n/2))")
check("connect_ropes (Huffman)", connect_ropes, ropes_ref, lambda: (ri(R.randint(1, 6), 1, 9),))
print(f"coin change {{1, 3, 4}}, amount 6: greedy {coin_greedy([1, 3, 4], 6)} coins, optimal {coin_dp([1, 3, 4], 6)}")
check("boats (two pointers)", boats, boats_ref, lambda: (lambda lim: (ri(R.randint(1, 8), 1, lim), lim))(R.randint(3, 10)))
check("smallest_range covering k lists", smallest_range, smallest_range_ref, lambda: ([sorted(ri(R.randint(1, 4), 0, 15)) for _ in range(R.randint(1, 4))],))
check("job_sequencing (deadline heap)", job_sequencing, job_ref, lambda: ([(R.randint(1, 4), R.randint(1, 20)) for _ in range(R.randint(0, 7))],))
```

All functions match brute force on random inputs: exhaustive search over subsets for interval scheduling, arrows, job sequencing, and boats; dynamic programming for jumps and ropes; enumeration of partitions for partition labels. The task-scheduler formula matches a greedy simulation. The coin-change example confirms that the greedy algorithm uses three coins where two suffice.

## Graded practice: heaps and priority queues

The first exercises need only the definitions and a pencil. The later ones are at interview level. Their themes are common in published question collections, but no company is named because we have not confirmed where a given question was asked. For every problem, first say what the heap contains, which item is at the root, and why the other items can wait.

### Warm-up

**Exercise 115.10.** Which of these lists are min-heaps: (a) 1, 3, 2, 7, 4, 5, 6; (b) 2, 3, 4, 1; (c) 5, 5, 5? For the first one that is, push 0 and write the list after each swap.

*Solution.* (a) is a heap: 3 has the children 7 and 4, and 2 has the children 5 and 6. (b) is not: 1 is at index 3, and its parent at index 1 is 3. (c) is, since equal keys are allowed. Pushing 0 into (a) puts it at index 7. The parent at index 3 is 7: swap. The parent at index 1 is 3: swap. The root is 1: swap. The lists are 1, 3, 2, 0, 4, 5, 6, 7, then 1, 0, 2, 3, 4, 5, 6, 7, and finally 0, 1, 2, 3, 4, 5, 6, 7. This heap happens to be sorted, but that is a coincidence.

**Exercise 115.11.** Where can the *largest* key of a min-heap with 7 different keys be? How would you find it?

*Solution.* It has no children, because a child would have to be larger. So it is a leaf, at one of the indices 3 to 6. In general the leaves are the positions from $\lfloor n/2\rfloor$ on, and finding the maximum means looking at all of them, which is $O(n)$ work. A heap answers only one of the two questions, smallest or largest.

**Exercise 115.12.** Follow a size-3 heap for the 3 largest values on the stream 4, 5, 8, 2, 3, 10, 9. Give the third largest after each value once it exists.

*Solution.* After 4, 5, 8 the heap holds these three and the root is 4. The values 2 and 3 are not larger than 4 and are rejected. The value 10 replaces 4, and the root becomes 5. The value 9 replaces 5, and the root becomes 8. The answers are 4, 4, 4, 5, 8. The answer never falls, because removing nothing from a set and adding values cannot make its third largest smaller.

**Exercise 115.13.** Choose a structure for each task and give a reason: (a) the median of a finished list of a million numbers, once; (b) the 10 largest of a stream that cannot be stored; (c) the maximum of every window of length $k$; (d) the next event of a simulation in which new events appear while it runs; (e) the smallest key above a given $x$, with insertions and deletions.

*Solution.* (a) Quickselect, or simply sorting; two heaps are for medians *during* a stream. (b) A min-heap of size 10. (c) A monotonic deque, which is linear. (d) A min-heap by time. (e) A balanced search tree or sorted list. A heap cannot search for "the first above $x$".

**Exercise 115.14 (debugging).** This function should return the $k$ largest values. What does it return for 5, 1, 4 and $k=2$, and why?

```python
# fragment
def k_largest(a, k):
    h = []
    for x in a:
        heapq.heappush(h, -x)
        if len(h) > k: heapq.heappop(h)
    return sorted(-x for x in h)
```

*Solution.* It returns 1 and 4, the two *smallest*. With negated keys the root is the largest value, and this is what the function throws away. The item to discard is the worst of the kept ones. For the $k$ largest that is the smallest, so the heap must be an ordinary min-heap without negation. A useful check before coding is the sentence "the root is the one I am ready to lose".

**Exercise 115.15 (debugging).** To delete a key, a candidate writes `h.remove(x)`. The list `[0, 10, 1, 11, 12, 2, 3]` is a heap. What is wrong after `h.remove(1)`?

*Solution.* The list becomes `[0, 10, 11, 12, 2, 3]`. All later keys have moved one place to the left, so they have new parents. The key 2 is now at index 4 below the key 10 at index 1, and the heap property is broken. Later pops can return keys in the wrong order, without any error message. Correct choices are lazy deletion, or replacing the key by the *last* one and sifting that key up or down, as in Exercise 115.21. In both cases, finding the position without a map costs $O(n)$.

### Interview level

**Exercise 115.16 (coding).** Every element of an array is at most $k$ places away from its position in sorted order. Sort the array in $O(n\log k)$ time.

*Solution.* The smallest element is among the first $k+1$ elements. Put these into a heap and pop the smallest: it belongs in the first place. Then add the next element, and the same argument holds for the second place. The heap never has more than $k+1$ elements. For $k=2$ and 3, 1, 2, 5, 4, the first heap holds 1, 2, 3 and gives 1.

```python
import random as _g115r, itertools as _g115it, heapq, math as _g115m
from fractions import Fraction
_g115rng = _g115r.Random(115)

def g115_sort_nearly(a, k):
    h, out = a[:k + 1], []
    heapq.heapify(h)
    for x in a[k + 1:]: out.append(heapq.heappushpop(h, x))
    while h: out.append(heapq.heappop(h))
    return out

assert g115_sort_nearly([3, 1, 2, 5, 4], 2) == [1, 2, 3, 4, 5]
for n in range(1, 7):
    for p in _g115it.permutations(range(n)):
        k = max(abs(i - x) for i, x in enumerate(p))
        assert g115_sort_nearly(list(p), k) == list(range(n))
```

Here `heappushpop` is right although the element should leave *before* the new one enters. The new element is more than $k$ places after the place being filled, so it cannot be smaller than what belongs there.

**Exercise 115.17 (coding).** There are $n$ rooms, numbered from 0. Meetings are given as (start, end) with different start times. Each meeting takes the free room with the smallest number. If no room is free, the meeting waits, keeps its length, and takes the room that becomes free first, with the smaller number in a tie. Waiting meetings are served in order of their original start. Which room holds the most meetings?

*Solution.* There are two orders again. Free rooms are ordered by number, and busy rooms by (end time, number). For each meeting, first move all rooms that have ended by its start from `busy` to `free`. If a room is free, take the smallest number. Otherwise pop the busy room that ends first. The meeting then starts at that end time and finishes its own length later.

```python
def g115_most_booked(n, meetings):
    free, busy, used = list(range(n)), [], [0] * n
    for start, end in sorted(meetings):
        while busy and busy[0][0] <= start:
            heapq.heappush(free, heapq.heappop(busy)[1])
        if free: room = heapq.heappop(free)
        else:
            start_late, room = heapq.heappop(busy)
            end = start_late + end - start
        heapq.heappush(busy, (end, room)); used[room] += 1
    return used.index(max(used)), used

def g115_most_booked_slow(n, meetings):
    until, used = [0] * n, [0] * n
    for start, end in sorted(meetings):
        begin = max(start, min(until))
        room = next(i for i in range(n) if until[i] <= begin)
        until[room] = begin + end - start; used[room] += 1
    return used.index(max(used)), used

assert g115_most_booked(2, [(0, 10), (1, 5), (2, 7), (3, 4)]) == (0, [2, 2])
for _ in range(500):
    starts = _g115rng.sample(range(20), _g115rng.randint(1, 9))
    meetings = [(s, s + _g115rng.randint(1, 8)) for s in starts]
    n = _g115rng.randint(1, 4)
    assert g115_most_booked(n, meetings) == g115_most_booked_slow(n, meetings)
```

In the example, the meetings 0–10 and 1–5 take rooms 0 and 1. The meeting 2–7 waits until 5 and runs in room 1 until 10. The meeting 3–4 waits until 10. Both rooms end at 10, so it takes room 0. Each room has two meetings, and the smaller number wins. The simple version looks at all rooms for every meeting, $O(mn)$. The heaps need $O((m+n)\log n)$ after sorting.

**Exercise 115.18 (coding).** Worker $i$ has a quality $q_i$ and asks for at least $w_i$. Hire exactly $k$ workers. Within the group, pay must be proportional to quality. Find the smallest total pay.

*Solution.* Proportional pay means that there is one rate $r$, and worker $i$ receives $rq_i$. The worker accepts when $rq_i\ge w_i$, that is, when $r\ge w_i/q_i$. So the group's rate is the largest ratio $w_i/q_i$ in it, and the total is this rate times the sum of the qualities.

Sort the workers by ratio. When we reach worker $i$, assume that its ratio is the rate of the group. All workers before it accept this rate. From them we want the $k$ smallest qualities, which is a bounded heap. If worker $i$ itself falls out of the heap, the computed value is larger than what the remaining group needs, but that group was already examined at its own lower rate, so nothing wrong is reported.

For qualities 10, 20, 5 and wages 70, 50, 30, the ratios are 7, 2.5 and 6. With $k=2$, the first two in sorted order have qualities 20 and 5 and the rate 6: $6\cdot25=150$. Adding the worker with ratio 7 removes quality 20 and leaves 10 and 5: $7\cdot15=105$. The answer is 105.

```python
def g115_hire(quality, wage, k):
    order = sorted(range(len(wage)), key=lambda i: Fraction(wage[i], quality[i]))
    kept, total, best = [], 0, None                 # kept: max-heap of qualities (negated)
    for i in order:
        heapq.heappush(kept, -quality[i]); total += quality[i]
        if len(kept) > k: total += heapq.heappop(kept)
        if len(kept) == k:
            pay = total * Fraction(wage[i], quality[i])
            best = pay if best is None else min(best, pay)
    return best

assert g115_hire([10, 20, 5], [70, 50, 30], 2) == 105
for _ in range(300):
    n = _g115rng.randint(1, 6); k = _g115rng.randint(1, n)
    q, w = ([_g115rng.randint(1, 9) for _ in range(n)] for _ in range(2))
    assert g115_hire(q, w, k) == min(sum(q[i] for i in g) * max(Fraction(w[i], q[i]) for i in g)
                                     for g in _g115it.combinations(range(n), k))
```

**Exercise 115.19 (coding).** Return the $n$-th positive integer whose only prime factors are 2, 3 and 5. The sequence starts 1, 2, 3, 4, 5, 6, 8.

*Solution.* Every number of the sequence except 1 is 2, 3 or 5 times an earlier one. Pop the smallest number and push its three multiples. This is a frontier, as in the smallest pairs. But 6 is reached twice, from 2 and from 3, so a set must prevent double entries. The cost is $O(n\log n)$. Three pointers into the finished list give $O(n)$: each remembers the first number whose multiple by 2, 3 or 5 has not been used yet. All pointers that produce the new number must move, which removes the double entries.

```python
def g115_ugly_heap(n):
    h, seen = [1], {1}
    for _ in range(n):
        x = heapq.heappop(h)
        for p in (2, 3, 5):
            if x * p not in seen: seen.add(x * p); heapq.heappush(h, x * p)
    return x

def g115_ugly(n):
    out, at = [1], {2: 0, 3: 0, 5: 0}
    while len(out) < n:
        x = min(out[i] * p for p, i in at.items())
        out.append(x)
        for p in at: at[p] += out[at[p]] * p == x
    return out[-1]

assert [g115_ugly(i) for i in range(1, 8)] == [1, 2, 3, 4, 5, 6, 8]
assert all(g115_ugly(i) == g115_ugly_heap(i) for i in range(1, 300))
```

**Exercise 115.20 (coding).** A grid gives the height of the ground in each cell. After heavy rain, water stands wherever it cannot flow over neighbouring cells and out at the border. Find the total amount of water.

*Solution.* Water leaves a cell along a path to the border, and the highest cell of the path decides how high the water stands. So the level of a cell is the smallest possible *highest cell* over all paths to the border. This is a shortest-path problem in which the length of a path is its maximum instead of its sum.

Start with all border cells in a min-heap. Always process the cell with the lowest level. This is the lowest point of the wall around the unvisited cells, so water behind it can never stand higher than this through this cell, and every other way out is at least as high. A new neighbour gets the level $\max(\text{level of the current cell},\ \text{own height})$, and holds the difference between its level and its height.

```python
def g115_rain(grid):
    R, C = len(grid), len(grid[0])
    seen = {(r, c) for r in range(R) for c in range(C) if r in (0, R - 1) or c in (0, C - 1)}
    h = [(grid[r][c], r, c) for r, c in seen]
    heapq.heapify(h); water = 0
    while h:
        level, r, c = heapq.heappop(h)
        for i, j in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= i < R and 0 <= j < C and (i, j) not in seen:
                seen.add((i, j)); water += max(0, level - grid[i][j])
                heapq.heappush(h, (max(level, grid[i][j]), i, j))
    return water

def g115_rain_slow(grid):                          # lower the levels until nothing changes
    R, C = len(grid), len(grid[0])
    level = [[x if r in (0, R - 1) or c in (0, C - 1) else 99 for c, x in enumerate(row)] for r, row in enumerate(grid)]
    changed = True
    while changed:
        changed = False
        for r in range(1, R - 1):
            for c in range(1, C - 1):
                low = max(grid[r][c], min(level[r + 1][c], level[r - 1][c], level[r][c + 1], level[r][c - 1]))
                if low < level[r][c]: level[r][c] = low; changed = True
    return sum(map(sum, level)) - sum(map(sum, grid))

assert g115_rain([[5, 5, 5], [5, 1, 3], [5, 5, 5]]) == 2
for _ in range(300):
    R, C = _g115rng.randint(1, 5), _g115rng.randint(1, 5)
    grid = [[_g115rng.randint(0, 6) for _ in range(C)] for _ in range(R)]
    assert g115_rain(grid) == g115_rain_slow(grid)
```

In the small example, the middle cell has height 1 and the lowest neighbour has height 3, so it holds 2 units.

**Exercise 115.21 (coding).** Build a heap that can change or delete the priority of any item in $O(\log n)$ time. When would you prefer it to lazy deletion?

*Solution.* Keep, beside the heap list, a dictionary from each item to its index. Every swap must update two entries of the dictionary. To change a priority, write the new value and sift the item up and then down; at most one of the two moves it. To delete, move the last item into the place and sift that one in the same way. It may have to go *up*, because it comes from a different branch of the tree. Forgetting this is the usual mistake.

```python
class G115IndexedHeap:
    def __init__(self): self.h, self.at = [], {}               # h holds [priority, item]
    def _swap(self, i, j):
        h = self.h; h[i], h[j] = h[j], h[i]
        self.at[h[i][1]], self.at[h[j][1]] = i, j
    def _fix(self, i):
        h = self.h
        while i and h[i] < h[(i - 1) // 2]:
            self._swap(i, (i - 1) // 2); i = (i - 1) // 2
        while True:
            c = min((j for j in (2 * i + 1, 2 * i + 2) if j < len(h)), key=h.__getitem__, default=None)
            if c is None or h[i] <= h[c]: return
            self._swap(i, c); i = c
    def set(self, item, priority):                              # insert or change
        if item in self.at: self.h[self.at[item]][0] = priority
        else: self.at[item] = len(self.h); self.h.append([priority, item])
        self._fix(self.at[item])
    def delete(self, item):
        i = self.at[item]
        self._swap(i, len(self.h) - 1)
        self.h.pop(); del self.at[item]
        if i < len(self.h): self._fix(i)
    def pop(self):
        priority, item = self.h[0]
        self.delete(item)
        return priority, item

indexed, reference = G115IndexedHeap(), {}
for _ in range(20_000):
    action, item = _g115rng.random(), _g115rng.randrange(30)
    if action < .6: p = _g115rng.randrange(50); indexed.set(item, p); reference[item] = p
    elif action < .8 and item in reference: indexed.delete(item); del reference[item]
    elif reference:
        assert indexed.pop() == min((p, i) for i, p in reference.items())
        del reference[min(reference, key=lambda i: (reference[i], i))]
    assert len(indexed.h) == len(reference)
```

Lazy deletion is shorter and usually fast enough. The indexed heap is better when priorities change very often and the memory for old entries matters, because its size is always the number of live items.

**Exercise 115.22 (coding).** The array `nums` changes by exact updates, "position $i$ now has value $v$". After each update, report the largest value. A candidate keeps a max-heap and a copy of the array. Write it, and give the total cost of $m$ updates.

*Solution.* Push $(v,i)$ for every update. Before answering, remove the root while its value is not the current value of its position. Each entry is pushed once and removed at most once, so $m$ updates cost $O((n+m)\log(n+m))$ in total. A single answer may have to remove many old entries, so the bound is amortized. Comparing values is enough here: an old entry whose value is again the current one is not wrong. In the scheduler of this chapter it was wrong, because there the *order of arrival* also mattered.

```python
class G115ChangingMax:
    def __init__(self, a):
        self.a = list(a); self.h = [(-x, i) for i, x in enumerate(a)]; heapq.heapify(self.h)
    def update(self, i, v):
        self.a[i] = v; heapq.heappush(self.h, (-v, i))
        while -self.h[0][0] != self.a[self.h[0][1]]: heapq.heappop(self.h)
        return -self.h[0][0]

a = [3, 9, 4]; m = G115ChangingMax(a)
for _ in range(3000):
    i, v = _g115rng.randrange(3), _g115rng.randint(0, 20)
    a[i] = v; assert m.update(i, v) == max(a)
```

**Exercise 115.23 (coding, machine learning).** A vector index is divided over several machines. Each machine returns its $k$ best items with their scores. Prove that this is enough to find the $k$ best items overall, and merge the answers without sorting all of them. What if each machine returns fewer than $k$?

*Solution.* Take an item among the $k$ best overall, stored on machine $A$. Fewer than $k$ items in the whole index are better than it, so fewer than $k$ items on $A$ are better. So $A$ returns it. (Equal scores need one fixed rule on all machines, for example the smaller identifier first.) Now merge the sorted answers with a heap and stop after $k$ items. With $s$ machines, this costs $O(s+k\log s)$.

If each machine returns only $k'< k$ items, the result can be wrong, because all $k$ best items might be on one machine. For items that were distributed at random, each machine holds about $k/s$ of the best ones, so a somewhat larger $k'$ is almost always enough. This saves traffic, but it is a trade between cost and recall, and must be measured.

```python
def g115_merge_shards(shards, k):
    h = [(-items[0][0], items[0][1], s, 0) for s, items in enumerate(shards) if items]
    heapq.heapify(h); out = []
    while h and len(out) < k:
        score, item, s, j = heapq.heappop(h); out.append((-score, item))
        if j + 1 < len(shards[s]):
            score, item = shards[s][j + 1]; heapq.heappush(h, (-score, item, s, j + 1))
    return out

best_first = lambda pair: (-pair[0], pair[1])
for _ in range(300):
    items = [(_g115rng.randint(0, 9), i) for i in range(_g115rng.randint(1, 25))]
    k, parts = _g115rng.randint(1, 6), [[] for _ in range(4)]
    for pair in items: parts[_g115rng.randrange(4)].append(pair)
    local = [sorted(part, key=best_first)[:k] for part in parts]
    assert g115_merge_shards(local, k) == sorted(items, key=best_first)[:k]
```

**Exercise 115.24 (follow-up).** You have a running median with two heaps. What changes if (a) all values are integers from 0 to 100; (b) 99% of the values are in that range; (c) you need the 95th percentile instead?

*Solution.* (a) Keep 101 counters. An insertion adds one to a counter, and the median is found by adding counters until half of the total is reached, at most 101 steps. Memory no longer grows with the stream. (b) Keep the same counters, and also count the values below 0 and above 100. As long as fewer than half of the values are on either side, the median lies inside the range and the counters are enough. For the case that this fails, the outside values must be stored or approximated. (c) Keep the two heaps, but with other sizes: `low` holds the smallest $\lceil0.95n\rceil$ values and its top is the answer. As $n$ grows, the target size changes by at most one per insertion, so one insertion still moves only a constant number of values. State which definition of the percentile you use, since there are several.

**Exercise 115.25 (design).** A search engine wants the 100 most frequent queries of the last hour, at every moment. About $10^9$ queries arrive per hour, on many machines. Start with the exact solution on one machine, say what fails, and improve it.

*Solution.* *Exact, on one machine.* Keep a dictionary of counts and a queue of the last hour's queries with their times. When a query leaves the hour, reduce its count. For the top 100, a bounded heap does not work directly. When a count *falls*, a query outside the heap may have to come in, and the heap does not know which one. A structure sorted by count does this, at $O(\log n)$ per change.

*What fails.* The queue holds $10^9$ entries. With 20 bytes each this is 20 GB, only to know when to subtract. First coarsen the time. Keep one dictionary of counts per minute, 60 of them, and drop the oldest as a whole. The answer is then wrong by at most one minute of data at the edge, which is almost certainly acceptable. Ask whether it is.

*Many machines.* The same query arrives on different machines, so the local top 100 lists cannot simply be merged. A query that is 101st on every machine might be first overall. This differs from Exercise 115.23, where each item was on *one* machine. Send each query to a machine chosen by a hash of its text. Then every query has a single home with its full count, and the local top lists can be merged. A very popular query can overload its machine. Add up counts locally for a few seconds before sending, which reduces a million equal messages to one per machine.

*Approximate.* If exact counts are not needed, a count–min sketch or the Space-Saving method uses fixed memory and finds the frequent queries with a known error (Chapter 125). The final question is about the product: how fresh must the list be, and does a mistake near rank 100 matter? These answers decide between the versions.

The next block recomputes the small examples of this chapter, so that a wrong digit in the text would stop it.

```python
def g115_check_examples():
    h = [2, 5, 3, 9, 6, 8]
    heapq.heappush(h, 1); assert h == [1, 5, 2, 9, 6, 8, 3]
    assert heapq.heappop(h) == 1 and h == [2, 5, 3, 9, 6, 8]
    def down(a, i, n, sign=1):
        while 2 * i + 1 < n:
            c = min((j for j in (2 * i + 1, 2 * i + 2) if j < n), key=lambda j: sign * a[j])
            if sign * a[i] <= sign * a[c]: return
            a[i], a[c] = a[c], a[i]; i = c
    a, log = [9, 4, 7, 1, 2, 6], []
    for i in (2, 1, 0): down(a, i, 6); log.append(list(a))
    assert log == [[9, 4, 6, 1, 2, 7], [9, 1, 6, 4, 2, 7], [1, 2, 6, 4, 9, 7]]
    a, log = [9, 4, 7, 1, 2, 6], []
    for n in (5, 4): a[0], a[n] = a[n], a[0]; log.append(list(a)); down(a, 0, n, -1); log.append(list(a))
    assert log == [[6, 4, 7, 1, 2, 9], [7, 4, 6, 1, 2, 9], [2, 4, 6, 1, 7, 9], [6, 4, 2, 1, 7, 9]]
    assert 4 + 2 * 2 + 3 == 11 and 2 + 4 * 2 + 8 * 3 == 34
    assert abs(sum(k / 2 ** k for k in range(60)) - 2) < 1e-12
    rows, log = [[1 + b for b in (2, 4, 6)], [7 + b for b in (2, 4, 6)]], []
    assert sorted(sum(rows, []))[:3] == [3, 5, 7]
    lists, h, log = [[1, 4], [1, 3], [2, 6]], [(1, 0), (1, 1), (2, 2)], []
    at = [0, 0, 0]
    while h:
        v, i = heapq.heappop(h); at[i] += 1
        if at[i] < 2: heapq.heappush(h, (lists[i][at[i]], i))
        log.append(sorted(h))
    assert log[:4] == [[(1, 1), (2, 2), (4, 0)], [(2, 2), (3, 1), (4, 0)], [(3, 1), (4, 0), (6, 2)], [(4, 0), (6, 2)]]
    triples = [(max(c) - min(c), min(c), max(c)) for c in _g115it.product([1, 5], [4, 8], [3, 9])]
    assert min(triples) == (2, 3, 5)
    low, high, log = [], [], []
    for x in (5, 2, 8, 1):
        heapq.heappush(low, -x); heapq.heappush(high, -heapq.heappop(low))
        if len(high) > len(low): heapq.heappush(low, -heapq.heappop(high))
        log.append((sorted(-v for v in low), sorted(high)))
    assert log == [([5], []), ([2], [5]), ([2, 5], [8]), ([1, 2], [5, 8])]
    assert sliding_median([1, 5, 9, 6], 3) == [5, 6]
    assert [task_scheduler(t, 2) for t in ("AAABBB", "AAABBBCCDD")] == [8, 10]
    order = "ABCDABCDAB"
    assert sorted(order) == sorted("AAABBBCCDD") and all(order[i] != order[i + d] for d in (1, 2) for i in range(10 - d))
    assert huffman_cost([5, 2, 1, 1]) == 15 == 2 + 4 + 9
    parts = [5 / 9 * _g115m.log2(9 / 5), 2 / 9 * _g115m.log2(9 / 2), 2 / 9 * _g115m.log2(9)]
    assert [round(x, 3) for x in parts] == [.471, .482, .704] and 0 < 15 / 9 - sum(parts) < .01
    assert round(sum(parts), 3) == 1.658 and round(-.99 * _g115m.log2(.99) - .01 * _g115m.log2(.01), 2) == .08
    assert skyline([(1, 5, 3), (3, 7, 5), (7, 8, 5)]) == [(1, 3), (3, 5), (8, 0)]
    assert round(_g115m.lgamma(10 ** 6 + 1) / _g115m.log(2) / 1e6, 1) == 18.5
    assert Fraction(1, 2) + Fraction(1, 3) + Fraction(1, 4) == Fraction(13, 12)
    assert round(10 * _g115m.log(10 ** 5)) == 115
    size = [1, 2]
    for k in range(2, 5): size.append(2 + sum(size[i - 2] for i in range(2, k + 1)))
    assert size == [1, 2, 3, 5, 8]
    h, seen = [], []
    for x in (4, 5, 8, 2, 3, 10, 9):
        heapq.heappush(h, x)
        if len(h) > 3: heapq.heappop(h)
        if len(h) == 3: seen.append(h[0])
    assert seen == [4, 4, 4, 5, 8]
    h = [1, 3, 2, 7, 4, 5, 6]; heapq.heappush(h, 0); assert h == list(range(8))
    h = []
    for x in (5, 1, 4):
        heapq.heappush(h, -x)
        if len(h) > 2: heapq.heappop(h)
    assert sorted(-x for x in h) == [1, 4]
    for _ in range(200):                             # the two greedy methods against exhaustive search
        ps = [(_g115rng.randint(0, 6), _g115rng.randint(0, 5)) for _ in range(5)]; k, w = _g115rng.randint(0, 4), _g115rng.randint(0, 3)
        def plan(w, k, left):
            return max([w] + [plan(w + p, k - 1, left - {i}) for i in left for c, p in [ps[i]] if c <= w]) if k else w
        assert final_capital(k, w, ps) == plan(w, k, frozenset(range(5)))
        hs, b, l = [_g115rng.randint(0, 9) for _ in range(7)], _g115rng.randint(0, 8), _g115rng.randint(0, 3)
        def reach(i, b, l):
            if i == len(hs) - 1: return i
            d = hs[i + 1] - hs[i]
            if d <= 0: return reach(i + 1, b, l)
            return max(i, reach(i + 1, b - d, l) if b >= d else i, reach(i + 1, b, l - 1) if l else i)
        assert furthest_building(hs, b, l) == reach(0, b, l)
        ts = [(_g115rng.randint(0, 12), _g115rng.randint(1, 5)) for _ in range(6)]
        now, left, slow = 0, set(range(6)), []
        while left:
            ready = [(ts[i][1], i) for i in left if ts[i][0] <= now]
            if not ready: now += 1; continue
            d, i = min(ready); now += d; left.remove(i); slow.append(i)
        assert cpu_order(ts) == slow
    return 'small examples confirmed'

print(g115_check_examples())
```

## Fundamentals and follow-up

### Heaps and streaming top-k

**Fundamentals.** The current top two values are 9 and 5. A new value 7 arrives. Which value leaves the set?

**Follow-up.** Merge $k$ sorted streams with $n$ items in total. Give a heap invariant and bounds.

### Worked solutions

**Fundamentals.** Value 5 leaves and the new top two are 9 and 7. The smallest retained item is the only one that needs to be considered for replacement.

**Follow-up.** Maintain the smallest unread value from each nonempty stream in a min-heap. Popping its minimum emits the globally smallest unread value, since all other values in a stream are at least its head. Replace the popped item with the next from its stream if available. The process uses $O(k)$ extra space and $O(k+n\log(k+1))$ time with linear heap construction.

## Further reading

J. W. J. Williams, "Algorithm 232: Heapsort" (Communications of the ACM, 1964), and Robert Floyd, "Algorithm 245: Treesort 3" (Communications of the ACM, 1964), the latter introducing linear-time heap construction. Thomas Cormen et al., *Introduction to Algorithms* (4th edition, 2022), chapter 6. David Huffman, "A method for the construction of minimum-redundancy codes" (Proceedings of the IRE, 1952). The Python documentation of `heapq`, including its notes on priority-queue implementation with entry counters and lazy removal. Donald Knuth, *The Art of Computer Programming*, volume 3, section 5.4 (external sorting).

**Primary course material (Appendix G).** [G02: MIT 6.006 Introduction to Algorithms, Spring 2020: lecture and recitation notes](source:G02); [G03: Open Data Structures (pseudocode edition)](source:G03); [G04: Competitive Programmer's Handbook](source:G04).
