# Linked lists, stacks, queues, deques, and monotonic structures

When you remove a node from a linked list, you need to keep a reference to the next node before changing the link. A queue gives a different promise: the element that arrived first leaves first. In both cases the hard part often appears at a boundary, such as an empty structure or two equal values.

We will trace those boundaries before relying on the code. Draw the nodes or list the queue contents after each operation, then use that trace to explain why the implementation can discard a reference or an entry without losing a future answer.

## Linked lists

A singly linked list is a chain of nodes, each holding a value and a reference to the next node; the last node's `next` is `None`, and the list is identified by a reference to its first node, the **head**.

```python
# fragment
class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next
```

Unlike an array, nodes need not be contiguous in memory, which has consequences in both directions. Access by position costs $O(n)$: to reach the third node one must follow `head -> second -> third`. But insertion and deletion **at a known position** cost $O(1)$: given a reference `node`, inserting a new node after it takes two assignments,

```python
# fragment
new_node.next = node.next     # first: the new node points to the rest of the list
node.next = new_node          # then: the old node points to the new node
```

and the order matters: performing the second assignment first loses the reference to the rest of the list. Finding the position, if not already known, still costs $O(n)$. A **doubly linked list** adds a `prev` reference, so a known node can be removed in $O(1)$ without access to its predecessor: `node.prev.next = node.next; node.next.prev = node.prev`. Doubly linked lists underlie LRU caches and `collections.deque`'s blocks.

**Identity, not value.** Two different nodes can hold equal values. Algorithms that ask whether a node has been seen before (cycle detection, intersection) must compare node objects (`a is b`, or store nodes in a set, which for objects without a custom `__eq__` uses identity), never `a.val == b.val`. Even two nodes with equal values and the same successor are separate objects.

**Pointer invariants.** Nearly every linked-list algorithm maintains named references with precise meanings, for example "`prev` is the head of the already-reversed part; `curr` is the first node not yet processed". Stating these before coding prevents most bugs, which are of three kinds: losing the rest of the list by overwriting a `next` before saving it; updating references in the wrong order; and failing to handle a change of the head.

### Dummy nodes

Many operations must treat the head specially because it has no predecessor: deleting the head, inserting before it, merging lists whose first node is not known in advance. A **dummy** (sentinel) node placed before the head gives every real node a predecessor, so one code path handles all cases; the result is `dummy.next`. The dummy is a temporary helper, not part of the logical list. Use one whenever a problem says remove, insert, merge, partition or rebuild.

```python
# fragment
def remove_value(head, val):
    dummy = ListNode(0, head)
    prev = dummy
    while prev.next:
        if prev.next.val == val:
            prev.next = prev.next.next      # delete; prev stays, to examine the new prev.next
        else:
            prev = prev.next                # keep; advance
    return dummy.next
```

Note that `prev` advances only when the next node is kept: after a deletion, the new `prev.next` has not been examined yet.

### Reversal

Reversing a list is the most important linked-list operation; many harder problems (reverse a sublist, reverse in groups of $k$, palindrome check, reorder) are built from it. The iterative algorithm keeps `prev` (the head of the reversed part, initially `None`) and `curr` (the first unprocessed node). Each step does four things in a fixed order: save `curr.next`, point `curr` back to `prev`, move `prev` to `curr`, move `curr` to the saved node.

```python
# fragment
def reverse(head):
    prev, curr = None, head
    while curr:
        nxt = curr.next       # 1. save the rest
        curr.next = prev      # 2. reverse the pointer
        prev = curr           # 3. advance prev
        curr = nxt            # 4. advance curr
    return prev
```

Trace on `1 -> 2 -> 3`:

| step | `prev` (reversed part) | `curr` | remaining list |
|---|---|---|---|
| start | None | 1 | 1 -> 2 -> 3 |
| after node 1 | 1 -> None | 2 | 2 -> 3 |
| after node 2 | 2 -> 1 -> None | 3 | 3 |
| after node 3 | 3 -> 2 -> 1 -> None | None | (empty) |

If step 2 is done before step 1, `curr.next` is overwritten and the reference to node 2 is lost. The recursive version (reverse the rest, then make `head.next.next = head` and `head.next = None`) is elegant but uses $O(n)$ stack space and hits Python's recursion limit for long lists; prefer the iterative one unless recursion is requested.

**Reversing a sublist** (positions $m$ to $n$) uses a dummy and **head insertion**: walk `prev` to the node before position $m$; then, $n-m$ times, take the node after the current sublist tail and move it to the front of the sublist. **Reversing in groups of $k$** checks that $k$ nodes remain, reverses them, and connects the reversed group to the previous group's tail; groups shorter than $k$ at the end are left as they are.

### Fast and slow pointers

Two pointers moving through the list at different speeds solve several problems in $O(1)$ space.

**Middle of the list.** `slow` moves one step, `fast` two; when `fast` reaches the end, `slow` is at the middle. With the loop condition `while fast and fast.next`, an even-length list returns the second of the two middle nodes; starting `fast` at `head.next` returns the first, which is what merge sort needs to split evenly.

**Floyd's cycle detection.** Start both pointers at the head. In each round move the slow pointer by one link and the fast pointer by two, provided the fast pointer and its next node both exist. The two-step move may land on `None` if the next node is the last one. Compare node identities after the move. Comparing before the first move would report a false match at the head. In a finite list with no cycle, the fast pointer eventually reaches the last node or goes past it. Two different positive distances cannot reach the same node along an acyclic chain.

If there is a cycle, let $a$ be the number of links from the head to the first node in the cycle. Let $c$ be the number of links around the cycle. Once the slow pointer enters the cycle, both pointers are in it. The fast pointer moves one extra link per round, so their relative positions change by one modulo $c$. Within at most $c$ more rounds they reach the same cycle node. This proves detection in $O(a+c)$ time and $O(1)$ extra space.

**Finding the entry node.** Suppose the first positive-time meeting occurs after $t$ slow steps. The fast pointer has taken $2t$ steps. Both are in the cycle, so two path lengths that reach the same cycle node differ by a multiple of $c$. Thus $2t-t=t$ is divisible by $c$. At the meeting, the slow pointer has traveled $t-a$ links within the cycle. Reset one pointer to the head and keep the other at the meeting node. After both move $a$ steps at speed one, the reset pointer is at the entry. The other has traveled a total of $(t-a)+a=t$ links inside the cycle, which is a whole number of laps from the entry. The reset pointer stays outside the cycle until then, so they cannot meet earlier. This proof includes a cycle starting at the head, where $a=0$ and the reset can immediately identify the entry.

For example, let node 5 point back to node 3 in the path $1\to2\to3\to4\to5$. The slow and fast pointers land on $(2,3)$, then $(3,5)$, then $(4,4)$. Reset one to node 1. The next pairs are $(2,5)$ and $(3,3)$. The list has $a=2$ and $c=3$, and the first meeting took $t=3$ slow steps.

**Follow-up.** The input is an array of $n+1$ integers in $1,\ldots,n$, and exactly one distinct value is repeated. You may neither mutate the array nor store a second array. How can you find the duplicate?

**Solution.** View each index $i$ as a node with a single outgoing edge to index $\mathrm{nums}[i]$. Start at index $0$, which cannot be the destination of any edge. All later indices lie in the finite set $1,\ldots,n$, so the walk reaches a cycle. The entry is reached by two different predecessor indices: one from the path starting at zero, and one from inside the cycle. Both array entries store the entry index as their value. Therefore the cycle entry is a repeated value, and the promise identifies it as the answer. Run the same two-pointer algorithm with an array lookup in place of each pointer move.

**Deleting the $n$-th node from the end.** Assume $1\le n\le L$ for a list of length $L$. Start both pointers at a dummy node just before the head. Take $n+1$ steps with the fast pointer, then move both one step at a time until the fast pointer becomes $\mathtt{None}$. Treat the dummy as position zero and $\mathtt{None}$ as position $L+1$. The slow pointer is now at position $(L+1)-(n+1)=L-n$. The node to remove is at position $L-n+1$, so bypass it by writing `slow.next = slow.next.next`. For $n=L$, the slow pointer stays at the dummy and the same assignment removes the head.

### Merging and sorting

**Merging two sorted lists** with a dummy and a `tail` pointer: repeatedly attach the smaller head to `tail`, then attach the remainder of the non-empty list. No new nodes are allocated: lists merge by rewiring pointers, which arrays cannot do without auxiliary storage. This makes linked lists well suited to **merge sort**: find the middle, split, sort each half recursively, merge: $O(n\log n)$ time and $O(\log n)$ stack space (or $O(1)$ with a bottom-up iterative version).

**Palindrome check in $O(1)$ space**: find the middle, reverse the second half, compare the halves node by node, and (politely) reverse the second half back to restore the input.

**Intersection of two lists**: two pointers walk their lists and, on reaching the end, switch to the other list's head; they meet at the intersection node after at most $m+n$ steps, because both have then walked the same total distance (the lengths of the two private prefixes plus the shared suffix), or both reach `None` together if the lists do not intersect.

**Copying a list with random pointers**: a dictionary from original nodes to copies (two passes: create copies, then set `next` and `random` through the map); an $O(1)$-extra-space version interleaves copies with originals.

## LRU cache

A least-recently-used cache supports `get(key)` and `put(key, value)` in $O(1)$, evicting the least recently used entry when capacity is exceeded. A hash map alone gives fast lookup but cannot tell which entry is least recently used; a linked list alone tracks recency but cannot find keys quickly. Combining them, a dictionary maps keys to nodes of a doubly linked list ordered by recency, with dummy head and tail nodes: `get` moves the node to the front; `put` inserts or updates and moves to the front, evicting the node before the tail when over capacity. Every operation is a dictionary access plus a constant number of pointer updates. In Python, `collections.OrderedDict` with `move_to_end` and `popitem(last=False)` provides the same in a few lines, but interviewers usually want the explicit structure, which also generalizes (an LFU cache keeps one doubly linked list per frequency and a pointer to the minimum frequency).

## Stacks

A stack is a last-in, first-out collection: `push` adds on top, `pop` removes from the top, both $O(1)$ (a Python list's `append` and `pop`). Stacks appear whenever **the most recently opened, unresolved item must be handled first**: matching brackets, nested expressions, function calls (the call stack), undo, depth-first search, backtracking, and parsing.

**Valid parentheses.** Push each opening bracket; on a closing bracket, the stack's top must be the matching opening bracket, which is popped. At the end the stack must be empty. The invariant: the stack holds the unmatched opening brackets in the order they were opened.

**Min stack.** Support `getMin` in $O(1)$ by storing, with each element, the minimum of the stack up to and including it (or a second stack of minima).

**Queues from stacks and stacks from queues.** A queue from two stacks has $O(1)$ amortized operations (Chapter 108). A stack from one queue rotates the queue after each push so that the newest element is at the front: $O(n)$ per push.

**Expression evaluation.** Reverse Polish notation is evaluated with one stack of operands. Infix expressions with `+`, `-`, `*`, `/` and parentheses are evaluated by Dijkstra's shunting-yard algorithm (an operator stack and an operand stack, with precedence deciding when to apply pending operators) or, for the "basic calculator" problems, by a running sign and a stack that saves the current result and sign when a parenthesis opens. Integer division in these problems usually truncates towards zero, which in Python is `int(a / b)` for moderate values, not `a // b` (Chapter 106).

**Decode string** (`3[a2[c]]` becomes `accaccacc`): on `[`, push the current string and repeat count and start fresh; on `]`, pop and combine. **Simplify a Unix path**: split on `/`, push directory names, pop on `..`, ignore `.` and empty parts. **Asteroid collision**: a stack of surviving asteroids, where a left-moving asteroid destroys right-moving ones on top of the stack while it is larger.

## Queues and deques

A queue is first-in, first-out; in Python use `collections.deque` (`append`, `popleft`), never `list.pop(0)` (Chapter 106). Queues schedule work in arrival order: breadth-first search (Chapter 116), level-order traversal (Chapter 114), producer–consumer pipelines, round-robin scheduling, and simulations. A deque supports both ends in $O(1)$ and is the structure for monotonic windows below and for 0–1 BFS (Chapter 116).

### Practice with a stack built from one queue

A stack removes the newest item first. A queue removes the oldest. To make the queue provide stack order, maintain the newest item at its front. On push, append the new item at the back and rotate each old item from the front to the back exactly once. Pop then removes the front.

```python
from collections import deque


class StackFromQueue:
    def __init__(self):
        self.items = deque()

    def push(self, value):
        old_size = len(self.items)
        self.items.append(value)
        for _ in range(old_size):
            self.items.append(self.items.popleft())

    def pop(self):
        return self.items.popleft()


stack_from_queue = StackFromQueue()
for value in (1, 2, 1):
    stack_from_queue.push(value)
assert [stack_from_queue.pop() for _ in range(3)] == [1, 2, 1]
try:
    stack_from_queue.pop()
except IndexError:
    pass
else:
    raise AssertionError("an empty pop should fail")
```

After rotating the old items, their relative order is preserved and the new item is in front, so the invariant holds by induction over pushes and pops. Push takes $O(n)$ time for $n$ old items. Pop takes $O(1)$. The code uses only tail insertion and head removal from the deque.

## Monotonic stacks

A monotonic stack keeps its elements in sorted order from bottom to top by popping, before each push, every element that the new element **dominates** (makes useless for all future queries). The canonical problem is the **next greater element**: for each index, the first index to its right with a strictly larger value.

```python
# fragment
def next_greater(nums):
    result = [-1] * len(nums)
    stack = []                       # indices whose next greater element is not yet known; values decreasing
    for i, x in enumerate(nums):
        while stack and nums[stack[-1]] < x:
            result[stack.pop()] = x  # x is the first greater element to the right of the popped index
        stack.append(i)
    return result
```

*Why popping is safe.* When `x` arrives and `nums[j] < x` for the index `j` on top, `x` is the first greater element to the right of `j` (every element between them was smaller than or equal to `nums[j]`, otherwise `j` would already have been popped), so `j`'s answer is final and `j` is no longer needed. *Why it is linear.* Each index is pushed once and popped at most once, so the total work is $O(n)$ despite the nested `while` (the amortized argument of Chapter 108).

*Choosing the direction and strictness.* For "next greater", keep a decreasing stack and pop smaller elements; for "next smaller", keep an increasing stack and pop larger ones. Whether to pop on `<` or `<=` decides how equal values are treated: popping on `<` leaves equal values on the stack, so an element's "next greater" skips over equal values (strictly greater); popping on `<=` would make an equal element count as resolving. Many bugs are a wrong choice here, which only shows on inputs with duplicates.

**Daily temperatures** is next greater with distances (`i - j`). **Circular next greater** iterates over the array twice (indices modulo $n$), pushing only during the first pass. **Stock span** (the number of consecutive previous days with price at most today's) is the previous-greater query.

**Largest rectangle in a histogram.** For each bar, the largest rectangle using its full height extends left and right until the first lower bars. With an increasing stack of indices, when a lower bar arrives at index `i`, each popped bar of height $h$ has its right boundary at `i` (the first lower bar to the right) and its left boundary just after the new stack top (the first lower bar to the left, since bars between them were popped earlier by lower-or-equal bars), so its width is `i - stack[-1] - 1`, or `i` if the stack is empty. A sentinel bar of height 0 at the end flushes the stack. $O(n)$. The width formula is the step that readers most often derive incorrectly; the laboratory checks the algorithm against brute force. The **maximal rectangle of 1s in a binary matrix** applies the histogram algorithm to each row's column heights: $O(mn)$.

**Trapping rain water.** The water above index $i$ is $`\min(\text{maxLeft}_i,\text{maxRight}_i)-h_i`$ (if positive). Three solutions: prefix and suffix maxima arrays ($O(n)$ time and space); a monotonic stack that fills water layer by layer between a bar and the previous higher bar; and two pointers in $O(1)$ space. The two-pointer version moves the side with the smaller running maximum: if `left_max <= right_max`, the water at `left` is determined by `left_max`, because the true right maximum for `left` is at least `right_max`, which is at least `left_max`; so the left side's answer is final, and `left` advances.

**Sum of subarray minimums.** Each element `a[i]` is the minimum of the subarrays that start after the previous smaller element and end before the next smaller element; with $L_i$ and $R_i$ the distances to those, it contributes $a_i L_i R_i$. Equal values must be counted once: use "previous strictly smaller" on one side and "next smaller or equal" on the other. Two monotonic stack passes give $O(n)$. This "contribution technique" (count how many subarrays each element dominates) recurs in many hard problems.

**Remove $k$ digits to make the smallest number** keeps an increasing stack of digits, popping larger previous digits while removals remain: a greedy algorithm (Chapter 121) implemented with a monotonic stack.

### The same histogram with start positions

A monotonic stack can store a bar's height and where that height first became possible. When a shorter bar arrives, pop taller entries and compute their area up to, but excluding, the current bar. Each pop also gives the shorter height an earlier start because every bar since that start was at least as tall as the height being popped. If an equal-height entry is already on the stack, keep the earlier start. A final zero-height sentinel finishes the positive rectangles that extend to the end of the histogram.

```python
def histogram_start_positions(heights):
    stack = []
    best = 0
    for right in range(len(heights) + 1):
        height = heights[right] if right < len(heights) else 0
        start = right
        while stack and stack[-1][1] > height:
            start, taller = stack.pop()
            best = max(best, taller * (right - start))
        if not stack or stack[-1][1] < height:
            stack.append((start, height))
    return best

def histogram_reference(heights):
    return max(
        (min(heights[i:j]) * (j - i)
         for i in range(len(heights)) for j in range(i + 1, len(heights) + 1)),
        default=0,
    )

for heights in ([], [0], [2, 2, 2], [2, 1, 5, 6, 2, 3], [3, 2, 1], [1, 2, 3]):
    assert histogram_start_positions(heights) == histogram_reference(heights)
```

For heights 2, 4 and 3, the third bar ends the width-one rectangle of height 4. That pop gives height 3 a start at position 1, so it can later span bars 4 and 3 for area 6. The earliest bar of height 2 can span all three bars, also giving area 6. Heights are nonnegative. Every entry is pushed and popped at most once, which gives linear time and linear worst-case stack space.

### Find the nearest strictly smaller neighbour on both sides

**Interview prompt.** For every position, return the indices of the nearest strictly smaller element to the left and right. Use `None` when a side has no such element. In $[3,1,1,2]$, the second 1 is the left answer for 2, and the first 1 is the right answer for 3. Neither 1 is strictly smaller than the other.

**Worked answer.** For the left answers, scan left to right with a stack of candidate indices. At index $i$, pop every candidate with value at least the new value. The top now points to the closest smaller candidate, if any. An index that was popped by a later position could never be the best answer for a future position. Whenever its value is small enough to qualify, the later position that removed it has a value no larger and is closer. This argument also explains why equal candidates can be removed. Include the current index after reading its answer.

Run the same rule right to left to get the right answers. This exercise asks for strict inequality on both sides. A separate problem that counts subarrays by assigning their minimum to exactly one index may instead give one side a non-strict comparison to resolve equal minima.

```python
def nearest_strictly_smaller(values):
    def scan(indices):
        answer = [None] * len(values)
        stack = []
        for i in indices:
            while stack and values[stack[-1]] >= values[i]:
                stack.pop()
            if stack:
                answer[i] = stack[-1]
            stack.append(i)
        return answer

    return scan(range(len(values))), scan(range(len(values) - 1, -1, -1))

assert nearest_strictly_smaller([3, 1, 1, 2]) == (
    [None, None, None, 2], [1, None, None, None]
)
assert nearest_strictly_smaller([2, 2]) == ([None, None], [None, None])
assert nearest_strictly_smaller([]) == ([], [])
```

Each index is pushed once and popped at most once in each pass, so both scans together take $O(n)$ time. The arrays and the stack use $O(n)$ space.

## Monotonic deques

**Sliding window maximum.** For each window of size $k$, report the maximum. Keep a deque of indices whose values are decreasing from front to back. When a new element arrives, pop from the back all indices with values at most the new value (they can never be the maximum of a future window, because the new element is larger and stays longer); push the new index; pop from the front if it has left the window; the front is the maximum. Indices, not values, are stored so that expiry can be detected. Each index enters and leaves once: $O(n)$, against $O(nk)$ naively or $O(n\log k)$ with a heap.

**Shortest subarray with sum at least $k$, with negative numbers.** With prefix sums $P$, we need for each $j$ the largest $i< j$ with $P_j-P_i\ge k$. Keep a deque of indices with increasing prefix sums: pop from the front while $P_j-P_{\text{front}}\ge k$ (recording lengths; such an `i` will never give a shorter subarray for a later `j`); pop from the back while $P_{\text{back}}\ge P_j$ (a later, smaller prefix sum is a better start for all future `j`). $O(n)$. This is the problem where the sliding window of Chapter 111 fails because of negative values.

**Constrained subsequence sum** and other dynamic programs whose transition takes a maximum over a sliding window of previous states use the same deque to make each transition $O(1)$ amortized (Chapter 120).

### Follow equal maxima past the edge of a window

Find the maximum in each length-three window of $[4,4,1,2,0]$. Keep a deque, a queue that allows removal from either end. Store indices in increasing order and keep their values decreasing from front to back. If a new value equals an older value, keep the newer one. It can supply the same maximum for as long as the older one could and stays in the window longer.

After reading index 0 the deque holds $[0]$. At index 1 the second 4 removes the first 4 from the back, leaving $[1]$. At index 2 the value 1 joins, giving $[1,2]$, so the maximum is 4. At index 3, the value 2 removes index 2, leaving $[1,3]$, and the next maximum remains 4. At index 4, the window begins at index 2, so index 1 expires from the front. Index 4 then joins to make $[3,4]$, and the next maximum is 2. The outputs are $[4,4,2]$.

```python
from collections import deque

def maxima_with_indices(values, size):
    if not 1 <= size <= len(values):
        raise ValueError("window size must fit the input")
    candidates = deque()
    maxima = []
    for end, value in enumerate(values):
        while candidates and candidates[0] <= end - size:
            candidates.popleft()
        while candidates and values[candidates[-1]] <= value:
            candidates.pop()
        candidates.append(end)
        if end + 1 >= size:
            maxima.append(values[candidates[0]])
    return maxima

assert maxima_with_indices([4, 4, 1, 2, 0], 3) == [4, 4, 2]
assert maxima_with_indices([3, 3], 1) == [3, 3]
assert maxima_with_indices([3, 3], 2) == [3]
```

Each index enters once and leaves at most once, even though a single arrival can remove several candidates. This bounds total deque operations by a constant times the input length. At most one window's indices are present at a time.

## Theory of pointer and stack structures

The sections above give the mechanics and the key correctness arguments. This section adds four results that expert interviewers use as follow-ups: how long cycle detection takes and how to make it cheaper; what structure a monotonic stack actually builds; how to maintain the aggregate of a queue under any associative operation; and how good LRU is as a caching policy, which has a precise answer in competitive analysis.

### Cycle detection: how many steps, and Brent's improvement

Let the sequence $x_0,x_1=f(x_0),\dots$ have a tail of length $\mu$ (the index of the cycle's entrance) and a cycle of length $\lambda$. In Floyd's algorithm the slow pointer enters the cycle after $\mu$ steps; at that moment the fast pointer is already in the cycle, at some distance behind the slow one along the cycle, which is less than $\lambda$. Each further step closes that distance by one, so they meet within $\lambda-1$ more steps: the meeting happens after at most $\mu+\lambda$ steps of the slow pointer, that is, at most $3(\mu+\lambda)$ evaluations of $f$ (one for the slow pointer, two for the fast). Finding $\mu$ then costs $2\mu$ more evaluations and finding $\lambda$ another $\lambda$.

**Brent's algorithm** (1980) saves evaluations by moving only one pointer. The hare advances one step at a time; the tortoise stays put and is teleported to the hare's position whenever the number of steps since the last teleport reaches a power of two. Once the window length $2^j$ is at least $\lambda$ and the tortoise is inside the cycle, the hare returns to the tortoise within $\lambda$ steps, and the number of steps since the teleport *is* $\lambda$, read off directly. The tortoise sits at position $2^j-1$ during the window of length $2^j$, so both conditions hold once $2^j>\max(\mu,\lambda)$, and the total number of hare steps is at most about $2\max(\mu,\lambda)+\lambda$; and finding $\mu$ afterwards takes two pointers $\lambda$ apart moving together. Both algorithms use $O(1)$ memory, which is their point: storing visited values in a hash set finds $\mu$ and $\lambda$ with $\mu+\lambda$ evaluations but $O(\mu+\lambda)$ memory. Pollard's rho factorisation and the analysis of pseudo-random generators use these algorithms on implicit sequences that cannot be stored.

```python
import random

def t112_floyd(f, x0):
    """Returns (mu, lam, evaluations of f)."""
    calls = 0
    def F(x):
        nonlocal calls
        calls += 1
        return f(x)
    slow, fast = F(x0), F(F(x0))
    while slow != fast:
        slow, fast = F(slow), F(F(fast))
    mu, slow = 0, x0
    while slow != fast:
        slow, fast, mu = F(slow), F(fast), mu + 1
    lam, fast = 1, F(slow)
    while slow != fast:
        fast, lam = F(fast), lam + 1
    return mu, lam, calls

def t112_brent(f, x0):
    calls = 0
    def F(x):
        nonlocal calls
        calls += 1
        return f(x)
    power = lam = 1
    tortoise, hare = x0, F(x0)
    while tortoise != hare:
        if power == lam:                   # start a new window twice as long
            tortoise, power, lam = hare, power * 2, 0
        hare, lam = F(hare), lam + 1
    tortoise = hare = x0
    for _ in range(lam):
        hare = F(hare)
    mu = 0
    while tortoise != hare:
        tortoise, hare, mu = F(tortoise), F(hare), mu + 1
    return mu, lam, calls

def t112_brute(f, x0):
    seen, x, i = {}, x0, 0
    while x not in seen:
        seen[x], x, i = i, f(x), i + 1
    return seen[x], i - seen[x]

t112_rng = random.Random(112)
t112_ratio_floyd = t112_ratio_brent = 0
for _ in range(300):
    size = t112_rng.randint(2, 5000)
    table = [t112_rng.randrange(size) for _ in range(size)]
    f = table.__getitem__
    mu, lam = t112_brute(f, 0)
    fm, fl, fc = t112_floyd(f, 0)
    bm, bl, bc = t112_brent(f, 0)
    assert (fm, fl) == (bm, bl) == (mu, lam)
    t112_ratio_floyd += fc / (mu + lam)
    t112_ratio_brent += bc / (mu + lam)
print(f'evaluations per (mu + lambda), mean over 300 random mappings: '
      f'Floyd {t112_ratio_floyd / 300:.2f}, Brent {t112_ratio_brent / 300:.2f}')
```

On 300 random mappings of sizes up to 5,000, both algorithms recover the same $\mu$ and $\lambda$ as the hash-set method. Floyd's algorithm used 3.91 evaluations of $f$ per element of the tail and cycle on average and Brent's 3.06, a saving of about 22% in this measurement.

### What a monotonic stack builds: the Cartesian tree

For an array of distinct values, the **Cartesian tree** is the binary tree whose root is the position of the minimum, whose left subtree is the Cartesian tree of the elements to its left, and whose right subtree is that of the elements to its right. It is a heap in values and a binary search tree in positions (its inorder traversal lists positions $0,1,\dots,n-1$). A monotonic stack builds it in $O(n)$ time. The stack holds the **right spine** of the tree built so far, the path from the root following right children, which is increasing in value. When $a_i$ arrives, every spine element larger than $a_i$ must lie in the left subtree of $a_i$ (they are to its left and larger), so they are popped, and the last one popped, the root of that chain, becomes the left child of $a_i$; $a_i$ becomes the right child of the new top of the stack, the nearest smaller element to its left; and $a_i$ is pushed as the new end of the spine. Each position is pushed and popped once, so the construction is linear.

This explains why so many monotonic-stack problems work. In the Cartesian tree, the parent of $i$ is the larger of its previous-smaller and next-smaller elements; the subtree of $i$ spans exactly the range between them, so the "contribution" counts of the earlier section (the number of subarrays in which $a_i$ is the minimum) are the subtree's left and right extents; and the minimum of any range $a_l,\dots,a_r$ is at the lowest common ancestor of $l$ and $r$. That last fact, combined with an $O(n)$-preprocessing, $O(1)$-query LCA structure, gives the optimal range-minimum structure of Bender and Farach-Colton (Chapter 124).

### Aggregates over a queue: two stacks for any associative operation

A sliding-window maximum uses a monotonic deque, which depends on the operation being a maximum. When the window aggregate is some other **associative** operation, such as a sum without an inverse (a minimum over floating-point keys, a gcd, a product of matrices, a composition of functions), the two-stack queue of Chapter 108 extends to it. Each stack entry stores a value and an aggregate. The back stack's entries store the aggregate of all back elements from the oldest of them up to that entry; the front stack, filled by transferring the back stack when the front is empty, stores at each entry the aggregate from that entry to the newest element of the front. The aggregate of the whole queue in order is the front top's aggregate combined with the back top's aggregate, in that order, so no commutativity is needed. A pop takes the front top; when the front is empty, it transfers all back elements, recomputing aggregates as they are pushed. Every element is transferred at most once, so with the potential "number of elements in the back stack", every operation costs $O(1)$ amortised.

```python
def t112_cartesian_tree(a):
    """Min-rooted Cartesian tree by a monotonic stack; returns parent indices (-1 for the root)."""
    parent, stack = [-1] * len(a), []
    for i, x in enumerate(a):
        last = -1
        while stack and a[stack[-1]] > x:
            last = stack.pop()
        if last != -1:
            parent[last] = i                  # the popped chain hangs as i's left subtree
        if stack:
            parent[i] = stack[-1]             # i is the right child of the new top
        stack.append(i)
    return parent

def t112_cartesian_brute(a, lo, hi, up, parent):
    if lo >= hi:
        return
    m = min(range(lo, hi), key=a.__getitem__)
    parent[m] = up
    t112_cartesian_brute(a, lo, m, m, parent)
    t112_cartesian_brute(a, m + 1, hi, m, parent)

def t112_lca(parent, u, v):
    ancestors = set()
    while u != -1:
        ancestors.add(u); u = parent[u]
    while v not in ancestors:
        v = parent[v]
    return v

for _ in range(300):
    n = t112_rng.randint(1, 40)
    a = t112_rng.sample(range(1000), n)
    fast, slow = t112_cartesian_tree(a), [None] * n
    t112_cartesian_brute(a, 0, n, -1, slow)
    assert fast == slow
    for _ in range(10):
        i, j = sorted(t112_rng.sample(range(n), 2)) if n > 1 else (0, 0)
        assert t112_lca(fast, i, j) == min(range(i, j + 1), key=a.__getitem__)
print('stack-built Cartesian trees match the recursive definition; LCA equals range-minimum position')

class t112_AggregateQueue:
    """FIFO queue with O(1) amortised aggregate under any associative operation."""
    def __init__(self, op):
        self.op, self.front, self.back = op, [], []    # front: (value, aggregate of value..oldest-last order)
        self.moves = 0
    def push(self, x):
        agg = self.op(self.back[-1][1], x) if self.back else x
        self.back.append((x, agg))
    def pop(self):
        if not self.front:
            while self.back:                            # each element is moved at most once
                x, _ = self.back.pop()
                self.moves += 1
                agg = self.op(x, self.front[-1][1]) if self.front else x
                self.front.append((x, agg))
        return self.front.pop()[0]
    def aggregate(self):
        if self.front and self.back:
            return self.op(self.front[-1][1], self.back[-1][1])
        return (self.front or self.back)[-1][1]

def t112_matmul(p, q):                                  # 2x2 integer matrices: associative, not commutative
    return ((p[0][0] * q[0][0] + p[0][1] * q[1][0], p[0][0] * q[0][1] + p[0][1] * q[1][1]),
            (p[1][0] * q[0][0] + p[1][1] * q[1][0], p[1][0] * q[0][1] + p[1][1] * q[1][1]))
t112_queue, t112_reference, t112_ops = t112_AggregateQueue(t112_matmul), [], 0
for _ in range(20000):
    if t112_reference and t112_rng.random() < 0.45:
        assert t112_queue.pop() == t112_reference.pop(0)
    else:
        m = ((t112_rng.randint(-2, 2), t112_rng.randint(-2, 2)), (t112_rng.randint(-2, 2), t112_rng.randint(-2, 2)))
        t112_queue.push(m); t112_reference.append(m)
    t112_ops += 1
    if t112_reference and len(t112_reference) <= 8:
        expected = t112_reference[0]
        for m in t112_reference[1:]:
            expected = t112_matmul(expected, m)
        assert t112_queue.aggregate() == expected
print(f'aggregate queue: product of the queued matrices correct; {t112_queue.moves} transfers in {t112_ops} operations')
```

The stack-built trees match the recursive definition on 300 random arrays, and the lowest common ancestor of two positions is always the position of the range minimum. The aggregate queue maintains the ordered product of 2×2 integer matrices, a non-commutative operation, correctly through 20,000 random pushes and pops, with 10,644 transfers in total, fewer than one per operation as the amortised argument requires.

### How good is LRU? Competitive analysis of paging

A cache of $k$ pages serves a sequence of requests; a **miss** occurs when the requested page is absent and must be loaded, evicting another if the cache is full. Online policies (LRU, FIFO) decide without seeing future requests. **Belady's rule** (1966), evicting the page whose next request is farthest in the future, minimises misses among all policies, including offline ones. *Proof sketch by exchange.* Take an optimal schedule that agrees with Belady's for the first $t$ evictions and evicts page $q$ at step $t+1$ where Belady evicts $p$, whose next request is later than that of $q$. Modify the schedule to evict $p$ instead and keep $q$, and from then on mirror the original schedule with $p$ and $q$ exchanged until the original first requests $p$ or evicts $q$; since $q$ is requested before $p$, the modified schedule never misses where the original hit, and it agrees with Belady's for one more eviction. Induction completes the proof.

An online algorithm is **$c$-competitive** if its misses on every sequence are at most $c$ times the optimal offline number plus a constant. Sleator and Tarjan (1985) proved two theorems.

**LRU is $k$-competitive.** Partition the request sequence into **phases**: each phase is a maximal stretch containing at most $k$ distinct pages, so each phase after the first starts with the $(k+1)$-th distinct page since the previous phase began. Within a phase, LRU misses at most once per distinct page: once a page is loaded during the phase, the pages requested since then are among the phase's at most $k$ distinct pages, so the page stays among the $k$ most recently used until the phase ends. So LRU misses at most $k$ times per phase. Any algorithm, including the optimal one, misses at least once in each window consisting of a phase after its first request together with the first request of the next phase: that window requests $k$ pages distinct from the phase's first page (which is in the cache at the window's start), and only $k-1$ other pages fit. Hence LRU's misses are at most $k$ times the optimum plus $k$.

**No deterministic online policy is better than $k$-competitive.** With $k+1$ pages, an adversary always requests the one page not in the online algorithm's cache, so the online algorithm misses on every request. Belady's rule, on the same sequence, misses at most about once every $k$ requests: after a miss, it evicts the page requested farthest in the future, and the $k$ pages it keeps cover the next $k-1$ distinct requests at least. So the ratio approaches $k$.

Competitive analysis is a worst-case lens; on real traces, where requests are skewed towards recently used pages, LRU is much closer to optimal than $k$ times, and randomisation helps even in the worst case (the randomised marking algorithm of Fiat et al., 1991, is $2H_k$-competitive, with $H_k$ the harmonic number, and no randomised algorithm beats $H_k$).

```python
from collections import OrderedDict, deque

def t112_misses(policy, requests, k):
    if policy == 'LRU':
        cache, misses = OrderedDict(), 0
        for p in requests:
            if p in cache:
                cache.move_to_end(p)
            else:
                misses += 1
                if len(cache) == k:
                    cache.popitem(last=False)
                cache[p] = True
        return misses
    if policy == 'FIFO':
        cache, order, misses = set(), deque(), 0
        for p in requests:
            if p not in cache:
                misses += 1
                if len(cache) == k:
                    cache.discard(order.popleft())
                cache.add(p); order.append(p)
        return misses
    # Belady: evict the page whose next request is farthest in the future
    next_use, upcoming = [0] * len(requests), {}
    for i in range(len(requests) - 1, -1, -1):
        next_use[i] = upcoming.get(requests[i], float('inf'))
        upcoming[requests[i]] = i
    cache, misses = {}, 0                     # page -> index of its next request
    for i, p in enumerate(requests):
        if p not in cache:
            misses += 1
            if len(cache) == k:
                victim = max(cache, key=cache.get)
                del cache[victim]
        cache[p] = next_use[i]
    return misses

t112_k = 8
t112_cyclic = [i % (t112_k + 1) for i in range(9000)]          # the adversary's sequence
t112_zipf = [min(int(1 / (1 - t112_rng.random()) ** 1.2), 200) for _ in range(9000)]
for t112_name, t112_seq in (('cyclic over k+1 pages', t112_cyclic), ('skewed random', t112_zipf)):
    counts = {p: t112_misses(p, t112_seq, t112_k) for p in ('LRU', 'FIFO', 'OPT')}
    print(f'{t112_name}: misses {counts}, LRU/OPT = {counts["LRU"] / counts["OPT"]:.2f}')
    assert counts['OPT'] <= min(counts['LRU'], counts['FIFO'])
```

With $k=8$ and the adversary's cyclic sequence over 9 pages, LRU and FIFO miss all 9,000 requests and Belady's rule misses 1,132, a ratio of 7.95, close to $k=8$. On a skewed random sequence, LRU misses 2,193 times, FIFO 2,818 and Belady 1,368: LRU is within a factor 1.6 of optimal, the typical behaviour that the worst-case bound does not describe.

## Implementation laboratory

The laboratory implements the chapter's algorithms, with helpers to convert between Python lists and linked lists, and checks each against a direct computation on random inputs.

```python
import random
from collections import deque, OrderedDict

rng = random.Random(112)

class ListNode:
    def __init__(self, val=0, next=None):
        self.val, self.next = val, next

def build(values):
    dummy = tail = ListNode()
    for v in values:
        tail.next = ListNode(v); tail = tail.next
    return dummy.next

def to_list(head, limit=10_000):
    out = []
    while head and len(out) < limit:
        out.append(head.val); head = head.next
    return out

def reverse(head):
    prev, curr = None, head
    while curr:
        nxt = curr.next; curr.next = prev; prev = curr; curr = nxt
    return prev

def reverse_between(head, m, n):            # 1-indexed positions m..n
    dummy = ListNode(0, head); prev = dummy
    for _ in range(m - 1):
        prev = prev.next
    tail = prev.next                          # will become the end of the reversed segment
    for _ in range(n - m):                    # head insertion
        moved = tail.next
        tail.next = moved.next
        moved.next = prev.next
        prev.next = moved
    return dummy.next

def reverse_k_group(head, k):
    dummy = ListNode(0, head); group_prev = dummy
    while True:
        kth = group_prev
        for _ in range(k):
            kth = kth.next
            if kth is None:
                return dummy.next
        group_next = kth.next
        prev, curr = group_next, group_prev.next
        while curr is not group_next:
            nxt = curr.next; curr.next = prev; prev = curr; curr = nxt
        first = group_prev.next
        group_prev.next = kth
        group_prev = first

def remove_nth_from_end(head, n):
    dummy = ListNode(0, head); fast = slow = dummy
    for _ in range(n + 1):
        fast = fast.next
    while fast:
        fast = fast.next; slow = slow.next
    slow.next = slow.next.next
    return dummy.next

def merge(a, b):
    dummy = tail = ListNode()
    while a and b:
        if a.val <= b.val:
            tail.next, a = a, a.next
        else:
            tail.next, b = b, b.next
        tail = tail.next
    tail.next = a or b
    return dummy.next

def sort_list(head):
    if head is None or head.next is None:
        return head
    slow, fast = head, head.next            # slow ends at the first middle: even split
    while fast and fast.next:
        slow, fast = slow.next, fast.next.next
    second, slow.next = slow.next, None
    return merge(sort_list(head), sort_list(second))

def is_palindrome(head):
    slow = fast = head
    while fast and fast.next:
        slow, fast = slow.next, fast.next.next
    second = reverse(slow); first, p = head, second; ok = True
    while p:
        if p.val != first.val:
            ok = False; break
        p, first = p.next, first.next
    reverse(second)                          # restore the input
    return ok

for _ in range(800):
    vals = [rng.randint(0, 4) for _ in range(rng.randint(0, 9))]
    assert to_list(reverse(build(vals))) == vals[::-1]
    assert to_list(sort_list(build(vals))) == sorted(vals)
    assert is_palindrome(build(vals)) == (vals == vals[::-1])
    if vals:
        m = rng.randint(1, len(vals)); n = rng.randint(m, len(vals))
        assert to_list(reverse_between(build(vals), m, n)) == vals[:m - 1] + vals[m - 1:n][::-1] + vals[n:]
        k = rng.randint(1, 4)
        expected = []
        for i in range(0, len(vals), k):
            chunk = vals[i:i + k]
            expected += chunk[::-1] if len(chunk) == k else chunk
        assert to_list(reverse_k_group(build(vals), k)) == expected
        nth = rng.randint(1, len(vals))
        assert to_list(remove_nth_from_end(build(vals), nth)) == vals[:len(vals) - nth] + vals[len(vals) - nth + 1:]
    other = sorted(rng.randint(0, 4) for _ in range(rng.randint(0, 5)))
    assert to_list(merge(build(sorted(vals)), build(other))) == sorted(vals + other)

# Floyd's cycle detection and the entrance, on lists with cycles of random shape.
def cycle_entrance(head):
    slow = fast = head
    while fast and fast.next:
        slow, fast = slow.next, fast.next.next
        if slow is fast:                     # identity, not value
            p = head
            while p is not slow:
                p, slow = p.next, slow.next
            return p
    return None
for _ in range(500):
    n = rng.randint(1, 12); nodes = [ListNode(rng.randint(0, 2)) for _ in range(n)]   # repeated values on purpose
    for a, b in zip(nodes, nodes[1:]):
        a.next = b
    entry = rng.choice([None] + list(range(n)))
    if entry is not None:
        nodes[-1].next = nodes[entry]
    found = cycle_entrance(nodes[0])
    assert found is (nodes[entry] if entry is not None else None)

def find_duplicate(nums):                    # n+1 values in 1..n, one repeated
    slow = fast = nums[0]
    while True:
        slow, fast = nums[slow], nums[nums[fast]]
        if slow == fast:
            break
    p = nums[0]
    while p != slow:
        p, slow = nums[p], nums[slow]
    return p
for _ in range(300):
    n = rng.randint(1, 10); dup = rng.randint(1, n)
    vals = list(range(1, n + 1)) + [dup] * rng.randint(1, 3)
    vals = vals[:n + 1] if len(vals) > n + 1 else vals
    vals = [v for v in vals]; rng.shuffle(vals)
    if len(vals) == n + 1 and len(set(vals)) < len(vals):
        expected = next(v for v in set(vals) if vals.count(v) > 1)
        assert find_duplicate(vals) == expected

def get_intersection(a, b):
    p, q = a, b
    while p is not q:
        p = p.next if p else b
        q = q.next if q else a
    return p
shared = build([7, 8]); x = build([1, 2]); x.next.next = shared; y = build([5])
y.next = shared
assert get_intersection(x, y) is shared and get_intersection(build([1]), build([2])) is None

# LRU cache with an explicit doubly linked list, checked against OrderedDict.
class DNode:
    __slots__ = ("key", "val", "prev", "next")
    def __init__(self, key=None, val=None):
        self.key, self.val, self.prev, self.next = key, val, None, None

class LRUCache:
    def __init__(self, capacity):
        self.cap, self.map = capacity, {}
        self.head, self.tail = DNode(), DNode()            # dummies: head.next is most recent
        self.head.next, self.tail.prev = self.tail, self.head
    def _remove(self, node):
        node.prev.next, node.next.prev = node.next, node.prev
    def _push_front(self, node):
        node.prev, node.next = self.head, self.head.next
        self.head.next.prev = node; self.head.next = node
    def get(self, key):
        node = self.map.get(key)
        if node is None:
            return -1
        self._remove(node); self._push_front(node)
        return node.val
    def put(self, key, val):
        if key in self.map:
            node = self.map[key]; node.val = val; self._remove(node)
        else:
            if len(self.map) == self.cap:
                lru = self.tail.prev; self._remove(lru); del self.map[lru.key]
            node = DNode(key, val); self.map[key] = node
        self._push_front(node)

for _ in range(200):
    cap = rng.randint(1, 4); lru, ref = LRUCache(cap), OrderedDict()
    for _ in range(60):
        k = rng.randint(0, 6)
        if rng.random() < 0.5:
            expected = ref[k] if k in ref else -1
            if k in ref:
                ref.move_to_end(k)
            assert lru.get(k) == expected
        else:
            v = rng.randint(0, 100); ref[k] = v; ref.move_to_end(k)
            if len(ref) > cap:
                ref.popitem(last=False)
            lru.put(k, v)

# Stacks: parentheses, RPN, basic calculator, decode string.
def valid_parentheses(s):
    pairs, stack = {")": "(", "]": "[", "}": "{"}, []
    for ch in s:
        if ch in "([{":
            stack.append(ch)
        elif not stack or stack.pop() != pairs[ch]:
            return False
    return not stack
assert valid_parentheses("([]{})") and not valid_parentheses("(]") and not valid_parentheses("((")

def calculate(s):                            # + - ( ) with integers and spaces
    total, num, sign, stack = 0, 0, 1, []
    for ch in s + "+":
        if ch.isdigit():
            num = num * 10 + int(ch)
        elif ch in "+-":
            total += sign * num; num = 0; sign = 1 if ch == "+" else -1
        elif ch == "(":
            stack.append((total, sign)); total, sign = 0, 1
        elif ch == ")":
            total += sign * num; num = 0
            prev_total, prev_sign = stack.pop(); total = prev_total + prev_sign * total
    return total
for expr in ["1 + 1", " 2-1 + 2 ", "(1+(4+5+2)-3)+(6+8)", "-(2+3)", "10-(3-(2-1))"]:
    assert calculate(expr) == eval(expr), expr

def decode_string(s):
    stack, cur, k = [], "", 0
    for ch in s:
        if ch.isdigit():
            k = k * 10 + int(ch)
        elif ch == "[":
            stack.append((cur, k)); cur, k = "", 0
        elif ch == "]":
            prev, times = stack.pop(); cur = prev + cur * times
        else:
            cur += ch
    return cur
assert decode_string("3[a2[c]]") == "accaccacc" and decode_string("2[abc]3[cd]ef") == "abcabccdcdcdef"

# Monotonic structures against brute force.
def brute_next_greater(a):
    return [next((a[j] for j in range(i + 1, len(a)) if a[j] > a[i]), -1) for i in range(len(a))]
def next_greater(a):
    res, st = [-1] * len(a), []
    for i, x in enumerate(a):
        while st and a[st[-1]] < x:
            res[st.pop()] = x
        st.append(i)
    return res

def largest_rectangle(h):
    st, best = [], 0
    for i, x in enumerate(h + [0]):
        while st and h[st[-1]] >= x:
            height = h[st.pop()]
            width = i - st[-1] - 1 if st else i
            best = max(best, height * width)
        st.append(i)
    return best
def brute_rectangle(h):
    return max((min(h[i:j]) * (j - i) for i in range(len(h)) for j in range(i + 1, len(h) + 1)), default=0)

def trap(h):
    left, right, lmax, rmax, water = 0, len(h) - 1, 0, 0, 0
    while left < right:
        lmax, rmax = max(lmax, h[left]), max(rmax, h[right])
        if lmax <= rmax:
            water += lmax - h[left]; left += 1
        else:
            water += rmax - h[right]; right -= 1
    return water
def brute_trap(h):
    return sum(max(0, min(max(h[:i + 1]), max(h[i:])) - h[i]) for i in range(len(h)))

def sum_subarray_mins(a):
    n = len(a); left, right, st = [0] * n, [0] * n, []
    for i in range(n):                       # previous strictly smaller
        while st and a[st[-1]] >= a[i]:
            st.pop()
        left[i] = i - st[-1] if st else i + 1; st.append(i)
    st = []
    for i in range(n - 1, -1, -1):           # next smaller or equal
        while st and a[st[-1]] > a[i]:
            st.pop()
        right[i] = st[-1] - i if st else n - i; st.append(i)
    return sum(a[i] * left[i] * right[i] for i in range(n))

def window_max(a, k):
    dq, out = deque(), []
    for i, x in enumerate(a):
        while dq and a[dq[-1]] <= x:
            dq.pop()
        dq.append(i)
        if dq[0] <= i - k:
            dq.popleft()
        if i >= k - 1:
            out.append(a[dq[0]])
    return out

def shortest_subarray_at_least(a, k):
    P = [0]
    for x in a:
        P.append(P[-1] + x)
    dq, best = deque(), float("inf")
    for j, pj in enumerate(P):
        while dq and pj - P[dq[0]] >= k:
            best = min(best, j - dq.popleft())
        while dq and P[dq[-1]] >= pj:
            dq.pop()
        dq.append(j)
    return best if best != float("inf") else -1
def brute_shortest(a, k):
    lens = [j - i for i in range(len(a)) for j in range(i + 1, len(a) + 1) if sum(a[i:j]) >= k]
    return min(lens) if lens else -1

for _ in range(1500):
    a = [rng.randint(0, 6) for _ in range(rng.randint(0, 10))]
    assert next_greater(a) == brute_next_greater(a)
    assert largest_rectangle(a) == brute_rectangle(a)
    assert trap(a) == brute_trap(a)
    if a:
        assert sum_subarray_mins(a) == sum(min(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1))
        k = rng.randint(1, len(a))
        assert window_max(a, k) == [max(a[i:i + k]) for i in range(len(a) - k + 1)]
    b = [rng.randint(-4, 6) for _ in range(rng.randint(1, 9))]
    t = rng.randint(1, 8)
    assert shortest_subarray_at_least(b, t) == brute_shortest(b, t)
print("linked-list, LRU, stack, monotonic stack and deque checks pass")
```

All checks pass in the recorded run: list reversal, sublist reversal by head insertion, reversal in groups, removal of the $n$-th node from the end (including the head), merging, merge sort, and the palindrome test agree with list operations on 800 random lists; Floyd's algorithm finds the exact cycle entrance node on 500 random lists whose nodes deliberately share values (so a value comparison would fail); the array version finds duplicates; the LRU cache agrees with an `OrderedDict` reference over random operation sequences; the calculator agrees with Python's `eval` on the test expressions; and the monotonic algorithms agree with brute force on 1,500 random arrays, including the histogram width formula, the two-pointer rain-water argument, the asymmetric strictness in the subarray-minimums contribution count, the sliding-window maximum, and the deque solution for shortest subarrays with negative values.

## Interview questions with model answers

**"Why use a dummy node?"** It gives the head a predecessor, so insertion and deletion at the head need no special case, and the result is `dummy.next`.

**"Prove that Floyd's algorithm finds the cycle entrance."** With $a$ the distance to the entrance, $c$ the cycle length and $b$ the meeting offset, $2(a+b)=a+b+kc$ gives $a=(k-1)c+(c-b)$, so a pointer from the head and one from the meeting point, moving one step at a time, meet at the entrance after $a$ steps.

**"Why is a monotonic stack linear?"** Each index is pushed once and popped at most once, so all `while`-loop iterations together are at most $n$.

**"How do you get $O(1)$ `get` and `put` in an LRU cache?"** A hash map from key to node of a doubly linked list ordered by recency; moving a node to the front and evicting the tail's predecessor are constant-time pointer operations.

**"Sliding window maximum: why store indices in the deque?"** To know when the front element has left the window; values alone cannot be expired correctly when duplicates are present.

## Hard interview questions with worked answers

**Q1. "Design a data structure that supports push, pop, and retrieving the maximum, plus 'pop the maximum' (removing the topmost occurrence), all efficiently."** A doubly linked list for stack order plus a sorted structure (a heap with lazy deletion, or a balanced tree / `SortedList`) keyed by (value, insertion counter) for the maximum: push and pop are $O(\log n)$, `peekMax` $O(\log n)$ or $O(1)$, `popMax` $O(\log n)$ by removing the node from the list in $O(1)$ via its reference. Lazy deletion marks removed entries and skips them when they reach the top of the heap (Chapter 115).

**Q2. "Remove duplicates from an unsorted linked list without extra memory. What is the complexity, and how would you improve it with memory?"** Without extra memory: for each node, scan the remainder and delete matching values: $O(n^2)$ time, $O(1)$ space. With a set of seen values: $O(n)$ expected time and $O(n)$ space, using a `prev` pointer that advances only when a node is kept (the same rule as `remove_value`).

**Q3. "For each element of an array, find the number of subarrays in which it is the maximum, with duplicates. Why must the comparisons be asymmetric?"** Element $i$ is the maximum of subarrays starting after the previous greater element and ending before the next greater element. With duplicates, a subarray containing two equal maxima would be counted for both; making one side strict (previous strictly greater) and the other non-strict (next greater or equal) assigns each such subarray to exactly one of the equal elements (with this choice, the rightmost occurrence of the maximum in the subarray, since equal values to the left do not stop the left extension while an equal value to the right does stop the right extension), so the counts sum to the number of subarrays.

## Exercises

**Exercise 112.1.** Reorder a list $L_0\to L_1\to\dots\to L_n$ into $L_0\to L_n\to L_1\to L_{n-1}\to\dots$ in place.

*Solution.* Find the middle, reverse the second half, and interleave the two halves.

```python
def reorder(head):
    if not head:
        return head
    slow = fast = head
    while fast and fast.next:
        slow, fast = slow.next, fast.next.next
    second = reverse(slow.next); slow.next = None
    first = head
    while second:
        n1, n2 = first.next, second.next
        first.next, second.next = second, n1
        first, second = n1, n2
    return head
assert to_list(reorder(build([1, 2, 3, 4, 5]))) == [1, 5, 2, 4, 3]
assert to_list(reorder(build([1, 2, 3, 4]))) == [1, 4, 2, 3]
```

**Exercise 112.2.** Evaluate an expression with `+ - * /` (integer division truncating towards zero) and no parentheses, in one pass.

*Solution.* Keep a stack of terms: push `+num` or `-num` for additive operators; for `*` and `/`, pop the last term, combine it with the number, and push the result; the answer is the sum of the stack.

```python
def calculate2(s):
    stack, num, op = [], 0, "+"
    for i, ch in enumerate(s + "+"):
        if ch.isdigit():
            num = num * 10 + int(ch)
        elif ch in "+-*/":
            if op == "+": stack.append(num)
            elif op == "-": stack.append(-num)
            elif op == "*": stack.append(stack.pop() * num)
            else: stack.append(int(stack.pop() / num))
            op, num = ch, 0
    return sum(stack)
assert calculate2("3+2*2") == 7 and calculate2(" 3/2 ") == 1 and calculate2("14-3/2") == 13 and calculate2("0-7/2") == -3
```

**Exercise 112.3.** Given daily prices, return for each day the number of days until a strictly higher price (0 if none). Which stack, which comparison?

*Solution.* A decreasing stack of indices, popping while the current price is strictly greater than the top's price; the answer for a popped index $j$ is $i-j$. Equal prices remain on the stack, so equal later prices do not count as "higher".

**Exercise 112.4.** Partition a linked list around a value $x$ so that all nodes with values less than $x$ come before the others, preserving the relative order within each group.

*Solution.* Walk the list once, appending each node to one of two lists built behind dummy heads (one for values below $x$, one for the rest), then join the first list's tail to the second list's head and terminate the second list. Reusing the nodes gives $O(n)$ time and $O(1)$ extra space; forgetting to set the last node's `next` to `None` creates a cycle when the original last node belonged to the first group.

```python
import random

class LNode:
    def __init__(self, val, nxt=None): self.val, self.next = val, nxt
def from_list(vals):
    head = None
    for v in reversed(vals): head = LNode(v, head)
    return head
def to_list(head):
    out = []
    while head: out.append(head.val); head = head.next
    return out

def partition_list(head, x):
    lo = lo_tail = LNode(0); hi = hi_tail = LNode(0)
    while head:
        if head.val < x: lo_tail.next = head; lo_tail = head
        else: hi_tail.next = head; hi_tail = head
        head = head.next
    hi_tail.next = None; lo_tail.next = hi.next
    return lo.next

r = random.Random(1124)
for _ in range(400):
    vals = [r.randint(0, 6) for _ in range(r.randint(0, 10))]; x = r.randint(0, 7)
    assert to_list(partition_list(from_list(vals), x)) == [v for v in vals if v < x] + [v for v in vals if v >= x]
```

**Exercise 112.5.** Add two non-negative integers stored as linked lists with the most significant digit first, without reversing the input lists.

*Solution.* Push the digits of each list onto a stack, then pop both stacks together, adding digits and a carry, and prepend each result digit as a new head. The stacks reverse the order without modifying the inputs; time and space $O(m+n)$. A recursive version that first pads the shorter list is the alternative.

```python
def add_msd(l1, l2):
    s1, s2 = [], []
    while l1: s1.append(l1.val); l1 = l1.next
    while l2: s2.append(l2.val); l2 = l2.next
    head, carry = None, 0
    while s1 or s2 or carry:
        total = carry + (s1.pop() if s1 else 0) + (s2.pop() if s2 else 0)
        head = LNode(total % 10, head); carry = total // 10
    return head or LNode(0)

for _ in range(400):
    a, b = r.randint(0, 10**6), r.randint(0, 10**6)
    got = to_list(add_msd(from_list([int(c) for c in str(a)]), from_list([int(c) for c in str(b)])))
    assert int("".join(map(str, got))) == a + b
```

**Exercise 112.6.** Implement a queue with `push`, `pop` and `get_min`, all in amortized $O(1)$.

*Solution.* Two stacks, each storing (value, minimum of the stack up to this element). Push onto the input stack. To pop, if the output stack is empty, move every element from the input stack to it (recomputing the running minimum as they are pushed), then pop from the output stack. The queue's minimum is the smaller of the two stacks' top minima. Each element is moved once, so all operations are amortized $O(1)$ (the same argument as for the queue made of two stacks).

```python
class MinQueue:
    def __init__(self): self.inp, self.out = [], []
    def push(self, x): self.inp.append((x, min(x, self.inp[-1][1]) if self.inp else x))
    def pop(self):
        if not self.out:
            while self.inp:
                x, _ = self.inp.pop(); self.out.append((x, min(x, self.out[-1][1]) if self.out else x))
        return self.out.pop()[0]
    def get_min(self):
        return min(s[-1][1] for s in (self.inp, self.out) if s)

from collections import deque
for _ in range(200):
    q, ref = MinQueue(), deque()
    for _ in range(60):
        if ref and r.random() < 0.4: assert q.pop() == ref.popleft()
        else: x = r.randint(-9, 9); q.push(x); ref.append(x)
        if ref: assert q.get_min() == min(ref)
```

**Exercise 112.7.** Return the minimum number of parenthesis insertions needed to make a string of `(` and `)` valid.

*Solution.* Scan with a balance counter: an opening parenthesis increments it; a closing one decrements it if positive, and otherwise must be matched by an inserted `(`, so count one insertion. At the end, each remaining unmatched `(` needs an inserted `)`. The answer is insertions plus the final balance. This is the stack algorithm with the stack replaced by its size, since only one kind of bracket exists.

```python
def min_insertions(s):
    bal = ins = 0
    for ch in s:
        if ch == "(": bal += 1
        elif bal: bal -= 1
        else: ins += 1
    return ins + bal

def valid(t):
    b = 0
    for ch in t:
        b += 1 if ch == "(" else -1
        if b < 0: return False
    return b == 0
for _ in range(300):
    s = "".join(r.choice("()") for _ in range(r.randint(0, 7)))
    # brute force: BFS over insertions
    frontier, d = {s}, 0
    while not any(valid(t) for t in frontier):
        frontier = {t[:i] + c + t[i:] for t in frontier for i in range(len(t) + 1) for c in "()"}; d += 1
    assert min_insertions(s) == d
```

**Exercise 112.8.** Remove the minimum number of characters from a string of letters and parentheses to make the parentheses valid, returning one valid result.

*Solution.* First pass left to right with a stack of indices of unmatched `(`: a `)` with an empty stack is unmatched and marked for removal; after the pass, the indices left on the stack are unmatched `(` and also marked. Removing exactly the marked characters gives a valid string, and the number removed is minimum because each marked character has no possible partner. $O(n)$.

```python
def min_remove_to_valid(s):
    stack, remove = [], set()
    for i, ch in enumerate(s):
        if ch == "(": stack.append(i)
        elif ch == ")":
            if stack: stack.pop()
            else: remove.add(i)
    remove |= set(stack)
    return "".join(ch for i, ch in enumerate(s) if i not in remove)

for _ in range(300):
    s = "".join(r.choice("()a") for _ in range(r.randint(0, 9)))
    t = min_remove_to_valid(s); u = "".join(c for c in t if c in "()")
    assert valid(u) and len(s) - len(t) == min_insertions("".join(c for c in s if c in "()"))
```

**Exercise 112.9.** Given asteroid sizes moving left (negative) or right (positive) along a line, return the survivors after all collisions (the smaller explodes; equal sizes both explode).

*Solution.* A stack of survivors so far. A left-moving asteroid collides with right-moving ones on top of the stack: pop while the top is right-moving and smaller; if the top is equal, pop it and drop the incoming one; if the top is larger, drop the incoming one; if the stack top is left-moving or the stack is empty, push. Each asteroid is pushed and popped at most once: $O(n)$.

```python
def asteroids(a):
    st = []
    for x in a:
        alive = True
        while alive and x < 0 and st and st[-1] > 0:
            if st[-1] < -x: st.pop()
            elif st[-1] == -x: st.pop(); alive = False
            else: alive = False
        if alive: st.append(x)
    return st

def simulate(a):
    a = list(a)
    while True:
        for i in range(len(a) - 1):
            if a[i] > 0 and a[i + 1] < 0:
                x, y = a[i], -a[i + 1]
                a[i:i + 2] = [] if x == y else ([a[i]] if x > y else [a[i + 1]]); break
        else: return a
for _ in range(400):
    a = [r.choice([-1, 1]) * r.randint(1, 5) for _ in range(r.randint(0, 9))]
    assert asteroids(a) == simulate(a)
```

## Reference problem bank: linked lists, stacks, queues, and monotonic structures

The following worked problems retain the earlier ML reference's algorithm examples in their DSA subject chapter. Use them as additional implementation and proof practice after the main treatment. Their complete executable block uses its own seeded checks.

#### Linked lists

Linked-list problems test pointer manipulation more than algorithms. Two devices remove most special cases. A *dummy head* node before the real head means that inserting or deleting at the front is no different from anywhere else. *Fast and slow pointers*, advancing two steps and one step, find midpoints and cycles in $O(1)$ space.

**Merging two sorted lists.** Splice nodes onto the tail of a dummy head, taking the smaller head each time and attaching the remainder at the end. Taking from the first list on ties ($\le$) keeps the merge stable, which matters when the list is a step of merge sort (Chapter 113).

**Middle of a list.** When the fast pointer reaches the end, the slow pointer is at the middle: after $t$ steps the slow pointer is at node $t$ and the fast pointer at node $2t$. The loop condition `fast and fast.next` returns the second of two middles for even lengths.

**Floyd's cycle detection.** If a cycle exists, both pointers eventually enter it, and inside it the distance from the slow to the fast pointer, measured forward along the cycle, decreases by one per step, so they meet within one traversal of the cycle. To find the entry, let $\mu$ be the distance from the head to the entry, $\lambda$ the cycle length, and suppose they meet $k$ nodes past the entry. The slow pointer has walked $\mu+k$ steps and the fast pointer $2(\mu+k)$, and the difference is a multiple of the cycle length: $\mu+k=m\lambda$ for some integer $m$. Hence $\mu=m\lambda-k$: walking $\mu$ steps from the meeting point lands at the entry. Restarting one pointer at the head and advancing both by one step makes them meet exactly at the entry. The algorithm uses $O(n)$ time and $O(1)$ space, against $O(n)$ space for a visited set.

**Intersection of two lists.** Walk pointer $p$ along list A and then list B, and $q$ along B and then A. Both travel $|A|+|B|-c$ steps before reaching the common suffix of length $c$, so they meet at the first shared node, or both reach the end together (`None`) if there is none.

**Palindrome list in $O(1)$ space.** Find the middle, reverse the second half in place, compare the halves, and reverse again to restore the input. Restoring the input matters in an interview: a function that silently mutates its argument is a bug in shared code.

**Reversing nodes in groups of $k$.** For each group, check that $k$ nodes remain, reverse the group by the standard three-pointer loop with the node after the group as the initial `prev`, and reconnect the previous group's tail to the new group head. Each node is visited a constant number of times, so the cost is $O(n)$ time and $O(1)$ space. The group's original first node becomes its tail and is the `group_prev` of the next group.

**Copying a list with random pointers.** Map each original node to its copy in a first pass, then set `next` and `random` of each copy through the map. The map costs $O(n)$ space; interleaving copies between originals (A, A', B, B', ...) avoids it at the cost of more pointer surgery.

**LRU cache.** `get` and `put` must take $O(1)$ time, and eviction removes the least recently used key. A hash map gives $O(1)$ lookup of a node, and a doubly linked list ordered by recency gives $O(1)$ removal of that node from the middle (its neighbours are reachable through `prev` and `next`) and $O(1)$ insertion at the front. A singly linked list cannot remove an arbitrary node in $O(1)$, because the predecessor is unknown. Sentinel head and tail nodes remove the empty-list cases. Python's `OrderedDict.move_to_end` provides the same structure, and the test compares the two on random operation sequences. The same design appears in serving systems as KV-cache block eviction (Chapter 44).

#### Stacks and queues

**Valid parentheses.** Push opening brackets; on a closing bracket, the top must be the matching opener. A counter suffices for one bracket type but not for several, because `([)]` has balanced counts and invalid nesting; the stack records the order of opening.

**Parentheses with wildcards.** If `*` can be `(`, `)`, or empty, track the range $[lo,hi]$ of possible numbers of unmatched open brackets. An opener raises both, a closer lowers both, and a star lowers $lo$ and raises $hi$. If $hi<0$ the prefix has too many closers under every choice; $lo$ is clamped at zero, since a negative count is never a valid state; the string is valid if $lo=0$ at the end. Every integer in $[lo,hi]$ is reachable, which is what makes tracking two numbers sufficient. The test compares with enumeration of all $3^s$ star assignments.

**A queue from two stacks.** Push to an inbox; to pop, if the outbox is empty, move everything from the inbox to the outbox, reversing the order, then pop the outbox. Each element is moved once, so a sequence of $n$ operations costs $O(n)$: amortized $O(1)$ per operation, though a single pop can cost $O(n)$.

**Expression evaluation.** For `+ - * /` with parentheses, keep a stack of signed terms: on `+` or `-` push the next number with its sign, on `*` or `/` combine it with the stack top immediately, and recurse on parentheses; the result is the sum of the stack. Integer division in such problems usually truncates toward zero, which in Python is `int(a / b)`, not `a // b` (floor). The test compares with Python's evaluator on random expressions with `+`, `-`, `*`, and parentheses. Dijkstra's shunting-yard algorithm generalizes this with an operator stack and precedence rules. An explicit stack also avoids recursion limits on deeply nested input.

#### Monotonic stacks

A monotonic stack keeps indices whose values are decreasing (or increasing) from bottom to top. When a new element arrives, it pops every element it dominates, and for each popped element the new one is the answer to "next greater element". The indices left on the stack are exactly those whose next greater element has not appeared yet. Storing indices rather than values gives access to both the value and the position, which answers like "how many days until a warmer temperature" need.

**Complexity.** Each index is pushed once and popped at most once, so the total number of stack operations over the whole scan is at most $2n$, and the algorithm is $O(n)$ despite the nested `while`. The same amortized argument covers every monotonic structure in this section.

**Variants.** *Next greater element* uses a stack of decreasing values; *previous smaller element* uses an increasing stack and reads the stack top before pushing. In a *circular* array, scan $2n$ positions, pushing only during the first pass, so each element can find a greater element that wraps around. *Daily temperatures* records the index distance instead of the value.

**Largest rectangle in a histogram.** The largest rectangle has the height of some bar $i$ and extends from the first bar to the left lower than $h_i$ to the first bar to the right lower than $h_i$. With an increasing stack, bar $i$ is popped exactly when its right boundary arrives (the first lower bar), and after popping, the new stack top is its left boundary (the last earlier bar lower than it). Appending a sentinel bar of height 0 flushes the stack at the end. With ties, popping on $\ge$ computes some equal-height rectangles with too short a width, but the leftmost bar of each run of equal heights is popped last and gets the full width, so the maximum is correct. The algorithm is $O(n)$, against $O(n^2)$ for checking every range.

#### Monotonic deques

**Sliding-window maximum.** Keep a deque of indices with decreasing values. A new element removes from the back every element not larger than itself, since those are older and smaller and can never be a window maximum again; the front is removed when it leaves the window. The front is then the maximum of the window. Each index enters and leaves once: $O(n)$ total, against $O(nk)$ for rescanning each window and $O(n\log k)$ for a heap with lazy deletion.

**Shortest subarray with sum at least $K$, with negative values.** The sliding window of Chapter 111 fails with negative numbers. With prefix sums $P$, we want the smallest $j-i$ with $P_j-P_i\ge K$. Keep a deque of indices with increasing prefix values and apply two rules. From the front: while $P_j-P_{\text{front}}\ge K$, record $j-\text{front}$ and pop the front, because any later $j'>j$ would give a longer subarray from the same start. From the back: pop indices whose prefix value is at least $P_j$, because $j$ is later and no larger, so it is a better start for every future end. The result is $O(n)$. The stack and deque patterns reduce to one question: which stored candidates can never be optimal again?

```python
from collections import OrderedDict, deque
class Node:
    def __init__(s, val, nxt=None): s.val, s.next = val, nxt
def build(vals):
    head = None
    for v in reversed(vals): head = Node(v, head)
    return head
def to_list(h):
    out = []
    while h: out.append(h.val); h = h.next
    return out

def merge_sorted(a, b):
    dummy = tail = Node(0)                                # a dummy head removes the empty-list special case
    while a and b:
        if a.val <= b.val: tail.next, a = a, a.next       # <= keeps the merge stable
        else: tail.next, b = b, b.next
        tail = tail.next
    tail.next = a or b; return dummy.next
def middle(h):                                        # second middle for even length
    slow = fast = h
    while fast and fast.next: slow, fast = slow.next, fast.next.next
    return slow
def cycle_entry(h):                                   # Floyd: meet inside the cycle, then restart one pointer at the head
    slow = fast = h
    while fast and fast.next:
        slow, fast = slow.next, fast.next.next
        if slow is fast:
            p = h
            while p is not slow: p, slow = p.next, slow.next
            return p
    return None
def intersection(a, b):                               # walk A then B, and B then A: both travel |A| + |B| - common
    p, q = a, b
    while p is not q: p = p.next if p else b; q = q.next if q else a
    return p
def reverse(h):
    prev = None
    while h: h.next, prev, h = prev, h, h.next
    return prev
def is_palindrome(h):                                 # O(1) space: reverse the second half, compare, restore
    mid = middle(h); tail = reverse(mid); ok, p, q = True, h, tail
    while q:
        if p.val != q.val: ok = False
        p, q = p.next, q.next
    reverse(tail); return ok
def reverse_k_group(h, k):
    dummy = Node(0, h); group_prev = dummy
    while True:
        kth = group_prev
        for _ in range(k):
            kth = kth.next
            if kth is None: return dummy.next         # fewer than k nodes remain: leave them
        group_next = kth.next; prev, cur = group_next, group_prev.next
        while cur is not group_next: cur.next, prev, cur = prev, cur, cur.next
        first = group_prev.next; group_prev.next = kth; group_prev = first
class RNode:
    def __init__(s, val): s.val, s.next, s.random = val, None, None
def copy_random(h):                                   # hash map from old node to new node: O(n) time and space
    m = {None: None}; p = h
    while p: m[p] = RNode(p.val); p = p.next
    p = h
    while p: m[p].next, m[p].random = m[p.next], m[p.random]; p = p.next
    return m[h]
class LRU:                                            # doubly linked list + hash map; O(1) get and put
    class N:
        __slots__ = ("k", "v", "prev", "next")
        def __init__(s, k=None, v=None): s.k, s.v, s.prev, s.next = k, v, None, None
    def __init__(s, cap):
        s.cap, s.map = cap, {}; s.head, s.tail = s.N(), s.N(); s.head.next, s.tail.prev = s.tail, s.head
    def _remove(s, n): n.prev.next, n.next.prev = n.next, n.prev
    def _add_front(s, n): n.next, n.prev = s.head.next, s.head; s.head.next.prev = n; s.head.next = n
    def get(s, k):
        if k not in s.map: return -1
        n = s.map[k]; s._remove(n); s._add_front(n); return n.v
    def put(s, k, v):
        if k in s.map: s._remove(s.map[k])
        n = s.N(k, v); s.map[k] = n; s._add_front(n)
        if len(s.map) > s.cap: lru = s.tail.prev; s._remove(lru); del s.map[lru.k]
class LRURef:
    def __init__(s, cap): s.cap, s.d = cap, OrderedDict()
    def get(s, k):
        if k not in s.d: return -1
        s.d.move_to_end(k); return s.d[k]
    def put(s, k, v):
        s.d[k] = v; s.d.move_to_end(k)
        if len(s.d) > s.cap: s.d.popitem(last=False)

def valid_parens(s):
    pair, st = {")": "(", "]": "[", "}": "{"}, []
    for c in s:
        if c in "([{": st.append(c)
        elif not st or st.pop() != pair[c]: return False
    return not st
def valid_parens_ref(s):
    prev = None
    while prev != s: prev, s = s, s.replace("()", "").replace("[]", "").replace("{}", "")
    return s == ""
class TwoStackQueue:                                  # amortized O(1): each element moves from inbox to outbox once
    def __init__(s): s.inbox, s.outbox = [], []
    def push(s, x): s.inbox.append(x)
    def pop(s):
        if not s.outbox:
            while s.inbox: s.outbox.append(s.inbox.pop())
        return s.outbox.pop()
def next_greater(a, circular=False):                  # monotonic stack of indices with decreasing values
    n = len(a); out = [-1] * n; st = []
    for i in range(2 * n if circular else n):
        x = a[i % n]
        while st and a[st[-1]] < x: out[st.pop()] = x
        if i < n: st.append(i)
    return out
def next_greater_ref(a, circular=False):
    n = len(a); return [next((a[(i + d) % n] for d in range(1, n if circular else n - i) if a[(i + d) % n] > a[i]), -1) for i in range(n)]
def daily_temperatures(t):
    out, st = [0] * len(t), []
    for i, x in enumerate(t):
        while st and t[st[-1]] < x: j = st.pop(); out[j] = i - j
        st.append(i)
    return out
def largest_rectangle(h):                             # each bar popped when its right boundary appears; left boundary = new stack top
    st, best = [], 0
    for i, x in enumerate(h + [0]):                   # sentinel 0 flushes the stack
        while st and h[st[-1]] >= x:
            height = h[st.pop()]; left = st[-1] + 1 if st else 0; best = max(best, height * (i - left))
        st.append(i)
    return best
def largest_rectangle_ref(h): return max([min(h[i:j]) * (j - i) for i in range(len(h)) for j in range(i + 1, len(h) + 1)] or [0])
def sliding_max(a, k):                                # deque of indices with decreasing values; front is the window maximum
    dq, out = deque(), []
    for i, x in enumerate(a):
        while dq and a[dq[-1]] <= x: dq.pop()         # dominated: smaller and older
        dq.append(i)
        if dq[0] <= i - k: dq.popleft()               # expired
        if i >= k - 1: out.append(a[dq[0]])
    return out
def shortest_subarray_at_least(a, K):                 # signed values: prefix sums + increasing deque; O(n)
    P = [0]
    for x in a: P.append(P[-1] + x)
    dq, best = deque(), float("inf")
    for j, pj in enumerate(P):
        while dq and pj - P[dq[0]] >= K: best = min(best, j - dq.popleft())   # front can never give a shorter answer later
        while dq and P[dq[-1]] >= pj: dq.pop()                                # a later, smaller prefix dominates
        dq.append(j)
    return -1 if best == float("inf") else best
def shortest_ref(a, K): return min([j - i for i in range(len(a)) for j in range(i + 1, len(a) + 1) if sum(a[i:j]) >= K] or [-1])
def check_wildcard_parens(s):                         # '*' is '(', ')' or empty: track the range of possible open counts
    lo = hi = 0
    for c in s:
        lo += 1 if c == "(" else -1; hi += -1 if c == ")" else 1
        if hi < 0: return False
        lo = max(lo, 0)
    return lo == 0
def wildcard_ref(s):
    def ok(t):
        b = 0
        for c in t:
            b += 1 if c == "(" else -1
            if b < 0: return False
        return b == 0
    import itertools
    stars = [i for i, c in enumerate(s) if c == "*"]
    for choice in itertools.product(["(", ")", ""], repeat=len(stars)):
        t = list(s)
        for i, ch in zip(stars, choice): t[i] = ch
        if ok("".join(t)): return True
    return False
def calculate(s):                                     # + - * / with parentheses, integer division toward zero
    def parse(i):
        st, num, op = [], 0, "+"
        while i < len(s):
            c = s[i]
            if c.isdigit(): num = num * 10 + int(c)
            if c == "(": num, i = parse(i + 1)
            if c in "+-*/)" or i == len(s) - 1:
                if op == "+": st.append(num)
                elif op == "-": st.append(-num)
                elif op == "*": st.append(st.pop() * num)
                else: st.append(int(st.pop() / num))
                if c == ")": return sum(st), i
                op, num = c, 0
            i += 1
        return sum(st), i
    return parse(0)[0]

import random
R = random.Random(1)
def check(name, fn, ref, gen, trials=300):
    for _ in range(trials):
        args = gen(); got, want = fn(*args), ref(*args)
        assert got == want, (name, args, got, want)
    print(f"{name:34s} ok ({trials} random cases against brute force)")
ri = lambda n, lo, hi: [R.randint(lo, hi) for _ in range(n)]
check("merge_sorted", lambda a, b: to_list(merge_sorted(build(a), build(b))), lambda a, b: sorted(a + b), lambda: (sorted(ri(R.randint(0, 6), 0, 9)), sorted(ri(R.randint(0, 6), 0, 9))))
check("middle", lambda a: middle(build(a)).val, lambda a: a[len(a) // 2], lambda: (ri(R.randint(1, 9), 0, 9),))
def cyc_case():
    n = R.randint(1, 9); nodes = [Node(i) for i in range(n)]
    for i in range(n - 1): nodes[i].next = nodes[i + 1]
    e = R.choice([None] + list(range(n)))
    if e is not None: nodes[-1].next = nodes[e]
    return (nodes[0], None if e is None else nodes[e])
check("cycle_entry (Floyd)", lambda h, e: cycle_entry(h) is e, lambda h, e: True, cyc_case)
def inter_case():
    common = build(ri(R.randint(0, 4), 0, 9)); a = build(ri(R.randint(0, 4), 0, 9)); b = build(ri(R.randint(0, 4), 0, 9))
    def attach(h):
        if h is None: return common
        p = h
        while p.next: p = p.next
        p.next = common; return h
    return (attach(a), attach(b), common)
check("intersection", lambda a, b, c: intersection(a, b) is c, lambda a, b, c: True, inter_case)
check("is_palindrome (and list restored)", lambda a: (lambda h: (is_palindrome(h), to_list(h)))(build(a)), lambda a: (a == a[::-1], a), lambda: (R.choice([ri(R.randint(1, 7), 0, 2), (lambda x: x + x[::-1])(ri(R.randint(1, 4), 0, 2))]),))
check("reverse_k_group", lambda a, k: to_list(reverse_k_group(build(a), k)), lambda a, k: sum((a[i:i + k][::-1] if i + k <= len(a) else a[i:] for i in range(0, len(a), k)), []), lambda: (ri(R.randint(0, 10), 0, 9), R.randint(1, 4)))
def rand_case():
    n = R.randint(0, 7); nodes = [RNode(R.randint(0, 9)) for _ in range(n)]
    for i in range(n - 1): nodes[i].next = nodes[i + 1]
    for x in nodes: x.random = R.choice(nodes + [None])
    return (nodes[0] if nodes else None,)
def rand_sig(h):
    nodes, p = [], h
    while p: nodes.append(p); p = p.next
    return [(x.val, None if x.random is None else nodes.index(x.random)) for x in nodes], set(map(id, nodes))
check("copy_random (deep copy)", lambda h: (lambda c: (rand_sig(c)[0], rand_sig(c)[1].isdisjoint(rand_sig(h)[1])))(copy_random(h)), lambda h: (rand_sig(h)[0], True), rand_case)
for _ in range(200):
    cap = R.randint(1, 4); a, b = LRU(cap), LRURef(cap)
    for _ in range(40):
        k = R.randint(0, 6)
        if R.random() < 0.5: assert a.get(k) == b.get(k)
        else: v = R.randint(0, 99); a.put(k, v); b.put(k, v)
print(f"{'LRU cache':34s} ok (200 random operation sequences against OrderedDict)")
check("valid_parens", valid_parens, valid_parens_ref, lambda: ("".join(R.choice("()[]{}") for _ in range(R.randint(0, 8))),))
q, ref = TwoStackQueue(), deque()
for _ in range(2000):
    if ref and R.random() < 0.5: assert q.pop() == ref.popleft()
    else: x = R.randint(0, 99); q.push(x); ref.append(x)
print(f"{'queue from two stacks':34s} ok (2000 random operations)")
check("next_greater", next_greater, next_greater_ref, lambda: (ri(R.randint(0, 9), 0, 5),))
check("next_greater (circular)", lambda a: next_greater(a, True), lambda a: next_greater_ref(a, True), lambda: (ri(R.randint(1, 9), 0, 5),))
check("daily_temperatures", daily_temperatures, lambda t: [next((j - i for j in range(i + 1, len(t)) if t[j] > t[i]), 0) for i in range(len(t))], lambda: (ri(R.randint(0, 9), 0, 5),))
check("largest_rectangle", largest_rectangle, largest_rectangle_ref, lambda: (ri(R.randint(0, 9), 0, 6),))
check("sliding_max", sliding_max, lambda a, k: [max(a[i:i + k]) for i in range(len(a) - k + 1)], lambda: (lambda a: (a, R.randint(1, len(a))))(ri(R.randint(1, 10), -5, 5)))
check("shortest_subarray_at_least (deque)", shortest_subarray_at_least, shortest_ref, lambda: (ri(R.randint(1, 10), -4, 6), R.randint(1, 10)))
check("wildcard parentheses", check_wildcard_parens, wildcard_ref, lambda: ("".join(R.choice("()*") for _ in range(R.randint(0, 7))),))
def expr_case():
    def gen(d):
        if d == 0 or R.random() < 0.3: return str(R.randint(1, 9))
        return gen(d - 1) + R.choice("+-*") + (("(" + gen(d - 1) + ")") if R.random() < 0.4 else gen(d - 1))
    return (gen(3),)
check("calculator (+ - * and parentheses)", calculate, lambda s: eval(s), expr_case)
```

All functions pass the randomized tests: list functions against Python lists, Floyd's algorithm and intersection against the planted structure, the LRU cache against `OrderedDict` on random operation sequences, and the stack and deque algorithms against quadratic brute force.

## Fundamentals and follow-up

### Stacks and monotonic order

**Fundamentals.** Starting from an empty stack, push 3, push 7, pop once and push 4. What will the next pop return?

**Follow-up.** Find the next strictly greater element for every entry of $[2,2,3,1]$ using a left-to-right stack. Explain the comparison.

### Worked solutions

**Fundamentals.** It returns 4. The earlier pop removed 7 and left 3 below the newest item.

**Follow-up.** Keep unresolved indices on a stack. On reading a new value, pop and answer each top with a strictly smaller value. The second 2 leaves the first unresolved, then 3 resolves both. No later value is greater than 3 or the final 1. The outputs are 3, 3, absent, absent. Each index is pushed and popped at most once.

## Further reading

Robert Floyd's cycle-finding algorithm as described by Donald Knuth, *The Art of Computer Programming*, volume 2, section 3.1, exercise 6; Richard Brent, "An improved Monte Carlo factorization algorithm" (BIT, 1980), for Brent's alternative. Edsger Dijkstra's shunting-yard algorithm (Mathematisch Centrum report MR 35, 1961). Thomas Cormen et al., *Introduction to Algorithms* (4th edition, 2022), chapter 10 (elementary data structures). Antti Laaksonen, *Competitive Programmer's Handbook* (2018), on stack-based algorithms and the nearest smaller elements problem. Chapter 64 of the ML part connects algorithmic contracts to ML applications.

**Primary course material (Appendix G).** [G03: Open Data Structures (pseudocode edition)](source:G03); [G04: Competitive Programmer's Handbook](source:G04).
