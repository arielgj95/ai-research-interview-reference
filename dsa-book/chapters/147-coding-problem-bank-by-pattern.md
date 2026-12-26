# A coding problem bank by pattern

When you recognize an interview problem, ask what makes the familiar solution correct here. A sliding window can discard a prefix while its sum is too large when every input is non-negative. One negative number changes that reasoning. A heap can keep just the best few candidates if its root identifies the one to replace. Both ideas become easier to reuse when you can state exactly what each step preserves.

This chapter works through 48 problems and indexes 150 for further practice. Read a problem statement, try a small example and write down what the algorithm must preserve. Then compare your argument and code with the solution. The proof section gives the conditions used by the later examples, and the laboratory checks representative algorithms against direct solutions on small inputs.

The shared helper classes come first.

```python
from collections import Counter, defaultdict, deque, OrderedDict
import heapq, bisect, random, itertools, math

class ListNode:
    def __init__(self, val=0, next=None): self.val, self.next = val, next

class TreeNode:
    def __init__(self, val=0, left=None, right=None): self.val, self.left, self.right = val, left, right

def to_list(head):
    out = []
    while head: out.append(head.val); head = head.next
    return out

def from_list(values):
    head = None
    for v in reversed(values): head = ListNode(v, head)
    return head
```

## Proof obligations by pattern

A pattern is a proof technique with a standard algorithm attached, and an interviewer who asks "why does this work?" is asking the candidate to discharge the pattern's proof obligation for the problem at hand. Recognising the pattern is the easy half. The harder half is checking that the problem satisfies the condition under which the pattern is correct. Most wrong answers in coding rounds apply a pattern whose condition fails, for example a sliding window on an array with negative numbers, or a greedy choice without an exchange argument. The table lists, for each pattern of this chapter, what must be true and where Chapters 105–129 prove the general result. The paragraphs after it work through the obligations that the problems below rely on.

| Pattern | What must be proved for the problem at hand | Where the general result is proved |
|---|---|---|
| Hashing | Keys are hashable and equal objects hash equally; expected $O(1)$ needs a hash function that spreads the keys | Chapter 106 (probe analysis), Chapter 127 (universal hashing) |
| Two pointers | Each move discards only candidates that cannot be optimal (an elimination argument) | Chapter 111 |
| Sliding window | Validity is monotone: shrinking a valid window keeps it valid, or growing an invalid one keeps it invalid | Chapter 111 |
| Monotonic stack | Each element is pushed and popped once (amortised $`O(1)`$), and a popped element can never be the answer for a later query | Chapter 112 |
| Binary search on the answer | The predicate "answer $\le x$ is feasible" is monotone in $x$ | Chapter 113 |
| Heaps and top-$`k`$ | The heap holds exactly the $k$ best seen so far (an invariant), and the root is the boundary element | Chapter 115 |
| Trees | Structural induction: the function is correct on the empty tree and on a node, given correct results for its subtrees | Chapter 114 |
| BFS and Dijkstra | Extending a path preserves the ordering of two costs and cannot improve the original path cost | Chapter 116 |
| Union–find | The sets are the connected components of the edges processed so far | Chapter 117 |
| Backtracking | Every solution is reachable from the root of the search tree, and pruning removes only branches without solutions | Chapter 118 |
| Dynamic programming | The state contains all the information the future needs (optimal substructure), and the recurrence covers every case once | Chapters 119–120 |
| Greedy | An exchange argument: some optimal solution makes the greedy choice | Chapter 121 |
| Intervals and sweeps | The sort order makes every overlap visible between neighbours, or the event order respects the dependencies | Chapters 113, 121 |
| Bit manipulation | The identity holds for every bit pattern, including the sign bit in fixed-width arithmetic | Chapter 123 |

**Sliding windows need monotone validity.** A window is a contiguous run of elements. To find the longest run with sum at most $S$ when all entries are non-negative, extend the right edge one element at a time. If the sum exceeds $S$, move the left edge forward until the window is valid or empty. Any discarded start remains invalid for future right edges, since adding a non-negative number never decreases its sum. At each right edge the first valid start gives the longest valid window ending there. Each pointer moves forward at most $n$ times for $n$ entries, giving linear time.

With signed entries, try $[4,-3]$ and $S=2$. The first value causes the method to discard the start at index zero. After including $-3$, the whole array sums to 1, so its optimal length is 2. The method has already discarded that start and returns 1. The laboratory reproduces this failure class on random arrays. The following solution retains starts that a later negative value might make feasible.

### Find the longest bounded-sum subarray with negative values

**Interview prompt.** Given a list of integers, return the length of the longest contiguous nonempty subarray with sum at most a given limit $S$. Return zero if no subarray qualifies. Solve it faster than testing every pair of endpoints.

**Worked answer.** Number the boundaries of the array from $0$ to $n$. Define $P[j]$ as the sum of the first $j$ elements, with $P[0]=0$. The subarray that starts at boundary $i$ and ends just before boundary $j$ sums to $P[j]-P[i]$. It is valid when $P[j]-P[i]\le S$, or $P[i]\ge P[j]-S$. At a fixed $j$, the earliest feasible $i< j$ gives the longest length $j-i$.

The original prefix sums can rise and fall. Define $M[i]=\max(P[0],\ldots,P[i])$, the greatest prefix sum seen by boundary $i$. This array never decreases. The first position where $M[i]\ge P[j]-S$ is also the first position where the original $P[i]$ meets that threshold. Before that position the running maximum was too small, so only a new prefix value could have crossed it. Binary search for this first position among boundaries $0,\ldots,j-1$. If there is no crossing, advance to the next end boundary.

For $[4,-3]$, the prefix sums are $[0,4,1]$. At $j=1$ the threshold is $4-2=2$. Only $P[0]$ is eligible and it is too small. At $j=2$ the threshold is $1-2=-1$. The search finds $i=0$ immediately, giving length $2-0=2$. There are $n$ searches over a growing array, each costing $O(\log n)$, and the auxiliary array uses $O(n)$ space.

```python
from bisect import bisect_left
from itertools import product

def longest_bounded_sum(values, limit):
    prefix = 0
    prefix_maxima = [0]
    best = 0
    for end, value in enumerate(values, start=1):
        prefix += value
        start = bisect_left(prefix_maxima, prefix - limit)
        if start < end:
            best = max(best, end - start)
        prefix_maxima.append(max(prefix_maxima[-1], prefix))
    return best

def longest_bounded_sum_reference(values, limit):
    return max(
        (end - start
         for start in range(len(values))
         for end in range(start + 1, len(values) + 1)
         if sum(values[start:end]) <= limit),
        default=0,
    )

assert longest_bounded_sum([4, -3], 2) == 2
for length in range(6):
    for values in product(range(-2, 3), repeat=length):
        for limit in range(-3, 4):
            assert longest_bounded_sum(values, limit) == longest_bounded_sum_reference(values, limit)
```

**Two pointers need an elimination argument.** In "Trapping rain water", the pointer on the side with the smaller running maximum is processed. If $L< R$, the water above the left pointer is $L-h$ exactly, because somewhere to the right there is a bar at least $R>L$ high. The final answer at that position therefore does not depend on anything not yet seen, and the pointer can be advanced. Every two-pointer solution needs a sentence of this kind: why the element being discarded cannot be part of a better answer.

**Interval invariants for counting problems.** In "Valid parenthesis string with wildcards", the claim is that after each prefix, the set of achievable numbers of unmatched open parentheses, over all ways of resolving the stars and never going negative, is exactly the integer interval $[lo,hi]$. *Proof by induction.* The interval is $\lbrace0\rbrace$ initially. An opening parenthesis shifts the set up by one and a closing one shifts it down by one, removing $-1$ if it appears, which is the clamp at 0. A star maps each count $b$ to $b-1$, $b$ and $b+1$, and the union of these over an interval is again an interval, from $lo-1$ (clamped) to $hi+1$. So the string is valid exactly when 0 is achievable at the end, that is, when $lo=0$, and invalid as soon as $hi<0$. The laboratory compares the interval with the brute-force set of achievable counts on every prefix of 1,000 random strings.

**Floyd's cycle entrance.** In "Find the duplicate number", the function $i\mapsto a_i$ maps $\lbrace0,\dots,n\rbrace$ into $\lbrace1,\dots,n\rbrace$. Following it from 0 gives a sequence that, after a tail of length $\mu$, enters a cycle of length $\lambda$. The node where the cycle begins has two predecessors, the last tail node and the last cycle node, which is why its value is a duplicate. *Why the method finds it.* The slow pointer has taken $i$ steps and the fast pointer $2i$ when they first meet. Both are on the cycle, so $2i-i=i$ is a multiple of $\lambda$, and $i\ge\mu$. Restarting one pointer at 0 and advancing both one step at a time, after $\mu$ steps the restarted pointer is at the entrance. The other has taken $i+\mu$ steps in total, which is $\mu$ plus a multiple of $\lambda$, so it is at the entrance too. The laboratory checks $\lambda\mid i$, $i\ge\mu$ and the meeting point on 500 random functions.

**DP loop order encodes what is counted.** In "Coin change II", the update $w_a\leftarrow w_a+w_{a-c}$ with coins in the outer loop counts each multiset of coins once. When coin $c$ is processed, $w_{a-c}$ already includes combinations that use coin $c$ (the inner loop runs upwards), but none that use later coins. Each multiset is therefore built in one canonical order, all of coin 1 first, then coin 2, and so on, which gives a bijection between the counted paths and the multisets. Swapping the loops counts ordered sequences instead. The laboratory confirms both counts by enumeration.

**Dijkstra with a different path cost.** In “Swim in rising water,” the path cost is the highest elevation encountered. Extending a path to a cell of height $h$ changes its cost from $a$ to $\max(a,h)$. This can only increase the cost or leave it unchanged. It also preserves ordering. If $a\le b$, then $\max(a,h)\le\max(b,h)$. Both facts matter. The second lets us keep just the best cost so far for a given cell, because it stays at least as good as any larger cost under the same extension. The first lets us settle a cell when its best tentative cost is smallest on the queue: an alternative route has to pass through a queued frontier cell before reaching it, and its cost can only grow after that.

This grid also permits marking a cell as seen on insertion. Every way of entering the same cell uses the same $h$. The first settled neighbour to reach it has the lowest path cost among predecessor cells that could improve the route. Applying the same maximum to any later, larger predecessor cost cannot beat that first entry. In a graph where the final edge has a different cost from different predecessors, a later predecessor can offer a better entry. There, keep tentative distances and allow improvements until a vertex is settled.

**Greedy choices need an exchange argument.** In "Hand of straights", the smallest remaining card must start a group, since no group can contain it otherwise. Removing that group therefore loses no solution. This is the one-line exchange argument that every greedy answer needs, and Chapter 121 develops the general method.

```python
# Laboratory: proof obligations tested directly.
rng_po = random.Random(1471)
# (1) A variable-size sliding window needs a monotone validity predicate. "Longest subarray with sum <= S" by two pointers
# is correct for non-negative arrays and wrong once negative values are allowed.
def longest_window(a, S):
    best = lo = total = 0
    for hi, x in enumerate(a):
        total += x
        while lo <= hi and total > S: total -= a[lo]; lo += 1
        best = max(best, hi - lo + 1)
    return best
def longest_brute(a, S):
    return max([j - i for i in range(len(a)) for j in range(i + 1, len(a) + 1) if sum(a[i:j]) <= S], default=0)
wrong = {"non-negative": 0, "with negatives": 0}
for _ in range(2000):
    S = rng_po.randint(0, 10)
    for kind, lo_v in (("non-negative", 0), ("with negatives", -5)):
        a = [rng_po.randint(lo_v, 6) for _ in range(rng_po.randint(0, 10))]
        wrong[kind] += longest_window(a, S) != longest_brute(a, S)
print("two-pointer window wrong on 2,000 random arrays:", wrong)
assert wrong["non-negative"] == 0 and wrong["with negatives"] > 0
# (2) The wildcard-parenthesis invariant: after each prefix, the set of achievable open counts is exactly the integer
# interval [lo, hi] (with lo clamped at 0), so lo == 0 at the end decides validity.
def achievable(prefix):
    states = {0}
    for c in prefix:
        nxt = set()
        for b in states:
            for d in ((1,) if c == "(" else (-1,) if c == ")" else (1, -1, 0)):
                if b + d >= 0: nxt.add(b + d)
        states = nxt
    return states
for _ in range(1000):
    s = "".join(rng_po.choice("()*") for _ in range(rng_po.randint(0, 10))); lo = hi = 0; ok = True
    for k, c in enumerate(s):
        lo += 1 if c == "(" else -1; hi += 1 if c != ")" else -1
        if hi < 0: ok = False; break
        lo = max(lo, 0)
        assert achievable(s[:k + 1]) == set(range(lo, hi + 1))
    if not ok: assert not achievable(s)
# (3) Loop order in coin change: coins outside counts multisets, amounts outside counts ordered sequences.
def coins_outside(amount, coins):
    w = [1] + [0] * amount
    for c in coins:
        for a in range(c, amount + 1): w[a] += w[a - c]
    return w[amount]
def sequences(amount, coins):
    w = [1] + [0] * amount
    for a in range(1, amount + 1): w[a] = sum(w[a - c] for c in coins if c <= a)
    return w[amount]
for _ in range(200):
    coins = sorted(rng_po.sample(range(1, 8), rng_po.randint(1, 3))); amount = rng_po.randint(0, 12)
    multisets = sum(1 for counts in itertools.product(*(range(amount // c + 1) for c in coins))
                    if sum(k * c for k, c in zip(counts, coins)) == amount)
    seqs = sum(1 for r in range(amount + 1) for t in itertools.product(coins, repeat=r) if sum(t) == amount)
    assert coins_outside(amount, coins) == multisets and sequences(amount, coins) == seqs
print("wildcard interval invariant and coin-change loop orders checked")
# (4) Floyd's cycle entrance on random functions f: {0..n} -> {1..n}: with mu the tail length and lam the cycle length,
# the first meeting happens after i steps with i a multiple of lam and i >= mu, so restarting one pointer at 0 meets at mu.
for _ in range(500):
    n = rng_po.randint(1, 30); f = [rng_po.randint(1, n) for _ in range(n + 1)]
    seen, x, step = {}, 0, 0
    while x not in seen: seen[x] = step; x = f[x]; step += 1
    mu, lam = seen[x], step - seen[x]
    slow = fast = 0; i = 0
    while True:
        slow, fast, i = f[slow], f[f[fast]], i + 1
        if slow == fast: break
    assert i % lam == 0 and i >= mu
    a, b = 0, slow
    while a != b: a, b = f[a], f[b]
    assert a == x                                                  # x is the first repeated node: the entrance
print("Floyd's meeting argument checked on 500 random functions")
```

## Arrays, hashing and strings

**Contains duplicate (within distance $k$).** Return whether some value occurs twice at indices at most $k$ apart. *Idea.* Keep the last index of each value in a dictionary while scanning; a repeat closer than $k+1$ positions answers yes. With $k\ge n$ this is the plain "contains duplicate". $O(n)$ time and space.

```python
def contains_nearby_duplicate(nums, k):
    last = {}
    for i, x in enumerate(nums):
        if x in last and i - last[x] <= k: return True
        last[x] = i
    return False
```

**Top $k$ frequent elements.** Return the $k$ most frequent values. *Idea.* Count with a dictionary, then bucket values by frequency (frequencies are between 1 and $n$), and read buckets from the highest; this is $O(n)$, better than sorting the counts ($`O(n\log n)`$) or a heap ($`O(n\log k)`$). This implementation breaks ties by first occurrence, because Python dictionaries preserve insertion order. It returns all distinct keys if k exceeds the number available.

```python
def top_k_frequent(nums, k):
    if k < 0:
        raise ValueError("k cannot be negative")
    if k == 0:
        return []
    count = Counter(nums)
    buckets = [[] for _ in range(len(nums) + 1)]
    for x, c in count.items(): buckets[c].append(x)
    out = []
    for c in range(len(buckets) - 1, 0, -1):
        for x in buckets[c]:
            out.append(x)
            if len(out) == k: return out
    return out
```

```python
assert top_k_frequent([1, 1, 2], 0) == []
assert top_k_frequent([2, 1, 2, 1], 1) == [2]
assert top_k_frequent([2, 1], 5) == [2, 1]
try:
    top_k_frequent([1], -1)
except ValueError:
    pass
else:
    raise AssertionError("negative k is invalid")
```

**Encode and decode a list of strings.** Design `encode(list) -> str` and `decode(str) -> list` that work for any strings, including empty ones and ones containing any delimiter. *Idea.* Length-prefix each string: write its length, a separator, then the string. Decoding reads the length up to the separator and then exactly that many characters, so the content is never searched for delimiters. Linear time.

```python
def encode(strs):
    return "".join(f"{len(s)}#{s}" for s in strs)

def decode(data):
    out, i = [], 0
    while i < len(data):
        j = data.index("#", i)
        n = int(data[i:j]); out.append(data[j + 1:j + 1 + n]); i = j + 1 + n
    return out
```

**Valid palindrome.** Decide whether a string is a palindrome considering only letters and digits, ignoring case. *Idea.* Two pointers from both ends skip non-alphanumeric characters and compare lowercase characters. $O(n)$ time, $O(1)$ space.

```python
def is_palindrome(s):
    i, j = 0, len(s) - 1
    while i < j:
        if not s[i].isalnum(): i += 1
        elif not s[j].isalnum(): j -= 1
        elif s[i].lower() != s[j].lower(): return False
        else: i += 1; j -= 1
    return True
```

**Permutation in a string.** Decide whether some substring of $s_2$ is a permutation of $s_1$. *Idea.* A fixed-length sliding window of length $|s_1|$ over $s_2$, maintaining character counts; compare counts with those of $s_1$. Tracking the number of characters whose counts match makes each step $O(1)$; comparing two 26-entry arrays per step is also linear for a fixed alphabet.

```python
def check_inclusion(s1, s2):
    m = len(s1)
    if m > len(s2): return False
    need, window = Counter(s1), Counter(s2[:m])
    if window == need: return True
    for i in range(m, len(s2)):
        window[s2[i]] += 1; window[s2[i - m]] -= 1
        if window[s2[i - m]] == 0: del window[s2[i - m]]
        if window == need: return True
    return False
```

**Multiply strings.** Multiply two non-negative integers given as decimal strings without converting them to integers. *Idea.* Schoolbook multiplication: digit $i$ of the first number times digit $j$ of the second contributes to positions $i+j$ and $i+j+1$ of the result (counting from the left in a result of length $m+n$); accumulate and propagate carries. $O(mn)$.

```python
def multiply_strings(a, b):
    res = [0] * (len(a) + len(b))
    for i in range(len(a) - 1, -1, -1):
        for j in range(len(b) - 1, -1, -1):
            p = int(a[i]) * int(b[j]) + res[i + j + 1]
            res[i + j + 1] = p % 10; res[i + j] += p // 10
    s = "".join(map(str, res)).lstrip("0")
    return s or "0"
```

## Two pointers, stacks and sliding windows

**Trapping rain water.** Given bar heights, compute how much water is trapped. *Idea.* The water above bar $i$ is $\min(L_i,R_i)-h_i$, where $L_i$ and $R_i$ are the maximum heights to the left and right (inclusive). Two pointers avoid storing the arrays: if the left maximum is smaller than the right maximum, the water at the left pointer is determined by the left maximum (the right side has something at least as tall), so process the left pointer, and symmetrically. $O(n)$ time, $O(1)$ space. (A monotonic stack also works.)

```python
def trap(height):
    i, j, lmax, rmax, water = 0, len(height) - 1, 0, 0, 0
    while i < j:
        if height[i] < height[j]:
            lmax = max(lmax, height[i]); water += lmax - height[i]; i += 1
        else:
            rmax = max(rmax, height[j]); water += rmax - height[j]; j -= 1
    return water
```

**Min stack.** A stack supporting `push`, `pop`, `top` and `get_min` in $O(1)$. *Idea.* Store with each element the minimum of the stack up to and including it; the minimum after a pop is the stored minimum of the new top.

```python
class MinStack:
    def __init__(self): self.s = []
    def push(self, x): self.s.append((x, min(x, self.s[-1][1]) if self.s else x))
    def pop(self): self.s.pop()
    def top(self): return self.s[-1][0]
    def get_min(self): return self.s[-1][1]
```

**Car fleet.** Cars at positions $p_i$ with speeds $v_i$ drive towards a target; a faster car that catches a slower one joins it as a fleet moving at the slower speed. How many fleets arrive? *Idea.* Sort by position from closest to the target; compute each car's arrival time alone, $(\text{target}-p_i)/v_i$. Scanning from the front, a car whose time is at most the current fleet's time catches it before the target and joins; a car with a larger time starts a new fleet. $O(n\log n)$.

```python
def car_fleet(target, position, speed):
    fleets, slowest = 0, 0.0
    for p, v in sorted(zip(position, speed), reverse=True):
        t = (target - p) / v
        if t > slowest: fleets += 1; slowest = t
    return fleets
```

**Valid parenthesis string with wildcards.** A string of `(`, `)` and `*`, where `*` can be `(`, `)` or empty. Is it valid? *Idea.* Track the range $[lo,hi]$ of possible numbers of open parentheses: `(` increases both, `)` decreases both, `*` decreases $lo$ and increases $hi$. If $hi<0$, too many closers; clamp $lo$ at 0. The string is valid if $lo=0$ at the end. $O(n)$.

```python
def check_valid_string(s):
    lo = hi = 0
    for c in s:
        lo += 1 if c == "(" else -1
        hi += 1 if c != ")" else -1
        if hi < 0: return False
        lo = max(lo, 0)
    return lo == 0
```

## Binary search

**Search in a rotated sorted array.** A sorted array of distinct values has been rotated; find the index of a target in $O(\log n)$. *Idea.* At each step one half of $[lo,hi]$ around $mid$ is sorted (compare $a_{lo}$ with $a_{mid}$). If the target lies within the sorted half's range, search there; otherwise search the other half.

```python
def search_rotated(a, target):
    lo, hi = 0, len(a) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if a[mid] == target: return mid
        if a[lo] <= a[mid]:
            if a[lo] <= target < a[mid]: hi = mid - 1
            else: lo = mid + 1
        else:
            if a[mid] < target <= a[hi]: lo = mid + 1
            else: hi = mid - 1
    return -1
```

**Time-based key–value store.** `set(key, value, timestamp)` with increasing timestamps per key, and `get(key, timestamp)` returning the value with the largest timestamp at most the given one, or the empty string. *Idea.* Per key, append (timestamp, value) pairs, which stay sorted; `get` binary-searches for the last timestamp not after the query. $O(\log n)$ per `get`. This is the in-memory form of the point-in-time lookup of Chapters 73 and 144.

```python
class TimeMap:
    def __init__(self): self.times, self.values = defaultdict(list), defaultdict(list)
    def set(self, key, value, ts): self.times[key].append(ts); self.values[key].append(value)
    def get(self, key, ts):
        i = bisect.bisect_right(self.times[key], ts)
        return self.values[key][i - 1] if i else ""
```

**Find the duplicate number.** An array of $n+1$ integers in $[1,n]$ contains one repeated value (possibly several times); find it in $O(1)$ extra space without modifying the array. *Idea.* Treat $i\mapsto a_i$ as a function on indices; since index 0 is never a value, following it from 0 eventually enters a cycle, and the cycle's entrance is a value with two predecessors, the duplicate. Floyd's tortoise and hare finds the entrance: after the two pointers meet inside the cycle, a pointer from the start and one from the meeting point, moving one step each, meet at the entrance. $O(n)$ time.

```python
def find_duplicate(a):
    slow = fast = 0
    while True:
        slow, fast = a[slow], a[a[fast]]
        if slow == fast: break
    slow = 0
    while slow != fast: slow, fast = a[slow], a[fast]
    return slow
```

## Linked lists

**Reverse a linked list.** *Idea.* Walk the list, redirecting each node's pointer to the previous node; keep three references (previous, current, next). $O(n)$ time, $O(1)$ space.

```python
def reverse_list(head):
    prev = None
    while head: head.next, prev, head = prev, head, head.next
    return prev
```

**Merge two sorted lists.** *Idea.* A dummy head and a tail pointer; repeatedly attach the smaller head; attach the rest of the non-empty list at the end. $O(m+n)$.

```python
def merge_two(a, b):
    dummy = tail = ListNode()
    while a and b:
        if a.val <= b.val: tail.next, a = a, a.next
        else: tail.next, b = b, b.next
        tail = tail.next
    tail.next = a or b
    return dummy.next
```

**Merge $k$ sorted lists.** *Idea.* A min-heap holds the current head of each list (with a counter to break ties, since nodes are not comparable); pop the smallest, append it, push its successor. $O(N\log k)$ for $N$ nodes in total. Merging pairs of lists in rounds also gives $O(N\log k)$.

```python
def merge_k(lists):
    heap = [(node.val, i, node) for i, node in enumerate(lists) if node]
    heapq.heapify(heap); dummy = tail = ListNode(); count = len(lists)
    while heap:
        _, _, node = heapq.heappop(heap); tail.next = tail = node
        if node.next: heapq.heappush(heap, (node.next.val, count, node.next)); count += 1
    return dummy.next
```

**Remove the $n$-th node from the end.** *Idea.* Advance a lead pointer $n$ steps from a dummy head, then move a lead and a trailing pointer together until the lead reaches the last node; the trailing pointer is just before the node to remove. One pass.

```python
def remove_nth_from_end(head, n):
    dummy = ListNode(0, head); lead = trail = dummy
    for _ in range(n): lead = lead.next
    while lead.next: lead, trail = lead.next, trail.next
    trail.next = trail.next.next
    return dummy.next
```

**Reorder list.** Rearrange $L_0,L_1,\dots,L_n$ into $L_0,L_n,L_1,L_{n-1},\dots$ in place. *Idea.* Find the middle with slow and fast pointers, reverse the second half, and interleave the two halves. $O(n)$ time, $O(1)$ space; the problem combines three basic list operations, which is why it is asked.

```python
def reorder_list(head):
    if not head or not head.next: return head
    slow, fast = head, head.next
    while fast and fast.next: slow, fast = slow.next, fast.next.next
    second, slow.next = reverse_list(slow.next), None
    first = head
    while second:
        first.next, second.next, first, second = second, first.next, first.next, second.next
    return head
```

**Add two numbers.** Two non-negative integers are stored as linked lists of digits in reverse order (least significant first); return their sum in the same form. *Idea.* Add digit by digit with a carry, continuing while either list or the carry remains.

```python
def add_two_numbers(a, b):
    dummy = tail = ListNode(); carry = 0
    while a or b or carry:
        s = carry + (a.val if a else 0) + (b.val if b else 0)
        carry, digit = divmod(s, 10); tail.next = tail = ListNode(digit)
        a, b = a.next if a else None, b.next if b else None
    return dummy.next
```

**Reverse nodes in $k$-groups.** Reverse each consecutive group of $k$ nodes; a final group shorter than $k$ stays as it is. *Idea.* For each group, check that $k$ nodes remain, reverse them in place, and reconnect the previous group's tail to the new group head; the old group head becomes the new tail. $O(n)$ time, $O(1)$ space.

```python
def reverse_k_group(head, k):
    dummy = ListNode(0, head); group_prev = dummy
    while True:
        kth = group_prev
        for _ in range(k):
            kth = kth.next
            if not kth: return dummy.next
        group_next = kth.next
        prev, cur = group_next, group_prev.next
        while cur is not group_next: cur.next, prev, cur = prev, cur, cur.next
        first = group_prev.next; group_prev.next = kth; group_prev = first
```

## Trees

**Same tree and subtree of another tree.** Two trees are the same if their roots have equal values and their subtrees are pairwise the same; a tree $t$ is a subtree of $s$ if it is the same as $s$ or a subtree of one of $s$'s children. *Idea.* Direct recursion: $O(|s|\cdot|t|)$ in the worst case. A linear alternative serialises both trees with null markers and with a separator around every value, so that the value 2 cannot match inside 12, and searches for $t$'s serialisation in $s$'s with KMP (Chapter 122).

```python
def same_tree(p, q):
    if not p or not q: return p is q
    return p.val == q.val and same_tree(p.left, q.left) and same_tree(p.right, q.right)

def is_subtree(s, t):
    if not s: return t is None
    return same_tree(s, t) or is_subtree(s.left, t) or is_subtree(s.right, t)
```

**Count good nodes.** A node is good if no node on the path from the root to it has a larger value. *Idea.* Depth-first search carrying the maximum value on the path; count nodes whose value is at least that maximum. $O(n)$.

```python
def good_nodes(root):
    def dfs(node, best):
        if not node: return 0
        return (node.val >= best) + dfs(node.left, max(best, node.val)) + dfs(node.right, max(best, node.val))
    return dfs(root, float("-inf"))
```

**$k$-th smallest element in a binary search tree.** *Idea.* An in-order traversal visits values in sorted order; stop at the $k$-th. Iteratively with a stack, the cost is $O(h+k)$ for tree height $h$. If the tree changes often and the query is frequent, store subtree sizes in the nodes to answer in $O(h)$.

```python
def kth_smallest(root, k):
    stack, node = [], root
    while stack or node:
        while node: stack.append(node); node = node.left
        node = stack.pop(); k -= 1
        if k == 0: return node.val
        node = node.right
```

## Heaps

**$k$-th largest element in a stream.** Maintain the $k$-th largest value of a growing stream. *Idea.* A min-heap of the $k$ largest values seen; its root is the answer. Each insertion costs $O(\log k)$.

```python
class KthLargest:
    def __init__(self, k, nums):
        self.k, self.heap = k, []
        for x in nums: self.add(x)
    def add(self, x):
        heapq.heappush(self.heap, x)
        if len(self.heap) > self.k: heapq.heappop(self.heap)
        return self.heap[0]
```

**Last stone weight.** Repeatedly smash the two heaviest stones; equal stones vanish, otherwise the difference remains. Return the last weight or 0. *Idea.* A max-heap (negated values in Python's min-heap). $O(n\log n)$.

```python
def last_stone_weight(stones):
    h = [-s for s in stones]; heapq.heapify(h)
    while len(h) > 1:
        a, b = -heapq.heappop(h), -heapq.heappop(h)
        if a != b: heapq.heappush(h, -(a - b))
    return -h[0] if h else 0
```

**$k$ closest points to the origin.** *Idea.* A max-heap of size $k$ keyed by squared distance (no square root needed) keeps the $k$ closest seen so far, in $O(n\log k)$; quickselect gives expected $O(n)$.

```python
def k_closest(points, k):
    heap = []
    for x, y in points:
        heapq.heappush(heap, (-(x * x + y * y), x, y))
        if len(heap) > k: heapq.heappop(heap)
    return [(x, y) for _, x, y in heap]
```

## Graphs and grids

**Clone a graph.** Deep-copy a connected undirected graph given one node. *Idea.* Traverse (BFS or DFS) with a dictionary from original node to its copy; create a copy the first time a node is seen and connect copies as edges are traversed. The dictionary also prevents infinite loops on cycles. $O(V+E)$.

```python
class GraphNode:
    def __init__(self, val, neighbors=None): self.val, self.neighbors = val, neighbors or []

def clone_graph(node):
    if not node: return None
    copies = {node: GraphNode(node.val)}; queue = deque([node])
    while queue:
        cur = queue.popleft()
        for nb in cur.neighbors:
            if nb not in copies: copies[nb] = GraphNode(nb.val); queue.append(nb)
            copies[cur].neighbors.append(copies[nb])
    return copies[node]
```

**Maximum area of an island.** In a grid of 0s and 1s, find the largest 4-connected group of 1s. *Idea.* For each unvisited land cell, flood-fill with an explicit stack (recursion can exceed Python's limit on large grids) and count cells. $O(mn)$.

```python
def max_area_island(grid):
    m, n = len(grid), len(grid[0]); seen = set(); best = 0
    for r in range(m):
        for c in range(n):
            if grid[r][c] and (r, c) not in seen:
                stack, area = [(r, c)], 0; seen.add((r, c))
                while stack:
                    i, j = stack.pop(); area += 1
                    for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                        if 0 <= a < m and 0 <= b < n and grid[a][b] and (a, b) not in seen:
                            seen.add((a, b)); stack.append((a, b))
                best = max(best, area)
    return best
```

**Walls and gates.** Fill each empty room with the distance to its nearest gate (cells: $-1$ wall, 0 gate, infinity empty). *Idea.* Multi-source BFS starting from all gates at once: the first time BFS reaches a room is along a shortest path from the nearest gate. Running a BFS per room would cost $O((mn)^2)$; the multi-source BFS costs $O(mn)$.

```python
INF = 2**31 - 1
def walls_and_gates(rooms):
    m, n = len(rooms), len(rooms[0]) if rooms else 0
    q = deque((r, c) for r in range(m) for c in range(n) if rooms[r][c] == 0)
    while q:
        r, c = q.popleft()
        for a, b in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= a < m and 0 <= b < n and rooms[a][b] == INF:
                rooms[a][b] = rooms[r][c] + 1; q.append((a, b))
    return rooms
```

**Graph valid tree.** Do $n$ nodes and the given undirected edges form a tree? *Idea.* A graph on $n$ nodes is a tree exactly when it has $n-1$ edges and no cycle (equivalently, is connected). With $n-1$ edges, union-find detects a cycle when an edge joins two nodes already in the same set. $O(E\alpha(n))$.

```python
def valid_tree(n, edges):
    if len(edges) != n - 1: return False
    parent = list(range(n))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra == rb: return False
        parent[ra] = rb
    return True
```

**Swim in rising water.** In an $n\times n$ grid of distinct elevations, at time $t$ you can move between adjacent cells whose elevations are at most $t$. Find the earliest time to go from the top-left to the bottom-right. *Idea.* The answer is the minimum over paths of the maximum elevation on the path (a bottleneck shortest path). Dijkstra's algorithm with the path cost "maximum so far" instead of "sum" solves it, because the maximum is monotone along paths; the section on proof obligations explains why the code may mark a cell when it is first pushed. $O(n^2\log n)$. Binary search on $t$ with a flood fill also works.

```python
def swim_in_water(grid):
    n = len(grid); heap = [(grid[0][0], 0, 0)]; seen = {(0, 0)}
    while heap:
        t, r, c = heapq.heappop(heap)
        if (r, c) == (n - 1, n - 1): return t
        for a, b in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= a < n and 0 <= b < n and (a, b) not in seen:
                seen.add((a, b)); heapq.heappush(heap, (max(t, grid[a][b]), a, b))
```

## Dynamic programming

**Minimum cost climbing stairs.** Step $i$ costs $c_i$ to step on; from a step you may climb one or two steps; start at step 0 or 1; reach beyond the last step at minimum cost. *Idea.* $f_i=c_i+\min(f_{i-1},f_{i-2})$ is the cheapest cost to stand on step $i$; the answer is $\min(f_{n-1},f_{n-2})$. Two variables suffice.

```python
def min_cost_climbing(cost):
    a, b = 0, 0                       # cheapest cost to stand before steps i-2 and i-1
    for c in cost: a, b = b, c + min(a, b)
    return min(a, b)
```

**Partition equal subset sum.** Can the array be split into two parts with equal sums? *Idea.* Equivalent to finding a subset with sum $S/2$ (and impossible if the total $S$ is odd). A 0/1-knapsack reachability set over sums, updated item by item; using a bitset (a Python integer) makes each update one shift and one OR. $O(nS)$ bit operations.

```python
def can_partition(nums):
    total = sum(nums)
    if total % 2: return False
    reach = 1                          # bit s set means sum s is reachable
    for x in nums: reach |= reach << x
    return bool(reach >> (total // 2) & 1)
```

**Coin change II: number of combinations.** Given distinct positive denominations and unlimited coins of each, count ways to make the amount. The order of coins is irrelevant. Let $w_a$ count combinations for amount $a$ using denominations processed so far. Before any denomination is processed, $w_0=1$ counts the empty combination and the other entries are zero.

Process one denomination $c$ at a time. For each amount $a$ from $c$ upward, retain the old $w_a$ for combinations with no $c$ and add $w_{a-c}$ for combinations with at least one $c$. The latter correspond one-to-one to combinations for $a-c$. Remove one $c$ to go back, or put it back to go forward. The smaller amount has already been updated for denomination $c$, so repeated use is allowed. With denominations 1 and 2, amount 3 has two combinations, $1+1+1$ and $1+2$. If amounts become the outer loop, the recurrence distinguishes the last coin appended and counts $2+1$ separately. The combination algorithm costs $O(\text{amount}\times\text{coins})$ time and $O(\text{amount})$ space.

```python
def coin_change_ways(amount, coins):
    ways = [1] + [0] * amount
    for c in coins:
        for a in range(c, amount + 1): ways[a] += ways[a - c]
    return ways[amount]
```

**Regular-expression matching.** Match a whole string against a pattern with `.` (any character) and `*` (zero or more of the preceding element). *Idea.* Let $m(i,j)$ be whether $s[i:]$ matches $p[j:]$. If $p_{j+1}$ is `*`, either skip the starred element ($`m(i,j+2)`$) or, if $s_i$ matches $p_j$, consume one character and stay ($`m(i+1,j)`$); otherwise characters must match and both advance. Memoisation gives $O(|s|\cdot|p|)$.

```python
def is_match(s, p):
    from functools import lru_cache
    @lru_cache(maxsize=None)
    def m(i, j):
        if j == len(p): return i == len(s)
        first = i < len(s) and p[j] in (s[i], ".")
        if j + 1 < len(p) and p[j + 1] == "*":
            return m(i, j + 2) or (first and m(i + 1, j))
        return first and m(i + 1, j + 1)
    return m(0, 0)
```

## Greedy algorithms and intervals

**Hand of straights.** Can the cards be divided into groups of $w$ consecutive values? *Idea.* The smallest remaining card must start a group (nothing smaller can contain it). Repeatedly take the smallest value with a positive count and remove one of each of the next $w$ values; fail if any is missing. With a sorted list of distinct values and counts, $O(n\log n)$.

```python
def is_n_straight_hand(hand, w):
    if len(hand) % w: return False
    count = Counter(hand)
    for x in sorted(count):
        k = count[x]
        if k:
            for y in range(x, x + w):
                if count[y] < k: return False
                count[y] -= k
    return True
```

**Merge triplets to form a target.** Given triplets and a target triplet, you may replace a triplet with the componentwise maximum of itself and another; can the target appear? *Idea.* Any triplet with a component above the target's can never be used (maxima only grow). Among the remaining ones, the target is reachable exactly when, for each coordinate, some usable triplet equals the target there; merging all usable triplets then produces the target.

```python
def merge_triplets(triplets, target):
    good = set()
    for t in triplets:
        if all(t[i] <= target[i] for i in range(3)):
            good |= {i for i in range(3) if t[i] == target[i]}
    return good == {0, 1, 2}
```

**Insert an interval and merge intervals.** Merge overlapping intervals of a list; insert a new interval into a sorted list of disjoint intervals. *Idea.* After sorting by start, an interval overlaps the last merged one exactly when its start is at most the last end; extend the end, otherwise start a new merged interval. Insertion copies intervals ending before the new one, merges all that overlap it, then copies the rest: $O(n)$ for the insertion, $O(n\log n)$ for merging because of the sort.

```python
def merge_intervals(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out

def insert_interval(intervals, new):
    out, i, n = [], 0, len(intervals)
    s, e = new
    while i < n and intervals[i][1] < s: out.append(list(intervals[i])); i += 1
    while i < n and intervals[i][0] <= e:
        s, e = min(s, intervals[i][0]), max(e, intervals[i][1]); i += 1
    out.append([s, e])
    out += [list(x) for x in intervals[i:]]
    return out
```

**Minimum interval containing each query.** For each query point, return the length of the shortest interval $[l,r]$ containing it (length $r-l+1$), or $-1$. *Idea.* Process queries in increasing order; push onto a min-heap (by length) every interval whose start is at most the query, pop intervals whose end is before the query (they cannot contain this or any later query), and read the heap top. Each interval is pushed and popped once, so after sorting the intervals and the queries the cost is $O(n\log n+q\log q)$.

```python
def min_interval(intervals, queries):
    intervals = sorted(intervals); heap = []; i = 0; ans = {}
    for q in sorted(set(queries)):
        while i < len(intervals) and intervals[i][0] <= q:
            l, r = intervals[i]; heapq.heappush(heap, (r - l + 1, r)); i += 1
        while heap and heap[0][1] < q: heapq.heappop(heap)
        ans[q] = heap[0][0] if heap else -1
    return [ans[q] for q in queries]
```

## Matrices and arithmetic

**Rotate an image by 90 degrees in place.** *Idea.* A clockwise rotation equals transposing the matrix and then reversing each row. $O(n^2)$ time, $O(1)$ extra space.

```python
def rotate(matrix):
    n = len(matrix)
    for i in range(n):
        for j in range(i + 1, n): matrix[i][j], matrix[j][i] = matrix[j][i], matrix[i][j]
    for row in matrix: row.reverse()
    return matrix
```

**Set matrix zeroes.** If an entry is 0, set its whole row and column to 0, in place. *Idea.* Use the first row and first column as markers for which columns and rows to clear, with two flags for whether the first row and first column themselves must be cleared. $O(mn)$ time, $O(1)$ extra space.

```python
def set_zeroes(M):
    m, n = len(M), len(M[0])
    first_row = any(M[0][j] == 0 for j in range(n)); first_col = any(M[i][0] == 0 for i in range(m))
    for i in range(1, m):
        for j in range(1, n):
            if M[i][j] == 0: M[i][0] = M[0][j] = 0
    for i in range(1, m):
        for j in range(1, n):
            if M[i][0] == 0 or M[0][j] == 0: M[i][j] = 0
    if first_row:
        for j in range(n): M[0][j] = 0
    if first_col:
        for i in range(m): M[i][0] = 0
    return M
```

**Happy number.** Repeatedly replace a number by the sum of the squares of its digits; it is happy if this reaches 1. *Idea.* Every number eventually enters a cycle (for a $d$-digit number the next value is at most $81d$, so values stay bounded); detect whether the cycle is the fixed point 1 with a seen-set or with Floyd's two pointers.

```python
def is_happy(n):
    step = lambda x: sum(int(d) ** 2 for d in str(x))
    slow, fast = n, step(n)
    while fast != 1 and slow != fast: slow, fast = step(slow), step(step(fast))
    return fast == 1
```

**Detect squares.** Support adding points and counting, for a query point, the axis-aligned squares of positive area formed with three stored points (with multiplicity). *Idea.* For each stored point that is diagonal to the query (same absolute difference in $x$ and $y$, non-zero), the other two corners are determined; multiply the counts of the three stored points. $O(\text{distinct points})$ per query.

```python
class DetectSquares:
    def __init__(self): self.count = Counter()
    def add(self, p): self.count[tuple(p)] += 1
    def query(self, p):
        x, y = p; total = 0
        for (a, b), c in list(self.count.items()):
            if abs(a - x) == abs(b - y) and a != x:
                total += c * self.count[(a, y)] * self.count[(x, b)]
        return total
```

**Reverse a 32-bit signed integer.** Reverse the digits; return 0 if the result overflows the signed 32-bit range. *Idea.* Build the reversed absolute value digit by digit and check the range; in languages with fixed-width integers the check must happen before the multiplication that would overflow.

```python
def reverse_integer(x):
    sign = -1 if x < 0 else 1; r = int(str(abs(x))[::-1]) * sign
    return r if -2**31 <= r <= 2**31 - 1 else 0
```

## Bit manipulation

**Reverse the bits of a 32-bit unsigned integer.** *Idea.* Shift the result left and append the lowest bit of the input, 32 times. With many calls, reversing bytes through a 256-entry table is faster.

```python
def reverse_bits(n):
    r = 0
    for _ in range(32): r = (r << 1) | (n & 1); n >>= 1
    return r
```

**Sum of two integers without `+` or `-`.** *Idea.* $a\oplus b$ adds without carries and $`(a\mathbin{\&}b)\ll1`$ is the carry; repeat until the carry is zero. In Python, whose integers are unbounded, mask to 32 bits and reinterpret the sign at the end, as fixed-width hardware does.

```python
def get_sum(a, b):
    mask = 0xFFFFFFFF
    while b & mask: a, b = a ^ b, (a & b) << 1
    a &= mask
    return a if a <= 0x7FFFFFFF else ~(a ^ mask)
```

## Index of 150 canonical problems

The table lists 150 problems that recur in coding interviews, grouped by pattern, with the chapter where each is worked. Chapter 147 refers to the solutions above. For the others, the chapter is the one whose text discusses the problem most, found by searching the manuscript for the problem's name and common variants; the problem may appear under a different name there (for example "next greater element" for daily temperatures). Practise the list pattern by pattern, then in random order, which trains recognition (Chapter 128).

| Pattern | Problem | Chapter |
|---|---|---|
| Arrays and hashing | Two Sum | 111 |
|  | Contains Duplicate | 147 |
|  | Valid Anagram | 111 |
|  | Group Anagrams | 111 |
|  | Top K Frequent Elements | 147 |
|  | Product of Array Except Self | 111 |
|  | Valid Sudoku | 118 |
|  | Encode and Decode Strings | 147 |
|  | Longest Consecutive Sequence | 111 |
| Two pointers | Valid Palindrome | 147 |
|  | Two Sum II | 111 |
|  | 3Sum | 111 |
|  | Container With Most Water | 111 |
|  | Trapping Rain Water | 111, 112 |
| Sliding window | Best Time to Buy and Sell Stock | 120 |
|  | Longest Substring Without Repeating Characters | 111 |
|  | Longest Repeating Character Replacement | 111 |
|  | Permutation in String | 147 |
|  | Minimum Window Substring | 111 |
|  | Sliding Window Maximum | 112 |
| Stack | Valid Parentheses | 112 |
|  | Min Stack | 112 |
|  | Evaluate Reverse Polish Notation | 112 |
|  | Generate Parentheses | 118 |
|  | Daily Temperatures | 112 |
|  | Car Fleet | 147 |
|  | Largest Rectangle in Histogram | 112 |
| Binary search | Binary Search | 113 |
|  | Search a 2D Matrix | 113 |
|  | Koko Eating Bananas | 111 |
|  | Find Minimum in Rotated Sorted Array | 111 |
|  | Search in Rotated Sorted Array | 147 |
|  | Time Based Key-Value Store | 147 |
|  | Median of Two Sorted Arrays | 113 |
| Linked list | Reverse Linked List | 112 |
|  | Merge Two Sorted Lists | 147 |
|  | Reorder List | 147 |
|  | Remove Nth Node From End | 147 |
|  | Copy List With Random Pointer | 112 |
|  | Add Two Numbers | 147 |
|  | Linked List Cycle | 112 |
|  | Find the Duplicate Number | 147 |
|  | LRU Cache | 112 |
|  | Merge K Sorted Lists | 147 |
|  | Reverse Nodes in k-Group | 147 |
| Trees | Invert Binary Tree | 114 |
|  | Maximum Depth of Binary Tree | 114 |
|  | Diameter of Binary Tree | 114 |
|  | Balanced Binary Tree | 114 |
|  | Same Tree | 147 |
|  | Subtree of Another Tree | 147 |
|  | Lowest Common Ancestor | 114 |
|  | Binary Tree Level Order Traversal | 114 |
|  | Binary Tree Right Side View | 114 |
|  | Count Good Nodes | 147 |
|  | Validate Binary Search Tree | 114 |
|  | Kth Smallest Element in a BST | 147 |
|  | Construct Binary Tree from Preorder and Inorder | 114 |
|  | Binary Tree Maximum Path Sum | 114 |
|  | Serialize and Deserialize Binary Tree | 114 |
| Tries | Implement Trie | 122 |
|  | Design Add and Search Words | 122 |
|  | Word Search II | 118 |
| Heaps | Kth Largest Element in a Stream | 147 |
|  | Last Stone Weight | 147 |
|  | K Closest Points to Origin | 147 |
|  | Kth Largest Element in an Array | 113 |
|  | Task Scheduler | 129 |
|  | Design Twitter | 128 |
|  | Find Median from Data Stream | 115 |
| Backtracking | Subsets | 118 |
|  | Combination Sum | 118 |
|  | Permutations | 118 |
|  | Subsets II | 118 |
|  | Combination Sum II | 118 |
|  | Word Search | 118 |
|  | Palindrome Partitioning | 118 |
|  | Letter Combinations of a Phone Number | 118 |
|  | N-Queens | 118 |
| Graphs | Number of Islands | 116 |
|  | Clone Graph | 147 |
|  | Max Area of Island | 147 |
|  | Pacific Atlantic Water Flow | 116 |
|  | Surrounded Regions | 116 |
|  | Rotting Oranges | 116 |
|  | Walls and Gates | 147 |
|  | Course Schedule | 128 |
|  | Course Schedule II | 116 |
|  | Redundant Connection | 117 |
|  | Number of Connected Components | 116 |
|  | Graph Valid Tree | 147 |
|  | Word Ladder | 116 |
| Advanced graphs | Reconstruct Itinerary | 116 |
|  | Min Cost to Connect All Points | 117 |
|  | Network Delay Time | 116 |
|  | Swim in Rising Water | 147 |
|  | Alien Dictionary | 116 |
|  | Cheapest Flights Within K Stops | 116 |
| One-dimensional DP | Climbing Stairs | 119 |
|  | Min Cost Climbing Stairs | 147 |
|  | House Robber | 119 |
|  | House Robber II | 120 |
|  | Longest Palindromic Substring | 122 |
|  | Palindromic Substrings | 122 |
|  | Decode Ways | 119 |
|  | Coin Change | 119 |
|  | Maximum Product Subarray | 111 |
|  | Word Break | 118 |
|  | Longest Increasing Subsequence | 119 |
|  | Partition Equal Subset Sum | 147 |
| Two-dimensional DP | Unique Paths | 119 |
|  | Longest Common Subsequence | 119 |
|  | Best Time to Buy and Sell Stock with Cooldown | 119 |
|  | Coin Change II | 147 |
|  | Target Sum | 119 |
|  | Interleaving String | 119 |
|  | Longest Increasing Path in a Matrix | 128 |
|  | Distinct Subsequences | 119 |
|  | Edit Distance | 119 |
|  | Burst Balloons | 120 |
|  | Regular Expression Matching | 147 |
| Greedy | Maximum Subarray | 111 |
|  | Jump Game | 121 |
|  | Jump Game II | 121 |
|  | Gas Station | 121 |
|  | Hand of Straights | 147 |
|  | Merge Triplets | 147 |
|  | Partition Labels | 121 |
|  | Valid Parenthesis String | 147 |
| Intervals | Insert Interval | 147 |
|  | Merge Intervals | 147 |
|  | Non-overlapping Intervals | 121 |
|  | Meeting Rooms | 115 |
|  | Meeting Rooms II | 115 |
|  | Minimum Interval to Include Each Query | 147 |
| Math and geometry | Rotate Image | 147 |
|  | Spiral Matrix | 111 |
|  | Set Matrix Zeroes | 147 |
|  | Happy Number | 147 |
|  | Plus One | 128 |
|  | Pow(x, n) | 109 |
|  | Multiply Strings | 147 |
|  | Detect Squares | 147 |
| Bit manipulation | Single Number | 123 |
|  | Number of 1 Bits | 123 |
|  | Counting Bits | 123 |
|  | Reverse Bits | 147 |
|  | Missing Number | 124 |
|  | Sum of Two Integers | 147 |
|  | Reverse Integer | 147 |

## Implementation laboratory

The tests run every solution of this chapter. Wherever a simple exhaustive or library-based reference exists, the solution is compared with it on random inputs; the remaining problems are checked on hand-worked cases, including the edge cases interviewers ask about (empty input, one element, duplicates, negative numbers, overflow).

```python
rng = random.Random(147)
trials = 0

# Arrays, hashing and strings.
for _ in range(500):
    a = [rng.randint(0, 9) for _ in range(rng.randint(0, 12))]; k = rng.randint(0, 5)
    brute = any(a[i] == a[j] and j - i <= k for i in range(len(a)) for j in range(i + 1, len(a)))
    assert contains_nearby_duplicate(a, k) == brute; trials += 1
for _ in range(300):
    a = [rng.randint(0, 6) for _ in range(rng.randint(1, 30))]; c = Counter(a)
    k = rng.randint(1, len(c)); got = top_k_frequent(a, k)
    assert len(got) == k == len(set(got))
    assert sorted((c[x] for x in got), reverse=True) == sorted(c.values(), reverse=True)[:k]; trials += 1
for strs in ([], [""], ["", ""], ["a#b", "12#", "#"], ["x" * 100, "3#abc"]):
    assert decode(encode(strs)) == strs; trials += 1
for s, want in [("A man, a plan, a canal: Panama", True), ("race a car", False), ("", True), (".,", True), ("0P", False)]:
    assert is_palindrome(s) == want; trials += 1
for _ in range(400):
    s1 = "".join(rng.choice("abc") for _ in range(rng.randint(1, 4)))
    s2 = "".join(rng.choice("abc") for _ in range(rng.randint(0, 10)))
    brute = any(sorted(s2[i:i + len(s1)]) == sorted(s1) for i in range(len(s2) - len(s1) + 1))
    assert check_inclusion(s1, s2) == brute; trials += 1
for _ in range(300):
    x, y = rng.randint(0, 10**12), rng.choice([0, rng.randint(0, 10**9)])
    assert multiply_strings(str(x), str(y)) == str(x * y); trials += 1

# Two pointers, stacks, windows.
for _ in range(500):
    h = [rng.randint(0, 6) for _ in range(rng.randint(0, 15))]
    brute = sum(max(0, min(max(h[:i + 1]), max(h[i:])) - h[i]) for i in range(len(h)))
    assert trap(h) == brute; trials += 1
ms = MinStack(); shadow = []
for _ in range(1000):
    if shadow and rng.random() < 0.4: ms.pop(); shadow.pop()
    else: x = rng.randint(-50, 50); ms.push(x); shadow.append(x)
    if shadow: assert ms.top() == shadow[-1] and ms.get_min() == min(shadow)
trials += 1
def fleets_by_simulation(target, pos, spd):
    # A car joins the fleet ahead if it would reach that fleet's position at or before the target.
    cars = sorted(zip(pos, spd), reverse=True); arrival = []
    for p, v in cars:
        t = (target - p) / v
        arrival.append(max(t, arrival[-1]) if arrival else t)
    return len(set(arrival))
for _ in range(300):
    n = rng.randint(1, 8); pos = rng.sample(range(0, 50), n); spd = [rng.randint(1, 5) for _ in range(n)]
    assert car_fleet(60, pos, spd) == fleets_by_simulation(60, pos, spd); trials += 1
def valid_with_stars_brute(s):
    for choice in itertools.product("()" + "_", repeat=s.count("*")):
        it = iter(choice); t = "".join(next(it) if c == "*" else c for c in s).replace("_", "")
        bal = 0
        for c in t:
            bal += 1 if c == "(" else -1
            if bal < 0: break
        if bal == 0: return True
    return False
for _ in range(400):
    s = "".join(rng.choice("()*") for _ in range(rng.randint(0, 8)))
    assert check_valid_string(s) == valid_with_stars_brute(s); trials += 1

# Binary search.
for _ in range(500):
    a = sorted(rng.sample(range(-30, 30), rng.randint(1, 12))); r = rng.randrange(len(a)); a = a[r:] + a[:r]
    t = rng.randint(-32, 32); i = search_rotated(a, t)
    assert (i == -1 and t not in a) or a[i] == t; trials += 1
tm = TimeMap(); tm.set("k", "v1", 1); tm.set("k", "v2", 4)
assert [tm.get("k", t) for t in (0, 1, 3, 4, 9)] == ["", "v1", "v1", "v2", "v2"] and tm.get("x", 5) == ""
for _ in range(300):
    n = rng.randint(1, 15); a = list(range(1, n + 1)) + [rng.randint(1, n)]
    # several copies of one value are allowed: overwrite some other values with it
    d = a[-1]
    for i in rng.sample(range(n), rng.randint(0, n - 1)):
        if a[i] != d: a[i] = d
    rng.shuffle(a)
    assert find_duplicate(a) == d; trials += 1

# Linked lists.
for _ in range(300):
    a = sorted(rng.randint(0, 20) for _ in range(rng.randint(0, 8)))
    b = sorted(rng.randint(0, 20) for _ in range(rng.randint(0, 8)))
    assert to_list(reverse_list(from_list(a))) == a[::-1]
    assert to_list(merge_two(from_list(a), from_list(b))) == sorted(a + b)
    ls = [sorted(rng.randint(0, 20) for _ in range(rng.randint(0, 5))) for _ in range(rng.randint(0, 5))]
    assert to_list(merge_k([from_list(l) for l in ls])) == sorted(sum(ls, []))
    if a:
        n = rng.randint(1, len(a)); want = a[:len(a) - n] + a[len(a) - n + 1:]
        assert to_list(remove_nth_from_end(from_list(a), n)) == want
    want = []; i, j = 0, len(a) - 1
    while i <= j:
        want.append(a[i]);
        if i != j: want.append(a[j])
        i += 1; j -= 1
    assert to_list(reorder_list(from_list(a))) == want
    x, y = rng.randint(0, 10**8), rng.randint(0, 10**8)
    digits = lambda v: [int(c) for c in str(v)[::-1]]
    assert to_list(add_two_numbers(from_list(digits(x)), from_list(digits(y)))) == digits(x + y)
    k = rng.randint(1, 4)
    want = sum((a[i:i + k][::-1] if i + k <= len(a) else a[i:] for i in range(0, len(a), k)), [])
    assert to_list(reverse_k_group(from_list(a), k)) == want
    trials += 1

# Trees.
def random_tree(n, lo=0, hi=9):
    if n == 0: return None
    left = rng.randint(0, n - 1)
    return TreeNode(rng.randint(lo, hi), random_tree(left, lo, hi), random_tree(n - 1 - left, lo, hi))
def nodes(t): return [] if not t else [t] + nodes(t.left) + nodes(t.right)
def ser(t): return "#" if not t else f"({t.val},{ser(t.left)},{ser(t.right)})"
for _ in range(300):
    s = random_tree(rng.randint(0, 9), 0, 2)
    t = rng.choice(nodes(s)) if s and rng.random() < 0.5 else random_tree(rng.randint(0, 3), 0, 2)
    assert is_subtree(s, t) == (ser(t) in {ser(x) for x in nodes(s)} | ({"#"} if t is None else set()))
    assert same_tree(s, s) and (same_tree(s, t) == (ser(s) == ser(t)))
    def brute_good(node, best):
        if not node: return 0
        return (node.val >= best) + brute_good(node.left, max(best, node.val)) + brute_good(node.right, max(best, node.val))
    assert good_nodes(s) == brute_good(s, -10**9)
    trials += 1
def bst_insert(root, v):
    if not root: return TreeNode(v)
    if v < root.val: root.left = bst_insert(root.left, v)
    else: root.right = bst_insert(root.right, v)
    return root
for _ in range(200):
    vals = rng.sample(range(100), rng.randint(1, 20)); root = None
    for v in vals: root = bst_insert(root, v)
    k = rng.randint(1, len(vals))
    assert kth_smallest(root, k) == sorted(vals)[k - 1]; trials += 1

# Heaps.
for _ in range(200):
    k = rng.randint(1, 5); init = [rng.randint(0, 50) for _ in range(rng.randint(k - 1, 8))]
    kl = KthLargest(k, init); seen = list(init)
    for _ in range(10):
        x = rng.randint(0, 50); seen.append(x)
        assert kl.add(x) == sorted(seen, reverse=True)[k - 1]
    trials += 1
def stones_brute(s):
    s = sorted(s)
    while len(s) > 1:
        a, b = s.pop(), s.pop()
        if a != b: s.append(a - b); s.sort()
    return s[0] if s else 0
for _ in range(300):
    st = [rng.randint(1, 20) for _ in range(rng.randint(0, 8))]
    assert last_stone_weight(st) == stones_brute(st); trials += 1
for _ in range(300):
    pts = [(rng.randint(-9, 9), rng.randint(-9, 9)) for _ in range(rng.randint(1, 15))]; k = rng.randint(1, len(pts))
    d = sorted(x * x + y * y for x, y in pts)
    assert sorted(x * x + y * y for x, y in k_closest(pts, k)) == d[:k]; trials += 1

# Graphs and grids.
for _ in range(100):
    n = rng.randint(1, 8); g = [GraphNode(i) for i in range(n)]
    for i in range(1, n):                                   # connected: tree plus extra edges
        j = rng.randrange(i); g[i].neighbors.append(g[j]); g[j].neighbors.append(g[i])
    for _ in range(rng.randint(0, 5)):
        i, j = rng.randrange(n), rng.randrange(n)
        if i != j and g[j] not in g[i].neighbors: g[i].neighbors.append(g[j]); g[j].neighbors.append(g[i])
    c = clone_graph(g[0]); seen, stack = {c}, [c]
    while stack:
        x = stack.pop()
        assert x not in g and sorted(nb.val for nb in x.neighbors) == sorted(nb.val for nb in g[x.val].neighbors)
        for nb in x.neighbors:
            if nb not in seen: seen.add(nb); stack.append(nb)
    assert len(seen) == n; trials += 1
def components_sizes(grid):
    m, n = len(grid), len(grid[0]); parent = {}
    def find(x):
        while parent[x] != x: x = parent[x]
        return x
    for r in range(m):
        for c in range(n):
            if grid[r][c]: parent[(r, c)] = (r, c)
    for (r, c) in list(parent):
        for a, b in ((r + 1, c), (r, c + 1)):
            if (a, b) in parent: parent[find((a, b))] = find((r, c))
    return Counter(find(x) for x in parent)
for _ in range(200):
    grid = [[int(rng.random() < 0.45) for _ in range(rng.randint(1, 7))] for _ in range(1)]
    grid = [[int(rng.random() < 0.45) for _ in range(len(grid[0]))] for _ in range(rng.randint(1, 7))]
    sizes = components_sizes(grid)
    assert max_area_island(grid) == (max(sizes.values()) if sizes else 0); trials += 1
for _ in range(200):
    m, n = rng.randint(1, 6), rng.randint(1, 6)
    rooms = [[rng.choice([INF, INF, INF, -1, 0]) for _ in range(n)] for _ in range(m)]
    orig = [row[:] for row in rooms]; walls_and_gates(rooms)
    for r in range(m):
        for c in range(n):
            if orig[r][c] == INF:                    # BFS from this room to the nearest gate
                dist = {(r, c): 0}; q = deque([(r, c)]); best = INF
                while q:
                    i, j = q.popleft()
                    if orig[i][j] == 0: best = dist[(i, j)]; break
                    for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                        if 0 <= a < m and 0 <= b < n and orig[a][b] != -1 and (a, b) not in dist:
                            dist[(a, b)] = dist[(i, j)] + 1; q.append((a, b))
                assert rooms[r][c] == best
    trials += 1
for _ in range(300):
    n = rng.randint(1, 7); edges = [e for e in itertools.combinations(range(n), 2) if rng.random() < 0.4]
    adj = defaultdict(set)
    for a, b in edges: adj[a].add(b); adj[b].add(a)
    seen, stack = {0}, [0]
    while stack:
        for nb in adj[stack.pop()]:
            if nb not in seen: seen.add(nb); stack.append(nb)
    assert valid_tree(n, edges) == (len(edges) == n - 1 and len(seen) == n); trials += 1
for _ in range(100):
    n = rng.randint(1, 6); vals = rng.sample(range(n * n), n * n); grid = [vals[i * n:(i + 1) * n] for i in range(n)]
    def reachable(t):
        if grid[0][0] > t: return False
        seen, stack = {(0, 0)}, [(0, 0)]
        while stack:
            r, c = stack.pop()
            for a, b in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= a < n and 0 <= b < n and grid[a][b] <= t and (a, b) not in seen: seen.add((a, b)); stack.append((a, b))
        return (n - 1, n - 1) in seen
    assert swim_in_water(grid) == min(t for t in range(n * n) if reachable(t)); trials += 1

# Dynamic programming.
def climb_brute(cost):
    from functools import lru_cache
    @lru_cache(maxsize=None)
    def f(i): return 0 if i >= len(cost) else cost[i] + min(f(i + 1), f(i + 2))
    return min(f(0), f(1)) if len(cost) > 1 else (f(0) if cost else 0) * 0
for _ in range(300):
    cost = [rng.randint(0, 20) for _ in range(rng.randint(2, 12))]
    assert min_cost_climbing(cost) == climb_brute(cost); trials += 1
for _ in range(300):
    a = [rng.randint(1, 12) for _ in range(rng.randint(1, 10))]
    brute = any(2 * sum(c) == sum(a) for r in range(len(a) + 1) for c in itertools.combinations(a, r))
    assert can_partition(a) == brute; trials += 1
def ways_brute(amount, coins, i=0):
    if amount == 0: return 1
    if i == len(coins) or amount < 0: return 0
    return ways_brute(amount - coins[i], coins, i) + ways_brute(amount, coins, i + 1)
for _ in range(200):
    coins = rng.sample(range(1, 9), rng.randint(1, 4)); amount = rng.randint(0, 25)
    assert coin_change_ways(amount, coins) == ways_brute(amount, coins); trials += 1
import re as _re
for _ in range(1500):
    s = "".join(rng.choice("ab") for _ in range(rng.randint(0, 6)))
    p = ""
    for _ in range(rng.randint(0, 5)):
        p += rng.choice("ab.")
        if rng.random() < 0.4: p += "*"
    assert is_match(s, p) == bool(_re.fullmatch(p, s)); trials += 1

# Greedy and intervals.
def straight_brute(hand, w):
    if not hand: return True
    if len(hand) % w: return False
    x = min(hand); rest = list(hand)
    for y in range(x, x + w):
        if y not in rest: return False
        rest.remove(y)
    return straight_brute(rest, w)
for _ in range(400):
    hand = [rng.randint(0, 6) for _ in range(rng.randint(0, 9))]; w = rng.randint(1, 3)
    assert is_n_straight_hand(hand, w) == straight_brute(hand, w); trials += 1
for _ in range(300):
    ts = [[rng.randint(1, 5) for _ in range(3)] for _ in range(rng.randint(1, 5))]; target = [rng.randint(1, 5) for _ in range(3)]
    brute = any([max(t[i] for t in sub) for i in range(3)] == target
                for r in range(1, len(ts) + 1) for sub in itertools.combinations(ts, r))
    assert merge_triplets(ts, target) == brute; trials += 1
def cover(intervals): return {x for s, e in intervals for x in range(2 * s, 2 * e + 1)}   # doubled to keep touching points
for _ in range(400):
    iv = [[s, s + rng.randint(0, 5)] for s in (rng.randint(0, 20) for _ in range(rng.randint(0, 7)))]
    merged = merge_intervals(iv)
    assert cover(merged) == cover(iv) and all(merged[i][1] < merged[i + 1][0] for i in range(len(merged) - 1))
    new = [rng.randint(0, 20)]; new.append(new[0] + rng.randint(0, 6))
    assert insert_interval(merged, new) == merge_intervals(merged + [new]); trials += 1
for _ in range(300):
    iv = [[s, s + rng.randint(0, 6)] for s in (rng.randint(0, 15) for _ in range(rng.randint(0, 6)))]
    qs = [rng.randint(0, 22) for _ in range(rng.randint(1, 6))]
    brute = [min((r - l + 1 for l, r in iv if l <= q <= r), default=-1) for q in qs]
    assert min_interval(iv, qs) == brute; trials += 1

# Matrices and arithmetic.
for _ in range(200):
    n = rng.randint(1, 6); M = [[rng.randint(0, 9) for _ in range(n)] for _ in range(n)]
    assert rotate([row[:] for row in M]) == [list(r) for r in zip(*M[::-1])]
    m, k = rng.randint(1, 5), rng.randint(1, 5); Z = [[rng.choice([0, 1, 2, 3]) for _ in range(k)] for _ in range(m)]
    rows = {i for i in range(m) if 0 in Z[i]}; cols = {j for j in range(k) if any(Z[i][j] == 0 for i in range(m))}
    want = [[0 if i in rows or j in cols else Z[i][j] for j in range(k)] for i in range(m)]
    assert set_zeroes([row[:] for row in Z]) == want; trials += 1
def happy_brute(n):
    seen = set()
    while n != 1 and n not in seen: seen.add(n); n = sum(int(d) ** 2 for d in str(n))
    return n == 1
assert [x for x in range(1, 50) if is_happy(x)] == [x for x in range(1, 50) if happy_brute(x)]
assert is_happy(7) and is_happy(19) and not is_happy(2)
ds = DetectSquares()
for p in ([3, 10], [11, 2], [3, 2]): ds.add(p)
assert ds.query([11, 10]) == 1 and ds.query([14, 8]) == 0
ds.add([11, 2]); assert ds.query([11, 10]) == 2
assert [reverse_integer(x) for x in (123, -123, 120, 0, 1534236469, -2147483412)] == [321, -321, 21, 0, 0, -2143847412]

# Bits.
for _ in range(1000):
    x = rng.getrandbits(32)
    assert reverse_bits(x) == int(format(x, "032b")[::-1], 2)
    a, b = rng.randint(-2**30, 2**30), rng.randint(-2**30, 2**30)
    assert get_sum(a, b) == a + b; trials += 1
print("all problem tests passed:", trials, "randomised and hand-worked checks")
```

Two details in these solutions are easy to get wrong and are exactly what the randomised comparisons guard against: in the car-fleet problem, a car that catches a fleet exactly at the target counts as part of it (hence `t > slowest` rather than `>=`), and in coin change II the loop order over coins and amounts decides whether combinations or ordered sequences are counted.

The block below adds randomised checks for the five solutions that the laboratory above tests only on hand-worked cases (encoding, palindromes, the time-based store, square detection and integer reversal).

```python
# Additional randomised checks for the solutions that the laboratory above tests only on hand-worked cases.
rng_add = random.Random(1472)
for _ in range(500):
    strs = ["".join(rng_add.choice("ab#12 ") for _ in range(rng_add.randint(0, 6))) for _ in range(rng_add.randint(0, 5))]
    assert decode(encode(strs)) == strs
    s = "".join(rng_add.choice("aAb1,. ") for _ in range(rng_add.randint(0, 10)))
    core = [c.lower() for c in s if c.isalnum()]
    assert is_palindrome(s) == (core == core[::-1])
for _ in range(200):
    tm, hist = TimeMap(), defaultdict(list); t = 0
    for _ in range(rng_add.randint(0, 12)):
        t += rng_add.randint(1, 3); k = rng_add.choice("xy"); v = f"v{t}"; tm.set(k, v, t); hist[k].append((t, v))
    for _ in range(10):
        k, q = rng_add.choice("xyz"), rng_add.randint(0, t + 2)
        older = [v for ts, v in hist[k] if ts <= q]
        assert tm.get(k, q) == (older[-1] if older else "")
for _ in range(200):
    ds, pts = DetectSquares(), []
    for _ in range(rng_add.randint(0, 12)):
        p = [rng_add.randint(0, 4), rng_add.randint(0, 4)]; ds.add(p); pts.append(tuple(p))
    q = (rng_add.randint(0, 4), rng_add.randint(0, 4))
    brute = sum(1 for i, j, k in itertools.permutations(range(len(pts)), 3)
                if (lambda a, b, c: a[0] == q[0] and c[1] == q[1] and b == (c[0], a[1]) and abs(c[0] - q[0]) == abs(a[1] - q[1]) > 0)(pts[i], pts[j], pts[k]))
    assert ds.query(list(q)) == brute
for _ in range(2000):
    x = rng_add.randint(-2**31, 2**31 - 1); r = int(str(abs(x))[::-1]) * (1 if x >= 0 else -1)
    assert reverse_integer(x) == (r if -2**31 <= r < 2**31 else 0)
print("additional randomised checks passed")
```

## Interview questions with model answers

**"How do you recognise that a problem needs a heap?"** The problem repeatedly asks for the smallest or largest of a changing set ("$`k`$ largest", "next event", "merge sorted streams", "schedule by priority"), and full sorting would redo work each time. A heap gives $O(\log n)$ updates and $O(1)$ access to the extreme.

**"When does a sliding window not work for a subarray problem?"** When the condition is not monotone in the window's extent: with negative numbers, extending a window can decrease its sum, so "sum at least $k$" cannot be maintained by moving two pointers forward. Prefix sums with a hash map or a monotonic deque are needed instead (Chapter 111).

**"Why can Dijkstra's algorithm solve swim in rising water?"** Dijkstra's correctness needs a path cost that never decreases when a path is extended and that is compatible with prefixes. The maximum elevation along a path has both properties, as the sum of non-negative weights does, so the greedy extraction of the cheapest frontier node remains correct.

**"How do you test your solution in an interview?"** Walk through a small example by hand, then the edge cases (empty, single element, duplicates, extremes, overflow), and, when there is time, describe the brute-force comparison that this chapter's laboratory performs.

## Exercises

**Exercise 147.1.** Modify `top_k_frequent` so that ties in frequency are broken by smaller value first, and state its complexity.

*Solution.* Sort each bucket before reading it, or sort all distinct values by the key (−count, value) and take $k$: $O(n+d\log d)$ for $d$ distinct values, or $O(n\log n)$.

**Exercise 147.2.** Why does `find_duplicate` need the values to lie in $[1,n]$, and what goes wrong if 0 is allowed?

*Solution.* Index 0 is the starting point of the walk and must not be the target of any arrow; otherwise the walk from 0 could be part of a cycle that is entered without a second predecessor, and the cycle entrance would not be a duplicated value.

**Exercise 147.3.** Extend `is_match` to support `+` (one or more of the preceding element).

*Solution.* `x+` equals `xx*`: if $p_{j+1}$ is `+`, require that $s_i$ matches $p_j$ and continue as if the pattern at $j$ were `x*` with $i+1$: return `first and m_star(i + 1, j)`, where `m_star` is the starred case. Alternatively rewrite the pattern before matching.

**Exercise 147.4.** In `min_interval`, why are intervals whose end is before the current query popped only when they reach the top of the heap rather than all at once?

*Solution.* The heap is ordered by length, not by end, so stale intervals deep in the heap cannot be found cheaply; removing them lazily when they surface is correct because an interval that has ended before this query has also ended before every later one, and it costs nothing extra since each interval is popped at most once.

**Exercise 147.5.** Give an array with a negative entry and a bound $S$ for which the two-pointer solution of "longest subarray with sum at most $S$" returns a wrong answer, and say which property of the window fails.

*Solution.* With $a=(5,-5,1)$ and $S=1$, the whole array (sum 1) is valid, of length 3. The two-pointer method, after reading 5, drops it because the window sum exceeds 1, and then never reconsiders a window starting at index 0, so it returns 2. Validity is not monotone: the valid window $[5,-5,1]$ contains the invalid subwindow $[5]$.

**Exercise 147.6.** In Floyd's method, the first meeting happens after $i$ steps. Show that $i$ is at most $\mu+\lambda$, so that the method takes linear time.

*Solution.* Once the slow pointer enters the cycle, after $\mu$ steps, the fast pointer is somewhere on the cycle and gains one position per step, so it catches the slow one within $\lambda$ further steps; hence $i\le\mu+\lambda\le n+1$.

## Fundamentals and follow-up

### Coding bank transfer practice

**Fundamentals.** A problem asks for a contiguous subarray. Can the selected positions skip elements?

**Follow-up.** Count subarrays of $[1,-1,1]$ summing to one using prefix sums. Explain the initial count for prefix zero.

### Worked solutions

**Fundamentals.** A subarray uses consecutive positions between its two endpoints. A subsequence can skip positions.

**Follow-up.** Include a virtual prefix of sum zero before position zero. As running prefixes 1, 0 and 1 arrive, count earlier prefixes equal to current sum minus one. The contributions are 1, 0 and 2, total 3. Every counted prefix pair defines one contiguous interval, and the initial zero allows intervals beginning at the first element.

## Further reading

Steven Skiena, *The Algorithm Design Manual* (3rd edition, 2020), and Jon Kleinberg and Éva Tardos, *Algorithm Design* (2005), teach the techniques behind these problems with proofs. Gayle Laakmann McDowell, *Cracking the Coding Interview* (6th edition, 2015), and Aditya Bhargava, *Grokking Algorithms* (2016), present interview-style practice. Practice platforms group these problems by pattern under their usual names, which this chapter's index uses so that the list can be matched with them. Chapters 105 to 129 contain the theory, proofs and further problems for every pattern.
