# Python for algorithmic interviews

A Python list can contain references to the same object more than once. A heap can compare a second tuple field when priorities tie. Details like these affect whether an interview implementation runs and what it returns.

We'll start with what Python stores and what its operations cost. For each tool, practice the part that can surprise you: a tie in a priority queue, a mutation through an alias, or an iterator that has already been consumed.

## Names, objects, and references

In Python every value is an **object**: an integer, a list, a function, a class. An object has an **identity** (which never changes during its lifetime; in CPython it is the object's memory address, returned by `id`), a **type**, and a **value**. A **name** (a variable) is not a box containing a value; it is a label bound to an object. Assignment `x = expr` evaluates `expr` to an object and binds the name `x` to it. It never copies the object.

```python
a = [1, 2, 3]
b = a            # b is bound to the same list object as a
b.append(4)      # mutate the object
assert a == [1, 2, 3, 4] and a is b

b = [9]          # rebind b to a new object; a is unaffected
assert a == [1, 2, 3, 4] and a is not b
```

Two operations look similar and are completely different. **Mutation** changes an object in place (`b.append(4)`, `b[0] = 7`, `b += [5]` for lists), and every name bound to that object sees the change. **Rebinding** makes a name refer to a different object (`b = [9]`), which affects no other name.

**Identity versus equality.** `a is b` asks whether two names refer to the same object; `a == b` asks whether the objects have equal values, as defined by their type's `__eq__` method. Two separately constructed lists with the same elements are equal but not identical. For your own classes without an `__eq__` method, `==` falls back to identity: two `Node(3)` objects are not equal even though they hold the same value. This distinction is central to linked structures (Chapter 112): when detecting a cycle in a linked list, you must ask whether you have reached *the same node object* again, not a node with the same value, since different nodes may hold equal values. Comparing `node1 is node2` (or storing nodes in a set, which for default objects uses identity-based hashing and equality) is correct; comparing `node1.val == node2.val` is not.

**Always write `x is None`, not `x == None`.** `None` is a single object, and `is` cannot be overridden by a class, while `==` can (NumPy arrays, for instance, return an array for `==`).

**Mutability.** Lists, dictionaries, sets and most user-defined objects are mutable; integers, floats, strings, tuples and frozensets are immutable. "Changing" an immutable object always creates a new one: `s += "x"` on a string binds `s` to a new string. A tuple is immutable in the sense that its slots always refer to the same objects, but if one of those objects is a list, the list can still be mutated.

### Function calls pass references

A function call binds the parameter names to the argument objects, exactly as an assignment would. This is sometimes called "pass by object reference" or "call by sharing". The useful rule is not "pass by value" or "pass by reference" but: **the callee receives new local names bound to the caller's objects**. Mutating such an object is visible to the caller; rebinding the local name is not.

```python
def mutate(xs):
    xs.append(1)          # mutates the caller's list

def rebind(xs):
    xs = [99]             # binds the local name to a new list; the caller's name is untouched

items = []
mutate(items)
rebind(items)
assert items == [1]
```

Tracing it with the binding diagram that readers of the first edition drew in the margin: `items = []` creates a list object L and binds `items` to it. `mutate(items)` binds the parameter `xs` to L; `xs.append(1)` mutates L, so `items` sees `[1]`. `rebind(items)` binds a new local `xs` to L, then `xs = [99]` creates a new object M and rebinds `xs` to it; L is untouched, M is discarded when the function returns.

This matters in recursive algorithms. In backtracking (Chapter 118), a single `path` list is typically mutated (append before the recursive call, pop after it), and when a complete solution is found, a **copy** must be stored (`results.append(path[:])`), because storing `path` itself stores a reference to the one list that will be emptied by later pops.

### Copies: shallow and deep

`list(x)`, `x[:]`, `x.copy()` and `copy.copy(x)` make a **shallow copy**: a new outer container whose slots refer to the same element objects. `copy.deepcopy(x)` recursively copies the elements too. For a list of integers, a shallow copy is enough (integers are immutable); for a list of lists, a shallow copy shares the inner lists.

The most common Python bug in grid and dynamic-programming problems follows from this:

```python
bad = [[0] * 3] * 2          # the outer list holds two references to ONE inner list
bad[0][0] = 1
assert bad == [[1, 0, 0], [1, 0, 0]]

good = [[0] * 3 for _ in range(2)]   # the comprehension creates a new inner list per row
good[0][0] = 1
assert good == [[1, 0, 0], [0, 0, 0]]
```

`[0] * 3` is fine, because the three slots refer to the immutable integer `0`, and assigning to a slot rebinds the slot rather than mutating the integer. `[inner] * 2` creates two slots referring to the same list `inner`, so mutating `bad[0]` mutates `bad[1]`. In a dynamic-programming table this bug silently corrupts every row.

### Default arguments are evaluated once

A default argument value is evaluated once, when the `def` statement runs, and the same object is reused on every call that omits the argument. A mutable default therefore accumulates state across calls:

```python
def append_bad(x, acc=[]):
    acc.append(x); return acc

assert append_bad(1) == [1]
assert append_bad(2) == [1, 2]     # the same list as in the first call

def append_good(x, acc=None):
    if acc is None:
        acc = []
    acc.append(x); return acc

assert append_good(1) == [1] and append_good(2) == [2]
```

The same applies to memoization dictionaries passed as defaults (`def f(n, memo={})`): the cache persists between unrelated calls, which can hide bugs in testing and leak memory.

## The cost of the built-in containers

| Operation | `list` | `dict` / `set` | `collections.deque` | `str` |
|---|---|---|---|---|
| index `x[i]` | $O(1)$ | | $O(n)$ (from the nearer end) | $O(1)$ |
| append / add at end | $O(1)$ amortized | $O(1)$ expected | $O(1)$ | new string: $O(n)$ |
| pop from end | $O(1)$ | | $O(1)$ | |
| insert / pop at front | $O(n)$ | | $O(1)$ | |
| insert / delete in middle | $O(n)$ | | $O(n)$ | |
| membership `in` | $O(n)$ | $O(1)$ expected | $O(n)$ | $O(nm)$ worst case for substrings |
| slice `x[a:b]` | $O(b-a)$, copies | | not supported | $O(b-a)$, copies |
| `len` | $O(1)$ | $O(1)$ | $O(1)$ | $O(1)$ |
| `min`, `max`, `sum`, `x.index(v)`, `x.count(v)` | $O(n)$ | | $O(n)$ | $O(n)$ |
| sort | $O(n\log n)$ | | | |

Each entry follows from how the container is implemented, which is why the implementations are worth understanding.

### Lists are dynamic arrays

A Python list is a contiguous array of references (pointers to objects) with some spare capacity at the end. Indexing computes an address, so it is constant time. Appending writes into the spare capacity; when the capacity is exhausted, the list allocates a larger array (CPython grows by roughly one eighth plus a constant, other implementations commonly double) and copies the references. A single append that triggers a resize costs $O(n)$, but resizes are rare, and the total cost of $n$ appends is $O(n)$, so each append costs $O(1)$ **amortized**.

The argument for geometric growth: if the capacity grows by a factor $g>1$ at each resize, the resizes during $n$ appends copy at most $n+n/g+n/g^2+\dots\le n\cdot\frac{g}{g-1}$ elements in total, a linear amount. With growth by a constant amount $c$ instead, the copies total $c+2c+3c+\dots\approx n^2/(2c)$, quadratic. The laboratory counts the copies under both policies.

Inserting or deleting at position $i$ shifts all later references by one place, costing $O(n-i)$; so `list.pop(0)` and `list.insert(0, x)` are linear, and a queue implemented with `pop(0)` makes breadth-first search quadratic. Use `collections.deque`.

Slicing creates a new list and copies the references in the slice: `a[l:r]` costs $O(r-l)$ time and memory. Recursive algorithms that pass slices (`merge_sort(a[:mid])`, `binary_search(a[mid:])`) therefore add hidden copying: binary search by slicing costs $O(n)$ per call instead of $O(\log n)$ overall. Pass indices instead.

### Dictionaries and sets are hash tables

A dictionary maps keys to values using a **hash table**, an array of slots in which the position of a key is computed from the key itself. The procedure for a lookup `d[k]` is worth knowing exactly, because readers often misunderstand what the hash does:

1. Compute `h = hash(k)`, an integer derived from the key's value (for a string, from its characters; for an integer, essentially the integer itself).
2. Use `h` to choose a starting slot, `h mod capacity` (CPython uses the low bits).
3. Look at the slot. If it is empty, the key is absent. If it holds an entry, compare: first the stored hash with `h` (a cheap integer comparison), and only if the hashes match, the stored key with `k`: object identity (`is`) is sufficient, otherwise use equality (`==`). With the matching stable hash, either identity or equality finds the key. Identity matters for nonreflexive values such as a particular NaN object.
4. Otherwise (a **collision**: a different key occupies the slot), probe the next slot in a deterministic sequence and repeat.

The hash therefore does not give the key's address; it tells the table **where to start looking**. Different keys can have the same hash (the number of possible keys is far larger than the number of hash values), and different hashes can map to the same slot, so identity/equality recognition in step 3 is necessary. What the hash guarantees is the converse: **equal keys must have equal hashes**, so that a key is always looked for where it was stored.

The table keeps its **load factor** (the fraction of occupied slots) below a threshold (about two thirds in CPython) by resizing, which, like list growth, costs $O(n)$ occasionally and $O(1)$ amortized. With a good hash function and a bounded load factor, the expected number of probes is constant, which is why lookups, insertions and deletions are $O(1)$ **expected**. The worst case is $O(n)$, when many keys collide; adversaries can exploit this against predictable hash functions, which is why CPython randomizes string hashes per process (the iteration order of a set of strings can therefore differ between runs; never rely on it).

Two consequences for algorithmic work:

**Keys must be hashable**: their hash must not change while they are in the table, otherwise the entry sits in a slot computed from the old hash and is never found again. That is why mutable built-ins (lists, dicts, sets) are unhashable, and why tuples are hashable only if all their elements are. To use a list as a key, convert it: `tuple(lst)`; for a set, `frozenset(s)`; for a grid, a tuple of tuples or a string.

**Hashing a key costs time proportional to its size.** Hashing a string of length $L$ costs $O(L)$ the first time (CPython caches a string's hash in the object), and equality comparisons in step 3 also cost $O(L)$. A dictionary keyed by long strings or long tuples is therefore not "free": $n$ lookups with keys of length $L$ cost $O(nL)$. This matters when memoizing on tuples that encode large states.

**Custom classes.** By default, objects hash and compare by identity. If you define `__eq__` to compare by value, you must also define `__hash__` consistently (equal objects must have equal hashes) or the class becomes unhashable (Python sets `__hash__` to `None` when `__eq__` is defined without it), and the fields used must not change while the object is a key. A frozen dataclass (`@dataclass(frozen=True)`) provides value equality and a consistent hash automatically.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Point:
    x: int
    y: int

seen = {Point(1, 2)}
assert Point(1, 2) in seen                   # value equality and consistent hash

class Node:
    def __init__(self, val):
        self.val = val

n1, n2 = Node(3), Node(3)
assert n1 != n2 and len({n1, n2}) == 2       # identity semantics: distinct nodes
```

Dictionaries preserve insertion order (guaranteed since Python 3.7). Sets do not have a meaningful order.

### Deques

`collections.deque` is a doubly linked list of fixed-size blocks, giving $O(1)$ appends and pops at both ends. It is the right structure for queues (breadth-first search), for sliding-window maxima (Chapter 112), and for bounded histories (`deque(maxlen=k)` discards from the other end automatically). Indexing into the middle is $O(n)$, so a deque is not a substitute for a list when random access is needed.

### Strings

Strings are immutable sequences of Unicode code points. `s[i]` is $O(1)$; slicing copies; `s + t` creates a new string of length $|s|+|t|$. Building a string by repeated concatenation in a loop is therefore $O(n^2)$ in the worst case (CPython sometimes optimizes `s += t` in place when no other reference to `s` exists, but this is an implementation detail that does not apply in all situations and should not be relied on). Collect the pieces in a list and call `"".join(pieces)` once, which is $O(n)$ in total. The substring test `t in s` uses an efficient search algorithm in practice, but its worst case is not linear for all inputs; Chapter 126 covers linear-time string matching.

`ord(c)` and `chr(i)` convert between characters and code points; `ord(c) - ord('a')` maps lowercase letters to 0–25, common in counting problems with fixed alphabets (an array of 26 counts is faster than a dictionary, though both are $O(1)$ per operation).

## The standard library toolkit

These modules appear in a large fraction of interview solutions; fluency with them saves time and bugs.

**`collections.Counter`** counts hashable items: `Counter("banana") == {'a': 3, 'n': 2, 'b': 1}`. Missing keys return 0 rather than raising. `most_common(k)` returns the $k$ most frequent items. Counters support addition and subtraction (subtraction drops non-positive counts). Comparing two Counters checks anagram-like equality in $O(n)$.

**`collections.defaultdict`** creates missing values with a factory: `defaultdict(list)` for adjacency lists, `defaultdict(int)` for counts. Beware that merely reading `d[k]` inserts `k`; use `k in d` or `d.get(k)` to test without inserting.

**`heapq`** implements a binary min-heap on a list: `heappush`, `heappop`, `heapify` (linear time, Chapter 115), `heappushpop` (push then pop, faster than the two separately), `heapreplace` (pop then push), `nlargest` and `nsmallest`. There is no max-heap: push negated keys, `(-priority, item)`. Heap entries are compared with `<`; tuples compare lexicographically, so `(priority, item)` compares items when priorities tie, which raises a `TypeError` if items are not comparable (dictionaries, custom objects); add a tie-breaking counter: `(priority, counter, item)`.

**`bisect`** performs binary search on sorted lists: `bisect_left(a, x)` returns the first index $i$ with `a[i] >= x` (the "lower bound"), `bisect_right(a, x)` the first index with `a[i] > x` (the "upper bound"); the number of occurrences of `x` is their difference. Both accept a `key` argument since Python 3.10. `insort` inserts while keeping order, but the insertion itself shifts elements and costs $O(n)$; for a sorted structure with fast insertion, use a balanced tree or the third-party `sortedcontainers.SortedList` (Chapter 124), which is often allowed in interviews if you say so.

**`itertools`**: `accumulate` (prefix sums), `combinations`, `permutations`, `product`, `groupby` (groups consecutive equal keys; sort first to group all), `chain`, `islice`, `pairwise` (Python 3.10).

**`functools`**: `cache` and `lru_cache` memoize functions of hashable arguments (Chapter 119); `cmp_to_key` converts a comparison function into a sort key; `reduce`.

**`math`**: `gcd`, `lcm`, `isqrt` (exact integer square root), `comb`, `perm`, `inf`, `prod`, `log2`.

### Keep equal-priority objects in arrival order

A task queue should return the smallest priority number first. Among tasks with the same priority, return the one submitted earlier. With a Python heap, you might store pairs of priority and task. Tuple comparison uses the first differing field. If the priorities match, the heap tries to order the task objects, which can fail for dictionaries or for objects with no ordering method.

Give each push a sequence number and store the priority, sequence and task in that order. Priorities still choose the first task to return. The unique sequence number settles every tie without comparing task data. With priorities 2, 2 and 1 arriving in that order, the priority-1 task comes out first and the priority-2 tasks then come out in their original order. [Python's priority queue implementation notes](https://docs.python.org/3/library/heapq.html#priority-queue-implementation-notes)

```python
from heapq import heappop, heappush
from itertools import count

sequence = count()
tasks = []
for priority, task in [(2, {"job": "first"}), (2, {"job": "second"}), (1, {"job": "urgent"})]:
    heappush(tasks, (priority, next(sequence), task))
assert [heappop(tasks)[2]["job"] for _ in range(3)] == ["urgent", "first", "second"]
```

Each push and pop takes $O(\log n)$ comparisons with $n$ queued items. If the follow-up allows cancelling or changing a task's priority, define how entries are identified and how the queue will skip an obsolete heap entry.

An object-model test starts with one nested list and makes a shallow copy of the outer list. Replacing an outer entry affects only that outer list, but appending to the shared inner list is visible through both references. Use a fixture with nested mutation before claiming that two copies are independent.

## Sorting

`sorted(iterable)` returns a new list; `list.sort()` sorts in place and returns `None` (a common bug is `x = x.sort()`). Python's sort is **Timsort**: it finds runs that are already sorted and merges them, so it is $O(n)$ on sorted or nearly sorted input and $O(n\log n)$ in the worst case. It is **stable**: elements with equal keys keep their original relative order. Stability allows multi-key sorting by successive sorts (sort by the secondary key first, then by the primary key), though a tuple key is usually clearer: `items.sort(key=lambda t: (t[0], -t[1]))` sorts by the first field ascending and the second descending (negation works only for numbers; for strings, sort twice using stability, or use `reverse=True` on a separate pass).

The key function is computed once per element, not once per comparison, so an expensive key costs $O(n)$ evaluations. Sorting a list of $n$ strings of length up to $L$ costs $O(nL\log n)$ in the worst case, since comparisons cost up to $O(L)$.

If you need the original positions after sorting, sort indices or (value, index) pairs: `order = sorted(range(n), key=nums.__getitem__)`. Sorting the caller's list in place changes the caller's data; copy first unless modification is allowed.

## Numbers

**Integers have arbitrary precision.** Python integers never overflow, which removes a class of bugs (no need for the `lo + (hi - lo) // 2` midpoint trick, although it is harmless). But arithmetic on very large integers is not constant time: adding $b$-bit integers costs $O(b)$ and multiplying them more, which matters in problems that build huge numbers (factorials, products of many terms); reduce modulo $p$ as you go when the problem asks for an answer modulo $p$ (Chapter 109).

**Floor division and modulo** follow the rule $`a=(a\thinspace//\thinspace b)\cdot b+(a\thinspace\%\thinspace b)`$ with the remainder having the sign of the divisor: `7 // 2 == 3`, `-7 // 2 == -4`, `-7 % 2 == 1`, `7 % -2 == -1`. This differs from C, Java and JavaScript, which truncate towards zero (`-7 / 2 == -3` in C). To truncate towards zero in Python, use `int(a / b)` for small values (floating point) or `-(-a // b)` patterns carefully; for ceiling division of non-negative integers, `(a + b - 1) // b` or `-(-a // b)`. The modulo rule makes `i % n` a safe circular index even for negative `i`.

**Bitwise operations on negative integers** treat them as infinite two's-complement bit strings: `-1` has all bits set, `~x == -x - 1`. To emulate fixed-width 32-bit arithmetic, mask with `& 0xFFFFFFFF` and convert back by subtracting $2^{32}$ when the sign bit is set (Chapter 123).

**Floating point.** Floats are IEEE 754 double-precision numbers with about 15–17 significant decimal digits; `0.1 + 0.2 != 0.3`. Compare with a tolerance (`math.isclose`), or avoid floats: compare squared distances instead of distances (no square root needed for nearest-point comparisons), compare fractions by cross-multiplication ($a/b< c/d \iff ad< cb$ for positive $b,d$), and use `fractions.Fraction` or integer arithmetic for slopes in geometry problems (Chapter 126). `float('inf')` and `math.inf` are useful sentinels for minima; for integer problems, a large integer sentinel avoids mixing types.

**Booleans are integers**: `True == 1`, so `sum(x > 0 for x in nums)` counts positives.

## Iteration, generators, and laziness

An **iterable** is an object that can produce an iterator (`list`, `str`, `dict`, `range`, files); an **iterator** produces values one at a time with `next` and is exhausted after one pass. A **generator function** (a function containing `yield`) returns a generator, an iterator whose execution is suspended at each `yield` and resumed by the next request. Generators let a computation process data without materializing it, which matters for streaming problems and large inputs.

The important semantic point is single use: iterating over a generator a second time yields nothing.

```python
def running_sum(values):
    total = 0
    for v in values:
        total += v
        yield total

g = running_sum([1, 2, 3])
assert list(g) == [1, 3, 6]
assert list(g) == []            # exhausted
```

If several passes are needed, recreate the generator, store the values in a list, or redesign the computation. `range` objects are not iterators but lazy sequences: they support `len`, indexing and repeated iteration, and `x in range(a, b)` is $O(1)$.

**Comprehensions** build lists, sets and dictionaries in one expression; **generator expressions** (`sum(x * x for x in nums)`) produce values lazily without building a list. Dictionary comprehensions overwrite duplicate keys, keeping the last value.

`enumerate`, `zip` (which stops at the shortest input; `zip(*, strict=True)` raises on length mismatch), `reversed` (an iterator over a sequence in reverse, without copying, unlike `x[::-1]`), `any` and `all` (short-circuiting), and `min`/`max` with `key` and `default` are used constantly.

**Modifying a container while iterating over it** is a bug source: removing from a list while iterating skips elements; changing a dictionary's size during iteration raises `RuntimeError`. Iterate over a copy (`for k in list(d):`) or build a new container. Changing the values (not the keys) of a dictionary during iteration is safe.

## Functions, closures, and scope

A function defined inside another function can read the enclosing function's variables (a **closure**). To rebind such a variable, declare it `nonlocal`; to rebind a module-level variable, `global`. In interview code, nested helper functions with `nonlocal` counters are a common, readable pattern for recursive algorithms (for example, the diameter of a tree in Chapter 114, where the recursion returns heights and updates a `nonlocal best`). Mutating an enclosing object (appending to an enclosing list) does not require `nonlocal`, because it is not rebinding.

**Late binding**: closures look up variables when called, not when defined. Functions created in a loop all see the final value of the loop variable: `[lambda: i for i in range(3)]` produces three functions returning 2. Bind the value as a default argument (`lambda i=i: i`) if each function needs its own.

**Memoization.** `@functools.cache` stores results keyed by the arguments, which must be hashable (convert lists to tuples). The cache lives as long as the function object; for a nested function defined inside a solver, a new cache is created per call of the solver, which is usually what you want. Caching a method on `self` keeps `self` alive in the cache. More important than the decorator is the state: the arguments must be exactly the information that determines the result (Chapter 119).

**Recursion.** Python's default recursion limit is about 1,000 frames, and each frame is relatively expensive. A depth-first search on a path graph or a skewed tree of $10^5$ nodes will exceed it. Options: raise the limit with `sys.setrecursionlimit` (which can crash the interpreter if the C stack overflows, unless run in a thread with a larger stack size), or, more robustly, convert the recursion to an explicit stack (Chapters 114 and 116). Say this in interviews whenever the recursion depth can reach the input size.

**Exceptions** should signal failures, not control normal flow in tight loops (they are slow when raised). Returning a sentinel (`None`, `-1`) for "not found" is idiomatic for search functions; document it.

## Python performance in perspective

Asymptotic complexity dominates for large inputs, but constant factors in Python are large: a pure Python loop does on the order of $10^7$ simple operations per second, built-in functions implemented in C (`sum`, `sorted`, `max`, `str.join`, set operations, `Counter`) are often ten or more times faster than the equivalent loop, and NumPy operations on arrays are faster still. In interviews, write clear code with the right asymptotic complexity, and use built-ins where they are natural; mention constant factors when the interviewer asks or when they decide between two approaches of equal complexity.

Every Python object carries overhead: an integer takes about 28 bytes, a list slot 8 bytes for the reference, an empty dictionary over 60 bytes. A list of $10^7$ Python integers needs several hundred megabytes; a NumPy array of 64-bit integers needs 80 megabytes. Memory estimates in follow-up questions should account for this.

The global interpreter lock (GIL) in CPython allows only one thread to execute Python bytecode at a time, so threads help with input-output-bound concurrency but not with CPU-bound work, for which processes (`multiprocessing`, `concurrent.futures.ProcessPoolExecutor`) are used. Python 3.13 introduced an experimental free-threaded build without the GIL; Chapter 127 and Chapter 66 of the ML part discuss concurrency.

## Inside the containers: analysis

The cost table above is what an interviewer expects every candidate to know. A follow-up such as "why is a dictionary lookup constant time, and when is it not?" or "how many comparisons does `sorted` make on nearly sorted data?" asks for the analysis behind the table. This section derives it for the three structures that matter most (hash tables, dynamic arrays and the built-in sort) and for big integers, and checks every derived number against CPython (the recorded runs used CPython 3.12).

### Open addressing and the expected number of probes

A CPython dictionary is an **open-addressing** hash table: all entries live in one array of $m$ slots ($m$ a power of two), and a key that finds its first slot occupied tries a deterministic sequence of further slots, its **probe sequence**, until it finds the key or an empty slot. (Since Python 3.6 the slots hold small indices into a separate, insertion-ordered array of entries, which is why dictionaries preserve insertion order; the probing is unchanged.) Let $n$ be the number of keys and $\alpha=n/m$ the **load factor**.

The classical analysis assumes **uniform hashing**: each key's probe sequence is a uniformly random permutation of the slots, independent of the other keys. It gives two results.

**Theorem (unsuccessful search).** Under uniform hashing, the expected number of probes in a search for an absent key is at most $1/(1-\alpha)$.

*Proof.* The search makes more than $i$ probes only if the first $i$ slots it probes are occupied. The first probe hits an occupied slot with probability $n/m$; given that, the second probe, uniform over the remaining $m-1$ slots, hits one of the remaining $n-1$ occupied slots with probability $(n-1)/(m-1)\le n/m$; and so on. So the probability of more than $i$ probes is at most $\alpha^i$, and the expected number of probes, which equals the sum over $i\ge0$ of the probability of more than $i$ probes, is at most $\sum_{i\ge0}\alpha^i=1/(1-\alpha)$. $\square$

**Theorem (successful search).** Under uniform hashing, a search for a key chosen uniformly among the $n$ present keys takes at most $\frac1\alpha\ln\frac1{1-\alpha}$ probes in expectation.

*Proof.* Searching for a key repeats the probes made when it was inserted. When the $(i+1)$-th key was inserted, $i$ keys were present, so by the first theorem the insertion took at most $1/(1-i/m)=m/(m-i)$ probes in expectation. Averaging over the $n$ keys,

```math
\frac1n\sum_{i=0}^{n-1}\frac{m}{m-i}=\frac mn\sum_{j=m-n+1}^{m}\frac1j\le\frac1\alpha\int_{m-n}^{m}\frac{dx}{x}=\frac1\alpha\ln\frac{1}{1-\alpha}.\qquad\square
```

At the load factor of two thirds at which CPython resizes a dictionary, these bounds are 3 probes for a miss and about 1.65 for a hit. Uniform hashing is an idealisation: no real probe sequence is a random permutation. **Linear probing** (try the next slot) is far from it because occupied slots form runs that grow by absorbing their neighbours (**primary clustering**); Knuth's analysis gives about $\frac12(1+1/(1-\alpha)^2)$ probes for a miss and $\frac12(1+1/(1-\alpha))$ for a hit with random hash values, so at $\alpha=0.9$ a miss costs about 50 probes instead of 10. CPython's dictionaries use a **perturbed** sequence instead:

```text
i = h & mask;  perturb = h
repeat:  perturb >>= 5;  i = (5*i + 1 + perturb) & mask
```

The higher bits of the hash enter through `perturb`, so two keys that agree in their low bits (and so start in the same slot) soon follow different paths, which defeats clustering. Once `perturb` has shifted to zero, after at most 13 steps for a 64-bit hash, the recurrence is $i\mapsto5i+1\bmod m$. A linear congruential map $x\mapsto ax+c\bmod 2^k$ visits all $2^k$ residues before repeating if and only if $c$ is odd and $a\equiv1\pmod4$ (the Hull–Dobell theorem; Knuth, *The Art of Computer Programming*, Vol. 2, Section 3.2.1.2); here $a=5$ and $c=1$ satisfy it, so every probe sequence eventually reaches every slot, and a search terminates whenever an empty slot exists, which the load-factor limit guarantees. (CPython's sets use a variant that first examines a few adjacent slots, which share a cache line, before jumping.)

**Deletion.** A deleted key cannot simply leave its slot empty: a later key whose probe sequence passed through that slot would then be reported absent, because searches stop at empty slots. CPython marks the slot as a **dummy**, which searches skip and insertions may reuse. Dummies count towards the fill that triggers a resize, and a resize rebuilds the table without them, so a long sequence of insertions and deletions keeps the probe bounds, at the cost of occasional rebuilds.

**When constant time fails.** The theorems assume hash values that behave randomly. String hashes are computed with a keyed function (SipHash, PEP 456; the variant SipHash-1-3 since Python 3.11) whose key is chosen randomly per process, so an attacker who does not know the key cannot choose many colliding strings. Integer hashes are not randomised: `hash(x)` is $x$ reduced modulo the prime $2^{61}-1$ (with $-1$ remapped to $-2$), so all multiples of $2^{61}-1$ hash to 0, every insertion of such a key probes the same sequence through all previous ones, and building a dictionary of $n$ of them costs $\Theta(n^2)$. A service that keys a dictionary by client-chosen integers is therefore exposed to the same denial-of-service attack that motivated randomised string hashing; the defences are to hash such keys with a keyed function or to use a balanced tree.

### Dynamic arrays in CPython

The growth argument of "Lists are dynamic arrays" applies to any factor $g>1$: the copies during $n$ appends total at most $n\cdot g/(g-1)$ element moves. Recent CPython versions (the formula was checked on 3.12 by the laboratory below) compute the new capacity, when an append finds the list full at size $s-1$ and needs size $s$, as

```math
\mathrm{capacity}(s)=\big(s+\lfloor s/8\rfloor+6\big)\ \text{rounded down to a multiple of 4},
```

a growth factor tending to $g=9/8$, so the amortised copying approaches $g/(g-1)=9$ element moves per append in the worst case. The small factor saves memory (at most about 12.5% slack for large lists) at the price of more frequent reallocations, many of which the memory allocator performs in place without copying. When a list shrinks below half its capacity (by `pop` or slice deletion), CPython reallocates it to the same formula applied to the new size. Shrinking only below one half of the capacity, while growing by a factor well above one half, is what prevents a sequence that alternates `append` and `pop` at a boundary from paying a reallocation on every operation; Chapter 108 proves, with a potential function, that a table which doubles when full and halves when a quarter full has constant amortised cost, and that halving when half full does not.

### The built-in sort: Timsort and Powersort

`sorted` and `list.sort` implement **Timsort** (Peters, 2002). It scans the input for **runs**, maximal non-decreasing or strictly decreasing stretches (strictly, so that reversing a decreasing run in place keeps the sort stable); short runs are extended to a minimum length between 32 and 64 by binary insertion sort. Runs are pushed on a stack and merged, and the **merge policy**, which decides when to merge adjacent runs on the stack, determines the cost. Two consequences are what interviewers ask about. On input consisting of $k$ sorted runs of equal length, the cost is about $n$ comparisons to find the runs plus $n\log_2k$ to merge them, instead of $n\log_2n$. And merges use **galloping**: when one run supplies many consecutive outputs, the merge switches from one-by-one comparisons to an exponential search for the boundary (Chapter 113), so merging a short run into a long one costs about the length of the short run times the logarithm of the long one.

The merge policy has a history worth knowing. Timsort's original rule maintained, for the top three runs $X$, $Y$, $Z$ (with $X$ the newest), the invariants $|Z|>|Y|+|X|$ and $|Y|>|X|$, intended to make run lengths grow like Fibonacci numbers and bound the stack depth logarithmically. In 2015, de Gouw, Rot, de Boer, Bubel and Hähnle, attempting to verify the Java port formally, found that checking only the top of the stack does not maintain the invariant deeper in the stack, and constructed inputs that overflowed Java's fixed-size run stack (CAV 2015); CPython and Java were fixed by checking one more stack entry. Auger, Jugé, Nicaud and Pivoteau later proved that Timsort makes $O(n+n\mathcal H)$ comparisons, where $\mathcal H=\sum_i\frac{\ell_i}{n}\log_2\frac{n}{\ell_i}$ is the entropy of the run lengths $\ell_i$ (ESA 2018). Since Python 3.11, CPython chooses merges with the **Powersort** rule of Munro and Wild (ESA 2018), which merges runs in an order close to an optimal binary merge tree for the run lengths and has a cost within $n\mathcal H+O(n)$ comparisons. For random input, $\mathcal H=\log_2n$ up to lower-order terms and the comparison count is close to the information-theoretic minimum $\log_2n!$; for sorted input, $\mathcal H=0$ and the sort makes $n-1$ comparisons.

### Big integers

A CPython integer is an array of 30-bit digits. Addition and subtraction are linear in the number of digits. Multiplication uses the schoolbook method below about 70 digits (2,100 bits) and **Karatsuba's** algorithm above: splitting each factor into halves, $xy$ is computed from three half-size products instead of four, so $T(n)=3T(n/2)+O(n)=O(n^{\log_23})=O(n^{1.585})$ (Chapter 108). There is no FFT-based multiplication in CPython, so products of million-digit numbers are slow compared with GMP. Conversion between `int` and decimal `str` used quadratic algorithms, and in 2022 the quadratic cost of `int(s)` on attacker-supplied strings was treated as a denial-of-service vulnerability (CVE-2020-10735); since then, conversions of more than 4,300 decimal digits raise `ValueError` unless the limit is raised with `sys.set_int_max_str_digits`. Interview problems that build huge integers (factorials, products of many numbers) should reduce modulo the requested prime as they go, both for speed and to stay away from this limit.

### Laboratory: checking the analysis against CPython

The laboratory simulates both probe sequences on random 64-bit hash values and compares the mean probe counts with the formulas; checks the full-period property of $5i+1$; times dictionary construction with colliding integer keys; reads list capacities from `sys.getsizeof` and compares them with the formula; counts the comparisons made by `sorted`; and estimates the exponent of big-integer multiplication.

```python
import math, random, sys, time

def t106_perturbed(h, mask):
    perturb, i = h, h & mask
    while True:
        yield i
        perturb >>= 5
        i = (5 * i + 1 + perturb) & mask

def t106_linear(h, mask):
    i = h & mask
    while True:
        yield i
        i = (i + 1) & mask

def t106_probes(hashes, k, sequence, rng, misses=4000):
    mask, table, hit_total = (1 << k) - 1, [None] * (1 << k), 0
    for h in hashes:                       # inserting a key costs what a later hit will cost
        for count, slot in enumerate(sequence(h, mask), 1):
            if table[slot] is None:
                table[slot], hit_total = h, hit_total + count
                break
    miss_total = 0
    for _ in range(misses):
        for count, slot in enumerate(sequence(rng.getrandbits(64), mask), 1):
            if table[slot] is None:
                miss_total += count
                break
    return hit_total / len(hashes), miss_total / misses

t106_rng = random.Random(106)
print('alpha | perturbed hit/miss | uniform bound | linear hit/miss | Knuth linear')
for t106_alpha in (0.5, 2 / 3, 0.9):
    t106_hashes = [t106_rng.getrandbits(64) for _ in range(int(t106_alpha * (1 << 14)))]
    p_hit, p_miss = t106_probes(t106_hashes, 14, t106_perturbed, t106_rng)
    l_hit, l_miss = t106_probes(t106_hashes, 14, t106_linear, t106_rng)
    u_hit, u_miss = math.log(1 / (1 - t106_alpha)) / t106_alpha, 1 / (1 - t106_alpha)
    k_hit, k_miss = (1 + 1 / (1 - t106_alpha)) / 2, (1 + 1 / (1 - t106_alpha) ** 2) / 2
    assert abs(p_hit - u_hit) < 0.1 * u_hit and abs(p_miss - u_miss) < 0.15 * u_miss
    assert abs(l_hit - k_hit) < 0.15 * k_hit
    print(f'{t106_alpha:.2f} | {p_hit:.2f} / {p_miss:.2f} | {u_hit:.2f} / {u_miss:.2f} | '
          f'{l_hit:.2f} / {l_miss:.2f} | {k_hit:.2f} / {k_miss:.2f}')

for t106_k in range(1, 17):                 # Hull-Dobell: 5i + 1 has full period modulo 2^k
    t106_i, t106_seen = 0, set()
    for _ in range(1 << t106_k):
        t106_seen.add(t106_i)
        t106_i = (5 * t106_i + 1) % (1 << t106_k)
    assert len(t106_seen) == 1 << t106_k

assert hash(2 ** 61 - 1) == 0 and hash(-1) == -2
def t106_build_seconds(keys):
    start = time.perf_counter()
    dict.fromkeys(keys)
    return time.perf_counter() - start
for t106_n in (1000, 2000, 4000):
    t106_bad = t106_build_seconds([i * (2 ** 61 - 1) for i in range(1, t106_n + 1)])
    t106_good = t106_build_seconds(list(range(t106_n)))
    print(f'n={t106_n}: colliding integer keys {t106_bad * 1e3:.1f} ms, distinct hashes {t106_good * 1e3:.2f} ms')

t106_list, t106_base, t106_changes = [], sys.getsizeof([]), []
for t106_i in range(2000):
    t106_before = sys.getsizeof(t106_list)
    t106_list.append(t106_i)
    if sys.getsizeof(t106_list) != t106_before:
        t106_capacity = (sys.getsizeof(t106_list) - t106_base) // 8
        t106_size = len(t106_list)
        if sys.version_info >= (3, 12):
            assert t106_capacity == (t106_size + (t106_size >> 3) + 6) & ~3
        t106_changes.append((t106_size, t106_capacity))
print('first list resizes (size, capacity):', t106_changes[:10])
print('growth factor at the last resize:', round(t106_changes[-1][1] / t106_changes[-2][1], 3))

class t106_Counted:
    __slots__ = ('value',)
    comparisons = 0
    def __init__(self, value):
        self.value = value
    def __lt__(self, other):
        t106_Counted.comparisons += 1
        return self.value < other.value

def t106_sort_comparisons(values):
    t106_Counted.comparisons = 0
    sorted(t106_Counted(v) for v in values)
    return t106_Counted.comparisons

t106_n = 1 << 14
t106_random = [t106_rng.random() for _ in range(t106_n)]
print('random:', t106_sort_comparisons(t106_random), 'log2(n!) =', round(math.lgamma(t106_n + 1) / math.log(2)))
print('sorted:', t106_sort_comparisons(sorted(t106_random)),
      'reversed:', t106_sort_comparisons(sorted(t106_random, reverse=True)))
for t106_runs in (2, 4, 16, 64):
    t106_values = [x for _ in range(t106_runs)
                   for x in sorted(t106_rng.random() for _ in range(t106_n // t106_runs))]
    print(f'{t106_runs} runs: {t106_sort_comparisons(t106_values)} comparisons, '
          f'n(log2 k + 1) = {t106_n * (math.log2(t106_runs) + 1):.0f}')

def t106_square_seconds(bits):
    x, best = (1 << bits) - 12345, float('inf')
    for _ in range(5):
        start = time.perf_counter()
        x * x
        best = min(best, time.perf_counter() - start)
    return best
t106_exponent = math.log2(t106_square_seconds(1 << 19) / t106_square_seconds(1 << 18))
print(f'big-integer multiplication: doubling the size multiplies the time by 2^{t106_exponent:.2f}')
print('int/str digit limit:', sys.get_int_max_str_digits() if hasattr(sys, 'get_int_max_str_digits') else 'none')
```

The perturbed sequence matches the uniform-hashing formulas closely: at $\alpha=2/3$ a hit costs about 1.64 probes and a miss about 2.95, against bounds of 1.65 and 3; at $\alpha=0.9$, about 2.5 and 10.4. Linear probing on the same hash values matches Knuth's formulas instead, about 5.3 probes per hit and 50 per miss at $\alpha=0.9$, so the perturbation is worth a factor of about five at high load. The colliding integer keys cost time that roughly quadruples each time $n$ doubles (about 2.6, 11 and 43 ms in the recorded run, against under 0.1 ms for distinct hashes), the quadratic behaviour predicted above. The capacities read from `sys.getsizeof` match the formula exactly (4, 8, 16, 24, 32, 40, 52, 64, 76, 92, ...), and the factor between consecutive capacities approaches $9/8$. `sorted` made 208,026 comparisons on 16,384 random values, 1.1% above $\log_2n!\approx205{,}747$; 16,383 comparisons ($n-1$) on sorted and on reversed input; and $n(\log_2k+1)$ comparisons to within 0.1% on $k$ equal sorted runs. Doubling the size of a big integer multiplied the squaring time by about $2^{1.58}$ in the recorded run (between $2^{1.58}$ and $2^{1.61}$ in preliminary runs), close to Karatsuba's $2^{\log_23}=2^{1.585}$; timings vary between runs, so only the exponent's neighbourhood is meaningful.

## Implementation templates

The following templates recur throughout Chapters 111–129. They are given here once, tested, and referred to later.

```python
from collections import deque, defaultdict
import heapq
from bisect import bisect_left

def bfs(start, neighbors):
    """Distances (in edges) from start; neighbors(u) yields adjacent nodes."""
    dist = {start: 0}
    queue = deque([start])
    while queue:
        u = queue.popleft()
        for v in neighbors(u):
            if v not in dist:              # mark when enqueued, so each node enters once
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist

def dfs_iterative(start, neighbors):
    """Nodes reachable from start, in a depth-first order, without recursion."""
    seen, order, stack = {start}, [], [start]
    while stack:
        u = stack.pop()
        order.append(u)
        for v in reversed(list(neighbors(u))):    # reversed so that the first neighbor is visited first
            if v not in seen:
                seen.add(v); stack.append(v)
    return order

def dijkstra(source, adj):
    """Shortest distances with non-negative weights; adj[u] = [(v, w), ...]."""
    dist = {source: 0}
    heap = [(0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, float('inf')):
            continue                       # stale entry (lazy deletion)
        for v, w in adj.get(u, []):
            nd = d + w
            if nd < dist.get(v, float('inf')):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist

class DSU:
    """Union-find with path compression and union by size."""
    def __init__(self, n):
        self.parent, self.size = list(range(n)), [1] * n
    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:      # path compression
            self.parent[x], x = root, self.parent[x]
        return root
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra; self.size[ra] += self.size[rb]
        return True

def lower_bound(a, x):
    """First index i with a[i] >= x (len(a) if none), by the half-open interval invariant."""
    lo, hi = 0, len(a)                     # answer in [lo, hi]
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo

def next_greater(nums):
    """For each index, the next element to the right that is strictly greater (or -1)."""
    result, stack = [-1] * len(nums), []   # stack holds indices with decreasing values
    for i, x in enumerate(nums):
        while stack and nums[stack[-1]] < x:
            result[stack.pop()] = x
        stack.append(i)
    return result

class Trie:
    def __init__(self):
        self.root = {}
    def insert(self, word):
        node = self.root
        for ch in word:
            node = node.setdefault(ch, {})
        node['$'] = True
    def starts_with(self, prefix):
        node = self.root
        for ch in prefix:
            if ch not in node:
                return False
            node = node[ch]
        return True

graph = {1: [2, 3], 2: [4], 3: [4], 4: []}
assert bfs(1, graph.__getitem__) == {1: 0, 2: 1, 3: 1, 4: 2}
assert dfs_iterative(1, graph.__getitem__) == [1, 2, 4, 3]
assert dijkstra('a', {'a': [('b', 4), ('c', 1)], 'c': [('b', 2)], 'b': []}) == {'a': 0, 'b': 3, 'c': 1}
d = DSU(5); d.union(0, 1); d.union(3, 4); d.union(1, 4)
assert d.find(0) == d.find(3) and d.find(2) != d.find(0)
assert [lower_bound([1, 2, 2, 4], x) for x in [0, 2, 3, 5]] == [0, 1, 3, 4]
assert all(lower_bound(a, x) == bisect_left(a, x) for a in [[1, 3, 3, 5], []] for x in range(-1, 7))
assert next_greater([2, 1, 3, 2, 5]) == [3, 3, 5, 5, -1]
t = Trie(); t.insert("tree"); assert t.starts_with("tr") and not t.starts_with("to")
print("templates pass their tests")
```

## Implementation laboratory

The laboratory measures the hidden costs discussed above, so that the claims in this chapter rest on numbers rather than folklore: the number of element copies under geometric and arithmetic growth of a dynamic array, the timing of `pop(0)` against `deque.popleft`, string concatenation against `join`, and membership tests in a list against a set; it also implements a small open-addressing hash table that follows the lookup procedure described above.

```python
import time, sys
from collections import deque

# 1. Dynamic-array growth: count element copies for n appends.
def copies(n, grow):
    cap, size, copied = 1, 0, 0
    for _ in range(n):
        if size == cap:
            copied += size
            cap = grow(cap)
        size += 1
    return copied

for n in [10_000, 100_000]:
    geo = copies(n, lambda c: 2 * c)
    arith = copies(n, lambda c: c + 100)
    print(f"n={n:>7}: doubling copies {geo:>10,} ({geo/n:.2f} per append); +100 growth copies {arith:>12,} ({arith/n:.0f} per append)")

# CPython over-allocates lists: sizes jump only occasionally as elements are appended.
sizes, xs = [], []
for i in range(20):
    sizes.append(sys.getsizeof(xs)); xs.append(i)
print("getsizeof of a list while appending 20 items:", sorted(set(sizes)))

# 2. Timing hidden costs.
def timed(f):
    t0 = time.perf_counter(); f(); return time.perf_counter() - t0

n = 50_000
def pop_front_list():
    q = list(range(n))
    while q: q.pop(0)
def pop_front_deque():
    q = deque(range(n))
    while q: q.popleft()
def concat():
    s = ""
    for i in range(n): s = s + "x"           # explicit new string each time
def concat_shared():
    s, keep = "", []
    for i in range(n):
        keep.append(s)                        # a second reference disables CPython's in-place trick
        s = s + "x"
def join():
    "".join("x" for _ in range(n))
lst, st = list(range(n)), set(range(n))
def member_list():
    for i in range(0, n, 50): (n - i) in lst
def member_set():
    for i in range(0, n, 50): (n - i) in st

for name, f in [("list.pop(0)", pop_front_list), ("deque.popleft()", pop_front_deque),
                ("s = s + 'x'", concat), ("same, s still referenced", concat_shared), ("''.join", join),
                ("1,000 lookups in list", member_list), ("1,000 lookups in set", member_set)]:
    print(f"{name:24s} {timed(f)*1e3:9.2f} ms")

# 3. A minimal open-addressing hash table following the lookup procedure in the text.
class OpenAddressingMap:
    EMPTY = object()
    def __init__(self, capacity=8):
        self.slots = [self.EMPTY] * capacity     # each slot: EMPTY or (hash, key, value)
        self.count = 0
        self.probes = 0
    def _find_slot(self, key, h):
        i = h % len(self.slots)
        while True:
            self.probes += 1
            entry = self.slots[i]
            if entry is self.EMPTY or (entry[0] == h and (entry[1] is key or entry[1] == key)):
                return i                         # empty slot, or the key itself (hash AND equality match)
            i = (i + 1) % len(self.slots)        # collision: linear probing
    def __setitem__(self, key, value):
        if (self.count + 1) * 3 > len(self.slots) * 2:   # keep load factor below 2/3
            old = [e for e in self.slots if e is not self.EMPTY]
            self.slots = [self.EMPTY] * (2 * len(self.slots)); self.count = 0
            for h, k, v in old:
                self.slots[self._find_slot(k, h)] = (h, k, v); self.count += 1
        h = hash(key); i = self._find_slot(key, h)
        if self.slots[i] is self.EMPTY:
            self.count += 1
        self.slots[i] = (h, key, value)
    def __getitem__(self, key):
        h = hash(key); entry = self.slots[self._find_slot(key, h)]
        if entry is self.EMPTY:
            raise KeyError(key)
        return entry[2]

same_nan = float("nan")
identity_map = OpenAddressingMap()
identity_map[same_nan] = "first"
assert identity_map[same_nan] == "first"
identity_map[same_nan] = "updated"
assert identity_map.count == 1
other_nan = float("nan")
identity_map[other_nan] = "distinct"
assert identity_map.count == 2 and identity_map[other_nan] == "distinct"
identity_map[1] = "integer"
identity_map[True] = "equal bool"
assert identity_map.count == 3 and identity_map[1] == "equal bool"

class BadHash:
    """Every key hashes to the same value: the table degrades to a linear scan."""
    def __init__(self, v): self.v = v
    def __hash__(self): return 42
    def __eq__(self, other): return isinstance(other, BadHash) and self.v == other.v

for label, make in [("good hashes (ints)", lambda i: i), ("constant hash", BadHash)]:
    m = OpenAddressingMap()
    for i in range(2000):
        m[make(i)] = i
    m.probes = 0
    assert all(m[make(i)] == i for i in range(2000))
    print(f"{label:20s}: {m.probes/2000:8.1f} probes per successful lookup")
```

In the recorded run, doubling copied 1.64 elements per append at $n=10{,}000$ and 1.31 at $n=100{,}000$, below the bound $g/(g-1)=2$ of the geometric-series argument, while growing by a fixed 100 slots copied 50 elements per append at $n=10{,}000$ and 500 at $n=100{,}000$: the arithmetic policy is quadratic overall. `sys.getsizeof` shows the list's allocated size jumping only at a few lengths (56, 88, 120, 184 and 248 bytes over 20 appends), the visible trace of over-allocation. The timings on the build machine (printed by the run; they vary by machine) show `list.pop(0)` on 50,000 elements more than 100 times slower than `deque.popleft()` (120–150 ms against about 1.4 ms in the runs made for this book, and the gap grows linearly with $n$), and 1,000 membership tests in a 50,000-element list about a thousand times slower than in a set. String concatenation is instructive: plain `s = s + 'x'` ran almost as fast as `join` (1.2 ms against 1.0 ms), because CPython resizes the string in place when no other reference to it exists; as soon as another reference is kept, each concatenation copies the whole string and the loop becomes quadratic: about 300 ms in the separate timing, some 300 times slower. Code that relies on the optimization is therefore fragile, which is why `join` is the recommended idiom. The hash table with integer keys needs about one probe per lookup; with a constant hash, every lookup scans the cluster of colliding keys, about a thousand probes on average for 2,000 keys, which is the $O(n)$ worst case that a bad hash function causes. The equality check in `_find_slot` is what makes the constant-hash table still correct, only slow.

## Interview questions with model answers

**"Is Python pass-by-value or pass-by-reference?"** Neither, in the usual sense: arguments are object references bound to new local names. Mutating the object is visible to the caller; rebinding the parameter is not.

**"Why can't a list be a dictionary key?"** Lists are mutable; if a list changed after insertion, its hash would change and the entry could no longer be found. Use a tuple.

**"What is the complexity of `x in my_list` and `x in my_set`?"** $O(n)$ and $O(1)$ expected (worst case $O(n)$ with many collisions), plus the cost of hashing and comparing `x`.

**"Why is `list.append` $O(1)$ if resizing copies the list?"** Capacity grows geometrically, so the total copying over $n$ appends is $O(n)$; each append costs $O(1)$ amortized.

**"What is wrong with `grid = [[0] * m] * n`?"** All rows are the same list; writing to one row writes to all. Use a comprehension.

**"How do you implement a max-heap in Python?"** Push negated priorities into `heapq`, or wrap items in a class with reversed comparison; add a counter to break ties between non-comparable payloads.

**"How deep can recursion go in Python?"** About 1,000 frames by default; raise the limit with care or convert to an explicit stack for deep recursion such as DFS on long paths.

## Hard interview questions with worked answers

**Q1. "Your memoized recursive solution works for small inputs but is very slow for $n=5{,}000$, although it has $O(n^2)$ states. Why might that be?"** Possible causes beyond the state count: the memo key includes a large object (a tuple of the remaining list), so each lookup hashes $O(n)$ data and the total cost becomes $O(n^3)$; the recursion passes slices, copying $O(n)$ per call; the cache is a mutable default argument shared across test cases and grows unboundedly; or recursion depth forces a raised limit and function-call overhead dominates. Fix by keying on indices, passing indices instead of slices, and converting to bottom-up iteration if needed.

**Q2. "Two `Node` objects with equal values are put in a set, and the set has size 2. A colleague 'fixes' this by defining `__eq__` to compare values. What happens next?"** Defining `__eq__` without `__hash__` makes the class unhashable, so adding nodes to a set now raises `TypeError`. If they also define `__hash__` from the value, nodes with equal values become one set element, which breaks algorithms that need node identity (cycle detection, graph traversal where different nodes share labels), and if the value is ever mutated while the node is in the set, lookups fail. For graph nodes, identity semantics are usually correct; compare values explicitly where needed.

**Q3. "Explain why `-7 // 2` is `-4` in Python and what that means for a binary-search midpoint with negative bounds."** Python's floor division rounds towards negative infinity so that `a == (a // b) * b + a % b` with `a % b` having the sign of `b`. For a midpoint `(lo + hi) // 2` with `lo = -3, hi = -2`, the result is `-3`, i.e. `lo`, which is the same rounding-down behaviour as with non-negative bounds; binary-search loops written for the "round down" convention therefore remain correct for negative ranges in Python (Chapter 113 discusses termination), whereas in C, truncation towards zero would give `-2`, i.e. `hi`, and can cause infinite loops in code that assumes rounding down.

## Exercises

**Exercise 106.1.** Predict the output, then explain it: `a = [[]] * 3; a[0].append(1); print(a)`; and `b = [[] for _ in range(3)]; b[0].append(1); print(b)`.

*Solution.* `[[1], [1], [1]]`, because the three slots of `a` refer to one list; `[[1], [], []]`, because the comprehension creates three lists.

**Exercise 106.2.** A function counts word frequencies by building `freq = {}` and doing `freq[w] = freq.get(w, 0) + 1`. Rewrite it with `Counter` and state the complexity for $n$ words of average length $L$.

*Solution.* `Counter(words)`. Each insertion hashes a word in $O(L)$ and compares it on hash match in $O(L)$, so the total is $O(nL)$ expected time and $O(uL)$ space for $u$ distinct words.

**Exercise 106.3.** Write `ceil_div(a, b)` for integers with $b>0$ (any sign of $a$) without floating point, and test it.

*Solution.*

```python
def ceil_div(a, b):
    return -(-a // b)

import math
assert all(ceil_div(a, b) == math.ceil(a / b) for a in range(-20, 21) for b in range(1, 7))
```

Floor division of the negation rounds towards negative infinity, so negating it rounds the original towards positive infinity. (`math.ceil(a / b)` is fine for small values but loses precision for integers beyond $2^{53}$.)

**Exercise 106.4.** Explain why `for x in lst: if x % 2 == 0: lst.remove(x)` fails on `[2, 4, 5]`, and write a correct version.

*Solution.* After removing 2 at index 0, the list becomes `[4, 5]` and the iterator moves to index 1, skipping 4; the result is `[4, 5]`. Correct: `lst[:] = [x for x in lst if x % 2]` (which also updates the caller's list in place), giving `[5]`.

**Exercise 106.5.** Sort a list of (name, score) pairs by score descending, breaking ties by name ascending, in one call.

*Solution.* `pairs.sort(key=lambda p: (-p[1], p[0]))`.

**Exercise 106.6.** Explain the bug in `def add(item, bucket=[]): bucket.append(item); return bucket`, and fix it.

*Solution.* Default values are evaluated once, when the function is defined, so every call without `bucket` shares the same list, which keeps growing. Use `None` as the default and create a new list inside the function.

```python
def add_buggy(item, bucket=[]):
    bucket.append(item); return bucket
def add_fixed(item, bucket=None):
    if bucket is None: bucket = []
    bucket.append(item); return bucket
assert add_buggy(1) == [1] and add_buggy(2) == [1, 2]          # shared default
assert add_fixed(1) == [1] and add_fixed(2) == [2]
```

**Exercise 106.7.** A function iterates over a generator twice and the second loop does nothing. Explain, and give two fixes.

*Solution.* A generator is an iterator: it produces each value once and is exhausted afterwards. Fixes: materialize it once (`values = list(gen)`) if it fits in memory, or recreate the generator for each pass (call the generator function again), or compute everything in one pass.

```python
def squares(n):
    for i in range(n): yield i * i
g = squares(4)
assert sum(g) == 14 and sum(g) == 0                              # exhausted after the first pass
vals = list(squares(4)); assert sum(vals) == 14 and max(vals) == 9
```

**Exercise 106.8.** Convert a recursive DFS on a path graph of $10^5$ nodes into an iterative one and explain the failure of the recursive version.

*Solution.* CPython's default recursion limit is about 1000 frames, and raising it risks overflowing the C stack; a path of $10^5$ nodes needs $10^5$ nested calls. An explicit stack of (node, iterator over neighbours) reproduces the recursive order without recursion (Chapter 116).

```python
import sys
def dfs_iterative(adj, s):
    order, seen, stack = [], {s}, [(s, iter(adj[s]))]; order.append(s)
    while stack:
        u, it = stack[-1]; v = next(it, None)
        if v is None: stack.pop()
        elif v not in seen: seen.add(v); order.append(v); stack.append((v, iter(adj[v])))
    return order
n = 100000; adj = {i: [i + 1] if i + 1 < n else [] for i in range(n)}
assert dfs_iterative(adj, 0)[-1] == n - 1 and sys.getrecursionlimit() < n
```

**Exercise 106.9.** State the results of `-7 // 2`, `-7 % 2`, `int(-7 / 2)` and `divmod(-7, 2)` in Python, and the identity that relates `//` and `%`.

*Solution.* `-7 // 2 == -4` (floor division rounds towards negative infinity), `-7 % 2 == 1` (the remainder has the sign of the divisor), `int(-7 / 2) == -3` (truncation towards zero, as in C), and `divmod(-7, 2) == (-4, 1)`. The identity is $a=(a\mathbin{//}b)\cdot b+(a\bmod b)$ for every $b\ne0$. Translating C or Java code that relies on truncating division requires care with negative operands.

```python
assert (-7 // 2, -7 % 2, int(-7 / 2), divmod(-7, 2)) == (-4, 1, -3, (-4, 1))
assert all(a == (a // b) * b + a % b for a in range(-20, 21) for b in range(-5, 6) if b)
```

**Exercise 106.10.** Sort version strings such as `"1.10.2"` and `"1.9"` correctly, and explain why string comparison fails.

*Solution.* String comparison is lexicographic by character, so `"1.10" < "1.9"` because `'1' < '9'` at the third character. Split on dots and compare tuples of integers; tuples compare lexicographically element by element, and a shorter tuple that is a prefix of a longer one compares smaller, which matches the usual convention (`1.2 < 1.2.1`).

```python
versions = ["1.10.2", "1.9", "1.2.1", "1.2", "0.99"]
assert sorted(versions, key=lambda v: tuple(map(int, v.split(".")))) == ["0.99", "1.2", "1.2.1", "1.9", "1.10.2"]
assert sorted(versions)[-1] == "1.9"                              # the string order is wrong
```


## Reader notes and software contracts

### Names, objects, identity, and ownership

Executing `a = [1, 2]` creates a list object and binds the name `a` to it. Executing `b = a` adds another binding to the same object. The assignment does not call a copying operation. `b.append(3)` mutates the object, so evaluating either name gives `[1, 2, 3]`. By contrast, `b = [9]` changes only the binding of `b`. The list to which `a` refers still exists and still contains three elements. A function parameter is another local binding: calling `f(a)` initializes its parameter with a reference to the object obtained by evaluating `a`. Mutation through that parameter is visible to other holders of the object; rebinding the parameter is local.

> **Reader highlight: object references.** The notes on DSA pages 8–9 distinguish changing an object from changing the name that refers to it. Draw boxes for objects and arrows for names. An assignment moves an arrow; `append` changes the contents of the box. This model also explains every linked-list pointer update below.

`is` tests object identity. `==` invokes value-comparison behavior, usually through `__eq__`. Two nodes with equal values need not be the same node. Linked-list intersection and cycle detection ask about identity. A value-based node dataclass can silently introduce the wrong equality rule, make nodes unhashable, or recurse indefinitely when comparing cycles. For an identity-based node, use `@dataclass(eq=False)` or an ordinary class. Do not use the identity of temporary integers or strings as a value comparison; interpreter reuse is not the program's contract.

A shallow copy creates a new outer container and retains references to its elements. Given `grid = [[0] * 3 for _ in range(2)]`, `other = grid.copy()` satisfies `other is not grid` but `other[0] is grid[0]`. Mutating `other[0][0]` affects both outer lists. `copy.deepcopy` recursively copies supported objects and uses a memo to preserve shared relationships and terminate on cycles. It is not a universal clone operation for external resources such as open files, locks, and service connections.

The handwritten note on page 8 expands `[[0] * 3] * 2` into `inner = [0, 0, 0]; bad = [inner, inner]`. This is exactly the failure: multiplication repeats references. Two visually identical rows need not be two independent objects. Construct each row independently for a dynamic-programming table. Default arguments are another lifetime trap: `def f(xs=[])` creates its default list once at function definition. Prefer a `None` default and allocate inside the call; a deliberately shared cache needs an explicit documented lifetime.

### Hashing, iteration, and real operation costs

A dictionary uses a key's hash to narrow the search and equality to resolve candidate matches. Equality implies equal hashes; equal hashes do not imply equality. Hash-relevant state must remain stable while an object is a key. Making `__hash__` return a field does not make mutation safe. A tuple is hashable only if its elements are hashable. A frozen dataclass is not deeply immutable when a field refers to a mutable object. Design a canonical immutable key, often a tuple of immutable values, and include every component that affects the answer when memoizing.

The familiar expected constant cost of a table lookup counts table operations under a hashing assumption. Creating a tuple of length $k$, hashing a fresh string of length $k$, or resolving collisions by comparing long objects introduces additional work. Some implementations cache string hashes, but a proof should not assume every newly constructed equal string has already been hashed. Adversarial collisions can make a sequence of $n$ insertions quadratic. A deterministic balanced search tree trades expected constant lookup for logarithmic comparisons; comparison cost still matters.

An iterable can produce an iterator. An iterator has a current state and advances on `next`. A generator function returns a generator iterator whose frame suspends at `yield`. After one complete traversal, a second traversal of the same iterator normally produces nothing. This changes the correctness of two-pass algorithms: either require a repeatable sequence, reconstruct the iterator, buffer it, or derive a one-pass method. A generator reduces materialization only if downstream code does not immediately collect all outputs. Laziness can postpone exceptions and keep files or other resources alive.

For a Python list, indexing accesses one stored reference; slicing copies references into another list. Slicing $k$ elements costs $O(k)$ time and storage. A recursive binary search that slices at each call allocates a total of $n+n/2+n/4+\cdots=O(n)$ elements, despite only logarithmically many comparisons. Pass index bounds to retain logarithmic work. Removing index zero shifts the remaining references; doing this $n$ times costs $\Theta(n^2)$. A deque supports endpoint removal without that shift. A sorted list plus `bisect` still has linear insertion cost after the logarithmic search.

Strings are immutable; construct a large output with pieces and `join` when incremental concatenation could copy increasingly long prefixes. Report total output length as a parameter. Arbitrary-precision integers avoid fixed-width overflow but do not make multiplication, hashing, or comparison of enormous integers constant time. Python division uses floor: `-7 // 3 == -3`, and `-7 % 3 == 2`, satisfying $`a=(a//b)b+(a\%b)`$. With positive integer $b$, integer ceiling division is `-(-a // b)`, including negative $a$.

#### Amortized bounds and peak live memory

Amortized analysis bounds an entire operation sequence without assuming random inputs. When an idealized dynamic array doubles capacity, copies occur at sizes $1,2,4,\ldots$, whose sum before reaching $n$ elements is less than $2n$. Adding the $n$ ordinary writes yields linear total work. One append can still take linear time. Actual Python allocation policies need not double; geometric growth by a fixed factor greater than one gives the same asymptotic argument.

Two forward-moving pointers each advance at most $n$ times, even when one appears inside a nested loop. A monotonic stack pushes and pops each index at most once. These proofs count actions across the whole run, not the textual nesting of loops. If a pointer resets inside the outer loop, the proof no longer applies. Similarly, recursive depth determines the maximum simultaneously live call frames. Balanced divide-and-conquer can use logarithmic stack space; a chain-shaped tree needs linear depth. Returning all $2^n$ subsets costs at least their total representation size even if a traversal uses only linear working storage.

### OOP, composition, and design patterns as contracts

An interface is useful when it states substitutable behavior. A model scorer might accept a batch with a declared schema and return one finite score per item in the same order. A subclass that unexpectedly sorts the batch, changes units, or returns fewer results violates that contract even if its Python method signature matches. Inheritance is suitable when the derived object can satisfy the base contract; composition is suitable when behavior is assembled from replaceable dependencies. A `Protocol` expresses structural typing to a type checker; it does not validate arbitrary runtime data.

A Strategy passes an interchangeable policy, such as a retry decision or ranking formula. A Factory centralizes construction when configuration determines the concrete implementation. An Adapter translates an external API into the internal contract. A Decorator adds behavior around an operation, such as timing or caching, while preserving its results and failure semantics. An Observer distributes events but needs a policy for subscriber failure and backpressure. A Command represents an operation as data, enabling an audit log or queue; replaying it still requires idempotency. A context manager places acquisition and cleanup around a block, including exceptional exits. These patterns name a responsibility; adding classes without changing responsibilities does not improve a design.

For a small ranking service, inject a scorer and a clock rather than subclassing the entire service for every test. A cache key must contain the model version, feature version, tenant and any eligibility context that changes the score. A timing decorator must use `finally` to record failed calls as well as successes. A cache decorator must decide whether to cache errors, whether values are mutable, and whether concurrent misses cause duplicate work. Chapter 66 develops the concurrency contract; an in-process dictionary alone does not provide it.

`__repr__` should help debugging without leaking secrets or traversing an unbounded cyclic graph. `__iter__` should establish whether each call creates a fresh traversal. `__enter__` and `__exit__` must define ownership and exception handling: returning a true value from `__exit__` suppresses the exception. Dataclass-generated equality, ordering and hashing are choices, not harmless boilerplate. A heap containing `(priority, payload)` can try to compare two incomparable payloads when priorities tie; `(priority, monotonic_counter, payload)` supplies a deterministic tie-breaker.

### Reader-note laboratory: arrays and pointer proofs

The annotations on pages 50–60 work through two-pointer scans, windows, prefix counts, Kadane's recurrence, and prefix/suffix products. Their shared question is: what information remains useful after this step? For a sorted two-sum scan with $a_l+a_r< t$, every pair using $a_l$ and an index at most $r$ is too small, so discard $l$. In Three Sum, repeated anchors generate repeated value triples; skip an anchor equal to its predecessor after the first anchor. After a match, skip repeated left and right values. Do not remove distinct indices required to form a triple containing repeated values.

For the longest substring with distinct characters, after processing `abba`, a last-seen implementation must not move `left` backwards when it encounters the final `a`. Set `left = max(left, last[c] + 1)`. A set-based implementation repeatedly removes the leftmost character until the new character is absent. These are two representations of the same invariant. Each character is inserted and removed at most once. Negative numbers invalidate the usual sum-based window monotonicity, so switch to prefix reasoning rather than applying a template mechanically.

> **Reader highlight: the empty prefix.** Define $P_0=0$ and $P_j=\sum_{i< j}a_i$. A range $[l,r)$ has sum $P_r-P_l$. For target $k$, query the count of $P_r-k$ among earlier prefixes before adding $P_r$. Initializing the count of zero to one represents the empty prefix. For $k=0$, inserting first would count an empty subarray at every step.

The handwritten example $[1,2,3,4,2,1]$, target 6, produces running prefixes $1,3,6,10,12,13$. Before each insertion, the queried earlier counts are $0,0,1,0,1,0$: the two ranges are $[1,2,3]$ and $[4,2]$. A difference array reverses this idea: adding $v$ on inclusive $[l,r]$ changes only `diff[l] += v` and `diff[r+1] -= v`; a prefix sum reconstructs the values. An extra sentinel cell makes an update through the last index uniform.

Kadane's state is the best nonempty subarray ending exactly here. At a new value $x$, either start with $x$ or extend the prior state, giving `current = max(x, current+x)`. The answer is the best state over endpoints. Initializing everything to zero silently changes the problem to allow an empty answer and fails on all-negative input. Prefix/suffix multiplication similarly preserves just what is needed: first store each strict-left product, then multiply by a running strict-right product. For `[1,2,3,4]`, the first pass is `[1,1,2,6]`; the second gives `[24,12,8,6]`. No division is needed, so zeros are valid.

#### Links are references, and update order is the proof

The notes on pages 69–72 explain that `node.next = new_node` changes the `next` attribute of the existing object. It does not move `node`. To insert after a known node, first save its successor in `new_node.next`, then set `node.next = new_node`. Reversing a list maintains two regions: `previous` heads the reversed prefix and `current` heads the untouched suffix. Save `following = current.next` before replacing `current.next`; otherwise the suffix may become unreachable. Then advance `previous = current` and `current = following`. Every step transfers exactly one object from the suffix to the prefix.

A dummy node gives the first real node a predecessor. In deletion, advance `previous` only when retaining `current`. If deleting it, redirect `previous.next` to its successor and keep `previous` fixed. Return `dummy.next`, because the first real node may have changed. Recursive reversal first obtains the reversed tail, then executes `head.next.next = head` and `head.next = None`. The final assignment cuts the old edge that would otherwise create a two-node cycle. It uses linear call-stack space, unlike iterative reversal.

The fast/slow notes on pages 73–75 use identity. Once both pointers are inside a cycle of length $C$, their relative displacement changes by one modulo $C$ per iteration, so they meet within $C$ more steps. If the tail length is $a$ and the slow pointer has taken $t$ steps at the first meeting, equality implies $t\equiv0\pmod C$. The meeting point is $(t-a)\bmod C$ edges from the entry. A pointer reset to the head takes $a$ steps to the entry; the pointer left at the meeting point, also moving one edge per step, reaches position $(t-a+a)\bmod C=0$ at the same time. Before that, the head pointer is still outside the cycle. This proves that their next meeting is the entry, including $a=0$. Counts refer to traversed edges, not the number of node labels in a drawing.

To remove the node in position $n$ from the end, begin two pointers at a dummy and advance `fast` by $n+1$ edges, rejecting an out-of-range $n$. Advance both until `fast` is `None`; `slow` is then immediately before the node to remove. In merging sorted lists, a dummy and a moving tail splice the smaller head repeatedly; append the remaining suffix once. Only the dummy is newly allocated. A top-down linked-list mergesort splits by cutting the midpoint edge before recursing; its iterative merge reuses nodes, while recursion consumes $O(\log n)$ frames.

For sublist reversal, preserve the predecessor `before` and the original sublist head `current`. Repeatedly remove `current.next` and insert it immediately after `before`; `current` remains the tail of the growing reversed section. For reversal in groups of $k$, first find a complete group and save its successor, initialize `previous` to that successor, reverse exactly the group, and reconnect both boundaries. A final incomplete group stays unchanged under this contract. For palindrome checking, the second half may be reversed for comparison; restore it before returning if the interface promises input preservation, including on an early mismatch.

Intersection has a different synchronization proof. Let disjoint prefix lengths be $a,b$ and shared suffix length be $c$. Switching each pointer to the other head after reaching `None` aligns their distances after traversing the two prefixes: the paths have lengths $a+c+b$ and $b+c+a$ to the shared entry. Equal values in separate objects do not count. The usual method assumes acyclic inputs. For cycles, first classify their entries and whether the cycles coincide; the acyclic termination proof does not apply.

The final annotations connect a doubly linked list to LRU: a hash map locates the node, and the list records recency. Removing a known interior node changes both neighbor links. Capacity zero, updating an existing key, and retrieving a missing key need explicit behavior. A bracket stack records unmatched openings; on a closing bracket, reject if empty or if the popped opening is the wrong type, and accept at the end only if the stack is empty. The handwritten trace for `([])` is `(`, then `([`, then `(`, then empty. These are invariants worth explaining before writing code.

### Executable checks

The following code checks object identity, iterator exhaustion, the hash contract, and the pointer claims against exact constructions. It also verifies cycle entries for every small tail/cycle length and requires the palindrome routine to restore every edge. These tests target behavior that the handwritten notes question; they do not depend on memory addresses or interpreter interning.

```python
from dataclasses import dataclass
from copy import deepcopy

inner = [0, 0, 0]
bad = [inner] * 2
bad[0][0] = 7
assert bad[1][0] == 7 and bad[0] is bad[1]
grid = [[0] * 3 for _ in range(2)]
shallow, deep = grid.copy(), deepcopy(grid)
shallow[0][0] = 5
assert grid[0][0] == 5 and deep[0][0] == 0
it = (x * x for x in range(3))
assert list(it) == [0, 1, 4] and list(it) == []
assert -7 == (-7 // 3) * 3 + (-7 % 3)

@dataclass(eq=False)
class Link:
    value: int
    next: object = None

def reverse_links(head):
    previous = None
    while head is not None:
        following = head.next
        head.next = previous
        previous, head = head, following
    return previous

def cycle_entry(head):
    slow = fast = head
    while fast is not None and fast.next is not None:
        slow, fast = slow.next, fast.next.next
        if slow is fast:
            p = head
            while p is not slow:
                p, slow = p.next, slow.next
            return p
    return None

def palindrome_restoring(head):
    if head is None or head.next is None:
        return True
    first_end = fast = head
    while fast.next is not None and fast.next.next is not None:
        first_end, fast = first_end.next, fast.next.next
    second = reverse_links(first_end.next)
    first_end.next = second
    a, b, ok = head, second, True
    try:
        while b is not None:
            if a.value != b.value:
                ok = False
                break
            a, b = a.next, b.next
        return ok
    finally:
        first_end.next = reverse_links(second)

for tail in range(8):
    for cycle in range(1, 9):
        nodes = [Link(i) for i in range(tail + cycle)]
        for a, b in zip(nodes, nodes[1:]):
            a.next = b
        nodes[-1].next = nodes[tail]
        assert cycle_entry(nodes[0]) is nodes[tail]
assert cycle_entry(None) is None

import itertools
for length in range(8):
    for values in itertools.product(range(2), repeat=length):
        nodes = [Link(v) for v in values]
        for a, b in zip(nodes, nodes[1:]):
            a.next = b
        before = [x.next for x in nodes]
        got = palindrome_restoring(nodes[0] if nodes else None)
        assert got == (values == values[::-1])
        assert all(x.next is y for x, y in zip(nodes, before))
print('Object-model checks, 64 cycle shapes, 255 restored palindrome cases: pass')
```

### Exercises with solutions

**Exercise 106.R1 (alias graph).** Predict the result of `a = [[]] * 3; b = a[:]; b[1].append(2); b[0] = [9]`. **Solution.** `a` contains three references to the original inner list, now `[2]`. `b` contains `[9]` followed by two references to `[2]`. The outer copy isolated replacement of an outer slot, not mutation of the shared inner object. A three-row independent grid needs three allocations.

**Exercise 106.R2 (iterator contract).** A function computes `sum(xs)` and then `max(xs)`. Why can a list work while a generator fails? **Solution.** `sum` exhausts the generator; `max` then sees an empty iterator. Either materialize once, require repeatable input, or compute sum and maximum together while defining the empty case. The last choice preserves constant working storage.

**Exercise 106.R3 (memoization key).** A shortest-path function caches by destination but takes a graph version and forbidden-vertex set. Repair its contract. **Solution.** Include source, destination, graph version and a canonical immutable representation of forbidden vertices, plus any cost policy that changes transitions. Otherwise identical cache keys represent different mathematical subproblems. Account for constructing and hashing the key.

**Exercise 106.R4 (substitution).** A remote scorer retries a timed-out call three times. Is it a valid replacement for a local scorer? **Solution.** Only if the interface permits its total deadline and repeated effects. A pure score may be retried within the remaining budget; a call that bills, writes, or samples needs separate semantics. Specify cancellation, determinism, output order and error behavior rather than relying on the method name.

**Exercise 106.R5 (prefix ordering).** Count zero-sum ranges in `[0,0]` and explain query-before-insert. **Solution.** Earlier zero-prefix counts are one and two, so the answer is three. Inserting first produces two and three, giving five by including two empty ranges. Omitting the initial empty prefix gives only one and loses ranges beginning at zero.

**Exercise 106.R6 (Floyd follow-up).** The tail length is 3 and cycle length is 4. Where is the first meeting when both start at the head and move before comparing? **Solution.** At step 4, since the slow pointer has entered the cycle and 4 is the first multiple of 4 at least 3. The meeting lies one edge after the entry. Resetting one pointer and advancing both three edges reaches the entry. A self-loop and a zero-length tail obey the same proof.

**Exercise 106.R7 (restore on failure).** Why is restoration after a palindrome comparison insufficient if the function returns immediately on mismatch? **Solution.** That branch skips cleanup and leaks the mutated structure to its caller. Store the answer and restore before returning, or use `finally` as in the laboratory. Test every original successor by identity, not merely the final sequence of values.

**Exercise 106.R8 (complexity).** A recursive search passes `a[:mid]` or `a[mid+1:]` to its next call. Derive time and peak extra storage. **Solution.** Slices cost $n/2+n/4+\cdots=\Theta(n)$ in the worst case; the comparisons contribute only $O(\log n)$. Retained parent frames can keep those slices alive simultaneously, so peak extra storage is $O(n)$, plus logarithmic frame count. An index-based version avoids the slice cost.

**Exercise 106.R9 (stable sorting).** Sort records by ascending department and descending score while preserving original order on complete ties. **Solution.** Use a stable sort with key `(department, -score)` when scores support negation. Alternatively stable-sort descending by score and then stable-sort ascending by department. Reversing a fully sorted list reverses the order of ties and can violate the contract.

**Exercise 106.R10 (review under change).** A candidate proposes a process-wide singleton cache for tenant models. Give three correctness questions before choosing a design pattern. **Solution.** Determine whether tenant and model versions are in the key; who owns eviction and memory bounds; and how a failed or concurrent load is published. Also ask about mutable values, process boundaries and invalidation. A Singleton controls construction, not freshness or concurrency correctness.

## Systems coding in C++: lifetime is part of correctness

Python interview code can hide storage and lifetime decisions that become explicit in C++ systems work. A C++ implementation must specify ownership, aliasing, invalidation, exception behavior and synchronization alongside its algorithm. Passing a mathematical reference test does not detect every dangling reference or data race. This section supplies a complete bounded queue and explains the proof obligations that accompany its interface.

### Objects, references and containers

An owning value controls an object's lifetime; a reference, raw pointer or view usually does not. A `std::span` can be an efficient view of contiguous elements but becomes invalid when its underlying storage is destroyed or invalidated. Returning a view into a local vector is therefore wrong even if a small test happens to read the old memory successfully. `std::unique_ptr` expresses unique ownership and transfers it by move; `std::shared_ptr` expresses shared ownership but does not make the pointed-to object internally thread-safe.

A vector reallocation invalidates pointers, references and iterators to its old elements. Reserving capacity can prevent some reallocations, but it does not repair erasing the referenced element or outliving the vector. A list's stable node addresses have different locality and allocation costs. Choose a data structure from the required operations and lifetime contract, not merely from one complexity entry. A cache returning a reference to an entry must state what happens after eviction and concurrent mutation.

Move semantics transfer an object's resources according to its type's move operation. A moved-from standard-library object generally remains valid for supported operations but its value should not be assumed unchanged. Moving a value out of a queue before removing its node can throw for some types and leave a changed element still in the queue. The implementation below narrows its element contract to nothrow move construction so its `pop` behavior can be explained simply. Generic programming does not remove the need to state type requirements.

RAII binds resource release to object lifetime. A mutex lock guard releases its lock when scope exits, including during stack unwinding. This handles the lock lifetime, not all surrounding logic: if the operation changed half of a two-container invariant before throwing, releasing the lock exposes an inconsistent structure. Exception safety distinguishes no-leak guarantees, preservation of invariants, and the stronger transaction-like guarantee of leaving the operation's state unchanged.

### Specify a bounded queue before implementing it

The queue has positive fixed capacity. `push` blocks until space exists or the queue is closed; it returns false if closed. `pop` blocks until an item exists or closure makes an empty queue final; after closure it drains existing items, then returns no value. `close` is idempotent and wakes both waiting producers and consumers. Operations are protected by one mutex. There is no reopening, timeout, cancellation token or process-crash persistence in this interface. `push` takes its argument by value, so ownership is transferred at the call even if closure causes rejection; the rejected local value is destroyed. An interface that must return rejected move-only values needs a different return contract.

The invariant under the lock is $0\le|Q|\le C$. A successful `push` appends one item only after checking room while holding that same lock. A successful `pop` removes the front item only after checking nonemptiness. Those mutations are the corresponding linearization points. Closing linearizes when the flag changes under the lock. A push that obtained its turn before close may commit; a push observing closed cannot commit. The exact wall-clock order of thread creation is not the order in which operations take effect.

Condition-variable waits use predicates because notification is not ownership of a queue state. A waking consumer can lose the race to another consumer, and implementations allow spurious wakeups. Checking the predicate while holding the mutex, releasing it during the wait and rechecking it after reacquisition prevents a wakeup from being mistaken for an item. Notifications may occur after unlocking because the protected state change already happened under the mutex and the waiter checks that state. Closing must notify both conditions: otherwise a blocked producer on a full queue can remain asleep indefinitely.

### Complete implementation and executable checks

{{include:code/bounded_queue.cpp|cpp}}

Compile and run from the repository root:

```bash
g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread \
  dsa-book/code/bounded_queue.cpp -o /tmp/book-bounded-queue
/tmp/book-bounded-queue
```

The program checks a sequential drain/close scenario and a concurrent run with 6,000 distinct items, three producers and four consumers. Counting each identity independently is stronger than checking only a final sum, since one duplicate and one missing value can cancel in a sum. The test does not prove all interleavings correct; the shared-state invariant and condition-wait reasoning explain the implementation. Sanitizers and stress tests provide additional evidence for an actual supported environment.

### Changed requirements expose different problems

**Interviewer.** Make this queue lock-free.

**Answer.** That is a new algorithm and progress contract, not a request to replace the mutex by an atomic index. A bounded ring needs coordinated slot ownership, publication ordering, reuse generations and a full/empty protocol. Multiple producers may reserve slots out of completion order. Multiple consumers need to avoid reading an uninitialized or reused slot. ABA and reclamation arise in pointer-based designs. Explain whether the requirement is lock-free system-wide progress or wait-free per-operation progress, then use or derive an algorithm meeting it.

**Interviewer.** A consumer throws while processing an item. Will another consumer receive it?

**Answer.** Not under this queue's contract. Removing the item transfers ownership to the consumer; application processing is outside the queue. At-least-once processing would need acknowledgements, leases/requeue or durable state, plus idempotency for side effects. An exactly-once in-process enqueue/dequeue trace is different from exactly-once business processing across worker crashes.

**Interviewer.** Can the queue be destroyed immediately after `close()`?

**Answer.** No, not while threads can still access it. Closing changes queue state and wakes waiters; it does not join the threads or prove they have returned. The example joins all writers and consumers while the queue remains alive. A production owner must coordinate shutdown, including threads that hold references but are not currently blocked inside an operation.

**Exercise 106.P1 (a view escapes).** A function creates a local vector and returns a span over it. Why can a small test pass even though the implementation is invalid? **Solution.** Destroyed storage may still contain its old bytes until reused, but the view no longer refers to live owned elements. Accidental observed values do not extend lifetime. Return owning storage or require the caller to provide storage whose lifetime covers the view.

**Exercise 106.P2 (shared ownership).** Two threads hold copies of the same `shared_ptr<Counter>`. Must incrementing its ordinary integer member be safe? **Solution.** No. Shared ownership manages lifetime. The pointed-to counter still needs synchronization or an appropriate atomic operation. Thread-safe reference counting is not thread-safe access to every field.

**Exercise 106.P3 (shutdown deadlock).** Why can notifying only consumers during close leave a producer blocked forever? **Solution.** A producer waiting for space may never be notified again if consumers are also stopping. Its wait predicate includes closure, but a changed predicate alone does not wake it. Notify blocked producers and consumers, then let each recheck state under the mutex.


### Release/acquire publication with one producer and one consumer

A mutex queue and an atomic queue solve different synchronization problems. Consider a fixed ring with one producer, one consumer, integer payloads and storage that outlives both threads. There are `Slots-1` usable cells: an equal pair of cursors denotes empty, and advancing the producer into the consumer's cursor would make it full. `try_push` and `try_pop` do bounded work and return a readiness result; callers may retry. They do not promise to observe the newest concurrent cursor immediately. There is no close operation, dynamically allocated node, variable-length payload or multi-producer contract.

The producer owns updates to `head`; the consumer owns updates to `tail`. Reading one's own cursor can be relaxed. The producer writes the payload and then publishes the new head with release ordering. A consumer acquire-load that observes that publication also observes the preceding payload write. It can then read the cell safely even though the payload itself is not atomic. In the other direction, the consumer reads the payload before publishing its advanced tail with release ordering. The producer's acquire observation of that tail permits reuse only after the prior read has completed. Both directions matter: publishing a new item and returning an old cell to the free pool are different handoffs.

This is a happens-before argument, not a claim that an atomic cursor makes neighboring memory magically atomic. Replacing the release/acquire handoffs by relaxed operations removes the synchronization that protects the non-atomic payload. Testing successfully on a processor with relatively strong ordering would not prove the relaxed program correct in the C++ memory model. Conversely, making every operation sequentially consistent is not a substitute for assigning ownership and publishing only initialized data. Cursor placement can affect false sharing, but that is a performance concern after the safety proof.

{{include:code/spsc_ring.cpp|cpp}}

The compile-time atomic requirement restricts the example to targets on which the cursor type is always lock-free. Each `try` operation has no retry loop; the producer and consumer *application loops* can still wait indefinitely for an unscheduled or stopped peer. That distinction prevents turning bounded method work into an unconditional progress guarantee for the whole application. The test checks the full/empty distinction, wraparound, zero as a valid payload, and an ordered stream of 100,000 values on two real threads. It is finite execution evidence alongside the ownership argument, not an exploration of every interleaving or architecture.

Adding a second producer is not a one-line change to `fetch_add`. Suppose producer P0 reserves slot zero and pauses before initializing it, while P1 reserves slot one and advances a shared published cursor past both. A consumer can then see the cursor and read uninitialized slot zero. Reservation and publication are separate states; a multi-producer design needs a protocol that preserves per-slot readiness and ordered consumption. Likewise, reserving a slot does not establish exception safety for constructing a generic payload in it.

A linked lock-free structure introduces another problem that this fixed ring intentionally avoids: reclamation. If thread A reads a node pointer and thread B removes and frees that node, A can dereference freed storage even if its later compare-and-swap would fail. An ABA tag can detect some pointer reuse but does not itself keep the node alive. Hazard-pointer or epoch-based schemes need their own publication, recheck and reclamation proof. Keeping fixed ring storage alive through both joins removes that particular reclamation obligation; it does not prove a linked-list algorithm safe.

**Exercise 106.S1.** Why is a release store of the producer cursor insufficient if the consumer reads that cursor only with relaxed ordering? **Solution.** The intended synchronizes-with handoff is absent. The consumer lacks the acquire observation that orders the earlier payload write before its non-atomic read. Atomicity of the cursor and visibility of the payload are separate properties.

**Exercise 106.S2.** Can the consumer return an `int&` into the ring and immediately release the slot for reuse? **Solution.** No, unless a further ownership protocol prevents reuse during the borrow. The producer could overwrite the referenced cell while the caller reads it. Returning an integer value copies it before the consumer's release and avoids that escaping borrow.

The ordering argument follows the public C++ working draft's [atomic ordering rules](https://eel.is/c++draft/atomics.order). The native build record states the compiler, flags and tested execution scope.

## Fundamentals and follow-up

### Python mutation

**Fundamentals.** A list `a` is assigned to `b` using `b = a`. What happens to `a` after `b.append(5)`?

**Follow-up.** Explain why copying the outer list of a matrix may still lead to mutation of the original. Give a copy strategy for a list of lists of integers.

### Worked solutions

**Fundamentals.** Both names refer to the same list object. Appending through `b` also changes the list observed through `a`.

**Follow-up.** An outer shallow copy creates a new list holding the same row objects. Replacing a whole row is local, but mutating a shared row changes both views. Copy each row into a new list. Since integer cells are immutable, copying the row lists is enough for this data model.

## Further reading

The Python Language Reference, sections "Data model" and "Execution model", and the documentation of `collections`, `heapq`, `bisect`, `itertools` and `functools` (docs.python.org, version 3.13). Luciano Ramalho, *Fluent Python* (2nd edition, 2022), chapters on the data model, dictionaries and sets, and object references. Brandon Rhodes, "The Mighty Dictionary" (PyCon 2010) and Raymond Hettinger's talks on modern dictionaries, on the hash table implementation. Tim Peters, "listsort.txt" in the CPython source, describing Timsort. The CPython source files `Objects/listobject.c` and `Objects/dictobject.c` document the growth policies.
