# Testing, debugging, refactoring, and code review

A function returns the correct answer on the example in its prompt and still fails when the caller uses it twice. The useful test might be a sequence of calls, a repeated value, or an input that is just large enough to expose a bad assumption.

Start with what the caller can observe. Write a small test that crosses the boundary you care about, and say what result would show that the implementation broke its promise. Then trace the first step where the actual and expected states differ.

## Choosing test cases: partitions and boundaries

A test suite cannot cover all inputs, so it should cover all **classes** of inputs that the code treats differently, and the **boundaries** between them, where bugs concentrate. For a function on arrays, the classes usually include: empty; one element; two elements; all equal; already sorted; reverse sorted; containing duplicates; containing negative numbers, zero and positive numbers; the answer at the first or last position; no valid answer; the maximum allowed size (for performance). For numeric parameters: zero, one, negative values, the largest values, values on either side of every threshold in the specification. For strings: empty, one character, all identical characters, non-ASCII characters if allowed. For graphs: a single node, disconnected components, self-loops, parallel edges, cycles, a path (deep recursion), a star (high degree).

The technique is called **equivalence partitioning with boundary-value analysis**: list the classes from the specification and the code's branches, choose one representative per class and the values at each boundary, and state the expected output for each before running the code. In an interview, naming the classes aloud and tracing two or three of them is usually enough; writing them as executable assertions is better when the environment allows running code.

## Testing properties instead of examples

An **example-based** test checks one input against one expected output. A **property-based** test states a property that must hold for all inputs and checks it on many generated inputs. Properties are often easier to state than outputs:

**Round trip**: `deserialize(serialize(t)) == t` for a tree codec; `decode(encode(s)) == s`.

**Invariants of the output**: a sort's output is sorted and is a permutation of the input; a shortest path is a valid path and no shorter path exists (checked by a slow algorithm on small graphs); a scheduler's output never assigns two jobs to one slot.

**Equivalence with a reference** (differential testing): the fast algorithm agrees with a brute force on small inputs; a new implementation agrees with the old one.

**Metamorphic relations**: how the output must change when the input changes in a known way, useful when the correct output is hard to compute. Sorting a permuted input gives the same output; adding a constant to every element of an array adds the constant to its maximum subarray sum per element; adding an edge to a graph cannot increase any shortest-path distance; scaling all edge weights by 2 doubles all distances.

**Idempotence and commutativity**: normalizing twice equals normalizing once; merging A into B gives the same set as merging B into A.

The Hypothesis library brings property-based testing to Python, with generators for common types and automatic shrinking of failing inputs to minimal ones:

```python
# fragment
from hypothesis import given, strategies as st

@given(st.lists(st.integers()))
def test_sort_properties(xs):
    out = my_sort(xs)
    assert all(a <= b for a, b in zip(out, out[1:]))
    assert sorted(xs) == out
```

The random-testing harness of Chapter 105 implements the same idea without dependencies and is used in the laboratory below.

## Debugging from the invariant

A bug is a point where the program's state stops satisfying what the programmer believed. Debugging efficiently means finding the **first** such point, because everything after it is a consequence.

**State the expected invariant** at each stage (after initialization, after each loop iteration, after each function call), then check it on the failing input: by tracing by hand, by printing the state at each stage, or by inserting `assert` statements that encode the invariant. The first failed assertion localizes the bug to the code since the previous check.

**Bisection** localizes faster when the program is long or the change history is long: check the invariant halfway through the computation, and recurse into the half where it first fails; for regressions, `git bisect` finds the first commit at which a test fails in $O(\log c)$ test runs for $c$ commits.

**Minimize the input** before tracing. A failing input of 50 elements is hard to trace; the same bug usually appears on two or three elements. Remove elements (or simplify values) while the failure persists, as the harness's shrinker does. The minimal failing input often names the bug directly ("fails when the array has two equal elements" points at a `<` that should be `<=`).

**Distinguish the classes of failure.** A wrong answer, a crash (an exception with a traceback, read from the bottom up: the last frame is where it was raised, the earlier frames how it was reached), a timeout (complexity, or an infinite loop: a loop variable that does not progress), and non-determinism (dependence on iteration order of sets, on timing in concurrent code, on uninitialized or shared state between tests, on floating-point accumulation order). Each class suggests different hypotheses.

**Common root causes**, listed in Chapter 105 and worth repeating as a checklist: off-by-one bounds; updating a variable before its old value is used; aliasing of mutable objects; mutation during iteration; wrong comparison direction or strictness; missing base case; integer division and negative modulo; uninitialized or stale state reused across calls (mutable defaults, class attributes shared by instances); and assuming an order that is not guaranteed.

### Check an input that changes even when the answer is right

A utility returns the median of an odd, nonempty list while leaving the caller's input intact. An implementation sorts the list in place and returns the middle item. A test that checks only the median passes on the input $[3,1,2]$, since the middle value after sorting is 2. A caller holding another reference to that same list will see the order change to $[1,2,3]$.

Write one test for the answer and another assertion for the side effect. Keep an independent copy of the input before calling the function. Assigning a second name to the list would preserve the same reference, so both names would show the changed order and an equality check between them would miss the mutation.

```python
def input_preserving_median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]

def check_median_contract(median):
    values = [3, 1, 2]
    original_order = values.copy()
    assert median(values) == 2
    assert values == original_order

check_median_contract(input_preserving_median)
```

The copy is sufficient here because the list contains integers and the observable mutation is a reordering. With nested records, also check whether the caller expects fields inside those records to stay intact or to retain their identities. The contract tells you which part of the state the test must observe.

## Refactoring

Refactoring changes the structure of code without changing its behaviour. In interviews it happens when the next part of a multi-part problem does not fit the current code, and in code-review rounds when the candidate is asked to improve a function.

**Safety first.** Before refactoring, make sure tests capture the current behaviour (write characterization tests if none exist); refactor in small steps, running the tests after each; never mix a behaviour change with a refactoring in the same step, so that a test failure clearly belongs to one or the other.

**Common refactorings.** Extract a function for a block that has a name ("`is_valid_window`"); replace a flag argument that selects between two behaviours with two functions; replace a growing chain of `if type == ...` with a dictionary of handlers or polymorphism (Chapter 107); introduce a small class for a group of values that always travel together (a "data clump"); replace magic numbers with named constants; replace nested conditionals with early returns (guard clauses); separate pure computation from input–output so the computation can be tested.

**Readable complexity.** Clear code makes complexity visible: a helper called inside a loop should have its cost in its name or docstring when it is not constant (`count_in_range` that scans is $O(n)$; calling it inside a loop makes the loop quadratic). Reviewers miss hidden quadratic behaviour when an innocuous-looking call hides a scan.

## Reviewing code

A code review reads code to find defects and improve its quality before it is merged. In an interview, review aloud in a fixed order so that nothing is skipped, and rank findings by severity: a bug that produces wrong results ranks above a performance problem, which ranks above a style issue.

**A review checklist.**

*Specification.* What is the function supposed to do? Is the contract (inputs, outputs, errors, side effects) clear and documented? Are there unstated assumptions (sorted input, non-empty input, unique keys)?

*Correctness.* Trace a normal case and the boundary classes. Check loop bounds, comparison strictness, initialization, the handling of the empty input, integer and floating-point arithmetic, and every early return.

*Error handling.* What happens with invalid inputs? Are exceptions caught too broadly (`except Exception: pass` hides bugs)? Are errors reported with enough context? Are resources (files, locks, connections) released on every path, preferably with `with`?

*State and side effects.* Does the function mutate its inputs unexpectedly? Is there shared mutable state (module-level caches, class attributes, mutable defaults)? Is the function safe to call twice?

*Concurrency.* If called from several threads or processes, are read–modify–write sequences atomic? Are locks held for the right scope and acquired in a consistent order (to avoid deadlock)? Is there check-then-act on shared state (a race)?

*Complexity and resources.* Is the time complexity appropriate for the expected input sizes? Are there hidden linear operations inside loops (list membership, `pop(0)`, slicing, string concatenation)? Is memory bounded (unbounded caches, reading whole files)?

*Numerical issues.* Floating-point equality comparisons, accumulation of rounding error in long sums (Kahan summation or `math.fsum` when it matters), division by zero, overflow in fixed-width types, mixing of units.

*Security.* Untrusted input used in file paths, shell commands, SQL queries or deserialization (`pickle` of untrusted data executes code); secrets in code or logs.

*Readability and tests.* Names, structure, comments that explain why rather than what, and tests that cover the classes of inputs.

## Worked code-review exercises

The following snippets are written in the style of interview code-review exercises: each looks plausible and contains several defects of different severity. Read each and list the findings before reading the review.

### Exercise A: a moving average

```python
# fragment
def moving_average(prices, window=[]):
    """Return the average of the last k prices for each position."""
    result = []
    k = 5
    for i in range(len(prices)):
        window.append(prices[i])
        if len(window) > k:
            window.pop(0)
        result.append(sum(window) / k)
    return result
```

*Review.* (1) **Bug, high severity**: the mutable default argument `window=[]` persists between calls, so the second call starts with the previous call's prices. (2) **Bug**: for the first $k-1$ positions, the sum of fewer than $k$ prices is divided by $k$, under-reporting the average; either divide by `len(window)` or start output at position $k-1$, according to the specification, which should state this. (3) **Design**: `k` is hard-coded although the docstring mentions "k"; make it a parameter, validated to be positive. (4) **Performance**: `pop(0)` is $O(k)$ and `sum(window)` is $O(k)$, so the function is $O(nk)$; a running sum with a `deque` gives $O(n)$. (5) **Numerics**: a running sum of floats accumulates rounding error over long series; recompute the sum periodically or use exact arithmetic (decimals or integers in minor currency units) for money.

```python
from collections import deque

def moving_average(prices, k):
    """Average of the last min(i+1, k) prices at each position i."""
    if k <= 0:
        raise ValueError("k must be positive")
    window, total, result = deque(), 0.0, []
    for p in prices:
        window.append(p); total += p
        if len(window) > k:
            total -= window.popleft()
        result.append(total / len(window))
    return result

assert moving_average([1, 2, 3, 4], 2) == [1.0, 1.5, 2.5, 3.5]
assert moving_average([1, 2, 3, 4], 2) == [1.0, 1.5, 2.5, 3.5]   # no state leaks between calls
assert moving_average([], 3) == []
```

**Follow-up on a running sum.** Set the window length to two and read $10^{16},1,1$. In ordinary float64 arithmetic, adding 1 to $10^{16}$ can round to $10^{16}$. When the large value leaves the window, the running total can therefore be zero even though the window contains two ones. A precise per-window reference such as a compensated sum over the actual stored values exposes the discrepancy. If exact integer minor units are available, keep an integer total. If the data are floating-point measurements, choose an error budget and test realistic changes in scale. Periodic recomputation limits some error accumulation, but the recomputation interval alone does not bound the error from a large term just leaving the window.

### Exercise B: a thread-safe counter

```python
# fragment
import threading

class RequestCounter:
    def __init__(self):
        self.counts = {}
        self.lock = threading.Lock()
    def record(self, endpoint):
        if endpoint not in self.counts:
            with self.lock:
                self.counts[endpoint] = 0
        self.counts[endpoint] += 1
    def top(self, n):
        return sorted(self.counts.items(), key=lambda kv: kv[1])[:n]
```

*Review.* (1) **Race condition, high severity**: the check `endpoint not in self.counts` happens outside the lock (check-then-act), so two threads can both find the key missing and the second resets the count to 0, losing increments; and `self.counts[endpoint] += 1` is a read–modify–write outside the lock, which can lose updates under concurrency (in CPython the GIL makes individual bytecodes atomic, but `+=` on a dictionary entry spans several bytecodes). Hold the lock for the whole update. (2) **Bug**: `top` sorts ascending and returns the *least* frequent endpoints; use `reverse=True` or `heapq.nlargest`. (3) **Race**: `top` iterates over the dictionary while other threads may insert keys, which can raise `RuntimeError: dictionary changed size during iteration`; copy under the lock. (4) **Performance**: `top` sorts all endpoints, $O(m\log m)$; `nlargest` is $O(m\log n)$. (5) Use `collections.Counter`.

```python
import threading, heapq
from collections import Counter

class RequestCounter:
    def __init__(self):
        self._counts, self._lock = Counter(), threading.Lock()
    def record(self, endpoint):
        with self._lock:
            self._counts[endpoint] += 1
    def top(self, n):
        with self._lock:
            snapshot = list(self._counts.items())
        return heapq.nlargest(n, snapshot, key=lambda kv: kv[1])

rc = RequestCounter()
threads = [threading.Thread(target=lambda: [rc.record(e) for e in ["a", "b", "a"] * 2000]) for _ in range(8)]
for t in threads: t.start()
for t in threads: t.join()
assert rc.top(1) == [("a", 32000)] and dict(rc.top(2))["b"] == 16000
```

### Exercise C: binary search for an insertion point

```python
# fragment
def insertion_point(a, x):
    lo, hi = 0, len(a) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid
        else:
            hi = mid - 1
    return lo
```

*Review.* (1) **Infinite loop**: when `hi == lo + 1` and `a[lo] < x`, `mid == lo` and `lo = mid` makes no progress. (2) **Wrong boundary handling**: `hi = len(a) - 1` makes it impossible to return `len(a)` (inserting after all elements), and `hi = mid - 1` can exclude the answer when `a[mid] == x`. (3) **Empty input** returns 0 by accident only because the loop does not run. The fix is the half-open invariant of Chapter 108: the answer is in `[lo, hi]` with `hi = len(a)`; `lo = mid + 1` when `a[mid] < x`, else `hi = mid`.

### Exercise D: reading a configuration file

```python
# fragment
import json, pickle

def load_config(path):
    try:
        f = open(path)
        if path.endswith(".pkl"):
            return pickle.load(open(path, "rb"))
        cfg = json.loads(f.read())
        cfg["timeout"] = cfg.get("timeout") or 30
        return cfg
    except Exception:
        return {}
```

*Review.* (1) **Security, high severity**: `pickle.load` on a file path that may come from users executes arbitrary code during deserialization; never unpickle untrusted data. (2) **Silent failure**: `except Exception: return {}` hides missing files, syntax errors in the configuration and programming errors alike, so the program runs with an empty configuration; catch specific exceptions and fail loudly or log with context. (3) **Resource leak**: the file opened as `f` is never closed (and the pickle path opens the file twice); use `with open(...)`. (4) **Bug**: `cfg.get("timeout") or 30` replaces a legitimate `timeout` of 0 with 30, since 0 is falsy; use `cfg.get("timeout", 30)` or test for `None` explicitly. (5) **Validation**: no schema check, so a wrong type surfaces far from its cause.

### Exercise E: deduplicating events

```python
# fragment
def dedupe(events):
    """Remove duplicate events (same id), keeping the first occurrence, preserving order."""
    seen = []
    out = []
    for e in events:
        if e["id"] not in seen:
            seen.append(e["id"])
            out.append(e)
    return out
```

*Review.* Correct but $O(n^2)$, because membership in a list is linear: with $10^5$ events this is $5\times10^9$ comparisons in the worst case. Use a set for `seen`, giving $O(n)$ expected. If events may lack an `id`, decide whether that is an error or a separate class. A docstring that states "keeping the first occurrence" is good: it is the kind of contract a reviewer checks the code against.

## The theory of finding bugs

Testing and debugging have a body of theory that interviewers for senior roles probe with questions such as "your tests reach 100% coverage; is the code correct?", "how would you measure the quality of a test suite?", "a failing input is ten thousand lines long; how do you find the part that matters?" and "`git bisect` pointed at an innocent commit; what happened?". This section gives the answers with their assumptions, and the laboratory checks each one.

### What coverage measures, and what it does not

A **coverage criterion** names program elements that a test suite must exercise. **Statement coverage** asks that every statement run; **branch coverage** that every branch of every decision be taken both ways; **condition coverage** that every atomic condition take both values; **MC/DC** (modified condition/decision coverage, required for the most critical avionics software under DO-178C) that every condition be shown to affect its decision's outcome independently while the others are held fixed; **path coverage** that every path through the control-flow graph run, which is infeasible for loops (the number of paths grows exponentially with the number of iterations, and is infinite without a bound). Each criterion is necessary in a weak sense (a bug in code that never runs cannot be found) and none is sufficient: coverage measures what was executed, not what was checked. A suite can execute every branch of a function with inputs that never trigger the faulty case, and a suite whose oracle checks nothing (no assertions) reaches the same coverage as a good one. The laboratory below exhibits a three-test suite with full branch coverage of the lower-bound binary search that still misses a real bug.

### Mutation testing

**Mutation testing** measures a suite by the faults it detects rather than the code it executes. A **mutant** is a copy of the program with one small syntactic change: a relational operator replaced (`<` by `<=`), an arithmetic operator replaced, a constant changed by one, a variable replaced by another of the same type. A test suite **kills** a mutant if some test's outcome differs from the original's; the **mutation score** is the fraction of non-equivalent mutants killed. Two hypotheses justify the method (DeMillo, Lipton and Sayward, 1978): the **competent programmer hypothesis**, that real programs are close to correct, so real faults resemble small mutations; and the **coupling effect**, that tests which detect all simple faults also detect most complex ones, which Offutt (1992) supported empirically for second-order mutants. Both are empirical claims about programs people write, not theorems.

The method has a fundamental limit. A mutant may be **equivalent** to the original (it computes the same function, as `return hi` instead of `return lo` does at the end of the binary search, where the two are equal), and no test can kill it. Deciding whether a mutant is equivalent is undecidable in general, by reduction from program equivalence, so surviving mutants must be inspected by hand; each one is either an equivalent mutant or a missing test, and the inspection is itself useful.

```python
import ast, bisect, random

t110_source = '''
def lower_bound(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo
'''

class t110_Mutator(ast.NodeTransformer):
    """Produces one mutant per call: the target-th mutable site is changed."""
    swaps = {ast.Lt: [ast.LtE, ast.Gt], ast.LtE: [ast.Lt], ast.Add: [ast.Sub], ast.Sub: [ast.Add],
             ast.FloorDiv: [ast.Mult]}
    def __init__(self, target):
        self.target, self.site, self.description = target, 0, None
    def _consider(self, node, options, rebuild):
        if self.description is not None:          # one change per mutant
            return None
        for option in options:
            if self.site == self.target:
                self.description = f'line {node.lineno}: {rebuild(option)}'
                return option
            self.site += 1
        return None
    def visit_Compare(self, node):
        self.generic_visit(node)
        new = self._consider(node, self.swaps.get(type(node.ops[0]), []), lambda o: o.__name__)
        if new:
            node.ops = [new()]
        return node
    def visit_BinOp(self, node):
        self.generic_visit(node)
        new = self._consider(node, self.swaps.get(type(node.op), []), lambda o: o.__name__)
        if new:
            node.op = new()
        return node
    def visit_Return(self, node):
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id in ('lo', 'hi'):
            other = 'hi' if node.value.id == 'lo' else 'lo'
            if self._consider(node, [other], lambda v: f'return {v}'):
                node.value = ast.Name(other, ast.Load())
        return node
    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == 'len':
            if self._consider(node, ['len(a) - 1'], lambda v: v):
                return ast.copy_location(ast.BinOp(node, ast.Sub(), ast.Constant(1)), node)
        return node
    def visit_Constant(self, node):
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            new = self._consider(node, [node.value + 1, node.value - 1], lambda v: f'constant -> {v}')
            if new is not None:
                return ast.copy_location(ast.Constant(new), node)
        return node

def t110_mutants():
    target = 0
    while True:
        mutator = t110_Mutator(target)
        tree = mutator.visit(ast.parse(t110_source))
        if mutator.description is None:
            return
        namespace = {}
        exec(compile(ast.fix_missing_locations(tree), '<mutant>', 'exec'), namespace)
        yield mutator.description, namespace['lower_bound']
        target += 1

def t110_kills(function, tests):
    for a, x in tests:
        try:
            if function(a, x) != bisect.bisect_left(a, x):
                return True
        except Exception:
            return True
    return False

def t110_with_timeout(function):
    """Mutants can loop forever; count steps and give up."""
    def guarded(a, x):
        import sys
        steps = [0]
        def tracer(frame, event, arg):
            steps[0] += 1
            if steps[0] > 10_000:
                raise TimeoutError
            return tracer
        sys.settrace(tracer)
        try:
            return function(a, x)
        finally:
            sys.settrace(None)
    return guarded

t110_weak = [([1, 3, 5], 3), ([1, 3, 5], 4), ([1, 3, 5], 0)]          # every branch is taken
t110_rng = random.Random(110)
t110_strong = t110_weak + [([], 1), ([2, 2, 2], 2), ([1, 3, 5], 9)] + [
    (sorted(t110_rng.randint(0, 6) for _ in range(t110_rng.randint(0, 7))), t110_rng.randint(-1, 7))
    for _ in range(300)]
t110_all = list(t110_mutants())
for t110_name, t110_tests in (('three examples', t110_weak), ('examples + edge cases + random', t110_strong)):
    t110_survivors = [d for d, f in t110_all if not t110_kills(t110_with_timeout(f), t110_tests)]
    print(f'{t110_name}: killed {len(t110_all) - len(t110_survivors)} of {len(t110_all)} mutants; survivors: {t110_survivors}')
```

The fifteen mutants of the lower bound include changes to the initial bounds, both comparisons, the midpoint arithmetic, the update `lo = mid + 1`, and the returned variable. The three-example suite takes every branch, yet `len(a) - 1` survives it: the mutant never examines the last element, which matters only when the target exceeds every element, and no example asks that. Adding the empty array, an all-equal array, a target above the maximum and 300 random cases against `bisect_left` kills it. The one survivor of the strong suite, `return hi`, is equivalent, because the loop exits with `lo == hi`. A mutation score of 14 out of 14 non-equivalent mutants is therefore the strongest statement the method can make about this suite.

### Minimising failing inputs: delta debugging

When a random test fails on a large input, the first debugging step is to make the input small. The harness of Chapter 105 removes one element at a time while the failure persists; this is simple but needs on the order of $n$ tests per removal, up to $O(n^2)$ in total. **Delta debugging** (Zeller and Hildebrandt, "Simplifying and isolating failure-inducing input", 2002) removes large chunks first. The algorithm `ddmin` splits the input into $n$ chunks (initially 2); if some chunk alone fails, it recurses on that chunk with $n=2$; if the complement of some chunk fails, it recurses on the complement with $n-1$ chunks; otherwise it doubles the granularity $n$, and it stops when the chunks are single elements and no single removal fails.

The result is **1-minimal**: removing any single element makes the failure disappear. It need not be globally minimal (a smaller failing input could exist that does not contain this one), because global minimisation is a search over all subsets. When the failure depends on a few elements, the number of tests is roughly logarithmic in the input size per relevant element, because each successful reduction halves the input; in the worst case (failures that depend on many scattered elements) ddmin needs $O(n^2)$ tests. Both bounds are in Zeller and Hildebrandt's paper.

```python
def t110_ddmin(data, fails):
    """Zeller and Hildebrandt's ddmin: returns a 1-minimal failing subsequence and the number of tests."""
    tests = [0]
    def check(candidate):
        tests[0] += 1
        return fails(candidate)
    n = 2
    while len(data) >= 2:
        chunk = len(data) // n
        subsets = [data[i * chunk:(i + 1) * chunk] if i < n - 1 else data[i * chunk:] for i in range(n)]
        reduced = False
        for i, subset in enumerate(subsets):
            if check(subset):                      # reduce to a failing subset
                data, n, reduced = subset, 2, True
                break
            complement = [x for j, s in enumerate(subsets) if j != i for x in s]
            if n > 2 and check(complement):        # reduce to a failing complement
                data, n, reduced = complement, max(n - 1, 2), True
                break
        if not reduced:
            if n >= len(data):
                break
            n = min(2 * n, len(data))
    return data, tests[0]

def t110_greedy(data, fails):
    tests, changed = 0, True
    while changed:
        changed = False
        for i in range(len(data)):
            tests += 1
            if fails(data[:i] + data[i + 1:]):
                data, changed = data[:i] + data[i + 1:], True
                break
    return data, tests

for t110_size in (16, 64, 256, 1024):
    t110_pair = {t110_size // 3, 2 * t110_size // 3}    # the bug needs two particular elements together
    t110_fails = lambda xs, p=t110_pair: p <= set(xs)
    t110_input = list(range(t110_size))
    t110_rng.shuffle(t110_input)
    t110_dd, t110_dd_tests = t110_ddmin(t110_input, t110_fails)
    t110_gr, t110_gr_tests = t110_greedy(t110_input, t110_fails)
    assert set(t110_dd) == set(t110_gr) == t110_pair and len(t110_dd) == 2
    print(f'input of {t110_size}: ddmin {t110_dd_tests} tests, one-at-a-time removal {t110_gr_tests} tests')
```

With a failure that needs two particular elements, ddmin used 34, 50, 63 and 88 tests on inputs of 16, 64, 256 and 1,024 elements, growing by a roughly constant amount per fourfold increase, while one-at-a-time removal used 31, 125, 622 and 1,878 tests, growing linearly. Both returned the same two elements, which here is also the global minimum.

### Bisection over history, and flaky tests

When a test passes on an old version and fails on the current one, binary search over the commits between them (`git bisect`) finds a commit that introduced the failure with $\lceil\log_2n\rceil$ tests. The invariant is that of Chapter 113: the lower end is a known good commit and the upper end a known bad one. The algorithm assumes that "bad" is **monotone** along history: once the bug appears it stays. If the bug was introduced, fixed and reintroduced, bisection still returns a good-to-bad transition (the invariant guarantees that), but not necessarily the first one, and it may blame the reintroduction.

A **flaky** test, which fails only with some probability $q$ when the bug is present (because of timing, ordering or randomness), breaks the invariant differently: a bad commit observed as good moves the lower end past the true culprit. If each commit is tested $r$ times and called bad when any run fails, a bad commit is misclassified with probability $(1-q)^r$, and a search that tests $t$ bad commits succeeds with probability $(1-(1-q)^r)^t$. With $q=\frac12$ and about five of the ten tested commits bad, one run per commit succeeds with probability about $`2^{-5}\approx3\%`$; three runs, about $`(7/8)^5\approx51\%`$; five runs, about $`(31/32)^5\approx85\%`$. The remedies are to remove the flakiness first, or to repeat each test enough times that the misclassification probability is negligible.

```python
def t110_bisect(is_bad, n):
    """Commits 0..n-1, commit 0 good and n-1 bad; returns the first bad commit and the number of tests."""
    lo, hi, tests = 0, n - 1, 0           # invariant: lo is good, hi is bad
    while hi - lo > 1:
        mid = (lo + hi) // 2
        tests += 1
        if is_bad(mid):
            hi = mid
        else:
            lo = mid
    return hi, tests

t110_n, t110_first_bad = 1000, 613
print('monotone history:', t110_bisect(lambda c: c >= t110_first_bad, t110_n))
t110_flaky_rng = random.Random(1101)
for t110_repeats in (1, 3, 5):
    t110_correct = 0
    for _ in range(2000):
        def t110_flaky(c, r=t110_repeats):          # the bug shows only half the time
            return c >= t110_first_bad and any(t110_flaky_rng.random() < 0.5 for _ in range(r))
        t110_correct += t110_bisect(t110_flaky, t110_n)[0] == t110_first_bad
    print(f'flaky test, {t110_repeats} run(s) per commit: first bad commit found in {t110_correct / 2000:.1%} of searches')
```

On a monotone history of 1,000 commits with the first bad commit at 613, bisection found it with 10 tests, $\lceil\log_2999\rceil$. With the flaky test, the measured success rates over 2,000 searches were 3.2%, 51.8% and 84.5% for one, three and five runs per commit, in line with the estimates above.

### The oracle problem and metamorphic testing

Random testing needs an **oracle** that says whether an output is correct. A brute-force implementation is the best oracle when one exists (Chapter 105). When none does (an optimiser, a numerical solver, a learned model), **metamorphic testing** checks relations between outputs on related inputs instead: sorting a permutation of the input gives the same output; a shortest-path distance satisfies $d(s,t)\le d(s,u)+d(u,t)$ for every $u$; adding an edge never increases a shortest distance; scaling all weights by a positive constant scales a minimum spanning tree's weight by the same constant and leaves its edges unchanged; a classifier's prediction should not change under a transformation the task declares irrelevant. A metamorphic relation can only detect a bug that violates it, so the choice of relations is the test design, and a relation derived from the problem's theory (the triangle inequality, the cut property) is worth more than one invented ad hoc.

## Implementation laboratory

The laboratory applies the techniques to the reviewed code: property-based tests of the moving average (against a direct definition and with a metamorphic relation), differential testing of the buggy and fixed binary searches, including detection of the infinite loop by a step limit, and a demonstration that minimization turns a long failing input into a minimal one.

```python
import random
from bisect import bisect_left

rng = random.Random(110)

# 1. Moving average: compare with the definition, and check a metamorphic relation:
# adding c to every price adds c to every average.
def reference_ma(prices, k):
    return [sum(prices[max(0, i - k + 1): i + 1]) / (i + 1 - max(0, i - k + 1)) for i in range(len(prices))]

for _ in range(500):
    prices = [rng.randint(-50, 50) for _ in range(rng.randint(0, 30))]
    k = rng.randint(1, 8)
    got = moving_average(prices, k)
    assert all(abs(a - b) < 1e-9 for a, b in zip(got, reference_ma(prices, k)))
    shifted = moving_average([p + 7 for p in prices], k)
    assert all(abs(s - (g + 7)) < 1e-9 for s, g in zip(shifted, got))
print("moving average: 500 random cases agree with the definition and the shift relation")

# 2. The buggy insertion point from Exercise C, instrumented with a step limit.
class TooManySteps(Exception):
    pass

def buggy_insertion_point(a, x, limit=100):
    lo, hi, steps = 0, len(a) - 1, 0
    while lo < hi:
        steps += 1
        if steps > limit:
            raise TooManySteps
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid
        else:
            hi = mid - 1
    return lo

failures = {"wrong answer": 0, "infinite loop": 0}
first_failure = None
for _ in range(2000):
    a = sorted(rng.randint(0, 6) for _ in range(rng.randint(0, 6)))
    x = rng.randint(-1, 7)
    try:
        ok = buggy_insertion_point(a, x) == bisect_left(a, x)
        kind = None if ok else "wrong answer"
    except TooManySteps:
        kind = "infinite loop"
    if kind:
        failures[kind] += 1
        if first_failure is None or len(a) < len(first_failure[0]):
            first_failure = (a, x, kind)
print("buggy insertion point:", failures, "smallest failing case:", first_failure)

# 3. Minimizing a failing input for a subtle bug: a 'max subarray' that resets on negatives.
def max_subarray_buggy(a):
    best = cur = a[0]
    for x in a[1:]:
        cur = cur + x if x >= 0 else x           # bug: restarts on every negative number
        best = max(best, cur)
    return best

def max_subarray(a):
    best = cur = a[0]
    for x in a[1:]:
        cur = max(x, cur + x); best = max(best, cur)
    return best

def shrink_list(a, fails):
    changed = True
    while changed:
        changed = False
        for i in range(len(a)):
            b = a[:i] + a[i + 1:]
            if b and fails(b):
                a, changed = b, True; break
    return a

fails = lambda a: max_subarray_buggy(a) != max_subarray(a)
long_case = next(a for a in ([rng.randint(-5, 5) for _ in range(25)] for _ in range(1000)) if fails(a))
small = shrink_list(long_case, fails)
print(f"failing input of length {len(long_case)} shrunk to {small}: buggy {max_subarray_buggy(small)}, correct {max_subarray(small)}")
assert len(small) <= 3
```

In the recorded run, the fixed moving average agrees with the definition and satisfies the shift relation on all 500 random cases. The buggy insertion point failed in 1,047 of the 2,000 random cases: 352 wrong answers and 695 infinite loops caught by the step limit. The smallest failing case is the one-element array `[1]` with `x = 5`, for which the answer is 1 (insert after the only element) but the function can only return indices up to `len(a) - 1`, the boundary defect (2) of the review; tracing it takes one line. The minimizer reduced a 25-element failing input for the "reset on negatives" bug to `[-2, 1]`, on which the buggy version returns $-1$ and the correct one 1. The minimal case reveals a defect that the name of the bug did not suggest: the buggy recurrence also *extends* a negative running sum when a non-negative number follows, instead of restarting at the new element. Kadane's recurrence $\max(x, \text{cur}+x)$ handles both directions, and the shrunk input explains the bug better than any of the 25-element inputs would.

## Interview questions with model answers

**"How would you test a function that returns the shortest path in a graph?"** Partition inputs (single node, disconnected target, cycles, zero-weight edges, parallel edges, large graphs for performance); check properties of the output (it is a valid path from source to target, its length equals the reported distance); compare with a brute-force or Bellman–Ford implementation on small random graphs; and check metamorphic relations (scaling weights scales distances; adding an edge never increases a distance).

**"A test fails one time in fifty. How do you approach it?"** Treat it as non-determinism: look for dependence on set or dictionary iteration order, random seeds, time, concurrency (races between threads, shared state between tests), floating-point accumulation order, and external resources. Make it reproducible (fix seeds, run in a loop until failure, capture the inputs), then debug the reproduced failure.

**"What do you look for first when reviewing code?"** The specification and correctness on boundary cases, then error handling, shared state and concurrency, then complexity and resources, then readability and tests, ranking findings by severity.

**"When is `except Exception: pass` acceptable?"** Almost never; at most at the top level of a long-running process, combined with logging of the full traceback, to keep the process alive while reporting the failure.

## Hard interview questions with worked answers

**Q1. "Your service computes daily revenue by summing floating-point amounts. Totals differ in the last cents between two runs on the same data. Why, and what do you change?"** Floating-point addition is not associative; different summation orders (parallel partial sums, different iteration orders over a dictionary or a partitioned dataset) give different rounding. Money should not be represented in binary floating point: use integers in minor units (cents) or decimal arithmetic, so sums are exact and order-independent. If floats must be used, sum in a deterministic order with compensated summation (`math.fsum`), but exact representation is the fix.

**Q2. "Review: `def get_user(id, cache={}): if id in cache: return cache[id]; u = db.fetch(id); cache[id] = u; return u`."** The mutable default makes a process-wide cache that is never invalidated (stale data after updates), grows without bound (memory leak), is shared across tests (test interference) and is not thread-safe under concurrent mutation in all implementations; `id` shadows a built-in. Use an explicit cache object with a size limit and expiry (`functools.lru_cache` on a function with hashable arguments, or a TTL cache), injected so it can be cleared in tests, with invalidation on user updates.

**Q3. "A function passes all unit tests, but a property-based test finds a failure only on inputs larger than 10,000 elements. What kinds of bug only appear at size?"** Performance-related failures (timeouts from hidden quadratic behaviour), recursion depth limits, integer overflow in fixed-width types or in NumPy arrays with small dtypes, floating-point accumulation errors that exceed a tolerance only for long sums, hash-collision clustering, and resource limits (memory). Each suggests a check: complexity review, iterative instead of recursive code, wider types, compensated sums.

## Exercises

**Exercise 110.1.** List the equivalence classes and boundary values for testing a function `merge_intervals(intervals)`.

*Solution.* Empty list; one interval; disjoint intervals; nested intervals; overlapping chains; intervals that touch at an endpoint (the boundary whose treatment the specification must state); identical intervals; unsorted input; zero-length intervals; negative coordinates; large numbers of intervals for performance.

**Exercise 110.2.** Write a metamorphic test for a function `count_inversions(a)`.

*Solution.* Reversing the array turns every non-equal pair's order around, so for distinct elements `count_inversions(a[::-1]) == n*(n-1)//2 - count_inversions(a)`; adding a constant to all elements leaves the count unchanged; and sorting gives 0.

```python
def count_inversions(a):
    return sum(a[i] > a[j] for i in range(len(a)) for j in range(i + 1, len(a)))
for _ in range(200):
    a = rng.sample(range(100), rng.randint(0, 12)); n = len(a)
    assert count_inversions(a[::-1]) == n * (n - 1) // 2 - count_inversions(a)
    assert count_inversions([x + 5 for x in a]) == count_inversions(a)
```

**Exercise 110.3.** The following function should return the index of the first occurrence of the maximum. Find the bug: `def argmax(a): best = 0; for i in range(len(a)): if a[i] >= a[best]: best = i; return best`.

*Solution.* `>=` returns the last occurrence of the maximum; use `>`. Also, on an empty list it returns 0, an invalid index; it should raise `ValueError`.

**Exercise 110.4.** Write a property-based test for a sorting function without using a reference sort: which properties together characterize "sorted output"?

*Solution.* Two properties suffice: the output is non-decreasing, and the output is a permutation of the input (equal multisets, checked with a `Counter`). Either alone is insufficient: an output of zeros is non-decreasing, and the input itself is a permutation. For stability, add a third property on records with equal keys: their relative order is preserved.

```python
import random
from collections import Counter

def check_sort(f, trials=500, seed=1104):
    rnd = random.Random(seed)
    for _ in range(trials):
        a = [rnd.randint(-5, 5) for _ in range(rnd.randint(0, 12))]; out = f(list(a))
        if not (all(x <= y for x, y in zip(out, out[1:])) and Counter(out) == Counter(a)): return a
    return None
def insertion_sort(a):
    for i in range(1, len(a)):
        j = i
        while j and a[j - 1] > a[j]: a[j - 1], a[j] = a[j], a[j - 1]; j -= 1
    return a
def broken_sort(a): return sorted(set(a))                          # drops duplicates
assert check_sort(insertion_sort) is None and check_sort(broken_sort) is not None
```

**Exercise 110.5.** A binary search returns wrong results only for arrays of length 1 and for targets larger than every element. Which test inputs find these bugs systematically, and why do random tests often miss them?

*Solution.* Boundary-value analysis: lengths 0, 1 and 2; targets below the minimum, equal to the minimum, between elements, equal to the maximum and above the maximum; arrays with all elements equal. Random tests draw mostly "typical" lengths and targets, so the boundaries have low probability. Exhaustive testing over all small arrays (lengths up to 4 over a small value range) covers every boundary and is cheap, which is the recommended complement to random testing.

```python
import bisect, itertools
def buggy_search(a, x):                        # off by one: misses the last position
    lo, hi = 0, len(a) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x: lo = mid + 1
        else: hi = mid
    return lo
failures = [(a, x) for n in range(0, 4) for a in itertools.combinations_with_replacement(range(3), n)
            for x in range(-1, 4) if buggy_search(list(a), x) != bisect.bisect_left(list(a), x)]
assert failures and all(x > max(a, default=-1) or not a for a, x in failures)
```

**Exercise 110.6.** Characterize the behaviour of a legacy function before refactoring it: write "golden" tests that pin down its current outputs, including outputs that look wrong, and explain why.

*Solution.* Characterization tests record what the code does now, not what it should do, so that a refactoring that preserves behaviour passes and one that changes it fails. Outputs that look wrong are recorded and flagged separately: fixing them is a behaviour change to be made deliberately (with the owner's agreement), not as a side effect of refactoring. The test below pins a rounding quirk of a legacy fee function, then checks that a refactored version matches on all recorded cases.

```python
def legacy_fee(amount):
    if amount < 10: return 1
    return round(amount * 0.025, 2) if amount < 1000 else 25                 # cap at 25
golden = {a: legacy_fee(a) for a in [0, 5, 9.99, 10, 100, 399.8, 999.99, 1000, 10**6]}
def refactored_fee(amount, rate=0.025, minimum=1, cap=25, cap_from=1000):
    if amount < 10: return minimum
    return cap if amount >= cap_from else round(amount * rate, 2)
assert all(refactored_fee(a) == v for a, v in golden.items())
assert golden[999.99] == 25.0 and golden[1000] == 25                         # quirk: the cap and the rate meet here
```

**Exercise 110.7.** A function intermittently fails in CI but never locally. List the likely causes and the order in which you would investigate them.

*Solution.* Nondeterminism of some kind: unseeded randomness, iteration over unordered collections relied upon for order (sets, or dictionaries in old Python versions), time and time-zone dependence, test-order dependence through shared state (module globals, class attributes, files), concurrency (races, timeouts on slower CI machines), environment differences (locale, Python version, dependency versions), and floating-point differences across platforms. Investigate by reproducing first: run the test many times, in random order, with the CI's seed, version and environment; then bisect over commits or over test order. The fix should remove the nondeterminism (seed it, sort it, isolate it), not retry until it passes.

**Exercise 110.8.** Review this function and list every problem you see, in order of severity: `def avg(xs): s = 0; for x in xs: s += x; return s / len(xs)`.

*Solution.* Crash on empty input (`ZeroDivisionError`): decide the contract (raise a clear error, return `None`, or return `nan`) and document it. Precision for long lists of floats: naive summation accumulates rounding error; `math.fsum` is exact to the final rounding. Generators: `len` fails on iterators, so either require a sequence or count while summing. Integer inputs give a float result, which may matter for callers. Naming and a docstring. The laboratory shows the precision problem on a list where naive summation loses all significant digits.

```python
import math
xs = [1e16, 1.0, -1e16] * 1000
assert sum(xs) / len(xs) == 0.0 and math.isclose(math.fsum(xs) / len(xs), 1 / 3)
```

## Fundamentals and follow-up

### Testing and regression

**Fundamentals.** A function should return the sum of an empty list as zero. Give one regression test.

**Follow-up.** You optimized a merge routine. Design a property test that checks sortedness, element preservation and stability.

### Worked solutions

**Fundamentals.** Assert that calling the function with an empty list returns zero. This exercises the identity element without depending on loop behavior for nonempty inputs.

**Follow-up.** Generate pairs of sorted lists of records with duplicate keys and unique origin tags. Check that the result has nondecreasing keys and exactly the same tagged multiset. For equal keys, verify their relative order under the specified input order, including ties across lists. A simpler stable sort of the concatenation gives an independent small-input oracle.

## Further reading

Glenford Myers, Corey Sandler and Tom Badgett, *The Art of Software Testing* (3rd edition, 2011), on equivalence partitioning and boundary values. John Hughes, "QuickCheck testing for fun and profit" (2007), and the Hypothesis documentation (hypothesis.readthedocs.io), on property-based testing and shrinking. Tsong Yueh Chen et al., "Metamorphic testing: a review of challenges and opportunities" (ACM Computing Surveys, 2018). Andreas Zeller, *Why Programs Fail* (2nd edition, 2009), and Zeller and Hildebrandt, "Simplifying and isolating failure-inducing input" (IEEE TSE, 2002), on delta debugging. Martin Fowler, *Refactoring* (2nd edition, 2018). Google's engineering practices documentation on code review (google.github.io/eng-practices). David Goldberg, "What every computer scientist should know about floating-point arithmetic" (ACM Computing Surveys, 1991).
