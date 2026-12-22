# Binary search, sorting, selection, and intervals

In a sorted list, locating a value, finding its first occurrence, and deciding where to insert it are different questions. On a list with repeated values, those questions can give different positions. Start by naming the boundary the answer must satisfy, then describe which positions are still possible after each comparison.

Sorting and selection make different promises too. If you only need the third-largest value, you may be able to leave most of the list unordered. For intervals, the meaning of an endpoint can determine whether two jobs overlap.

## Binary search as an invariant

Think of guessing a page in a sorted phone book. Opening it in the middle tells you which half to keep, and you never look at the other half again. Binary search is that idea, plus care about what happens when the name is missing or appears several times.

It helps to replace "find the value" by a yes-or-no question asked at each position. A **predicate** is such a question: a function of the position that answers true or false. For the array $[1,2,2,2,7]$, the predicate "is the element at least 2?" answers false, true, true, true, true. Because the array is sorted, once the answer becomes true it stays true. We then search for the place where the answers switch.

In general, suppose an array has $n$ positions and a predicate that is false for some initial positions and true for the rest. In a sorted array, the predicate `a[i] >= x` has this shape. It might be false everywhere. Define the answer $b$ as the index of the first true position, or $n$ when there is no such position. The number $n$ is not a position of the array; it is a **sentinel**, a special value that here means "none". The positions we may inspect (**probe**) are $0$ through $n-1$, while the possible answers are $0$ through $n$.

Keep two endpoints such that $\mathrm{lo}\le b\le\mathrm{hi}$. The candidate answer interval is inclusive. The code only probes the half-open interval $[\mathrm{lo},\mathrm{hi})$ because the right endpoint might be the sentinel $n$. Initially `lo = 0` and `hi = n`. With a more general subrange $[L,H)$, the same invariant holds with $H$ serving as its sentinel.

```python
# fragment
def first_true(lo, hi, pred):
    """Return the first true index in [lo, hi), or the original hi."""
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo
```

If `pred(mid)` is true, the first true index is at most `mid`. We shrink the upper endpoint to `mid` and keep it as a possible answer. If the predicate is false, every index at or before `mid` is false, so we raise the lower endpoint to `mid + 1`. Each probe satisfies `lo <= mid < hi`. Thus either update shrinks the integer difference `hi - lo`. Once it is zero, the invariant says the single remaining candidate is $b$. With an empty range the loop never runs and returns the original sentinel.

Follow the search for the first element at least 5 in $[1,3,3,5,8,9]$. Here $n=6$.

| `lo` | `hi` | `mid` | element | at least 5? | possible answers left |
|---|---|---|---|---|---|
| 0 | 6 | 3 | 5 | yes | 0 to 3 |
| 0 | 3 | 1 | 3 | no | 2 to 3 |
| 2 | 3 | 2 | 3 | no | 3 |
| 3 | 3 | none | none | none | the answer is 3 |

The first probe already found a 5, but the loop did not stop, because an earlier element could also have been a 5. Notice the difference between the two updates. A "yes" at position 3 leaves 3 as a possible answer, so `hi` becomes 3. A "no" at position 1 excludes 1, so `lo` becomes 2.

How many probes are needed? Let $d=\mathrm{hi}-\mathrm{lo}$ be the number of positions that can still be probed. The midpoint is $\lfloor d/2\rfloor$ places after `lo`, where $\lfloor z\rfloor$ means rounding $z$ down. If the answer to the probe is yes, `hi` moves to `mid` and $\lfloor d/2\rfloor$ positions remain. If the answer is no, `lo` moves to `mid + 1`. The positions before `mid` and `mid` itself are gone, so $d-\lfloor d/2\rfloor-1$ remain, which is never more than $\lfloor d/2\rfloor$. For $d=6$, yes leaves 3 positions and no leaves 2. For $d=7$, both leave 3.

So every probe at least halves $d$. From 1,000 positions the largest possible remainders are 500, 250, 125, 62, 31, 15, 7, 3, 1 and 0, which is ten probes. In general, after $k$ probes at most $\lfloor n/2^k\rfloor$ positions remain, and this is zero as soon as $2^k>n$, that is, $2^k\ge n+1$. The smallest such $k$ is $\lceil\log_2(n+1)\rceil$, where $\lceil z\rceil$ means rounding up. For $n=0$ the formula correctly gives zero probes.

In words, each probe leaves at most half of the remaining distance. A list of 1,000 elements goes from 1,000 to at most 500, 250, 125, 62, 31, 15, 7, 3, 1 and 0: ten probes. A list of one million needs 20, and doubling a list adds only one probe. The function $\log_2 n$ is exactly the answer to "how many times can $n$ be halved before reaching 1?".

In a sorted array the **lower bound** of $x$ is the first index with value at least $x$. The **upper bound** is the first index with value strictly greater than $x$. If the lower bound is smaller than the upper bound, the matching values start at the lower bound and end one before the upper bound. Their difference is the count, including zero when the value is absent. Python provides the two searches as `bisect_left` and `bisect_right`.

**Quick exercise.** In `[1, 2, 2, 2, 7]`, find the number of copies of `2` and locate where to insert `9`.

**Solution.** The first true position for `a[i] >= 2` is index 1. The first true position for `a[i] > 2` is index 4. Every index from 1 through 3 has value 2, so the count is $4-1=3$. For `a[i] >= 9` there are no true positions, and the sentinel 5 is the insertion position after the last item. When looking up a value from a returned index, first check whether the index is inside the array.

The two endpoint updates follow directly from the invariant. Replacing `lo = mid + 1` with `lo = mid` can leave a one-position search unchanged. Replacing `hi = mid` with `hi = mid - 1` can lose the answer when it is exactly `mid`. Other interval conventions work when the corresponding invariant and updates agree. The midpoint expression in the code also avoids adding two potentially large endpoints in a fixed-width language when the indices are nonnegative.

### The recursive form of ordinary binary search

Use the half-open interval $[l,r)$. If it is empty, the target is missing. Otherwise inspect the midpoint. If its value is smaller than the target, recurse on $[m+1,r)$, because the midpoint and all earlier values can be discarded. If its value is larger, recurse on $[l,m)$. Each interval is strictly smaller than its predecessor. This form uses $O(\log n)$ stack frames, whereas the loop uses constant auxiliary space.

```python
def binary_search_recursive(values, target):
    def search(left, right):
        if left == right:
            return -1
        mid = (left + right) // 2
        if values[mid] == target:
            return mid
        if values[mid] < target:
            return search(mid + 1, right)
        return search(left, mid)

    return search(0, len(values))

assert binary_search_recursive([], 5) == -1
assert binary_search_recursive([1, 3, 5], 5) == 2
assert binary_search_recursive([1, 3, 5], 4) == -1
```

### When equal neighbors hide the peak

The method above compares two neighbors and moves uphill. It says nothing when the two neighbors are equal, because equal values do not show which way is up. Take $(1,1,2,2,1)$ and suppose we look for the first index $i$ with $a_i\ge a_{i+1}$, which means "the values stop rising here". The answers for the four neighboring pairs are yes, no, yes, yes. The first pair answers yes only because it is flat; the values rise later. Binary search needs all the no answers to come before all the yes answers, and here they do not.

The search is still correct if equal neighbors can occur only at the maximum. In $(1,2,4,4,3)$ the answers are no, no, yes, yes, and the first yes is at index 2, where the maximum begins.

If flat stretches may occur anywhere, no clever algorithm can avoid looking at everything. Imagine a list of zeros that may contain a single 1. If an algorithm has seen zeros at all positions except one, the last position could still hold the 1, so it must look there too. That is $n$ probes. In an interview, ask whether neighboring values can be equal. If they can be equal only at the maximum, say so, and explain why one comparison then rules out one side.

### Rotated sorted arrays

Take the sorted array $[0,1,2,4,5,6,7]$, cut off its first three elements and attach them at the end. The result, $[4,5,6,7,0,1,2]$, is a **rotated** sorted array. It consists of two sorted runs, and every element of the first run is larger than every element of the second.

**Finding the minimum with distinct values.** The minimum is the first element of the second run. Compare each element with the last one, which is 2 in the example. The elements 4, 5, 6 and 7 are larger than 2, and 0, 1 and 2 are not. So the predicate `a[i] <= a[n - 1]` answers false, false, false, false, true, true, true, and the minimum is at `first_true(0, n, lambda i: a[i] <= a[-1])`, position 4. If the array was not rotated, the predicate is true everywhere and the answer is position 0, as it should be. The array must be nonempty.

**Searching for a target.** Cut the current range at `mid`. The place where 7 is followed by 0 can be in only one of the two halves, so the other half is sorted in the ordinary way. If `a[lo] <= a[mid]`, the left half is the sorted one. In a sorted half, comparing the target with the two ends tells whether it can be there. If it can, keep that half, and otherwise keep the other.

For target 0 in the example, `lo = 0`, `hi = 6` and `mid = 3`. The left half goes from 4 to 7 and is sorted, and 0 is not between 4 and 7, so we keep positions 4 to 6. Now `mid = 5` holds 1, the left half goes from 0 to 1, and 0 is within it. Keep position 4, which holds the target.

**With duplicates**, the test can fail. In $[1,1,1,0,1]$ and in $[1,0,1,1,1]$, the first, middle and last elements are all 1, yet the 0 is on the right in one and on the left in the other. Nothing we have read tells them apart. The only safe step is to drop one element from each end that equals the middle, which may cost $O(n)$ steps in total. No cleverer method avoids this: in an array of ones with a single zero, any position not yet read could hold the zero, so in the worst case all must be read.

**A peak element.** A **peak** is an element greater than its neighbours. Suppose adjacent elements are never equal, and treat the positions outside the array as $-\infty$, so that the first element needs to beat only the second. The array need not be sorted, but binary search still works. Look at `mid` and the element after it. If the array goes *up* there, walk to the right in your mind: either it keeps rising until the end, and the last element is a peak, or it falls at some point, and the element just before the first fall is a peak. So a peak exists on the right. If the array goes *down*, the same walk to the left shows that a peak exists at `mid` or before it.

For $[1,3,2,5,6,4]$ and `lo = 0`, `hi = 5`, `mid = 2`: 2 is followed by 5, so go right, to positions 3 to 5. At `mid = 4`, 6 is followed by 4, so keep positions 3 to 4. At `mid = 3`, 5 is followed by 6, so position 4 remains, and 6 is a peak. The element 3 at position 1 is also a peak that we never saw. The method promises *some* peak and not the highest one. The predicate "`a[i] > a[i + 1]`" is not of the false-then-true kind here. What stays true is a different statement, "the range contains a peak", and that is all the argument needs.

**A sorted matrix.** There are two versions of this question. If each row continues where the previous one stopped, as in $[1,3,5]$ followed by $[7,8,9]$, the matrix is one long sorted list cut into pieces, and ordinary binary search works. If the rows and the columns are each sorted but the rows overlap, as in $[1,4,7]$ followed by $[2,5,9]$, it does not work, and a walk that starts at the top-right corner replaces it. Both methods have their own sections below, with code. The first thing to ask is therefore which of the two promises holds.

### Binary search on the answer

So far the search ran over positions of an array. It can also run over *possible answers*. Suppose you are asked for the smallest speed, capacity or time that is enough. Computing it directly may be hard, while checking one proposed value is often easy. If a value that is enough stays enough when it is increased, the checks answer "no, no, ..., no, yes, yes, ...", which is the shape binary search needs. The check is called a **feasibility test**, and the property that yes never turns back into no is **monotonicity**. The input itself does not have to be sorted; the candidates are.

Three questions prepare such a solution. What is the smallest and largest value the answer could have? Why can a yes never be followed by a no? How is one candidate checked, and at what cost? If there are $R$ candidates and a check costs $O(n)$, the total is $O(n\log R)$.

*Koko eating bananas.* There are piles of $p_1,\dots,p_n$ bananas and $h$ hours. At speed $s$, meaning $s$ bananas per hour, pile $i$ takes $\lceil p_i/s\rceil$ hours. Find the smallest speed that finishes in time. A speed $s$ is feasible when the hours of all piles fit:

```math
\sum_{i=1}^{n}\Big\lceil\frac{p_i}{s}\Big\rceil\le h.
```

Eating faster never makes a pile take longer, so a feasible speed stays feasible when it is increased. We can therefore search among the speeds from 1 to the largest pile. Each check adds $n$ numbers, so the time is $O(n\log\max_ip_i)$.

In the story, Koko eats from one pile per hour and does not start another pile in the same hour. $\lceil z\rceil$ means rounding $z$ up to the next integer. With piles 3, 6, 7 and 11 and 8 hours, speed 3 needs $1+2+3+4=10$ hours, which is too slow, and speed 4 needs $1+2+2+3=8$. The answer is 4. Eating faster than the largest pile gains nothing, since each pile takes at least an hour, which gives the upper end of the range. In integer code, $\lceil p/s\rceil$ is `(p + s - 1) // s`.

*Ship packages within $`D`$ days.* Weights in order, capacity $c$: greedily fill each day until the next package does not fit; feasible if the number of days is at most $D$. Monotone in $c$; search in $[\max w,\sum w]$. The greedy check is correct because loading as much as possible each day never increases the number of days (an exchange argument, Chapter 121).

Why is loading as much as possible safe? Compare the greedy plan with any other plan of the same capacity. After day 1 the greedy plan has shipped at least as many packages. After day 2 this is still so, because the greedy plan starts from the same place or further on, and again takes everything that fits. Repeating the step for each day, greedy is never behind, so it never needs more days. For weights 1 to 10 and 5 days, capacity 15 gives the days $1+2+3+4+5$, $6+7$, 8, 9 and 10. Capacity 14 gives $1+2+3+4$, $5+6$, 7, 8, 9 and 10, which is six days. The answer is therefore 15. The lower end of the range is the heaviest package, since a smaller ship could never carry it.

*Split array largest sum* (split into $k$ contiguous parts minimizing the largest part sum) is the same problem with $k=D$.

*Maximize the minimum distance.* Place $k$ objects on some of the given positions so that the smallest gap between two objects is as large as possible. Turn it into a yes-or-no question: can we place $k$ objects with every gap at least $d$? To check one $d$, put the first object at the first position, and put each next object at the first position that is at least $d$ further on. Placing objects as early as possible leaves the most room for the later ones, so if this fails, every placement fails.

Here the answers run the other way: small gaps are possible and large ones are not. For the positions 1, 2, 4, 8, 9 and three objects, gap 3 works with objects at 1, 4 and 8. Gap 4 gives 1 and 8 and then nothing. So the answers for gaps 1, 2, 3, 4 are yes, yes, yes, no, and we want the last yes. Searching for the first no with the usual code and subtracting one avoids writing a second version of binary search with new boundary rules.

*The $`k`$-th smallest in a multiplication table* or *in a sorted matrix*: binary search on the value $v$, counting elements at most $v$ in $O(m)$ per step; the smallest $v$ with count at least $k$ is the answer (it is always an element of the table, because the count changes only at element values).

In the $3\times3$ multiplication table, the values in order are 1, 2, 2, 3, 3, 4, 6, 6, 9. Row $i$ contains $i,2i,3i$, so it has $\min(3,\lfloor v/i\rfloor)$ values at most $v$. For $v=3$ the count is $3+1+1=5$, and for $v=2$ it is $2+1+0=3$. The fifth smallest is therefore 3: it is the first value with at least five elements at or below it. The search may propose numbers that are not in the table, such as 5. That does no harm, because the count for 5 equals the count for 4, so 5 can never be the *first* value to reach a given count.

*Real-valued answers.* Sometimes the answer is a real number, for example the largest average of a subarray of length at least $k$ (Chapter 111). There is then no "next candidate" `mid + 1`. Set `lo = mid` or `hi = mid` and stop when the interval is short enough. Every step halves the interval, so an interval of length 1 has length $2^{-50}\approx10^{-15}$ after 50 steps, about the precision of ordinary floating-point numbers near 1. Running a fixed number of steps, such as 100, is safer than looping until `hi - lo` is below a tolerance. If the tolerance is finer than the spacing between neighboring floating-point numbers, `mid` becomes equal to one of the endpoints and the loop never ends.

The recognition clue for binary search on the answer: "minimize the maximum" or "maximize the minimum", a numeric answer in a bounded range, and a condition that is easy to check for a given candidate but hard to optimize directly.

**The median of two sorted arrays** in $O(\log\min(m,n))$ is a well-known hard problem of this family. The median splits all elements into a left half and a right half. We search for that split without merging.

Suppose the left half takes the first $i$ elements of $A$. Its total size is fixed at $\lfloor(m+n+1)/2\rfloor$, so it must take the first $j=\lfloor(m+n+1)/2\rfloor-i$ elements of $B$. Only one number, $i$, is unknown. The split is right when nothing on the left is larger than something on the right. Inside each array this is already true because the arrays are sorted, so only two cross-comparisons remain: `A[i-1] <= B[j]` and `B[j-1] <= A[i]`. If the first fails, we took too many from $A$ and $i$ must decrease. If the second fails, we took too few and $i$ must increase. That is a binary search on $i$.

Take $A=[1,3,8]$ and $B=[7,9,10,11]$. The left half has $\lfloor8/2\rfloor=4$ elements. Try $i=1$, $j=3$: `B[2] = 10` is larger than `A[1] = 3`, so take more from $A$. Try $i=2$, $j=2$: `B[1] = 9` is larger than `A[2] = 8`, so take more. Try $i=3$, $j=1$: `A[2] = 8 <= B[1] = 9`, and $A$ has no element on the right, which we treat as $+\infty$. The left half is $\lbrace1,3,8,7\rbrace$. The total number of elements is odd, so the median is the largest of the left half, 8. For an even total, it is the average of the largest on the left and the smallest on the right. Search over the shorter array, so that $j$ can never be negative or too large.

### Two binary searches with different answers

A rectangular matrix whose row-major sequence is sorted can be searched without constructing that sequence. If there are $c$ columns, index $i$ in the imagined sequence maps to row $i\mathbin{//}c$ and column $i\bmod c$. This works when each row is sorted and the last value of a row is at most the first of the next. Sorting rows and columns independently does not guarantee that condition. For instance, rows $(1,4)$ and $(2,5)$ are sorted in both directions but flatten to $(1,4,2,5)$. Use the staircase method below for that weaker contract.

To compute the floor of a nonnegative integer's square root, find the largest $m$ such that $m^2\le n$. Every integer between zero and a feasible $m$ is feasible. Start with zero as a known feasible left boundary and $n+1$ as an infeasible right boundary, then cut the interval at its midpoint. Testing $m\le n\mathbin{//}m$ for positive $m$ avoids overflow in a fixed-width multiplication. Here the loop never tests zero, because it stops when the boundaries are adjacent.

For $n=30$ the boundaries begin at 0 (feasible) and 31 (infeasible). The middle 15 is infeasible, 7 is infeasible since $49>30$, 3 is feasible, and 5 is feasible since $25\le30$. Then 6 is infeasible, the boundaries are 5 and 6, and the answer is 5. This variant uses a different convention from `first_true`: the left end is always a yes and the right end always a no. Either convention is fine; mixing the updates of one with the loop condition of the other is what causes errors.

```python
def search_flattened(matrix, target):
    if not matrix or not matrix[0]:
        return False
    rows, cols = len(matrix), len(matrix[0])
    left, right = 0, rows * cols
    while left < right:
        middle = (left + right) // 2
        row, col = divmod(middle, cols)
        value = matrix[row][col]
        if value == target:
            return True
        if value < target:
            left = middle + 1
        else:
            right = middle
    return False

def floor_square_root(n):
    if n < 0:
        raise ValueError("the radicand must be nonnegative")
    left, right = 0, n + 1
    while right - left > 1:
        middle = (left + right) // 2
        if middle <= n // middle:
            left = middle
        else:
            right = middle
    return left

assert search_flattened([[1, 3, 5], [6, 8, 10]], 6)
assert not search_flattened([[1, 3, 5], [6, 8, 10]], 7)
assert not search_flattened([], 1)
import math
for value in (*range(100), 10**30 - 1, 10**30, 10**30 + 1):
    assert floor_square_root(value) == math.isqrt(value)
```

The matrix search uses $O(\log(rc))$ comparisons for $r$ rows and $c$ columns. The square-root search takes $O(\log(n+1))$ steps for positive $n$. In an arbitrary-precision language, the arithmetic at each step also depends on the number of bits.

### Search a matrix whose rows and columns are sorted

Consider rows $[1,4,7]$, $[2,5,9]$ and $[3,6,12]$. Each row and each column is nondecreasing. Reading rows end to end gives a 7 followed by a 2. That order is unsuitable for a single binary search over the flattened positions.

Begin at the top-right cell. At any step, the remaining candidates are the rows at or below your current row and the columns at or left of your current column. If the current cell is too large, all remaining cells below it in that column are at least as large. Move left and discard the column. If the current cell is too small, the rest of that row in the remaining rectangle is at most that value. Move down and discard the row.

For target 6, the comparisons visit 7, then 4, then 5, then 6. With $m$ rows and $n$ columns, every unsuccessful comparison removes one row or column, so there are at most $m+n-1$ comparisons on a nonempty matrix. The method uses constant extra space and permits duplicate values. The code assumes a rectangular matrix with the stated ordering.

```python
def staircase_position(matrix, target):
    if not matrix or not matrix[0]:
        return None
    row, col = 0, len(matrix[0]) - 1
    while row < len(matrix) and col >= 0:
        value = matrix[row][col]
        if value == target:
            return row, col
        if value > target:
            col -= 1
        else:
            row += 1
    return None

matrix_example = [[1, 4, 7], [2, 5, 9], [3, 6, 12]]
assert staircase_position(matrix_example, 6) == (2, 1)
assert staircase_position(matrix_example, 8) is None
assert staircase_position([[2, 2]], 2) == (0, 1)
assert staircase_position([], 6) is None
```

## Sorting algorithms

Sorting arranges elements in non-decreasing order of a **key**, the quantity used for comparison. Sorting students by grade uses the grade as the key and carries the name along. Two properties matter beyond speed.

A sort is **stable** if elements with equal keys keep their input order. Suppose the list is (Ana, 8), (Bo, 7), (Cy, 8), already ordered by name. A stable sort by grade gives Bo, Ana, Cy: Ana still precedes Cy. An unstable one might give Bo, Cy, Ana. Stability lets us sort by several keys in turn: sort by the less important key first, then stably by the more important one. In Python the same result usually comes from one sort with a tuple key, such as `key=lambda s: (-s.grade, s.name)` for grade from high to low and then name.

A sort is **in place** if it uses $O(1)$ (or $`O(\log n)`$) extra memory instead of building a second array. In the table, $n$ is the number of elements, $k$ the number of possible key values, $d$ the number of digits and $b$ the number base; every entry is an order of growth.

| Algorithm | Best | Average | Worst | Extra space | Stable |
|---|---|---|---|---|---|
| Selection sort | $n^2$ | $n^2$ | $n^2$ | $1$ | no |
| Insertion sort | $n$ | $n^2$ | $n^2$ | $1$ | yes |
| Bubble sort | $n$ | $n^2$ | $n^2$ | $1$ | yes |
| Merge sort | $n\log n$ | $n\log n$ | $n\log n$ | $n$ | yes |
| Quicksort (random pivot) | $n\log n$ | $n\log n$ | $n^2$ (unlikely) | $\log n$ | no |
| Heapsort | $n\log n$ | $n\log n$ | $n\log n$ | $1$ | no |
| Counting sort | $n+k$ | $n+k$ | $n+k$ | $n+k$ | yes |
| Radix sort (LSD) | $d(n+b)$ | $d(n+b)$ | $d(n+b)$ | $n+b$ | yes |
| Timsort (Python) | $n$ | $n\log n$ | $n\log n$ | $n$ | yes |

**Selection sort** finds the smallest element and swaps it to position 0, then finds the smallest of the rest and swaps it to position 1, and so on. After $i$ steps, the first $i$ positions hold the $i$ smallest elements in order, and they are never touched again. The first step makes $n-1$ comparisons, the next $n-2$, down to 1. The total is $n(n-1)/2$, which is $\Theta(n^2)$ even if the list is already sorted. It makes at most $n-1$ swaps, however, which can matter when moving an element is expensive.

On $[4,1,3,1]$ it swaps the 4 with the first 1, giving $[1,4,3,1]$, then the 4 with the other 1, giving $[1,1,3,4]$. The third step finds the 3 already in place. The number of comparisons is $3+2+1=6$, whatever the input. It is not stable because the long-distance swap can carry an element past an equal one: in $[2_a,2_b,1]$ the first swap moves $`2_a`$ behind $`2_b`$.

**Insertion sort** keeps the beginning of the list sorted. It takes the next element, shifts the larger elements of the sorted part one place to the right, and puts the element into the gap. After $i$ steps, the first $i$ elements are in sorted order among themselves, although later insertions may still move them.

This is how most people sort playing cards in the hand. On $[4,1,3,1]$: insert 1 before 4, giving $[1,4,3,1]$; insert 3 between them, giving $[1,3,4,1]$; insert the last 1 after the first, giving $[1,1,3,4]$. The numbers of shifts were 1, 1 and 2, four in total. The inversions of the input are the pairs (4,1), (4,3), (4,1) and (3,1), also four. This is no accident: every shift moves one larger element past the smaller one being inserted and so repairs exactly one inversion.

A pair of elements in the wrong order, the larger before the smaller, is called an **inversion**. If the list has $I$ inversions, insertion sort takes $\Theta(n+I)$ time: $n$ for looking at each element once, and one shift per inversion. A sorted list has $I=0$, so the time is linear. A reversed list has every pair inverted, $I=n(n-1)/2$, so the time is quadratic. Lists that are almost sorted are therefore cheap. The method also has very little overhead per step, which is why many library sorts switch to it for pieces of a few dozen elements.

**Bubble sort** walks through the list and swaps two neighbors whenever they are in the wrong order. On $[4,1,3,1]$ the first pass moves the 4 to the end: $[1,4,3,1]$, $[1,3,4,1]$, $[1,3,1,4]$. In general, pass number $i$ puts the $i$-th largest element in its final place. If a pass makes no swap, all neighbors are in order, the list is sorted, and we can stop. The method is rarely used in practice, but the stopping rule is a common question.

**Merge sort** cuts the array into two halves, sorts each half by the same method, and merges the two sorted halves. A list of one element is already sorted, and that is where the recursion stops. With $T(n)$ for the time on $n$ elements, there are two problems of half the size and a merge that takes linear time, so $T(n)=2T(n/2)+\Theta(n)$, which gives $\Theta(n\log n)$ on every input.

The important step is merging two sorted lists. Take $[2,5,8]$ and $[1,3,9]$. Compare the two front elements, move the smaller one to the output, and repeat: 1, 2, 3, 5, 8, 9. Each comparison outputs one element, so merging costs at most the total length. A front element is the smallest of its own list, so the smaller of the two fronts is the smallest of everything left, which is why the output is sorted.

To see the total cost, imagine 8 elements. They split into two lists of 4, four of 2, and eight of 1. Building the four lists of 2 handles all 8 elements once, building the two lists of 4 handles all 8 again, and the last merge again. That is $\log_2 8=3$ levels with $n$ work each, which gives $n\log_2n$. The merge above also counts the inversions between the two lists. When 1 is output, three elements (2, 5, 8) remain on the left, and all are larger, which gives 3 inversions. When 3 is output, 5 and 8 remain, which gives 2. The output of 9 adds none. The total is 5.

Three facts about merge sort come up often. It is stable if a tie takes the element from the left half first. It needs $O(n)$ extra memory for the merged output when the data are in an array, although a linked list can be merged by changing links alone (Chapter 112). And merging reads its inputs from front to back, so it works for data that do not fit in memory. This is **external sorting**: read a piece that fits, sort it, write it to disk, and at the end merge all sorted pieces, reading only the front of each. A heap finds the smallest of many fronts quickly (Chapter 115).

**Quicksort** picks one element, the **pivot**. It moves the smaller elements to the left of the pivot and the larger ones to the right. This step is called **partitioning**. Then it sorts the two sides by the same method.

Merge sort does its work after the recursive calls and quicksort does it before. With pivot 4, the array $[5,2,8,4,1]$ becomes the smaller elements $[2,1]$, the pivot 4, and the larger ones $[5,8]$. The pivot is now in its final place, and the two sides never need to be compared with each other again. When the parts are sorted, the entire array is sorted, with no merging.

Everything depends on how even the split is. If each pivot falls near the middle, there are about $\log_2n$ levels, as in merge sort. If each pivot is the smallest element, the parts have sizes $0$ and $n-1$, and the total number of comparisons is $(n-1)+(n-2)+\cdots+1=n(n-1)/2$. A random pivot does not make bad splits impossible, but no fixed input can cause them systematically.

Lomuto's partition on $[5,2,8,1,4]$, with the last element 4 as pivot, scans from the left and keeps a boundary after the elements known to be smaller. The 5 is not smaller. The 2 is, so it is swapped with the 5: $[2,5,8,1,4]$. The 8 is not. The 1 is, so it is swapped with the 5 just after the boundary: $[2,1,8,5,4]$. Finally the pivot is swapped with the first element after the boundary: $[2,1,4,5,8]$.

**Hoare's partition** works from both ends instead. Take the same list $[5,2,8,1,4]$ with the first element 5 as pivot. An index from the left stops at an element that is at least 5, and one from the right stops at an element that is at most 5. They stop at the 5 and the 4, which are swapped: $[4,2,8,1,5]$. They continue and stop at the 8 and the 1, which are swapped: $[4,2,1,8,5]$. Now the indices cross, and the two sides are $[4,2,1]$ and $[8,5]$. It usually makes fewer swaps than Lomuto's method. The price is that the pivot is not necessarily in its final place afterwards, so the recursion must include all elements of both sides. Getting these boundaries wrong is the usual bug, so Lomuto's version is easier to write under pressure.

Two protections are used in practice. The first concerns memory. With very uneven splits, the recursion can become $n$ calls deep. If the code calls itself only for the *smaller* side and handles the larger side in a loop, each nested call has at most half as many elements as its caller, so at most about $\log_2n$ calls are open at once. The second concerns time. **Introsort**, used by common C++ implementations of `std::sort`, counts the depth of the recursion. If the depth passes a limit of about $2\log_2n$, the pivots have been bad, and it finishes with heapsort, which never needs more than $O(n\log n)$.

**Heapsort** uses a max-heap, a way of arranging the array so that the largest element is always at the front (Chapter 115). Swap the front element with the last one, and the largest is in its final place. Restore the heap among the remaining elements, which takes $O(\log n)$, and repeat. Building the first heap takes $O(n)$ and the $n$ repetitions take $O(n\log n)$, on every input and without a second array. It is not stable. In practice it is usually slower than quicksort, because restoring the heap jumps between distant positions, while partitioning reads neighbors one after another.

**The comparison lower bound.** Merge sort needs about $n\log_2n$ comparisons. Could another method need far fewer? Not if it learns about the elements only by comparing two of them at a time. Every such method makes at least $\log_2n!$ comparisons on some input, and this number grows like $n\log n$.

Consider three different numbers. They can be in $3!=6$ orders, and the algorithm must behave differently for each. One comparison has two outcomes, so two comparisons separate at most $2\cdot2=4$ cases, fewer than 6. Three comparisons are needed in the worst case. In general, $h$ comparisons separate at most $2^h$ cases, so $2^h\ge n!$, that is, $h\ge\log_2n!$. To see that this is about $n\log_2n$, note that the largest $n/2$ factors of $n!=1\cdot2\cdots n$ are each at least $n/2$. Therefore $n!\ge(n/2)^{n/2}$ and $\log_2n!\ge\frac n2\log_2\frac n2$. In the other direction, $n!\le n^n$ gives at most $n\log_2n$.

**Sorting without comparisons.** The bound does not apply to a method that looks at the values themselves. There are three classical ones.

**Counting sort** is for integers between 0 and $k-1$. Count how often each value occurs. The counts say where each group must go in the output, and one more pass puts the elements there. The time is $O(n+k)$: $n$ for reading the elements and $k$ for the array of counts. This is linear if $k$ is not much larger than $n$. It would be a poor choice for sorting ten numbers of nine digits, because $k$ would be a billion.

Sort the items $(2,a),(0,b),(2,c),(1,d)$ by their number. The counts of 0, 1 and 2 are 1, 1 and 2. Their running totals are 1, 2 and 4, which say where each group *ends*: the 0s fill output position 0, the 1s position 1, and the 2s positions 2 and 3. Read the input from the end. The item $(1,d)$ goes to position 1, $(2,c)$ to position 3, $(0,b)$ to position 0, and $(2,a)$ to position 2. The output is $b,d,a,c$, and $a$ still precedes $c$. No two items were ever compared.

**Radix sort** handles large numbers by sorting them one digit at a time, starting with the last digit, and using counting sort for each digit. Take 31, 12, 21, 32. Sorting by the last digit gives 31, 21, 12, 32. Sorting stably by the first digit gives 12, 21, 31, 32. In the second pass, 31 and 32 have the same digit 3, and they are in the right order only because stability preserved the order made by the first pass. If the numbers have $d$ digits and each digit has $b$ possible values, there are $d$ passes of cost $n+b$, in total $O(d(n+b))$. The digits do not have to be decimal. A 32-bit integer can be read as two digits of 16 bits, so $d=2$ passes with $b=2^{16}=65{,}536$ are enough.

**Bucket sort** is for real numbers spread evenly over a range such as 0 to 1. Make $n$ buckets, where bucket $j$ takes the numbers from $j/n$ to $(j+1)/n$. Each bucket then receives about one number, so sorting inside the buckets is cheap, and the total is $O(n)$ on average. For 0.42, 0.11, 0.87 and 0.13 with four buckets, the buckets hold $[0.11,0.13]$, $[0.42]$, nothing, and $[0.87]$, and reading them in order gives the sorted list. If all numbers fall into one bucket, the advantage is lost.

**Python's sort** is called Timsort (Chapter 106). Real data often contain stretches that are already in order. Timsort finds these stretches, called **runs**, and merges them as merge sort does. The list $[1,4,9,2,3,7]$ consists of two runs, $[1,4,9]$ and $[2,3,7]$. A sorted list is a single run, so nothing needs merging, and the time is $O(n)$. In the worst case it is $O(n\log n)$. (Very short runs are first extended with insertion sort, so a list of six elements would in fact not be split.) Timsort is stable. In an interview, use the built-in sort unless you are asked to write one, and state its cost and that it is stable.

**Custom orders.** Some problems need a comparison that is not a simple key. For the *largest number formed by concatenating numbers*, take 3 and 30. Joining them gives 330 or 303, so 3 must come first, although 30 is the larger number. The rule is: put $a$ before $b$ if the string $ab$ is larger than $ba$. In Python, `functools.cmp_to_key` turns such a two-argument comparison into something `sorted` accepts.

A comparison rule is safe only if it is consistent: if $a$ goes before $b$ and $b$ before $c$, then $a$ must go before $c$ (**transitivity**). Otherwise the sorted order is not even defined. Here we can prove it. Write $|a|$ for the number of digits of $a$. As a number, $ab$ equals $a\cdot10^{|b|}+b$, and $ba$ equals $b\cdot10^{|a|}+a$. Then $ab>ba$ means

```math
a\cdot10^{|b|}+b>b\cdot10^{|a|}+a
\iff a\thinspace(10^{|b|}-1)>b\thinspace(10^{|a|}-1)
\iff \frac{a}{10^{|a|}-1}>\frac{b}{10^{|b|}-1}.
```

The first step moves all terms with $a$ to the left and those with $b$ to the right. The second divides both sides by the positive number $(10^{|a|}-1)(10^{|b|}-1)$. In the last form each string has its own number, for example $3/9\approx0.333$ and $30/99\approx0.303$, and ordering by a number is always transitive.

### Wiggle sort

Rearrange an array so that $a_0\le a_1\ge a_2\le a_3\ge\cdots$. Sorting first and swapping neighbours works in $O(n\log n)$, but a single pass is enough. Go from left to right. At an odd index the element should be at least its predecessor, and at an even index at most its predecessor. If the rule fails, swap the two.

The question is whether a swap can destroy the previous pair. Suppose the array so far ends with $x\le y$, as it should at an odd index, and the next element $z$ should satisfy $z\le y$ but is larger. After swapping, the end is $x,z,y$. Now $z>y\ge x$, so the previous relation $x\le z$ still holds. The other case is the same with all signs reversed. For $[3,5,2,1,6,4]$: 3, 5 is fine; 5, 2 is fine; 2, 1 should go up, so swap to $[3,5,1,2,6,4]$; 2, 6 should go down, so swap to $[3,5,1,6,2,4]$; 2, 4 is fine.

A harder version asks for strict inequalities, $a_0< a_1>a_2< \cdots$, and promises that a solution exists. The one-pass method then fails, because equal neighbours cannot be repaired by a swap. Sort the array, cut it into a smaller and a larger half (the smaller half gets the extra element when $n$ is odd), and place the smaller half on the even positions and the larger half on the odd positions, each *from its largest element to its smallest*. The reversal puts copies of the middle value as far from each other as possible. For $[1,5,1,1,6,4]$ the halves are $1,1,1$ and $4,5,6$, and the result is $[1,6,1,5,1,4]$. For $[1,1,2,2]$, filling in increasing order also works, but for $[1,2,2,3]$ it gives $[1,2,2,3]$, which fails, and the reversed order gives $[2,3,1,2]$.

```python
def wiggle(nums):
    a = list(nums)
    for i in range(1, len(a)):
        wrong = a[i] < a[i - 1] if i % 2 == 1 else a[i] > a[i - 1]
        if wrong:
            a[i], a[i - 1] = a[i - 1], a[i]
    return a

def wiggle_strict(nums):
    s, half = sorted(nums), (len(nums) + 1) // 2
    a = [None] * len(s)
    a[0::2] = s[:half][::-1]
    a[1::2] = s[half:][::-1]
    return a

def is_wiggle(a, strict=False):
    pairs = [(x, y) if i % 2 == 0 else (y, x) for i, (x, y) in enumerate(zip(a, a[1:]))]
    return all(x < y if strict else x <= y for x, y in pairs)

from itertools import permutations as _wperm, product as _wprod
for n in range(7):
    for a in _wprod(range(3), repeat=n):
        assert is_wiggle(wiggle(a)) and sorted(wiggle(a)) == sorted(a)
        if n <= 6 and tuple(sorted(a)) == a and any(is_wiggle(p, True) for p in _wperm(a)):
            assert is_wiggle(wiggle_strict(a), True)
```

The check covers every array of up to six values from 0, 1 and 2, and compares the strict version with a search over all permutations that decides whether a solution exists.

### An independent check for bubble sort

After one left-to-right pass of adjacent swaps, the largest remaining value is at the right boundary. To see it, follow that value from the first time a comparison reaches it. Every subsequent comparison in that pass moves it right or leaves an equal largest value in its place. The next pass can ignore the final position. A pass with no swaps certifies that every adjacent pair in the active range is ordered.

```python
def bubble_sort_example(values):
    result = list(values)
    for stop in range(len(result) - 1, 0, -1):
        swapped = False
        for i in range(stop):
            if result[i] > result[i + 1]:
                result[i], result[i + 1] = result[i + 1], result[i]
                swapped = True
        if not swapped:
            break
    return result

for values in ([], [4], [2, 2, 1], [-1, 0, 3], [3, 2, 1]):
    assert bubble_sort_example(values) == sorted(values)
```

## Selection

Finding the $k$-th smallest element does not require sorting everything. **Quickselect** partitions around a random pivot, as quicksort does. After that we know how many elements are smaller than the pivot, and so we know which side contains the element we want. We continue only in that side. The expected time is $O(n)$. If the pivots are always bad, the time is $O(n^2)$, but with random pivots this is extremely unlikely on long lists.

Interviewers often ask for the $k$-th *largest* element. If positions are counted from 0, the largest is at position $n-1$ of the sorted order and the $k$-th largest at position $n-k$. The alternative is a heap that keeps the $k$ largest elements seen so far, with time $O(n\log k)$ (Chapter 115). It is the better choice when the elements arrive one at a time, because it does not need to hold all of them.

Find the third smallest element of $[7,2,9,4,1]$. With pivot 4 the parts are $[2,1]$, 4, $[7,9]$. Two elements are smaller than 4, so 4 is itself the third smallest, and we stop. Had we wanted the fourth smallest, we would continue in $[7,9]$ and look for its first smallest, because three elements (2, 1 and 4) have been set aside. Forgetting this adjustment of the rank is the usual bug when the parts are copied into new lists. When partitioning in place, compare absolute positions and no adjustment is needed.

Why linear and not $n\log n$? Sorting continues in *both* parts, so each level costs about $n$. Selection continues in one part. If each split were exactly in half, the cost would be $n+n/2+n/4+\cdots$, which is less than $2n$. Random splits are less even, and the constant is larger, but the sizes still shrink by a constant factor on average, so the sum still behaves like a geometric series.

**Median of medians** answers the follow-up question "can you *guarantee* linear time?". The idea is to choose a pivot that cannot be bad. Split the elements into groups of five. Sort each group and take its middle element. Then find the median of these $n/5$ middle elements, by calling the same selection method on them, and use it as the pivot. At least about $3n/10$ of the elements lie on each side of this pivot, so at most about $7n/10$ remain after the partition. With $T(n)$ for the time,

```math
T(n)\le\underbrace{T(n/5)}_{\text{find the pivot}}+\underbrace{T(7n/10)}_{\text{continue in one side}}+\underbrace{O(n)}_{\text{groups and partition}}.
```

The next two paragraphs explain where $3n/10$ comes from and why the sum is linear. The constant hidden in $O(n)$ is large, so random pivots are preferred in practice.

Where does $3n/10$ come from? Picture 25 elements in five groups of five, each sorted, and the groups ordered by their medians. The pivot is the third of the five medians. The first two groups have medians no larger than it, and in each of those groups the two elements below the median are no larger either. Together with the pivot's own group, that is $3\cdot3=9$ elements at most the pivot, and by symmetry 9 at least the pivot. In general half of the $n/5$ groups contribute three elements each, which gives $3\cdot n/10$. So at most $7n/10$ elements go into the next call.

Why is the total linear? One call does $cn$ work and passes on two problems whose sizes sum to $n/5+7n/10=9n/10$. The next level therefore does at most $0.9\thinspace cn$, the following $0.81\thinspace cn$, and so on. The sum $cn(1+0.9+0.81+\cdots)$ equals $cn/(1-0.9)=10cn$.

**Three-way partitioning (Dutch national flag).** Rearrange a list so that the elements smaller than the pivot come first, then those equal to it, then the larger ones, in a single pass. Three indices divide the list into four regions. Everything before `lt` is smaller than the pivot. From `lt` up to just before `i`, everything is equal to it. From `i` up to just before `gt`, nothing has been examined yet. From `gt` on, everything is larger.

Look at the first unexamined element `a[i]`. If it equals the pivot, it is already in the right region, so advance `i`. If it is smaller, swap it with `a[lt]` and advance both `lt` and `i`. If it is larger, swap it with `a[gt - 1]` and reduce `gt` by one, but leave `i` where it is, because the element that came from the right has not been examined. With 1 as the pivot, this sorts a list of 0s, 1s and 2s, a question known as "sort colors". In quicksort and quickselect, it sets all copies of the pivot aside at once, which helps when many elements are equal.

Sort $[2,0,2,1,0]$ with 1 as the pivot. The indices start at `lt = 0`, `i = 0`, `gt = 5`.

| `lt` | `i` | `gt` | `a[i]` | action | array afterwards |
|---|---|---|---|---|---|
| 0 | 0 | 5 | 2 | swap with position 4, shrink `gt` | [0, 0, 2, 1, 2] |
| 0 | 0 | 4 | 0 | swap with `lt`, advance both | [0, 0, 2, 1, 2] |
| 1 | 1 | 4 | 0 | swap with `lt`, advance both | [0, 0, 2, 1, 2] |
| 2 | 2 | 4 | 2 | swap with position 3, shrink `gt` | [0, 0, 1, 2, 2] |
| 2 | 2 | 3 | 1 | advance `i` | [0, 0, 1, 2, 2] |

After the first swap, position 0 holds a 0 that came from the unexamined end. Advancing `i` at that moment would have skipped it. A swap with `lt` is different: the element that comes back was already examined, so advancing is safe. Each step either advances `i` or shrinks `gt`, so there are exactly $n$ steps.

## Intervals

An interval problem involves a set of ranges $[s_i,e_i]$, such as meetings with a start and an end. Two intervals overlap when each starts before the other ends. In a sorted-by-start list, take an interval $i$ and a later one $k$ that it overlaps. Any interval $j$ between them starts no later than $k$ does, so it also starts before $i$ ends, and it overlaps $i$ too. Overlaps therefore appear next to each other, and a single scan suffices.

The first question to settle (Exercise 105.4) is whether touching intervals, such as $[1,2]$ and $[2,3]$, overlap. For meetings they usually do not, since one ends as the other begins. For blocked calendar days they do. The answer decides `<` versus `<=` in every comparison.

**Merge intervals.** Sort by start and keep a list of merged intervals. If the next interval starts at or before the end of the last merged one, they belong together, and the end becomes the *larger* of the two ends. Otherwise start a new merged interval. For $[1,4]$, $[2,3]$, $[5,8]$, $[7,9]$: $[2,3]$ starts before 4, and the end stays $\max(4,3)=4$. Then 5 is after 4, so a new interval starts, and $[7,9]$ extends it to $[5,9]$. The result is $[1,4],[5,9]$. Taking the later interval's end without the maximum would have shortened the first block to $[1,3]$.

Why compare only with the last merged interval? All earlier merged intervals end before the last one starts, and the new interval starts no earlier than the last one, so it cannot reach back to them. Sorting costs $O(n\log n)$ and the scan $O(n)$.

**Insert interval.** A list of intervals is sorted and no two overlap. Add one more and merge where necessary. The list falls into three parts: intervals that end before the new one starts, intervals that overlap it, and intervals that start after it ends. Copy the first part. For each interval of the second part, let the new interval grow to cover it, by taking the smaller start and the larger end. Then output the new interval and copy the third part. Each interval is looked at once, so the time is $O(n)$.

Insert $[4,8]$ into $[1,2],[3,5],[6,7],[9,10]$. The first interval ends before 4 and is copied. The next two overlap the new one, which grows to $[3,8]$. The last starts after 8 and is copied. The result is $[1,2],[3,8],[9,10]$.

**Interval list intersections.** Two lists are given, each sorted and without overlaps, and we want all the parts that they have in common. Keep one pointer in each list. Two intervals $[s_1,e_1]$ and $[s_2,e_2]$ have in common everything from the later start to the earlier end, $[\max(s_1,s_2),\min(e_1,e_2)]$. If that start is after that end, they have nothing in common. Then move the pointer of the interval that ends first.

For $[1,5],[8,12]$ and $[2,3],[4,10]$, the pairs give $[2,3]$, then $[4,5]$, then $[8,10]$. After the first pair we drop $[2,3]$, which ends first. This is safe because every later interval of the other list starts after 5, so nothing else can meet $[2,3]$.

**Non-overlapping intervals.** Remove as few intervals as possible so that the rest do not overlap. Removing the fewest is the same as keeping the most, and the second form is easier to think about. Sort the intervals by their **end**. Go through them, and keep an interval if it starts at or after the end of the last one kept. An interval that ends early leaves the most room for the others. For $[1,2],[2,3],[1,3],[3,4]$, already sorted by end, we keep $[1,2]$ and $[2,3]$, reject $[1,3]$ because it starts before 3, and keep $[3,4]$. One interval is removed.

*Minimum arrows to burst balloons* uses the same idea. Each balloon is an interval, and an arrow shot at position $x$ bursts every balloon that contains $x$. The balloon that ends first must be hit by some arrow. Shooting at its end is the best place, because every other balloon that contains any point of it also contains its end. Remove the burst balloons and repeat.

Two small cases show why the other orders fail. Sorting by start would choose $[1,10]$ first and lose both $[2,3]$ and $[4,5]$. Sorting by length would choose $[4,6]$ among $[1,5],[4,6],[5,9]$ and lose the other two, which are compatible when touching is allowed. Choosing the earliest end works because, whatever else an optimal plan contains, its first interval can be exchanged for the one that ends earliest: that one ends no later, so it conflicts with nothing that follows. Repeating the exchange for the rest turns the optimal plan into the greedy one without losing an interval.

**Meeting rooms.** Can one person attend all meetings? Sort them by start. If any two overlap, then two neighbors in this order overlap, so comparing neighbors is enough.

How many rooms are needed for all meetings (*Meeting Rooms II*)? The answer is the largest number of meetings in progress at the same moment. One way to find it is a min-heap with the end times of the meetings in progress (Chapter 115). The other is a **sweep line**. Imagine moving through the day from left to right with a counter. Add 1 when a meeting starts and subtract 1 when one ends. The largest value of the counter is the answer. If a room is free again at the moment a meeting ends, an end must be processed before a start at the same time.

Take meetings $[0,30]$, $[5,10]$, $[10,20]$ and $[15,25]$, where a room is free again at the ending time. The events in order are: start 0 (count 1), start 5 (2), end 10 (1), start 10 (2), start 15 (3), end 20 (2), end 25 (1), end 30 (0). The maximum is 3, so three rooms are needed. They are needed because three meetings really are in progress at time 15. They are enough because a new room is opened only when all opened rooms are busy. The order at equal times matters. For $[5,10]$ and $[10,20]$ alone, processing the start at 10 before the end at 10 would count two rooms, although one is enough.

**Sweep lines in general.** The same idea solves many questions about intervals. Replace every interval by two **events**, a start and an end, sort all events by position, and go through them while updating a small summary. For meeting rooms the summary is a counter. For the outline of a row of buildings, it is the collection of heights that are currently open, kept in a heap so that the tallest can be read at once (the skyline problem, Chapter 115). Between two events nothing changes, which is why it is enough to look at the events. The usual bug is the order of events at the same position. Decide first whether intervals that only touch count as overlapping, and let that decide which event comes first.

## Theory of searching, sorting and selection

The earlier sections prove the invariants and quote the costs. This section derives the costs exactly and adds the bounds that answer "can it be done faster?": the optimality of binary search and its alternatives when keys are unbounded or uniformly distributed; the exact expected comparison count of quicksort and the behaviour with equal keys; the counting argument behind median of medians; the correctness of radix sort; and what is known about sorting and selection beyond comparisons.

### Searching: optimality and two alternatives

**Binary search cannot be beaten by another method that only compares.** Suppose we look for the place to insert $x$ in a sorted list of three elements. There are four possible answers: before all of them, in either gap, or after all of them. One comparison of $x$ with an element has two outcomes, so it can separate two answers, and two comparisons can separate $2\cdot2=4$. One comparison is therefore not enough, and two are.

For $n$ elements there are $n+1$ answers, and $h$ comparisons separate at most $2^h$ of them. A correct method needs $2^h\ge n+1$, that is, $h\ge\lceil\log_2(n+1)\rceil$ in the worst case. This is exactly the number of probes we counted for binary search at the beginning of the chapter, so binary search is optimal.

**Exponential search**, also called galloping search, is for a list whose length is unknown or very large, when the answer is probably near the front. First find a range that contains the answer: look at the first element, then the second, the fourth, the eighth and so on, doubling the position until the value is at least $x$. Then run binary search between the last two positions examined.

If the answer is at position $k$, about $\log_2k$ doublings are needed to pass it. The last range is no longer than $k$, so the binary search needs about $\log_2k$ comparisons more. The total is about $2\log_2k$, and the length of the list does not appear in it. Timsort uses this method when one of the two runs it is merging keeps winning (Chapter 106).

For example, search for 13 in a very long list $1,3,5,7,9,11,13,15,\dots$. Probe the first, second, fourth and eighth elements: 1, 3, 7 and 15. The value 15 is large enough, so the answer lies between the fifth and the eighth, and a binary search over those finishes. Nothing beyond the eighth element was read, although the list could contain a billion.

**Interpolation search** uses the value of $x$ to guess where it is, as a person opens a dictionary near the end to look for "wolf". Let $a_\text{lo}$ and $a_\text{hi}$ be the values at the two ends of the current range. If the values grow evenly, $x$ should lie the same fraction of the way along the positions as it does along the values:

```math
\text{pos}=\text{lo}+\frac{x-a_\text{lo}}{a_\text{hi}-a_\text{lo}}\thinspace(\text{hi}-\text{lo}).
```

With values from 0 to 1,000 at positions 0 to 100 and $x=250$, the fraction is $\frac{250}{1000}=0.25$ and the guess is position 25.

If the keys are drawn independently and evenly from a range, the expected number of probes is only about $\log_2\log_2n$ (Yao and Yao, 1976; Perl, Itai and Avni, 1978). The reason, in outline, is that the guess among $m$ positions is wrong by about $\sqrt m$. The number of random keys below $x$ behaves like the number of heads in $m$ coin tosses, whose typical deviation from its average is of the order of $\sqrt m$. So a range of 65,536 positions shrinks to about 256, then 16, then 4, then 2. Taking a square root halves the logarithm, and $\log_2n$ can be halved only about $\log_2\log_2n$ times before it reaches 1. For $n=65{,}536$ that is $\log_216=4$.

This does not contradict the bound above, which was for methods that only compare; here we compute with the values. The weakness is uneven data. For the values $1,2,4,8,\dots,2^{n-1}$ and $x$ near the middle, the largest value is so big that the guess is always next to the left end. The range then shrinks by one position at a time, and the search takes linear time.

The formula is a proportion. If the values run from 0 to 1,000 over 100 positions and we look for 300, we expect it about 30% of the way, near position 30. The strange-looking $\log_2\log_2n$ comes from taking square roots repeatedly. With $n=2^{32}$ positions, the uncertainty goes to $2^{16}$, $2^8$, $2^4$, $2^2$ and $2$: each square root halves the exponent. The exponent is $\log_2n=32$, and it can be halved $\log_2 32=5$ times. Halving the *number* of positions instead, as binary search does, takes 32 steps.

```python
import math, random, sys

def t113_binary(a, x):
    lo, hi, probes = 0, len(a), 0
    while lo < hi:
        mid = (lo + hi) // 2
        probes += 1
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo, probes

def t113_exponential(a, x):
    probes, bound = 0, 1
    while bound <= len(a):
        probes += 1
        if a[bound - 1] >= x:
            break
        bound *= 2
    lo, hi = bound // 2, min(bound, len(a))   # the answer lies in [lo, hi]
    while lo < hi:
        mid = (lo + hi) // 2
        probes += 1
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo, probes

def t113_interpolation(a, x):
    lo, hi, probes = 0, len(a) - 1, 0
    while lo <= hi and a[lo] <= x <= a[hi]:
        probes += 1
        if a[hi] == a[lo]:
            pos = lo
        else:
            pos = lo + (x - a[lo]) * (hi - lo) // (a[hi] - a[lo])
        if a[pos] == x:
            return pos, probes
        if a[pos] < x:
            lo = pos + 1
        else:
            hi = pos - 1
    return -1, probes

t113_rng = random.Random(113)
for t113_n in (10 ** 3, 10 ** 5, 10 ** 6):
    a = sorted(t113_rng.sample(range(10 * t113_n), t113_n))
    keys = [a[t113_rng.randrange(t113_n)] for _ in range(2000)]
    worst_binary = max(t113_binary(a, x)[1] for x in keys)
    mean_interp = sum(t113_interpolation(a, x)[1] for x in keys) / len(keys)
    near = [a[t113_rng.randrange(min(32, t113_n))] for _ in range(2000)]
    mean_exp_near = sum(t113_exponential(a, x)[1] for x in near) / len(near)
    assert all(t113_exponential(a, x)[0] == t113_binary(a, x)[0] for x in keys[:200])
    print(f'n={t113_n:>8,}: binary {worst_binary} probes (ceil log2(n+1) = {math.ceil(math.log2(t113_n + 1))}); '
          f'interpolation mean {mean_interp:.2f} (log2 log2 n = {math.log2(math.log2(t113_n)):.2f}); '
          f'exponential, answer below 32: mean {mean_exp_near:.2f}')
t113_skewed = [2 ** i for i in range(60)]
print('keys 2^0..2^59, searching for 2^50: interpolation', t113_interpolation(t113_skewed, 2 ** 50)[1],
      'probes, binary', t113_binary(t113_skewed, 2 ** 50)[1], 'probes')
```

Binary search used exactly $\lceil\log_2(n+1)\rceil$ probes at worst (10, 17 and 20). Interpolation search on uniformly random keys averaged 2.9, 4.0 and 4.4 probes, tracking $\log_2\log_2n$ (3.3, 4.1 and 4.3), while on the keys $2^0,\dots,2^{59}$ it needed 51 probes to find $2^{50}$, against 6 for binary search. Exponential search for answers among the first 32 positions averaged about 8.4 probes regardless of $n$.

### Quicksort exactly

Let $C_n$ be the expected number of comparisons made by quicksort with a uniformly random pivot and a partition that compares each other element with the pivot once. The pivot's rank is uniform on $1,\dots,n$, and the two sides are then sorted independently, so

```math
C_n=n-1+\frac1n\sum_{k=1}^{n}\big(C_{k-1}+C_{n-k}\big)=n-1+\frac2n\sum_{k=0}^{n-1}C_k,\qquad C_0=0.
```

In words: the pivot is compared with the other $n-1$ elements, and then the parts of sizes $k-1$ and $n-k$ are sorted. The average runs over all $n$ ranks $k$ of the pivot. The two sums contain the same terms in opposite order, which explains the factor 2.

The sum over all smaller sizes is inconvenient, so we remove it. First multiply by $n$, and write the same equation for $n-1$:

```math
\begin{aligned}
nC_n&=n(n-1)+2\sum_{k=0}^{n-1}C_k,\\
(n-1)C_{n-1}&=(n-1)(n-2)+2\sum_{k=0}^{n-2}C_k.
\end{aligned}
```

Subtract the second line from the first. The two sums differ only in the term $2C_{n-1}$, and $n(n-1)-(n-1)(n-2)=2(n-1)$. So $nC_n-(n-1)C_{n-1}=2(n-1)+2C_{n-1}$, that is, $nC_n=(n+1)C_{n-1}+2(n-1)$. Now divide by $n(n+1)$, which gives both sides the same form:

```math
\frac{C_n}{n+1}=\frac{C_{n-1}}{n}+\frac{2(n-1)}{n(n+1)}=\frac{C_{n-1}}{n}+\frac{4}{n+1}-\frac2n,
```

The last step splits the fraction: $\frac4{n+1}-\frac2n=\frac{4n-2(n+1)}{n(n+1)}=\frac{2(n-1)}{n(n+1)}$. The quantity $C_n/(n+1)$ therefore grows by a known amount at each $n$, and we only have to add these amounts. Let $H_n=1+\frac12+\cdots+\frac1n$. Adding $\frac4{j+1}$ for $j=1,\dots,n$ gives $4(H_{n+1}-1)$, because the sum starts at $\frac12$ and not at 1. Adding $\frac2j$ gives $2H_n$. With $H_{n+1}=H_n+\frac1{n+1}$,

```math
\frac{C_n}{n+1}=4(H_{n+1}-1)-2H_n=2H_n+\frac4{n+1}-4.
```

As a check, $n=2$ gives $C_2=3\big(3+\frac43-4\big)=1$: two elements need one comparison. Multiply by $n+1$, and use the approximation $H_n\approx\ln n+0.577$ for the second form:

```math
C_n=2(n+1)H_n-4n=2n\ln n-(4-2\gamma)n+O(\log n)\approx1.386\thinspace n\log_2n-2.85n,
```

with $\gamma\approx0.577$, a number known as Euler's constant. How good is this? No comparison sort can need fewer than $\log_2n!\approx n\log_2n-1.44n$ comparisons on average, so the leading term of quicksort is about 39% above the minimum. It is still faster in practice than merge sort in many implementations, because partitioning reads the array in order and moves few elements.

The formula is an average, and it is natural to ask how far a single run can be from it. The standard deviation of the number of comparisons is about $0.65n$. For $n=1{,}000$, the average is about 10,986 and the standard deviation about 650, which is 6% of it. For $n=10^6$, it is about 2.6%. The average grows like $n\log n$ and the spread only like $n$, so long inputs are more predictable than short ones.

**Equal keys.** The analysis assumed that all elements are different. Suppose instead that they are all equal, as in $[7,7,7,7]$. Lomuto's partition moves an element to the left only if it is *smaller* than the pivot. No element is, so the left side is empty and the right side keeps three elements. The next call removes one more, and so on: $3+2+1=6$ comparisons here, and $n(n-1)/2$ in general. An input with nothing to sort is a worst case.

Hoare's partition stops on elements equal to the pivot and swaps them. The swaps look useless, but they make the two indices meet in the middle, so the split is even and the cost is $\Theta(n\log n)$. Three-way partitioning sets all four 7s aside in one pass and has nothing left to sort. If the list has only $d$ different values, each pivot removes one value completely, and the expected number of comparisons is $O(n\log d)$ (for $d\ge2$).

```python
def t113_quicksort_comparisons(a, rng):
    comparisons, stack = 0, [(0, len(a) - 1)]
    a = list(a)
    while stack:
        lo, hi = stack.pop()
        if lo >= hi:
            continue
        p = rng.randint(lo, hi)
        a[p], a[hi] = a[hi], a[p]
        pivot, i = a[hi], lo
        for j in range(lo, hi):              # Lomuto: one comparison per element
            comparisons += 1
            if a[j] < pivot:
                a[i], a[j] = a[j], a[i]
                i += 1
        a[i], a[hi] = a[hi], a[i]
        stack += [(lo, i - 1), (i + 1, hi)]
    return comparisons

def t113_exact(n):
    harmonic = sum(1 / k for k in range(1, n + 1))
    return 2 * (n + 1) * harmonic - 4 * n

for t113_n in (100, 1000, 10000):
    runs = [t113_quicksort_comparisons(t113_rng.sample(range(10 ** 7), t113_n), t113_rng) for _ in range(40)]
    mean = sum(runs) / len(runs)
    sd = (sum((r - mean) ** 2 for r in runs) / (len(runs) - 1)) ** 0.5
    print(f'n={t113_n:>6}: mean {mean:,.0f} (sd {sd:,.0f}) comparisons; 2(n+1)H_n - 4n = {t113_exact(t113_n):,.0f}; '
          f'1.386 n log2 n = {1.386 * t113_n * math.log2(t113_n):,.0f}')

def t113_three_way_comparisons(a, rng):
    comparisons, stack, a = 0, [(0, len(a) - 1)], list(a)
    while stack:
        lo, hi = stack.pop()
        if lo >= hi:
            continue
        pivot = a[rng.randint(lo, hi)]
        lt, i, gt = lo, lo, hi + 1
        while i < gt:
            comparisons += 1
            if a[i] < pivot:
                a[lt], a[i] = a[i], a[lt]; lt += 1; i += 1
            elif a[i] > pivot:
                gt -= 1; a[i], a[gt] = a[gt], a[i]
            else:
                i += 1
        stack += [(lo, lt - 1), (gt, hi)]
    return comparisons
t113_equal = [7] * 2000
print('2,000 equal keys: Lomuto', t113_quicksort_comparisons(t113_equal, t113_rng),
      'comparisons; three-way', t113_three_way_comparisons(t113_equal, t113_rng))
```

Averaged over 40 random permutations, the counts (647, 10,887 and 154,997 for $n=100$, 1,000 and 10,000) agree with $2(n+1)H_n-4n$ (648, 10,986 and 155,772) to within about one standard error of the mean (the printed standard deviation divided by $\sqrt{40}$), and are well below the $1.386\thinspace n\log_2n$ leading term alone, because the linear correction $-2.85n$ is large at these sizes. On 2,000 equal keys, Lomuto's partition made 1,999,000 comparisons, exactly $\binom{2000}{2}$, and three-way partitioning made 2,000.

### Selection: median of medians, counted

**The counting argument.** The picture with 25 elements gave 9 elements on each side of the pivot. Now do the same count for any $n$, including the rounding. Call the pivot $p$.

There are $\lceil n/5\rceil$ groups of five, where the last group may be smaller. The pivot is the median of the group medians, so at least half of the groups, $\lceil\frac12\lceil n/5\rceil\rceil$, have a median that is at least $p$. In each of these groups, the median and the two elements above it are at least $p$, which makes three elements. Two groups may contribute fewer: the last one, because it may be incomplete, and the group that contains $p$ itself. We leave both out to be safe. The number of elements that are at least $p$ is therefore at least

```math
3\Big(\Big\lceil\frac12\Big\lceil\frac n5\Big\rceil\Big\rceil-2\Big)\ge3\Big(\frac n{10}-2\Big)=\frac{3n}{10}-6.
```

By the same count from the other side, at least $\frac{3n}{10}-6$ elements are at most $p$. Whichever side we continue in, those of the other side are gone, so at most $n-(\frac{3n}{10}-6)=\frac{7n}{10}+6$ elements remain. With $cn$ for the work of forming the groups and partitioning,

The rounding makes this look heavier than it is. The main term $\frac{3n}{10}$ is the picture of the 25 elements above. The $-6$ pays for at most two groups that contribute fewer than three elements.

```math
T(n)\le T(\lceil n/5\rceil)+T(7n/10+6)+cn.
```

To show that $T(n)$ is at most a constant times $n$, guess $T(m)\le Dm$ for all smaller sizes $m$ and see which $D$ makes the guess reproduce itself. Rounding up adds at most 1, so the right side is at most

```math
D\Big(\frac n5+1\Big)+D\Big(\frac{7n}{10}+6\Big)+cn
=\frac{9}{10}Dn+7D+cn
=Dn-\Big(\frac{Dn}{10}-7D-cn\Big).
```

This is at most $Dn$ if the bracket is not negative. For $n\ge140$, $7D\le\frac{Dn}{20}$, so the bracket is at least $\frac{Dn}{20}-cn$, which is not negative once $D\ge20c$. For $n<140$ the time is bounded by a constant, and $D$ is chosen large enough to cover it too. The proof works because $\frac15+\frac7{10}=\frac9{10}$ is below one, which leaves $\frac{Dn}{10}$ to pay for everything else. With groups of three, the sizes are $\frac13$ and $\frac23$, their sum is 1, nothing is left over, and the recurrence gives $\Theta(n\log n)$ (Chapter 108's uneven split).

**How many comparisons selection needs.** The minimum needs exactly $n-1$ comparisons: every element except the minimum must lose at least once, and each comparison has one loser. For the minimum and the maximum together, two separate passes would use about $2n$, but it can be done with less. Compare the elements in pairs, which takes $n/2$ comparisons for even $n$. Only the smaller of each pair can be the minimum and only the larger can be the maximum, and each of the two searches needs $n/2-1$ more. The total is $\frac{3n}2-2$, for example 13 instead of 18 for ten elements.

The median is harder, and the exact number is not known. Every deterministic method needs slightly more than $2n$ comparisons (Dor and Zwick, 2001), and the best known one uses about $2.95n$ (Dor and Zwick, 1999). Randomness helps. Quickselect uses about $3.4n$ on average. Floyd and Rivest's method first takes a random sample, uses it to choose two pivots that lie just below and just above the median, and so discards almost everything in one pass. It needs only $1.5n$ plus lower-order terms on average. You are not expected to know these constants. What is worth remembering is that the question has a linear answer and that the best practical methods are random.

```python
def t113_select(a, k, counter):
    """k-th smallest (0-based) by median of medians; counter[0] counts comparisons."""
    if len(a) <= 5:
        counter[0] += len(a) * (len(a) - 1) // 2      # charge a full insertion sort
        return sorted(a)[k]
    medians = []
    for i in range(0, len(a), 5):
        group = a[i:i + 5]
        counter[0] += len(group) * (len(group) - 1) // 2
        medians.append(sorted(group)[len(group) // 2])
    pivot = t113_select(medians, len(medians) // 2, counter)
    counter[0] += len(a)
    lower = [x for x in a if x < pivot]
    upper = [x for x in a if x > pivot]
    assert len(lower) <= 7 * len(a) // 10 + 6 and len(upper) <= 7 * len(a) // 10 + 6
    if k < len(lower):
        return t113_select(lower, k, counter)
    if k >= len(a) - len(upper):
        return t113_select(upper, k - (len(a) - len(upper)), counter)
    return pivot

for t113_n in (10 ** 3, 10 ** 4, 10 ** 5):
    data = t113_rng.sample(range(10 ** 8), t113_n)
    counter = [0]
    assert t113_select(data, t113_n // 2, counter) == sorted(data)[t113_n // 2]
    print(f'median of medians, n={t113_n:>7,}: {counter[0] / t113_n:.1f} n comparisons')
```

The recursion-size assertion (each side at most $\frac{7n}{10}+6$) held on every call. Charging a full sort of each group of five, the implementation used 8.9, 9.5 and 9.7 comparisons per element for $n=10^3$, $10^4$ and $10^5$: linear, with a constant that explains why the deterministic algorithm is a guarantee rather than a practical choice.

### Radix sort's correctness and sorting beyond comparisons

**Why radix sort is correct.** It may look strange to begin with the *least* important digit. The claim that makes it work is this: after pass $t$, the numbers are sorted by their last $t$ digits. We show it by induction, which means that we check the first pass and then show that each pass keeps the claim true.

After the first pass, the numbers are sorted by their last digit, because that is what the pass does. Now suppose the claim holds after pass $t$, and take two numbers after pass $t+1$, which sorts by the next digit to the left. There are two cases. If the two numbers differ in that digit, the pass puts them in the order of that digit. This is right, because it is the most important of the last $t+1$ digits: 21 comes before 32 whatever the last digits are. If they agree in that digit, as 31 and 32 do, a stable pass leaves them in the order they already had. By the claim for $t$, that is the order of their last $t$ digits, which is again right. So the claim holds after pass $t+1$. After the last pass, the numbers are sorted by all their digits.

The second case shows where stability is needed. With an unstable pass, 32 could end up before 31, and nothing later would repair it.

**How fast can integers be sorted?** The bound $n\log n$ is for methods that only compare. For integers that fit into one machine word, a computer can also shift, mask and use a number as an index, each in constant time. The theoretical model with these operations is called the **word RAM**. In it, sorting $n$ integers takes $O(n\log\log n)$ time (Han, 2004) or $O(n\sqrt{\log\log n})$ expected time with randomness (Han and Thorup, 2002). Whether linear time is always possible is an open problem. These methods are of theoretical interest; in practice one uses radix sort, which is linear when the number of digits is fixed. For the interview, remember to say "for comparison sorts" whenever you state the $n\log n$ lower bound.

## Implementation laboratory

The laboratory implements the algorithms above and checks them against direct computation on random inputs, including duplicates, rotations with duplicates, touching intervals and equal keys for stability.

```python
import random, bisect, math, heapq, itertools
from functools import cmp_to_key

rng = random.Random(113)

def first_true(lo, hi, pred):
    while lo < hi:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo

for _ in range(2000):
    a = sorted(rng.randint(0, 9) for _ in range(rng.randint(0, 10)))
    x = rng.randint(-1, 10)
    assert first_true(0, len(a), lambda i: a[i] >= x) == bisect.bisect_left(a, x)
    assert first_true(0, len(a), lambda i: a[i] > x) == bisect.bisect_right(a, x)

def find_min_rotated(a):                      # distinct values
    return a[first_true(0, len(a), lambda i: a[i] <= a[-1])]

def search_rotated(a, target):                # duplicates allowed; returns True/False
    lo, hi = 0, len(a) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if a[mid] == target:
            return True
        if a[lo] == a[mid] == a[hi]:          # no information: shrink both ends
            lo += 1; hi -= 1
        elif a[lo] <= a[mid]:                 # left half [lo, mid] sorted
            if a[lo] <= target < a[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        else:                                 # right half [mid, hi] sorted
            if a[mid] < target <= a[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
    return False

for _ in range(2000):
    base = sorted(rng.sample(range(20), rng.randint(1, 10)))
    k = rng.randrange(len(base)); rot = base[k:] + base[:k]
    assert find_min_rotated(rot) == min(base)
    dup = sorted(rng.randint(0, 4) for _ in range(rng.randint(1, 9)))
    k = rng.randrange(len(dup)); rot = dup[k:] + dup[:k]
    t = rng.randint(-1, 5)
    assert search_rotated(rot, t) == (t in rot)

def find_peak(a):
    return first_true(0, len(a) - 1, lambda i: a[i] > a[i + 1])
for _ in range(1000):
    a = [rng.randint(0, 5) for _ in range(rng.randint(1, 10))]
    a = [x * 10 + i % 2 for i, x in enumerate(a)]          # neighbours distinct
    if any(a[i] == a[i + 1] for i in range(len(a) - 1)):
        continue
    p = find_peak(a)
    assert (p == 0 or a[p] > a[p - 1]) and (p == len(a) - 1 or a[p] > a[p + 1])

# Binary search on the answer.
def min_eating_speed(piles, h):
    return first_true(1, max(piles) + 1, lambda s: sum(-(-p // s) for p in piles) <= h)
def ship_capacity(weights, days):
    def feasible(c):
        need, load = 1, 0
        for w in weights:
            if load + w > c:
                need += 1; load = 0
            load += w
        return need <= days
    return first_true(max(weights), sum(weights) + 1, feasible)
def brute_ship(weights, days):
    best = float("inf")
    for cuts in itertools.combinations(range(1, len(weights)), min(days, len(weights)) - 1):
        parts = [sum(weights[i:j]) for i, j in zip((0,) + cuts, cuts + (len(weights),))]
        best = min(best, max(parts))
    return best
for _ in range(400):
    piles = [rng.randint(1, 20) for _ in range(rng.randint(1, 5))]; h = rng.randint(len(piles), 30)
    s = min_eating_speed(piles, h)
    assert sum(-(-p // s) for p in piles) <= h and (s == 1 or sum(-(-p // (s - 1)) for p in piles) > h)
    w = [rng.randint(1, 9) for _ in range(rng.randint(1, 7))]; d = rng.randint(1, len(w))
    assert ship_capacity(w, d) == brute_ship(w, d)

def max_min_distance(positions, k):
    positions = sorted(positions)
    def can(d):                                # can we place k objects with gaps >= d?
        count, last = 1, positions[0]
        for p in positions[1:]:
            if p - last >= d:
                count += 1; last = p
        return count >= k
    # can(d) is true for small d and false for large d: find the first d where it fails, minus one.
    return first_true(1, positions[-1] - positions[0] + 2, lambda d: not can(d)) - 1
for _ in range(300):
    pos = rng.sample(range(30), rng.randint(2, 7)); k = rng.randint(2, len(pos))
    best = max(min(b - a for a, b in zip(c, c[1:])) for c in itertools.combinations(sorted(pos), k))
    assert max_min_distance(pos, k) == best

def kth_in_table(m, n, k):
    return first_true(1, m * n + 1, lambda v: sum(min(v // i, n) for i in range(1, m + 1)) >= k)
for _ in range(200):
    m, n = rng.randint(1, 6), rng.randint(1, 6); k = rng.randint(1, m * n)
    assert kth_in_table(m, n, k) == sorted(i * j for i in range(1, m + 1) for j in range(1, n + 1))[k - 1]

def median_two_sorted(A, B):
    if len(A) > len(B):
        A, B = B, A
    m, n = len(A), len(B); half = (m + n + 1) // 2
    lo, hi = 0, m
    while lo <= hi:
        i = (lo + hi) // 2; j = half - i
        a_left = A[i - 1] if i > 0 else -math.inf
        a_right = A[i] if i < m else math.inf
        b_left = B[j - 1] if j > 0 else -math.inf
        b_right = B[j] if j < n else math.inf
        if a_left <= b_right and b_left <= a_right:
            if (m + n) % 2:
                return max(a_left, b_left)
            return (max(a_left, b_left) + min(a_right, b_right)) / 2
        if a_left > b_right:
            hi = i - 1
        else:
            lo = i + 1
for _ in range(1000):
    A = sorted(rng.randint(0, 9) for _ in range(rng.randint(0, 6)))
    B = sorted(rng.randint(0, 9) for _ in range(rng.randint(1 if not A else 0, 6)))
    merged = sorted(A + B); L = len(merged)
    expected = merged[L // 2] if L % 2 else (merged[L // 2 - 1] + merged[L // 2]) / 2
    assert median_two_sorted(A, B) == expected

# Sorting algorithms, stability, inversions.
def insertion_sort(a):
    a = a[:]
    for i in range(1, len(a)):
        x, j = a[i], i - 1
        while j >= 0 and a[j] > x:
            a[j + 1] = a[j]; j -= 1
        a[j + 1] = x
    return a

def merge_sort_count(a):
    """Return (sorted list, number of inversions)."""
    if len(a) <= 1:
        return a[:], 0
    mid = len(a) // 2
    left, x = merge_sort_count(a[:mid]); right, y = merge_sort_count(a[mid:])
    out, i, j, inv = [], 0, 0, x + y
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:                       # <= keeps it stable
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1; inv += len(left) - i
    out += left[i:] + right[j:]
    return out, inv

def quicksort(a, rng=rng):
    a = a[:]
    def sort(lo, hi):                              # sorts a[lo:hi] in place, three-way partition
        while hi - lo > 1:
            pivot = a[rng.randrange(lo, hi)]
            lt, i, gt = lo, lo, hi
            while i < gt:
                if a[i] < pivot:
                    a[lt], a[i] = a[i], a[lt]; lt += 1; i += 1
                elif a[i] > pivot:
                    gt -= 1; a[gt], a[i] = a[i], a[gt]
                else:
                    i += 1
            if lt - lo < hi - gt:                  # recurse on the smaller side, loop on the larger
                sort(lo, lt); lo = gt
            else:
                sort(gt, hi); hi = lt
    sort(0, len(a))
    return a

def counting_sort_by_key(items, key, k):
    counts = [0] * (k + 1)
    for it in items:
        counts[key(it)] += 1
    for v in range(1, k + 1):
        counts[v] += counts[v - 1]                 # counts[v] = number of keys <= v
    out = [None] * len(items)
    for it in reversed(items):                     # backwards: stable
        counts[key(it)] -= 1; out[counts[key(it)]] = it
    return out

def radix_sort(nums, base=10):
    if not nums:
        return []
    exp, out = 1, nums[:]
    while max(nums) // exp:
        out = counting_sort_by_key(out, lambda x: (x // exp) % base, base - 1)
        exp *= base
    return out

for _ in range(1500):
    a = [rng.randint(0, 9) for _ in range(rng.randint(0, 12))]
    assert insertion_sort(a) == sorted(a) == quicksort(a) == merge_sort_count(a)[0]
    assert merge_sort_count(a)[1] == sum(a[i] > a[j] for i in range(len(a)) for j in range(i + 1, len(a)))
    assert radix_sort([x * 37 for x in a]) == sorted(x * 37 for x in a)
    tagged = [(rng.randint(0, 3), i) for i in range(rng.randint(0, 10))]
    assert counting_sort_by_key(tagged, lambda t: t[0], 3) == sorted(tagged, key=lambda t: t[0])   # stable like sorted()

def largest_number(nums):
    order = sorted(map(str, nums), key=cmp_to_key(lambda a, b: -1 if a + b > b + a else (1 if a + b < b + a else 0)))
    s = "".join(order)
    return "0" if s and s[0] == "0" else s
for _ in range(300):
    nums = [rng.randint(0, 40) for _ in range(rng.randint(1, 5))]
    assert largest_number(nums) == str(max(int("".join(map(str, p))) for p in itertools.permutations(nums)))

# Selection: quickselect and median of medians.
def quickselect(a, k):                             # k-th smallest, 0-indexed
    a = a[:]
    while True:
        pivot = a[rng.randrange(len(a))]
        lows = [x for x in a if x < pivot]; pivots = [x for x in a if x == pivot]
        if k < len(lows):
            a = lows
        elif k < len(lows) + len(pivots):
            return pivot
        else:
            k -= len(lows) + len(pivots); a = [x for x in a if x > pivot]

def median_of_medians(a, k):
    if len(a) <= 5:
        return sorted(a)[k]
    medians = [sorted(a[i:i + 5])[len(a[i:i + 5]) // 2] for i in range(0, len(a), 5)]
    pivot = median_of_medians(medians, len(medians) // 2)
    lows = [x for x in a if x < pivot]; highs = [x for x in a if x > pivot]
    equal = len(a) - len(lows) - len(highs)
    if k < len(lows):
        return median_of_medians(lows, k)
    if k < len(lows) + equal:
        return pivot
    return median_of_medians(highs, k - len(lows) - equal)

for _ in range(800):
    a = [rng.randint(0, 20) for _ in range(rng.randint(1, 40))]; k = rng.randrange(len(a))
    assert quickselect(a, k) == median_of_medians(a, k) == sorted(a)[k]

def sort_colors(a):
    a = a[:]; lt, i, gt = 0, 0, len(a)
    while i < gt:
        if a[i] == 0:
            a[lt], a[i] = a[i], a[lt]; lt += 1; i += 1
        elif a[i] == 2:
            gt -= 1; a[gt], a[i] = a[i], a[gt]
        else:
            i += 1
    return a
for _ in range(500):
    a = [rng.randint(0, 2) for _ in range(rng.randint(0, 12))]
    assert sort_colors(a) == sorted(a)

# Intervals (touching intervals [1,2],[2,3] are treated as overlapping).
def merge_intervals(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out
def covered_points(iv):
    return {x for s, e in iv for x in range(2 * s, 2 * e + 1)}     # doubled to see touching vs gap
def erase_overlap(iv):                                # minimum removals; touching allowed to coexist here
    kept, end = 0, -math.inf
    for s, e in sorted(iv, key=lambda t: t[1]):
        if s >= end:
            kept += 1; end = e
    return len(iv) - kept
def min_rooms(iv):
    events = sorted([(s, 1) for s, e in iv] + [(e, -1) for s, e in iv])   # ends (-1) before starts at ties
    cur = best = 0
    for _, d in events:
        cur += d; best = max(best, cur)
    return best
def min_rooms_heap(iv):
    ends = []
    for s, e in sorted(iv):
        if ends and ends[0] <= s:
            heapq.heapreplace(ends, e)
        else:
            heapq.heappush(ends, e)
    return len(ends)

for _ in range(1500):
    iv = []
    for _ in range(rng.randint(0, 7)):
        s = rng.randint(0, 10); iv.append([s, s + rng.randint(1, 4)])
    merged = merge_intervals(iv)
    assert covered_points(merged) == covered_points(iv)
    assert all(a[1] < b[0] for a, b in zip(merged, merged[1:]))
    best_keep = max((len(c) for r in range(len(iv) + 1) for c in itertools.combinations(sorted(iv), r)
                     if all(x[1] <= y[0] for x, y in zip(c, c[1:]))), default=0)
    assert erase_overlap(iv) == len(iv) - best_keep
    max_overlap = max((sum(s <= t < e for s, e in iv) for t in range(0, 16)), default=0)
    assert min_rooms(iv) == min_rooms_heap(iv) == max_overlap
print("binary search, sorting, selection and interval checks pass")
```

All checks pass in the recorded run. The single `first_true` routine reproduces `bisect_left` and `bisect_right` exactly; the rotated-array search is correct with duplicates, the peak finder always returns a true peak, and the answer-space searches (eating speed, shipping capacity against an exhaustive search over all splits, maximum minimum distance, the $k$-th element of a multiplication table, and the median of two sorted arrays) agree with brute force. The sorting implementations agree with `sorted`, merge sort counts inversions correctly, counting sort is stable (it orders tagged items exactly as Python's stable sort does), radix sort is correct, and the concatenation comparator yields the largest number among all permutations. Quickselect and median of medians agree with sorting, and the three interval algorithms agree with exhaustive checks, including the sweep-line tie rule (ends before starts) that lets a meeting ending at time $t$ free its room for one starting at $t$.

## Interview questions with model answers

**"How do you avoid off-by-one errors in binary search?"** Fix a convention and its invariant (the answer lies in `[lo, hi]` with `hi` possibly `n`), derive each update from the invariant, and check termination: `mid` must be strictly less than `hi` so that both updates shrink the interval.

**"When can you binary-search the answer?"** When the answer is a value in an ordered range and feasibility is monotone in it ("if capacity $c$ works, any larger capacity works"), with a feasibility check that is cheaper than optimizing directly.

**"Merge sort or quicksort?"** Merge sort: guaranteed $O(n\log n)$, stable, needs $O(n)$ memory, natural for linked lists and external sorting. Quicksort: in place, faster in practice due to locality, expected $O(n\log n)$ with random pivots, not stable; three-way partitioning for duplicates.

**"How do you find the $k$-th largest element?"** Quickselect in expected $O(n)$; a size-$`k`$ min-heap in $O(n\log k)$ for streams or small $k$; median of medians for guaranteed $O(n)$.

**"Why sort intervals by end time for the maximum set of non-overlapping intervals?"** Choosing the interval that ends first leaves the most room for the rest; an exchange argument shows some optimal solution starts with it. Sorting by start or by length fails on simple counterexamples (a long interval that starts first blocks two short ones).

## Hard interview questions with worked answers

**Q1. "Search a sorted array of unknown length (you can call `get(i)`, which returns infinity beyond the end)."** Find a bound by exponential search: check indices 1, 2, 4, 8, ... until `get(hi) >= target`, then binary-search in `[hi / 2, hi]`. Both phases are $O(\log p)$, where $p$ is the target's position.

**Q2. "Count pairs $i< j$ with $a_i>2a_j$ (reverse pairs) in $O(n\log n)$."** Modify merge sort: before merging two sorted halves, count, with two pointers, for each element of the left half how many elements of the right half satisfy $a_i>2a_j$ (the pointer into the right half only advances as $a_i$ increases), then merge normally. Each level costs $O(n)$, so $O(n\log n)$ in total.

**Q3. "Design an efficient way to find the $k$-th smallest pair distance $|a_i-a_j|$ among all pairs."** Sort the array; binary-search the distance $d$; count pairs with distance at most $d$ with a two-pointer sweep in $O(n)$; the smallest $d$ with count at least $k$ is the answer. Total $O(n\log n+n\log R)$ for value range $R$.

## Exercises

**Exercise 113.1.** Give the predicate for finding the last index $i$ with `a[i] <= x` using `first_true`.

*Solution.* `first_true(0, n, lambda i: a[i] > x) - 1`; the result is $-1$ if no element is at most `x`.

**Exercise 113.2.** Prove that counting sort, as implemented with a backward pass, is stable.

*Solution.* After the prefix-sum step, `counts[v]` is one past the last output position for key `v`. Processing the input backwards, the last item with key `v` goes to the last position for `v`, the previous one just before it, and so on; so items with equal keys appear in the output in their input order.

**Exercise 113.3.** Given meeting intervals and a number of rooms $r$, decide whether all meetings can be scheduled. What changes if each meeting must stay in one room and rooms differ in capacity?

*Solution.* With identical rooms, feasible if and only if the maximum overlap (sweep line) is at most $r$, since the greedy heap assignment uses exactly that many rooms. With capacities, it becomes an assignment problem: process meetings by start time and assign each to the smallest free room with enough capacity (a balanced tree of free rooms by capacity); this greedy is not always optimal in general variants, and the problem can require matching or flow formulations (Chapter 125).

**Exercise 113.4.** Given sorted timestamps and a query time, return the $k$ timestamps closest to the query (ties prefer the smaller timestamp), in $O(\log n+k)$ time.

*Solution.* Binary-search the insertion point of the query, then expand two pointers outwards: at each step take the left candidate if it is at least as close as the right one (ties to the smaller timestamp, which is the left one), otherwise the right one. The chosen timestamps form a contiguous block, so the result is the slice between the final pointers. An alternative binary-searches directly for the left end of the block of $k$ in $O(\log(n-k)+k)$.

```python
import bisect, random

def k_closest(ts, q, k):
    hi = bisect.bisect_left(ts, q); lo = hi - 1
    for _ in range(k):
        if lo >= 0 and (hi >= len(ts) or q - ts[lo] <= ts[hi] - q): lo -= 1
        else: hi += 1
    return ts[lo + 1:hi]

r = random.Random(1134)
for _ in range(500):
    ts = sorted(r.sample(range(0, 60), r.randint(1, 15))); q = r.randint(-5, 65); k = r.randint(1, len(ts))
    assert k_closest(ts, q, k) == sorted(sorted(ts, key=lambda t: (abs(t - q), t))[:k])
```

**Exercise 113.5.** An array is non-decreasing up to a maximum and non-increasing after it, and the maximum may be a flat plateau. Return the first index of the maximum. When does binary search work, and when must it fail?

*Solution.* With strictly increasing then strictly decreasing values, compare $a_m$ with $a_{m+1}$: if $a_m< a_{m+1}$ the peak is to the right, otherwise at $m$ or to the left; this predicate is monotone, so binary search finds the peak in $O(\log n)$. With plateaus allowed *outside* the maximum (equal neighbours on the slopes), $a_m=a_{m+1}$ does not say on which side the peak lies, and no algorithm can beat $O(n)$ in the worst case: an adversary can hide a single higher element anywhere in a long flat stretch. With plateaus only at the maximum (strict slopes), equality means $m$ is on the plateau, and the first index of the plateau is found by a second binary search, restricted to the indices up to the one found, for the first index whose value equals the maximum (on that range the values are non-decreasing, so the predicate is monotone; on the whole array it is not). The laboratory checks the strict-slope version against a linear scan.

```python
def first_peak_strict_slopes(a):
    lo, hi = 0, len(a) - 1
    while lo < hi:                                  # some index of the maximum
        m = (lo + hi) // 2
        if a[m] < a[m + 1]: lo = m + 1
        else: hi = m
    peak, found = a[lo], lo
    lo, hi = 0, found                               # a[0..found] is non-decreasing, so this predicate is monotone
    while lo < hi:
        m = (lo + hi) // 2
        if a[m] < peak: lo = m + 1
        else: hi = m
    return lo

for _ in range(500):
    up = sorted(r.sample(range(0, 50), r.randint(0, 8))); top = (max(up) if up else 0) + r.randint(1, 5)
    down = sorted(r.sample(range(0, top), r.randint(0, min(8, top))), reverse=True)
    a = up + [top] * r.randint(1, 4) + down
    assert first_peak_strict_slopes(a) == a.index(max(a))
```

**Exercise 113.6.** Find the smallest divisor $d$ such that $\sum_i\lceil a_i/d\rceil\le T$ (with $T\ge n$).

*Solution.* The sum is non-increasing in $d$, so binary search on $d\in[1,\max a_i]$ with the predicate "the sum is at most $T$"; each evaluation costs $O(n)$, total $O(n\log\max a)$. The bound $T\ge n$ guarantees that $d=\max a_i$ is feasible (every term is 1).

```python
def smallest_divisor(a, T):
    lo, hi = 1, max(a)
    while lo < hi:
        d = (lo + hi) // 2
        if sum(-(-x // d) for x in a) <= T: hi = d
        else: lo = d + 1
    return lo

for _ in range(300):
    a = [r.randint(1, 40) for _ in range(r.randint(1, 8))]; T = r.randint(len(a), 3 * len(a) + 10)
    assert smallest_divisor(a, T) == min(d for d in range(1, max(a) + 1) if sum(-(-x // d) for x in a) <= T)
```

**Exercise 113.7.** Insert a record into a list sorted by key so that records with equal keys keep their insertion order (the list stays stably sorted). Which `bisect` function is correct, and why?

*Solution.* `bisect_right` (equivalently `insort_right`) on the keys: it places the new record after all existing records with the same key, preserving the order of insertion among equal keys. `bisect_left` would place it before them and reverse their insertion order. With a separate list of keys (or Python 3.10's `key=` argument), the record list and key list are updated at the same index.

```python
def stable_insert(records, keys, rec):
    i = bisect.bisect_right(keys, rec[0]); keys.insert(i, rec[0]); records.insert(i, rec)

for _ in range(200):
    incoming = [(r.randint(0, 4), n) for n in range(15)]; records, keys = [], []
    for rec in incoming: stable_insert(records, keys, rec)
    assert records == sorted(incoming, key=lambda t: t[0])       # Python's sort is stable
```

**Exercise 113.8.** Merge two sorted arrays in place, where the first has enough trailing space for the second, in $O(m+n)$ time and $O(1)$ extra space.

*Solution.* Fill from the back: compare the largest remaining elements of both arrays and write the larger at the last free position. Writing from the back never overwrites an unread element of the first array, because the write position is always at least the read position of the first array (it exceeds it by the number of second-array elements not yet placed).

```python
def merge_in_place(a, m, b, n):
    i, j, w = m - 1, n - 1, m + n - 1
    while j >= 0:
        if i >= 0 and a[i] > b[j]: a[w] = a[i]; i -= 1
        else: a[w] = b[j]; j -= 1
        w -= 1

for _ in range(300):
    x = sorted(r.randint(0, 20) for _ in range(r.randint(0, 8))); y = sorted(r.randint(0, 20) for _ in range(r.randint(0, 8)))
    a = x + [None] * len(y); merge_in_place(a, len(x), y, len(y))
    assert a == sorted(x + y)
```

**Exercise 113.9.** Given intervals, find the minimum number to remove so that the rest do not overlap (touching endpoints allowed).

*Solution.* Keep the maximum number of non-overlapping intervals by the earliest-end greedy (Chapter 121) and remove the rest: $n-$(maximum compatible set). Sort by end, $O(n\log n)$.

```python
import itertools
def min_removals(iv):
    kept, end = 0, float("-inf")
    for s, e in sorted(iv, key=lambda t: t[1]):
        if s >= end: kept += 1; end = e
    return len(iv) - kept

for _ in range(300):
    iv = [(s, s + r.randint(1, 4)) for s in (r.randint(0, 10) for _ in range(r.randint(0, 7)))]
    best = max(k for k in range(len(iv) + 1) for c in itertools.combinations(sorted(iv), k)
               if all(p[1] <= q[0] for p, q in zip(c, c[1:])))
    assert min_removals(iv) == len(iv) - best
```

## Reference problem bank: sorting and selection

This section collects further worked problems, with one long program that implements and tests them all. Use it for more practice after the main treatment. Some topics return here in a shorter form, so that you can check whether you remember them.

#### Properties and the lower bound

A sort is *stable* if equal keys keep their input order, which matters when sorting by several keys in succession (sort by the secondary key, then stably by the primary) and in radix sort. It is *in place* if it uses $O(1)$ extra memory beyond the input, though recursion may still use $O(\log n)$ stack, so "in place" does not mean constant memory. It is *adaptive* if it runs faster on nearly sorted input. Python's built-in sort (Timsort, a merge-sort hybrid that exploits existing runs) is stable, adaptive, and $O(n\log n)$ in the worst case; sorting by a `key` function computes each key once, while a comparator via `functools.cmp_to_key` is called $O(n\log n)$ times and must define a consistent total order.

**The comparison lower bound.** Any algorithm that sorts by pairwise comparisons can be drawn as a binary decision tree whose leaves are the $n!$ possible orderings. A tree of depth $d$ has at most $2^d$ leaves, so the worst case needs $d\ge\log_2n!=n\log_2n-n\log_2e+O(\log n)$ comparisons, by Stirling's formula; by Kraft's inequality, the *average* depth over all leaves is at least $\log_2n!$ as well. The laboratory counts merge-sort comparisons on random permutations: 16, 295, and 8,952 for $n=8$, 64, and 1,024, against $\log_2n!$ of 15.3, 296.0, and 8,769. A single input can use slightly fewer comparisons than $\log_2n!$ (as the $n=64$ case shows), since the bound holds for the worst case and on average, not for every input. Counting and radix sorts beat $n\log n$ because they do not compare: they use the keys' values as array indices.

#### Elementary and divide-and-conquer sorts

**Insertion sort** shifts each element left past larger ones. Its running time is $O(n+I)$, where $I$ is the number of inversions, so it is $O(n)$ on sorted input and $O(n^2)$ on reversed input; it is the method of choice for small or nearly sorted arrays and is used inside hybrid sorts for short runs. Bubble sort and selection sort are $O(n^2)$ in all cases that matter and are mainly of historical interest; selection sort makes only $O(n)$ swaps.

**Merge sort** splits the array, sorts both halves, and merges them in linear time. The recurrence $T(n)=2T(n/2)+O(n)$ gives $O(n\log n)$ in every case, with $O(n)$ extra memory. Taking from the left half on ties makes it stable. Merging also *counts inversions*: when an element of the right half is output before $k$ remaining elements of the left half, it forms an inversion with each of them, so adding $k$ at that moment counts all inversions in $O(n\log n)$. The inversion count measures how far a ranking is from sorted, and Kendall's tau between two rankings is $1-4I/(n(n-1))$. The same merge pattern counts "reverse pairs" with $a_i>2a_j$ (count with a separate pointer before merging, because the condition differs from the sort order) and the number of smaller elements to the right of each element (merge indices, adding the number of right-half elements already passed). Merge sort is also the natural sort for linked lists, which have no random access, and for external sorting of data larger than memory, which merges sorted runs from disk with a heap.

**Quicksort** partitions around a pivot and recurses on both sides. The *Lomuto* scheme keeps elements smaller than the pivot to the left of a boundary and swaps the pivot into place at the end; the *Hoare* scheme moves two pointers inward, swapping out-of-place pairs, does fewer swaps, and returns a split point rather than the pivot's final position. With a fixed pivot choice, sorted input produces maximally unbalanced partitions and $O(n^2)$ time. A *random* pivot makes the expected time $O(n\log n)$ for every input: two elements $i< j$ of the sorted order are compared exactly when one of them is the first pivot chosen from the range between them, which has probability $2/(j-i+1)$, so the expected number of comparisons is $\sum_{i< j}2/(j-i+1)\le2n\ln n$. Many equal keys degrade two-way partitioning; *three-way partitioning* (the Dutch national flag invariant of Chapter 111) groups keys equal to the pivot and never recurses on them, making arrays with few distinct keys linear. Recursing on the smaller part first (or pushing the larger part on an explicit stack) bounds the stack depth by $O(\log n)$. Quicksort is often the fastest comparison sort in practice because its inner loop is simple and sequential in memory, but it is not stable.

**Heapsort** builds a heap in $O(n)$ and extracts the maximum $n$ times, for $O(n\log n)$ worst-case time and $O(1)$ extra memory, but with poor cache behaviour and no stability (Chapter 115).

| Algorithm | Best | Average | Worst | Extra memory | Stable |
|---|---|---|---|---|---|
| Insertion | $O(n)$ | $O(n^2)$ | $O(n^2)$ | $O(1)$ | yes |
| Merge | $O(n\log n)$ | $O(n\log n)$ | $O(n\log n)$ | $O(n)$ | yes |
| Quicksort (random pivot) | $O(n\log n)$ | $O(n\log n)$ | $O(n^2)$ | $O(\log n)$ stack | no |
| Heapsort | $O(n\log n)$ | $O(n\log n)$ | $O(n\log n)$ | $O(1)$ | no |
| Counting | $O(n+K)$ | $O(n+K)$ | $O(n+K)$ | $O(n+K)$ | yes |
| Radix ($d$ digits, base $b$) | $O(d(n+b))$ | $O(d(n+b))$ | $O(d(n+b))$ | $O(n+b)$ | yes |

#### Selection

**Quickselect** finds the $k$-th smallest element by partitioning and recursing only into the side containing position $k$. With a random pivot the expected time is $O(n)$, since the expected size of the remaining part shrinks geometrically: $T(n)\le T(3n/4)+O(n)$ in expectation, as a random pivot lands in the middle half with probability $\frac12$. The worst case is $O(n^2)$. *Median of medians* guarantees $O(n)$: split into groups of five, take each group's median, recursively find the median of those medians, and partition around it. At least $3/10$ of the elements are smaller than this pivot and $3/10$ larger, so $T(n)\le T(n/5)+T(7n/10)+O(n)$, and since $\frac15+\frac7{10}<1$ the total is linear. Its constant is large, so in practice randomized quickselect is preferred (introselect switches to median of medians only when progress stalls). For the $k$ largest of a stream, a heap of size $k$ costs $O(n\log k)$ with $O(k)$ memory; partial sorting (`heapq.nsmallest`, `numpy.partition`) avoids sorting everything.

#### Non-comparison sorts

**Counting sort** counts each key in $\lbrace0,\dots,K-1\rbrace$, converts counts into starting positions by a prefix sum, and places each element at its key's next position, scanning the input in order so that the sort is stable, in $O(n+K)$. **Radix sort** sorts by digits from least to most significant with a stable counting sort per digit; stability is essential, because the order established by lower digits must survive sorting by higher ones. Signed integers are shifted by the minimum, or negatives are sorted separately. With $d$ digits in base $b$, the cost is $O(d(n+b))$. **Bucket sort** distributes values that are roughly uniform on $[0,1)$ into $n$ buckets and sorts each with insertion sort, in expected $O(n)$; adversarial inputs that land in one bucket make it quadratic. **Coordinate compression** maps arbitrary values to ranks $0,\dots,m-1$ by sorting the distinct values and binary searching, so that counting arrays and Fenwick trees (Chapter 124) can index them.

#### Sorting as a problem-solving step

**Custom orders.** The largest number formed by concatenating integers sorts strings by the rule "$`a`$ before $b$ when $ab>ba$". This comparator is a valid total order (it is transitive, which can be shown by comparing the numbers $ab$ and $ba$ as $a\cdot10^{|b|}+b$ and $b\cdot10^{|a|}+a$), and the result must be normalized when all inputs are zero. Envelopes nest only if both width and height increase: sorting by width ascending and, for equal widths, height *descending* prevents two envelopes of the same width from both entering the increasing subsequence of heights, which then reduces to LIS (Chapter 120).

**Nearly sorted data.** If every element is within $k$ positions of its sorted place, a min-heap of size $k+1$ outputs the sorted sequence in $O(n\log k)$, since the smallest remaining element must be among the next $k+1$. Merging a sorted array into another with spare room at the end fills from the back, which never overwrites unread elements and needs no extra memory.

**Ties and keys.** Specify tie-breaking explicitly (meeting intervals that end and start at the same time, Chapter 115), and when sorting tuples, remember that ties fall through to the next field. Sorting large objects is cheaper through an index array or by key.

```python
import random, math, heapq, functools, itertools, bisect
R = random.Random(7)
def check(name, fn, ref, gen, trials=300):
    for _ in range(trials):
        args = gen(); got, want = fn(*args), ref(*args)
        assert got == want, (name, args, got, want)
    print(f"{name:34s} ok ({trials} random cases against brute force)")
ri = lambda n, lo, hi: [R.randint(lo, hi) for _ in range(n)]

def insertion_sort(a):                                # adaptive: O(n + inversions)
    a = a[:]
    for i in range(1, len(a)):
        x, j = a[i], i - 1
        while j >= 0 and a[j] > x: a[j + 1] = a[j]; j -= 1
        a[j + 1] = x
    return a
comparisons = 0
def merge_sort(a, key=lambda x: x):                   # stable; returns (sorted list, inversion count)
    global comparisons
    if len(a) <= 1: return a[:], 0
    m = len(a) // 2; L, x = merge_sort(a[:m], key); Rr, y = merge_sort(a[m:], key); out, i, j, inv = [], 0, 0, x + y
    while i < len(L) and j < len(Rr):
        comparisons += 1
        if key(L[i]) <= key(Rr[j]): out.append(L[i]); i += 1          # <= : equal keys keep their left-first order
        else: out.append(Rr[j]); j += 1; inv += len(L) - i           # Rr[j] jumps over every remaining left element
    out += L[i:] + Rr[j:]; return out, inv
def lomuto(a, lo, hi):                                # pivot a[hi]; a[lo..i) < pivot
    p = a[hi]; i = lo
    for j in range(lo, hi):
        if a[j] < p: a[i], a[j] = a[j], a[i]; i += 1
    a[i], a[hi] = a[hi], a[i]; return i
def quicksort(a):
    a = a[:]; stack = [(0, len(a) - 1)]
    while stack:                                      # explicit stack; push the larger part first so the smaller is processed next
        lo, hi = stack.pop()
        if lo >= hi: continue
        r = R.randint(lo, hi); a[r], a[hi] = a[hi], a[r]           # random pivot defeats sorted inputs
        p = lomuto(a, lo, hi)
        parts = sorted([(lo, p - 1), (p + 1, hi)], key=lambda t: t[1] - t[0], reverse=True)
        stack.extend(parts)
    return a
def hoare(a, lo, hi):                                 # returns j with a[lo..j] <= pivot <= a[j+1..hi]
    p = a[(lo + hi) // 2]; i, j = lo - 1, hi + 1
    while True:
        i += 1
        while a[i] < p: i += 1
        j -= 1
        while a[j] > p: j -= 1
        if i >= j: return j
        a[i], a[j] = a[j], a[i]
def quicksort_hoare(a):
    a = a[:]
    def qs(lo, hi):
        if lo < hi: p = hoare(a, lo, hi); qs(lo, p); qs(p + 1, hi)
    qs(0, len(a) - 1); return a
def quicksort3(a):                                    # three-way partition: equal keys are never recursed on
    a = a[:]
    def qs(lo, hi):
        if lo >= hi: return
        p = a[R.randint(lo, hi)]; lt, i, gt = lo, lo, hi
        while i <= gt:
            if a[i] < p: a[lt], a[i] = a[i], a[lt]; lt += 1; i += 1
            elif a[i] > p: a[i], a[gt] = a[gt], a[i]; gt -= 1
            else: i += 1
        qs(lo, lt - 1); qs(gt + 1, hi)
    qs(0, len(a) - 1); return a
def quickselect(a, k):                                # k-th smallest (0-based), expected O(n)
    a = a[:]; lo, hi = 0, len(a) - 1
    while True:
        if lo == hi: return a[lo]
        r = R.randint(lo, hi); a[r], a[hi] = a[hi], a[r]; p = lomuto(a, lo, hi)
        if k == p: return a[p]
        if k < p: hi = p - 1
        else: lo = p + 1
def median_of_medians_select(a, k):                   # deterministic O(n)
    if len(a) <= 5: return sorted(a)[k]
    meds = [sorted(a[i:i + 5])[len(a[i:i + 5]) // 2] for i in range(0, len(a), 5)]
    p = median_of_medians_select(meds, len(meds) // 2)
    L = [x for x in a if x < p]; E = [x for x in a if x == p]; G = [x for x in a if x > p]
    if k < len(L): return median_of_medians_select(L, k)
    if k < len(L) + len(E): return p
    return median_of_medians_select(G, k - len(L) - len(E))
def counting_sort(a, key, K):                         # stable; keys in range(K)
    cnt = [0] * (K + 1)
    for x in a: cnt[key(x) + 1] += 1
    for i in range(K): cnt[i + 1] += cnt[i]           # cnt[k] = first output position for key k
    out = [None] * len(a)
    for x in a: out[cnt[key(x)]] = x; cnt[key(x)] += 1
    return out
def radix_sort(a, base=10):                           # LSD radix for signed ints: shift by the minimum
    if not a: return []
    mn = min(a); b = [x - mn for x in a]; mx = max(b); exp = 1
    while mx // exp: b = counting_sort(b, lambda x: x // exp % base, base); exp *= base
    return [x + mn for x in b]
def bucket_sort(xs):                                  # floats in [0, 1): expected O(n) for uniform inputs
    n = len(xs); buckets = [[] for _ in range(n)]
    for x in xs: buckets[int(x * n)].append(x)
    return [y for bkt in buckets for y in insertion_sort(bkt)]
def sort_k_sorted(a, k):                              # every element within k of its sorted position: O(n log k)
    h, out = [], []
    for x in a:
        heapq.heappush(h, x)
        if len(h) > k: out.append(heapq.heappop(h))
    while h: out.append(heapq.heappop(h))
    return out
def merge_into(a, m, b):                              # a has room for b at the end: fill from the back, O(1) extra space
    i, j, w = m - 1, len(b) - 1, m + len(b) - 1
    while j >= 0:
        if i >= 0 and a[i] > b[j]: a[w] = a[i]; i -= 1
        else: a[w] = b[j]; j -= 1
        w -= 1
    return a
def count_smaller_after(a):                           # merge sort over (value, index), counting right-side elements that pass
    res = [0] * len(a)
    def ms(idx):
        if len(idx) <= 1: return idx
        m = len(idx) // 2; L, Rr = ms(idx[:m]), ms(idx[m:]); out, j = [], 0
        for i in L:
            while j < len(Rr) and a[Rr[j]] < a[i]: out.append(Rr[j]); j += 1
            res[i] += j; out.append(i)
        return out + Rr[j:]
    ms(list(range(len(a)))); return res
def reverse_pairs(a):                                 # pairs i < j with a[i] > 2 a[j]: count before merging
    def ms(x):
        if len(x) <= 1: return x, 0
        m = len(x) // 2; L, c1 = ms(x[:m]); Rr, c2 = ms(x[m:]); c, j = c1 + c2, 0
        for v in L:
            while j < len(Rr) and v > 2 * Rr[j]: j += 1
            c += j
        return sorted(L + Rr), c
    return ms(a)[1]
def largest_number(nums):                             # order by concatenation: a before b iff ab > ba
    s = sorted(map(str, nums), key=functools.cmp_to_key(lambda x, y: (x + y < y + x) - (x + y > y + x)))
    out = "".join(s); return "0" if out and out[0] == "0" else out
def russian_doll(env):                                # sort by width up, height down; LIS on heights
    env = sorted(env, key=lambda e: (e[0], -e[1])); tails = []
    for _, h in env:
        i = bisect.bisect_left(tails, h)
        if i == len(tails): tails.append(h)
        else: tails[i] = h
    return len(tails)
def doll_ref(env):
    best = 0
    for k in range(len(env) + 1):
        for p in itertools.permutations(env, k):
            if all(p[i][0] < p[i + 1][0] and p[i][1] < p[i + 1][1] for i in range(k - 1)): best = max(best, k)
    return best
def compress(a): vals = sorted(set(a)); return [bisect.bisect_left(vals, x) for x in a]

check("insertion sort", insertion_sort, sorted, lambda: (ri(R.randint(0, 12), -5, 5),))
check("merge sort + inversions", lambda a: merge_sort(a), lambda a: (sorted(a), sum(a[i] > a[j] for i in range(len(a)) for j in range(i + 1, len(a)))), lambda: (ri(R.randint(0, 12), -5, 5),))
check("merge sort is stable", lambda a: merge_sort(a, key=lambda t: t[0])[0], lambda a: sorted(a, key=lambda t: t[0]), lambda: ([(R.randint(0, 3), i) for i in range(R.randint(0, 12))],))
check("quicksort (Lomuto, random pivot)", quicksort, sorted, lambda: (ri(R.randint(0, 15), -5, 5),))
check("quicksort (Hoare)", quicksort_hoare, sorted, lambda: (ri(R.randint(0, 15), -5, 5),))
check("quicksort (three-way)", quicksort3, sorted, lambda: (ri(R.randint(0, 15), 0, 3),))
check("quickselect", quickselect, lambda a, k: sorted(a)[k], lambda: (lambda a: (a, R.randrange(len(a))))(ri(R.randint(1, 15), -5, 5)))
check("median of medians", median_of_medians_select, lambda a, k: sorted(a)[k], lambda: (lambda a: (a, R.randrange(len(a))))(ri(R.randint(1, 40), -9, 9)))
check("counting sort (stable)", lambda a: counting_sort(a, lambda t: t[0], 4), lambda a: sorted(a, key=lambda t: t[0]), lambda: ([(R.randint(0, 3), i) for i in range(R.randint(0, 12))],))
check("radix sort (signed)", radix_sort, sorted, lambda: (ri(R.randint(0, 15), -999, 999),))
check("bucket sort", bucket_sort, sorted, lambda: ([R.random() for _ in range(R.randint(0, 20))],))
def ksorted():                                         # displace each element of a sorted array by at most k positions
    n, k = R.randint(0, 15), R.randint(1, 3); s = sorted(R.sample(range(100), n))
    order = sorted(range(n), key=lambda i: i + R.uniform(0, k)); a = [s[i] for i in order]
    assert all(abs(i - s.index(x)) <= k for i, x in enumerate(a)); return a, k
check("sort a k-sorted array (heap)", sort_k_sorted, lambda a, k: sorted(a), ksorted)
check("merge sorted arrays in place", lambda a, b: merge_into(a + [0] * len(b), len(a), b), lambda a, b: sorted(a + b), lambda: (sorted(ri(R.randint(0, 6), 0, 9)), sorted(ri(R.randint(0, 6), 0, 9))))
check("count smaller after self", count_smaller_after, lambda a: [sum(a[j] < a[i] for j in range(i + 1, len(a))) for i in range(len(a))], lambda: (ri(R.randint(0, 12), -5, 5),))
check("reverse pairs", reverse_pairs, lambda a: sum(a[i] > 2 * a[j] for i in range(len(a)) for j in range(i + 1, len(a))), lambda: (ri(R.randint(0, 12), -9, 9),))
check("largest number", largest_number, lambda nums: max(("".join(map(str, p)) for p in itertools.permutations(nums)), key=lambda s: (len(s), s)).lstrip("0") or "0", lambda: (ri(R.randint(1, 6), 0, 120),))
check("Russian doll envelopes", russian_doll, doll_ref, lambda: ([(R.randint(1, 5), R.randint(1, 5)) for _ in range(R.randint(0, 6))],))
check("coordinate compression", compress, lambda a: [sorted(set(a)).index(x) for x in a], lambda: (ri(R.randint(0, 12), -1000, 1000),))
for n in (8, 64, 1024):
    comparisons = 0; merge_sort(R.sample(range(n), n))
    print(f"n = {n:5d}: merge sort used {comparisons} comparisons; lower bound log2(n!) = {math.lgamma(n + 1) / math.log(2):.0f}; n log2 n = {n * math.log2(n):.0f}")
```

Every sorting function matches Python's `sorted` on random arrays (with many duplicates for three-way quicksort); stability is checked by sorting (key, original index) pairs; selection matches indexing the sorted array; inversion, reverse-pair, and smaller-after-self counts match quadratic counting; the largest-number and envelope results match exhaustive search over permutations.

## Graded practice: binary search, sorting and intervals

The first exercises need only the definitions and a pencil. The later ones are at interview level. Their themes are common in published question collections, but no company is named because we have not confirmed where a given question was asked. Before reading a solution, say aloud what stays true after each step of your algorithm.

### Warm-up

**Exercise 113.10.** For $[1,3,3,5,8]$, give the lower bound and the upper bound of 3, of 4 and of 9. What does each difference mean?

*Solution.* For 3 they are 1 and 3, and the difference 2 is the number of copies. For 4 both are 3: there are no copies, and 4 would be inserted at position 3. For 9 both are 5, one past the last position. Reading `a[5]` would fail, so check the index before using it.

**Exercise 113.11 (debugging).** This lower bound works on many inputs and sometimes never returns. Find an input with two elements on which it hangs, and repair it.

```python
# fragment
def lower_bound(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] >= x: hi = mid
        else: lo = mid
    return lo
```

*Solution.* Take `a = [1, 3]` and `x = 4`. First `mid = 1`, and 3 is too small, so `lo = 1`. Now `lo = 1`, `hi = 2`, and `mid` is again 1, so nothing changes, forever. Because `mid` rounds down, it can equal `lo`. When the element at `mid` is too small, `mid` itself is excluded, so the right update is `lo = mid + 1`.

**Exercise 113.12.** Count the inversions of $[3,1,4,2]$. How many shifts does insertion sort make? What is the largest possible number of inversions of $n$ elements?

*Solution.* The pairs are (3,1), (3,2) and (4,2), so there are three inversions and three shifts. In the reversed array every pair is an inversion, which gives $n(n-1)/2$, 6 for four elements.

**Exercise 113.13.** Merge $[1,4]$, $[4,6]$ and $[7,8]$ once with touching intervals counted as overlapping and once without. Which comparison changes?

*Solution.* With touching counted, the result is $[1,6],[7,8]$. Without, all three stay separate. The test "next start `<=` last end" becomes "next start `<` last end". The intervals $[4,6]$ and $[7,8]$ stay apart in both cases, unless the numbers are whole days and consecutive days should be joined; then the test uses the last end plus one. Ask.

**Exercise 113.14.** What is the smallest number of comparisons that could possibly sort 4 and 5 elements in the worst case, according to the counting bound?

*Solution.* There are $4!=24$ orders. Four comparisons separate at most 16 cases, five separate 32, so at least 5. For five elements there are 120 orders, $2^6=64$ is too few and $2^7=128$ is enough, so at least 7. The bound says only that fewer is impossible. For these two sizes, methods that reach 5 and 7 are known.

**Exercise 113.15.** Choose a sorting method for each case and give the reason: an almost sorted list of 30 elements; ten million bytes with values 0 to 255; a linked list; a file ten times larger than memory; people by age with ties in their original order.

*Solution.* Insertion sort for the short almost sorted list, because it makes few shifts. Counting sort for the bytes, with only 256 counters. Merge sort for the linked list, because it reads from front to back and needs no random access. External merge sort for the file: sort pieces that fit in memory, then merge them. Any stable sort for the last case, and in Python simply the built-in one.

### Interview level

**Exercise 113.16 (coding).** In a sorted array, return the first and last position of a target, or $(-1,-1)$. Do it in $O(\log n)$ even when all elements are equal.

*Solution.* Find the target with ordinary binary search and then walk left and right, and an array of equal elements costs $O(n)$. Use two boundary searches instead. The last position is one before the first element that is at least `target + 1` for integers, so a single function is enough.

```python
import random as _g113r
_g113rng = _g113r.Random(113)

def g113_lower(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] >= x: hi = mid
        else: lo = mid + 1
    return lo

def g113_range(a, x):
    first = g113_lower(a, x)
    if first == len(a) or a[first] != x:
        return (-1, -1)
    return (first, g113_lower(a, x + 1) - 1)

assert g113_range([5, 7, 7, 8, 8, 10], 8) == (3, 4) and g113_range([], 0) == (-1, -1)
for _ in range(2000):
    a = sorted(_g113rng.randint(0, 6) for _ in range(_g113rng.randint(0, 10))); x = _g113rng.randint(-1, 7)
    where = [i for i, v in enumerate(a) if v == x]
    assert g113_range(a, x) == ((where[0], where[-1]) if where else (-1, -1))
```

**Exercise 113.17 (coding).** Return the $k$ elements of a sorted array closest to $x$, in sorted order, with ties going to the smaller element. Avoid expanding outwards one element at a time: use $O(\log(n-k)+k)$.

*Solution.* The answer is a block of $k$ neighbours, so search for its left end $i$, which lies between 0 and $n-k$. Compare the block starting at $i$ with the block starting at $i+1$. They share all elements except two: the first has $a_i$, the second $a_{i+k}$. If $a_i$ is at least as close, that is, $x-a_i\le a_{i+k}-x$, moving right brings no gain. As $i$ grows, $a_i$ and $a_{i+k}$ both grow, so $x-a_i$ falls and $a_{i+k}-x$ rises. The answers are therefore no, ..., no, yes, ..., yes, and we want the first yes. Do not take absolute values here. With $a=[1,1,2,2,2,2,2,3,3]$, $x=3$ and $k=3$, the values $a_i$ and $a_{i+k}$ can both be 2; the signed test compares $1\le-1$, answers no and correctly moves right, while absolute values would report a tie and stop too early.

```python
def g113_closest(a, k, x):
    lo, hi = 0, len(a) - k
    while lo < hi:
        i = (lo + hi) // 2
        if x - a[i] <= a[i + k] - x: hi = i
        else: lo = i + 1
    return a[lo:lo + k]

assert g113_closest([1, 2, 3, 4, 5], 4, 3) == [1, 2, 3, 4]
assert g113_closest([1, 1, 2, 2, 2, 2, 2, 3, 3], 3, 3) == [2, 3, 3]
for _ in range(3000):
    a = sorted(_g113rng.randint(0, 9) for _ in range(_g113rng.randint(1, 10)))
    k = _g113rng.randint(1, len(a)); x = _g113rng.randint(-2, 11)
    assert g113_closest(a, k, x) == sorted(sorted(a, key=lambda v: (abs(v - x), v))[:k])
```

**Exercise 113.18 (coding).** Return the index of a target in a rotated sorted array with distinct values, or −1. Then say what your code does when the array was not rotated.

*Solution.* One of the two halves is always sorted; test whether the target is inside it. If the array was not rotated, the left half is sorted at every step, and the method becomes ordinary binary search. The comparison `a[lo] <= a[mid]` needs the equality for a range of one or two elements, where `lo` equals `mid`.

```python
def g113_rotated(a, x):
    lo, hi = 0, len(a) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if a[mid] == x:
            return mid
        if a[lo] <= a[mid]:                          # left half is sorted
            if a[lo] <= x < a[mid]: hi = mid - 1
            else: lo = mid + 1
        else:                                        # right half is sorted
            if a[mid] < x <= a[hi]: lo = mid + 1
            else: hi = mid - 1
    return -1

for n in range(8):
    for shift in range(max(n, 1)):
        base = [2 * i for i in range(n)]; a = base[shift:] + base[:shift]
        for x in range(-1, 2 * n + 1):
            assert g113_rotated(a, x) == (a.index(x) if x in a else -1)
```

**Exercise 113.19 (coding).** Split an array of nonnegative integers into exactly $k$ nonempty consecutive parts so that the largest part sum is as small as possible.

*Solution.* Ask instead: with a limit $c$ on each sum, how many parts are needed? Filling each part as far as possible gives the smallest number. If that number is at most $k$, the limit is enough: parts can be cut further to reach exactly $k$, and cutting never increases a sum, since the numbers are nonnegative. A larger limit never needs more parts, so the answers are monotone. For $[7,2,5,10,8]$ and $k=2$, the limit 18 gives $7+2+5$ and $10+8$. The limit 17 needs three parts. The answer is 18.

```python
def g113_split(nums, k):
    def parts(limit):
        count, total = 1, 0
        for v in nums:
            if total + v > limit:
                count += 1; total = 0
            total += v
        return count
    lo, hi = max(nums), sum(nums)
    while lo < hi:
        mid = (lo + hi) // 2
        if parts(mid) <= k: hi = mid
        else: lo = mid + 1
    return lo

from itertools import combinations as _g113comb
assert g113_split([7, 2, 5, 10, 8], 2) == 18
for _ in range(1500):
    a = [_g113rng.randint(0, 9) for _ in range(_g113rng.randint(1, 7))]; k = _g113rng.randint(1, len(a))
    slow = min(max(sum(a[i:j]) for i, j in zip((0,) + c, c + (len(a),)))
               for c in _g113comb(range(1, len(a)), k - 1))
    assert g113_split(a, k) == slow
```

**Exercise 113.20 (coding).** Among all pairs of elements, find the $k$-th smallest absolute difference without listing the pairs.

*Solution.* Combine two ideas of this chapter. Counting the pairs with difference at most $d$ is easy on a sorted array: for each right end, move the left pointer until the difference is at most $d$, and add the number of elements between them. The count grows with $d$, so search for the first $d$ whose count reaches $k$. For $[1,3,1]$ the differences are 0, 2, 2. The cost is $O(n\log n+n\log R)$, where $R$ is the largest difference.

```python
def g113_pair_distance(nums, k):
    a = sorted(nums)
    def count(d):
        left = total = 0
        for right, v in enumerate(a):
            while v - a[left] > d: left += 1
            total += right - left
        return total
    lo, hi = 0, a[-1] - a[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if count(mid) >= k: hi = mid
        else: lo = mid + 1
    return lo

assert g113_pair_distance([1, 3, 1], 1) == 0
for _ in range(1500):
    a = [_g113rng.randint(0, 20) for _ in range(_g113rng.randint(2, 8))]
    every = sorted(abs(x - y) for x, y in _g113comb(a, 2)); k = _g113rng.randint(1, len(every))
    assert g113_pair_distance(a, k) == every[k - 1]
```

**Exercise 113.21 (coding).** Implement "insert interval" for a sorted disjoint list, and the intersection of two such lists. Touching intervals overlap.

*Solution.* Insertion has three phases: copy what ends before the new interval, absorb what overlaps it, copy the rest. For the intersection, move past the interval that ends first. The test below marks integer points and half points, so that $[1,2],[3,4]$ and $[1,4]$ are not confused.

```python
def g113_insert(iv, new):
    out, i, (s, e) = [], 0, new
    while i < len(iv) and iv[i][1] < s:
        out.append(iv[i]); i += 1
    while i < len(iv) and iv[i][0] <= e:
        s, e = min(s, iv[i][0]), max(e, iv[i][1]); i += 1
    return out + [(s, e)] + iv[i:]

def g113_intersect(A, B):
    i = j = 0; out = []
    while i < len(A) and j < len(B):
        s, e = max(A[i][0], B[j][0]), min(A[i][1], B[j][1])
        if s <= e: out.append((s, e))
        if A[i][1] < B[j][1]: i += 1
        else: j += 1
    return out

def g113_points(iv):                                 # doubled coordinates include the half points
    return {p for s, e in iv for p in range(2 * s, 2 * e + 1)}

def g113_disjoint():
    cuts = sorted(_g113rng.sample(range(16), 2 * _g113rng.randint(0, 5)))
    return list(zip(cuts[::2], cuts[1::2]))

assert g113_insert([(1, 2), (3, 5), (6, 7), (9, 10)], (4, 8)) == [(1, 2), (3, 8), (9, 10)]
assert g113_intersect([(1, 5), (8, 12)], [(2, 3), (4, 10)]) == [(2, 3), (4, 5), (8, 10)]
for _ in range(2000):
    A, B = g113_disjoint(), g113_disjoint(); s = _g113rng.randint(0, 14); new = (s, s + _g113rng.randint(0, 5))
    got = g113_insert(A, new)
    assert g113_points(got) == g113_points(A) | g113_points([new])
    assert all(p[1] < q[0] for p, q in zip(got, got[1:]))
    assert g113_points(g113_intersect(A, B)) == g113_points(A) & g113_points(B)
```

**Exercise 113.22 (coding).** Each employee has a list of busy intervals. Return the finite gaps during which everybody is free.

*Solution.* Whose meeting it is does not matter. Put all intervals together, sort by start, and keep the latest end seen so far. If the next interval starts after that end, the time between is free for all. This is the merge scan, with the gaps reported instead of the blocks. It takes $O(n\log n)$ for $n$ intervals in total. If each list is already sorted, a heap over the lists reduces this to $O(n\log m)$ for $m$ employees (Chapter 115).

```python
def g113_free_time(schedules):
    busy = sorted(iv for person in schedules for iv in person)
    out, end = [], None
    for s, e in busy:
        if end is not None and s > end: out.append((end, s))
        end = e if end is None else max(end, e)
    return out

assert g113_free_time([[(1, 2), (5, 6)], [(1, 3)], [(4, 10)]]) == [(3, 4)]
for _ in range(1000):
    people = [g113_disjoint() for _ in range(_g113rng.randint(1, 3))]
    every = [iv for p in people for iv in p]
    free = {x for x in range(32) if every and min(s for s, _ in every) * 2 < x < max(e for _, e in every) * 2
            and not any(2 * s <= x <= 2 * e for s, e in every)}
    assert {x for s, e in g113_free_time(people) for x in range(2 * s + 1, 2 * e)} == free
```

**Exercise 113.23 (debugging).** A colleague's merge function returns `[[1, 3], [4, 5]]` for `[[1, 10], [2, 3], [4, 5]]`. Which line is wrong, and which test would have caught it?

```python
# fragment
for s, e in sorted(intervals):
    if out and s <= out[-1][1]:
        out[-1][1] = e
    else:
        out.append([s, e])
```

*Solution.* The end must be `max(out[-1][1], e)`. The interval $[2,3]$ is contained in $[1,10]$ and shortened it to $[1,3]$, after which $[4,5]$ looked separate. Tests in which each interval ends later than the previous one never show the fault. Always include one interval contained in another, two that touch, and duplicates.

**Exercise 113.24.** A list of one million numbers is sorted once and then queried. Each query asks whether a number is present. Would you use binary search or a hash set? When does the answer change?

*Solution.* For presence only, a hash set answers in expected constant time, against about 20 comparisons. Keep the sorted array if the queries also ask for the next larger value, for the number of values in a range, or for the $k$-th value, because a hash set keeps no order. The sorted array also uses less memory. If numbers are inserted all the time, inserting into a sorted array moves up to a million elements each time, and a balanced tree or a similar ordered structure is better (Chapter 124).

The next block recomputes the small examples of this chapter, so that a wrong digit in the text would stop it.

```python
def g113_check_examples():
    import bisect as b
    trace, lo, hi, a = [], 0, 6, [1, 3, 3, 5, 8, 9]
    while lo < hi:
        mid = (lo + hi) // 2; trace.append((lo, hi, mid))
        if a[mid] >= 5: hi = mid
        else: lo = mid + 1
    assert trace == [(0, 6, 3), (0, 3, 1), (2, 3, 2)] and lo == 3
    assert [len(bin(n)) - 2 for n in (1000, 10**6)] == [10, 20]
    hours = lambda s: [(p + s - 1) // s for p in (3, 6, 7, 11)]
    assert hours(3) == [1, 2, 3, 4] and hours(4) == [1, 2, 2, 3]
    def days(cap):
        out, cur = [], []
        for w in range(1, 11):
            if sum(cur) + w > cap: out.append(cur); cur = []
            cur.append(w)
        return out + [cur]
    assert days(15) == [[1, 2, 3, 4, 5], [6, 7], [8], [9], [10]]
    assert days(14) == [[1, 2, 3, 4], [5, 6], [7], [8], [9], [10]]
    def placed(d):
        out = []
        for p in (1, 2, 4, 8, 9):
            if not out or p - out[-1] >= d: out.append(p)
        return out
    assert placed(3) == [1, 4, 8] and placed(4) == [1, 8]
    table = sorted(i * j for i in (1, 2, 3) for j in (1, 2, 3))
    assert table == [1, 2, 2, 3, 3, 4, 6, 6, 9] and [b.bisect_right(table, v) for v in (2, 3, 4, 5)] == [3, 5, 6, 6]
    assert sorted([1, 3, 8, 7, 9, 10, 11])[3] == 8
    inv = lambda x: sum(x[i] > x[j] for j in range(len(x)) for i in range(j))
    assert inv([4, 1, 3, 1]) == 4 and inv([3, 1, 4, 2]) == 3 and inv([2, 5, 8, 1, 3, 9]) == 5
    p, k = [5, 2, 8, 1, 4], 0
    for j in range(4):
        if p[j] < p[4]: p[k], p[j] = p[j], p[k]; k += 1
    p[k], p[4] = p[4], p[k]; assert p == [2, 1, 4, 5, 8]
    first = sorted([31, 12, 21, 32], key=lambda v: v % 10)
    assert first == [31, 21, 12, 32] and sorted(first, key=lambda v: v // 10) == [12, 21, 31, 32]
    assert wiggle([3, 5, 2, 1, 6, 4]) == [3, 5, 1, 6, 2, 4]
    assert wiggle_strict([1, 5, 1, 1, 6, 4]) == [1, 6, 1, 5, 1, 4] and wiggle_strict([1, 2, 2, 3]) == [2, 3, 1, 2]
    d, lt, i, gt, rows = [2, 0, 2, 1, 0], 0, 0, 5, []
    while i < gt:
        before = (lt, i, gt, d[i])
        if d[i] < 1: d[lt], d[i] = d[i], d[lt]; lt += 1; i += 1
        elif d[i] > 1: gt -= 1; d[gt], d[i] = d[i], d[gt]
        else: i += 1
        rows.append(before + (d[:],))
    assert rows == [(0, 0, 5, 2, [0, 0, 2, 1, 2]), (0, 0, 4, 0, [0, 0, 2, 1, 2]), (1, 1, 4, 0, [0, 0, 2, 1, 2]),
                    (2, 2, 4, 2, [0, 0, 1, 2, 2]), (2, 2, 3, 1, [0, 0, 1, 2, 2])]
    def peak(meet, ends_first):
        ev = sorted([(s, ends_first, 1) for s, _ in meet] + [(e, not ends_first, -1) for _, e in meet])
        run, best = 0, 0
        for _, _, step in ev: run += step; best = max(best, run)
        return best
    assert peak([(0, 30), (5, 10), (10, 20), (15, 25)], True) == 3
    assert peak([(5, 10), (10, 20)], True) == 1 and peak([(5, 10), (10, 20)], False) == 2
    H = lambda n: sum(1 / j for j in range(1, n + 1))
    assert abs(3 * (2 * H(2) + 4 / 3 - 4) - 1) < 1e-12
    d, seq = 1000, []
    while d: d //= 2; seq.append(d)
    assert seq == [500, 250, 125, 62, 31, 15, 7, 3, 1, 0]
    ge = lambda x: [x[i] >= x[i + 1] for i in range(len(x) - 1)]
    assert ge([1, 1, 2, 2, 1]) == [True, False, True, True] and ge([1, 2, 4, 4, 3]) == [False, False, True, True]
    def hoare(x):
        x, pv, i, j, out = x[:], x[0], -1, len(x), []
        while True:
            i += 1; j -= 1
            while x[i] < pv: i += 1
            while x[j] > pv: j -= 1
            if i >= j: return out, x[:j + 1], x[j + 1:]
            x[i], x[j] = x[j], x[i]; out.append(x[:])
    assert hoare([5, 2, 8, 1, 4]) == ([[4, 2, 8, 1, 5], [4, 2, 1, 8, 5]], [4, 2, 1], [8, 5])
    assert hoare([7] * 4)[1:] == ([7, 7], [7, 7])
    x, passes = [4, 1, 3, 1], []
    for j in range(3):
        if x[j] > x[j + 1]: x[j], x[j + 1] = x[j + 1], x[j]
        passes.append(x[:])
    assert passes == [[1, 4, 3, 1], [1, 3, 4, 1], [1, 3, 1, 4]]
    assert [int(4 * v) for v in (0.42, 0.11, 0.87, 0.13)] == [1, 0, 3, 0]
    kept, removed, end = [], 0, float("-inf")
    for s, t in [(1, 2), (2, 3), (1, 3), (3, 4)]:
        if s >= end: kept.append((s, t)); end = t
        else: removed += 1
    assert kept == [(1, 2), (2, 3), (3, 4)] and removed == 1
    C = lambda n: 2 * (n + 1) * sum(1 / i for i in range(1, n + 1)) - 4 * n
    assert round(C(1000)) == 10986 and round(650 / C(1000), 2) == 0.06 and round(0.648e6 / C(10**6), 3) == 0.026
    assert 5 + 2 * 4 == 3 * 10 // 2 - 2 == 13 and 9 + 9 == 18
    return 'small examples confirmed'

print(g113_check_examples())
```

## Fundamentals and follow-up

### Binary search boundaries

**Fundamentals.** In $[1,3,3,8]$, what is the first index with value at least 3?

**Follow-up.** Describe a lower-bound search on a sorted list, including its answer when all values are smaller than the target.

### Worked solutions

**Fundamentals.** Index 1 under zero-based indexing. The second occurrence is later and must not replace the first.

**Follow-up.** Initially set candidate interval $[l,r)=[0,n)$, where $n$ is list length. Test its midpoint $m$. If the value at $m$ is too small, move $l$ to $m+1$ because all earlier entries are too small. Otherwise set $r=m$ and retain $m$ as the current boundary candidate. When the interval empties, $l$ is the first eligible index or $n$ when none qualifies.

## Further reading

Jon Bentley, *Programming Pearls* (2nd edition, 1999), column 4 ("Writing correct programs", on binary search). Joshua Bloch, "Extra, extra, read all about it: nearly all binary searches and mergesorts are broken" (Google Research blog, 2006), on midpoint overflow. Robert Sedgewick and Kevin Wayne, *Algorithms* (4th edition, 2011), chapter 2 (sorting, three-way quicksort). Manuel Blum, Robert Floyd, Vaughan Pratt, Ronald Rivest and Robert Tarjan, "Time bounds for selection" (Journal of Computer and System Sciences, 1973). David Musser, "Introspective sorting and selection algorithms" (Software: Practice and Experience, 1997). Tim Peters, "listsort.txt" (CPython source), on Timsort.

**Primary course material (Appendix G).** [G02: MIT 6.006 Introduction to Algorithms, Spring 2020: lecture and recitation notes](source:G02); [G03: Open Data Structures (pseudocode edition)](source:G03); [G04: Competitive Programmer's Handbook](source:G04).
