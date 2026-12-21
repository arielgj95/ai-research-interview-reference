# Arrays, hashing, two pointers, sliding windows, and prefix sums

A range-update problem might ask you to add a value to a long stretch of an array. Doing that element by element is easy to understand, but nearby updates can repeat a great deal of work. Recording where each update begins and ends gives you a different representation of the same changes.

Look for the information each problem needs you to retain. A dictionary keeps counts or positions. Two pointers mark a changing range. A prefix sum records what has happened up to each position. The worked examples show how those choices turn into an algorithm and why they work.

## Arrays as a data structure

An array stores elements contiguously, so element $i$ is found by address arithmetic in $O(1)$ time; this **random access** is what distinguishes arrays from linked lists (Chapter 112). Searching an unsorted array for a value takes $O(n)$; inserting or deleting in the middle shifts the following elements, $O(n)$; appending to a dynamic array is $O(1)$ amortized (Chapter 106). Contiguity also gives **locality**: scanning an array sequentially is fast on real hardware because consecutive elements share cache lines, which is why array-based algorithms often beat pointer-based ones with the same asymptotic complexity.

Strings in Python are immutable arrays of characters (Chapter 106). Problems that "modify a string in place" are solved on a list of characters, joined at the end.

## Hashing: from search to lookup

The **complement pattern** is the single most frequent idea in array problems: when the brute force, for each element, searches the rest of the array for a partner that satisfies a condition, store the elements seen so far in a hash map or set keyed by what a future partner will look for. The search becomes an $O(1)$ expected lookup and the algorithm becomes linear.

**Two Sum.** Given `nums` and `target`, return indices $i< j$ with `nums[i] + nums[j] == target`. For each $j$, the partner must equal `target - nums[j]`; a dictionary from value to index over the elements before $j$ finds it. The invariant "the dictionary contains exactly the elements at indices less than $j$" requires checking before inserting (Chapter 105 traced this). $O(n)$ expected time, $O(n)$ space. If the array is sorted, two pointers give $O(1)$ space (below).

**Contains duplicate** uses a set: return true as soon as an element is already in it. **Frequency maps** (`Counter`) answer counting questions: whether two strings are anagrams (equal counters, $`O(n)`$), the first unique character (count, then scan for count 1), whether a ransom note can be built from a magazine (counter subtraction).

**Group anagrams.** Words are anagrams if their sorted letters are equal, so group by the key `tuple(sorted(word))` ($O(L\log L)$ per word) or, for lowercase letters, by the tuple of 26 counts ($O(L)$ per word). The key choice is the problem: a key must be equal for exactly the words that belong together, and hashable.

**Longest consecutive sequence.** Given unsorted integers, find the length of the longest run of consecutive values (in any positions). Sorting gives $O(n\log n)$. With a set, start counting only from values $v$ whose predecessor $v-1$ is absent (the starts of runs), and count upwards while $v+1,v+2,\dots$ are present. Each value is visited at most twice (once as a candidate start, once while counting up from its run's start), so the algorithm is $O(n)$ expected. The "only start from run starts" condition is what prevents quadratic behaviour; without it, counting up from every element costs $O(n^2)$ on a single long run.

**Designing keys.** Many hashing problems reduce to choosing a canonical key: sorted letters for anagrams; the tuple of differences between consecutive characters for "shifted strings" (groups like `abc`, `bcd`); a pair `(row // 3, col // 3)` for the box of a Sudoku cell; the normalized slope `(dy // g, dx // g)` with a sign convention for points on a line through a given point (avoid floating-point slopes, Chapter 106). A good key is canonical (all equivalent inputs map to it), discriminating (non-equivalent inputs do not) and hashable.

## Two pointers

Two pointers maintain two indices that move monotonically, so that the total movement is $O(n)$, while an invariant guarantees that no candidate answer is skipped. Three configurations are common: pointers at both ends moving inwards (sorted arrays, palindromes); a slow and a fast pointer moving in the same direction (in-place filtering, linked lists in Chapter 112); and one pointer per input sequence (merging).

**Valid palindrome.** Compare characters from both ends, skipping non-alphanumeric characters and ignoring case, moving inwards; $O(n)$ time, $O(1)$ space.

**Two Sum on a sorted array.** Start with `left = 0`, `right = n - 1`. If the sum is too small, increase `left`; if too large, decrease `right`; if equal, done. Why is it safe to discard `left` when the sum is too small? Because `nums[left] + nums[right]` is the largest sum available for `left` (all other partners are at most `nums[right]`), so if it is below the target, `left` cannot be part of any solution with the remaining elements. Symmetrically for `right`. The invariant is: **if a solution exists, it lies within `[left, right]`**. Each step discards one index, so at most $n-1$ steps.

**3Sum.** Find all unique triples summing to zero. Sort, fix the first element `nums[i]` (skipping repeated values of `i` to avoid duplicate triples), and solve two-sum for `-nums[i]` on the suffix with two pointers, skipping repeated values after each found pair. $O(n^2)$ time, which is believed optimal up to subpolynomial factors for 3Sum in general (the 3SUM conjecture). The duplicate-skipping logic is where most bugs occur; the laboratory tests it against a brute force.

**Container with most water.** Choose two lines maximizing `min(h[i], h[j]) * (j - i)`. Start at both ends; move the pointer at the shorter line inwards. Justification: the area of the shorter line with any line between the pointers is at most its current area, because the width shrinks and the height is capped by the shorter line; so the shorter line can be discarded. $O(n)$.

**Trapping rain water** has a two-pointer solution that combines these ideas (Chapter 112 gives it with the monotonic-stack alternative).

**In-place filtering with read and write pointers.** To remove all occurrences of a value, remove duplicates from a sorted array, or move zeros to the end while keeping order, keep a `write` index of the next free position of the output and a `read` index scanning the input: whenever `nums[read]` should be kept, copy it to `nums[write]` and advance `write`. Invariant: `nums[:write]` is the correct output for `nums[:read]`. $O(n)$ time, $O(1)$ space, stable. For "remove duplicates allowing at most two", keep `nums[read]` if `write < 2` or `nums[read] != nums[write - 2]`.

**Merging two sorted arrays** in place into the first array, which has room at its end: fill from the back, comparing the largest remaining elements, so that writes never overwrite unread elements of the first array.

## Sliding windows

![A window update on abcabcbb preserves uniqueness and a monotone left boundary.](../diagrams/dsa-window-invariant.pdf)


A sliding window is a contiguous range `[left, right]` of an array or string whose aggregate (sum, counts, number of distinct elements) is maintained incrementally as `right` advances and `left` advances to restore a condition. It applies when the question concerns contiguous subarrays and the condition is **monotone in the window**: if a window is valid, every smaller window inside it is valid (for "at most" constraints), or if a window is valid, every larger window containing it is valid (for "at least" constraints). Monotonicity is what allows `left` to move only forward.

**Fixed-size windows.** For the maximum sum of $k$ consecutive elements, add `nums[right]` and subtract `nums[right - k]` at each step: $O(n)$ instead of $O(nk)$. Fixed windows also detect permutations: "does `s2` contain a permutation of `s1`?" slides a window of length `len(s1)` over `s2` and compares character counts; maintaining the number of characters whose counts match makes each step $O(1)$ rather than $O(26)$.

**Variable-size windows: longest valid window.** The template:

```python
# fragment
left = 0
for right in range(n):
    add(nums[right])
    while not valid():
        remove(nums[left]); left += 1
    best = max(best, right - left + 1)
```

The reasoning has two parts. During the shrinking loop, test each candidate start in increasing order and discard it only if the resulting window is invalid. If deleting items cannot spoil an already valid window, the first valid start gives the longest valid window among the starts still under consideration. Why can starts discarded on earlier iterations stay discarded? For an at-most condition of this kind, extending an invalid window cannot make it valid: if the extension were valid, its shorter subwindow would be valid too. Thus an earlier rejection still applies to the larger right endpoint. The invariant is that after shrinking, the current start is the earliest valid one, provided there is a valid window. A practical implementation also needs a contract for an empty window when no nonempty window works. The running time is linear when every addition, removal and check takes constant time, because each element enters the window once and leaves at most once.

For example, find the longest run with sum at most 5 in $[2,4,1,1]$. After reading 2 the sum is 2. Adding 4 makes 6, so remove the initial 2 and keep the window containing only 4. Adding the first 1 gives a valid sum of 5 and length two. Adding the second 1 makes 6 again, so remove 4 and keep the last two entries. There is no longer valid window: its earlier start was already too large before the right endpoint advanced, and all values added were nonnegative.

That proof explains the failure on signed data. For $[5,-4]$ with a limit of 2, the sum of the first window is 5, so the shrinking loop discards its start. The next value would have brought the sum down to 1 if that start had been retained. An invalid window can become valid when extended, invalidating the exact step of the proof that allows starts to be forgotten.

*Longest substring without repeating characters.* The window is valid if all its characters are distinct. Maintain the set of characters in the window; when `s[right]` is already present, remove characters from the left until it is not. An optimized version stores the last index of each character and jumps `left` directly to one past the previous occurrence of `s[right]`, provided that occurrence is inside the window (`left = max(left, last[ch] + 1)`; the `max` prevents moving `left` backwards when the previous occurrence is already outside the window, a classic bug). A trace on `"abba"` makes the `max` necessary:

| `right` | `ch` | `last` before | `left` after update | window | best |
|---|---|---|---|---|---|
| 0 | a | {} | 0 | "a" | 1 |
| 1 | b | {a:0} | 0 | "ab" | 2 |
| 2 | b | {a:0, b:1} | max(0, 1+1) = 2 | "b" | 2 |
| 3 | a | {a:0, b:2} | max(2, 0+1) = 2 | "ba" | 2 |

Without the `max`, the last step would set `left = 1`, giving the window `"bba"` with a repeated character and a wrong answer of 3.

*Longest repeating character replacement.* Given `s` and `k`, find the longest substring that can be made of one repeated character by replacing at most `k` characters. A window is valid if `length - max_count <= k`, where `max_count` is the count of its most frequent character. A subtle optimization keeps `max_count` as the maximum count ever seen, without decreasing it when the window shrinks: the answer only grows when a window with a larger `max_count` appears, so a stale (too large) `max_count` can only keep the window from shrinking, never make the reported best too large. This is a good example of an invariant weaker than "the window is valid" that still yields the right answer, and of the need to argue such optimizations carefully.

**Variable-size windows: shortest valid window.** For "at least" conditions, shrink while the window remains valid, recording the length before each shrink:

*Minimum size subarray sum* (positive numbers, sum at least `target`): add `nums[right]`; while the sum is at least `target`, record the length and remove `nums[left]`. $O(n)$.

*Minimum window substring* (the shortest substring of `s` containing all characters of `t` with multiplicity): maintain counts of needed characters and the number of distinct characters whose requirement is satisfied (`formed`); when all are satisfied, shrink from the left while they remain satisfied, recording the shortest window. Each character enters and leaves the window once: $O(|s|+|t|)$.

**Counting windows: "exactly $k$" as a difference of "at most".** The number of subarrays with exactly $k$ distinct values is not monotone in the window, but "at most $k$ distinct" is: for each `right`, all windows ending at `right` and starting at or after the smallest valid `left` qualify, which is `right - left + 1` windows. Hence

```math
N_{\text{exactly }k}=N_{\text{at most }k}-N_{\text{at most }k-1},
```

where $N$ denotes the number of subarrays with the stated number of distinct values. The same identity counts subarrays with exactly $k$ odd numbers, or binary subarrays with sum exactly $k$ (Exercise 105.3 used it for sums of non-negative integers).

**When windows fail.** With negative numbers, a sum condition is not monotone (adding an element can decrease the sum), so the sliding window is invalid for "longest subarray with sum at most $k$" or "subarray sum equals $k$" over arbitrary integers; prefix sums with hashing or with a monotonic deque are needed. Saying this when asked to apply a window to signed data is a strong signal; the original edition highlighted the question "can the values be negative?" for this reason.

### Jump directly over the previous occurrence

To find the longest substring with no repeated character, store the last position where each character appeared. When reading a character again, set the left boundary to the larger of its current value and one past the previous occurrence. Taking the maximum matters. In abba the second b moves the left boundary to position 2. At the final a, its previous occurrence is position 0, already outside the window. Moving the boundary back to 1 would put both b characters into the window. The longest valid length is 2.

```python
def longest_distinct_jump(text):
    last_seen = {}
    left = 0
    best = 0
    for right, char in enumerate(text):
        left = max(left, last_seen.get(char, -1) + 1)
        last_seen[char] = right
        best = max(best, right - left + 1)
    return best

assert longest_distinct_jump("") == 0
assert longest_distinct_jump("abba") == 2
assert longest_distinct_jump("dvdf") == 3
```

After each update, the current window is the longest distinct suffix of the prefix seen so far. Extending an earlier boundary would include the new character twice or preserve an earlier duplicate. The loop reads the text once and updates a dictionary of at most one position per distinct character.

## Prefix sums

Define $P_0=0$ and $P_{i+1}=P_i+a_i$, so $P_j=\sum_{t< j}a_t$ is the sum of the first $j$ elements. Then the sum of the subarray $a_l,\dots,a_r$ is

```math
\sum_{t=l}^{r}a_t=P_{r+1}-P_l,
```

for every $0\le l\le r< n$, including $l=0$, which is why the extra leading zero is used: it makes the formula uniform with no special case for subarrays starting at the beginning. After $O(n)$ preprocessing, any range sum is $O(1)$. Python's `itertools.accumulate(a, initial=0)` builds the array.

**Prefix sums plus hashing.** Questions about subarrays with a given sum become questions about pairs of prefix sums: a subarray from $l$ to $r$ has sum $k$ if and only if $P_{r+1}-P_l=k$, so counting such subarrays means counting, for each $j$, earlier prefix sums equal to $P_j-k$ (the worked interview of Chapter 105). Variants:

*Longest subarray with sum* $`k`$: store the earliest index of each prefix sum; for each $j$, if $P_j-k$ was seen at index $i$, the subarray from $i$ to $j-1$ has sum $k$ and length $j-i$.

*Subarray sum divisible by* $`k`$ or *continuous subarray sum* (a subarray of length at least two whose sum is a multiple of $k$): two prefix sums with equal residues modulo $k$ bound a subarray whose sum is divisible by $k$; count residues, or store the earliest index of each residue and check the length. In Python, `%` returns non-negative residues for positive $k$ even for negative sums, which avoids a common bug in other languages.

*Contiguous array* (longest subarray with equal numbers of 0s and 1s): map 0 to $-1$ and look for the longest subarray with sum 0.

**Product of array except self.** Without division, the product of all elements except $a_i$ is (product of the prefix before $i$) times (product of the suffix after $i$). Compute prefix products left to right into the output array, then multiply by suffix products right to left with a running variable: $O(n)$ time, $O(1)$ extra space besides the output. Division would fail with zeros and is usually forbidden.

**Two-dimensional prefix sums.** For a matrix, $S_{i,j}$ is the sum of the submatrix with rows below $i$ and columns below $j$:

```math
S_{i+1,j+1}=a_{i,j}+S_{i,j+1}+S_{i+1,j}-S_{i,j},
```

by inclusion–exclusion (the top-left block is counted twice and subtracted once). The sum of the submatrix with rows $r_1..r_2$ and columns $c_1..c_2$ is $S_{r_2+1,c_2+1}-S_{r_1,c_2+1}-S_{r_2+1,c_1}+S_{r_1,c_1}$. Counting submatrices with sum $k$ reduces to the one-dimensional problem by fixing a pair of rows and treating column sums between them as an array: $O(m^2n)$.

**Difference arrays: range updates.** The inverse operation of the prefix sum is the difference. To add $x$ to every element in $[l,r]$ for many updates and read the final array once, record `diff[l] += x` and `diff[r + 1] -= x`, then take the prefix sum of `diff`. Each update is $O(1)$, the final reconstruction $O(n)$. Applications: "car pooling" (passengers board and alight at positions; check capacity), "corporate flight bookings", counting how many intervals cover each point (the sweep-line idea of Chapter 113), and in two dimensions, adding to rectangles with four corner updates.

### Add to a range that reaches the final position

Start with five zeroes. The first update adds 3 to indices 1 through 4, including both ends. The second subtracts 2 from indices 0 through 1. Recording each update at every affected index would require four additions for the first update and two for the second.

Instead allocate a difference array with six entries. For an update of value $v$ on the inclusive range $[l,r]$, put $+v$ at $l$ and $-v$ at $r+1$. The running sum turns the addition on at the first included index and turns it off immediately after the final one. The extra entry at index 5 lets the same rule work when the update reaches the last real element. Here the difference array is $[-2,3,2,0,0,-3]$. Scanning entries 0 through 4 gives running sums $[-2,1,3,3,3]$. The last difference entry belongs to the boundary beyond the result.

```python
from itertools import accumulate

def range_additions(size, updates):
    changes = [0] * (size + 1)
    for left, right, value in updates:
        changes[left] += value
        changes[right + 1] -= value
    return list(accumulate(changes))[:-1]

assert range_additions(5, [(1, 4, 3), (0, 1, -2)]) == [-2, 1, 3, 3, 3]
assert range_additions(1, [(0, 0, 9)]) == [9]
assert range_additions(0, []) == []
```

With $u$ updates and $n$ output positions, this takes $O(u+n)$ time and $O(n)$ storage. The calculation assumes the bounds have already been checked and that values are needed after all updates. If the interviewer wants a point query after every update, you also need a way to maintain and query the running sum as the differences change.

## Kadane's algorithm and its family

**Maximum subarray sum.** The best subarray ending at index $i$ either is $a_i$ alone or extends the best subarray ending at $i-1$:

```math
\text{cur}_i=\max(a_i,\ \text{cur}_{i-1}+a_i),\qquad\text{best}=\max_i\text{cur}_i.
```

This is a one-dimensional dynamic program (the state is "the best sum of a subarray ending exactly at $i$") compressed to one variable because only the previous state is needed; Chapter 108 proved it with a loop invariant, and Chapter 119 returns to it as the prototype of state compression. Returning the subarray itself requires tracking where the current run started. When all numbers are negative, the answer is the largest element, which the recurrence handles if `best` and `cur` are initialized with $a_0$ rather than 0 (initializing with 0 returns the empty subarray, which is correct only if the problem allows it).

**Maximum product subarray.** Multiplying by a negative number turns the smallest product into the largest, so track both the maximum and the minimum product ending at $i$: $`\text{hi}_i=\max(a_i,\ a_i\thinspace\text{hi}_{i-1},\ a_i\thinspace\text{lo}_{i-1})`$ and symmetrically for $`\text{lo}_i`$, computed from the previous values simultaneously (a tuple assignment, to avoid using the updated `hi` when computing `lo`). Zeros reset both.

**Maximum circular subarray.** A circular subarray either does not wrap (ordinary Kadane) or wraps, in which case it is the total sum minus a minimum non-wrapping subarray. The answer is the larger of the two, except when all elements are negative, where the "wrapping" candidate would be the empty array and must be excluded.

**Best time to buy and sell a stock once** is Kadane's algorithm on price differences, or equivalently: track the minimum price so far and the best profit `price - min_so_far`.

## Using the array as its own storage

**Cyclic placement (cycle sort).** When an array of length $n$ contains values in a known range such as $1..n$, each value has a "home" index (value $v$ at index $v-1$). Swapping each element towards its home places all values in $O(n)$ swaps, because each swap puts at least one value home permanently. Then scanning for indices whose value is wrong reveals missing and duplicated values. **First missing positive** (the smallest positive integer not in an unsorted array, in $O(n)$ time and $O(1)$ extra space) uses this: values outside $1..n$ are ignored (by pigeonhole the answer is at most $n+1$, Chapter 109), values in range are swapped home, and the first index $i$ with `nums[i] != i + 1` gives the answer $i+1$. The swap loop must guard against infinite swapping when the home already holds the same value (`while 1 <= v <= n and nums[v - 1] != v`).

**Sign marking.** To find all duplicates in an array with values in $1..n$ without extra space, negate `nums[abs(v) - 1]` when visiting `v`; finding it already negative means `v` was seen before. The array's original values remain recoverable by absolute value.

**Boyer–Moore majority vote.** To find the element occurring more than $n/2$ times, keep a candidate and a counter: if the counter is zero, take the current element as candidate; increment the counter for matches, decrement otherwise. Proof idea: pair each occurrence of the majority element with a different element that cancels it; since the majority element occurs more than all others combined, it survives. If a majority is not guaranteed, verify the candidate with a second pass. The generalization keeps $k-1$ candidates to find all elements occurring more than $n/k$ times (the Misra–Gries summary, also a streaming algorithm, Chapter 127).

**Rotation by reversal.** Rotating an array right by $k$ is three reversals: reverse all, reverse the first $k$, reverse the rest ($k$ taken modulo $n$). $O(n)$ time, $O(1)$ space.

**Next permutation.** Find the rightmost index $i$ with `a[i] < a[i + 1]` (the suffix after it is non-increasing, so it is the last permutation of its elements); if none, the array is the last permutation: reverse it. Otherwise swap `a[i]` with the rightmost element greater than it in the suffix, and reverse the suffix. $O(n)$.

## Matrices

Matrix problems are array problems in two dimensions. **Spiral order** traverses layers by maintaining four boundaries (top, bottom, left, right) and shrinking them after each side, checking that the boundaries have not crossed before traversing the bottom row and left column of a layer (the bug in most first attempts appears on single-row or single-column remainders). **Rotating a square matrix by 90 degrees in place** is a transpose followed by reversing each row (clockwise). **Set matrix zeroes** in $O(1)$ extra space uses the first row and first column as markers, with two flags recording whether they themselves contained zeros. **Search in a matrix sorted by rows and columns** starts at the top-right corner and moves left or down, discarding a row or column per step: $O(m+n)$ (Chapter 113).

## Theory of the array techniques

The sections above justify each technique by an informal argument. An expert interviewer asks for the precise statement: under exactly which condition is a sliding window correct, why two pointers never skip a solution, why the majority vote cannot lose the majority, what guarantee Misra–Gries gives, and whether 3SUM can be beaten. This section states and proves those results, and the laboratory checks each against brute force, including the failure of the window when its hypothesis is dropped.

### Two pointers as elimination in a sorted matrix

For a sorted array $a_0\le\dots\le a_{n-1}$ and a target $T$, picture the matrix $M_{ij}=a_i+a_j$ for $i< j$. Its entries increase along each row (as $j$ grows) and along each column (as $i$ grows). The two-pointer scan maintains the invariant that every pair outside the square $\lbrace\text{left},\dots,\text{right}\rbrace^2$ has been ruled out. If $a_\text{left}+a_\text{right}< T$, then every entry in row left with $j\le\text{right}$ is at most $a_\text{left}+a_\text{right}< T$, so the whole remaining row is ruled out and left increases; symmetrically, a sum above $T$ rules out column right. Each step removes a row or a column, so the scan ends within $n-1$ steps, and it cannot skip a solution because it only removes rows and columns that contain none. The same argument, called **saddleback search**, finds a value in a matrix sorted by rows and columns in $O(m+n)$ steps, and counts the pairs with sum at most $T$ in $O(n)$ (when $a_\text{left}+a_\text{right}\le T$, all $\text{right}-\text{left}$ pairs in row left qualify).

### When a sliding window is correct

Fix a predicate "valid" on contiguous windows $[l,r]$. Call it **closed under sub-windows** if every window contained in a valid window is valid. Examples: "at most $k$ distinct values", "no repeated character", "sum at most $K$ with non-negative values", "maximum minus minimum at most $`d`$". Non-examples: "sum at most $`K`$" with negative values (removing a negative element from a valid window can make it invalid), and "exactly $k$ distinct values".

**Theorem.** Let validity be closed under sub-windows and let $L(r)$ be the smallest $l$ such that $[l,r]$ is valid (with $L(r)=r+1$ if none is). Then $L$ is non-decreasing in $r$, and the scan that, for each $r$, advances `left` while $[\text{left},r]$ is invalid ends with $\text{left}=L(r)$. Consequently it finds the longest valid window, and $r-L(r)+1$ is the number of valid windows ending at $r$, in $O(n)$ total steps when adding, removing and testing cost $O(1)$.

*Proof.* If $[l,r+1]$ is valid then its sub-window $[l,r]$ is valid, so $L(r)\le L(r+1)$. By induction, before processing $r+1$, $\text{left}=L(r)\le L(r+1)$. Every window $[l,r+1]$ with $L(r)\le l< L(r+1)$ is invalid by the definition of $L(r+1)$, so the shrinking loop advances over them and stops at $L(r+1)$, the first valid start. All windows $[l,r]$ with $l\ge L(r)$ are sub-windows of $[L(r),r]$, hence valid, which gives the count. `left` only increases and never exceeds $n$, so the total work is linear. $\square$

The theorem also proves the "exactly $`k`$" identity of the earlier section: windows with at most $k-1$ distinct values form a subset of those with at most $k$, so the windows with exactly $k$ are the difference, counted ending-point by ending-point. For **shortest** windows the dual hypothesis applies: validity **closed under super-windows** ("sum at least $K$ with non-negative values", "contains every character of $`t`$"). Then the largest valid start for each end is non-decreasing, and shrinking while the window stays valid finds it.

The hypothesis is not a technicality. With $a=[5,-5,4]$ and "sum at most 4", the window $[0,2]$ (sum 4) is valid but its sub-window $[0,0]$ (sum 5) is not; the scan discards index 0 at $r=0$ and never reconsiders it, reporting length 2 instead of 3. Problems with signed values need prefix sums with a sorted structure or a monotonic deque over prefix sums (Chapter 112) instead.

```python
import itertools, random
from collections import Counter

def t111_scan_longest(a, valid):
    """Longest valid window by the monotone-left scan; valid(l, r) tests a[l..r] inclusive."""
    best, left = 0, 0
    for right in range(len(a)):
        while left <= right and not valid(left, right):
            left += 1
        best = max(best, right - left + 1)
    return best

def t111_brute_longest(a, valid):
    return max([r - l + 1 for l in range(len(a)) for r in range(l, len(a)) if valid(l, r)], default=0)

t111_rng = random.Random(111)
t111_disagreements = {'at most 2 distinct': 0, 'sum <= 4, non-negative': 0, 'sum <= 4, signed': 0}
for _ in range(3000):
    nn = [t111_rng.randint(0, 3) for _ in range(t111_rng.randint(0, 9))]
    sg = [t111_rng.randint(-5, 5) for _ in range(t111_rng.randint(0, 9))]
    cases = [('at most 2 distinct', nn, lambda a: (lambda l, r: len(set(a[l:r + 1])) <= 2)),
             ('sum <= 4, non-negative', nn, lambda a: (lambda l, r: sum(a[l:r + 1]) <= 4)),
             ('sum <= 4, signed', sg, lambda a: (lambda l, r: sum(a[l:r + 1]) <= 4))]
    for name, arr, make in cases:
        if t111_scan_longest(arr, make(arr)) != t111_brute_longest(arr, make(arr)):
            t111_disagreements[name] += 1
print('scan versus brute force, disagreements in 3,000 random arrays:', t111_disagreements)
assert t111_disagreements['at most 2 distinct'] == t111_disagreements['sum <= 4, non-negative'] == 0
t111_example = [5, -5, 4]
t111_rule = lambda l, r: sum(t111_example[l:r + 1]) <= 4
print('counterexample [5, -5, 4], sum <= 4: scan', t111_scan_longest(t111_example, t111_rule),
      'brute force', t111_brute_longest(t111_example, t111_rule))

def t111_count_at_most(a, k):
    counts, left, total = Counter(), 0, 0
    for right, x in enumerate(a):
        counts[x] += 1
        while len(counts) > k:
            counts[a[left]] -= 1
            if counts[a[left]] == 0:
                del counts[a[left]]
            left += 1
        total += right - left + 1
    return total
for _ in range(500):
    arr = [t111_rng.randint(0, 3) for _ in range(t111_rng.randint(0, 10))]
    for k in range(1, 4):
        exact = sum(len(set(arr[l:r + 1])) == k for l in range(len(arr)) for r in range(l, len(arr)))
        assert exact == t111_count_at_most(arr, k) - t111_count_at_most(arr, k - 1)
print('exactly-k identity holds on 500 random arrays for k = 1, 2, 3')
```

On 3,000 random arrays, the scan agrees with brute force for "at most 2 distinct" and for "sum at most 4" over non-negative values, and disagrees on 505 of the signed arrays, the case outside the theorem; the three-element counterexample gives 2 instead of 3. The exactly-$`k`$ identity holds on all 500 test arrays.

### Prefix sums need inverses; difference arrays are their inverse

A range query by subtraction, $\sum_{t=l}^{r}a_t=P_{r+1}-P_l$, works for any operation that forms a **group** (associative, with identity and inverses): sums, XOR, products of non-zero numbers modulo a prime. It fails for maximum, minimum and gcd, which have no inverses: knowing the maximum of the first $r+1$ elements and of the first $l$ says nothing about the maximum of the elements in between. Those operations need structures that combine stored blocks, such as sparse tables for idempotent operations and segment trees for any associative one (Chapter 124). The **difference array** $\Delta a_i=a_i-a_{i-1}$ is the inverse transformation of the prefix sum (taking prefix sums of $\Delta a$ recovers $a$), which is why a range update, a change of $a$ on $[l,r]$ by $x$, becomes two point updates of $\Delta a$: the discrete derivative of a step function is two spikes.

### Majority and heavy hitters: proofs

**Boyer–Moore.** Invariant: after processing a prefix, its elements can be partitioned into `count` copies of `candidate`, left unpaired, and pairs of *distinct* values. Initially the prefix is empty. For the next element $x$: if `count` is 0, $x$ becomes the candidate with count 1; if $x$ equals the candidate, it joins the unpaired copies; otherwise it is paired with one unpaired copy of the candidate (a pair of distinct values) and `count` decreases. Each case preserves the invariant. At the end, suppose a value $m$ occurs more than $n/2$ times. If $p$ pairs exist then $2p+\text{count}=n$; each pair contains at most one copy of $m$, so at most $p\le n/2$ copies are paired, some copy of $m$ is unpaired, and all unpaired elements equal the candidate: the candidate is $m$. $\square$ Without a majority, the candidate is arbitrary, which is why a second counting pass is needed when a majority is not guaranteed.

**Misra–Gries.** With $k-1$ counters, an arriving item increments its counter if it has one, takes a free counter if one exists, and otherwise decrements every counter (removing those that reach zero), discarding the item. **Theorem.** For every value $x$, the final counter $\hat f_x$ (0 if absent) satisfies $f_x-n/k\le\hat f_x\le f_x$. *Proof.* Counters only count occurrences of their own value, so $\hat f_x\le f_x$. The count of $x$ falls short of $f_x$ only through decrement steps (an arrival of $x$ that is discarded during a decrement step, or a decrement of the counter of $x$). Count units: every arrival contributes one unit, which either stays in a counter or is destroyed. A decrement step happens only when all $k-1$ counters are non-zero, and it destroys exactly $k$ units, the discarded arrival and one unit of each counter. At most $n$ units exist, so there are at most $n/k$ decrement steps, and each lowers the tally of $x$ by at most one (if $x$ is the discarded arrival, $x$ has no counter to decrement). $\square$ Hence every value occurring more than $n/k$ times keeps a counter, which makes Misra–Gries the deterministic heavy-hitters summary used in streaming (Chapter 127), with $O(k)$ memory.

```python
def t111_majority_with_invariant(a):
    candidate, count, pairs = None, 0, []
    unpaired = []                      # copies of the candidate not yet cancelled
    for x in a:
        if count == 0:
            candidate, count, unpaired = x, 1, [x]
        elif x == candidate:
            count += 1
            unpaired.append(x)
        else:
            pairs.append((unpaired.pop(), x))
            count -= 1
        assert len(unpaired) == count and all(u == candidate for u in unpaired)
        assert all(p != q for p, q in pairs)            # every cancelled pair holds two distinct values
    return candidate

for _ in range(2000):
    n = t111_rng.randint(1, 15)
    major = t111_rng.randint(0, 4)
    arr = [major] * (n // 2 + 1) + [t111_rng.randint(0, 4) for _ in range(n - n // 2 - 1)]
    t111_rng.shuffle(arr)
    assert t111_majority_with_invariant(arr) == major
print('Boyer-Moore: pairing invariant holds and the majority survives on 2,000 inputs')

def t111_misra_gries(stream, k):
    counters = {}
    for x in stream:
        if x in counters:
            counters[x] += 1
        elif len(counters) < k - 1:
            counters[x] = 1
        else:
            for key in list(counters):
                counters[key] -= 1
                if counters[key] == 0:
                    del counters[key]
    return counters

t111_zipf = [min(int(1 / (1 - t111_rng.random()) ** 0.9), 10 ** 4) for _ in range(100_000)]
t111_truth = Counter(t111_zipf)
print(f'stream of {len(t111_zipf):,} items with {len(t111_truth):,} distinct values')
for t111_k in (10, 100, 1000):
    est = t111_misra_gries(t111_zipf, t111_k)
    worst = max(t111_truth[x] - est.get(x, 0) for x in t111_truth)
    assert all(0 <= t111_truth[x] - est.get(x, 0) <= len(t111_zipf) / t111_k for x in t111_truth)
    assert all(x in est for x in t111_truth if t111_truth[x] > len(t111_zipf) / t111_k)
    print(f'k={t111_k:4d}: largest undercount {worst:5d}, bound n/k = {len(t111_zipf) // t111_k}')
```

The pairing invariant holds after every step on 2,000 inputs with a planted majority, and the candidate is always the majority. On a skewed stream of 100,000 items over 413 distinct values, Misra–Gries undercounts by at most 2,735 with $k=10$ (bound 10,000) and 23 with $k=100$ (bound 1,000), and is exact with $k=1{,}000$ because fewer than 999 distinct values never force a decrement. Every value above the $n/k$ threshold keeps its counter. The bound is a worst case; skewed streams stay far below it.

### Next permutation, in-place placement and two-dimensional Kadane

**Next permutation.** Let $i$ be the largest index with $a_i< a_{i+1}$. The suffix after $i$ is non-increasing, so it is the lexicographically largest arrangement of its elements, and the next permutation must change position $i$. It must increase $a_i$ by as little as possible, so $a_i$ is replaced by the smallest element of the suffix that exceeds it, which, because the suffix is non-increasing, is the rightmost element greater than $a_i$. After the swap, the suffix is still non-increasing (the position of the swapped element receives $a_i$, which is below its left neighbour and at least its right neighbour, because that position was the rightmost holding a value larger than $a_i$), and the next permutation needs the smallest arrangement of the suffix, its increasing order, obtained by reversing it. With duplicates, the comparisons `>=` and `<=` in the scans are what keep the strictness right, and the algorithm enumerates distinct permutations of a multiset without repetition.

**Cyclic placement.** In "first missing positive", each swap moves one value to its home index, where it stays forever (later swaps only move values that are not at home). So there are at most $n$ swaps in total, the $O(n)$ bound, and the loop guard that skips a value whose home already holds an equal value is what prevents an infinite loop on duplicates.

**Maximum-sum rectangle.** Fixing a top row and a bottom row and summing each column between them reduces the two-dimensional problem to Kadane's algorithm on an array of column sums, so an $m\times n$ grid is solved in $O(m^2n)$ time. Whether $O(n^{3-\varepsilon})$ is possible for $n\times n$ grids is a fine-grained question: Backurs, Dikkala and Tzamos (ICALP 2016) showed that a truly subcubic algorithm would give one for all-pairs shortest paths, refuting the APSP conjecture, so the cubic algorithm is believed optimal up to subpolynomial factors.

```python
def t111_next_permutation(a):
    a = list(a)
    i = len(a) - 2
    while i >= 0 and a[i] >= a[i + 1]:
        i -= 1
    if i < 0:
        return a[::-1]
    j = len(a) - 1
    while a[j] <= a[i]:
        j -= 1
    a[i], a[j] = a[j], a[i]
    a[i + 1:] = reversed(a[i + 1:])
    return a

for t111_multiset in ([1, 2, 3, 4], [1, 1, 2, 3], [2, 2, 2], [1, 1, 2, 2, 3]):
    distinct = sorted(set(itertools.permutations(t111_multiset)))
    for p, q in zip(distinct, distinct[1:] + distinct[:1]):
        assert tuple(t111_next_permutation(p)) == q
print('next permutation walks every multiset permutation in lexicographic order, then wraps')

def t111_max_rectangle(grid):
    rows, cols, best = len(grid), len(grid[0]), float('-inf')
    for top in range(rows):
        column_sums = [0] * cols
        for bottom in range(top, rows):
            for c in range(cols):
                column_sums[c] += grid[bottom][c]
            current = float('-inf')
            for value in column_sums:                     # Kadane on the compressed rows
                current = max(value, current + value)
                best = max(best, current)
    return best
for _ in range(200):
    m, n = t111_rng.randint(1, 4), t111_rng.randint(1, 4)
    g = [[t111_rng.randint(-5, 5) for _ in range(n)] for _ in range(m)]
    brute = max(sum(g[i][j] for i in range(r1, r2 + 1) for j in range(c1, c2 + 1))
                for r1 in range(m) for r2 in range(r1, m) for c1 in range(n) for c2 in range(c1, n))
    assert t111_max_rectangle(g) == brute
print('maximum-sum rectangle in O(m^2 n) agrees with brute force on 200 grids')
```

Next permutation walks every distinct permutation of each tested multiset in lexicographic order and wraps around from the last to the first, and the rectangle algorithm agrees with brute force on 200 random grids.

### 3SUM: what is known

The sort-and-two-pointers algorithm solves 3SUM in $O(n^2)$ time. The **3SUM conjecture** (Chapter 105) says that no algorithm runs in $O(n^{2-\varepsilon})$ time. The conjecture is subtle, because some evidence points the other way. Grønlund and Pettie (FOCS 2014) showed that 3SUM has *decision trees* of depth $O(n^{3/2}\sqrt{\log n})$, so an information-theoretic lower bound of $n^2$ is impossible, and gave an algorithm slightly faster than quadratic, by a factor polylogarithmic in $n$; Kane, Lovett and Moran (STOC 2018) reduced the decision-tree depth to $O(n\log^2n)$. None of this gives an $O(n^{2-\varepsilon})$ algorithm, and the conjecture in its "no polynomial improvement" form stands. Its importance comes from reductions: Gajentaan and Overmars (1995) showed that many planar problems (whether three points are collinear, whether a set of strips covers a region) are **3SUM-hard**, so a polynomially faster algorithm for any of them would refute the conjecture. In an interview, the correct answer to "can 3SUM be done in better than quadratic time?" is: only by logarithmic factors with current knowledge, and a polynomial improvement would be a major result.

## Recognition summary

| Clue in the problem | Technique |
|---|---|
| find a pair or complement; "have we seen this before?" | hash map or set |
| group items that are equivalent under some transformation | canonical hash key |
| sorted input; pair or triple with a target sum; palindrome | two pointers from both ends |
| remove, deduplicate or compact in place, keep order | read and write pointers |
| contiguous subarray or substring, monotone constraint ("at most", "at least") with non-negative values | sliding window |
| count of subarrays with exactly $k$ of something | at most $k$ minus at most $k-1$ |
| subarray sum equal to, or divisible by, $k$; negative values allowed | prefix sums plus hash map |
| many range-sum queries | prefix sums (Fenwick tree if values change, Chapter 124) |
| many range updates, one final read | difference array |
| best contiguous subarray by sum or product | Kadane's recurrence |
| values in $1..n$, $O(1)$ extra space | cyclic placement or sign marking |
| element occurring more than $n/2$ times, $O(1)$ space | Boyer–Moore vote |

## Implementation laboratory

The laboratory implements the chapter's algorithms and checks each against a brute-force definition on random small inputs, using the harness of Chapter 105 (repeated here so the chapter is self-contained).

```python
import random, itertools
from collections import Counter, defaultdict

rng = random.Random(111)

def check(fast, slow, gen, trials=1500):
    for _ in range(trials):
        args = gen()
        f, s = fast(*args), slow(*args)
        assert f == s, (args, f, s)

def rand_list(lo=-5, hi=5, n_max=10, n_min=0):
    return [rng.randint(lo, hi) for _ in range(rng.randint(n_min, n_max))]

# Two Sum (indices) and Two Sum on sorted input
def two_sum(nums, target):
    seen = {}
    for j, x in enumerate(nums):
        if target - x in seen:
            return (seen[target - x], j)
        seen[x] = j
    return None
def two_sum_sorted(nums, target):
    left, right = 0, len(nums) - 1
    while left < right:
        s = nums[left] + nums[right]
        if s == target:
            return (left, right)
        if s < target:
            left += 1
        else:
            right -= 1
    return None
def has_pair(nums, target):
    return any(nums[i] + nums[j] == target for i in range(len(nums)) for j in range(i + 1, len(nums)))
check(lambda a, t: two_sum(a, t) is not None, has_pair, lambda: (rand_list(), rng.randint(-6, 6)))
check(lambda a, t: two_sum_sorted(sorted(a), t) is not None, has_pair, lambda: (rand_list(), rng.randint(-6, 6)))
r = two_sum([3, 2, 4], 6); assert r == (1, 2)

# Longest consecutive sequence
def longest_consecutive(nums):
    values, best = set(nums), 0
    for v in values:
        if v - 1 not in values:                # v starts a run
            length = 1
            while v + length in values:
                length += 1
            best = max(best, length)
    return best
def longest_consecutive_slow(nums):
    s = sorted(set(nums)); best = run = 0
    for i, v in enumerate(s):
        run = run + 1 if i and v == s[i - 1] + 1 else 1
        best = max(best, run)
    return best
check(lambda a: longest_consecutive(a), longest_consecutive_slow, lambda: (rand_list(-8, 8, 12),))

# 3Sum with duplicate handling
def three_sum(nums):
    nums, res = sorted(nums), []
    for i in range(len(nums) - 2):
        if i and nums[i] == nums[i - 1]:
            continue
        left, right = i + 1, len(nums) - 1
        while left < right:
            s = nums[i] + nums[left] + nums[right]
            if s < 0:
                left += 1
            elif s > 0:
                right -= 1
            else:
                res.append((nums[i], nums[left], nums[right]))
                left += 1; right -= 1
                while left < right and nums[left] == nums[left - 1]:
                    left += 1
    return res
def three_sum_slow(nums):
    return sorted({tuple(sorted(c)) for c in itertools.combinations(nums, 3) if sum(c) == 0})
check(lambda a: sorted(three_sum(a)), three_sum_slow, lambda: (rand_list(-4, 4, 9),))

# Container with most water
def max_area(h):
    left, right, best = 0, len(h) - 1, 0
    while left < right:
        best = max(best, min(h[left], h[right]) * (right - left))
        if h[left] < h[right]:
            left += 1
        else:
            right -= 1
    return best
check(lambda h: max_area(h), lambda h: max((min(h[i], h[j]) * (j - i) for i in range(len(h)) for j in range(i + 1, len(h))), default=0),
      lambda: (rand_list(0, 9, 10),))

# Remove duplicates allowing at most two (in place, returns new length)
def keep_at_most_two(nums):
    write = 0
    for x in nums:
        if write < 2 or x != nums[write - 2]:
            nums[write] = x; write += 1
    return nums[:write]
check(lambda a: keep_at_most_two(sorted(a)), lambda a: [x for i, x in enumerate(sorted(a)) if i < 2 or x != sorted(a)[i - 2]],
      lambda: (rand_list(0, 4, 12),))

# Sliding windows
def longest_unique(s):
    last, left, best = {}, 0, 0
    for right, ch in enumerate(s):
        if ch in last:
            left = max(left, last[ch] + 1)
        last[ch] = right
        best = max(best, right - left + 1)
    return best
assert longest_unique("abba") == 2 and longest_unique("abcabcbb") == 3 and longest_unique("") == 0
rand_str = lambda: ("".join(rng.choice("abc") for _ in range(rng.randint(0, 10))),)
check(longest_unique, lambda s: max((j - i for i in range(len(s)) for j in range(i + 1, len(s) + 1) if len(set(s[i:j])) == j - i), default=0), rand_str)

def character_replacement(s, k):
    counts, left, max_count, best = Counter(), 0, 0, 0
    for right, ch in enumerate(s):
        counts[ch] += 1
        max_count = max(max_count, counts[ch])          # never decreased: see the text
        if right - left + 1 - max_count > k:
            counts[s[left]] -= 1; left += 1
        best = max(best, right - left + 1)
    return best
def character_replacement_slow(s, k):
    return max((j - i for i in range(len(s)) for j in range(i + 1, len(s) + 1)
                if (j - i) - max(Counter(s[i:j]).values()) <= k), default=0)
check(character_replacement, character_replacement_slow, lambda: (rand_str()[0], rng.randint(0, 2)))

def min_window(s, t):
    need, missing = Counter(t), len(t)
    left, best = 0, (float("inf"), 0, 0)
    for right, ch in enumerate(s, 1):            # window is s[left:right]
        if need[ch] > 0:
            missing -= 1
        need[ch] -= 1
        if missing == 0:
            while need[s[left]] < 0:             # drop surplus characters on the left
                need[s[left]] += 1; left += 1
            if right - left < best[0]:
                best = (right - left, left, right)
            need[s[left]] += 1; missing += 1; left += 1
    return s[best[1]:best[2]] if best[0] != float("inf") else ""
def min_window_slow(s, t):
    need = Counter(t); cands = [s[i:j] for i in range(len(s)) for j in range(i, len(s) + 1) if not need - Counter(s[i:j])]
    return min(cands, key=len) if cands and t else ""
assert min_window("ADOBECODEBANC", "ABC") == "BANC"
check(lambda s, t: len(min_window(s, t)), lambda s, t: len(min_window_slow(s, t)),
      lambda: (rand_str()[0], "".join(rng.choice("abc") for _ in range(rng.randint(1, 3)))))

def subarrays_with_k_distinct(nums, k):
    def at_most(k):
        counts, left, total = Counter(), 0, 0
        for right, x in enumerate(nums):
            counts[x] += 1
            while len(counts) > k:
                counts[nums[left]] -= 1
                if counts[nums[left]] == 0:
                    del counts[nums[left]]
                left += 1
            total += right - left + 1
        return total
    return at_most(k) - at_most(k - 1) if k > 0 else 0
check(subarrays_with_k_distinct,
      lambda a, k: sum(len(set(a[i:j])) == k for i in range(len(a)) for j in range(i + 1, len(a) + 1)),
      lambda: (rand_list(1, 3, 9), rng.randint(1, 3)))

# Prefix sums: longest subarray with sum k, subarrays divisible by k, product except self
def longest_sum_k(nums, k):
    first, prefix, best = {0: 0}, 0, 0
    for j, x in enumerate(nums, 1):
        prefix += x
        if prefix - k in first:
            best = max(best, j - first[prefix - k])
        first.setdefault(prefix, j)
    return best
check(longest_sum_k, lambda a, k: max((j - i for i in range(len(a)) for j in range(i + 1, len(a) + 1) if sum(a[i:j]) == k), default=0),
      lambda: (rand_list(), rng.randint(-3, 3)))

def count_divisible(nums, k):
    counts, prefix, total = Counter({0: 1}), 0, 0
    for x in nums:
        prefix = (prefix + x) % k
        total += counts[prefix]; counts[prefix] += 1
    return total
check(count_divisible, lambda a, k: sum(sum(a[i:j]) % k == 0 for i in range(len(a)) for j in range(i + 1, len(a) + 1)),
      lambda: (rand_list(), rng.randint(1, 5)))

def product_except_self(nums):
    out, prefix = [1] * len(nums), 1
    for i, x in enumerate(nums):
        out[i] = prefix; prefix *= x
    suffix = 1
    for i in range(len(nums) - 1, -1, -1):
        out[i] *= suffix; suffix *= nums[i]
    return out
import math
check(product_except_self, lambda a: [math.prod(a[:i] + a[i + 1:]) for i in range(len(a))], lambda: (rand_list(-3, 3, 7),))

# 2D prefix sums and difference arrays
def matrix_prefix(mat):
    m, n = len(mat), len(mat[0])
    S = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            S[i + 1][j + 1] = mat[i][j] + S[i][j + 1] + S[i + 1][j] - S[i][j]
    return lambda r1, c1, r2, c2: S[r2 + 1][c2 + 1] - S[r1][c2 + 1] - S[r2 + 1][c1] + S[r1][c1]
for _ in range(200):
    m, n = rng.randint(1, 5), rng.randint(1, 5)
    mat = [[rng.randint(-5, 5) for _ in range(n)] for _ in range(m)]
    q = matrix_prefix(mat)
    r1, r2 = sorted(rng.randint(0, m - 1) for _ in range(2)); c1, c2 = sorted(rng.randint(0, n - 1) for _ in range(2))
    assert q(r1, c1, r2, c2) == sum(mat[i][j] for i in range(r1, r2 + 1) for j in range(c1, c2 + 1))

def apply_range_updates(n, updates):
    diff = [0] * (n + 1)
    for l, r, x in updates:
        diff[l] += x; diff[r + 1] -= x
    return list(itertools.accumulate(diff[:-1]))
for _ in range(200):
    n = rng.randint(1, 8); ups = []
    for _ in range(rng.randint(0, 5)):
        l = rng.randint(0, n - 1); ups.append((l, rng.randint(l, n - 1), rng.randint(-3, 3)))
    naive = [0] * n
    for l, r, x in ups:
        for i in range(l, r + 1): naive[i] += x
    assert apply_range_updates(n, ups) == naive

# Kadane family
def max_subarray(a):
    best = cur = a[0]
    for x in a[1:]:
        cur = max(x, cur + x); best = max(best, cur)
    return best
def max_product(a):
    hi = lo = best = a[0]
    for x in a[1:]:
        hi, lo = max(x, hi * x, lo * x), min(x, hi * x, lo * x)
        best = max(best, hi)
    return best
def max_circular(a):
    total, mn, cur = sum(a), a[0], a[0]
    for x in a[1:]:
        cur = min(x, cur + x); mn = min(mn, cur)
    straight = max_subarray(a)
    return straight if straight < 0 else max(straight, total - mn)
sub_sums = lambda a, f: [f(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1)]
check(max_subarray, lambda a: max(sub_sums(a, sum)), lambda: (rand_list(n_min=1),))
check(max_product, lambda a: max(sub_sums(a, math.prod)), lambda: (rand_list(-3, 3, 8, 1),))
check(max_circular, lambda a: max(sum((a + a)[i:i + L]) for i in range(len(a)) for L in range(1, len(a) + 1)),
      lambda: (rand_list(n_min=1),))

# Cyclic placement: first missing positive; Boyer-Moore; rotation; next permutation
def first_missing_positive(nums):
    nums, n = nums[:], len(nums)
    for i in range(n):
        while 1 <= nums[i] <= n and nums[nums[i] - 1] != nums[i]:
            j = nums[i] - 1
            nums[i], nums[j] = nums[j], nums[i]
    for i in range(n):
        if nums[i] != i + 1:
            return i + 1
    return n + 1
check(first_missing_positive, lambda a: next(v for v in itertools.count(1) if v not in a), lambda: (rand_list(-2, 8, 8),))

def majority(nums):
    cand, count = None, 0
    for x in nums:
        if count == 0:
            cand = x
        count += 1 if x == cand else -1
    return cand
for _ in range(500):
    m = rng.randint(0, 3); a = [m] * rng.randint(1, 6); a += [rng.randint(0, 3) for _ in range(len(a) - 1)]
    rng.shuffle(a)
    if Counter(a)[m] * 2 > len(a):
        assert majority(a) == m

def rotate(nums, k):
    n = len(nums)
    if n == 0:
        return nums
    k %= n
    def rev(i, j):
        while i < j:
            nums[i], nums[j] = nums[j], nums[i]; i += 1; j -= 1
    rev(0, n - 1); rev(0, k - 1); rev(k, n - 1)
    return nums
check(lambda a, k: rotate(a[:], k), lambda a, k: (a[-(k % len(a)):] + a[:-(k % len(a))]) if a and k % len(a) else a[:],
      lambda: (rand_list(n_max=8), rng.randint(0, 20)))

def next_permutation(a):
    a = a[:]; i = len(a) - 2
    while i >= 0 and a[i] >= a[i + 1]:
        i -= 1
    if i >= 0:
        j = len(a) - 1
        while a[j] <= a[i]:
            j -= 1
        a[i], a[j] = a[j], a[i]
    a[i + 1:] = reversed(a[i + 1:])
    return a
for a in [[1, 2, 3], [1, 1, 5], [3, 2, 1], [1, 3, 2, 2]]:
    perms = sorted(set(itertools.permutations(a)))
    k = perms.index(tuple(a))
    assert tuple(next_permutation(a)) == perms[(k + 1) % len(perms)]

def spiral(mat):
    out = []
    if not mat:
        return out
    top, bottom, left, right = 0, len(mat) - 1, 0, len(mat[0]) - 1
    while top <= bottom and left <= right:
        out += [mat[top][j] for j in range(left, right + 1)]; top += 1
        out += [mat[i][right] for i in range(top, bottom + 1)]; right -= 1
        if top <= bottom:
            out += [mat[bottom][j] for j in range(right, left - 1, -1)]; bottom -= 1
        if left <= right:
            out += [mat[i][left] for i in range(bottom, top - 1, -1)]; left += 1
    return out
assert spiral([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]
assert spiral([[1, 2, 3, 4]]) == [1, 2, 3, 4] and spiral([[1], [2], [3]]) == [1, 2, 3]
for _ in range(100):
    m, n = rng.randint(1, 5), rng.randint(1, 5)
    mat = [[i * n + j for j in range(n)] for i in range(m)]
    assert sorted(spiral(mat)) == list(range(m * n))

def rotate_matrix(mat):
    n = len(mat)
    for i in range(n):
        for j in range(i + 1, n):
            mat[i][j], mat[j][i] = mat[j][i], mat[i][j]
    for row in mat:
        row.reverse()
    return mat
assert rotate_matrix([[1, 2], [3, 4]]) == [[3, 1], [4, 2]]
print("all array, hashing, pointer, window and prefix-sum checks pass")
```

Every function in the chapter agrees with its brute-force definition on 1,500 random small inputs (fewer for the matrix and permutation checks), including the inputs that exercise the subtle points discussed above: repeated values in 3Sum, the `max` in the longest-unique-substring update (`"abba"`), the never-decreasing `max_count` in character replacement, negative values in prefix-sum problems, all-negative arrays for Kadane and the circular variant, zeros in the product problems, values out of range and duplicates in first-missing-positive, rotation amounts larger than the length, and single-row and single-column matrices in the spiral traversal.

## Interview questions with model answers

**"Why does the sliding window need non-negative numbers for sum constraints?"** The window technique requires that shrinking a valid window keeps it valid (or growing an invalid one keeps it invalid); with negative numbers, adding an element can decrease the sum, so the constraint is not monotone and moving `left` only forward can skip the optimum. Use prefix sums with a hash map, or with a monotonic deque for "shortest subarray with sum at least $k$" (Chapter 112).

**"How do you count subarrays with exactly $k$ distinct elements?"** As (subarrays with at most $k$ distinct) minus (at most $k-1$), each counted by a sliding window that adds `right - left + 1` for every `right`.

**"Why is the prefix array one longer than the input?"** $P_0=0$ represents the empty prefix, making the range-sum formula $P_{r+1}-P_l$ valid for subarrays starting at index 0 and making the hash-map initialization `{0: 1}` natural.

**"Find the duplicate in an array of $n+1$ integers from $1$ to $n$ without modifying it and in $O(1)$ space."** Treat index $i$ as a node with an edge to `nums[i]`; the duplicate value is the entry point of the cycle reachable from index 0; Floyd's algorithm finds it in $O(n)$ (Chapter 112).

**"Why is 3Sum $O(n^2)$ and not $O(n^2\log n)$?"** Sorting is $O(n\log n)$ once; then for each of $n$ first elements, a two-pointer scan is linear: $O(n^2)$ total.

## Hard interview questions with worked answers

**Q1. "Find the length of the longest subarray whose sum is at most $k$, where values can be negative, in $O(n\log n)$."** For each end $j$, we want the smallest $i< j$ with $P_i\ge P_j-k$. Only prefix sums that are larger than all earlier ones can be the best starting points ("prefix maxima"), and those form an increasing sequence by construction; binary-search it for the first value at least $P_j-k$. Building the prefix-maximum array once and searching for each $j$ gives $O(n\log n)$. (A two-pointer refinement over prefix-minimum suffixes gives $O(n)$.)

**Q2. "Given a binary array, find the maximum number of consecutive 1s if you can flip at most one 0, for a stream where you cannot store the array."** A sliding window with at most one zero, where the window's left boundary moves to one past the previous zero when a second zero enters; storing only the index of the last zero suffices, so memory is $O(1)$ and the stream is processed once.

**Q3. "An interviewer proposes to find the subarray with maximum average of length at least $k$ by Kadane-like greedy extension. Is that right? What is the correct method?"** Greedy extension fails because averages are not additive. The standard solution binary-searches the answer: a subarray of length at least $k$ with average at least $x$ exists if and only if, after subtracting $x$ from every element, some subarray of length at least $k$ has non-negative sum, which a prefix-sum scan with a running minimum of $P_{j-k}$ checks in $O(n)$; binary search over $x$ to the required precision gives $O(n\log(R/\epsilon))$ (Chapter 113 develops binary search on the answer).

## Exercises

**Exercise 111.1.** Write `is_isomorphic(s, t)`: whether characters of `s` can be replaced to get `t`, consistently and one-to-one.

*Solution.* Two dictionaries (s→t and t→s), or compare the "first occurrence index" signatures of both strings.

```python
def is_isomorphic(s, t):
    sig = lambda w: [w.index(c) for c in w]          # O(n^2) but clear; use a dict for O(n)
    return len(s) == len(t) and sig(s) == sig(t)
assert is_isomorphic("egg", "add") and not is_isomorphic("foo", "bar") and not is_isomorphic("ab", "aa")
```

**Exercise 111.2.** Given an array and $k$, return the maximum of each sliding window of size $k$. State the complexity of the naive method and the best method.

*Solution.* Naive: $O(nk)$. Best: a monotonic deque of indices with decreasing values gives $O(n)$ (Chapter 112, where it is implemented and proved).

**Exercise 111.3.** Count the number of pairs $(i,j)$ with $i< j$ and $a_i+a_j$ divisible by $k$.

*Solution.* Count residues; pairs come from residues $r$ and $k-r$ for $r< k-r$ (product of counts), plus $\binom{c}{2}$ pairs within residue 0 and, if $k$ is even, within residue $k/2$. $O(n+k)$.

```python
def pairs_divisible(a, k):
    c = Counter(x % k for x in a); total = c[0] * (c[0] - 1) // 2
    for r in range(1, (k + 1) // 2):
        total += c[r] * c[k - r]
    if k % 2 == 0:
        total += c[k // 2] * (c[k // 2] - 1) // 2
    return total
check(pairs_divisible, lambda a, k: sum((a[i] + a[j]) % k == 0 for i in range(len(a)) for j in range(i + 1, len(a))),
      lambda: (rand_list(), rng.randint(1, 6)))
```

**Exercise 111.4.** Explain why "longest subarray with sum exactly $k$" stores the *earliest* index of each prefix sum, while "count subarrays with sum $k$" stores counts.

*Solution.* For the longest subarray ending at $j$, the best start is the earliest $i$ with $P_i=P_j-k$, so later occurrences of the same prefix sum are never useful and must not overwrite the earliest (`setdefault`). For counting, every earlier occurrence gives a distinct subarray, so all occurrences are counted.

**Exercise 111.5.** Given an array and a window size $k$, return the largest number of occurrences of any single value inside any window of length $k$, in $O(n)$ expected time.

*Solution.* Keep a counter of the window and a second map `freq_of[c]` = number of values occurring exactly $c$ times, with the current maximum count `top`. Adding a value moves it from count $c$ to $c+1$, so `top` can only rise to $c+1$; removing a value moves it from $c$ to $c-1$, and if it was the only value at count `top`, `top` drops by exactly one (the value itself now sits at `top - 1`). Every update is $O(1)$, and the answer is the maximum of `top` over windows. A heap with lazy entries also works in $O(n\log k)$; recomputing `max(counter.values())` per window is $O(nk)$.

```python
import random
from collections import Counter

def max_freq_in_windows(a, k):
    cnt, freq_of, top, best = Counter(), Counter(), 0, 0
    for i, x in enumerate(a):
        c = cnt[x]; freq_of[c] -= 1; cnt[x] = c + 1; freq_of[c + 1] += 1; top = max(top, c + 1)
        if i >= k:
            y = a[i - k]; c = cnt[y]; freq_of[c] -= 1; cnt[y] = c - 1; freq_of[c - 1] += 1
            if c == top and freq_of[c] == 0: top -= 1
        if i >= k - 1: best = max(best, top)
    return best

r = random.Random(1115)
for _ in range(400):
    a = [r.randint(0, 4) for _ in range(r.randint(1, 20))]; k = r.randint(1, len(a))
    assert max_freq_in_windows(a, k) == max(max(Counter(a[i:i + k]).values()) for i in range(len(a) - k + 1))
```

**Exercise 111.6.** Remove the shortest prefix of an array so that the remaining values are all distinct; return the number of elements removed.

*Solution.* Scan from the right, adding values to a set, and stop at the first value already in the set: the longest suffix with distinct values starts just after it. The answer is that start index. $O(n)$ expected time. Scanning from the left cannot decide locally, because a duplicate seen early may or may not need removal depending on later values.

```python
def prefix_to_remove(a):
    seen = set()
    for i in range(len(a) - 1, -1, -1):
        if a[i] in seen: return i + 1
        seen.add(a[i])
    return 0

for _ in range(400):
    a = [r.randint(0, 6) for _ in range(r.randint(0, 12))]
    assert prefix_to_remove(a) == min(p for p in range(len(a) + 1) if len(set(a[p:])) == len(a) - p)
```

**Exercise 111.7.** Find the length of the longest contiguous subarray with equal numbers of 0s and 1s.

*Solution.* Map 0 to $-1$; the condition becomes "sum zero", so the longest such subarray ends at $j$ and starts after the earliest index $i$ with the same prefix sum. Store the first occurrence of each prefix sum, with prefix 0 at index $-1$ (the empty prefix). $O(n)$.

```python
def longest_balanced(bits):
    first, s, best = {0: -1}, 0, 0
    for j, b in enumerate(bits):
        s += 1 if b else -1
        if s in first: best = max(best, j - first[s])
        else: first[s] = j
    return best

for _ in range(400):
    bits = [r.randint(0, 1) for _ in range(r.randint(0, 16))]
    assert longest_balanced(bits) == max([j - i for i in range(len(bits) + 1) for j in range(i, len(bits) + 1)
                                          if bits[i:j].count(0) == bits[i:j].count(1)])
```

**Exercise 111.8.** Count the subarrays whose product is strictly less than $k$, for positive integers.

*Solution.* With positive values, the product of a window grows when it is extended and shrinks when it is shortened, so the validity condition is monotone and a variable window works: for each right end, divide out elements from the left while the product is at least $k$; then every window ending at the right end and starting at or after the left end is valid, adding $r-l+1$. $O(n)$. If $k\le1$, no product of positive integers is below $k$, which must be handled before the loop (otherwise the left pointer passes the right).

```python
def count_product_less(a, k):
    if k <= 1: return 0
    prod, l, total = 1, 0, 0
    for r_, x in enumerate(a):
        prod *= x
        while prod >= k: prod //= a[l]; l += 1
        total += r_ - l + 1
    return total

import math
for _ in range(400):
    a = [r.randint(1, 6) for _ in range(r.randint(0, 12))]; k = r.randint(0, 60)
    assert count_product_less(a, k) == sum(math.prod(a[i:j]) < k for i in range(len(a)) for j in range(i + 1, len(a) + 1))
```

**Exercise 111.9.** Return the minimum number of characters to delete from `s` so that no two adjacent characters are equal, and explain why a greedy one-pass solution is optimal.

*Solution.* Each maximal run of $m$ equal characters must keep exactly one character (keeping two would leave them adjacent, keeping none is never necessary), so the answer is $\sum(m-1)$ over runs, which equals the number of positions $i$ with $s_i=s_{i-1}$. A one-pass count is optimal because runs are independent: deletions in one run never change the adjacency inside another.

```python
def deletions_no_adjacent(s):
    return sum(1 for i in range(1, len(s)) if s[i] == s[i - 1])

import itertools
for _ in range(300):
    s = "".join(r.choice("ab") for _ in range(r.randint(0, 9)))
    best = min(len(s) - len(t) for m in range(len(s) + 1) for idx in itertools.combinations(range(len(s)), m)
               for t in ["".join(s[i] for i in idx)] if all(t[i] != t[i - 1] for i in range(1, len(t))))
    assert deletions_no_adjacent(s) == best
```

**Exercise 111.10.** For an array with all values in $1..n$ and length $n$, find all values that appear twice, in $O(n)$ time and $O(1)$ extra space (the array may be modified).

*Solution.* Use the array itself as a hash set: for each value $v$, look at index $|v|-1$; if the number there is negative, $|v|$ was seen before and is a duplicate; otherwise negate it to mark $|v|$ as seen. Signs carry one bit per index, which is exactly the "seen" information needed. Restore the signs afterwards if the caller requires an unchanged input, and mention that the technique relies on the value range matching the indices.

```python
def find_duplicates(a):
    out = []
    for v in a:
        i = abs(v) - 1
        if a[i] < 0: out.append(abs(v))
        else: a[i] = -a[i]
    for i in range(len(a)): a[i] = abs(a[i])
    return sorted(out)

for _ in range(300):
    n = r.randint(1, 12); vals = list(range(1, n + 1)); r.shuffle(vals); a = vals[:]
    for _ in range(r.randint(0, n // 2)):
        i, j = r.randrange(n), r.randrange(n)
        if a.count(a[j]) == 1 and a.count(a[i]) == 1 and i != j: a[i] = a[j]
    want = sorted(v for v in set(a) if a.count(v) == 2); b = a[:]
    assert find_duplicates(a) == want and a == b
```

## Reference problem bank: arrays, hashing, two pointers, sliding windows, and binary search

The following worked problems retain the earlier ML reference's algorithm examples in their DSA subject chapter. Use them as additional implementation and proof practice after the main treatment. Their complete executable block uses its own seeded checks.

#### Hashing and prefix sums

**Two Sum.** Find indices $i< j$ with $a_i+a_j=t$. The brute force checks all pairs in $O(n^2)$. Scanning once while storing each value's first index in a dictionary finds, for each $j$, whether the complement $t-a_j$ appeared earlier, in $O(n)$ expected time and $O(n)$ space. Inserting after the lookup avoids pairing an element with itself. On a sorted array, two pointers solve it in $O(1)$ extra space (below).

**Group Anagrams.** Words are anagrams exactly when they have the same multiset of letters, so the multiset is the grouping key: the sorted word (cost $O(L\log L)$ per word of length $L$) or a 26-entry count tuple for lowercase letters ($`O(L)`$). The key must be hashable, which is why a tuple is used and a list is not: a mutable key could change after insertion and break the hash table's invariant.

**Subarray sum equals $k$.** Let $P_i=a_0+\cdots+a_{i-1}$ be prefix sums with $P_0=0$. The sum of $a_l..a_{r-1}$ is $P_r-P_l$, so the number of subarrays ending at $r$ with sum $k$ is the number of earlier prefixes equal to $P_r-k$. Counting prefixes in a dictionary while scanning gives $O(n)$. A sliding window cannot solve this problem when values can be negative, because extending a window can decrease its sum, so the window's validity is not monotone in its endpoints. The same idea with XOR, since $x\oplus x=0$, counts subarrays whose XOR is $k$ (the code counts earlier prefixes equal to $P_r\oplus k$). Prefix products are harder, because division by zero breaks the subtraction analogue.

**Product of array except self.** Each output is the product of everything to the left times everything to the right. Two passes compute prefix and suffix products in $O(n)$ without division. The division solution (total product divided by $a_i$) fails with zeros and can overflow in fixed-width integers.

**Difference arrays.** To apply many updates "add $v$ to $a_l..a_r$" and read the array once, store $d_l\mathrel{+}=v$ and $d_{r+1}\mathrel{-}=v$, then take a prefix sum. Each update costs $O(1)$ and materializing costs $O(n)$. A difference array is the discrete form of a sweep line (Chapter 115).

#### Two pointers

**Opposite-direction pointers.** On a sorted array, Two Sum moves $i$ right when the sum is too small and $j$ left when it is too large. The invariant is that no solution uses an index outside $[i,j]$: if $a_i+a_j< t$, then $a_i+a_{j'}\le a_i+a_j< t$ for every $j'\le j$, so $a_i$ belongs to no solution and can be discarded. The loop runs at most $n$ times.

**Container with most water.** The area of lines $i< j$ is $(j-i)\min(h_i,h_j)$. Starting with the widest pair, move the pointer at the shorter line. The argument: if $h_i\le h_j$, every pair $(i,j')$ with $j'< j$ has smaller width and height at most $h_i$, so its area is at most the current one; line $i$ can therefore be discarded without losing the optimum. This gives $O(n)$ instead of $O(n^2)$.

**Three Sum.** Sort, fix the smallest element $a_i$, and run two pointers on the rest for target $-a_i$, in $O(n^2)$ total. Duplicates are skipped in two places for different reasons: a repeated anchor $a_i=a_{i-1}$ would regenerate the same triples, and after a match, advancing past equal second elements avoids reporting the same triple again. Skipping second elements before a match, or skipping anchors by looking ahead instead of behind, loses valid triples such as $(-2,1,1)$.

**Same-direction pointers.** Removing duplicates from a sorted array in place keeps a write pointer $w$ such that $a_0..a_{w-1}$ holds the unique values seen so far; the read pointer copies a value when it differs from $a_{w-1}$. Moving zeroes to the end swaps each nonzero element into the write position, which preserves the order of the nonzero elements.

**Dutch national flag.** To sort values 0, 1, 2 in one pass, keep three pointers with the invariant that $a[0..lo)$ are 0, $a[lo..mid)$ are 1, $a[mid..hi]$ are unexamined, and $a(hi..n)$ are 2. A 0 at $mid$ is swapped to $lo$ (both advance, since the swapped-in value is a known 1 or $mid=lo$), a 1 advances $mid$, and a 2 is swapped to $hi$ and $hi$ decreases without advancing $mid$, because the swapped-in value is unexamined. Each step shrinks the unexamined region, so the pass is $O(n)$. Three-way partitioning in quicksort (Chapter 113) uses the same invariant.

#### Sliding windows

A sliding window maintains a contiguous range $[l,r]$ and moves both ends only forward. It applies when validity is monotone: if a window is valid, so is every window inside it (for "longest" problems), or if it is valid, so is every window containing it (for "shortest" problems). Because each index enters once when $r$ advances and leaves at most once when $l$ advances, the total work is $O(n)$ even though the inner loop is a `while`.

**Longest substring without repeating characters.** Keep the last index of each character. When the character at $r$ already occurs in the window, move $l$ just past its previous occurrence. The window then contains no repeats, and the longest window ending at $r$ is $[l,r]$. Jumping $l$ directly, instead of incrementing it, still requires checking that the previous occurrence is inside the window ($last[c]\ge l$), or $l$ could move backward.

**Minimum size subarray sum.** For positive values, extending a window increases its sum, so validity ($\text{sum}\ge t$) is monotone and the window shrinks from the left while it remains valid, recording each length. With negative values the monotonicity fails, and the problem needs prefix sums with a monotonic deque (Chapter 112).

**Longest repeating character replacement.** A window can be made uniform with $k$ replacements exactly when its length minus its most frequent count is at most $k$. The standard solution never decreases the recorded maximum frequency `maxf` when the window slides. This is safe because the answer can only improve when `maxf` increases: a window of length $L$ is accepted only if $L-\text{maxf}\le k$, so a stale `maxf` can only keep the window from shrinking below the best length found, never report a length that is not achievable. The window slides rather than shrinks, and its length is the answer.

**Minimum window substring.** Find the shortest substring of $s$ containing every character of $t$ with multiplicity. Count the distinct characters whose requirement is not yet met; a character's requirement becomes met when its count in the window reaches its count in $t$, which changes the counter once per distinct character, not once per occurrence. When all requirements are met, shrink from the left while they remain met, recording the shortest window. The total work is $O(|s|+|t|)$.

#### Binary search

**One template.** Binary search finds the boundary of a monotone predicate. If $p(x)$ is False up to some point and True after it, the smallest $x$ in $[lo,hi)$ with $p(x)$ True is found by keeping the invariant that the answer lies in $[lo,hi]$ (with $hi$ meaning "none"): when $p(mid)$ is True the answer is at most $mid$, so $hi\leftarrow mid$; otherwise it exceeds $mid$, so $lo\leftarrow mid+1$. The interval shrinks every iteration, giving $\lceil\log_2(hi-lo)\rceil$ evaluations of $p$. Searching for a value in a sorted array is the special case $p(i)=[a_i\ge t]$, and "last True" problems are first-True of the negated predicate minus one. Writing every binary search with this one template avoids the off-by-one errors of ad hoc versions.

**Binary search on the answer.** When a problem asks for the minimum value of a parameter under which a feasibility check succeeds, and feasibility is monotone in the parameter, search over the parameter. Koko must eat piles within $h$ hours at speed $k$; the hours needed, $\sum_i\lceil p_i/k\rceil$, decrease with $k$, so the smallest feasible $k$ in $[1,\max p]$ is a first-True search, in $O(n\log\max p)$. The ceiling is computed as `-(-p // k)` to stay in integers. Shipping packages within $D$ days with capacity $c$ uses a greedy feasibility check (load each day until the next package does not fit); the greedy check is correct because filling each day as much as possible never increases the number of days needed. The search range is $[\max w,\sum w]$. Recognizing this pattern is the hard part: "minimize the maximum" or "maximize the minimum" with a monotone feasibility test is binary search on the answer (Chapter 128).

**Rotated sorted arrays.** In a rotated array of distinct values, at least one half around $mid$ is sorted, which is detectable by comparing endpoints. If the left half $a[lo..mid]$ is sorted and $t$ lies in its range, search it; otherwise search the right half. The minimum is found by comparing $a_{mid}$ with $a_{hi}$: if $a_{mid}>a_{hi}$, the rotation point, and hence the minimum, lies right of $mid$. Comparing with $a_{lo}$ instead does not work when the array is not rotated. With duplicates, $a_{mid}=a_{hi}$ gives no information and the worst case becomes $O(n)$.

**A sorted matrix.** If each row is sorted and each row starts after the previous one ends, the matrix is a sorted array of length $mn$ under the index map $k\mapsto(k\div n,k\bmod n)$, and binary search costs $O(\log mn)$. If only rows and columns are sorted, start at the top-right corner and move left or down, in $O(m+n)$.

**Median of two sorted arrays.** Partition $a$ at $i$ and $b$ at $j=\lceil(m+n)/2\rceil-i$, so that the left parts together contain half the elements. The partition is correct exactly when $a_{i-1}\le b_j$ and $b_{j-1}\le a_i$; the median is then the largest left element (odd total) or the average of the largest left and smallest right elements (even total). If $a_{i-1}>b_j$, $i$ is too large; otherwise it is too small, which is a monotone condition in $i$, so binary search over $i\in[0,m]$ in the shorter array costs $O(\log\min(m,n))$. Searching the shorter array guarantees $0\le j\le n$. Infinite sentinels handle empty parts.

**Real-valued answers.** For a continuous monotone predicate, bisect for a fixed number of iterations rather than until $hi-lo< \epsilon$, which may never happen once the interval reaches floating-point resolution; a hundred iterations of halving exhaust the precision of a double.

#### Kadane's algorithm and related scans

**Maximum subarray.** Let $c_r$ be the best sum of a subarray ending at $r$. Either the best such subarray is $a_r$ alone or it extends the best one ending at $r-1$, so $c_r=\max(a_r,c_{r-1}+a_r)$, and the answer is $\max_rc_r$. Equivalently, reset the running sum when it becomes negative, since a negative prefix can only reduce any sum it starts. This is a one-dimensional dynamic program in $O(n)$ time and $O(1)$ space.

**Maximum product subarray.** A negative number turns the smallest product into the largest, so track both the maximum and the minimum product ending at each position: $(hi,lo)\leftarrow(\max,\min)(a_r,hi\cdot a_r,lo\cdot a_r)$. Zeros reset both.

**Pattern recognition.** Contiguous ranges with a monotone validity condition call for a sliding window; counting subarrays with a sum or XOR condition, with signed values, for prefix sums and a hash map; sorted input or a pair condition for two pointers; a monotone yes/no question over indices or answer values for binary search; best subarray ending here for Kadane-style scans. Storing counts of prefixes answers "how many", while storing first occurrences answers "how long" (for the longest subarray with sum $k$, keep the first index of each prefix value).

```python
import random, math, itertools, bisect
from collections import Counter, defaultdict
R = random.Random(0)
def check(name, fn, ref, gen, trials=300):
    for _ in range(trials):
        args = gen(); got, want = fn(*args), ref(*args)
        assert got == want, (name, args, got, want)
    print(f"{name:34s} ok ({trials} random cases against brute force)")

# Hashing and prefix sums.
def two_sum(a, t):                                    # indices i < j with a[i] + a[j] = t, or None; O(n)
    seen = {}
    for j, x in enumerate(a):
        if t - x in seen: return (seen[t - x], j)
        seen.setdefault(x, j)
    return None
def two_sum_ref(a, t): return next(((i, j) for j in range(len(a)) for i in range(j) if a[i] + a[j] == t), None)
def group_anagrams(words):                            # canonical key: the sorted letters (or a 26-count tuple)
    g = defaultdict(list)
    for w in words: g[tuple(sorted(w))].append(w)
    return sorted(sorted(v) for v in g.values())
def group_anagrams_ref(words):
    groups = []
    for w in words:
        for gr in groups:
            if Counter(gr[0]) == Counter(w): gr.append(w); break
        else: groups.append([w])
    return sorted(sorted(v) for v in groups)
def subarray_sum_k(a, k):                             # number of subarrays with sum k, signed values allowed; O(n)
    count, pre, seen = 0, 0, Counter({0: 1})
    for x in a: pre += x; count += seen[pre - k]; seen[pre] += 1
    return count
def subarray_sum_k_ref(a, k): return sum(sum(a[i:j]) == k for i in range(len(a)) for j in range(i + 1, len(a) + 1))
def subarray_xor_k(a, k):
    count, pre, seen = 0, 0, Counter({0: 1})
    for x in a: pre ^= x; count += seen[pre ^ k]; seen[pre] += 1
    return count
def subarray_xor_k_ref(a, k):
    tot = 0
    for i in range(len(a)):
        v = 0
        for j in range(i, len(a)): v ^= a[j]; tot += v == k
    return tot
def product_except_self(a):                           # prefix and suffix products, no division (zeros are fine)
    n = len(a); out = [1] * n; p = 1
    for i in range(n): out[i] = p; p *= a[i]
    p = 1
    for i in reversed(range(n)): out[i] *= p; p *= a[i]
    return out
def product_except_self_ref(a): return [math.prod(a[:i] + a[i + 1:]) for i in range(len(a))]
def range_add(n, updates):                            # difference array: O(1) per update, O(n) to materialize
    d = [0] * (n + 1)
    for l, r, v in updates: d[l] += v; d[r + 1] -= v
    out, s = [], 0
    for i in range(n): s += d[i]; out.append(s)
    return out
def range_add_ref(n, updates):
    a = [0] * n
    for l, r, v in updates:
        for i in range(l, r + 1): a[i] += v
    return a

# Two pointers.
def two_sum_sorted(a, t):
    i, j = 0, len(a) - 1
    while i < j:
        s = a[i] + a[j]
        if s == t: return True
        if s < t: i += 1
        else: j -= 1
    return False
def two_sum_sorted_ref(a, t): return any(a[i] + a[j] == t for j in range(len(a)) for i in range(j))
def dedup_sorted(a):                                  # in place; returns the length of the unique prefix
    if not a: return 0
    w = 1
    for r in range(1, len(a)):
        if a[r] != a[w - 1]: a[w] = a[r]; w += 1
    return w
def move_zeroes(a):
    w = 0
    for r in range(len(a)):
        if a[r] != 0: a[w], a[r] = a[r], a[w]; w += 1
    return a
def max_area(h):                                      # container with most water
    i, j, best = 0, len(h) - 1, 0
    while i < j:
        best = max(best, (j - i) * min(h[i], h[j]))
        if h[i] < h[j]: i += 1
        else: j -= 1
    return best
def max_area_ref(h): return max([(j - i) * min(h[i], h[j]) for i in range(len(h)) for j in range(i + 1, len(h))] or [0])
def three_sum(a):                                     # all unique triples summing to zero; O(n^2)
    a = sorted(a); out = []
    for i in range(len(a) - 2):
        if i and a[i] == a[i - 1]: continue           # skip duplicate anchors
        l, r = i + 1, len(a) - 1
        while l < r:
            s = a[i] + a[l] + a[r]
            if s < 0: l += 1
            elif s > 0: r -= 1
            else:
                out.append((a[i], a[l], a[r])); l += 1; r -= 1
                while l < r and a[l] == a[l - 1]: l += 1   # skip duplicate second elements only after a match
    return out
def three_sum_ref(a): return sorted(set(tuple(sorted(c)) for c in itertools.combinations(a, 3) if sum(c) == 0))

# Sliding windows.
def longest_unique(s):
    last, start, best = {}, 0, 0
    for i, c in enumerate(s):
        if c in last and last[c] >= start: start = last[c] + 1   # jump past the previous occurrence
        last[c] = i; best = max(best, i - start + 1)
    return best
def longest_unique_ref(s): return max([j - i for i in range(len(s)) for j in range(i, len(s) + 1) if len(set(s[i:j])) == j - i] or [0])
def min_subarray_len(a, t):                           # positive values only
    l, s, best = 0, 0, math.inf
    for r, x in enumerate(a):
        s += x
        while s >= t: best = min(best, r - l + 1); s -= a[l]; l += 1
    return 0 if best == math.inf else best
def min_subarray_len_ref(a, t): return min([j - i for i in range(len(a)) for j in range(i + 1, len(a) + 1) if sum(a[i:j]) >= t] or [0])
def char_replacement(s, k):                           # longest window that k replacements make uniform
    cnt, l, maxf, best = Counter(), 0, 0, 0
    for r, c in enumerate(s):
        cnt[c] += 1; maxf = max(maxf, cnt[c])
        if r - l + 1 - maxf > k: cnt[s[l]] -= 1; l += 1          # window slides; it never shrinks below the best size
        best = max(best, r - l + 1)
    return best
def char_replacement_ref(s, k): return max([j - i for i in range(len(s)) for j in range(i + 1, len(s) + 1) if (j - i) - max(Counter(s[i:j]).values()) <= k] or [0])
def min_window(s, t):
    need = Counter(t); missing = len(need); have = Counter(); l = 0; best = (math.inf, 0, 0)
    for r, c in enumerate(s):
        have[c] += 1
        if c in need and have[c] == need[c]: missing -= 1          # a distinct requirement is now met
        while missing == 0:
            if r - l + 1 < best[0]: best = (r - l + 1, l, r + 1)
            d = s[l]; have[d] -= 1
            if d in need and have[d] < need[d]: missing += 1
            l += 1
    return "" if best[0] == math.inf else s[best[1]:best[2]]
def min_window_ref(s, t):
    need = Counter(t); cands = [s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1) if not need - Counter(s[i:j])]
    if not cands: return ""
    m = min(map(len, cands)); return next(c for c in cands if len(c) == m)

# Binary search.
def first_true(lo, hi, pred):                         # smallest x in [lo, hi) with pred(x) True, pred monotone F..F T..T; hi if none
    while lo < hi:
        mid = (lo + hi) // 2
        if pred(mid): hi = mid
        else: lo = mid + 1
    return lo
def koko(piles, h): return first_true(1, max(piles) + 1, lambda k: sum(-(-p // k) for p in piles) <= h)
def koko_ref(piles, h): return next(k for k in range(1, max(piles) + 1) if sum(math.ceil(p / k) for p in piles) <= h)
def ship_days(w, d):
    def ok(cap):
        days, load = 1, 0
        for x in w:
            if load + x > cap: days += 1; load = 0
            load += x
        return days <= d
    return first_true(max(w), sum(w) + 1, ok)
def ship_days_ref(w, d):
    for cap in range(max(w), sum(w) + 1):
        best = min(max(sum(w[i:j]) for i, j in zip((0,) + c, c + (len(w),))) for k in range(min(d, len(w))) for c in itertools.combinations(range(1, len(w)), k))
        if best <= cap: return cap
def search_rotated(a, t):                             # distinct values, rotated ascending array
    lo, hi = 0, len(a) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if a[mid] == t: return mid
        if a[lo] <= a[mid]:                           # left half sorted
            if a[lo] <= t < a[mid]: hi = mid - 1
            else: lo = mid + 1
        else:                                         # right half sorted
            if a[mid] < t <= a[hi]: lo = mid + 1
            else: hi = mid - 1
    return -1
def find_min_rotated(a):
    lo, hi = 0, len(a) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] > a[hi]: lo = mid + 1               # minimum lies strictly right of mid
        else: hi = mid
    return a[lo]
def median_two_sorted(a, b):                          # O(log min(m, n)) partition search
    if len(a) > len(b): a, b = b, a
    m, n = len(a), len(b); half = (m + n + 1) // 2; lo, hi = 0, m
    while lo <= hi:
        i = (lo + hi) // 2; j = half - i
        al = a[i - 1] if i > 0 else -math.inf; ar = a[i] if i < m else math.inf
        bl = b[j - 1] if j > 0 else -math.inf; br = b[j] if j < n else math.inf
        if al <= br and bl <= ar:
            return max(al, bl) if (m + n) % 2 else (max(al, bl) + min(ar, br)) / 2
        if al > br: hi = i - 1
        else: lo = i + 1
def median_ref(a, b): c = sorted(a + b); k = len(c); return c[k // 2] if k % 2 else (c[k // 2 - 1] + c[k // 2]) / 2
def sqrt_bisect(x, tol=1e-12):                        # binary search on a real answer: fixed iteration count
    lo, hi = 0.0, max(1.0, x)
    for _ in range(100):
        mid = (lo + hi) / 2
        if mid * mid < x: lo = mid
        else: hi = mid
    return hi

# Kadane, maximum product, Dutch national flag.
def kadane(a):
    best = cur = a[0]
    for x in a[1:]: cur = max(x, cur + x); best = max(best, cur)
    return best
def kadane_ref(a): return max(sum(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1))
def max_product(a):
    hi = lo = best = a[0]
    for x in a[1:]:
        cand = (x, hi * x, lo * x); hi, lo = max(cand), min(cand); best = max(best, hi)
    return best
def max_product_ref(a): return max(math.prod(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1))
def dutch_flag(a):                                    # invariant: [0,lo) = 0, [lo,mid) = 1, [mid,hi] unknown, (hi,end) = 2
    lo, mid, hi = 0, 0, len(a) - 1
    while mid <= hi:
        if a[mid] == 0: a[lo], a[mid] = a[mid], a[lo]; lo += 1; mid += 1
        elif a[mid] == 1: mid += 1
        else: a[mid], a[hi] = a[hi], a[mid]; hi -= 1
    return a

ri = lambda n, lo, hi: [R.randint(lo, hi) for _ in range(n)]
check("two_sum", two_sum, two_sum_ref, lambda: (ri(R.randint(0, 9), -5, 5), R.randint(-6, 6)))
check("group_anagrams", group_anagrams, group_anagrams_ref, lambda: (["".join(R.choice("abc") for _ in range(R.randint(1, 3))) for _ in range(R.randint(0, 8))],))
check("subarray_sum_k (prefix hash)", subarray_sum_k, subarray_sum_k_ref, lambda: (ri(R.randint(0, 12), -3, 3), R.randint(-3, 3)))
check("subarray_xor_k", subarray_xor_k, subarray_xor_k_ref, lambda: (ri(R.randint(0, 12), 0, 7), R.randint(0, 7)))
check("product_except_self", product_except_self, product_except_self_ref, lambda: (ri(R.randint(1, 7), -3, 3),))
check("range_add (difference array)", range_add, range_add_ref, lambda: (lambda n: (n, [(l, R.randint(l, n - 1), R.randint(-3, 3)) for l in ri(R.randint(0, 5), 0, n - 1)]))(R.randint(1, 8)))
check("two_sum_sorted", two_sum_sorted, two_sum_sorted_ref, lambda: (sorted(ri(R.randint(0, 9), -5, 5)), R.randint(-6, 6)))
for _ in range(300):
    a = sorted(ri(R.randint(0, 10), 0, 4)); b = a[:]; k = dedup_sorted(b); assert b[:k] == sorted(set(a))
    a = ri(R.randint(0, 10), 0, 3); b = move_zeroes(a[:]); assert b == [x for x in a if x] + [0] * a.count(0)
    a = ri(R.randint(0, 12), 0, 2); assert dutch_flag(a[:]) == sorted(a)
print(f"{'dedup / move_zeroes / dutch_flag':34s} ok (300 random cases each)")
check("max_area", max_area, max_area_ref, lambda: (ri(R.randint(0, 9), 0, 9),))
check("three_sum", three_sum, three_sum_ref, lambda: (ri(R.randint(0, 9), -4, 4),))
check("longest_unique", longest_unique, longest_unique_ref, lambda: ("".join(R.choice("abcd") for _ in range(R.randint(0, 12))),))
check("min_subarray_len (positive)", min_subarray_len, min_subarray_len_ref, lambda: (ri(R.randint(0, 10), 1, 5), R.randint(1, 15)))
check("char_replacement", char_replacement, char_replacement_ref, lambda: ("".join(R.choice("ABC") for _ in range(R.randint(0, 12))), R.randint(0, 3)))
check("min_window", min_window, min_window_ref, lambda: ("".join(R.choice("abc") for _ in range(R.randint(0, 10))), "".join(R.choice("abc") for _ in range(R.randint(1, 3)))))
check("koko (binary search on answer)", koko, koko_ref, lambda: (lambda p: (p, R.randint(len(p), len(p) + 8)))(ri(R.randint(1, 6), 1, 20)))
check("ship_days", ship_days, ship_days_ref, lambda: (lambda w: (w, R.randint(1, len(w))))(ri(R.randint(1, 6), 1, 9)), trials=200)
def rot_case():
    a = sorted(R.sample(range(30), R.randint(1, 10))); k = R.randrange(len(a)); return (a[k:] + a[:k], R.randint(0, 30))
check("search_rotated", lambda a, t: search_rotated(a, t), lambda a, t: a.index(t) if t in a else -1, rot_case)
check("find_min_rotated", lambda a, t: find_min_rotated(a), lambda a, t: min(a), rot_case)
check("median_two_sorted", median_two_sorted, median_ref, lambda: (sorted(ri(R.randint(0, 6), -9, 9)), sorted(ri(R.randint(1, 6), -9, 9))))
check("kadane", kadane, kadane_ref, lambda: (ri(R.randint(1, 10), -5, 5),))
check("max_product", max_product, max_product_ref, lambda: (ri(R.randint(1, 8), -3, 3),))
print(f"sqrt by bisection: sqrt(2) error {abs(sqrt_bisect(2.0) - math.sqrt(2)):.1e}, sqrt(1e-6) error {abs(sqrt_bisect(1e-6) - 1e-3):.1e}")
```

The tests compare every function with a brute-force version on 300 random inputs (200 for the shipping problem, whose brute force enumerates all splits); all pass.

### Practice with anagrams

Two strings are anagrams when every character occurs equally often in both. Comparing sets loses multiplicity. For example, `"aab"` and `"abb"` have the same set of characters and the same length, but the first has two occurrences of `a` and the second has one. A frequency map preserves that information. With a fixed alphabet, use an array of counts. With arbitrary Unicode code points, use a map and decide up front whether case, punctuation, or Unicode normalization belongs to the problem definition.

```python
from collections import Counter


def are_anagrams(left, right):
    return len(left) == len(right) and Counter(left) == Counter(right)


assert are_anagrams("silent", "listen")
assert not are_anagrams("aab", "abb")
assert are_anagrams("", "")
assert not are_anagrams("", "a")
```

With a hash table, the two frequency maps take expected linear time and space proportional to the number of distinct characters. If the task defines anagrams after normalization, normalize both strings before applying the length and count checks.

## Fundamentals and follow-up

### Prefix sums and signed windows

**Fundamentals.** The values are $[2,-1,4]$. Find the sum of the half-open interval from index 1 up to index 3.

**Follow-up.** Explain why a shrinking sliding window for sum at most $K$ can fail with negatives. Give an example for $K=3$.

### Worked solutions

**Fundamentals.** The interval contains $-1$ and 4, so the sum is 3. The right endpoint is excluded.

**Follow-up.** On $[4,-2]$ the first prefix exceeds 3 but extending it gives sum 2. Discarding 4 immediately can lose the longest feasible window. The standard two-pointer rule relies on extension being unable to shrink the sum, a property of nonnegative inputs.

## Further reading

Jon Bentley, *Programming Pearls* (2nd edition, 1999), column 8 (the maximum subarray problem and Kadane's algorithm). Robert Boyer and J Strother Moore, "MJRTY: a fast majority vote algorithm" (1991). Jayadev Misra and David Gries, "Finding repeated elements" (Science of Computer Programming, 1982). Steven Halim and Felix Halim, *Competitive Programming 4* (2020), chapters on data structures and problem-solving paradigms. Antti Laaksonen, *Competitive Programmer's Handbook* (2018, freely available), chapters on arrays, prefix sums and two pointers. Chapter 64 of the ML part applies these invariants to retrieval and streaming ML computations.

**Primary course material (Appendix G).** [G02: MIT 6.006 Introduction to Algorithms, Spring 2020: lecture and recitation notes](source:G02); [G03: Open Data Structures (pseudocode edition)](source:G03); [G04: Competitive Programmer's Handbook](source:G04).
