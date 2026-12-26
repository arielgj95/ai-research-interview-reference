# The coding interview and a method for solving problems

You are given a list of integers and a target. Return two different positions whose values sum to that target. Try the list [3, 3] with target 6. There are two separate positions, even though their values match. Now try [3] with the same target. In that case the one position cannot do both jobs.

A small example can uncover a requirement before you write code. Use that habit throughout an interview. Define the answer, work through small inputs, and describe what your program remembers as it processes a larger one.

## What a coding interview measures

A coding interview is a work sample under artificial conditions: 45 to 60 minutes, one or two problems, an interviewer who knows the problem well and has a rubric. The rubrics used at large companies differ in wording but measure the same few things.

**Problem solving.** Can the candidate understand a specification, find an algorithm that is correct and efficient enough, and reason about why it is correct? Recalling a known solution earns some credit, but interviewers often modify standard problems precisely to see whether the candidate can derive rather than recall.

**Coding.** Is the code correct, clear and idiomatic, with sensible names and structure? Would a colleague be comfortable maintaining it? Is the candidate fluent in the language, or fighting it?

**Verification.** Does the candidate test their own code, find their own bugs, and consider edge cases, without being prompted?

**Communication.** Can the interviewer follow the reasoning? Does the candidate explain choices, listen to hints, and adjust?

These dimensions are scored separately, so a candidate who produces an optimal solution silently, without testing, scores lower than one who produces the same solution while explaining and testing it, and a candidate who does not finish but reasons clearly and writes clean code for the parts completed can still pass. The practical consequence is that the interview is a performance of a process, not a race to the answer.

The difficulty of problems varies by company and level. Most interviews use problems equivalent to "medium" problems on common practice sites, sometimes "hard", solved with the standard patterns of Chapters 111–123; quantitative firms and some research roles go further (Chapters 124–127). The interviewer's follow-up questions ("what if the input does not fit in memory?", "what if there are many queries?", "can you do it in constant space?") test depth beyond the first solution.

## A method for unfamiliar problems

The method below turns problem solving into a sequence of steps that can be performed aloud. It is not meant to be followed mechanically; experienced candidates compress it. But when stuck, returning to it almost always helps.

### Understand the problem

Restate the inputs, the required output, and any restrictions that affect the answer. A question worth asking is one whose answer could change either the returned value or the algorithm. For the two-position problem, ask what to return when there is no pair and whether any valid pair is acceptable when several exist. Repeated values are a separate issue from repeated positions: two equal values may form a valid answer if they occur at different indices.

For another example, suppose the prompt asks for the longest contiguous run with sum at most $k$. A contiguous run uses consecutive positions. With nonnegative values, moving the right end forward can only increase the sum, and moving the left end forward can only decrease it. Once a start position gives too large a sum at the current right end, it will still be too large at any later right end. That is why a sliding-window algorithm can discard that start permanently. If negative values are allowed, try $[5,-4]$ with $k=2$. The first value alone is too large, but both values together sum to 1. Discarding the start after the first value would lose the correct answer. The sign constraint changes the algorithm.

Input size changes what you can afford. Enumerating all pairs takes roughly $n(n-1)/2$ checks for a list of length $n$. That is 190 checks at $n=20$ and nearly five billion at $n=100{,}000$. The exact runtime depends on what happens per check, the implementation, and the machine. Compare the sizes of the searches before guessing a time budget. Also ask whether the input is sorted, whether it can be modified, and whether it arrives all at once or in a stream when those facts affect your choices.

### Work an example by hand

Construct a small example, preferably not the one in the statement, and solve it by hand. This catches misunderstandings ("at most" versus "exactly", inclusive versus exclusive bounds, whether a subarray must be non-empty) before they become bugs, and often reveals the structure that the algorithm will exploit. Choose an example with the features that matter: duplicates, a negative number, a tie.

### State a brute-force solution

Describe, briefly, the most direct correct algorithm and its complexity, even if you already know a better one. This has three purposes. It shows the interviewer that you understand the search space. It gives a fallback if the optimal solution proves elusive (a working brute force is worth more than a broken optimal solution). And it exposes the **bottleneck**, the repeated work that the better algorithm will remove.

### Find the bottleneck and remove it

Ask what work the brute force repeats or wastes. The answer usually suggests a technique:

| The brute force repeatedly... | Technique to try |
|---|---|
| searches for a value or a complement | hash map or set (Chapter 111) |
| recomputes sums of ranges | prefix sums (Chapter 111) |
| reconsiders left endpoints that can never help | two pointers or sliding window (Chapter 111) |
| scans for the next larger or smaller element | monotonic stack (Chapter 112) |
| searches a sorted or monotone space linearly | binary search, possibly on the answer (Chapter 113) |
| finds the current minimum or maximum of a changing set | heap (Chapter 115) |
| solves the same subproblem again | memoization or dynamic programming (Chapters 119–120) |
| explores choices that cannot lead to a solution | pruning in backtracking (Chapter 118) |
| merges or checks connectivity of groups | union–find (Chapter 117) |
| compares strings character by character from scratch | hashing, tries, or string algorithms (Chapters 122 and 126) |
| answers range queries by scanning | Fenwick or segment trees, sparse tables (Chapter 124) |

When no row applies, other questions help: does sorting the input make the problem easier? Is there a monotone property that would allow binary search? Can the problem be modelled as a graph (states as nodes, moves as edges)? What is the answer for the first $i$ elements, and how does it change when element $i+1$ is added (the question behind dynamic programming and greedy algorithms)? Can a simpler version (one dimension instead of two, no duplicates, small values) be solved, and does its solution generalize? Chapter 128 trains this recognition systematically.

### State the invariant and the complexity before coding

An **invariant** is a property that holds at a specific point of every iteration and implies correctness at the end. For a sliding window: "after the shrinking loop, the window from `left` to `right` is valid, and it is the longest valid window ending at `right`." For binary search: "the answer, if it exists, lies in the current interval." For a top-$`k`$ heap: "the heap holds the $k$ largest elements seen so far." Stating the invariant aloud does more than impress the interviewer: it determines the code. The loop bounds, the update order and the termination condition follow from it, and when the code is wrong, checking the invariant at each step locates the bug.

State the time and space complexity of the planned algorithm, including every phase (sorting, building a structure, the main loop, producing the output), and distinguish auxiliary space from the space of the output. Then ask whether the interviewer is happy with the approach before writing code. This gives them a chance to redirect you before time is spent on an approach they consider insufficient, and interviewers usually do.

### Write the code

Write the code in logical units: a helper for each conceptual operation, clear names tied to the invariant (`window_sum`, `left`, `best_length`, not `x`, `t`, `tmp`), and no premature cleverness. Speak while writing, but at the level of intent ("now I shrink the window until it is valid again"), not syntax. If a detail is uncertain (the exact name of a library function, an edge case), say so, choose, and mark it to revisit. Prefer the standard library: `collections.Counter`, `defaultdict`, `deque`, `heapq`, `bisect`, `itertools`, `functools.lru_cache` (Chapter 106).

### Test by hand, then with edge cases

When the code is written, do not announce that it is done. Trace it on the small example, writing down the values of the key variables after each iteration in a table, exactly as the interpreter would execute it, not as you intended it to execute. Then consider edge cases: empty input, a single element, all elements equal, the answer at the beginning or the end, negative numbers, very large values, duplicates. Fix bugs calmly, explaining what was wrong.

Tracing is the most underused skill in coding interviews, and the one most directly visible to the interviewer. A trace table for the two-sum function of the worked example below makes the point.

```python
# fragment
def two_sum(nums, target):
    seen = {}                       # value -> index, for indices < i
    for i, x in enumerate(nums):
        need = target - x
        if need in seen:
            return [seen[need], i]
        seen[x] = i
    return None
```

For `nums = [3, 2, 4]` and `target = 6`:

| `i` | `x` | `need` | `need in seen`? | `seen` after the iteration |
|---|---|---|---|---|
| 0 | 3 | 3 | no (`seen` is empty) | `{3: 0}` |
| 1 | 2 | 4 | no | `{3: 0, 2: 1}` |
| 2 | 4 | 2 | yes, index 1 | returns `[1, 2]` |

The trace also answers a classic follow-up: with `nums = [3, 3]` and `target = 6`, the first 3 is stored before the second is examined, so the answer `[0, 1]` is found, while inserting into `seen` before checking would wrongly pair the element with itself in `[3]` with target 6. The order "check, then insert" is the invariant "`seen` contains indices less than `i`" made concrete.

### Optimize and discuss follow-ups

Once a correct solution exists, discuss whether it can be improved (time, space, a single pass, streaming input), and answer the interviewer's variations. A good habit is to anticipate them: "if the array were sorted, two pointers would give constant extra space"; "if we had many queries with different targets, we would preprocess."

## Communicating during the interview

Thinking aloud is a skill that must be practised separately from problem solving, because explaining while thinking is harder than either alone. Useful habits:

**Narrate decisions, not keystrokes.** "I'll keep a dictionary from value to index so that I can find the complement in constant time" is informative; "now I'm writing a for loop" is not.

**Use the interviewer.** Interviewers give hints, sometimes subtle ones ("is there anything special about the input?"). A hint is not a failure; ignoring one is. When stuck, say what you have tried and where it fails: "the brute force is quadratic because for each right end I scan all left ends; I'm looking for a way to avoid rescanning." Interviewers can only help with what they can see.

**Check in at decision points.** Before coding, after a solution works, and when choosing between two approaches. Avoid asking for confirmation after every line.

**Be honest about uncertainty.** "I believe `heapq` has `nlargest`; if not, I would maintain a size-$`k`$ heap" is better than bluffing.

**Manage time aloud.** "We have 15 minutes left; I'll finish the main case and then handle the edge cases." Interviewers appreciate candidates who protect a complete solution.

### Change the tie rule and check the algorithm

Start with two-sum and add this requirement: among all valid position pairs $(i,j)$ with $i< j$, return the smallest $i$, and for that $i$ the smallest $j$. For values $[2,4,6,8]$ and target 10, both $(1,2)$ and $(0,3)$ qualify. A forward scan that returns as soon as it sees a match finds $(1,2)$. The requested pair is $(0,3)$.

A simple reference checks the pairs in their required order. To avoid examining every pair, scan the array from right to left. At position $i$, keep a dictionary from each value already seen to its smallest index to the right of $i$. To check the current value $x$, look up $10-x$ for this example, or $\mathrm{target}-x$ in general. If it is present, the stored index is the smallest eligible $j$ for this $i$. Record the pair, then add $x$ at position $i$ to the dictionary. This ordering of the lookup and update ensures the two indices are different. As the scan moves left, every match has a smaller $i$ than the previous one, so keep the last pair found.

```python
def first_ordered_pair(values, target):
    nearest_right = {}
    answer = None
    for i in range(len(values) - 1, -1, -1):
        value = values[i]
        j = nearest_right.get(target - value)
        if j is not None:
            answer = (i, j)
        nearest_right[value] = i
    return answer

assert first_ordered_pair([2, 4, 6, 8], 10) == (0, 3)
assert first_ordered_pair([3, 3, 3], 6) == (0, 1)
assert first_ordered_pair([3], 6) is None
```

There are $n$ dictionary lookups and $n$ updates, so the scan takes expected $O(n)$ time with ordinary hash-table assumptions and stores up to $n$ distinct values. The quadratic reference still has a purpose: use it on short arrays to catch tie-breaking and repeated-value mistakes.

## Debugging without a debugger

When a trace reveals a wrong value, locate the first point at which the state violates the invariant; the bug is in the code that runs just before it. Common sources, in rough order of frequency: off-by-one errors in ranges and loop bounds (Python's `range(a, b)` excludes `b`; slices `a[l:r]` exclude `r`); updating a variable before using its old value (in linked-list rewiring, Chapter 112, and in two-variable dynamic programming updates); mutating a collection while iterating over it; aliasing (two names for the same mutable object, such as rows of a grid created with `[[0] * m] * n`, Chapter 106); forgetting to handle the empty case; integer division and negative numbers (Python's `//` rounds towards negative infinity, so `-7 // 2 == -4`); and comparison direction errors (`<` versus `<=`) that only matter with duplicates.

If the bug cannot be found by reasoning in a minute or two, insert a mental print statement: choose one variable and trace only it. Under time pressure, say what you are checking.

## Interview formats

**Live algorithmic interviews.** One or two problems in a shared editor, sometimes without the ability to run code. The method above applies directly. Some companies (Meta is often reported) expect two medium problems in 45 minutes, which leaves about 20 minutes per problem and rewards fluency with standard patterns.

**Multi-part practical problems.** Several companies, including frontier laboratories according to candidate reports (Chapter 103), use one problem with several parts, each extending the previous: implement an in-memory key-value store; add expiry; add transactions; make it persistent. Here code organization matters more than algorithmic cleverness: a clean class with small methods can be extended in the next part, while a monolithic function must be rewritten. Tests should pass after each part. Chapter 107 (object-oriented design) and Chapter 129 (company mocks) contain such problems.

**Online assessments.** Timed problem sets on platforms such as HackerRank or CodeSignal, with hidden test cases. Strategy differs: read all problems first and solve the easiest first; write a brute force quickly to secure partial credit on small tests, then optimize; test edge cases yourself, because hidden tests always include them (empty input, maximum sizes, duplicates); and watch the time and memory limits implied by the input sizes.

**Take-home tasks.** A larger problem done over hours or days. Assessed like professional work: correctness, tests, structure, documentation, and a short explanation of design decisions and trade-offs. Do not over-engineer; do include tests and a README.

**Interviews with an AI assistant.** Some companies have begun allowing or requiring the use of an AI coding assistant in some rounds (reported for Meta in 2026 preparation guides). The assessment then shifts towards problem decomposition, specifying what the assistant should produce, reviewing its output critically (it is often subtly wrong at edge cases), testing, and integrating. The skills of this part, recognizing the right algorithm and verifying code by tracing and testing, matter more, not less, when code is generated.

**Code review and debugging rounds.** Some interviews present existing code with bugs or design problems and ask the candidate to review it. Chapter 110 treats this format.

## The language

Use the language you are most fluent in, unless the role requires another. This book uses Python because it is the most common interview language for the roles discussed and because its brevity keeps the algorithm visible. Python's costs (recursion limits, slower loops, hidden complexity in slicing and string concatenation) are treated in Chapter 106. Candidates using C++ or Java should know their standard libraries equally well (priority queues, ordered maps, hash maps, deques); the algorithms do not change.

## A complete worked interview

The following reconstruction shows the method applied to a problem of medium difficulty, with the interviewer's prompts.

*Interviewer.* "Given an array of integers and an integer $k$, return the number of contiguous subarrays whose sum equals $k$."

*Candidate.* "Can the integers be negative? And how large can the array be?" *Interviewer.* "Yes, negatives are allowed; up to $10^5$ elements." *Candidate.* "Then a quadratic algorithm is too slow, about $5\times10^9$ pairs, so I need something near linear. And because values can be negative, a sliding window won't work: extending a window can decrease its sum, so there is no monotone shrinking rule."

*Candidate.* "Let me take an example: `[1, 2, 3, -2, 2]` with $k=3$. The subarrays summing to 3 are `[1, 2]`, `[3]`, `[3, -2, 2]`, and `[-2, 2]`... no, that sums to 0. Let me redo it: `[1, 2]` = 3, `[3]` = 3, `[3, -2, 2]` = 3, and `[2, 3, -2]` = 3. So four."

*Candidate.* "Brute force: for each start and end, sum the elements, $O(n^3)$, or $O(n^2)$ with a running sum per start. The repeated work is recomputing sums of ranges. With prefix sums $P_j=\sum_{t< j}a_t$, the sum of the subarray from $i$ to $j-1$ is $P_j-P_i$, so I need the number of pairs $i< j$ with $P_i=P_j-k$. For each $j$, that's a count of earlier prefix sums equal to $P_j-k$, which a hash map from prefix-sum value to count gives in constant time."

*Candidate.* "Invariant: before processing element $j$, the map contains the counts of $P_0,\dots,P_j$... let me be careful: before adding element $j$ to the running sum, the map holds the counts of the prefix sums of all strictly earlier prefixes, including the empty prefix $P_0=0$, which must be in the map from the start so that subarrays starting at index 0 are counted. Time $O(n)$ expected, space $O(n)$."

*Interviewer.* "Sounds good."

```python
def count_subarrays_with_sum(nums, k):
    counts = {0: 1}           # prefix sum -> number of earlier prefixes with that sum
    running = 0
    total = 0
    for x in nums:
        running += x
        total += counts.get(running - k, 0)
        counts[running] = counts.get(running, 0) + 1
    return total

assert count_subarrays_with_sum([1, 2, 3, -2, 2], 3) == 4
assert count_subarrays_with_sum([], 0) == 0
assert count_subarrays_with_sum([0, 0, 0], 0) == 6      # every non-empty subarray
assert count_subarrays_with_sum([1, -1, 1, -1], 0) == 4
```

*Candidate, tracing.* "For `[1, 2, 3, -2, 2]` and $k=3$:"

| element | `running` after adding | `running - k` | count found | `total` | `counts` after the update |
|---|---|---|---|---|---|
| (start) | 0 | | | 0 | `{0: 1}` |
| 1 | 1 | −2 | 0 | 0 | `{0: 1, 1: 1}` |
| 2 | 3 | 0 | 1 | 1 | `{0: 1, 1: 1, 3: 1}` |
| 3 | 6 | 3 | 1 | 2 | `{..., 6: 1}` |
| −2 | 4 | 1 | 1 | 3 | `{..., 4: 1}` |
| 2 | 6 | 3 | 1 | 4 | `{..., 6: 2}` |

"Four, matching the example. The check happens before the update, so a subarray of length zero is never counted, even when $k=0$; the `[0, 0, 0]` test checks that: six non-empty subarrays all sum to 0."

*Interviewer.* "What if I asked for the longest such subarray instead of the count?" *Candidate.* "Then store the earliest index of each prefix sum instead of a count, and for each $j$ the longest subarray ending at $j$ starts just after the earliest index with prefix sum $P_j-k$; only insert a prefix sum if it is not already present, to keep the earliest."

*Interviewer.* "And if all numbers were positive?" *Candidate.* "Then a sliding window gives $O(1)$ extra space: the window sum increases when extending and decreases when shrinking, so for each right end there is at most one left end with the exact sum, found by shrinking while the sum exceeds $k$."

This exchange contains every element of the rubric: clarification that changed the algorithm, an example that caught a mistake (the candidate corrected an arithmetic slip openly), the brute force and its bottleneck, an invariant including the subtle initialization, complexity, clean code, a trace, edge-case tests, and fluent answers to follow-ups.

## The theory behind the method

The method above is a procedure; this section supplies the three pieces of theory that make it more than a checklist. The first is what it means to *reduce* a problem to a known technique, and what must be proved when one does. The second is how to know that a solution cannot be improved, so that the answer to "can you do better?" is sometimes a justified no. The third is why random testing on small inputs finds bugs, and when it does not.

### Reductions and their proof obligations

Most of the "find the bottleneck" table is a list of **reductions**: the new problem is transformed into one whose solution is known. Formally, a reduction from problem $A$ to problem $B$ is a pair of maps: $f$ transforms an instance $x$ of $A$ into an instance $f(x)$ of $B$, and $g$ transforms a solution of $f(x)$ back into a solution of $x$. The reduction is correct if, for every instance $x$, applying $g$ to a correct answer for $f(x)$ gives a correct answer for $x$. Its cost is the time to compute $f$ and $g$ plus the cost of solving $B$ on an instance of size $|f(x)|$, which may be larger than $|x|$. An interviewer who hears "this is just two-sum on prefix sums" is entitled to ask for both obligations: why the answers coincide, and what the transformation costs.

*Example 1: counting subarrays with sum* $`k`$. The map sends the array $a_0,\dots,a_{n-1}$ to the prefix sums $P_0,\dots,P_n$. The correspondence sends the subarray $a_i,\dots,a_{j-1}$ (with $0\le i< j\le n$) to the pair $(i,j)$, and its sum is $P_j-P_i$. This correspondence is a bijection between non-empty subarrays and pairs $i< j$, so the number of subarrays with sum $k$ equals the number of pairs $i< j$ with $P_j-P_i=k$ exactly, with no double counting and no omission. The cost of the map is $O(n)$, and the pair-counting problem is solved by one pass with a hash map. Both obligations are discharged, and the proof also explains the initial entry $P_0=0$: without it, the pairs with $i=0$, which are the subarrays starting at index 0, would be missing.

*Example 2: the minimum number of meeting rooms.* The map sends the meetings to an interval graph (one vertex per meeting, an edge between overlapping meetings), and rooms are colours. The minimum number of colours of any graph is at least its largest clique, because the vertices of a clique need distinct colours. For intervals the converse holds: a set of pairwise overlapping intervals on a line has a common point (the largest start is at most the smallest end, by pairwise overlap of the intervals attaining them), so the largest clique equals the **depth**, the maximum number of intervals containing one point, which a sweep computes; and the greedy colouring of Chapter 121 uses exactly that many colours. The reduction therefore turns an NP-hard problem in general graphs (colouring) into a linear sweep, and the reason is a special property of the instances produced, not of colouring.

*Example 3: "minimise the largest part" to a decision problem.* To split an array of non-negative numbers into at most $m$ contiguous parts minimising the largest part sum, define the decision problem $D(c)$: "is there a split into at most $m$ parts each of sum at most $c$?" The obligations are monotonicity (if $D(c)$ holds then $D(c')$ holds for $c'\ge c$, because the same split works) and a search range that contains the answer ($\max_i a_i\le c^\ast\le\sum_i a_i$). Then binary search on $c$ finds the smallest feasible $c$ with $O(\log\sum_i a_i)$ calls to a decision procedure. The decision procedure needs its own proof: the greedy that fills each part as far as possible uses the fewest parts, by a stays-ahead argument (after $t$ parts the greedy has covered at least as long a prefix as any other split, Chapter 121). Without non-negativity, the greedy check is wrong, which is exactly the kind of hidden assumption an interviewer looks for.

**Direction.** A reduction from $A$ to $B$ shows that $B$ is at least as hard as $A$ (an algorithm for $B$ gives one for $A$). To use a known algorithm, reduce the new problem *to* the known one; to argue that a new problem is hard, reduce a known hard problem *to* the new one. Mixing the directions is a common error in interviews about NP-hardness (Chapter 127).

### Knowing when to stop optimising

"Can you do better?" has three kinds of honest answer: yes, with a better algorithm; no, with a lower bound; or not unless a widely believed conjecture is false. Interviewers rarely expect a full lower-bound proof, but a candidate who can say which kind applies, and why, shows command of the problem. Chapter 108 develops the proofs; the forms used in interviews are these.

**Reading the input.** If every input element can change the answer, an algorithm that does not read some element can be fooled by changing that element, so $\Omega(n)$ time is necessary: the maximum of an unsorted array, whether a value occurs, the sum. The argument fails when the input has structure that makes most elements irrelevant: a sorted array is searched in $O(\log n)$, a peak is found in $O(\log n)$ (Chapter 113), and a sorted matrix in $O(m+n)$. A sublinear target is therefore a hint that the input's structure must be exploited.

**Counting outputs.** If an algorithm learns about its input only through yes/no tests (comparisons, in particular), and the problem has $K$ possible answers that must be distinguished, then some input forces at least $\lceil\log_2K\rceil$ tests, because $t$ tests have at most $2^t$ outcome sequences. Sorting has $n!$ answers, hence $\Omega(n\log n)$ comparisons; searching a sorted array has $n+1$ answers (the insertion point), hence $\lceil\log_2(n+1)\rceil$ comparisons. The bound does not apply to algorithms that use values in other ways (hashing, counting sort, bit tricks), and saying so is part of the answer.

**Conditional lower bounds.** For many polynomial problems no unconditional lower bound beyond reading the input is known, but **fine-grained complexity** shows that a faster algorithm would refute a well-known conjecture. Three conjectures have carried most of the weight. Two of them, 3SUM and APSP, are now in doubt, as explained below. The **3SUM conjecture** said: no algorithm decides in $O(n^{2-\varepsilon})$ time, for any $\varepsilon>0$, whether $n$ integers contain three summing to zero. The **orthogonal-vectors conjecture**: no algorithm decides in $O(n^{2-\varepsilon}\mathrm{poly}(d))$ time whether two of $n$ Boolean vectors of dimension $d$ are orthogonal; it follows from the **strong exponential time hypothesis** (SETH), which says that $k$-SAT on $N$ variables cannot be solved in $O(2^{(1-\varepsilon)N})$ time for every $k$ with a single $\varepsilon>0$. The **APSP conjecture** said: all-pairs shortest paths with integer weights need $n^{3-o(1)}$ time. In October 2026, [Alman and Vassilevska Williams](https://arxiv.org/abs/2610.06783) published a preprint with algorithms for integer 3SUM in $O(n^{1.9992})$ and for APSP in $O(n^{2.9995})$ time, which would refute both conjectures. Other groups have since given simplified versions. We read the abstracts and did not check the proofs; Chapter 111 has the details. Neither result touches SETH or orthogonal vectors. Edit distance and the longest common subsequence cannot be computed in $O(n^{2-\varepsilon})$ time unless SETH fails (Backurs and Indyk, STOC 2015; Abboud, Backurs and Vassilevska Williams, FOCS 2015). Many geometric problems are 3SUM-hard, but if the preprints are right, this no longer means that they need quadratic time. The practical reading in an interview: if asked for exact edit distance between two strings of length $10^6$, the expected answer is not a strongly subquadratic exact algorithm but a change of problem (bounded distance $k$, solvable in $O(nk)$ by computing only a diagonal band; an approximation; or a heuristic filter), and explaining why is a strong signal.

### Why random testing on small inputs works

The laboratory below builds the harness that compares a fast solution with a brute force on random inputs. A simple probability model explains when it works. Suppose a bug makes the output wrong on a fraction $p$ of the inputs drawn by the generator. Independent tests miss the bug with probability $(1-p)$ each, so $t$ tests all miss it with probability

```math
(1-p)^t\le e^{-pt},
```

and to detect the bug with probability at least $1-\delta$ it suffices that $t\ge\ln(1/\delta)/p$. Everything therefore depends on $p$, and $p$ depends on the generator, not on the bug alone. A bug that appears only when every element of an array is negative has $p=q^n$ for arrays of length $n$ whose elements are independently negative with probability $q$: tiny for long arrays, large for short ones. Generators should therefore draw small lengths and small value ranges, where coincidences (duplicates, all-equal arrays, zeros, all-negative arrays) are likely. The empirical observation that most bugs have a small counterexample is called the **small-scope hypothesis** (Jackson, *Software Abstractions*, 2006); it is a claim about the bugs people write, supported by experience and by studies on specific programs, not a theorem, and bugs that need large inputs (integer overflow, recursion depth, quadratic slow paths) escape it and need targeted tests.

The following measurement plants exactly that bug: Kadane's algorithm initialized with $0$ returns 0 instead of the largest (negative) element when every element is negative.

```python
import math, random, time

def t105_loop_rate(n=1_000_000, reps=3):
    best = float('inf')
    for _ in range(reps):
        start = time.perf_counter()
        total = 0
        for i in range(n):
            total += i & 7
        best = min(best, time.perf_counter() - start)
    return n / best

def t105_hash_rate(reps=3):
    data = [random.Random(1051).randint(-5, 5) for _ in range(300_000)]
    best = float('inf')
    for _ in range(reps):
        start = time.perf_counter()
        count_subarrays_with_sum(data, 3)
        best = min(best, time.perf_counter() - start)
    return len(data) / best

t105_loop, t105_hash = t105_loop_rate(), t105_hash_rate()
print(f'bare loop iterations per second: {t105_loop:.1e}; hash-map steps per second: {t105_hash:.1e}')
for t105_name, t105_cost in [('n log n', lambda n: n * math.log2(n)), ('n^2', lambda n: n * n),
                             ('n^3', lambda n: n ** 3), ('2^n n', lambda n: 2 ** n * n)]:
    lo, hi = 2, 10 ** 9
    while lo < hi:                       # largest n whose step count fits one second
        mid = (lo + hi + 1) // 2
        if t105_cost(mid) <= t105_hash:
            lo = mid
        else:
            hi = mid - 1
    print(f'  {t105_name:8s} largest n in one second at the hash-map rate: {lo:,}')

def t105_kadane_buggy(a):
    best = cur = 0                        # planted bug: the empty subarray is not allowed
    for x in a:
        cur = max(x, cur + x)
        best = max(best, cur)
    return best

def t105_kadane_brute(a):
    return max(sum(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1))

t105_rng = random.Random(105)
for t105_n in (1, 2, 4, 8, 16):
    for t105_v in (3, 10):
        t105_hits = 0
        for _ in range(10_000):
            t105_a = [t105_rng.randint(-t105_v, t105_v) for _ in range(t105_n)]
            t105_hits += t105_kadane_buggy(t105_a) != t105_kadane_brute(t105_a)
        t105_p = t105_hits / 10_000
        t105_exact = (t105_v / (2 * t105_v + 1)) ** t105_n   # all elements negative
        assert abs(t105_p - t105_exact) < 0.02
        t105_need = math.ceil(math.log(100) / t105_exact)
        print(f'n={t105_n:2d} values in [-{t105_v},{t105_v}]: p measured {t105_p:.4f}, '
              f'exact {t105_exact:.2e}, tests for 99% detection {t105_need:,}')
```

In two recorded runs on the machine that built this edition (one of them under load from other jobs), a bare Python loop ran $3.6$ to $5.7\times10^7$ iterations per second and the prefix-sum counter of the worked interview processed $1.0$ to $1.5\times10^7$ elements per second; timings vary by machine, load and Python version, so the printed values are what matter on the reader's machine. At the hash-map rate, one second allows $n$ up to about $5$ to $7\times10^5$ for an $n\log n$ algorithm, about 3,200 to 3,900 for $n^2$, about 220 to 250 for $n^3$ and $n=19$ for $2^nn$, which is the source of the constraint rules of thumb, shifted by roughly an order of magnitude for compiled languages. The detection rates match the exact value $(v/(2v+1))^n$: one random test of length 1 finds the bug with probability above 0.4, so about ten tests suffice for 99% confidence, while length-8 arrays need between 1,700 and 4,000 tests and length-16 arrays between 660,000 and 3.6 million, depending on the value range. A harness that draws long arrays would run thousands of tests, report success, and miss a bug that the empty case or a single negative number exposes at once.

## Implementation laboratory: a random-testing harness

The most effective way to check an algorithm, in practice and during preparation, is to compare it with a brute-force implementation on many small random inputs. Small inputs are enough because most bugs appear in small cases (edge conditions, duplicates, negative values), and when the outputs differ, the failing input is small enough to trace by hand. The harness below is used throughout Chapters 111–129. It generates random inputs, compares two implementations, and shrinks a failing input to a minimal one.

```python
import random

def compare(fast, slow, gen, trials=2000, seed=0):
    """Run fast and slow on random inputs from gen(rng); return None or a minimal failing input."""
    rng = random.Random(seed)
    for _ in range(trials):
        args = gen(rng)
        if fast(*args) != slow(*args):
            return shrink(fast, slow, args)
    return None

def shrink(fast, slow, args):
    """Greedily remove list elements while the disagreement persists (first argument must be a list)."""
    data, rest = list(args[0]), args[1:]
    changed = True
    while changed:
        changed = False
        for i in range(len(data)):
            candidate = data[:i] + data[i + 1:]
            if fast(candidate, *rest) != slow(candidate, *rest):
                data, changed = candidate, True
                break
    return (data, *rest)

def brute_count(nums, k):
    return sum(sum(nums[i:j]) == k for i in range(len(nums)) for j in range(i + 1, len(nums) + 1))

def gen(rng):
    return ([rng.randint(-3, 3) for _ in range(rng.randint(0, 8))], rng.randint(-3, 3))

assert compare(count_subarrays_with_sum, brute_count, gen) is None
print("prefix-sum counter agrees with brute force on 2000 random inputs")

# A deliberately buggy version: inserting the current prefix before checking counts empty subarrays when k == 0.
def buggy(nums, k):
    counts, running, total = {0: 1}, 0, 0
    for x in nums:
        running += x
        counts[running] = counts.get(running, 0) + 1
        total += counts.get(running - k, 0)
    return total

failure = compare(buggy, brute_count, gen)
print("minimal failing input for the buggy version:", failure)
assert failure is not None and len(failure[0]) <= 1
```

In the recorded run the correct implementation agrees with the brute force on all 2,000 random inputs, and the buggy version, which updates the map before querying it, is caught and shrunk to a one-element input with $k=0$: the current prefix sum is matched with itself, which corresponds to the empty subarray, so the buggy version counts one subarray more than exists (for the input `[0]` it reports two subarrays of sum zero instead of one). This is exactly the case discussed after the trace above. The shrinker matters: a failing input of eight elements is hard to trace; one of one element explains the bug immediately.

## Interview questions with model answers

**"How do you decide what complexity to aim for?"** From the input size: about $10^7$–$`10^8`$ simple operations per second in Python; $n\approx10^5$ requires $O(n\log n)$ or better; $n\le20$ allows exponential search. If the size is not given, ask.

**"Why state the brute force when you know the optimal solution?"** It shows understanding of the search space, provides a fallback, and identifies the repeated work whose removal leads to the optimal algorithm; it also gives a reference implementation for testing.

**"What is an invariant and why does it matter?"** A property that holds at a fixed point of every iteration and, combined with the termination condition, implies the result is correct. It determines loop bounds and update order, and it localizes bugs.

**"You realize halfway through coding that your approach is wrong. What do you do?"** Say so, explain why (a counterexample is ideal), state the corrected approach and its complexity, and decide with the interviewer whether to restart or adapt the existing code. Interviewers value the candidate catching their own mistake.

**"How do you test code without running it?"** Trace a small example in a table of variable values, then check edge cases (empty, single element, duplicates, extremes, negative values), and reason about loop boundaries (first and last iteration).

## Hard interview questions with worked answers

**Q1. "Your solution passes the examples but the interviewer says it fails a hidden test. You have no more information. How do you find the bug?"** Enumerate the edge-case classes systematically against the code: empty input; a single element; all elements equal; maximal values (overflow is not an issue in Python, but performance is); negative numbers and zero; answer at the boundaries; ties; duplicates; inputs where the loop body never executes or executes once. For each class, trace the code mentally. Also check the complexity against the maximal input size (a timeout looks like a failure), mutation of the input that a caller might not expect, and the exact output format (indices versus values, sorted or not, 0-based or 1-based). Ask the interviewer whether the failure is a wrong answer or a timeout, which halves the search.

**Q2. "Is it better to write a correct $O(n^2)$ solution or attempt the $O(n)$ solution with 20 minutes left?"** It depends on confidence and constraints. If the $O(n)$ idea is clear and the invariant is stated, write it, because the quadratic solution may not meet the requirement. If the idea is uncertain, write the quadratic solution quickly (five minutes for a simple one), then use the remaining time to explain and attempt the optimization; a working, tested solution plus a clear explanation of the improvement scores better than an unfinished optimal one. Say the plan aloud so the interviewer can redirect.

**Q3. "The interviewer gives a problem you have seen before. Should you say so?"** Yes, briefly. Interviewers usually notice recitation (no exploration, immediate optimal solution, inability to explain why), and honesty earns trust; many will switch problems or ask for variations. If they ask you to proceed, solve it with the full method rather than reciting, because the assessment is of the process.

## Exercises

**Exercise 105.1.** For each input size, state the largest polynomial or exponential complexity that is reasonable in Python with a one-second budget: $n=12$, $n=300$, $n=3{,}000$, $n=200{,}000$, $n=10^8$.

*Solution.* Compute the work before estimating the time. For $n=12$, enumerating all permutations produces $12!=479{,}001{,}600$ leaves, while a subset algorithm doing 12 operations per mask uses roughly $12\cdot2^{12}=49{,}152$ such operations. Visiting every permutation in a one-second Python budget is not realistic. For $n=300$, a cubic loop has 27 million iterations. For $n=3{,}000$, a quadratic loop has 9 million. Benchmark the actual inner operation before promising either will fit in a second. A built-in sort and a Python loop can have very different constants. For $n=200{,}000$, $n\log_2 n$ is about 3.5 million. At $n=10^8$, even reading the input can dominate. If every arbitrary input value can affect the result, worst-case work is at least linear. To answer a query in sublinear time, first establish a property such as sorted input, or put preprocessing outside the query's budget and account for its costs separately.

**Exercise 105.2.** Write the trace table for `count_subarrays_with_sum([2, -2, 2], 2)` and give the result.

*Solution.* Start: `running=0`, `counts={0:1}`, `total=0`. Element 2: `running=2`, look up 0 → 1, `total=1`, `counts={0:1, 2:1}`. Element −2: `running=0`, look up −2 → 0, `total=1`, `counts={0:2, 2:1}`. Element 2: `running=2`, look up 0 → 2, `total=3`, `counts={0:2, 2:2}`. Result 3: `[2]` at index 0, `[2]` at index 2, and `[2, -2, 2]`.

**Exercise 105.3.** Modify the harness's generator to test `count_subarrays_with_sum` on inputs containing only non-negative numbers and write a sliding-window version for that case. Compare the two.

*Solution.*

```python
def count_nonnegative(nums, k):
    # For non-negative values the window sum is monotone in each pointer, but zeros make several
    # left ends give the same sum; count windows with sum <= k minus windows with sum <= k - 1.
    def at_most(limit):
        if limit < 0:
            return 0
        left = window = total = 0
        for right, x in enumerate(nums):
            window += x
            while window > limit:
                window -= nums[left]; left += 1
            total += right - left + 1        # windows ending at right with sum <= limit
        return total
    return at_most(k) - at_most(k - 1)

def gen_nonneg(rng):
    return ([rng.randint(0, 3) for _ in range(rng.randint(0, 8))], rng.randint(0, 4))

assert compare(count_nonnegative, count_subarrays_with_sum, gen_nonneg) is None
```

The naive "shrink while the sum exceeds $k$ and count when it equals $k$" fails with zeros, because several left ends give the same sum; counting windows with sum at most $k$ minus those with sum at most $k-1$ handles it (for integer values). The harness confirms agreement.

**Exercise 105.4.** Give three clarifying questions for "merge overlapping intervals" that change the code, and explain the change.

*Solution.* Do intervals that touch at an endpoint (`[1, 2]` and `[2, 3]`) count as overlapping? This changes `<` to `<=` in the merge condition. Is the input sorted? If not, sort first, adding $O(n\log n)$. May the input be modified in place? This decides between sorting a copy and sorting in place, and between building a new list and overwriting.

**Exercise 105.5.** A colleague's function returns the length of the longest substring with at most two distinct characters, but fails on some inputs. Use a randomized differential test against a brute force to find a minimal failing input, then fix the bug.

*Solution.* The buggy version decrements the count of the character leaving the window but never deletes characters whose count reaches zero, so `len(cnt)` overstates the number of distinct characters and the window shrinks too far. Trying all strings over a three-letter alphabet in order of length finds a shortest counterexample: `"abcb"`, for which the buggy version returns 2 instead of 3. When `c` arrives, the window must drop `a`; the stale zero count for `a` then keeps `len(cnt)` at 3 and forces the window to drop `b` as well, losing the valid window `bcb`. The fix deletes zero counts. A second variant is worth knowing because it looks like a bug and is not: shrinking by a single position with `if` instead of `while` keeps the window's length constant while it is invalid, so the maximum length it reports is still correct (the "non-shrinking window"); the brute force confirms it on every string up to length 7.

```python
import random, itertools
from collections import Counter

def buggy(s):
    cnt, l, best = Counter(), 0, 0
    for r_, ch in enumerate(s):
        cnt[ch] += 1
        while len(cnt) > 2 and l < r_:
            cnt[s[l]] -= 1                          # bug: zero counts are never deleted
            l += 1
        best = max(best, r_ - l + 1)
    return best
def non_shrinking(s):                               # looks wrong, is correct
    cnt, l, best = Counter(), 0, 0
    for r_, ch in enumerate(s):
        cnt[ch] += 1
        if len(cnt) > 2:
            cnt[s[l]] -= 1
            if not cnt[s[l]]: del cnt[s[l]]
            l += 1
        best = max(best, r_ - l + 1)
    return best
def fixed(s):
    cnt, l, best = Counter(), 0, 0
    for r_, ch in enumerate(s):
        cnt[ch] += 1
        while len(cnt) > 2:
            cnt[s[l]] -= 1
            if not cnt[s[l]]: del cnt[s[l]]
            l += 1
        best = max(best, r_ - l + 1)
    return best
def brute(s):
    return max([j - i for i in range(len(s) + 1) for j in range(i, len(s) + 1) if len(set(s[i:j])) <= 2])

shortest = next(("".join(t) for n in range(1, 8) for t in itertools.product("abc", repeat=n) if buggy("".join(t)) != brute("".join(t))))
print("shortest failing input:", shortest, "buggy:", buggy(shortest), "correct:", brute(shortest))
rng = random.Random(1055)
for _ in range(2000):
    s = "".join(rng.choice("abc") for _ in range(rng.randint(0, 12)))
    assert fixed(s) == brute(s)
assert all(non_shrinking("".join(t)) == brute("".join(t)) for n in range(8) for t in itertools.product("abc", repeat=n))
```

**Exercise 105.6.** For each constraint set, choose a target complexity and a technique: (a) $n\le 10^5$, "count pairs with sum at most $k$"; (b) $n\le 20$, "split into two groups with sums as close as possible"; (c) $n\le 500$, "minimum cost to cut a stick at given positions"; (d) $n\le 10^9$, "the $n$-th Fibonacci number modulo $10^9+7$".

*Solution.* (a) $O(n\log n)$: sort and two pointers (for each left index, the largest right index with sum at most $k$ moves only left). (b) $O(2^n)$ or $O(2^{n/2}n)$: enumerate subset sums, or meet in the middle for $n$ up to 40. (c) $O(n^3)$: interval DP over cut positions. (d) $O(\log n)$: matrix exponentiation of $`\begin{pmatrix}1&1\cr 1&0\end{pmatrix}`$ or fast doubling.

```python
def pairs_at_most(a, k):
    a = sorted(a); i, j, total = 0, len(a) - 1, 0
    while i < j:
        if a[i] + a[j] <= k: total += j - i; i += 1
        else: j -= 1
    return total
def fib_mod(n, M=10**9 + 7):
    def go(n):                                      # fast doubling: returns (F(n), F(n+1))
        if n == 0: return 0, 1
        a, b = go(n >> 1); c = a * (2 * b - a) % M; d = (a * a + b * b) % M
        return (d, (c + d) % M) if n & 1 else (c, d)
    return go(n)[0]
for _ in range(300):
    a = [rng.randint(-10, 10) for _ in range(rng.randint(0, 12))]; k = rng.randint(-10, 10)
    assert pairs_at_most(a, k) == sum(1 for x, y in itertools.combinations(a, 2) if x + y <= k)
f = [0, 1]
for _ in range(200): f.append(f[-1] + f[-2])
assert all(fib_mod(n) == f[n] % (10**9 + 7) for n in range(200))
```

**Exercise 105.7.** List the edge cases you would test for "merge two sorted lists of intervals into one sorted, non-overlapping list", and say which of them catch real bugs.

*Solution.* Empty inputs (either or both); a single interval; intervals that touch (`[1,2]` and `[2,3]`: merge or not, by the stated convention); nested intervals (`[1,10]` and `[2,3]`); identical intervals; an interval that bridges several others; unsorted input if the contract allows it; negative and very large coordinates. The bugs usually caught are: forgetting the final interval after the loop, using `max` incorrectly when merging nested intervals (taking the second end instead of the larger), and the touching convention. Writing these as a table before coding is the habit Chapter 105 recommends.

```python
def merge_lists(a, b):
    out = []
    for s, e in sorted(a + b):
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out
cases = {"empty": ([], []), "touch": ([[1, 2]], [[2, 3]]), "nested": ([[1, 10]], [[2, 3]]),
         "bridge": ([[1, 3], [6, 8]], [[2, 7]]), "identical": ([[4, 5]], [[4, 5]])}
expect = {"empty": [], "touch": [[1, 3]], "nested": [[1, 10]], "bridge": [[1, 8]], "identical": [[4, 5]]}
assert all(merge_lists(*cases[k]) == expect[k] for k in cases)
```

**Exercise 105.8.** Estimate whether an $O(n^2)$ Python solution with $n=2\times10^4$ and a tight inner loop of three operations fits in two seconds, and how you would check the estimate during an interview.

*Solution.* Estimate first: $n^2/2=2\times10^8$ inner iterations, each several bytecode operations; at a few times $10^7$ simple operations per second in CPython, that is several seconds at least, so the solution does not fit. Then measure, because the constant matters: time the loop for $n=1000$ and scale by $(20000/1000)^2=400$. In the recorded run, $n=1000$ took 0.013 s, giving an estimate of 5.3 s for $n=20{,}000$, more than twice the limit. Ways out: a better algorithm, moving the inner loop into C (vectorized NumPy, `bisect`, set operations), or C++, where the same loop runs in a fraction of a second.

```python
import time
def inner(n):
    s = 0
    for i in range(n):
        for j in range(i):
            s += i ^ j
    return s
t0 = time.perf_counter(); inner(1000); dt = time.perf_counter() - t0
print(f"n=1000 took {dt:.3f} s; scaled estimate for n=20000: {dt * 400:.1f} s")
```

**Exercise 105.9.** Write a stress-testing harness that compares a fast and a slow function on random inputs and, on a mismatch, reports a shrunk (smaller) failing input.

*Solution.* Generate inputs from small to large; on failure, try removing each element (or each character) and keep a removal if the failure persists, repeating until no single removal preserves it. This greedy "delta debugging" usually yields a counterexample of a few elements, which is far easier to reason about than the random one.

```python
def stress(fast, slow, gen, trials=2000, seed=0):
    rnd = random.Random(seed)
    for _ in range(trials):
        x = gen(rnd)
        if fast(x) != slow(x):
            changed = True
            while changed:
                changed = False
                for i in range(len(x)):
                    y = x[:i] + x[i + 1:]
                    if fast(y) != slow(y): x, changed = y, True; break
            return x
    return None
bad_max = lambda a: max(a[:-1]) if len(a) > 1 else (a[0] if a else None)    # ignores the last element
good_max = lambda a: max(a) if a else None
cex = stress(bad_max, good_max, lambda rnd: [rnd.randint(0, 9) for _ in range(rnd.randint(0, 8))])
assert cex is not None and len(cex) == 2 and cex[1] > cex[0]
```

## Reference problem bank: how to approach a coding problem

The following worked problems retain the earlier ML reference's algorithm examples in their DSA subject chapter. Use them as additional implementation and proof practice after the main treatment. Their complete executable block uses its own seeded checks.

**Clarify, then choose by constraints.** Restate the problem, ask about input sizes, value ranges (negative numbers? duplicates?), and what to return when there is no answer, and work a small example by hand. Constraints suggest the target complexity: $n\le20$ allows $O(2^n)$; $n\le500$ allows $O(n^3)$; $n\le5000$ allows $O(n^2)$; $n\le10^6$ needs $O(n\log n)$ or $O(n)$. State a brute-force solution and its cost first, then improve it: the brute force is a correctness reference and often reveals the redundant work the efficient algorithm removes.

**Name the invariant.** Each efficient pattern maintains a property that makes discarding work safe: a hash map holds every prefix seen so far; a window is always valid or is the largest valid window found; a binary search keeps the answer inside $[lo,hi)$; a monotonic stack keeps elements whose next greater element has not appeared. Stating the invariant out loud makes the code short and the correctness argument immediate.

**Test before declaring completion.** Run the empty input, one element, all-equal values, negative values, the answer at either end, and a case with no answer. Compare with the brute force on random small inputs, as the code in this chapter does. Derive complexity from the loop structure rather than guessing, counting how many times each element can enter and leave a data structure.

## Fundamentals and follow-up

### Contract-first coding

**Fundamentals.** A function takes a list and returns its maximum. What input case must the contract address before implementation?

**Follow-up.** A prompt asks for the first duplicate. Give two plausible specifications and a test that distinguishes them.

### Worked solutions

**Fundamentals.** The empty list has no largest element. The contract should specify whether to reject it, return a documented sentinel, or guarantee a nonempty input.

**Follow-up.** One specification returns the earliest item whose second occurrence is encountered while scanning. Another returns the duplicate with the earliest first occurrence. For `[2,1,1,2]`, the first returns 1 and the second returns 2. State the interpretation before choosing the algorithm.

## Further reading

Gayle Laakmann McDowell, Mike Mroczka, Aline Lerner and Nil Mamano, *Beyond Cracking the Coding Interview* (2025). George Pólya, *How to Solve It* (1945), the origin of the understand–plan–execute–review method. Steven Skiena, *The Algorithm Design Manual* (3rd edition, 2020), especially its "war stories". Jon Bentley, *Programming Pearls* (2nd edition, 1999), on problem definition and back-of-the-envelope reasoning. John Hughes and Koen Claessen, "QuickCheck: a lightweight tool for random testing of Haskell programs" (ICFP 2000), the origin of property-based testing and shrinking, available in Python as the Hypothesis library.

**Primary course material (Appendix G).** [G04: Competitive Programmer's Handbook](source:G04).
