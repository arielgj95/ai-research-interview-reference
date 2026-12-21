# Advanced string algorithms and computational geometry

A search service may need to find several words in one piece of text. A geometry routine may need to decide whether two touching segments intersect. Both problems reward a precise definition of what counts as a match, especially when several answers share a boundary.

We will start from small cases and keep track of the evidence each algorithm reuses. For text, that can be a prefix already matched. For geometry, it can be an ordering or a sign that lets us rule out an entire group of points.

## Manacher's algorithm

Expansion around each of the $2n-1$ centres finds the longest palindromic substring in $O(n^2)$ (Chapter 122). Manacher's algorithm computes the palindromic radius of every centre in $O(n)$ by reusing information from palindromes already found, in the same way the Z-function reuses the rightmost matched interval.

Work on the transformed string $`T=\#s_0\#s_1\#\dots\#s_{n-1}\#`$, so that every palindrome of $s$, odd or even, corresponds to an odd palindrome of $T$ centred on a character or on a `#`. Let $d[i]$ be the radius of the longest palindrome centred at $i$ in $T$ (the number of characters on each side). Maintain the palindrome $[l,r]$ found so far with the rightmost right end. For a new centre $i\le r$, its mirror $j=l+r-i$ has a known radius $d[j]$; since the window $[l,r]$ is a palindrome, the neighbourhood of $i$ inside the window mirrors that of $j$, so $d[i]\ge\min(d[j],\ r-i)$. Start from that value and extend by direct comparison; if the palindrome at $i$ reaches past $r$, it becomes the new rightmost window. *Linearity.* Every successful comparison during extension moves $r$ to the right (comparisons inside the window are skipped thanks to the mirror bound), so the total number of successful comparisons is at most $|T|$, and each centre has at most one failing comparison. The longest palindrome of $s$ has length $\max_i d[i]$, and the number of palindromic substrings of $s$ is $\sum_i\lceil d[i]/2\rceil$ over the positions of $T$ (each centre contributes one palindrome per radius step that ends on a real character).

## Many patterns: the Aho–Corasick automaton

To find all occurrences of $k$ patterns of total length $m$ in a text of length $n$, running KMP once per pattern costs $O(k\cdot n+m)$. The **Aho–Corasick** automaton does it in one pass, $O(n+m+\text{occ})$ where occ is the number of occurrences reported.

Build a trie of the patterns. For each trie node $v$ (a string), define its **failure link** as the node for the longest proper suffix of $v$'s string that is also a trie node, exactly as the prefix function defines the longest border, but across all patterns at once. Failure links are computed by BFS: the failure link of a child $v\cdot c$ is found by following failure links from $v$ until a node with a child $c$ is found (or the root). Each node also gets an **output link**, the nearest node along its failure chain that ends a pattern, so that all patterns ending at a text position are reported by following output links. Matching walks the automaton character by character: on a missing transition, follow failure links. Precomputing the full transition function $\delta(v,c)$ for every node and character turns the walk into one table lookup per character; it costs $O(m|\Sigma|)$ memory.

**Counting with the automaton.** The automaton's states are exactly the information needed to know which patterns can still complete. "Count the strings of length $L$ over $\Sigma$ that contain none of the forbidden patterns" is a DP over (length, automaton state), excluding states whose output chain contains a pattern end: $O(L\cdot m\cdot|\Sigma|)$, and with matrix exponentiation over the state graph $O(m^3\log L)$. With a single pattern, the automaton is the KMP automaton of Chapter 120's string DPs. This is the standard approach to "number of passwords avoiding banned words" and DNA problems with forbidden motifs.

### Report every pattern that ends at the same character

Search the text ushers for the patterns he, she and hers. Number character positions from zero. When you reach the e at position 3, the text ending there contains she starting at 1. Its final two characters are also he starting at 2. A search that reports only the longest pattern at each position misses the shorter occurrence.

The Aho–Corasick automaton builds a prefix tree of the patterns. Its state records the longest suffix of the text scanned so far that is also a prefix in the tree. A failure link from a state leads to the longest shorter suffix that is a tree prefix. The state for she has a failure link to he. Both nodes mark complete words, so reaching she reports both pattern IDs. For a pattern of length $L$ ending at position $i$, its start is $i-L+1$. The search also reports hers at position 2 when it reaches the final s.

The same fallback rule helps continue the search. If there is no r extension from she, follow its link to he and take he → her. Continue matching without starting the entire text scan over. Keep the output list for each state separate from its outgoing transitions, since reaching one state can finish several patterns.

## Suffix arrays

The **suffix array** of $s$ (length $n$) is the permutation $\text{sa}$ of $0..n-1$ that lists the starting positions of the suffixes in lexicographic order. For `banana`, the suffixes in order are `a` (5), `ana` (3), `anana` (1), `banana` (0), `na` (4), `nana` (2), so $\text{sa}=[5,3,1,0,4,2]$. Sorting the suffixes directly costs $O(n^2\log n)$ in the worst case because comparisons are long.

**Prefix doubling** sorts in $O(n\log n)$ (or $O(n\log^2n)$ with a comparison sort). After round $k$, each position $i$ has a rank $r_k(i)$ equal to the rank of its first $2^k$ characters among all such substrings. The first $2^{k+1}$ characters of suffix $i$ are its first $2^k$ characters followed by the first $2^k$ of suffix $i+2^k$, so the pair $(r_k(i),r_k(i+2^k))$ (with $-1$ past the end) determines the order of the length-$`2^{k+1}`$ prefixes. Sorting the pairs (by radix sort in $O(n)$, or by `sort` in $`O(n\log n)`$) gives $r_{k+1}$. After $\lceil\log_2n\rceil$ rounds the ranks are distinct and the order is the suffix array. Linear-time constructions (DC3, SA-IS) exist and are used in bioinformatics tools; for interviews, prefix doubling is the expected algorithm.

**The LCP array.** $\text{lcp}[i]$ is the length of the longest common prefix of the suffixes $\text{sa}[i-1]$ and $\text{sa}[i]$, adjacent in sorted order. **Kasai's algorithm** computes it in $O(n)$ by processing suffixes in text order: if the suffix at position $i$ has LCP $h$ with its predecessor in sorted order, then the suffix at $i+1$ has LCP at least $h-1$ with its own predecessor (remove the first character from both suffixes; their order is preserved and they still share $h-1$ characters, and the true predecessor of suffix $i+1$ is at least as close). So $h$ decreases by at most one per step and increases at most $n$ times in total.

**Applications.** The LCP of any two suffixes is the minimum of the LCP array between their positions in the suffix array (a range-minimum query, Chapter 124), because sorted order groups common prefixes. From this, several problems become linear or near-linear. The **number of distinct substrings** is $\sum_i(n-\text{sa}[i]-\text{lcp}[i])$: each suffix contributes its prefixes except those shared with the previous suffix in sorted order. The **longest repeated substring** is $\max_i\text{lcp}[i]$. The **longest common substring** of two strings $a$ and $b$ is found by building the suffix array of `a + sep + b` (with a separator `sep` smaller than all characters that occurs nowhere else) and taking the maximum $\text{lcp}[i]$ over adjacent suffixes that start in different strings. The **$k$-th lexicographically smallest distinct substring** walks the suffix array, counting new prefixes per suffix. **Pattern search** is binary search over the suffix array, $O(m\log n)$ per pattern. These are deterministic alternatives to the hashing-based binary searches of Chapter 122.

## Suffix automata

The **suffix automaton** of $s$ is the smallest deterministic automaton that accepts exactly the suffixes of $s$; every substring of $s$ corresponds to a path from the initial state. It has at most $2n-1$ states and $3n-4$ transitions and is built online, one character at a time, in $O(n)$ amortized time (for a constant alphabet). Each state represents a set of substrings that end at exactly the same set of positions (their **endpos** set); these sets form a tree under inclusion, whose parent pointers are the **suffix links**. Construction maintains the state of the whole current string, adds a new state for each character, follows suffix links to add transitions, and **clones** a state when a transition would otherwise merge substrings with different endpos sets. The code is about 30 lines and error-prone, which is why most interviews accept the suffix-array solutions instead; the facts worth knowing are what a state represents, the linear size, and the applications: the number of distinct substrings (the number of paths, or $`\sum_v(\text{len}(v)-\text{len}(\text{link}(v)))`$), the longest common substring of two strings (walk the second string through the automaton of the first, tracking the current match length and shortening it via suffix links on a mismatch), and occurrence counts of every substring (propagated along suffix links).

## Minimal rotation and Lyndon words

The lexicographically smallest rotation of a string (used to canonicalize necklaces, cyclic sequences, or "distinct islands up to rotation") can be found in $O(n)$. The simplest reliable method compares candidate start positions $i$ and $j$ in $ss$ (the string concatenated with itself): find the first $k$ where $ss[i+k]\ne ss[j+k]$; if $ss[i+k]>ss[j+k]$, no start in $i..i+k$ can be minimal (each is dominated by the corresponding start after $j$), so advance $i$ by $k+1$; symmetrically for $j$; keep $i\ne j$. Each comparison advances $i+j+k$ in total by $O(1)$ amortized, giving $O(n)$. **Duval's algorithm** computes the **Lyndon factorization** (a unique decomposition into non-increasing Lyndon words, strings strictly smaller than all their proper rotations) in $O(n)$ and also yields the minimal rotation; it is the background of the Burrows–Wheeler transform used in compression and DNA indexing.

## Geometry: vectors and the cross product

Points are pairs $(x,y)$; the vector from $p$ to $q$ is $q-p$. Two products carry almost all of computational geometry. The **dot product** $u\cdot v=u_xv_x+u_yv_y=\Vert u\Vert\Vert v\Vert\cos\theta$ measures alignment: positive for an acute angle, zero for perpendicular vectors. The **cross product** (its $z$-component in the plane) $u\times v=u_xv_y-u_yv_x=\Vert u\Vert\Vert v\Vert\sin\theta$ is the signed area of the parallelogram spanned by $u$ and $v$, positive when $v$ is counter-clockwise from $u$.

**Orientation.** For three points $a,b,c$, $\text{orient}(a,b,c)=(b-a)\times(c-a)$ is positive if $a\to b\to c$ turns left (counter-clockwise), negative if it turns right, and zero if the points are collinear. Every predicate below (does a segment cross another, is a point inside a polygon, is a hull vertex convex) is built from this one test. With integer coordinates, orientation is an exact integer, so the predicates are exact; this is the main reason to keep coordinates as integers whenever the input allows.

**Distance from a point to a line** through $a$ and $b$ is $|(b-a)\times(p-a)|/\Vert b-a\Vert$ (parallelogram area divided by base). The **projection** of $p$ onto the line is $a+\frac{(p-a)\cdot(b-a)}{\Vert b-a\Vert^2}(b-a)$; for the distance to a *segment*, clamp the projection parameter to $[0,1]$.

## Segments and polygons

**Segment intersection.** Segments $ab$ and $cd$ intersect if and only if either they **properly cross** ($\text{orient}(a,b,c)$ and $\text{orient}(a,b,d)$ have strictly opposite signs, and so do $\text{orient}(c,d,a)$ and $`\text{orient}(c,d,b)`$), or some endpoint lies on the other segment (an orientation is zero and the point is within the other segment's bounding box). Forgetting the collinear cases is the standard bug; the laboratory tests them exhaustively on a small grid against a brute-force check with exact rational arithmetic.

**Polygon area: the shoelace formula.** For a simple polygon with vertices $p_0,\dots,p_{n-1}$ in order,

```math
A=\frac12\sum_{i=0}^{n-1}p_i\times p_{i+1}\qquad(p_n=p_0),
```

positive for counter-clockwise order. *Why.* Each term is twice the signed area of the triangle $(0,p_i,p_{i+1})$; triangles from the origin over edges that face away from it cancel the parts outside the polygon. With integer coordinates, twice the area is an integer. **Pick's theorem** relates area to lattice points for polygons with integer vertices: $A=I+B/2-1$, where $I$ is the number of interior lattice points and $B$ the number on the boundary; $B$ is the sum over edges of $\gcd(|\Delta x|,|\Delta y|)$. So the number of interior points is $I=A-B/2+1$, computable exactly.

**Point in polygon.** The **ray-casting** test counts how many edges a horizontal ray from the point to $+\infty$ crosses; an odd count means inside. Edges are taken half-open in $y$ (include the lower endpoint, exclude the upper) so that a ray through a vertex is counted once; points on the boundary are detected separately with an orientation-zero and bounding-box test. The **winding number** (sum of signed crossings) generalizes to self-intersecting polygons. For a **convex** polygon, a point is inside if it is on the left of every edge (counter-clockwise order), and binary search over the fan of triangles from one vertex gives $O(\log n)$ per query.

## Convex hulls

The **convex hull** of a point set is the smallest convex polygon containing it. **Andrew's monotone chain** sorts points by $(x,y)$ and builds the lower hull by scanning left to right, maintaining a stack: before pushing a point, pop while the last two stack points and the new point do not make a strict left turn. The upper hull is built the same way from right to left, and the two are joined. *Correctness.* After processing the points up to $p$, the stack is the lower hull of those points: a point popped makes a non-left turn with its neighbours, so it lies above or on the segment joining them and cannot be a lower-hull vertex of any superset. Sorting costs $O(n\log n)$ and the scan $O(n)$, since each point is pushed and popped at most once. Whether collinear points on hull edges are kept is controlled by using "pop while $\le 0$" (drop them) or "$`<0`$" (keep them), a detail that problems such as "erect the fence" specify.

**Lower bound.** Sorting reduces to computing the convex hull: map numbers $x_i$ to points $(x_i,x_i^2)$ on a parabola, all of which are hull vertices, and the hull lists them in sorted order. So hull algorithms that are comparison-based need $\Omega(n\log n)$ time (Chapter 108). Output-sensitive algorithms (Chan's) run in $O(n\log h)$ for $h$ hull vertices.

**Rotating calipers.** Many questions about a point set depend only on its hull. The **diameter** (the farthest pair of points) is attained by two hull vertices that are **antipodal** (admit parallel supporting lines). Walking two pointers around the hull, advancing the second while the area of the triangle formed with the current edge increases, visits all antipodal pairs in $O(h)$, so the diameter costs $O(n\log n)$ including the hull. The same technique computes the minimum width and the minimum-area enclosing rectangle.

## Closest pair of points

Given $n$ points, find the pair with the smallest distance. Brute force is $O(n^2)$. **Divide and conquer** sorts by $x$, splits at the median into halves $L$ and $R$, recursively finds the smallest distances $\delta_L$ and $\delta_R$, and lets $\delta=\min(\delta_L,\delta_R)$. A closer pair would have to straddle the dividing line, with both points within $\delta$ of it. Within this strip, sorted by $y$, each point needs to be compared only with the next few points: in a $\delta\times2\delta$ rectangle above a point there can be at most 8 points pairwise at distance at least $\delta$ (each $\delta/2\times\delta/2$ square holds at most one from each side), so a constant number of comparisons per point suffices. Maintaining the $y$-order by merging during the recursion gives $T(n)=2T(n/2)+O(n)$, so $O(n\log n)$. A simpler expected-linear method uses a grid with cell size equal to the current best distance and randomized insertion order (Rabin's algorithm); a sweep line with a balanced tree of points ordered by $y$ is another $O(n\log n)$ approach.

## Sweep lines

A **sweep line** moves across the plane and processes events (segment endpoints, rectangle edges, circle tops) in order, maintaining the set of objects that intersect the line in a structure ordered along it. Chapter 113 used one-dimensional sweeps for interval overlap and Chapter 115 combined a sweep with a heap for the skyline. Two-dimensional instances follow the same pattern. **Area of a union of rectangles**: sweep a vertical line over $x$-coordinates; maintain the covered length of the line with a segment tree over compressed $y$-coordinates that stores, per node, a cover count and the covered length (Chapter 124); between consecutive events, add covered length times the $x$-gap. $O(n\log n)$. **Detecting whether any two of $n$ segments intersect** (the Shamos–Hoey algorithm) keeps the segments crossing the sweep line in a balanced tree ordered by their $y$ at the current $x$; only neighbours in that order can intersect first, so each insertion or deletion checks $O(1)$ new neighbour pairs. Reporting all $k$ intersections (Bentley–Ottmann) costs $O((n+k)\log n)$.

### Practice with a hull made of points on a line

The distinct input points are $(0,0)$, $(1,1)$ and $(2,2)$, with $(1,1)$ appearing twice in the raw input. The hull as a convex set is the segment from $(0,0)$ to $(2,2)$. If the task asks only for extreme vertices, return the two endpoints. If it asks for every distinct boundary input point, include $(1,1)$ once. All orientation tests on these points evaluate to zero. A monotone-chain variant that retains collinear points needs to avoid reporting the same interior point in both scans of this degenerate hull. Also test a single unique point and the empty set under the stated return convention.

## Exactness and degenerate cases

Floating-point arithmetic rounds, so a computed orientation of three nearly collinear points can have the wrong sign, and algorithms that assume consistent predicates (hulls, intersection tests) can then produce non-convex hulls or miss intersections. The remedies, in order of preference: keep integer coordinates and compute predicates exactly (Python integers never overflow; in C++ use 64-bit integers or 128-bit when products of products appear); represent slopes as reduced integer pairs $(\Delta y/g,\Delta x/g)$ with a sign convention rather than as floats; use `fractions.Fraction` for intersection points; and only when inputs are genuinely real numbers, compare with a tolerance $\varepsilon$ chosen relative to the coordinate scale, while recognizing that tolerance-based predicates are not transitive. The classic interview example is **maximum points on a line**: for each anchor point, count other points by normalized direction (divide $(\Delta x,\Delta y)$ by their gcd and fix the sign so that $(1,2)$ and $(-1,-2)$ coincide), plus duplicates of the anchor; floating-point slopes fail on inputs such as $(0,0)$, $(94911151,94911150)$, $(94911152,94911151)$, where the slopes differ by less than double precision resolves.

Degenerate inputs (duplicate points, collinear points, zero-length segments, vertical lines) must be decided explicitly. An interviewer will often ask "what if all points are collinear?" about a hull, or "what if the ray passes through a vertex?" about point-in-polygon; having a stated convention and a test for it is the expected answer.

## Theory of string indexes and geometric algorithms

The algorithms above are stated with their bounds; this section proves the bounds an interviewer asks about. For strings: why Manacher's and Kasai's algorithms are linear, why a suffix automaton has linear size, and the theorem behind Lyndon factorisation and minimal rotation. For geometry: why the closest-pair strip needs only a constant number of comparisons, a randomised algorithm that removes the logarithm, and the invariants of the segment-intersection sweep.

### Linear bounds for Manacher and Kasai

**Manacher.** On the transformed string $t$ of length $2n+1$, the algorithm keeps the palindrome reaching furthest right, centred at $c$ and ending at $r$. For a new centre $i< r$, the mirror centre $2c-i$ gives the lower bound $\min(d[2c-i],r-i)$ for $d[i]$, because the palindrome around the mirror, as far as it lies inside the big palindrome, is reflected around $i$. Explicit comparisons start beyond that bound. Every successful comparison extends a palindrome past $r$ and so increases $r$, which never decreases and is at most $2n+1$; every centre makes at most one failing comparison. So the total is at most $2(2n+1)$ comparisons, linear in $n$.

**Kasai.** Process the suffixes in text order, and let $h$ be the LCP of suffix $i$ with its predecessor in sorted order. *Lemma:* the LCP of suffix $i+1$ with its predecessor is at least $h-1$. If suffix $j$ precedes suffix $i$ in sorted order and they share $h\ge1$ characters, then suffix $j+1$ precedes suffix $i+1$ and shares $h-1$ characters with it; the predecessor of suffix $i+1$ in sorted order lies between them, and by the sortedness of the array it shares at least those $h-1$ characters. So $h$ decreases by at most one per step and never exceeds $n$, and the total number of increments, each one character comparison, is at most $2n$.

```python
import itertools, math, random

def t126_manacher(s, counter):
    t = '#' + '#'.join(s) + '#'
    n, d, center, right = len(t), [0] * len(t), 0, 0      # palindrome t[i-d..i+d]; right = center + d[center]
    for i in range(n):
        k = min(d[2 * center - i], right - i) if i < right else 0
        while True:
            if i - k - 1 < 0 or i + k + 1 >= n:
                break
            counter[0] += 1
            if t[i - k - 1] != t[i + k + 1]:
                break
            k += 1
        d[i] = k
        if i + k > right:
            center, right = i, i + k
    return max(d)

def t126_suffix_array(s):
    return sorted(range(len(s)), key=lambda i: s[i:])

def t126_kasai(s, sa, counter):
    rank, lcp, h = [0] * len(s), [0] * len(s), 0
    for i, p in enumerate(sa):
        rank[p] = i
    for i in range(len(s)):
        if rank[i] > 0:
            j = sa[rank[i] - 1]
            while i + h < len(s) and j + h < len(s) and s[i + h] == s[j + h]:
                counter[0] += 1
                h += 1
            lcp[rank[i]] = h
            if h:
                h -= 1                              # the next suffix keeps at least h - 1
        else:
            h = 0
    return lcp

t126_rng = random.Random(126)
for t126_name, t126_s in (('a^n', 'a' * 20000), ('random over ab', ''.join(t126_rng.choice('ab') for _ in range(20000))),
                          ('periodic abc', 'abc' * 6667)):
    c1, c2 = [0], [0]
    longest = t126_manacher(t126_s, c1)
    sa = t126_suffix_array(t126_s)
    lcp = t126_kasai(t126_s, sa, c2)
    print(f'{t126_name:15s} n={len(t126_s)}: Manacher {c1[0] / len(t126_s):.2f} n comparisons (longest palindrome {longest}); '
          f'Kasai {c2[0] / len(t126_s):.2f} n character matches')
for _ in range(200):
    s = ''.join(t126_rng.choice('ab') for _ in range(t126_rng.randint(1, 30)))
    sa = t126_suffix_array(s)
    lcp = t126_kasai(s, sa, [0])
    for k in range(1, len(s)):
        a, b = s[sa[k - 1]:], s[sa[k]:]
        m = 0
        while m < min(len(a), len(b)) and a[m] == b[m]:
            m += 1
        assert lcp[k] == m
    assert t126_manacher(s, [0]) == max(j - i for i in range(len(s)) for j in range(i + 1, len(s) + 1) if s[i:j] == s[i:j][::-1])
print('Kasai and Manacher agree with brute force on 200 random strings')
```

On strings of 20,000 characters, Manacher's algorithm made 2.00, 4.00 and 3.00 comparisons per input character on $a^n$, random binary text and a periodic text, within the bound of about 4, and Kasai's algorithm made exactly one successful comparison per character on all three, within the bound of 2; both agree with brute force on 200 random strings.

### The size of a suffix automaton

The suffix automaton of $s$ (length $n\ge3$) has at most $2n-1$ states and $3n-4$ transitions (Blumer et al., 1985). *States (sketch).* Each state corresponds to an **endpos class**: the substrings that end at exactly the same set of positions. Two endpos sets are nested or disjoint (if two substrings share an end position, the shorter is a suffix of the longer, so every end of the longer is an end of the shorter), so the classes form a **laminar** family, organised as a tree by the suffix links. A laminar family of distinct non-empty subsets of a set of $m$ elements has at most $2m-1$ members (each member with two or more elements splits into strictly smaller members), which already gives a linear bound; a sharper count over the $n$ positions gives exactly $2n-1$, attained by $ab^{n-1}$. *Transitions (sketch).* A spanning tree of the transition graph rooted at the initial state has one edge fewer than there are states. Each remaining transition $(p,c)$ can be charged to a distinct suffix of $s$: follow the tree path to $p$, take $c$, and continue along any path to a final state; distinct non-tree transitions give distinct suffixes, so there are at most $n$ of them. Combining the counts carefully gives $3n-4$, attained by $ab^{n-2}c$. The online construction adds one state per character and at most one clone, and its total work is amortised $O(n)$ for a fixed alphabet. The number of distinct substrings is the number of paths from the initial state, computable by DP on the automaton, which is a DAG.

**Lyndon words.** A **Lyndon word** is a non-empty string strictly smaller than all its proper rotations (`aab`, `ab`, `b`). *Theorem (Chen, Fox and Lyndon, 1958):* every string factors uniquely as $w_1w_2\cdots w_k$ with each $w_i$ a Lyndon word and $w_1\ge w_2\ge\dots\ge w_k$. **Duval's algorithm** (1983) computes the factorisation in $O(n)$ time and $O(1)$ extra space by maintaining a prefix of the form $u^jv$ with $u$ Lyndon and $v$ a proper prefix of $u$, and extending it character by character: a larger character merges everything into one Lyndon word, an equal character continues the repetition, and a smaller character emits the copies of $u$ as factors. Every character is compared a bounded number of times, at most $4n$ comparisons in total. The **minimal rotation** of $s$ is the start of the last Lyndon factor of $ss$ that begins in the first half, which turns canonical forms for necklaces and cyclic strings into a linear-time computation.

```python
def t126_suffix_automaton(s):
    link, length, trans = [-1], [0], [{}]
    last = 0
    for ch in s:
        cur = len(length); length.append(length[last] + 1); link.append(-1); trans.append({})
        p = last
        while p != -1 and ch not in trans[p]:
            trans[p][ch] = cur; p = link[p]
        if p == -1:
            link[cur] = 0
        else:
            q = trans[p][ch]
            if length[p] + 1 == length[q]:
                link[cur] = q
            else:
                clone = len(length); length.append(length[p] + 1); link.append(link[q]); trans.append(dict(trans[q]))
                while p != -1 and trans[p].get(ch) == q:
                    trans[p][ch] = clone; p = link[p]
                link[q] = link[cur] = clone
        last = cur
    return len(length), sum(len(t) for t in trans), trans

def t126_count_distinct(trans):
    order, count = [], {}
    def paths(v):                                   # number of non-empty paths from v = distinct substrings
        if v not in count:
            count[v] = sum(1 + paths(w) for w in trans[v].values())
        return count[v]
    return paths(0)

for _ in range(200):
    s = ''.join(t126_rng.choice('abc') for _ in range(t126_rng.randint(3, 25)))
    states, edges, trans = t126_suffix_automaton(s)
    assert states <= 2 * len(s) - 1 and edges <= 3 * len(s) - 4
    assert t126_count_distinct(trans) == len({s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1)})
t126_n = 50
for t126_name, t126_s in (('a b^(n-1)', 'a' + 'b' * (t126_n - 1)), ('a b^(n-2) c', 'a' + 'b' * (t126_n - 2) + 'c')):
    states, edges, _ = t126_suffix_automaton(t126_s)
    print(f'{t126_name:12s} n={t126_n}: {states} states (2n - 1 = {2 * t126_n - 1}), {edges} transitions (3n - 4 = {3 * t126_n - 4})')

def t126_duval(s):
    factors, i, n = [], 0, len(s)
    while i < n:
        j, k = i + 1, i
        while j < n and s[k] <= s[j]:
            k = i if s[k] < s[j] else k + 1
            j += 1
        while i <= k:
            factors.append(s[i:i + j - k]); i += j - k
    return factors

def t126_is_lyndon(w):
    return all(w < w[i:] + w[:i] for i in range(1, len(w)))

for _ in range(500):
    s = ''.join(t126_rng.choice('ab') for _ in range(t126_rng.randint(1, 16)))
    f = t126_duval(s)
    assert ''.join(f) == s and all(map(t126_is_lyndon, f)) and all(a >= b for a, b in zip(f, f[1:]))
print('Duval: the factors concatenate to the string, are Lyndon words and are non-increasing (500 strings)')
```

The suffix automata of 200 random strings respect both size bounds and count their distinct substrings correctly. The extremal strings attain the bounds: $ab^{49}$ gives 99 states, exactly $2n-1$, and $ab^{48}c$ gives 146 transitions, exactly $3n-4$. Duval's factors concatenate to the input, are Lyndon words, and are non-increasing on 500 random strings.

### Closest pair: the packing lemma and a randomised linear algorithm

In the divide-and-conquer algorithm, after recursing with distance $\delta$, the strip of width $2\delta$ around the dividing line is sorted by $y$, and each point is compared only with the following points whose $y$ is less than $\delta$ above it. *Packing lemma:* there are at most 7 such points. They lie in a $2\delta\times\delta$ rectangle, which splits into eight $\frac\delta2\times\frac\delta2$ squares, four on each side of the line. Two points in the same square are at distance at most $\delta/\sqrt2< \delta$, but points on the same side are at least $\delta$ apart, so each square holds at most one point, and apart from the point itself at most 7 remain. The merge step is therefore linear, and with a presorted $y$ order the recurrence $T(n)=2T(n/2)+O(n)$ gives $O(n\log n)$, which is optimal in the algebraic decision-tree model (element distinctness reduces to it).

**Randomised incremental algorithm.** With the floor function, which the decision-tree model excludes, the closest pair can be found in expected $O(n)$ time (Rabin, 1976; Khuller and Matias, 1995). Insert the points in random order into a hash grid of cells of side $\delta$, the current closest distance. A new point need only be compared with the points in its own and the eight neighbouring cells, which hold $O(1)$ points by the same packing argument. If it creates a closer pair, $\delta$ shrinks and the grid is rebuilt from the $i$ points inserted so far, costing $O(i)$. *Expected cost:* the $i$-th point changes the closest pair only if it is one of the two points of the closest pair among the first $i$, which, by **backwards analysis** (the last of $i$ random points is uniformly random among them), has probability at most $2/i$. The expected rebuild cost is therefore at most $\sum_i(2/i)\cdot i=2n$, and the total expected time is $O(n)$.

**Segment intersection sweep.** Bentley and Ottmann (1979) report all $k$ intersections of $n$ segments in $O((n+k)\log n)$. A vertical line sweeps left to right; a balanced tree holds the segments crossing the line in vertical order, and an event queue holds endpoints and discovered intersections. The invariant that makes it correct: two segments that intersect are adjacent in the tree just before the sweep reaches their intersection, because no other segment can lie between them there. So it suffices to test each newly adjacent pair, at insertions, deletions and swaps, and every intersection is found before the line reaches it.

```python
def t126_closest_strip_stats(points):
    """Divide and conquer; returns the distance and the largest number of strip neighbours checked."""
    pts = sorted(points)
    worst = [0]
    def solve(p):
        if len(p) <= 3:
            return min((math.dist(a, b) for a, b in itertools.combinations(p, 2)), default=math.inf)
        mid = len(p) // 2
        x0 = p[mid][0]
        d = min(solve(p[:mid]), solve(p[mid:]))
        strip = sorted((q for q in p if abs(q[0] - x0) < d), key=lambda q: q[1])
        for i, a in enumerate(strip):
            checked = 0
            for b in strip[i + 1:]:
                if b[1] - a[1] >= d:
                    break
                checked += 1
                d = min(d, math.dist(a, b))
            worst[0] = max(worst[0], checked)
        return d
    return solve(pts), worst[0]

def t126_grid_closest(points, rng):
    """Randomised incremental algorithm (Rabin; Khuller and Matias): expected O(n)."""
    pts = points[:]
    rng.shuffle(pts)
    d = math.dist(pts[0], pts[1])
    grid, rebuild_work = {}, 0
    def key(p):
        return (math.floor(p[0] / d), math.floor(p[1] / d))
    def rebuild(upto):
        nonlocal grid, rebuild_work
        grid = {}
        for q in pts[:upto]:
            grid.setdefault(key(q), []).append(q)
        rebuild_work += upto
    rebuild(2)
    for i in range(2, len(pts)):
        p = pts[i]
        kx, ky = key(p)
        best = d
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for q in grid.get((kx + dx, ky + dy), []):
                    best = min(best, math.dist(p, q))
        if best < d:
            d = best
            rebuild(i + 1)                         # the cell size changed: rebuild with all points so far
        else:
            grid.setdefault((kx, ky), []).append(p)
    return d, rebuild_work

for _ in range(100):
    pts = list({(t126_rng.randint(0, 200), t126_rng.randint(0, 200)) for _ in range(t126_rng.randint(2, 60))})
    if len(pts) < 2:
        continue
    brute = min(math.dist(a, b) for a, b in itertools.combinations(pts, 2))
    d, worst = t126_closest_strip_stats(pts)
    assert d == brute and worst <= 7
    assert t126_grid_closest(pts, t126_rng)[0] == brute
for t126_n, t126_runs in ((1000, 200), (10000, 40), (50000, 12)):
    works = []
    for _ in range(t126_runs):
        pts = [(t126_rng.random(), t126_rng.random()) for _ in range(t126_n)]
        works.append(t126_grid_closest(pts, t126_rng)[1] / t126_n)
    mean = sum(works) / len(works)
    se = (sum((w - mean) ** 2 for w in works) / (len(works) - 1)) ** 0.5 / len(works) ** 0.5
    print(f'randomised grid, n={t126_n:>6}: rebuild work over {t126_runs} runs: mean {mean:.2f} n '
          f'(standard error {se:.2f} n), largest {max(works):.2f} n (expectation at most 2n)')
print('divide and conquer: never more than 7 strip neighbours checked; both methods match brute force on 100 point sets')
```

On 100 random point sets, divide and conquer and the randomised grid both match brute force, and no strip point ever needed more than 7 comparisons. The rebuild work of the randomised grid averaged 1.98, 1.75 and 2.49 times $n$ for $n=10^3$, $10^4$ and $5\times10^4$ (standard errors 0.06, 0.15 and 0.29), consistent with the bound $2n$ on its expectation; single runs reached about $5n$, which is why the guarantee is stated for the expectation.

## Implementation laboratory

The laboratory implements the string structures and checks them against brute force on random strings over small alphabets (where repetitions, the hard cases, are frequent), and the geometric routines against brute force with exact rational arithmetic.

```python
import random, itertools, math, bisect
from fractions import Fraction
from collections import deque, defaultdict, Counter

rng = random.Random(126)
def rand_str(n, alpha="ab"):
    return "".join(rng.choice(alpha) for _ in range(n))

def manacher(s):
    t = "#" + "#".join(s) + "#"; n = len(t); d = [0] * n; l = r = 0; comps = 0
    for i in range(n):
        k = min(d[l + r - i], r - i) if i < r else 0
        while i - k - 1 >= 0 and i + k + 1 < n and t[i - k - 1] == t[i + k + 1]:
            k += 1; comps += 1
        d[i] = k
        if i + k > r: l, r = i - k, i + k
    return d, comps

for _ in range(500):
    s = rand_str(rng.randint(1, 40), rng.choice(["a", "ab", "abc"]))
    d, comps = manacher(s)
    pals = [s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1) if s[i:j] == s[i:j][::-1]]
    assert max(d) == max(map(len, pals))
    assert sum((x + 1) // 2 for x in d) == len(pals)          # palindromic substrings counted with multiplicity
    assert comps <= 2 * len(s) + 1                            # successful comparisons move r forward

class AhoCorasick:
    def __init__(self, patterns, alpha):
        self.goto = [{}]; self.fail = [0]; self.out = [[]]
        for idx, p in enumerate(patterns):
            v = 0
            for ch in p:
                if ch not in self.goto[v]:
                    self.goto.append({}); self.fail.append(0); self.out.append([]); self.goto[v][ch] = len(self.goto) - 1
                v = self.goto[v][ch]
            self.out[v].append(idx)
        q = deque()
        for ch, u in self.goto[0].items(): q.append(u)
        while q:
            v = q.popleft()
            for ch, u in self.goto[v].items():
                f = self.fail[v]
                while f and ch not in self.goto[f]: f = self.fail[f]
                self.fail[u] = self.goto[f][ch] if ch in self.goto[f] and self.goto[f][ch] != u else 0
                self.out[u] = self.out[u] + self.out[self.fail[u]]
                q.append(u)
        self.delta = []                                      # full transition table
        for v in range(len(self.goto)):
            row = {}
            for ch in alpha:
                f = v
                while f and ch not in self.goto[f]: f = self.fail[f]
                row[ch] = self.goto[f].get(ch, 0)
            self.delta.append(row)
    def find_all(self, text, patterns):
        v, res = 0, []
        for i, ch in enumerate(text):
            v = self.delta[v][ch]
            for idx in self.out[v]: res.append((i - len(patterns[idx]) + 1, idx))
        return sorted(res)

suffix_patterns = ["he", "she", "hers"]
suffix_automaton = AhoCorasick(suffix_patterns, "ehrsu")
assert suffix_automaton.find_all("ushers", suffix_patterns) == [(1, 1), (2, 0), (2, 2)]

def count_avoiding(patterns, alpha, L):
    ac = AhoCorasick(patterns, alpha); bad = [bool(o) for o in ac.out]
    dp = [0] * len(ac.goto); dp[0] = 1
    for _ in range(L):
        nd = [0] * len(dp)
        for v, c in enumerate(dp):
            if c:
                for ch in alpha:
                    u = ac.delta[v][ch]
                    if not bad[u]: nd[u] += c
        dp = nd
    return sum(dp)

for _ in range(300):
    alpha = "abc"[:rng.randint(1, 3)]
    pats = list({rand_str(rng.randint(1, 4), alpha) for _ in range(rng.randint(1, 5))})
    text = rand_str(rng.randint(0, 40), alpha)
    ac = AhoCorasick(pats, alpha)
    brute = sorted((i, k) for k, p in enumerate(pats) for i in range(len(text) - len(p) + 1) if text.startswith(p, i))
    assert ac.find_all(text, pats) == brute
    L = rng.randint(0, 7)
    assert count_avoiding(pats, alpha, L) == sum(1 for w in itertools.product(alpha, repeat=L)
                                                 if not any(p in "".join(w) for p in pats))
print("Manacher and Aho-Corasick (matching and counting DP) pass")
```

Suffix arrays by prefix doubling, Kasai's LCP, and their applications, against direct sorting of suffixes and enumeration of substrings:

```python
def suffix_array(s):
    n = len(s); rank = [ord(c) for c in s]; sa = list(range(n)); k = 1
    if n <= 1: return sa
    while True:
        key = lambda i: (rank[i], rank[i + k] if i + k < n else -1)
        sa.sort(key=key)
        new = [0] * n
        for j in range(1, n):
            new[sa[j]] = new[sa[j - 1]] + (key(sa[j]) != key(sa[j - 1]))
        rank = new
        if rank[sa[-1]] == n - 1: return sa
        k *= 2

def kasai(s, sa):
    n = len(s); rank = [0] * n; lcp = [0] * n; h = 0
    for i, p in enumerate(sa): rank[p] = i
    for i in range(n):
        if rank[i] > 0:
            j = sa[rank[i] - 1]
            while i + h < n and j + h < n and s[i + h] == s[j + h]: h += 1
            lcp[rank[i]] = h
            if h: h -= 1
        else:
            h = 0
    return lcp

def distinct_substrings(s):
    sa = suffix_array(s); lcp = kasai(s, sa)
    return sum(len(s) - sa[i] - lcp[i] for i in range(len(s)))

def longest_common_substring(a, b):
    s = a + "\x01" + b; sa = suffix_array(s); lcp = kasai(s, sa); best = 0
    for i in range(1, len(s)):
        if (sa[i] < len(a)) != (sa[i - 1] < len(a)):
            best = max(best, lcp[i])
    return best

assert suffix_array("banana") == [5, 3, 1, 0, 4, 2]
for _ in range(400):
    s = rand_str(rng.randint(1, 35), rng.choice(["a", "ab", "abc"]))
    sa = suffix_array(s)
    assert sa == sorted(range(len(s)), key=lambda i: s[i:])
    lcp = kasai(s, sa)
    for i in range(1, len(s)):
        a_, b_ = s[sa[i - 1]:], s[sa[i]:]
        assert lcp[i] == next((k for k in range(min(len(a_), len(b_))) if a_[k] != b_[k]), min(len(a_), len(b_)))
    subs = {s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1)}
    assert distinct_substrings(s) == len(subs)
    assert max(lcp) == max([len(x) for x in subs if len([i for i in range(len(s)) if s.startswith(x, i)]) >= 2], default=0)
    t = rand_str(rng.randint(1, 20), "abc")
    common = [len(x) for x in subs if x in t]
    assert longest_common_substring(s, t) == max(common, default=0)

def sam_distinct(s):
    """Suffix automaton; returns (number of states, number of distinct substrings)."""
    link, length, nxt = [-1], [0], [{}]; last = 0
    for ch in s:
        cur = len(length); length.append(length[last] + 1); link.append(-1); nxt.append({})
        p = last
        while p != -1 and ch not in nxt[p]:
            nxt[p][ch] = cur; p = link[p]
        if p == -1: link[cur] = 0
        else:
            q = nxt[p][ch]
            if length[p] + 1 == length[q]: link[cur] = q
            else:
                clone = len(length); length.append(length[p] + 1); link.append(link[q]); nxt.append(dict(nxt[q]))
                while p != -1 and nxt[p].get(ch) == q:
                    nxt[p][ch] = clone; p = link[p]
                link[q] = link[cur] = clone
        last = cur
    return len(length), sum(length[v] - length[link[v]] for v in range(1, len(length)))

for _ in range(300):
    s = rand_str(rng.randint(1, 40), rng.choice(["ab", "abc"]))
    states, cnt = sam_distinct(s)
    assert cnt == distinct_substrings(s) and states <= max(2 * len(s) - 1, 2)

def min_rotation(s):
    n = len(s); ss = s + s; i, j, k = 0, 1, 0
    while i < n and j < n and k < n:
        a, b = ss[i + k], ss[j + k]
        if a == b: k += 1; continue
        if a > b: i += k + 1
        else: j += k + 1
        if i == j: j += 1
        k = 0
    start = min(i, j)
    return ss[start:start + n]
for _ in range(500):
    s = rand_str(rng.randint(1, 20), rng.choice(["ab", "abc"]))
    assert min_rotation(s) == min(s[i:] + s[:i] for i in range(len(s)))
print("suffix array, LCP, distinct substrings, LCS, suffix automaton and minimal rotation pass")
```

Geometry with exact predicates: orientation, segment intersection (against exact rational line intersection), shoelace area and Pick's theorem, point in polygon, convex hull, diameter by rotating calipers, closest pair, rectangle union area, and maximum points on a line:

```python
def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
def on_segment(p, a, b):
    return cross(a, b, p) == 0 and min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
def seg_intersect(a, b, c, d):
    d1, d2, d3, d4 = cross(a, b, c), cross(a, b, d), cross(c, d, a), cross(c, d, b)
    if ((d1 > 0) != (d2 > 0)) and d1 and d2 and ((d3 > 0) != (d4 > 0)) and d3 and d4:
        return True
    return on_segment(c, a, b) or on_segment(d, a, b) or on_segment(a, c, d) or on_segment(b, c, d)

def seg_intersect_exact(a, b, c, d):
    """Brute force: parametrize both segments with Fractions; handle collinear overlap by sampling endpoints."""
    pts = lambda p, q, t: (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
    den = (b[0] - a[0]) * (d[1] - c[1]) - (b[1] - a[1]) * (d[0] - c[0])
    if den != 0:
        t = Fraction((c[0] - a[0]) * (d[1] - c[1]) - (c[1] - a[1]) * (d[0] - c[0]), den)
        u = Fraction((c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0]), den)
        return 0 <= t <= 1 and 0 <= u <= 1
    return any(on_segment(p, *seg) for p, seg in ((a, (c, d)), (b, (c, d)), (c, (a, b)), (d, (a, b))))

for _ in range(20000):
    a, b, c, d = [(rng.randint(0, 4), rng.randint(0, 4)) for _ in range(4)]
    assert seg_intersect(a, b, c, d) == seg_intersect_exact(a, b, c, d)

def area2(poly):
    return sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly)))
def inside(p, poly):
    """-1 outside, 0 on boundary, 1 inside (ray casting, half-open edges)."""
    n, res = len(poly), False
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if on_segment(p, a, b): return 0
        if (a[1] <= p[1]) != (b[1] <= p[1]):
            x_cross = Fraction((b[0] - a[0]) * (p[1] - a[1]), b[1] - a[1]) + a[0]
            if p[0] < x_cross: res = not res
    return 1 if res else -1

def hull(points):
    pts = sorted(set(points))
    if len(pts) <= 2: return pts
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0: lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0: upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]

def star_polygon(k):                       # random simple polygon: sort random points by angle around a centre
    pts = list({(rng.randint(-8, 8), rng.randint(-8, 8)) for _ in range(k)} - {(0, 0)})
    pts.sort(key=lambda p: (math.atan2(p[1], p[0]), p[0] ** 2 + p[1] ** 2))
    angles = [math.atan2(p[1], p[0]) for p in pts]
    if len(pts) < 3 or len(set(angles)) != len(angles): return None
    if any(cross((0, 0), pts[i], pts[(i + 1) % len(pts)]) <= 0 for i in range(len(pts))): return None
    return pts

checked = 0
for _ in range(3000):
    poly = star_polygon(rng.randint(3, 9))
    if poly is None: continue
    checked += 1
    A2 = area2(poly); assert A2 > 0
    B = sum(math.gcd(abs(poly[i][0] - poly[(i + 1) % len(poly)][0]), abs(poly[i][1] - poly[(i + 1) % len(poly)][1])) for i in range(len(poly)))
    grid = [(x, y) for x in range(-9, 10) for y in range(-9, 10)]
    I = sum(1 for p in grid if inside(p, poly) == 1); Bc = sum(1 for p in grid if inside(p, poly) == 0)
    assert Bc == B and A2 == 2 * I + B - 2                  # Pick: A = I + B/2 - 1
assert checked > 100

for _ in range(500):
    pts = [(rng.randint(-20, 20), rng.randint(-20, 20)) for _ in range(rng.randint(1, 25))]
    H = hull(pts)
    if len(H) >= 3:
        assert all(cross(H[i], H[(i + 1) % len(H)], H[(i + 2) % len(H)]) > 0 for i in range(len(H)))
        assert all(inside(p, H) >= 0 for p in pts)
    for p in H:                                            # every hull vertex is extreme: not inside hull of the others
        others = hull([q for q in pts if q != p])
        if len(others) >= 3: assert inside(p, others) == -1

def diameter2(points):
    H = hull(points); h = len(H)
    if h == 1: return 0
    if h == 2: return (H[0][0] - H[1][0]) ** 2 + (H[0][1] - H[1][1]) ** 2
    best, j = 0, 1
    for i in range(h):
        ni = (i + 1) % h
        while abs(cross(H[i], H[ni], H[(j + 1) % h])) > abs(cross(H[i], H[ni], H[j])): j = (j + 1) % h
        for p in (H[i], H[ni]):
            best = max(best, (p[0] - H[j][0]) ** 2 + (p[1] - H[j][1]) ** 2)
    return best
for _ in range(500):
    pts = [(rng.randint(-30, 30), rng.randint(-30, 30)) for _ in range(rng.randint(1, 30))]
    assert diameter2(pts) == max((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 for a in pts for b in pts)

def closest_pair2(points):
    P = sorted(points)
    def rec(lo, hi):                                      # returns (best squared distance, points sorted by y)
        if hi - lo <= 3:
            best = min(((P[i][0] - P[j][0]) ** 2 + (P[i][1] - P[j][1]) ** 2 for i in range(lo, hi) for j in range(i + 1, hi)), default=float("inf"))
            return best, sorted(P[lo:hi], key=lambda p: p[1])
        mid = (lo + hi) // 2; xm = P[mid][0]
        d1, left = rec(lo, mid); d2, right = rec(mid, hi); d = min(d1, d2)
        merged = sorted(left + right, key=lambda p: p[1])  # a linear merge in the textbook version
        strip = [p for p in merged if (p[0] - xm) ** 2 < d]
        for i in range(len(strip)):
            for j in range(i + 1, min(i + 8, len(strip))):
                if (strip[j][1] - strip[i][1]) ** 2 >= d: break
                d = min(d, (strip[i][0] - strip[j][0]) ** 2 + (strip[i][1] - strip[j][1]) ** 2)
        return d, merged
    return rec(0, len(P))[0]
for _ in range(400):
    pts = [(rng.randint(-50, 50), rng.randint(-50, 50)) for _ in range(rng.randint(2, 40))]
    assert closest_pair2(pts) == min((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 for a, b in itertools.combinations(pts, 2))

def union_area(rects):
    ys = sorted({y for r in rects for y in (r[1], r[3])}); m = len(ys) - 1
    if m <= 0: return 0
    cnt = [0] * (4 * m); covered = [0] * (4 * m)
    def update(v, l, r, ql, qr, d):
        if qr <= l or r <= ql: return
        if ql <= l and r <= qr: cnt[v] += d
        else:
            mid = (l + r) // 2; update(2 * v, l, mid, ql, qr, d); update(2 * v + 1, mid, r, ql, qr, d)
        covered[v] = ys[r] - ys[l] if cnt[v] else (0 if r - l == 1 else covered[2 * v] + covered[2 * v + 1])
    events = sorted([(x1, 1, y1, y2) for x1, y1, x2, y2 in rects] + [(x2, -1, y1, y2) for x1, y1, x2, y2 in rects])
    area, prev = 0, events[0][0]
    for x, d, y1, y2 in events:
        area += covered[1] * (x - prev); prev = x
        update(1, 0, m, bisect.bisect_left(ys, y1), bisect.bisect_left(ys, y2), d)
    return area
for _ in range(300):
    rects = []
    for _ in range(rng.randint(1, 6)):
        x1, x2 = sorted(rng.sample(range(0, 12), 2)); y1, y2 = sorted(rng.sample(range(0, 12), 2)); rects.append((x1, y1, x2, y2))
    cells = {(x, y) for x1, y1, x2, y2 in rects for x in range(x1, x2) for y in range(y1, y2)}
    assert union_area(rects) == len(cells)

def max_points_on_line(points):
    best = 0
    for i, p in enumerate(points):
        dirs, same = Counter(), 0
        for j, q in enumerate(points):
            if j == i: continue
            dx, dy = q[0] - p[0], q[1] - p[1]
            if dx == dy == 0: same += 1; continue
            g = math.gcd(dx, dy); dx //= g; dy //= g
            if dx < 0 or (dx == 0 and dy < 0): dx, dy = -dx, -dy
            dirs[(dx, dy)] += 1
        best = max(best, same + 1 + max(dirs.values(), default=0))
    return best
for _ in range(300):
    pts = [(rng.randint(-4, 4), rng.randint(-4, 4)) for _ in range(rng.randint(1, 12))]
    brute = max(sum(1 for r in pts if cross(p, q, r) == 0) if p != q else pts.count(p)
                for p in pts for q in pts)
    assert max_points_on_line(pts) == brute
tricky = [(0, 0), (94911151, 94911150), (94911152, 94911151)]
assert max_points_on_line(tricky) == 2
float_slopes = {(q[1] - tricky[0][1]) / (q[0] - tricky[0][0]) for q in tricky[1:]}
print("geometry passes; Pick checked on", checked, "random star polygons; float slopes merge distinct lines:", len(float_slopes) == 1)
```

All checks pass in the recorded run. The segment-intersection predicate agrees with exact rational intersection on 20,000 random segment pairs on a $5\times5$ grid, where collinear and touching configurations are frequent. The shoelace area and the boundary-point count satisfy Pick's theorem on all 1,858 random star-shaped polygons generated, which checks the area formula, the point-in-polygon test and the boundary test together. The last line confirms the floating-point failure described in the text: the two floating-point slopes from the origin are equal although the three points are not collinear, so a float-keyed solution would report 3 points on a line instead of 2.

## Interview questions with model answers

**"How does Manacher's algorithm reach linear time?"** It keeps the palindrome reaching furthest right; inside it, a centre's radius is at least that of its mirror (capped at the window's edge), so comparisons start beyond what is already known, and every successful comparison advances the right boundary.

**"When would you use Aho–Corasick instead of KMP?"** When searching for many patterns at once: one automaton over all patterns finds every occurrence in a single pass, $O(n+m+\text{occ})$, instead of one pass per pattern. Its states are also the states of DPs counting strings that avoid or contain patterns.

**"What is a suffix array and what does the LCP array add?"** The sorted order of all suffixes; with LCP values between neighbours, the longest common prefix of any two suffixes is a range minimum, which gives distinct-substring counts, longest repeated and common substrings, and pattern search by binary search.

**"How do you test whether two segments intersect?"** With orientation signs: they cross properly if each segment's endpoints lie strictly on opposite sides of the other's line; otherwise check whether any endpoint lies on the other segment (collinear and touching cases). Use exact integer arithmetic.

**"Describe a convex hull algorithm and its complexity."** Andrew's monotone chain: sort by coordinates, build lower and upper hulls with a stack that pops non-left turns; $O(n\log n)$ for the sort and linear for the scans, which is optimal because sorting reduces to the hull.

**"Why should you not use floating-point slopes to group collinear points?"** Distinct slopes can round to the same double, and vertical lines need special handling; normalized integer direction pairs (divided by the gcd, with a sign convention) are exact.

## Hard interview questions with worked answers

**Q1. "Count the distinct substrings of a string of length $10^5$."** The suffix array with LCP gives $\sum_i(n-\text{sa}[i]-\text{lcp}[i])$ in $O(n\log n)$; a suffix automaton gives $\sum_v(\text{len}(v)-\text{len}(\text{link}(v)))$ in $O(n)$. Hashing all substrings is $O(n^2)$ and infeasible. The laboratory checks both formulas against a set of all substrings.

```python
assert distinct_substrings("abab") == 7 and sam_distinct("abab")[1] == 7
```

**Q2. "Given a dictionary of banned words and a length $L$, count strings of length $L$ over lowercase letters that contain no banned word, modulo $10^9+7$."** Build the Aho–Corasick automaton of the banned words, mark states whose output chain contains a word end, and run the DP over (position, state) using the full transition table, never entering marked states. $O(L\cdot m\cdot26)$. For $L$ up to $10^{18}$, exponentiate the $m\times m$ transition-count matrix: $O(m^3\log L)$.

```python
assert count_avoiding(["aa"], "ab", 4) == 8           # strings over {a, b} without "aa": Fibonacci numbers
assert count_avoiding(["ab", "ba"], "ab", 5) == 2     # only aaaaa and bbbbb
```

**Q3. "Given $n\le10^5$ points with integer coordinates, find the largest squared distance between any two."** The farthest pair lies on the convex hull; compute it with the monotone chain and walk antipodal pairs with rotating calipers in $O(h)$, for $O(n\log n)$ in total, with exact integer arithmetic. Checking all hull pairs is $O(h^2)$, acceptable only when the hull is small (random points in a disc have $O(n^{1/3})$ hull vertices, points on a circle have $n$).

```python
square = [(0, 0), (4, 0), (4, 4), (0, 4), (2, 2), (1, 3)]
assert diameter2(square) == 32 and hull(square) == [(0, 0), (4, 0), (4, 4), (0, 4)]
```

**Q4. "Compute the area covered by a union of $n$ axis-aligned rectangles, $n\le 2\times10^4$."** A vertical sweep over $x$ events with a segment tree over compressed $y$-coordinates storing cover counts and covered lengths; the covered length times the $x$-gap accumulates area. Cover counts never need pushing down, because each rectangle adds and removes the same node set; a node's covered length is its full length when its count is positive, otherwise the sum of its children's. $O(n\log n)$.

```python
assert union_area([(0, 0, 2, 2), (1, 1, 3, 3)]) == 7 and union_area([(0, 0, 1, 1), (2, 2, 3, 3)]) == 2
```

**Q5. "Find the lexicographically smallest rotation of a binary string of length $10^6$, and use it to group strings that are rotations of each other."** The two-pointer minimal-rotation algorithm (or Booth's algorithm) runs in $O(n)$; the canonical form of each string is its minimal rotation, and grouping by it in a hash map clusters rotations. Comparing all $n$ rotations naively is $O(n^2)$.

```python
words = ["abca", "caab", "bcaa", "abc", "cab", "aabc"]
groups = defaultdict(list)
for w in words: groups[min_rotation(w)].append(w)
assert sorted(map(sorted, groups.values())) == [["aabc", "abca", "bcaa", "caab"], ["abc", "cab"]]
```

## Exercises

**Exercise 126.1.** Compute the Manacher radii of the transformed string for $s=$ `abaab` and read off all maximal palindromes.

*Solution.* $T=$ `#a#b#a#a#b#`. The radii are $[0,1,0,3,0,1,4,1,0,1,0]$: the centre at `b` (index 3) has radius 3, the palindrome `aba`; the centre between the two `a`s (index 6) has radius 4, the palindrome `baab`. The longest palindrome has length 4.

```python
d, _ = manacher("abaab")
assert d == [0, 1, 0, 3, 0, 1, 4, 1, 0, 1, 0] and max(d) == 4
```

**Exercise 126.2.** Prove that in the suffix array, the longest common prefix of suffixes at sorted positions $i< j$ equals $\min(\text{lcp}[i+1..j])$.

*Solution.* Let $h$ be that minimum. Every adjacent pair between positions $i$ and $j$ shares $h$ characters, so by transitivity suffixes $i$ and $j$ share at least $h$. If they shared $h+1$, then all suffixes between them, being sorted between two strings with the same first $h+1$ characters, would share those $h+1$ characters too, so every adjacent LCP in the range would be at least $h+1$, contradicting the minimum.

**Exercise 126.3.** Explain why Kasai's algorithm may decrease $h$ by one when moving from position $i$ to $i+1$, but never by more.

*Solution.* If suffix $i$ shares $h>0$ characters with the suffix $j$ just before it in sorted order, then suffix $i+1$ and suffix $j+1$ share $h-1$ characters and suffix $j+1$ precedes suffix $i+1$ in sorted order (removing the same first character preserves order). The suffix just before $i+1$ is between $j+1$ and $i+1$ in sorted order, so it shares at least $h-1$ characters with $i+1$.

**Exercise 126.4.** Give the shoelace computation for the quadrilateral $(0,0),(4,0),(4,3),(0,3)$ in clockwise and counter-clockwise order, and explain the sign.

*Solution.* Counter-clockwise: $\frac12[(0\cdot0-4\cdot0)+(4\cdot3-4\cdot0)+(4\cdot3-0\cdot3)+(0\cdot0-0\cdot3)]=\frac12(0+12+12+0)=12$. Clockwise order reverses each cross product's sign, giving $-12$. The sign records orientation; take the absolute value for area.

```python
assert area2([(0, 0), (4, 0), (4, 3), (0, 3)]) == 24 and area2([(0, 3), (4, 3), (4, 0), (0, 0)]) == -24
```

**Exercise 126.5.** A polygon has vertices $(0,0),(5,0),(5,5),(0,5)$. How many lattice points lie strictly inside? Verify with Pick's theorem.

*Solution.* $A=25$, $B=4\cdot\gcd(5,0)=20$, so $I=A-B/2+1=25-10+1=16$, the $4\times4$ grid of points with coordinates 1 to 4.

**Exercise 126.6.** Show that the ray-casting test with half-open edges counts a ray through a vertex correctly in both cases: the polygon passes through the vertex (crossing) and touches it (no crossing).

*Solution.* With the rule "an edge counts if exactly one endpoint has $y\le p_y$", consider the two edges meeting at a vertex $v$ with $v_y=p_y$. If the polygon crosses the ray's line at $v$ (one neighbour above, one below), exactly one of the two edges satisfies the rule, so one crossing is counted. If it touches (both neighbours on the same side), either both edges count or neither does, so the parity is unchanged. The laboratory's Pick check exercises such rays because lattice points share $y$-coordinates with vertices.

**Exercise 126.7.** Why does the monotone chain pop on `cross <= 0` rather than `< 0` when collinear hull points should be excluded? What changes for the "erect the fence" problem, which asks for all points on the hull boundary?

*Solution.* Popping on zero removes the middle point of three collinear points, so only corners remain. For the fence problem, pop only on strictly negative cross products, so collinear boundary points are kept; but then the upper-hull pass would re-add points on a collinear segment already in the lower hull when all points are collinear, so the result must be deduplicated.

**Exercise 126.8.** In the closest-pair strip, why does it suffice to compare each point with at most 7 following points in $y$-order?

*Solution.* Points following $p$ in the strip within vertical distance $\delta$ lie in a $2\delta\times\delta$ rectangle above $p$. Divide it into eight $\delta/2\times\delta/2$ squares. Two points in the same square are at distance at most $\delta/\sqrt2< \delta$, but points on the same side of the dividing line are at least $\delta$ apart (by the recursion), and each square lies entirely on one side; so each square contains at most one point, and at most 8 points including $p$ lie in the rectangle.

**Exercise 126.9.** Count the occurrences of every pattern of a dictionary in a text, when patterns may be suffixes of other patterns (for example `he`, `she`, `hers`, `his` in `ushers`).

*Solution.* With output links, every match is reported: at the position of the `e` in `ushers`, the state for `she` has output link to `he`, so both are reported; at the final `s`, `hers` is reported. The laboratory's brute-force comparison includes overlapping and nested patterns.

```python
P = ["he", "she", "hers", "his"]; acx = AhoCorasick(P, "ehirsu")
assert acx.find_all("ushers", P) == [(1, 1), (2, 0), (2, 2)]
```

**Exercise 126.10.** Find the longest substring that occurs at least $k$ times in a string, in $O(n\log n)$.

*Solution.* A substring occurs at least $k$ times if and only if it is a common prefix of $k$ suffixes that are consecutive in the suffix array, so the answer is the maximum over windows of $k-1$ consecutive LCP values of the window minimum: a sliding-window minimum with a monotonic deque (Chapter 112) over the LCP array.

```python
def longest_k_repeat(s, k):
    if k == 1: return len(s)
    sa = suffix_array(s); lcp = kasai(s, sa); dq = deque(); best = 0
    for i in range(1, len(s)):
        while dq and lcp[dq[-1]] >= lcp[i]: dq.pop()
        dq.append(i)
        if dq[0] <= i - (k - 1): dq.popleft()
        if i >= k - 1: best = max(best, lcp[dq[0]])
    return best
for _ in range(200):
    s = rand_str(rng.randint(1, 25), "ab"); k = rng.randint(1, 4)
    want = max([j - i for i in range(len(s)) for j in range(i + 1, len(s) + 1)
                if sum(s.startswith(s[i:j], p) for p in range(len(s))) >= k], default=0)
    assert longest_k_repeat(s, k) == want
```

**Exercise 126.11.** For $n$ points, count the triangles (unordered triples) with non-zero area in $O(n^2)$ using direction counting.

*Solution.* The total number of triples is $\binom n3$. A degenerate triple is collinear; for each point $p$ as the leftmost (smallest in sorted order) point of the triple, group the later points by normalized direction from $p$; a group of size $g$ contributes $\binom g2$ degenerate triples with $p$ as the leftmost point. Subtract their sum from $\binom n3$. Each triple is counted once because only its smallest point serves as $p$.

```python
def nondegenerate_triangles(points):
    P = sorted(points); n = len(P); bad = 0
    for i, p in enumerate(P):
        dirs = Counter()
        for q in P[i + 1:]:
            dx, dy = q[0] - p[0], q[1] - p[1]; g = math.gcd(dx, dy); dirs[(dx // g, dy // g)] += 1
        bad += sum(c * (c - 1) // 2 for c in dirs.values())
    return n * (n - 1) * (n - 2) // 6 - bad
for _ in range(200):
    pts = list({(rng.randint(0, 5), rng.randint(0, 5)) for _ in range(rng.randint(1, 12))})
    assert nondegenerate_triangles(pts) == sum(1 for a, b, c in itertools.combinations(pts, 3) if cross(a, b, c) != 0)
```

**Exercise 126.12.** Determine whether a point lies inside a convex polygon with $n$ vertices in $O(\log n)$.

*Solution.* With vertices $p_0..p_{n-1}$ counter-clockwise, the rays from $p_0$ to the others split the polygon into a fan of triangles. If the point is to the right of $p_0p_1$ or to the left of $p_0p_{n-1}$, it is outside. Otherwise binary search for the wedge $p_0p_ip_{i+1}$ containing its direction (the orientation $\text{orient}(p_0,p_i,q)$ is monotone in $i$), and test the orientation against the edge $p_ip_{i+1}$.

```python
def in_convex(poly, q):
    n = len(poly); p0 = poly[0]
    if cross(p0, poly[1], q) < 0 or cross(p0, poly[-1], q) > 0: return False
    lo, hi = 1, n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if cross(p0, poly[mid], q) >= 0: lo = mid
        else: hi = mid
    return cross(poly[lo], poly[lo + 1], q) >= 0
for _ in range(200):
    H = hull([(rng.randint(-10, 10), rng.randint(-10, 10)) for _ in range(15)])
    if len(H) < 3: continue
    for _ in range(30):
        q = (rng.randint(-12, 12), rng.randint(-12, 12))
        assert in_convex(H, q) == (inside(q, H) >= 0)
```

## Fundamentals and follow-up

### Orientation in computational geometry

**Fundamentals.** For points $A=(0,0)$, $B=(1,0)$ and $C=(1,1)$, compute the signed cross product of $B-A$ and $C-A$.

**Follow-up.** Explain why determinant zero is insufficient to say that point $C$ lies on the closed segment from $A$ to $B$.

### Worked solutions

**Fundamentals.** The two vectors are $(1,0)$ and $(1,1)$. Their planar determinant is $1\cdot1-0\cdot1=1$, so the turn is counterclockwise in ordinary Cartesian coordinates.

**Follow-up.** Zero determinant means the vectors are linearly dependent, so the points are collinear for distinct endpoints. A collinear point can lie beyond an endpoint, as $(2,0)$ does for the segment from $(0,0)$ to $(1,0)$. Also check that each coordinate is within the endpoints' bounds. For a degenerate segment those bounds select the single endpoint.

## Further reading

Glenn Manacher, "A new linear-time on-line algorithm for finding the smallest initial palindrome of a string" (Journal of the ACM, 1975). Alfred Aho and Margaret Corasick, "Efficient string matching: an aid to bibliographic search" (Communications of the ACM, 1975). Udi Manber and Gene Myers, "Suffix arrays: a new method for on-line string searches" (SIAM Journal on Computing, 1993); Toru Kasai et al., "Linear-time longest-common-prefix computation in suffix arrays" (CPM 2001); Ge Nong, Sen Zhang and Wai Hong Chan, "Linear suffix array construction by almost pure induced-sorting" (2009). Anselm Blumer et al. (1985) introduced suffix automata (directed acyclic word graphs). Jean-Pierre Duval, "Factorizing words over an ordered alphabet" (1983). Dan Gusfield, *Algorithms on Strings, Trees, and Sequences* (1997), remains the comprehensive reference. For geometry: Mark de Berg, Otfried Cheong, Marc van Kreveld and Mark Overmars, *Computational Geometry: Algorithms and Applications* (3rd edition, 2008); A. M. Andrew, "Another efficient algorithm for convex hulls in two dimensions" (1979); Michael Shamos and Dan Hoey, "Closest-point problems" (FOCS 1975) and "Geometric intersection problems" (FOCS 1976); Jonathan Shewchuk, "Adaptive precision floating-point arithmetic and fast robust geometric predicates" (1997), on exact predicates. The CP-Algorithms collection has implementations of all the string structures and the geometric primitives of this chapter.

**Primary course material (Appendix G).** [G04: Competitive Programmer's Handbook](source:G04).
