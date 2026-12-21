# Tries and string algorithms

Search for the word “app” in a dictionary that contains “app” and “apple.” Both words share the same first three characters. A prefix tree can share those three steps while remembering that one word ends there and the other continues.

The same distinction between what has been matched and what can still follow matters when looking for a pattern in text. We will trace the shared structure first, then use it to explain the search state and its updates.

## Strings in practice

In Python, strings are immutable sequences of Unicode code points (Chapter 106): indexing is $O(1)$, slicing and concatenation copy, and building strings incrementally should use a list and `join`. Comparing two strings costs $O(\min(m,n))$ in the worst case, and hashing a string costs $O(L)$ the first time. Problems over a fixed small alphabet (lowercase letters, digits, DNA bases) can use arrays of 26 or 4 counts instead of dictionaries, and encode a letter as `ord(c) - ord('a')`.

**Common building blocks.** *Longest common prefix* of a list of strings: compare characters column by column until a mismatch, or sort and compare only the first and last strings. *String compression* (run-length encoding, "aabccc" to "a2bc3"): a read pointer and a write pointer over a list of characters. *Adding binary strings or multiplying decimal strings*: schoolbook arithmetic from the least significant digit with carries; multiplication of strings of lengths $m$ and $n$ places the product of digits $i$ and $j$ at position $i+j+1$ of an array of length $m+n$. *Comparing version numbers*: split on dots, compare integer components, treating missing components as 0. *Encoding a list of strings into one string and back*: prefix each string with its length and a delimiter (`"5#hello3#abc"`), which works for any content including the delimiter, whereas joining with a separator fails when strings contain it.

**Parsing with a state machine.** *String to integer* (`atoi`): skip spaces, read an optional sign, read digits, stop at the first non-digit, clamp to the 32-bit range. *Valid number* (integers, decimals and exponents with signs): the cleanest solution is an explicit finite automaton whose states are "after sign", "in integer part", "after dot", "in fraction", "after e", and so on, with a transition table; ad-hoc conditionals miss cases like `".1"`, `"1."`, `"e3"` or `"1e"`. State machines are the general tool for validating structured strings.

## Palindromes

A palindrome reads the same forwards and backwards. **Checking** takes two pointers from the ends. **Valid palindrome II** (can it become a palindrome by deleting at most one character?): on the first mismatch, try skipping either the left or the right character and check the rest; $O(n)$.

**Longest palindromic substring by expansion around centres.** Every palindrome has a centre, either a character (odd length) or a gap between two characters (even length); there are $2n-1$ centres. Expanding from each centre while the characters on both sides match finds the longest palindrome at that centre. Total $O(n^2)$ time and $O(1)$ memory, simpler than the $O(n^2)$ table DP of Chapter 119. **Counting palindromic substrings** uses the same expansion, counting each successful step. Manacher's algorithm (Chapter 126) reuses information from previous centres to achieve $O(n)$.

## Tries

A **trie** stores a set of strings as a rooted tree in which each edge is labelled by a character and each node represents the prefix spelled by the path from the root; nodes where a stored string ends carry an end marker. All strings with a common prefix share the path for that prefix. Inserting or searching a string of length $L$ follows or creates $L$ edges: $O(L)$, independent of the number of stored strings. Testing whether any stored string starts with a prefix is also $O(L)$, which hash sets cannot do without enumerating.

Children can be stored in a dictionary per node (flexible, memory proportional to the actual branching) or in a fixed array of 26 slots (faster indexing, more memory: each node allocates all slots). Memory in the worst case is $O(\text{total characters})$ nodes. In Python, a trie of nested dictionaries is compact to write; a class with `children` and `end` fields (and `__slots__`) is clearer and supports extra fields such as counts.

**Operations and augmentations.**

*Counting.* Store at each node the number of strings passing through it (`count of words with this prefix`) and ending at it; insertion increments counts along the path; deletion decrements them and can prune nodes whose count reaches zero.

*Autocomplete.* Walk to the prefix's node, then enumerate the strings below it (depth-first, in lexicographic order if children are visited in sorted order). For "top $k$ suggestions by frequency", store at each node a cached list of the best $k$ completions below it, updated on insertion, so a query costs $O(L+k)$ (Chapter 100 used this design for search autocomplete at scale).

*Wildcard search.* With patterns containing `.` matching any character ("add and search word"), a `.` at a node branches into all children; the worst case is exponential in the number of wildcards but small in practice.

*Replace words* (replace each word in a sentence by its shortest root from a dictionary): insert the roots; for each word, walk the trie and stop at the first node marked as an end.

*Longest word built one character at a time* (all prefixes of the word must be in the dictionary): depth-first search through nodes that are ends, keeping the longest (with lexicographic tie-breaking).

*Word search II* (find all dictionary words in a letter grid, Chapter 118): one DFS from each cell, moving along trie edges; prune when the next letter is not a child; record and unmark words when an end node is reached (to avoid duplicates); prune empty branches after finding words to shrink the search.

*Word break with a trie* (Chapter 119): from each start position, walk the trie along the string, marking reachable end positions; this avoids hashing substrings and is $O(nL)$ for maximum word length $L$.

**Compressed tries.** A radix tree (Patricia trie) merges chains of single-child nodes into one edge labelled by a string, reducing the number of nodes to $O(\text{number of strings})$; it is how routing tables and some key-value stores index keys. Suffix trees are compressed tries of all suffixes of a string (Chapter 126).

### The binary trie and maximum XOR

To find the maximum of $a_i\oplus a_j$ over pairs, insert all numbers into a trie over their bits from the most significant (for 32-bit numbers, depth 32). For each number $x$, walk the trie choosing at each level the child with the **opposite** bit of $x$ when it exists (to set that bit of the XOR), otherwise the same bit. Greedily maximizing the most significant bits first is correct because bit $b$ outweighs all lower bits together ($2^b>\sum_{i< b}2^i$). $O(nB)$ for $B$ bits. Variants: maximum XOR with an element from a set subject to a bound (offline, sorting queries by the bound and inserting numbers incrementally), and the maximum XOR of a subarray (insert prefix XORs, since the XOR of a subarray is the XOR of two prefix XORs).

### Sum the values of keys with a prefix

Each key has one current integer value. A query returns the sum over keys beginning with a given prefix. Put a running sum at every node of a trie. Updating an existing key from 4 to 7 contributes only 3 to its prefixes. Adding 7 again would keep the old contribution as well. If the empty prefix is allowed, store the total at the root. Both operations take time linear in the length of the key or prefix. A key-to-value dictionary supplies the previous value for each overwrite.

```python
class PrefixValueSums:
    class Node:
        def __init__(self):
            self.children = {}
            self.total = 0

    def __init__(self):
        self.root = self.Node()
        self.values = {}

    def put(self, key, value):
        difference = value - self.values.get(key, 0)
        self.values[key] = value
        node = self.root
        node.total += difference
        for char in key:
            if char not in node.children:
                node.children[char] = self.Node()
            node = node.children[char]
            node.total += difference

    def prefix_sum(self, prefix):
        node = self.root
        for char in prefix:
            node = node.children.get(char)
            if node is None:
                return 0
        return node.total

prefix_values = PrefixValueSums()
prefix_values.put("apple", 4)
prefix_values.put("app", 2)
assert prefix_values.prefix_sum("ap") == 6
prefix_values.put("apple", -1)
assert prefix_values.prefix_sum("ap") == prefix_values.prefix_sum("") == 1
assert prefix_values.prefix_sum("apple") == -1
assert prefix_values.prefix_sum("banana") == 0
```

### Remove a word while preserving longer words

Suppose a trie contains app, apple and apt. The node for ap lies on all three paths. The node for app has an end marker for the short word and also has a child that continues to apple. The prefix count at ap is 3, and the prefix count at app is 2. We count distinct stored words, so attempting to insert app again leaves both counts the same.

Deleting app clears its end marker and subtracts one from every prefix count along its path, including the root's count for the empty prefix. The app node stays because apple still needs that path. Now the prefix ap has count 2 and app has count 1. Exact lookup for app fails, while a prefix search for app still succeeds. If apple is deleted next, the branch beyond ap can be removed entirely. The sibling branch for apt remains. Each operation follows the word's path and can prune from the bottom while the branch is empty, taking time proportional to the word length.

## Pattern matching

Given a text $t$ of length $n$ and a pattern $p$ of length $m$, find all occurrences of $p$ in $t$. The naive algorithm compares $p$ at every position, $O(nm)$ in the worst case (text `aaaa...a`, pattern `aa...ab`). Linear algorithms avoid re-examining text characters.

### The prefix function and Knuth–Morris–Pratt

The **prefix function** of a string $s$ assigns to each position $i$ the length $\pi[i]$ of the longest proper prefix of $s[0..i]$ that is also a suffix of it ("proper" excludes the whole string). For `s = "abacaba"`, $\pi=[0,0,1,0,1,2,3]$: the prefix ending at index 6, `abacaba`, has border `aba` of length 3.

It is computed in $O(n)$ by reusing previous values: to compute $\pi[i]$, start from $k=\pi[i-1]$ (the longest border of the previous prefix); while $k>0$ and $s[i]\ne s[k]$, fall back to the next shorter border, $k=\pi[k-1]$; if $s[i]=s[k]$, increment $k$; set $\pi[i]=k$. The fallback works because the borders of a string are exactly the longest border, the longest border of that border, and so on. Linearity: $k$ increases by at most one per position and each fallback decreases it, so the total number of fallbacks is at most $n$ (the amortized argument of Chapter 108).

**KMP matching** applies the same loop to the text: maintain $k$, the length of the longest prefix of $p$ that is a suffix of the text read so far; on a mismatch, fall back through $p$'s prefix function; when $k=m$, an occurrence ends here, and $k$ falls back to $\pi[m-1]$ to continue. Equivalently, compute the prefix function of `p + "#" + t` (with a separator not occurring in either string) and report positions where $\pi=m$. $O(n+m)$ time.

**Applications of the prefix function.** *Repeated substring pattern* (is $s$ a repetition of a shorter string?): with $\ell=n-\pi[n-1]$, $s$ is periodic with period $\ell$, and it is a repetition iff $\ell< n$ and $\ell$ divides $n$. *Shortest palindrome by adding characters in front*: the longest palindromic prefix of $s$ is the longest prefix of $s$ that is a suffix of its reverse, found as $\pi$ of `s + "#" + reverse(s)` at the last position; prepend the reverse of the rest. *Counting occurrences of each prefix*, *the number of distinct substrings* (incrementally, $`O(n^2)`$), and the *KMP automaton* used in the DP of Chapter 120.

### The Z-function

The **Z-function** assigns to each position $i>0$ the length $z[i]$ of the longest common prefix of $s$ and the suffix starting at $i$. It is computed in $O(n)$ by maintaining the rightmost interval $[l,r)$ matching a prefix of $s$: for $i< r$, the value $z[i-l]$ gives a lower bound $\min(r-i,\ z[i-l])$ for $z[i]$, If $z[i-l]< r-i$, its known mismatch also lies inside the interval and no extension is possible. Otherwise the copied part reaches $r$, and each new successful comparison extends the known match. An implementation that attempts extension in both cases can do at most one failed comparison per index. The right boundary moves forward at most $n$ positions, so together these account for linear work. Pattern matching uses the Z-function of `p + "#" + t`: positions with $z=m$ are occurrences. The Z-function and the prefix function carry the same information and convert to each other in linear time; choose whichever is more natural for the problem.

### Practice with overlapping matches

Find the pattern aaa in the text aaaaa. Its prefix function is $(0,1,2)$. After consuming the third text character, KMP emits a match at position zero. It can reuse the last two characters as the start of the next match because aa is the longest proper prefix that is also a suffix of aaa. The next character then completes a match at position one, and the final character completes a match at position two. Resetting the matched length to zero after each hit would miss the overlaps.

The empty pattern matches at every boundary, including the end of the text. If your Z matcher concatenates a pattern, a separator and the text, use a separator that cannot equal a source symbol. The lab uses an object marker, which works even if the input contains a null character.

### Rolling hashes (Rabin–Karp)

A **polynomial hash** maps a string $s_0\dots s_{L-1}$ to $h=\big(\sum_i s_i\thinspace B^{L-1-i}\big)\bmod M$ for a base $B$ and a large modulus $M$. With prefix hashes $H_i$ (the hash of the first $i$ characters) and precomputed powers of $B$, the hash of any substring $s[l..r)$ is $(H_r-H_lB^{r-l})\bmod M$, so substrings can be compared in $O(1)$ after $O(n)$ preprocessing, **with a small probability of error**.

**Collision analysis.** Two different strings of length $L$ have equal hashes when their difference polynomial, of degree less than $L$ with coefficients in $(-|\Sigma|,|\Sigma|)$, vanishes at $B$ modulo $M$. For prime $M$ and $B$ chosen uniformly at random, a non-zero polynomial of degree less than $L$ has at most $L-1$ roots, so the collision probability for one pair is at most $(L-1)/M$. Over $q$ comparisons, the union bound gives at most $q(L-1)/M$. With $M\approx10^9$, $L=10^5$ and $q=10^6$ this bound is about 100, useless; with $M\approx2^{61}$ (a Mersenne prime) it is about $4\times10^{-8}$. Hence: use a large modulus (or two independent moduli), choose the base at random at run time (fixed bases can be attacked by adversarial inputs, as happens on competitive programming judges), and, where correctness matters, verify matches by direct comparison (making the algorithm Las Vegas: always correct, expected fast).

**Applications.** *Rabin–Karp matching*: compare the pattern's hash with each window's hash, verifying equal hashes; expected $O(n+m)$. *Repeated DNA sequences* (substrings of length 10 occurring more than once): hash each window (or encode with 2 bits per base into an integer, which is exact). *Longest duplicate substring*: binary search the length $L$ (if a repeated substring of length $L$ exists, so does one of every shorter length, so the predicate is monotone); for each $L$, hash all windows and detect a repeated hash: $O(n\log n)$ expected. Suffix arrays solve it deterministically (Chapter 126). *Comparing substrings* in DP or divide-and-conquer algorithms, and *2D pattern matching* with hashes of rows and then columns.

## Theory of string matching

The algorithms above are linear, and their sections sketch why. This section proves the facts an interviewer asks about: why the prefix function's fallback chain enumerates every border and why the computation makes at most $2n$ comparisons; the periodicity lemma of Fine and Wilf, which underlies most string-periodicity questions; why the Z-function is linear; how a matcher can skip most of the text, and what lower bounds limit any matcher; and the size bound of a compressed trie.

### Borders, the prefix function and its cost

A **border** of a string $s$ is a proper prefix that is also a suffix. **Lemma.** The borders of $s$ are exactly $\pi(n-1)$, $\pi(\pi(n-1)-1)$, and so on, the chain obtained by repeatedly taking the longest border of the previous border. *Proof.* Let $b$ be the longest border. Any shorter border $c$ is a prefix of $s$ shorter than $b$, hence a prefix of $b$, and a suffix of $s$ shorter than $b$, hence a suffix of $b$: $c$ is a border of $b$. So the borders of $s$ are $b$ together with the borders of $b$, and induction gives the chain. $\square$ This is why the computation of $\pi(i)$ falls back from $k=\pi(i-1)$ to $\pi(k-1)$: it tries the borders of $s[0..i-1]$ from longest to shortest, looking for one that can be extended by $s_i$, and the lemma guarantees that it misses none.

**Cost.** Use $k$, the current border length, as a potential. Each step of the outer loop increases $k$ by at most one (one successful comparison), and each fallback decreases $k$ by at least one; since $k\ge0$, the total number of fallbacks over the whole run is at most the total number of increases, at most $n-1$. Every comparison either ends an iteration (at most $n-1$ of those) or precedes a fallback, so the prefix function makes fewer than $2n$ character comparisons. The same argument bounds KMP matching on a text of length $n$ by $2n$ comparisons. The bound is attained up to lower-order terms by $a^{n-1}b$: the final $b$ falls back through every border $a^{n-2},\dots,a$.

**Periods and borders.** An integer $p$ is a **period** of $s$ if $s_i=s_{i+p}$ for all valid $i$; $p$ is a period exactly when $s$ has a border of length $n-p$. So the smallest period is $n-\pi(n-1)$, and the "repeated substring pattern" test of the earlier section is the statement that a string is a power of a shorter string exactly when its smallest period divides $n$.

**The periodicity lemma (Fine and Wilf, 1965).** If $p$ and $q$ are periods of $s$ and $n\ge p+q-\gcd(p,q)$, then $\gcd(p,q)$ is a period. *Proof sketch.* Assume $p>q$. For positions where both $i+p$ and $i+p-q$ stay inside the string (or $i-q\ge0$), $s_i=s_{i+p}=s_{i+p-q}$ or $s_i=s_{i-q}=s_{i-q+p}$, so $p-q$ is a period of a long enough string; this is one step of Euclid's algorithm on $(p,q)$, and repeating it reaches $\gcd(p,q)$, with the length condition ensuring that every step has enough overlap. The bound is tight: for every pair there is a string of length $p+q-\gcd(p,q)-1$ with periods $p$ and $q$ but not $\gcd(p,q)$, such as `aba` for periods 2 and 3. The lemma is the reason that two occurrences of a pattern that overlap by more than half must be at a distance equal to a multiple of the pattern's smallest period, which is used in linear-time matching algorithms with constant extra space and in "find all repetitions" problems.

```python
import itertools, math, random

def t122_prefix_function(s, counter):
    pi = [0] * len(s)
    for i in range(1, len(s)):
        k = pi[i - 1]
        while True:
            counter[0] += 1
            if s[i] == s[k]:
                k += 1
                break
            if k == 0:
                break
            k = pi[k - 1]                  # fall back to the next shorter border
        pi[i] = k
    return pi

def t122_borders_brute(s):
    return [b for b in range(1, len(s)) if s[:b] == s[-b:]]

def t122_borders_chain(pi):
    chain, b = [], pi[-1] if pi else 0
    while b:
        chain.append(b); b = pi[b - 1]
    return sorted(chain)

t122_rng = random.Random(122)
for _ in range(2000):
    s = ''.join(t122_rng.choice('ab') for _ in range(t122_rng.randint(1, 14)))
    assert t122_borders_chain(t122_prefix_function(s, [0])) == t122_borders_brute(s)
t122_fib = ['b', 'a']
while len(t122_fib[-1]) < 100_000:
    t122_fib.append(t122_fib[-1] + t122_fib[-2])
for t122_name, t122_s in (('a^n', 'a' * 100_000), ('a^n b', 'a' * 99_999 + 'b'),
                          ('Fibonacci word', t122_fib[-1][:100_000]),
                          ('random binary', ''.join(t122_rng.choice('ab') for _ in range(100_000)))):
    counter = [0]
    t122_prefix_function(t122_s, counter)
    print(f'{t122_name:15s}: {counter[0]:,} character comparisons for n = {len(t122_s):,} ({counter[0] / len(t122_s):.3f} n; bound 2n)')
def t122_has_period(s, p):
    return all(s[i] == s[i + p] for i in range(len(s) - p))

t122_tight = {}
for n in range(1, 13):
    for s in map(''.join, itertools.product('ab', repeat=n)):
        periods = [p for p in range(1, n + 1) if t122_has_period(s, p)]
        for p, q in itertools.combinations(periods, 2):
            g = math.gcd(p, q)
            if n >= p + q - g:
                assert t122_has_period(s, g)                    # Fine and Wilf
            elif not t122_has_period(s, g) and n == p + q - g - 1:
                t122_tight.setdefault((p, q), s)
print('Fine-Wilf holds for every binary string up to length 12; strings of length p + q - gcd - 1 '
      'without period gcd, e.g.:', dict(list(t122_tight.items())[:3]))
```

The fallback chain equals the set of borders found by brute force on 2,000 random strings. On strings of length 100,000, the prefix function made $1.000n$ comparisons on $a^n$, $2.000n$ on $a^{n-1}b$ (the worst case), $1.000n$ on a Fibonacci word and $1.351n$ on random binary text, always within the bound $2n$. The periodicity lemma holds for every binary string of length up to 12, and the search finds strings one character too short for it that lack the gcd period, such as `aabaa` (periods 3 and 4, not 1).

### The Z-function is linear

The Z-algorithm keeps the segment $[l,r)$ with the largest $r$ that matches a prefix of $s$. For $i< r$, position $i$ lies inside a copy of $s[0..r-l)$, so $z(i)\ge\min(r-i,z(i-l))$, and if $z(i-l)< r-i$ this is exact: the mismatch that ended $z(i-l)$ appears at the same offset inside the copy. Only when the copy extends to $r$ does the algorithm compare characters beyond $r$. Each successful comparison beyond $r$ increases $r$, which never decreases and never exceeds $n$, so there are at most $n$ successful comparisons in total, plus at most one failing comparison per position: at most $2n$.

### Skipping text: Horspool and Boyer–Moore

KMP reads every text character at least once. Matchers that compare the pattern from its *right* end can skip text. **Horspool's algorithm** (1980), a simplification of Boyer and Moore's (1977), aligns the pattern with a window of the text, compares from the right, and then shifts the window by the distance from the last occurrence of the window's last text character in the pattern (excluding the pattern's final position) to the pattern's end, or by the full length $m$ if it does not occur. With an alphabet of size $\sigma$ and random text, most windows are rejected after one comparison and shifted by about $\min(m,\sigma)$, so the cost is roughly $n/\min(m,\sigma)$ comparisons: sublinear, and better for longer patterns until the alphabet limits the shift. The worst case is $\Theta(nm)$, for example the text $a^n$ and the pattern $ba^{m-1}$, where each window is compared almost fully and shifted by one. Boyer–Moore adds the "good suffix" rule and, with Galil's refinement, guarantees $O(n+m)$ in the worst case.

There are lower bounds for every matcher. In the worst case, some text must be examined almost entirely: Rivest (1977) showed that any algorithm examines at least $n-m+1$ text characters on some inputs. On average, for random text over an alphabet of size $\sigma$, any algorithm must examine $\Omega\big(\frac nm\log_\sigma m\big)$ characters (Yao, 1979), and the Backward DAWG Matching family of algorithms attains this bound. Horspool's $n/\min(m,\sigma)$ is close to it for moderate $m$.

```python
def t122_horspool(text, pattern, counter):
    m, n = len(pattern), len(text)
    shift = {c: m - 1 - i for i, c in enumerate(pattern[:-1])}    # distance from the last occurrence to the end
    hits, i = [], 0
    while i + m <= n:
        j = m - 1
        while j >= 0:
            counter[0] += 1
            if text[i + j] != pattern[j]:
                break
            j -= 1
        if j < 0:
            hits.append(i)
        i += shift.get(text[i + m - 1], m)
    return hits

def t122_kmp_count(text, pattern, counter):
    pi, k, hits = t122_prefix_function(pattern, [0]), 0, []
    for i, c in enumerate(text):
        while True:
            counter[0] += 1
            if c == pattern[k]:
                k += 1
                break
            if k == 0:
                break
            k = pi[k - 1]
        if k == len(pattern):
            hits.append(i - k + 1); k = pi[k - 1]
    return hits

t122_text = ''.join(t122_rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(200_000))
for t122_m in (4, 16, 64):
    start = t122_rng.randrange(len(t122_text) - t122_m)
    pattern = t122_text[start:start + t122_m]
    ch, ck = [0], [0]
    assert t122_horspool(t122_text, pattern, ch) == t122_kmp_count(t122_text, pattern, ck)
    print(f'm={t122_m:2d}: Horspool {ch[0] / len(t122_text):.3f} comparisons per text character, KMP {ck[0] / len(t122_text):.3f}')
ch = [0]
t122_horspool('a' * 20_000, 'b' + 'a' * 49, ch)
print(f'Horspool worst case, text a^n and pattern b a^49: {ch[0] / 20_000:.1f} comparisons per character')
```

Horspool and KMP report the same occurrences. On random text over 26 letters, Horspool made 0.277, 0.086 and 0.041 comparisons per text character for patterns of length 4, 16 and 64, while KMP made about 1.04 regardless of $m$; the gain from 16 to 64 is smaller than four because the shift is limited by the alphabet. On the adversarial input, Horspool made 49.9 comparisons per character, the $\Theta(m)$ factor of its worst case.

### The size of a compressed trie

A trie of $k$ words can have as many nodes as the total length of the words. A compressed trie (radix tree) merges every chain of single-child nodes into one edge labelled by a string. With an end marker appended to each word, no word is a prefix of another, so the $k$ words end at exactly $k$ leaves, and every internal node has at least two children. A rooted tree with $k$ leaves in which every internal node has at least two children has at most $k-1$ internal nodes (each internal node merges at least two subtrees, reducing the number of separate subtrees by at least one), so the compressed trie has at most $2k-1$ nodes, independent of the word lengths. Edge labels are stored as index ranges into the original words, so the total space is $O(k)$ plus the words themselves. Applied to the $n$ suffixes of a string, this is why a suffix tree has $O(n)$ nodes although the suffixes have total length $\Theta(n^2)$ (Chapter 126).

```python
def t122_radix_nodes(words):
    """Number of nodes of the compressed trie (radix tree) of a set of words with end markers."""
    def count(group):
        if len(group) == 1:
            return 1                                   # a single remaining suffix is one leaf
        by_first = {}
        for w in group:
            by_first.setdefault(w[0], []).append(w[1:])
        if len(by_first) == 1:                        # single child: compress the edge
            return count(next(iter(by_first.values())))
        return 1 + sum(count(g) for g in by_first.values())
    return count([w + '$' for w in set(words)])

for _ in range(300):
    words = [''.join(t122_rng.choice('ab') for _ in range(t122_rng.randint(0, 8))) for _ in range(t122_rng.randint(1, 30))]
    k = len(set(words))
    assert t122_radix_nodes(words) <= 2 * k - 1
print('compressed tries have at most 2k - 1 nodes for k words (300 random sets)')
```

The compressed tries of 300 random sets of binary words have at most $2k-1$ nodes each.

## Implementation laboratory

The laboratory implements the chapter's tools and checks them against direct methods: the trie operations against set and list operations, the binary trie against all pairs, the prefix function and Z-function against their definitions, KMP and Z matching and Rabin–Karp against `str.find` loops, and it measures the collision rate of a deliberately weak rolling hash.

```python
import random, itertools
from collections import Counter

rng = random.Random(122)

class TrieNode:
    __slots__ = ("children", "end", "count")
    def __init__(self):
        self.children, self.end, self.count = {}, False, 0

class Trie:
    def __init__(self):
        self.root = TrieNode()
    def insert(self, w):
        node = self.root
        path = [node]
        for ch in w:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
            path.append(node)
        if node.end:
            return
        node.end = True
        for node in path:
            node.count += 1
    def _walk(self, s):
        node = self.root
        for ch in s:
            node = node.children.get(ch)
            if node is None:
                return None
        return node
    def search(self, w):
        node = self._walk(w); return bool(node and node.end)
    def count_prefix(self, p):
        node = self._walk(p); return node.count if node else 0
    def words_with_prefix(self, p):
        node, out = self._walk(p), []
        def dfs(n, acc):
            if n.end:
                out.append(acc)
            for ch in sorted(n.children):
                dfs(n.children[ch], acc + ch)
        if node:
            dfs(node, p)
        return out
    def match(self, pattern):                       # '.' matches any character
        def go(node, i):
            if i == len(pattern):
                return node.end
            if pattern[i] == ".":
                return any(go(c, i + 1) for c in node.children.values())
            nxt = node.children.get(pattern[i])
            return nxt is not None and go(nxt, i + 1)
        return go(self.root, 0)

words = ["".join(rng.choice("abc") for _ in range(rng.randint(1, 5))) for _ in range(200)]
t = Trie()
for w in words:
    t.insert(w)
ws = set(words)
for _ in range(500):
    q = "".join(rng.choice("abc") for _ in range(rng.randint(0, 5)))
    assert t.search(q) == (q in ws)
    assert t.count_prefix(q) == sum(w.startswith(q) for w in ws)
    assert t.words_with_prefix(q) == sorted(w for w in ws if w.startswith(q))
    pat = "".join(rng.choice("abc.") for _ in range(rng.randint(1, 4)))
    assert t.match(pat) == any(len(w) == len(pat) and all(p in (".", c) for p, c in zip(pat, w)) for w in ws)

def replace_words(roots, sentence):
    rt = Trie()
    for r in roots:
        rt.insert(r)
    out = []
    for w in sentence.split():
        node, prefix = rt.root, ""
        for ch in w:
            node = node.children.get(ch)
            if node is None:
                break
            prefix += ch
            if node.end:
                break
        out.append(prefix if node is not None and node.end else w)
    return " ".join(out)
assert replace_words(["cat", "bat", "rat"], "the cattle was rattled by the battery") == "the cat was rat by the bat"

def find_words(board, words):
    root = {}
    for w in words:
        node = root
        for ch in w:
            node = node.setdefault(ch, {})
        node["$"] = w
    m, n, found = len(board), len(board[0]), []
    def dfs(r, c, parent):
        ch = board[r][c]; node = parent[ch]
        if "$" in node:
            found.append(node.pop("$"))
        board[r][c] = "#"
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < m and 0 <= cc < n and board[rr][cc] in node:
                dfs(rr, cc, node)
        board[r][c] = ch
        if not node:
            parent.pop(ch)                        # prune exhausted branch
    for r in range(m):
        for c in range(n):
            if board[r][c] in root:
                dfs(r, c, root)
    return sorted(found)
board = [list("oaan"), list("etae"), list("ihkr"), list("iflv")]
assert find_words(board, ["oath", "pea", "eat", "rain"]) == ["eat", "oath"]

def max_xor(nums, bits=16):
    root = {}
    for x in nums:
        node = root
        for b in range(bits - 1, -1, -1):
            node = node.setdefault(x >> b & 1, {})
    best = 0
    for x in nums:
        node, val = root, 0
        for b in range(bits - 1, -1, -1):
            want = 1 - (x >> b & 1)
            if want in node:
                val |= 1 << b; node = node[want]
            else:
                node = node[1 - want]
        best = max(best, val)
    return best
for _ in range(300):
    nums = [rng.randint(0, 1000) for _ in range(rng.randint(1, 12))]
    assert max_xor(nums) == max(a ^ b for a in nums for b in nums)

# Palindromes by expansion.
def longest_palindrome(s):
    best = ""
    for center in range(2 * len(s) - 1):
        l, r = center // 2, center // 2 + center % 2
        while l >= 0 and r < len(s) and s[l] == s[r]:
            l -= 1; r += 1
        if r - l - 1 > len(best):
            best = s[l + 1:r]
    return best
def count_palindromes(s):
    total = 0
    for center in range(2 * len(s) - 1):
        l, r = center // 2, center // 2 + center % 2
        while l >= 0 and r < len(s) and s[l] == s[r]:
            total += 1; l -= 1; r += 1
    return total
def valid_palindrome_one_deletion(s):
    def is_pal(i, j):
        return all(s[i + k] == s[j - k] for k in range((j - i + 1) // 2))
    i, j = 0, len(s) - 1
    while i < j:
        if s[i] != s[j]:
            return is_pal(i + 1, j) or is_pal(i, j - 1)
        i += 1; j -= 1
    return True
for _ in range(500):
    s = "".join(rng.choice("ab") for _ in range(rng.randint(0, 10)))
    subs = [s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1)]
    pals = [x for x in subs if x == x[::-1]]
    assert len(longest_palindrome(s)) == max(map(len, pals), default=0) and longest_palindrome(s) == longest_palindrome(s)[::-1]
    assert count_palindromes(s) == len(pals)
    assert valid_palindrome_one_deletion(s) == (s == s[::-1] or any((s[:k] + s[k + 1:]) == (s[:k] + s[k + 1:])[::-1] for k in range(len(s))))

# Prefix function, Z-function, and matching.
def prefix_function(s):
    pi = [0] * len(s)
    for i in range(1, len(s)):
        k = pi[i - 1]
        while k and s[i] != s[k]:
            k = pi[k - 1]
        if s[i] == s[k]:
            k += 1
        pi[i] = k
    return pi
def z_function(s):
    n = len(s); z = [0] * n; l = r = 0
    for i in range(1, n):
        if i < r:
            z[i] = min(r - i, z[i - l])
        while i + z[i] < n and s[z[i]] == s[i + z[i]]:
            z[i] += 1
        if i + z[i] > r:
            l, r = i, i + z[i]
    return z
def kmp_search(t, p):
    if not p:
        return list(range(len(t) + 1))
    pi, out, k = prefix_function(p), [], 0
    for i, ch in enumerate(t):
        while k and ch != p[k]:
            k = pi[k - 1]
        if ch == p[k]:
            k += 1
        if k == len(p):
            out.append(i - len(p) + 1); k = pi[k - 1]
    return out
def z_search(t, p):
    if not p:
        return list(range(len(t) + 1))
    z = z_function([*p, object(), *t])
    return [i - len(p) - 1 for i in range(len(p) + 1, len(z)) if z[i] == len(p)]

for text, pattern in (("aaaaa", "aaa"), ("", ""), ("abc", ""), ("\x00a\x00", "\x00")):
    assert z_search(text, pattern) == kmp_search(text, pattern)
def naive_search(t, p):
    return [i for i in range(len(t) - len(p) + 1) if t[i:i + len(p)] == p]

for _ in range(800):
    s = "".join(rng.choice("ab") for _ in range(rng.randint(1, 12)))
    assert prefix_function(s) == [max((k for k in range(i + 1) if s[:k] == s[i + 1 - k:i + 1] and k <= i), default=0) for i in range(len(s))]
    assert z_function(s)[1:] == [next(k for k in range(len(s) - i + 1) if k == len(s) - i or s[k] != s[i + k]) for i in range(1, len(s))]
    t_ = "".join(rng.choice("ab") for _ in range(rng.randint(0, 20))); p = "".join(rng.choice("ab") for _ in range(rng.randint(1, 4)))
    assert kmp_search(t_, p) == z_search(t_, p) == naive_search(t_, p)
assert prefix_function("abacaba") == [0, 0, 1, 0, 1, 2, 3]

def repeated_pattern(s):
    l = len(s) - prefix_function(s)[-1]
    return l < len(s) and len(s) % l == 0
def shortest_palindrome(s):
    k = prefix_function(s + "#" + s[::-1])[-1]
    return s[k:][::-1] + s
for _ in range(500):
    s = "".join(rng.choice("ab") for _ in range(rng.randint(1, 10)))
    assert repeated_pattern(s) == any(len(s) % L == 0 and s[:L] * (len(s) // L) == s for L in range(1, len(s)))
    sp = shortest_palindrome(s)
    assert sp == sp[::-1] and sp.endswith(s)
    assert len(sp) == min(len(x + s) for x in (s[i:][::-1] for i in range(len(s) + 1)) if (x + s) == (x + s)[::-1])

# Rolling hash: Rabin-Karp with verification, and longest duplicate substring by binary search.
MOD = (1 << 61) - 1
BASE = rng.randrange(256, MOD - 1)
def prefix_hashes(s):
    H, P = [0], [1]
    for ch in s:
        H.append((H[-1] * BASE + ord(ch)) % MOD); P.append(P[-1] * BASE % MOD)
    return H, P
def sub_hash(H, P, l, r):
    return (H[r] - H[l] * P[r - l]) % MOD
def rabin_karp(t, p):
    if len(p) > len(t):
        return []
    H, P = prefix_hashes(t); hp = prefix_hashes(p)[0][-1]
    return [i for i in range(len(t) - len(p) + 1) if sub_hash(H, P, i, i + len(p)) == hp and t[i:i + len(p)] == p]
def longest_dup_substring(s):
    H, P = prefix_hashes(s)
    def find(L):
        seen = {}
        for i in range(len(s) - L + 1):
            h = sub_hash(H, P, i, i + L)
            if h in seen and s[seen[h]:seen[h] + L] == s[i:i + L]:
                return i
            seen.setdefault(h, i)
        return -1
    lo, hi, best = 1, len(s) - 1, ""
    while lo <= hi:
        mid = (lo + hi) // 2; i = find(mid)
        if i >= 0:
            best, lo = s[i:i + mid], mid + 1
        else:
            hi = mid - 1
    return best
for _ in range(400):
    t_ = "".join(rng.choice("abc") for _ in range(rng.randint(0, 25))); p = "".join(rng.choice("abc") for _ in range(rng.randint(1, 3)))
    assert rabin_karp(t_, p) == naive_search(t_, p)
    s = "".join(rng.choice("ab") for _ in range(rng.randint(1, 14)))
    dups = [s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1) if s.find(s[i:j], i + 1) != -1]
    assert len(longest_dup_substring(s)) == max(map(len, dups), default=0)

# Collisions of a weak hash (small modulus) versus the 61-bit Mersenne modulus, on random distinct strings.
def collisions(mod, n=20_000, L=12):
    base = rng.randrange(256, mod - 1); seen = {}; coll = 0
    strings = {"".join(rng.choice("abcdefgh") for _ in range(L)) for _ in range(n)}
    for s_ in strings:
        h = 0
        for ch in s_:
            h = (h * base + ord(ch)) % mod
        coll += h in seen; seen[h] = s_
    return coll, len(strings)
for mod in [10_007, 1_000_003, MOD]:
    c, total = collisions(mod)
    print(f"modulus {mod:>22,}: {c:5d} colliding hashes among {total} distinct strings")

# Encode/decode list of strings with length prefixes.
def encode(strs):
    return "".join(f"{len(x)}#{x}" for x in strs)
def decode(s):
    out, i = [], 0
    while i < len(s):
        j = s.index("#", i); L = int(s[i:j]); out.append(s[j + 1:j + 1 + L]); i = j + 1 + L
    return out
for _ in range(300):
    strs = ["".join(rng.choice("a#1 ") for _ in range(rng.randint(0, 5))) for _ in range(rng.randint(0, 5))]
    assert decode(encode(strs)) == strs
print("trie, palindrome, prefix-function, Z-function and hashing checks pass")
```

In the recorded run all checks pass: the trie's search, prefix counts, ordered completions and wildcard matching agree with direct computations over the word list; replace-words and the trie-driven grid search reproduce the standard examples; the binary trie finds the maximum pairwise XOR; expansion around centres finds the longest palindromic substring and counts all palindromic substrings correctly; the one-deletion palindrome test agrees with trying every deletion; the prefix and Z-functions agree with their definitions, KMP and Z matching agree with naive search, the repeated-pattern and shortest-palindrome constructions are verified against brute force; Rabin–Karp with verification agrees with naive search, and binary search with hashing finds the longest duplicate substring. The collision experiment prints, for about 20,000 distinct random strings, thousands of colliding hashes with modulus 10,007 (more strings than hash values), a few hundred with $10^6+3$ (in line with the birthday bound $\binom{n}{2}/M\approx200$), and none with the 61-bit Mersenne modulus; the encoding with length prefixes round-trips strings that contain the delimiter.

## Interview questions with model answers

**"When would you use a trie instead of a hash set?"** For prefix queries (does any word start with this prefix, list or count words with a prefix), for searching many words simultaneously in a grid or a text, and for incremental character-by-character matching; a hash set answers only exact membership.

**"What does the prefix function compute, and why is it linear?"** For each position, the length of the longest proper prefix that is also a suffix of the prefix ending there; linear because the current length increases by at most one per character and each fallback decreases it.

**"How do you make rolling-hash comparisons reliable?"** A large prime modulus (such as $2^{61}-1$) or two moduli, a randomly chosen base, and verification of hash matches by direct comparison when false positives are unacceptable; the collision probability per comparison is at most about $L/M$.

**"How do you find the maximum XOR of two numbers in an array?"** Insert numbers into a binary trie from the most significant bit and, for each number, greedily follow the opposite bit; $O(nB)$.

**"How do you encode a list of arbitrary strings into one string?"** Prefix each with its length and a delimiter; decoding reads the length first, so the content may contain any characters.

## Hard interview questions with worked answers

**Q1. "Given a list of unique words, find all pairs $(i,j)$ such that `words[i] + words[j]` is a palindrome."** Brute force is $O(n^2L)$. With a hash map from each word's reverse to its index: for each word and each split into prefix and suffix, if the prefix is a palindrome and the reverse of the suffix is a word $j$, then `words[j] + words[i]` is a palindrome; if the suffix is a palindrome and the reverse of the prefix is a word $j$, then `words[i] + words[j]` is. Care is needed with the empty split to avoid duplicates. $O(nL^2)$.

**Q2. "Find the length of the longest prefix of a string that is also a suffix but not the whole string, for every prefix, and use it to count occurrences of each prefix in the string."** That is the prefix function. Occurrences: every position $i$ contributes an occurrence of the prefix of length $\pi[i]$, and of all its borders; accumulate counts from longer to shorter lengths via $\text{cnt}[\pi[k-1]]\mathrel{+}=\text{cnt}[k]$, then add one for each prefix itself: $O(n)$.

**Q3. "Search for a pattern in a text stream arriving character by character, with memory independent of the text length."** KMP needs only the pattern's prefix function and the current matched length $k$: $O(m)$ memory and $O(1)$ amortized per character; Rabin–Karp needs a window buffer of length $m$ for verification.

## Exercises

**Exercise 122.1.** Compute the prefix function of `"aabaaab"` by hand and list all its borders.

*Solution.* $\pi=[0,1,0,1,2,2,3]$. The borders of the whole string, following the chain from $\pi[6]=3$: `aab` (length 3), then $\pi[2]=0$: none shorter. So the only proper border is `aab`.

**Exercise 122.2.** Implement a trie with deletion that removes nodes no longer used.

*Solution.* Walk the path recording nodes; unset the end marker of the last node (if the word exists); then, from the deepest node upwards, delete a child entry when the child is not an end and has no children.

```python
def delete(trie, w):
    path, node = [trie.root], trie.root
    for ch in w:
        node = node.children.get(ch)
        if node is None:
            return False
        path.append(node)
    if not node.end:
        return False
    node.end = False
    for n in path:
        n.count -= 1
    for i in range(len(w) - 1, -1, -1):
        child = path[i + 1]
        if child.end or child.children:
            break
        del path[i].children[w[i]]
    return True
t2 = Trie()
for w in ["app", "apple", "apt"]:
    t2.insert(w)
assert delete(t2, "apple") and not t2.search("apple") and t2.search("app") and t2.count_prefix("ap") == 2
assert "l" not in t2._walk("app").children

prefix_deletion = Trie()
for word in ("app", "apple", "apt", "app"):
    prefix_deletion.insert(word)
assert prefix_deletion.count_prefix("ap") == 3
assert prefix_deletion.count_prefix("") == 3
assert delete(prefix_deletion, "app")
assert not prefix_deletion.search("app")
assert prefix_deletion.search("apple") and prefix_deletion.count_prefix("app") == 1
assert not delete(prefix_deletion, "ap")
assert delete(prefix_deletion, "apple")
assert prefix_deletion.count_prefix("ap") == prefix_deletion.count_prefix("") == 1
assert prefix_deletion.search("apt") and prefix_deletion._walk("app") is None
```

**Exercise 122.3.** Why does binary search on the length work for the longest duplicate substring?

*Solution.* If a substring of length $L$ occurs twice, its prefixes of every length $L'< L$ also occur twice (at the same two starting positions), so the predicate "a duplicate of length $L$ exists" is monotone (true up to the answer, false after), and binary search finds the largest true $L$.

**Exercise 122.4.** Find the longest palindromic substring by expanding around centres, and count the palindromic substrings with the same scan.

*Solution.* There are $2n-1$ centres (each character and each gap). From each, expand while the characters on both sides match; each successful expansion is one palindromic substring, and the longest expansion gives the candidate for that centre. $O(n^2)$ time and $O(1)$ memory; Manacher's algorithm (Chapter 126) gives $O(n)$.

```python
import random

def palindromes(s):
    best, count = "", 0
    for c in range(2 * len(s) - 1):
        l, r_ = c // 2, c // 2 + c % 2
        while l >= 0 and r_ < len(s) and s[l] == s[r_]:
            count += 1
            if r_ - l + 1 > len(best): best = s[l:r_ + 1]
            l -= 1; r_ += 1
    return best, count

rr = random.Random(1224)
for _ in range(300):
    s = "".join(rr.choice("ab") for _ in range(rr.randint(1, 12)))
    subs = [s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1) if s[i:j] == s[i:j][::-1]]
    best, count = palindromes(s)
    assert count == len(subs) and len(best) == max(map(len, subs)) and best == best[::-1]
```

**Exercise 122.5.** Implement `strStr` (first occurrence of a pattern) with the Z-function, and compare with KMP.

*Solution.* Compute the Z-function of `p + sep + t` (a separator absent from both strings); a position whose Z-value equals $|p|$ starts an occurrence. Both methods are $O(n+m)$; the Z-function is often easier to remember, while KMP processes the text as a stream without storing it.

```python
def z_function(s):
    n = len(s); z = [0] * n; l = r_ = 0
    for i in range(1, n):
        if i < r_: z[i] = min(r_ - i, z[i - l])
        while i + z[i] < n and s[z[i]] == s[i + z[i]]: z[i] += 1
        if i + z[i] > r_: l, r_ = i, i + z[i]
    return z
def str_str(t, p):
    if not p: return 0
    z = z_function(p + "\x00" + t)
    return next((i - len(p) - 1 for i in range(len(p) + 1, len(z)) if z[i] == len(p)), -1)
for _ in range(400):
    t = "".join(rr.choice("ab") for _ in range(rr.randint(0, 15))); p = "".join(rr.choice("ab") for _ in range(rr.randint(0, 4)))
    assert str_str(t, p) == t.find(p)
```

**Exercise 122.6.** Find all starting indices of anagrams of $p$ in $s$.

*Solution.* A fixed window of length $|p|$ with a count array of 26 letters and a counter of letters whose counts match; sliding the window changes two counts and updates the match counter in $O(1)$. $O(n)$ with constant alphabet. Comparing two `Counter` objects per window would be $O(n\sigma)$.

```python
from collections import Counter
def find_anagrams(s, p):
    k = len(p)
    if k > len(s): return []
    need = [0] * 26; have = [0] * 26
    for ch in p: need[ord(ch) - 97] += 1
    matches = sum(1 for c in range(26) if need[c] == 0); out = []
    def bump(c, d):
        nonlocal matches
        if have[c] == need[c]: matches -= 1
        have[c] += d
        if have[c] == need[c]: matches += 1
    for i, ch in enumerate(s):
        bump(ord(ch) - 97, 1)
        if i >= k: bump(ord(s[i - k]) - 97, -1)
        if i >= k - 1 and matches == 26: out.append(i - k + 1)
    return out
for _ in range(400):
    s = "".join(rr.choice("abc") for _ in range(rr.randint(0, 15))); p = "".join(rr.choice("abc") for _ in range(rr.randint(1, 4)))
    assert find_anagrams(s, p) == [i for i in range(len(s) - len(p) + 1) if Counter(s[i:i + len(p)]) == Counter(p)]
```

**Exercise 122.7.** Encode a list of arbitrary strings (which may contain any characters, including delimiters) into one string and decode it back.

*Solution.* Length-prefix each string: write its length, a separator, then the string. Decoding reads digits up to the separator, then exactly that many characters, so the content is never scanned for delimiters and can contain anything. Escaping is the alternative, but it is easier to get wrong.

```python
def encode(strs): return "".join(f"{len(s)}#{s}" for s in strs)
def decode(blob):
    out, i = [], 0
    while i < len(blob):
        j = blob.index("#", i); n = int(blob[i:j]); out.append(blob[j + 1:j + 1 + n]); i = j + 1 + n
    return out
for _ in range(300):
    strs = ["".join(rr.choice("a#1 ") for _ in range(rr.randint(0, 5))) for _ in range(rr.randint(0, 5))]
    assert decode(encode(strs)) == strs
```

**Exercise 122.8.** Given a dictionary and a sentence, replace each word by the shortest dictionary root that is a prefix of it. Why does the trie walk stop at the first end marker?

*Solution.* Insert the roots into a trie; for each word, walk the trie along its letters and stop at the first node marked as the end of a root, which is the shortest root that is a prefix; if the walk falls off the trie first, keep the word. Stopping at the first marker is correct because markers are met in order of increasing length along the walk. $O(\text{total length})$.

```python
def replace_words(roots, sentence):
    trie = {}
    for w in roots:
        node = trie
        for ch in w: node = node.setdefault(ch, {})
        node["$"] = True
    out = []
    for word in sentence.split():
        node, prefix = trie, ""
        for ch in word:
            if "$" in node or ch not in node: break
            node = node[ch]; prefix += ch
        out.append(prefix if "$" in node else word)
    return " ".join(out)
assert replace_words(["cat", "bat", "rat"], "the cattle was rattled by the battery") == "the cat was rat by the bat"
for _ in range(300):
    roots = list({"".join(rr.choice("ab") for _ in range(rr.randint(1, 3))) for _ in range(rr.randint(1, 4))})
    words = ["".join(rr.choice("ab") for _ in range(rr.randint(1, 5))) for _ in range(4)]
    want = " ".join(min([r_ for r_ in roots if w.startswith(r_)], key=len, default=w) for w in words)
    assert replace_words(roots, " ".join(words)) == want
```

## Fundamentals and follow-up

### Tries and terminal markers

**Fundamentals.** A trie contains the word `cat`. Does a path for prefix `ca` establish that `ca` is a stored word?

**Follow-up.** Store `an`, `ant` and `and`. Describe the nodes to visit when enumerating words with prefix `an`.

### Worked solutions

**Fundamentals.** The path establishes a prefix. A terminal marker at its endpoint is needed for exact membership.

**Follow-up.** Follow edges `a` and `n`. Emit `an` because that node is terminal. Traverse its descendants and emit `ant` and `and` at their terminal nodes. The prefix lookup takes one edge per prefix character and enumeration visits only the relevant subtree.

## Further reading

Donald Knuth, James Morris and Vaughan Pratt, "Fast pattern matching in strings" (SIAM Journal on Computing, 1977). Richard Karp and Michael Rabin, "Efficient randomized pattern-matching algorithms" (IBM Journal of Research and Development, 1987). Dan Gusfield, *Algorithms on Strings, Trees, and Sequences* (1997), chapters 1–3 (the Z-algorithm and exact matching). Edward Fredkin, "Trie memory" (Communications of the ACM, 1960). Maxime Crochemore, Christophe Hancart and Thierry Lecroq, *Algorithms on Strings* (2007). The cp-algorithms.com articles on the prefix function, Z-function and string hashing (including the analysis of collision probabilities).

**Primary course material (Appendix G).** [G04: Competitive Programmer's Handbook](source:G04).
