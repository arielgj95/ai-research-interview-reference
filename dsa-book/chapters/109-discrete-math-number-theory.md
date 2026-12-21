# Discrete mathematics and number theory for coding interviews

How many routes through a grid avoid a blocked square? One approach is to list the routes. A counting argument can be easier once you know how to separate routes that use the square from those that avoid it.

This chapter develops that habit of turning a question into a precise choice or count. Start with small cases and write down which outcomes are distinct. Then choose a formula or recurrence and check the boundary cases before trusting it on a larger input.

## Counting

**Sum and product rules.** If a choice is made from one of two disjoint sets, the number of options is the sum of their sizes; if two independent choices are made in sequence, it is the product. A password of 8 characters from 62 symbols has $62^8$ possibilities.

**Permutations and combinations.** The number of orderings of $n$ distinct objects is $n!$; of ordered selections of $k$ from $n$ is $n!/(n-k)!$; of unordered selections is the **binomial coefficient**

```math
\binom nk=\frac{n!}{k!\thinspace (n-k)!}.
```

**Pascal's rule** $\binom nk=\binom{n-1}{k-1}+\binom{n-1}{k}$ (the $n$-th object is either chosen or not) gives a dynamic-programming table that avoids large factorials; it is how binomial coefficients are computed when no modulus is involved and $n$ is moderate. Symmetry $\binom nk=\binom n{n-k}$ and the row sum $\sum_k\binom nk=2^n$ (the number of subsets) are frequently used. The **binomial theorem** $(x+y)^n=\sum_k\binom nk x^ky^{n-k}$ underlies many identities.

**Lattice paths.** The number of monotone paths from $(0,0)$ to $(m,n)$ moving right or up is $\binom{m+n}{m}$: a path is a sequence of $m+n$ moves of which $m$ are "right". The grid-paths dynamic program (Chapter 119) computes the same number and generalizes to obstacles.

**Stars and bars.** The number of ways to write $n$ as an ordered sum of $k$ non-negative integers is $\binom{n+k-1}{k-1}$: arrange $n$ stars and $k-1$ bars in a row; the bars split the stars into $k$ groups. With positive integers, $\binom{n-1}{k-1}$.

**Multinomial coefficients.** The number of distinct arrangements of a multiset with counts $n_1,\dots,n_r$ (total $n$) is $\frac{n!}{n_1!\cdots n_r!}$: the number of distinct anagrams of "banana" is $\frac{6!}{1!\thinspace 3!\thinspace 2!}=60$.

**Inclusion–exclusion.** $|A\cup B|=|A|+|B|-|A\cap B|$, and in general

```math
\Big|\bigcup_{i=1}^n A_i\Big|=\sum_{\emptyset\ne S\subseteq\lbrace 1,\dots,n\rbrace}(-1)^{|S|+1}\Big|\bigcap_{i\in S}A_i\Big|.
```

It counts, for example, integers up to $N$ divisible by at least one of a set of primes, or surjections. **Derangements** (permutations with no fixed point) number $D_n=n!\sum_{k=0}^n\frac{(-1)^k}{k!}$, approximately $n!/e$, with the recurrence $D_n=(n-1)(D_{n-1}+D_{n-2})$.

**Catalan numbers** $C_n=\frac1{n+1}\binom{2n}n$ (1, 1, 2, 5, 14, 42, ...) count balanced parenthesizations of $n$ pairs, binary trees with $n$ nodes, monotone lattice paths that do not cross the diagonal, triangulations of a convex polygon with $n+2$ vertices, and the number of structurally distinct binary search trees on $n$ keys. They satisfy $C_{n+1}=\sum_{i=0}^nC_iC_{n-i}$ (choose the root's split), a recurrence that appears directly as a dynamic program in "unique binary search trees".

**Counting via bijections.** Many counting problems are solved by finding a one-to-one correspondence with a set that is easy to count, as stars and bars does. When stuck, compute the answer for small $n$ by brute force and look up the sequence (the Online Encyclopedia of Integer Sequences): a useful preparation trick, not available in interviews, but the first few values often suggest a known formula.

### Count grid paths that avoid one square

Start at $(0,0)$ and finish at $(3,2)$. Each move goes one square right or one square up. The square $(1,1)$ is blocked. Every path to the finish uses three right moves and two up moves. Choosing the two positions for the up moves among five gives $\binom{5}{2}=5\cdot4/2=10$ unrestricted paths.

Now count the paths that touch the blocked square. You can reach $(1,1)$ with right then up or up then right, giving two prefixes. From $(1,1)$ to $(3,2)$ there are two right moves and one up move. The up move can come first, second or third, giving three suffixes. Every blocked route has a unique prefix and suffix at $(1,1)$, and each of the two prefixes can be combined with each of the three suffixes. Thus six routes touch the block. The number that avoids it is $10-6=4$.

For several blocked squares, a route can pass through more than one, so subtracting each count separately can remove a route twice. A table offers another way to count. Fill each square with the number of ways to enter from its left neighbour or the one immediately below it. Set blocked squares to zero and the start to one if it is open.

```python
def paths_around_blocks(width, height, blocked):
    ways = [[0] * (height + 1) for _ in range(width + 1)]
    for x in range(width + 1):
        for y in range(height + 1):
            if (x, y) in blocked:
                continue
            if (x, y) == (0, 0):
                ways[x][y] = 1
            else:
                from_left = ways[x - 1][y] if x else 0
                from_below = ways[x][y - 1] if y else 0
                ways[x][y] = from_left + from_below
    return ways[width][height]

assert paths_around_blocks(3, 2, set()) == 10
assert paths_around_blocks(3, 2, {(1, 1)}) == 4
assert paths_around_blocks(3, 2, {(3, 2)}) == 0
```

## The pigeonhole principle

If $n+1$ objects are placed in $n$ boxes, some box contains at least two. Generalized: if $N$ objects are placed in $k$ boxes, some box holds at least $\lceil N/k\rceil$. Simple as it is, it proves algorithmic facts: an array of $n+1$ integers from $1$ to $n$ must contain a duplicate (the basis of the "find the duplicate number" problem, solved in $O(1)$ space by treating the array as a functional graph and applying Floyd's cycle detection, Chapter 112); among any $n+1$ prefix sums modulo $n$, two are equal, so every array of $n$ integers has a non-empty subarray whose sum is divisible by $n$; the first missing positive integer in an array of length $n$ is at most $n+1$, which bounds the search.

## Divisibility, gcd and Euclid's algorithm

$a$ divides $b$ ($a\mid b$) if $b=ka$ for an integer $k$. The **greatest common divisor** $\gcd(a,b)$ is the largest integer dividing both. **Euclid's algorithm** rests on $\gcd(a,b)=\gcd(b,a\bmod b)$: any common divisor of $a$ and $b$ divides $a-qb=a\bmod b$, and conversely. The second argument decreases strictly, so the algorithm terminates when it reaches 0, with $\gcd(a,0)=a$. It takes $O(\log\min(a,b))$ steps, because every two steps at least halve the larger number (if $b\le a/2$ then $a\bmod b< b\le a/2$; otherwise $a\bmod b=a-b< a/2$); the worst case is consecutive Fibonacci numbers (Lamé's theorem).

The **least common multiple** is $\mathrm{lcm}(a,b)=ab/\gcd(a,b)$; compute `a // gcd(a, b) * b` to keep intermediates small (irrelevant for overflow in Python, but relevant for speed and in other languages).

**Bézout's identity and the extended algorithm.** There are integers $x,y$ with $ax+by=\gcd(a,b)$, found by running Euclid's algorithm backwards: if $bx'+(a\bmod b)y'=g$ and $a\bmod b=a-\lfloor a/b\rfloor b$, then $ay'+b(x'-\lfloor a/b\rfloor y')=g$. Consequences: $ax+by=c$ has integer solutions if and only if $\gcd(a,b)\mid c$; and $a$ has an inverse modulo $m$ if and only if $\gcd(a,m)=1$.

## Modular arithmetic

Problems whose answers are huge ask for them **modulo** a prime, conventionally $p=10^9+7$ (a prime that fits in 32 bits and whose square fits in 64 bits, which matters in languages with fixed-width integers). Addition, subtraction and multiplication commute with reduction: $(a+b)\bmod p=((a\bmod p)+(b\bmod p))\bmod p$, and similarly for $-$ and $\times$. Reduce after every operation. In Python, `%` always returns a non-negative result for a positive modulus, so subtraction needs no adjustment; in C++ or Java, add $p$ before reducing a possibly negative difference.

**Division requires an inverse.** $a/b \bmod p$ means $a\cdot b^{-1}\bmod p$, where $b^{-1}$ satisfies $b\thinspace b^{-1}\equiv1\pmod p$. It exists when $\gcd(b,p)=1$. Two ways to compute it: the extended Euclidean algorithm, or for prime $p$, **Fermat's little theorem**: $b^{p-1}\equiv1\pmod p$ for $p\nmid b$, so $b^{-1}\equiv b^{p-2}$. Python's `pow(b, -1, p)` (Python 3.8+) computes inverses directly.

**Fast exponentiation (binary exponentiation)** computes $a^e\bmod m$ in $O(\log e)$ multiplications: write $e$ in binary; $a^e=\prod_{\text{bit }i\text{ set}}a^{2^i}$; square repeatedly and multiply in the squares whose bits are set. Python's three-argument `pow(a, e, m)` implements it; interviewers may ask for the implementation, which is short and is given in the laboratory. The same idea works for any associative operation, which gives **matrix exponentiation**: the $n$-th Fibonacci number is the top-right entry of $`\begin{pmatrix}1&1\cr 1&0\end{pmatrix}^n`$, computable in $O(\log n)$ $2\times2$ matrix multiplications, and any linear recurrence of order $k$ in $O(k^3\log n)$.

**Binomial coefficients modulo a prime.** Precompute factorials and inverse factorials up to $N$ in $O(N)$: `fact[i] = fact[i-1] * i % p`, then `inv_fact[N] = pow(fact[N], p - 2, p)` and `inv_fact[i-1] = inv_fact[i] * i % p` going down. Then $`\binom nk\equiv\text{fact}[n]\cdot\text{inv\_fact}[k]\cdot\text{inv\_fact}[n-k]`$ in $O(1)$ per query. For $n\ge p$ (rare in interviews), Lucas's theorem reduces to digits in base $p$.

### Practice when two moduli share a factor

A number is 1 modulo 4 and 2 modulo 6. The first condition makes it odd and the second makes it even, so the two congruences are inconsistent. More generally, if $x=a+mu=b+nv$ for integers $u,v$, then $b-a=mu-nv$, which must be divisible by $\gcd(m,n)$. When that condition holds, dividing the second congruence by this common divisor reduces it to one with an invertible multiplier. For example, $x=2$ modulo 4 and $x=6$ modulo 8 are consistent. The second class already lies in the first. The smallest nonnegative representative is 6, and the complete solution is $6+8j$ for any integer $j$. Modulus 1 puts no restriction on $x$.

## Primes and factorization

**Trial division** tests primality of $n$ in $O(\sqrt n)$ by checking divisors up to $\sqrt n$ (a composite has a factor at most its square root). It also factorizes in $O(\sqrt n)$.

**The sieve of Eratosthenes** finds all primes up to $N$: mark multiples of each prime starting from its square (smaller multiples have a smaller prime factor and are already marked). Its cost is $\sum_{p\le\sqrt N}N/p=O(N\log\log N)$, by Mertens' theorem on the sum of reciprocals of primes. A variant stores the **smallest prime factor** of each number, which factorizes any number up to $N$ in $O(\log N)$ divisions afterwards (useful for many factorization queries). A **segmented sieve** finds primes in a range $[L,R]$ with $R$ large by sieving the range with primes up to $\sqrt R$.

**Miller–Rabin** tests primality probabilistically in $O(k\log^3 n)$ for $k$ rounds; with a fixed set of witness bases (the first twelve primes, 2 to 37, suffice for all $n<3.18\times10^{23}$, which covers every 64-bit integer) it is deterministic for 64-bit inputs. It is rarely required in interviews but is the right answer to "how would you test primality of a 64-bit number quickly?"

**Counting divisors.** If $n=\prod p_i^{e_i}$, the number of divisors is $\prod(e_i+1)$ and their sum is $\prod\frac{p_i^{e_i+1}-1}{p_i-1}$. Divisors come in pairs $(d,n/d)$, so enumerating them takes $O(\sqrt n)$.

**Euler's totient** $\varphi(n)$ counts integers in $[1,n]$ coprime to $n$: $\varphi(n)=n\prod_{p\mid n}(1-1/p)$. **Euler's theorem**: $a^{\varphi(m)}\equiv1\pmod m$ for $\gcd(a,m)=1$, generalizing Fermat; it allows reducing huge exponents modulo $\varphi(m)$.

**The Chinese remainder theorem.** If $m_1,\dots,m_k$ are pairwise coprime, the system $x\equiv a_i\pmod{m_i}$ has a unique solution modulo $M=\prod m_i$, constructed as $x=\sum a_iM_iy_i$ with $M_i=M/m_i$ and $y_i=M_i^{-1}\bmod m_i$. It appears in problems about cycles with different periods (when do several periodic events coincide?), and in computing results modulo a composite by working modulo its prime-power factors.

## Probability tools used in algorithms

**Uniform random permutation (Fisher–Yates shuffle).** For $i$ from $n-1$ down to 1, swap element $i$ with a uniformly random element at index $j\in[0,i]$. Each of the $n!$ permutations results with probability $\frac1n\cdot\frac1{n-1}\cdots=\frac1{n!}$. The common bug, choosing $j$ from the whole range $[0,n-1]$ at every step, produces $n^n$ equally likely execution paths, which cannot map uniformly onto $n!$ permutations because $n!$ does not divide $n^n$ for $n\ge3$; some permutations become more likely. The laboratory demonstrates the bias.

**Reservoir sampling** draws $k$ items uniformly from a stream of unknown length in one pass with $O(k)$ memory: keep the first $k$ items; for the $i$-th item ($i>k$, 1-indexed), replace a uniformly random reservoir slot with probability $k/i$. By induction, after $i$ items each has probability $k/i$ of being in the reservoir: item $i$ enters with probability $k/i$; an earlier item, in the reservoir with probability $k/(i-1)$, survives step $i$ with probability $1-\frac ki\cdot\frac1k=\frac{i-1}i$, giving $\frac k{i-1}\cdot\frac{i-1}i=\frac ki$.

**Rejection sampling** generates a uniform distribution from another: to build `rand10()` from `rand7()`, combine two calls into a uniform number in $[1,49]$ (as $7(a-1)+b$), accept it if it is at most 40 and return $1+(x-1)\bmod10$, otherwise retry. Each attempt succeeds with probability $40/49$, so the expected number of `rand7` calls is $2\cdot49/40=2.45$. Discarding is necessary: mapping all 49 values onto 10 outcomes cannot be uniform since 10 does not divide 49.

**Weighted random choice.** To sample index $i$ with probability proportional to $w_i$, build prefix sums and binary-search a uniform number in $[0,\sum w)$: $O(n)$ preprocessing, $O(\log n)$ per sample. The alias method gives $O(1)$ per sample after $O(n)$ preprocessing.

**Expectation by linearity.** The expected number of fixed points of a random permutation is $n\cdot\frac1n=1$, regardless of $n$; the expected number of records (left-to-right maxima) is $H_n\approx\ln n$; the expected number of draws to collect all $n$ coupons is $nH_n$. These come from indicator variables and linearity (Chapter 108), and appear as quick questions at quantitative firms.

**Hashing and the birthday bound.** With $n$ items hashed uniformly into $m$ values, the expected number of colliding pairs is $\binom n2/m$, and a collision becomes likely once $n\approx\sqrt{m}$; with 64-bit hashes, collisions become likely after about $2^{32}$ items. This bounds the reliability of string hashing (Chapter 126).

## Impartial games

In an **impartial game**, both players have the same moves from each position, and the player who cannot move loses (normal play). Positions are **P-positions** (the previous player, who just moved, wins: the player to move loses with optimal play) or **N-positions** (the next player wins). A position is P if every move leads to an N-position, and N if some move leads to a P-position. This recursive definition is a dynamic program over positions, which solves small games directly (for example, "take 1, 3 or 4 stones": compute the win/loss table).

**Nim**: several heaps; a move removes any positive number of objects from one heap. Bouton's theorem: a position is a P-position if and only if the bitwise XOR of the heap sizes is 0. Proof: from XOR 0, any move changes one heap and makes the XOR non-zero; from XOR $s\ne0$, let $b$ be the highest set bit of $s$; some heap $h$ has bit $b$ set, and $h\oplus s< h$, so reducing that heap to $h\oplus s$ makes the XOR 0.

**Sprague–Grundy theory** generalizes this: every position of an impartial game has a Grundy number, the minimum excluded value (mex) of the Grundy numbers of its options; a position is P if and only if its Grundy number is 0; and the Grundy number of a sum of independent games is the XOR of their Grundy numbers. Games like "split a heap into two unequal heaps" or "remove stones under constraints from several piles" reduce to computing Grundy numbers per pile and XOR-ing them.

## Proofs for the toolkit

The sections above state the tools that number-theory and counting problems need. Quantitative interviewers ask for the reasons: why Fermat's little theorem holds, why the Chinese remainder theorem has a unique solution, why Euclid's algorithm is logarithmic, why the Fermat test is not a primality test, where the Catalan formula comes from, and why XOR decides sums of games. This section proves them, adds two counting tools that the earlier sections omit (Burnside's lemma and Möbius inversion), and checks every result by brute force.

### Euclid, Fermat, Euler and the Chinese remainder theorem

**Lamé's theorem.** If Euclid's algorithm on $a>b>0$ takes $k$ division steps, then $a\ge F_{k+2}$ and $b\ge F_{k+1}$, where $F_1=F_2=1$ are the Fibonacci numbers. *Proof by induction on* $`k`$. For $k=1$, $b\ge1=F_2$ and $a>b$ gives $a\ge2=F_3$. For $k>1$, the first step replaces $(a,b)$ by $(b,a\bmod b)$, which takes $k-1$ steps, so by induction $b\ge F_{k+1}$ and $a\bmod b\ge F_k$. Since $a\ge b+(a\bmod b)$ (the quotient is at least 1), $a\ge F_{k+1}+F_k=F_{k+2}$. $\square$ Because $F_{k+1}\ge\varphi^{k-1}$ with $\varphi=(1+\sqrt5)/2$, the number of steps is at most $1+\log_\varphi b\approx1+1.44\log_2b$, and consecutive Fibonacci numbers attain the bound, which is why they are the worst case.

**Fermat's little theorem and Euler's theorem.** Let $\gcd(a,m)=1$ and let $r_1,\dots,r_{\varphi(m)}$ be the residues in $[1,m]$ coprime to $m$. Multiplication by $a$ maps this set to itself (a product of numbers coprime to $m$ is coprime to $m$) and is injective ($ar_i\equiv ar_j$ implies $r_i\equiv r_j$ because $a$ has an inverse modulo $m$), so it permutes the set. Multiplying all the elements before and after the permutation gives $a^{\varphi(m)}\prod_ir_i\equiv\prod_ir_i\pmod m$, and the product is invertible, so $a^{\varphi(m)}\equiv1\pmod m$. For a prime $p$, $\varphi(p)=p-1$, which is Fermat's theorem. The argument is Lagrange's theorem for the group of units modulo $m$: the order of every element divides the group's size.

**The Chinese remainder theorem.** For pairwise coprime $m_1,\dots,m_k$ with product $M$, the map $x\bmod M\mapsto(x\bmod m_1,\dots,x\bmod m_k)$ is a bijection. *Injective:* if $x$ and $y$ have the same residues, each $m_i$ divides $x-y$, and coprime divisors multiply, so $M\mid x-y$. *Surjective:* both sides have $M$ elements, or directly, the construction $x=\sum_ia_iM_iy_i$ with $M_i=M/m_i$ and $y_i=M_i^{-1}\bmod m_i$ has residue $a_i$ modulo $m_i$, because every other term contains the factor $m_i$. The map also respects addition and multiplication, so arithmetic modulo $M$ can be done component by component, and $x$ is coprime to $M$ exactly when every component is coprime to its modulus. This proves that $\varphi$ is **multiplicative** ($\varphi(mn)=\varphi(m)\varphi(n)$ for coprime $m,n$), and with $\varphi(p^e)=p^e-p^{e-1}$ (the non-multiples of $p$) gives the product formula $\varphi(n)=n\prod_{p\mid n}(1-1/p)$.

*Moduli that are not coprime.* The system $x\equiv r_1\pmod{m_1}$, $x\equiv r_2\pmod{m_2}$ is solvable if and only if $g=\gcd(m_1,m_2)$ divides $r_2-r_1$ (both congruences fix $x$ modulo $g$), and then the solution is unique modulo $\mathrm{lcm}(m_1,m_2)$. Writing $x=r_1+m_1t$, the second congruence becomes $m_1t\equiv r_2-r_1\pmod{m_2}$; dividing by $g$, $(m_1/g)t\equiv(r_2-r_1)/g\pmod{m_2/g}$, where $m_1/g$ is now invertible. Merging congruences two at a time in this way handles any system and is the version to implement, since interview inputs rarely promise coprime moduli.

```python
import math, itertools
from functools import lru_cache

def t109_euclid_steps(a, b):
    steps = 0
    while b:
        a, b = b, a % b
        steps += 1
    return steps

t109_fib = [0, 1]
while len(t109_fib) < 40:
    t109_fib.append(t109_fib[-1] + t109_fib[-2])
for t109_k in range(1, 30):          # Lame: k steps need a >= F(k+2), b >= F(k+1); the bound is attained
    assert t109_euclid_steps(t109_fib[t109_k + 2], t109_fib[t109_k + 1]) == t109_k
t109_worst = {}
for t109_a in range(1, 400):
    for t109_b in range(1, t109_a + 1):
        t109_s = t109_euclid_steps(t109_a, t109_b)
        if t109_s not in t109_worst:
            t109_worst[t109_s] = (t109_a, t109_b)
print('smallest a with k Euclid steps:', {k: v for k, v in sorted(t109_worst.items())})

def t109_crt(r1, m1, r2, m2):
    """Return a representative and period, or None, for two positive moduli."""
    if m1 <= 0 or m2 <= 0:
        raise ValueError("moduli must be positive")
    g = math.gcd(m1, m2)
    if (r2 - r1) % g:
        return None
    l = m1 // g * m2
    t = (r2 - r1) // g * pow(m1 // g, -1, m2 // g) % (m2 // g)
    return (r1 + m1 * t) % l, l
for t109_m1 in range(1, 13):
    for t109_m2 in range(1, 13):
        for t109_r1 in range(t109_m1):
            for t109_r2 in range(t109_m2):
                t109_sol = [x for x in range(math.lcm(t109_m1, t109_m2))
                            if x % t109_m1 == t109_r1 and x % t109_m2 == t109_r2]
                t109_got = t109_crt(t109_r1, t109_m1, t109_r2, t109_m2)
                assert (t109_got is None) == (not t109_sol)
                assert t109_got is None or [t109_got[0]] == t109_sol
print('general CRT merge agrees with brute force for all moduli up to 12')

def t109_phi(n):
    result, m, p = n, n, 2
    while p * p <= m:
        if m % p == 0:
            while m % p == 0:
                m //= p
            result -= result // p
        p += 1
    return result - result // m if m > 1 else result
for t109_m in range(1, 200):
    assert t109_phi(t109_m) == sum(math.gcd(a, t109_m) == 1 for a in range(1, t109_m + 1))
    for t109_a in range(1, t109_m):
        if math.gcd(t109_a, t109_m) == 1:
            assert pow(t109_a, t109_phi(t109_m), t109_m) == 1 % t109_m
print("Euler's theorem holds for all moduli below 200")
```

The smallest pair needing $k$ steps is $(F_{k+2},F_{k+1})$ for every $k$ up to 12 within the search range, as Lamé's theorem predicts; the general merge agrees with brute force on every pair of moduli up to 12, including the unsolvable systems; and Euler's theorem holds for every modulus below 200.

### Primality: why Fermat's test fails and Miller–Rabin works

Fermat's theorem suggests a test: pick $a$ and check $a^{n-1}\equiv1\pmod n$. A composite $n$ that passes for base $a$ is a **Fermat liar** for $a$. Some composites, the **Carmichael numbers**, pass for every base coprime to them, so no number of random bases exposes them. **Korselt's criterion** characterises them: $n$ is a Carmichael number if and only if it is composite, squarefree, and $p-1$ divides $n-1$ for every prime $p\mid n$. (Sufficiency follows from Fermat applied modulo each prime factor and the Chinese remainder theorem: $a^{n-1}=(a^{p-1})^{(n-1)/(p-1)}\equiv1\pmod p$ for each $p$, hence modulo their product.) The smallest is $561=3\cdot11\cdot17$, and there are infinitely many (Alford, Granville and Pomerance, 1994).

**Miller–Rabin** adds a check that primes always pass and Carmichael numbers do not. The key fact is that modulo a prime $p$, the only square roots of 1 are $\pm1$: if $x^2\equiv1$ then $p\mid(x-1)(x+1)$, so $p$ divides one factor. Write $n-1=2^sd$ with $d$ odd and consider the sequence $a^d,a^{2d},a^{4d},\dots,a^{2^sd}$, each term the square of the previous. If $n$ is prime, the last term is 1 (Fermat), so going backwards from the first 1 in the sequence, the term before it is a square root of 1 other than 1, hence $-1$; therefore either $a^d\equiv1$ or some term equals $-1$. A composite $n$ that also satisfies this for base $a$ is a **strong liar**. The theorem of Monier and Rabin (1980) bounds them: for odd composite $n\ne9$, at most $\varphi(n)/4$ bases in $[1,n-1]$ are strong liars, so $k$ independent random bases all lie with probability at most $4^{-k}$. The proof uses the structure of the unit group modulo $n$ and is longer than an interview allows; what an interviewer expects is the square-root argument, the bound, and the remark that a fixed set of bases (the first twelve primes) is known to be deterministic for 64-bit inputs.

```python
def t109_fermat_liar(a, n):
    return pow(a, n - 1, n) == 1

def t109_strong_liar(a, n):
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    x = pow(a, d, n)
    if x in (1, n - 1):
        return True
    for _ in range(s - 1):
        x = x * x % n
        if x == n - 1:
            return True
    return False

def t109_is_prime(n):
    return n >= 2 and all(n % p for p in range(2, math.isqrt(n) + 1))

t109_carmichael = [n for n in range(3, 20000, 2) if not t109_is_prime(n)
                   and all(t109_fermat_liar(a, n) for a in range(2, n) if math.gcd(a, n) == 1)]
print('Carmichael numbers below 20,000:', t109_carmichael)
def t109_korselt(n):
    factors, m, p = [], n, 2
    while p * p <= m:
        if m % p == 0:
            m //= p
            if m % p == 0:
                return False           # not squarefree
            factors.append(p)
        p += 1
    if m > 1:
        factors.append(m)
    return len(factors) > 1 and all((n - 1) % (q - 1) == 0 for q in factors)
assert t109_carmichael == [n for n in range(3, 20000, 2) if t109_korselt(n)]
print('strong liars for 561:', sum(t109_strong_liar(a, 561) for a in range(1, 561)), 'of 560 bases')
t109_worst_fraction, t109_worst_n = 0, None
for t109_n in range(9, 4000, 2):
    if not t109_is_prime(t109_n):
        t109_f = sum(t109_strong_liar(a, t109_n) for a in range(1, t109_n)) / (t109_n - 1)
        if t109_f > t109_worst_fraction:
            t109_worst_fraction, t109_worst_n = t109_f, t109_n
assert t109_worst_fraction <= 0.25
print(f'largest fraction of strong liars among odd composites below 4,000: '
      f'{t109_worst_fraction:.4f} (n = {t109_worst_n})')
```

Brute force finds exactly the nine Carmichael numbers below 20,000 that Korselt's criterion predicts, starting with 561, 1105 and 1729. For 561, only 10 of the 560 bases are strong liars, so Miller–Rabin rejects it with probability above 98% per random base. Among all odd composites below 4,000, the largest fraction of strong liars is exactly $1/4$, at $n=9$ (bases 1 and 8 of 8), the one exception the theorem allows; every other composite has fewer.

### Lucas's theorem, the linear sieve and the reflection principle

**Lucas's theorem.** For a prime $p$ and $n=\sum_in_ip^i$, $k=\sum_ik_ip^i$ in base $p$, $\binom nk\equiv\prod_i\binom{n_i}{k_i}\pmod p$. *Proof.* For $0< j< p$, $\binom pj=\frac{p!}{j!(p-j)!}$ is divisible by $p$ (the numerator has the factor $p$, the denominator does not), so $(1+x)^p\equiv1+x^p$ as polynomials modulo $p$, and by induction $(1+x)^{p^i}\equiv1+x^{p^i}$. Then $(1+x)^n=\prod_i\big((1+x)^{p^i}\big)^{n_i}\equiv\prod_i(1+x^{p^i})^{n_i}$. Expanding the right side, $x^k$ arises in exactly one way, by choosing $x^{k_ip^i}$ from the $i$-th factor (base-$`p`$ representations are unique and each $k_i\le p-1$), with coefficient $\prod_i\binom{n_i}{k_i}$. $\square$

**The linear sieve.** The sieve of Eratosthenes marks some composites several times (30 is marked by 2, 3 and 5), which is where the $\log\log N$ factor comes from. The linear sieve marks each composite exactly once, by its smallest prime factor: for each $i$, it marks $i\cdot p$ for every prime $p$ up to the smallest prime factor of $i$. Every composite $c$ with smallest prime factor $q$ is marked when $i=c/q$ and $p=q$ (because $q$ is at most the smallest prime factor of $c/q$), and only then (any other marking $c=i'p'$ with $p'\ne q$ would have $p'>q$, but $q$ divides $i'$, so the loop for $i'$ stops at $q$). The total work is therefore $O(N)$, and the sieve produces the smallest-prime-factor table as a by-product.

**The Catalan numbers by reflection.** Count the lattice paths of $n$ up-steps and $n$ down-steps that never rise above the starting level; they correspond to balanced parenthesis strings (down for "(", up for ")"). There are $\binom{2n}n$ paths in total. A bad path reaches level $+1$ for a first time; reflecting every step after that first visit (exchanging up and down steps) turns its final level $0$ into $2\cdot1-0=2$, so the result is a path with $n+1$ up-steps and $n-1$ down-steps. The reflection is a bijection between bad paths and all paths with $n+1$ up-steps: every such path ends at level 2, so it must visit level $+1$, and reflecting after its first visit recovers a unique bad path. Hence the good paths number

```math
\binom{2n}{n}-\binom{2n}{n+1}=\binom{2n}{n}\Big(1-\frac{n}{n+1}\Big)=\frac1{n+1}\binom{2n}{n}=C_n.
```

The same reflection counts paths that stay below any barrier, which is the structure of "ballot" problems at quantitative firms.

```python
def t109_lucas(n, k, p):
    result = 1
    while n or k:
        result = result * math.comb(n % p, k % p) % p
        n, k = n // p, k // p
    return result
for t109_p in (2, 3, 5, 7):
    for t109_n in range(60):
        for t109_k in range(t109_n + 1):
            assert t109_lucas(t109_n, t109_k, t109_p) == math.comb(t109_n, t109_k) % t109_p

def t109_linear_sieve(n):
    spf, primes, crossings = [0] * (n + 1), [], 0
    for i in range(2, n + 1):
        if spf[i] == 0:
            spf[i] = i
            primes.append(i)
        for p in primes:
            if p > spf[i] or i * p > n:
                break
            spf[i * p] = p
            crossings += 1
    return primes, crossings
t109_primes, t109_crossings = t109_linear_sieve(10 ** 5)
assert t109_crossings == 10 ** 5 - 1 - len(t109_primes)    # each composite exactly once
print(f'linear sieve up to 10^5: {len(t109_primes)} primes, {t109_crossings} crossings = composites')

def t109_paths_staying_below(n):
    count = 0
    for steps in itertools.combinations(range(2 * n), n):   # positions of the up-steps
        height, ok = 0, True
        chosen = set(steps)
        for t in range(2 * n):
            height += 1 if t in chosen else -1
            if height > 0:
                ok = False
                break
        count += ok
    return count
for t109_n in range(1, 11):
    assert t109_paths_staying_below(t109_n) == math.comb(2 * t109_n, t109_n) - math.comb(2 * t109_n, t109_n + 1)
print('reflection count C(2n,n) - C(2n,n+1) equals the brute-force count for n <= 10')
```

Lucas's theorem agrees with exact binomial coefficients for $p\in\lbrace2,3,5,7\rbrace$ and all $n<60$; the linear sieve up to $10^5$ performs 90,407 markings, exactly the number of composites (100,000 minus 1 minus the 9,592 primes); and the reflection count matches brute-force enumeration for $n\le10$.

### Counting under symmetry: Burnside's lemma and Möbius inversion

**Burnside's lemma.** When a finite group $G$ of symmetries acts on a finite set $X$ (rotations acting on colourings of a necklace), the number of **orbits** (classes of objects equivalent under the symmetries) equals the average number of objects fixed by a symmetry:

```math
\vert X/G\vert=\frac1{\vert G\vert}\sum_{g\in G}\vert\mathrm{Fix}(g)\vert.
```

*Proof.* Count the pairs $(g,x)$ with $gx=x$ in two ways. Summing over $g$ gives $\sum_g\vert\mathrm{Fix}(g)\vert$. Summing over $x$ gives $\sum_x\vert\mathrm{Stab}(x)\vert$, and by the orbit–stabiliser theorem $\vert\mathrm{Stab}(x)\vert=\vert G\vert/\vert\mathrm{orbit}(x)\vert$; the elements of each orbit contribute $\vert G\vert$ in total, so the sum is $\vert G\vert$ times the number of orbits. $\square$ For necklaces of length $n$ with $k$ colours under rotation, the rotation by $j$ positions fixes exactly the colourings that are constant on the $\gcd(j,n)$ cycles of that rotation, $k^{\gcd(j,n)}$ of them, and grouping the $j$ by $d=n/\gcd(j,n)$ gives the formula $\frac1n\sum_{d\mid n}\varphi(d)k^{n/d}$. The interview version of the problem ("count distinct bracelets", "count distinct colourings of a cube's faces") is solved by listing the symmetries and their cycle structures.

**Möbius inversion.** The Möbius function is $\mu(1)=1$, $\mu(n)=(-1)^r$ if $n$ is a product of $r$ distinct primes, and $\mu(n)=0$ if $n$ has a squared prime factor. Its defining property is $\sum_{d\mid n}\mu(d)=[n=1]$: for $n>1$ with $r\ge1$ distinct primes, the squarefree divisors contribute $\sum_j\binom rj(-1)^j=(1-1)^r=0$. This turns "coprime" into a sum: $[\gcd(a,b)=1]=\sum_{d\mid\gcd(a,b)}\mu(d)$. Summing over $a,b\le N$ and exchanging the sums,

```math
\big\vert\lbrace(a,b)\in[1,N]^2:\gcd(a,b)=1\rbrace\big\vert=\sum_{d=1}^{N}\mu(d)\Big\lfloor\frac Nd\Big\rfloor^2,
```

computable in $O(N)$ after a sieve for $\mu$, against $O(N^2\log N)$ by brute force. The fraction tends to $\prod_p(1-p^{-2})=6/\pi^2$. The general statement, **Möbius inversion**, says that if $g(n)=\sum_{d\mid n}f(d)$ for all $n$, then $f(n)=\sum_{d\mid n}\mu(d)g(n/d)$; it is inclusion–exclusion over the divisor lattice, as the subset Möbius transform of Chapter 120 is inclusion–exclusion over the subset lattice.

```python
def t109_necklaces_brute(n, k):
    return len({min(w[i:] + w[:i] for i in range(n)) for w in itertools.product(range(k), repeat=n)})

def t109_necklaces_burnside(n, k):
    return sum(t109_phi(d) * k ** (n // d) for d in range(1, n + 1) if n % d == 0) // n
for t109_n in range(1, 9):
    for t109_k in range(1, 4):
        assert t109_necklaces_brute(t109_n, t109_k) == t109_necklaces_burnside(t109_n, t109_k)
print('necklaces of length 8 with 3 colours:', t109_necklaces_burnside(8, 3))

def t109_mobius_upto(n):
    mu = [1] * (n + 1)
    is_composite = [False] * (n + 1)
    for p in range(2, n + 1):
        if not is_composite[p]:
            for multiple in range(p, n + 1, p):
                if multiple > p:
                    is_composite[multiple] = True
                mu[multiple] *= -1
            for multiple in range(p * p, n + 1, p * p):
                mu[multiple] = 0
    return mu
t109_mu = t109_mobius_upto(300)
for t109_N in (10, 50, 300):
    t109_fast = sum(t109_mu[d] * (t109_N // d) ** 2 for d in range(1, t109_N + 1))
    t109_slow = sum(math.gcd(a, b) == 1 for a in range(1, t109_N + 1) for b in range(1, t109_N + 1))
    assert t109_fast == t109_slow
    print(f'coprime pairs in [1,{t109_N}]^2: {t109_fast} (fraction {t109_fast / t109_N ** 2:.4f}; 6/pi^2 = {6 / math.pi ** 2:.4f})')
```

Burnside's formula agrees with brute-force canonicalisation (the lexicographically smallest rotation) for all lengths up to 8 and up to 3 colours, giving 834 necklaces of length 8 with 3 colours; the Möbius count agrees with brute force for $N=10$, 50 and 300, and the coprime fraction (0.6088 at $N=300$) approaches $6/\pi^2\approx0.6079$.

### The Sprague–Grundy theorem

The earlier section states that the Grundy number of a position (the mex of its options' Grundy numbers) decides it, and that sums of games combine by XOR. The proof has two parts.

*A position is a P-position if and only if its Grundy number is 0.* By induction on the game tree (finite by assumption): if $g(x)=0$, no option has Grundy number 0 (the mex excludes every option's value, and 0 is the mex), so by induction every option is an N-position, and $x$ is a P-position; if $g(x)>0$, the mex definition guarantees an option with Grundy number 0, which by induction is a P-position, so $x$ is an N-position.

*The Grundy number of a sum is the XOR.* For a sum $G+H$ (a move is a move in exactly one component), let $v=g(G)\oplus g(H)$; by induction the options of $G+H$ have Grundy numbers $g(G')\oplus g(H)$ and $g(G)\oplus g(H')$. Two facts make $v$ their mex. First, no option has value $v$: a move in $G$ changes $g(G)$ to some $g(G')\ne g(G)$, which changes the XOR. Second, every $w< v$ is the value of some option: let $x=w\oplus v$, whose highest set bit $b$ is set in $v$ and not in $w$; then $b$ is set in exactly one of $g(G)$ and $g(H)$, say $g(G)$, and $g(G)\oplus x< g(G)$ (bit $b$ is cleared and higher bits are unchanged), so by the mex property $G$ has an option $G'$ with $g(G')=g(G)\oplus x$, and the option $G'+H$ has value $g(G)\oplus x\oplus g(H)=w$. $\square$ Bouton's theorem for Nim is the special case in which each heap's Grundy number is its size.

```python
t109_moves = (1, 3, 4)

@lru_cache(maxsize=None)
def t109_grundy(h):
    options = {t109_grundy(h - m) for m in t109_moves if m <= h}
    g = 0
    while g in options:
        g += 1
    return g

@lru_cache(maxsize=None)
def t109_wins(heaps):
    """Brute force on the sum game: can the player to move win?"""
    for i, h in enumerate(heaps):
        for m in t109_moves:
            if m <= h:
                nxt = tuple(sorted(heaps[:i] + (h - m,) + heaps[i + 1:]))
                if not t109_wins(nxt):
                    return True
    return False

t109_checked = 0
for t109_heaps in itertools.combinations_with_replacement(range(13), 3):
    t109_x = t109_grundy(t109_heaps[0]) ^ t109_grundy(t109_heaps[1]) ^ t109_grundy(t109_heaps[2])
    assert t109_wins(t109_heaps) == (t109_x != 0)
    t109_checked += 1
print('Grundy values 0..13 for moves {1,3,4}:', [t109_grundy(h) for h in range(14)])
print(f'Sprague-Grundy prediction matches brute force on {t109_checked} three-heap positions')
```

For the subtraction game with moves $\lbrace1,3,4\rbrace$, the Grundy values are periodic with period 7 (0, 1, 0, 1, 2, 3, 2, then repeating), and the XOR rule predicts the winner correctly on all 455 positions with three heaps of at most 12 stones, each checked by exhaustive game search.

## Implementation laboratory

The laboratory implements the algorithms above and tests each against a direct computation: the extended Euclidean algorithm, modular inverse and fast exponentiation, binomial coefficients modulo a prime, the sieve and smallest-prime-factor factorization, the Chinese remainder theorem, Fibonacci by matrix power, Catalan numbers by recurrence and formula, Fisher–Yates against the biased shuffle, reservoir sampling, rejection sampling, and Nim.

```python
import math, random, itertools
from collections import Counter
from fractions import Fraction

MOD = 10**9 + 7

def ext_gcd(a, b):
    """Return (g, x, y) with a*x + b*y = g = gcd(a, b)."""
    if b == 0:
        return a, 1, 0
    g, x, y = ext_gcd(b, a % b)
    return g, y, x - (a // b) * y

def mod_pow(a, e, m):
    result, a = 1 % m, a % m
    while e:
        if e & 1:
            result = result * a % m
        a = a * a % m
        e >>= 1
    return result

def mod_inv(a, m):
    g, x, _ = ext_gcd(a, m)
    if g != 1:
        raise ValueError("no inverse")
    return x % m

for a, b in [(240, 46), (17, 5), (0, 9), (13, 0)]:
    g, x, y = ext_gcd(a, b)
    assert g == math.gcd(a, b) and a * x + b * y == g
assert all(mod_pow(a, e, 97) == pow(a, e, 97) for a in range(20) for e in range(30))
assert all(a * mod_inv(a, MOD) % MOD == 1 for a in [2, 3, 10**9, 123456789])
assert mod_inv(3, 11) == pow(3, -1, 11) == 4

class Binomial:
    def __init__(self, n, p=MOD):
        self.p, self.fact = p, [1] * (n + 1)
        for i in range(1, n + 1):
            self.fact[i] = self.fact[i - 1] * i % p
        self.inv_fact = [1] * (n + 1)
        self.inv_fact[n] = pow(self.fact[n], p - 2, p)
        for i in range(n, 0, -1):
            self.inv_fact[i - 1] = self.inv_fact[i] * i % p
    def C(self, n, k):
        if k < 0 or k > n:
            return 0
        return self.fact[n] * self.inv_fact[k] % self.p * self.inv_fact[n - k] % self.p

B = Binomial(1000)
assert all(B.C(n, k) == math.comb(n, k) % MOD for n in range(0, 200, 7) for k in range(0, n + 1, 3))
assert B.C(1000, 500) == math.comb(1000, 500) % MOD

def sieve_spf(n):
    spf = list(range(n + 1))
    for i in range(2, math.isqrt(n) + 1):
        if spf[i] == i:                       # i is prime
            for j in range(i * i, n + 1, i):
                if spf[j] == j:
                    spf[j] = i
    return spf

def factorize(x, spf):
    f = Counter()
    while x > 1:
        f[spf[x]] += 1; x //= spf[x]
    return f

spf = sieve_spf(10**5)
primes = [i for i in range(2, 10**5 + 1) if spf[i] == i]
assert len(primes) == 9592                    # pi(10^5)
assert factorize(360, spf) == Counter({2: 3, 3: 2, 5: 1})
def num_divisors(x):
    return math.prod(e + 1 for e in factorize(x, spf).values())
assert all(num_divisors(x) == sum(x % d == 0 for d in range(1, x + 1)) for x in range(2, 400))

def crt(residues, moduli):
    x, M = 0, math.prod(moduli)
    for a, m in zip(residues, moduli):
        Mi = M // m
        x += a * Mi * mod_inv(Mi % m, m)
    return x % M

x = crt([2, 3, 2], [3, 5, 7])                 # Sunzi's classic problem
assert x == 23 and x % 3 == 2 and x % 5 == 3 and x % 7 == 2

def mat_mult(A, B, m):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) % m for j in range(len(B[0]))] for i in range(len(A))]

def fib(n, m=MOD):
    result, base = [[1, 0], [0, 1]], [[1, 1], [1, 0]]
    while n:
        if n & 1:
            result = mat_mult(result, base, m)
        base = mat_mult(base, base, m)
        n >>= 1
    return result[0][1]

f = [0, 1]
for _ in range(98):
    f.append(f[-1] + f[-2])
assert all(fib(i) == f[i] % MOD for i in range(100))
print("fib(10^18) mod p =", fib(10**18))

catalan = [1]
for n in range(15):
    catalan.append(sum(catalan[i] * catalan[n - i] for i in range(n + 1)))
assert catalan == [math.comb(2 * n, n) // (n + 1) for n in range(16)]

def derangements(n):
    d = [1, 0]
    for k in range(2, n + 1):
        d.append((k - 1) * (d[-1] + d[-2]))
    return d[n]
assert all(derangements(n) == sum(all(p[i] != i for i in range(n)) for p in itertools.permutations(range(n))) for n in range(1, 8))

# Shuffles: Fisher-Yates is uniform; the "swap with any index" shuffle is not.
def fisher_yates(a, rng):
    a = a[:]
    for i in range(len(a) - 1, 0, -1):
        j = rng.randint(0, i); a[i], a[j] = a[j], a[i]
    return tuple(a)
def naive_shuffle(a, rng):
    a = a[:]
    for i in range(len(a)):
        j = rng.randint(0, len(a) - 1); a[i], a[j] = a[j], a[i]
    return tuple(a)

rng = random.Random(109)
trials = 60_000
for name, shuffle in [("Fisher-Yates", fisher_yates), ("naive", naive_shuffle)]:
    counts = Counter(shuffle([0, 1, 2], rng) for _ in range(trials))
    freqs = sorted(c / trials for c in counts.values())
    print(f"{name:12s} permutation frequencies of [0,1,2]: " + " ".join(f"{p:.3f}" for p in freqs) + "  (uniform = 0.167)")

# Exact distribution of the naive shuffle for n = 3: 27 equally likely paths onto 6 permutations.
paths = Counter()
for js in itertools.product(range(3), repeat=3):
    a = [0, 1, 2]
    for i, j in enumerate(js):
        a[i], a[j] = a[j], a[i]
    paths[tuple(a)] += 1
print("naive shuffle exact path counts out of 27:", sorted(paths.values()))

def reservoir(stream, k, rng):
    res = []
    for i, x in enumerate(stream, 1):
        if i <= k:
            res.append(x)
        elif rng.random() < k / i:
            res[rng.randrange(k)] = x
    return res
hits = Counter()
for _ in range(20_000):
    hits.update(reservoir(range(10), 3, rng))
print("reservoir inclusion frequencies (expected 0.300):", " ".join(f"{hits[i]/20_000:.3f}" for i in range(10)))

def rand7(): return rng.randint(1, 7)
calls = [0]
def rand10():
    while True:
        a, b = rand7(), rand7(); calls[0] += 2
        x = 7 * (a - 1) + b
        if x <= 40:
            return 1 + (x - 1) % 10
dist = Counter(rand10() for _ in range(50_000))
print(f"rand10 from rand7: min/max frequency {min(dist.values())/50_000:.4f}/{max(dist.values())/50_000:.4f}, "
      f"{calls[0]/50_000:.3f} rand7 calls per sample (theory 2.45)")

# Nim: brute-force win/loss for small heaps agrees with the XOR rule.
from functools import cache
@cache
def wins(heaps):
    return any(not wins(tuple(sorted(heaps[:i] + (h - t,) + heaps[i + 1:])))
               for i, h in enumerate(heaps) for t in range(1, h + 1))
assert all(wins(tuple(sorted(hs))) == (hs[0] ^ hs[1] ^ hs[2] != 0)
           for hs in itertools.product(range(5), repeat=3))
print("number theory, combinatorics, sampling and Nim checks pass")
```

In the recorded run every assertion passes: the extended Euclidean algorithm satisfies Bézout's identity, fast exponentiation and inverses agree with Python's `pow`, the factorial-table binomial coefficients agree with exact `math.comb` reduced modulo $p$, the sieve finds the 9,592 primes below $10^5$, the divisor-count formula agrees with brute force, the Chinese remainder theorem solves the classic system $x\equiv2\ (3)$, $x\equiv3\ (5)$, $x\equiv2\ (7)$ with $x=23$, matrix-power Fibonacci agrees with the iterative sequence and computes $F_{10^{18}}\bmod p$ instantly, the Catalan recurrence agrees with the closed form, and the derangement recurrence agrees with enumeration. The Fisher–Yates frequencies are all close to $1/6$, while the naive shuffle's frequencies are visibly unequal; the exact path counts (4, 4, 4, 5, 5, 5 out of 27) show why: 27 equally likely paths cannot be split evenly over 6 permutations. Reservoir sampling includes each of ten items with frequency close to 0.3, `rand10` is uniform within sampling noise and uses about 2.45 calls to `rand7` per sample, and the brute-force game solver agrees with Bouton's XOR rule on all three-heap positions with heaps up to 4.

## Interview questions with model answers

**"Why $10^9+7$?"** It is prime, so every non-zero residue has an inverse (division works), it fits in a signed 32-bit integer, and the product of two residues fits in a signed 64-bit integer.

**"How do you compute $\binom{n}{k}\bmod p$ for many queries with $n\le10^6$?"** Precompute factorials and inverse factorials modulo $p$ in $O(n)$ (one modular exponentiation for the last inverse factorial, then a backward recurrence), then answer each query in $O(1)$.

**"Is this algorithm for generating a random permutation correct: for each index, swap with a random index anywhere in the array?"** No; it has $n^n$ equally likely paths that cannot map uniformly onto $n!$ permutations for $n\ge3$. Use Fisher–Yates: swap index $i$ with a random index in $[0,i]$.

**"Sample $k$ items uniformly from a stream of unknown length."** Reservoir sampling: keep the first $k$, then replace a random slot with item $i$ with probability $k/i$; proof by induction that every item is in the reservoir with probability $k/i$ after $i$ items.

**"How many trailing zeros does $n!$ have?"** The number of factors 5 (factors 2 are more plentiful): $\sum_{j\ge1}\lfloor n/5^j\rfloor$.

## Hard interview questions with worked answers

**Q1. "Count the integers in $[1,N]$ divisible by at least one of the primes in a list of $k\le15$ primes, with $N\le10^{18}$."** Inclusion–exclusion over the $2^k$ subsets: for each non-empty subset $S$, the count of multiples of $\prod_{p\in S}p$ is $\lfloor N/\prod p\rfloor$, added with sign $(-1)^{|S|+1}$. Skip subsets whose product exceeds $N$ (their term is 0), which also prunes the enumeration. Complexity $O(2^kk)$, about $5\times10^5$ operations.

**Q2. "Compute the number of paths from the top-left to the bottom-right of a $10^5\times10^5$ grid moving right or down, modulo $10^9+7$."** $\binom{2n-2}{n-1}\bmod p$ with $n=10^5$, computed with factorial tables in $O(n)$; the dynamic program over the grid would need $10^{10}$ cells. With a few blocked cells, inclusion–exclusion over the blocked cells sorted by position (paths through each blocked cell computed by a DP over blocked cells only, $`O(b^2)`$) still avoids the grid.

**Q3. "Prove that the expected number of comparisons to find the maximum by scanning, counting only the times the current maximum is replaced, is $H_n-1$."** The $i$-th element replaces the current maximum exactly when it is the largest of the first $i$ elements, which for a random permutation has probability $1/i$. By linearity, the expected number of replacements after the first element is $\sum_{i=2}^n1/i=H_n-1\approx\ln n$.

## Exercises

**Exercise 109.1.** How many distinct strings can be formed by rearranging the letters of "MISSISSIPPI"?

*Solution.* Counts M 1, I 4, S 4, P 2, total 11: $\frac{11!}{1!\thinspace 4!\thinspace 4!\thinspace 2!}=34{,}650$.

**Exercise 109.2.** Show that among any 5 points with integer coordinates in the plane, two have a midpoint with integer coordinates.

*Solution.* Classify points by the parities of their coordinates: 4 classes. By pigeonhole, two of the 5 points share a class; their coordinate sums are even, so the midpoint is integral.

**Exercise 109.3.** Write a function returning $a^{b^c}\bmod p$ for prime $p$ and $a$ not divisible by $p$, with $b,c$ up to $10^{18}$.

*Solution.* By Fermat, exponents can be reduced modulo $p-1$: compute $e=b^c\bmod(p-1)$ with fast exponentiation, then $a^e\bmod p$. (If $a$ were divisible by $p$, the answer would be 0 for positive exponents.)

```python
def tower(a, b, c, p=MOD):
    return pow(a, pow(b, c, p - 1), p)
assert tower(2, 3, 2) == pow(2, 9, MOD)
```

**Exercise 109.4.** In the game where a player may remove 1, 3 or 4 stones and the player unable to move loses, which starting counts up to 14 are losing for the first player?

*Solution.* Computing P/N positions: $n=0$ is P; $n=1$ N (take 1); $n=2$ P (only move to 1, an N-position); 3 N, 4 N, 5 N (take 3 to reach 2), 6 N (take 4 to 2), 7 P (moves to 6, 4, 3, all N), 8 N, 9 P, 10 N, 11 N, 12 N, 13 N, 14 P. The losing counts are 0, 2, 7, 9, 14, that is $n\equiv0$ or $2\pmod 7$.

```python
lose = [True]                                   # position 0: the player to move loses
for n in range(1, 15):
    lose.append(not any(lose[n - t] for t in (1, 3, 4) if t <= n))
assert [n for n in range(15) if lose[n]] == [0, 2, 7, 9, 14]
```

**Exercise 109.5.** Compute $\binom nk\bmod p$ for many queries with $n\le10^6$ and prime $p=10^9+7$.

*Solution.* Precompute factorials $n!\bmod p$ and inverse factorials: compute $(N!)^{-1}$ by Fermat's little theorem ($a^{p-2}\bmod p$), then go down with $(i-1)!^{-1}=i!^{-1}\cdot i$. Each query is $n!\cdot k!^{-1}\cdot(n-k)!^{-1}\bmod p$ in $O(1)$ after $O(N)$ preprocessing. For $n\ge p$ (not the case here) Lucas's theorem would be needed.

```python
import math, random
P = 10**9 + 7
N = 2000
fact = [1] * (N + 1)
for i in range(1, N + 1): fact[i] = fact[i - 1] * i % P
inv_fact = [1] * (N + 1); inv_fact[N] = pow(fact[N], P - 2, P)
for i in range(N, 0, -1): inv_fact[i - 1] = inv_fact[i] * i % P
def ncr(n, k): return 0 if k < 0 or k > n else fact[n] * inv_fact[k] % P * inv_fact[n - k] % P
rng = random.Random(1095)
for _ in range(500):
    n = rng.randint(0, N); k = rng.randint(-1, n + 1)
    assert ncr(n, k) == (math.comb(n, k) % P if 0 <= k <= n else 0)
```

**Exercise 109.6.** Count the integers in $[1,N]$ divisible by at least one of a given set of primes, by inclusion–exclusion.

*Solution.* For a set $S$ of the primes, $\lfloor N/\prod_{p\in S}p\rfloor$ integers are divisible by all of them. Inclusion–exclusion sums these with sign $(-1)^{|S|+1}$ over non-empty subsets: $2^k$ terms for $k$ primes. With non-prime divisors, use least common multiples instead of products.

```python
import itertools
def count_divisible(N, primes):
    total = 0
    for r_ in range(1, len(primes) + 1):
        for S in itertools.combinations(primes, r_):
            total += (-1) ** (r_ + 1) * (N // math.prod(S))
    return total
for _ in range(300):
    N = rng.randint(1, 500); primes = rng.sample([2, 3, 5, 7, 11, 13], rng.randint(1, 4))
    assert count_divisible(N, primes) == sum(1 for x in range(1, N + 1) if any(x % p == 0 for p in primes))
```

**Exercise 109.7.** Show that the number of valid parenthesis strings with $n$ pairs is the Catalan number $C_n=\frac1{n+1}\binom{2n}n$, and check it numerically.

*Solution.* Every non-empty valid string has the unique form `(A)B` with $A$ and $B$ valid, so $C_{n+1}=\sum_{i=0}^nC_iC_{n-i}$ with $C_0=1$. The closed form follows from the reflection principle: among the $\binom{2n}n$ strings with $n$ of each parenthesis, the invalid ones correspond bijectively (by reflecting the suffix after the first point where the balance reaches $-1$) to strings with $n+1$ closing and $n-1$ opening parentheses, of which there are $\binom{2n}{n+1}$; the difference is $\binom{2n}n-\binom{2n}{n+1}=\frac1{n+1}\binom{2n}n$.

```python
def count_valid(n):
    total = 0
    for bits in itertools.product("()", repeat=2 * n):
        b = 0
        for ch in bits:
            b += 1 if ch == "(" else -1
            if b < 0: break
        else: total += b == 0
    return total
C = [1]
for n in range(12): C.append(sum(C[i] * C[n - i] for i in range(n + 1)))
assert all(count_valid(n) == C[n] == math.comb(2 * n, n) // (n + 1) for n in range(0, 9))
```

**Exercise 109.8.** Compute the number of primes below $10^6$ with a sieve and explain the $O(n\log\log n)$ running time.

*Solution.* The sieve of Eratosthenes crosses out multiples of each prime $p\le\sqrt n$ starting at $p^2$; the total work is $\sum_{p\le n}n/p=n\sum_{p\le n}1/p\approx n\ln\ln n$ by Mertens' theorem. The count below $10^6$ is 78,498.

```python
def sieve_count(n):
    is_p = bytearray([1]) * n; is_p[0:2] = b"\x00\x00"
    for p in range(2, int(n ** 0.5) + 1):
        if is_p[p]: is_p[p * p::p] = bytearray(len(range(p * p, n, p)))
    return sum(is_p)
assert sieve_count(10**6) == 78498 and sieve_count(100) == 25
```

**Exercise 109.9.** Solve the system $x\equiv2\pmod 3$, $x\equiv3\pmod 5$, $x\equiv2\pmod 7$ with the Chinese remainder theorem, and state when a system with non-coprime moduli has a solution.

*Solution.* Combine congruences pairwise with the extended Euclidean algorithm. $x\equiv2\pmod3$ and $x\equiv3\pmod5$ give $x\equiv8\pmod{15}$; with $x\equiv2\pmod7$, $x\equiv23\pmod{105}$. For non-coprime moduli, $x\equiv a\pmod m$ and $x\equiv b\pmod n$ are solvable if and only if $a\equiv b\pmod{\gcd(m,n)}$, and then the solution is unique modulo $\mathrm{lcm}(m,n)$.

```python
def crt_pair(a, m, b, n):
    if m <= 0 or n <= 0:
        raise ValueError("moduli must be positive")
    g = math.gcd(m, n)
    if (b - a) % g: return None
    l = m // g * n
    k = ((b - a) // g) * pow(m // g, -1, n // g) % (n // g) if n // g > 1 else 0
    return (a + m * k) % l, l
x = crt_pair(2, 3, 3, 5); x = crt_pair(x[0], x[1], 2, 7)
assert x == (23, 105)
for combine in (t109_crt, crt_pair):
    assert combine(2, 4, 6, 8) == (6, 8)
    assert combine(1, 4, 2, 6) is None
    assert combine(0, 1, -2, 5) == (3, 5)
    try:
        combine(0, 0, 0, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero is not a valid modulus")
for _ in range(500):
    m, n = rng.randint(1, 30), rng.randint(1, 30); a, b = rng.randrange(m), rng.randrange(n)
    sols = [y for y in range(m * n) if y % m == a and y % n == b]
    got = crt_pair(a, m, b, n)
    assert (got is None) == (not sols) and (got is None or got[0] == sols[0])
```

## Fundamentals and follow-up

### Divisibility and remainders

**Fundamentals.** Compute the greatest common divisor of 30 and 18.

**Follow-up.** Why does replacing $a$ by its remainder modulo a positive integer $b$ preserve their common divisors?

### Worked solutions

**Fundamentals.** Apply remainder steps $30=18+12$, $18=12+6$, and $12=2\cdot6$. The last nonzero remainder is 6.

**Follow-up.** Write $a=qb+r$ with integer quotient $q$ and remainder $r$. Any integer dividing $a$ and $b$ divides $a-qb=r$. Conversely any integer dividing $b$ and $r$ divides $qb+r=a$. The common-divisor sets coincide.

## Further reading

Ronald Graham, Donald Knuth and Oren Patashnik, *Concrete Mathematics* (2nd edition, 1994). Eric Lehman, F. Thomson Leighton and Albert Meyer, *Mathematics for Computer Science* (MIT, 2017, Creative Commons licensed). Victor Shoup, *A Computational Introduction to Number Theory and Algebra* (2nd edition, 2009, freely available). Donald Knuth, *The Art of Computer Programming*, volume 2, section 3.4.2 (random sampling and shuffling). Elwyn Berlekamp, John Conway and Richard Guy, *Winning Ways for Your Mathematical Plays* (2nd edition, 2001–2004), on Sprague–Grundy theory. Gary Miller, "Riemann's hypothesis and tests for primality" (1976) and Michael Rabin, "Probabilistic algorithm for testing primality" (1980).

**Primary course material (Appendix G).** [G04: Competitive Programmer's Handbook](source:G04); [G05: Mathematics for Computer Science](source:G05).
