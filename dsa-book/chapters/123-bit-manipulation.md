# Bit manipulation

A row of eight flags can fit in one integer. Each position represents one fact, such as whether a room is occupied. To update the flags correctly, decide which end holds position zero and how wide the stored value is.

The examples begin with what a bit represents and how to pick out a single position. Then they use those operations to encode sets and solve problems where whole groups of positions can be checked together.

## Binary representation

A non-negative integer $x$ has a unique binary representation $x=\sum_{i\ge0}b_i2^i$ with each **bit** $b_i\in\lbrace 0,1\rbrace$ and only finitely many bits equal to 1. Bit $i$ has **weight** $2^i$; bit 0 is the **least significant bit** and the highest set bit is the **most significant bit**. The number of bits needed is $\lfloor\log_2x\rfloor+1$ for $x\ge1$, which Python returns as `x.bit_length()`. For example, $13=8+4+1$ is `1101` in binary, has bit length 4, and has bits 0, 2 and 3 set.

**Powers of two** have exactly one set bit: $2^k$ is a 1 followed by $k$ zeros. The number $2^k-1$ has its $k$ lowest bits set (`0b111` is 7); it is the **mask** that keeps the $k$ low bits of a number when combined with AND. These two families appear in nearly every identity below.

**Fixed-width integers.** Hardware stores integers in $w$ bits ($w=8,16,32,64$). An **unsigned** $w$-bit integer represents values $0$ to $2^w-1$, and arithmetic wraps around modulo $2^w$: adding 1 to $2^w-1$ gives 0. A **signed** integer uses **two's complement**: the bit pattern $b_{w-1}\dots b_0$ represents

```math
x=-b_{w-1}2^{w-1}+\sum_{i=0}^{w-2}b_i2^i,
```

so the top bit has negative weight. The range is $-2^{w-1}$ to $2^{w-1}-1$; for 32 bits, $-2{,}147{,}483{,}648$ to $2{,}147{,}483{,}647$. The pattern of all ones represents $-1$ (since $-2^{w-1}+(2^{w-1}-1)=-1$), and the pattern `100...0` represents the most negative value, which has no positive counterpart: negating it overflows back to itself. Two's complement was chosen because addition, subtraction and multiplication are the same circuits for signed and unsigned numbers: both are arithmetic modulo $2^w$, and only the interpretation of the top bit differs.

**Negation.** In two's complement, $-x=\lnot x+1$, where $\lnot x$ (bitwise NOT, written `~x`) flips every bit. *Proof.* $x+\lnot x$ has every bit set (each position adds a 0 and a 1 with no carry), so it equals the all-ones pattern, which is $-1$. Hence $\lnot x=-1-x$, and $-x=\lnot x+1$. The identity `~x == -x - 1` holds for every Python integer, because Python defines `~` by exactly this formula.

**Python integers have no fixed width.** A Python `int` grows as needed, so `1 << 100` is an exact 101-bit number and nothing overflows. For bitwise operations, Python behaves as if a negative number had an **infinite** two's complement representation: infinitely many leading ones. So `-1` is "all ones forever", `-1 & 0xFF == 255`, and `-8 >> 1 == -4`. Two consequences matter in interviews. First, a loop such as `while x: x >>= 1` never terminates for negative `x`, because shifting an infinite row of ones right still leaves ones; $-1 \gg 1=-1$. Second, to emulate a 32-bit machine, every result must be masked with `& 0xFFFFFFFF`, which yields the unsigned interpretation, and converted back to signed when the top bit is set:

```python
# fragment
MASK = 0xFFFFFFFF
def to_signed32(u):
    return u - (1 << 32) if u & 0x80000000 else u
```

**Hexadecimal** groups bits by four: each hex digit is one **nibble**. `0xFF` is eight ones, `0x0F0F0F0F` alternates four zeros and four ones. Masks are almost always written in hex because the bit pattern can be read off directly, which is why the divide-and-conquer tricks below are written with constants such as `0x55555555` (alternating bits, `0101...`) and `0x33333333` (`0011...`).

## The operators

For integers $a$ and $b$, the bitwise operators act position by position. **AND** (`a & b`) has a 1 where both have a 1; it **keeps** the bits selected by a mask and clears the rest. **OR** (`a | b`) has a 1 where either has a 1; it **sets** the bits of a mask. **XOR** (`a ^ b`) has a 1 where exactly one has a 1; it **toggles** the bits of a mask, and it is addition modulo 2 in each position without carries. **NOT** (`~a`) flips every bit. **Left shift** `a << k` moves every bit $k$ places up and fills with zeros: it multiplies by $2^k$. **Right shift** `a >> k` moves bits down and discards the $k$ lowest; for non-negative $a$ it is $\lfloor a/2^k\rfloor$, and in Python it is $\lfloor a/2^k\rfloor$ for negative $a$ too (an **arithmetic** shift that copies the sign bit), so `-7 >> 1 == -4`, not $-3$. C and Java distinguish arithmetic (`>>`) and logical (`>>>` in Java) shifts on signed types; Python has only the arithmetic one, and a logical shift of a 32-bit value is written `(x & 0xFFFFFFFF) >> k`.

**Modulo and division by powers of two.** For $x\ge0$, `x & (2**k - 1)` equals `x % 2**k` and `x >> k` equals `x // 2**k`. In Python both identities also hold for negative $x$, because `%` and `//` round towards negative infinity, matching the infinite two's complement view; in C, where `%` of a negative number is negative, they do not. **Parity** is bit 0: `x & 1` is 1 for odd $x$.

**Precedence.** In Python, the bitwise operators `&`, `^` and `|` bind more tightly than comparisons, so `x & 1 == 0` means `(x & 1) == 0`, as intended. Shifts, however, bind more loosely than addition and subtraction: `1 << n - 1` is `1 << (n - 1)`, and `a + b >> 1` is `(a + b) >> 1`. In C, Java and JavaScript the rule for comparisons is the opposite: `==` binds more tightly than `&`, so `x & 1 == 0` means `x & (1 == 0)`, which is always 0. Code translated between the languages therefore breaks silently. The safe habit in any language is to parenthesize every mixed bitwise expression.

**Boolean versus integer results.** `x & (1 << i)` is either 0 or $2^i$, not 0 or 1. It works in an `if`, but adding such values counts weights rather than bits; to extract the bit itself, write `(x >> i) & 1`.

## Operations on single bits

With $m=1\ll i$ (the mask with only bit $i$ set), the four basic operations are: **test** bit $i$ with `x >> i & 1` or `x & m != 0`; **set** it with `x | m`; **clear** it with `x & ~m`; **toggle** it with `x ^ m`. Clearing uses the complement of the mask, which in Python is a negative number with infinitely many ones except at position $i$; AND with it keeps every other bit of $x$, as intended, and the result is non-negative for non-negative $x$. To **assign** bit $i$ the value $v\in\lbrace 0,1\rbrace$, clear then set: `(x & ~m) | (v << i)`.

Ranges of bits use masks built from powers of two. The $k$ lowest bits are `x & ((1 << k) - 1)`; clearing them is `x & ~((1 << k) - 1)` or `x >> k << k`; the field of bits $i$ to $j-1$ is `(x >> i) & ((1 << (j - i)) - 1)`. Packing several small fields into one integer (for example, a row and a column into `r << 16 | c`) gives a hashable composite key that is cheaper than a tuple in tight loops, at the cost of readability.

## The lowest set bit

Two identities are behind a large share of bit tricks.

**`x & (x - 1)` clears the lowest set bit.** Write $x$ as a prefix $P$, then its lowest set bit, then $t$ zeros: $x=P\thinspace1\thinspace0^t$. Subtracting 1 borrows through the $t$ zeros, turning them into ones and the lowest 1 into a 0: $x-1=P\thinspace0\thinspace1^t$. The prefix is unchanged. AND-ing the two keeps $P$ and zeros everything from the lowest set bit down: $`x\mathbin{\&}(x-1)=P\thinspace0\thinspace0^t`$. For example, $x=12$ (`1100`) gives $x-1=11$ (`1011`) and $`x\mathbin{\&}(x-1)=8`$ (`1000`).

**`x & -x` isolates the lowest set bit.** With the same notation, $\lnot x=\bar P\thinspace0\thinspace1^t$ (the complement of the prefix, then a 0, then $t$ ones), and $-x=\lnot x+1=\bar P\thinspace1\thinspace0^t$: adding 1 carries through the $t$ ones and stops at the 0. The prefix of $-x$ is the complement of the prefix of $x$, so AND-ing gives zeros there, a 1 at the lowest set bit, and zeros below: $`x\mathbin{\&}(-x)=2^t`$. In Python this works for any non-zero integer, positive or negative, thanks to the infinite representation. The isolated bit is called the **lowbit**; Fenwick trees (Chapter 124) are built on it.

Consequences follow immediately. A positive $x$ is a **power of two** if and only if it has exactly one set bit, which means clearing the lowest set bit leaves zero: `x > 0 and x & (x - 1) == 0`. The condition $x>0$ is necessary because $`0\mathbin{\&}(-1)=0`$. A number is a **power of four** if it is a power of two whose single bit is at an even position: `x > 0 and x & (x - 1) == 0 and x & 0x55555555 != 0` for 32-bit inputs, or, without a width-dependent mask, a power of two with `(x.bit_length() - 1) % 2 == 0`; an arithmetic alternative is that powers of four are exactly the powers of two with $x\bmod 3=1$ (since $4^k\equiv1$ and $2\cdot4^k\equiv2\pmod 3$). The **index** of the lowest set bit is `(x & -x).bit_length() - 1`, and the index of the highest is `x.bit_length() - 1`. The **next power of two** at least $x$ (for $x\ge1$) is `1 << (x - 1).bit_length()`: if $x$ is already a power of two, $x-1$ has bit length $\log_2 x$; otherwise $x-1$ has the same bit length as $x$, and shifting gives the next power. **`x | (x - 1)`** sets all bits below the lowest set bit; **`x & (x + 1)`** clears the trailing ones; **`(x ^ (x + 1))`** is a block of ones ending at the lowest zero bit. These variants are derived in the same way from the borrow and carry patterns and are useful for exercises rather than memorization.

**Alternating bits.** A number has alternating bits (`10101` or `1010`) if and only if $y=x\oplus(x\gg1)$ has all its low bits set, that is, $`y\mathbin{\&}(y+1)=0`$. Shifting by one aligns each bit with its neighbour; XOR is 1 exactly where neighbours differ; alternating means they always differ, up to the top bit.

### Practice with a fixed-width negative number

Reverse the eight bits of the two's-complement representation of $-2$. In Python, mask the input with $2^8-1=255$ to keep only the eight low bits. The resulting bit pattern is 11111110. Its reverse is 01111111, or 127 as an unsigned integer. The number of one bits in the original eight-bit word is seven. If the word width were four, the two's-complement representation would instead be 1110 and its reverse would represent 7. Specify the width and output interpretation before operating on a signed number. Without a width, Python's arithmetic shift on a negative integer keeps introducing ones at the left.

## Counting bits

**Population count** (the **Hamming weight**, the number of set bits) has several implementations, and comparing them is a standard discussion.

The **naive** loop tests bit 0 and shifts right until the number is 0: $O(b)$ iterations for a $b$-bit number. **Brian Kernighan's** loop repeatedly clears the lowest set bit with `x &= x - 1`, counting iterations: $O(\text{popcount}(x))$ iterations, faster for sparse numbers. Both loops require $x\ge0$ in Python (a negative number never reaches 0), so a 32-bit two's complement count first masks with `0xFFFFFFFF`.

The **divide-and-conquer** (SWAR, "SIMD within a register") method computes all counts in parallel: first replace each pair of bits by the number of ones in the pair, then each group of four bits by the sum of its two pair counts, then each byte, and so on. For 32 bits:

```python
# fragment
x = x - ((x >> 1) & 0x55555555)                  # 2-bit counts
x = (x & 0x33333333) + ((x >> 2) & 0x33333333)   # 4-bit counts
x = (x + (x >> 4)) & 0x0F0F0F0F                  # 8-bit counts
count = (x * 0x01010101 & 0xFFFFFFFF) >> 24      # sum of the four bytes
```

The first line uses the fact that a two-bit number $2a+b$ has $a+b$ ones and $(2a+b)-a=a+b$. The multiplication by `0x01010101` adds the four byte counts into the top byte. This is $O(\log b)$ operations with no branches, and it is how popcount was done before processors had a dedicated instruction (`POPCNT` on x86 since 2008). In Python, `bin(x).count("1")` is fast because it runs in C, and Python 3.10 added `int.bit_count()`.

**Counting bits for all numbers from 0 to $n$.** A dynamic program gives all counts in $O(n)$ time. Two recurrences work. Shifting right drops bit 0: $`\text{pc}(i)=\text{pc}(i\gg1)+(i\mathbin{\&}1)`$. Clearing the lowest set bit removes exactly one: $`\text{pc}(i)=\text{pc}(i\mathbin{\&}(i-1))+1`$. Both refer to a smaller index, so filling the table in increasing order is valid. A third view groups numbers by their highest bit: the numbers in $[2^k,2^{k+1})$ have counts equal to one plus the counts of $[0,2^k)$, which is how the table doubles.

**Hamming distance** between $a$ and $b$ is the popcount of $a\oplus b$: XOR marks the positions where they differ. **Total Hamming distance** over all pairs in an array of $n$ numbers is computed by **contribution**: for each bit position, if $c$ numbers have that bit set, that position contributes $c(n-c)$ differing pairs. Summing over the 32 positions gives $O(32n)$ instead of $O(n^2)$. The contribution technique (count, for each bit, how many pairs or subarrays it affects) recurs below.

## XOR algebra and the single-number family

XOR on $w$-bit numbers is addition in the vector space $\mathbb F_2^w$ (bit vectors over the field with two elements). The properties used in algorithms follow from that: XOR is **associative** and **commutative**, has **identity** 0 ($x\oplus0=x$), and every element is its own **inverse** ($x\oplus x=0$). Consequently the XOR of a multiset of numbers depends only on which values occur an odd number of times: pairs cancel regardless of their positions in the sequence, because commutativity lets us move the two copies next to each other and associativity lets us combine them first.

**Single number.** Every element appears twice except one; find it in $O(n)$ time and $O(1)$ extra space. XOR all elements: the pairs cancel and the single element remains. A hash set would also work in $O(n)$ time but $O(n)$ space.

**Missing number.** An array contains $n$ distinct numbers from $0..n$; one is missing. XOR all indices $0..n$ and all elements: every present number appears twice and cancels, leaving the missing one. The arithmetic alternative $n(n+1)/2-\sum a_i$ is equally good in Python; in fixed-width languages it can overflow, though the wrap-around error cancels if the arithmetic is modular, which is a good point to make. **Find the difference** (string $t$ is $s$ with one letter added and shuffled) is the same: XOR the character codes of both strings.

**Single number III.** Every element appears twice except two, $a$ and $b$; find both in $O(n)$ time and $O(1)$ space. XOR everything to get $s=a\oplus b\ne0$. Any set bit of $s$ is a position where $a$ and $b$ differ; take the lowbit $`d=s\mathbin{\&}(-s)`$. Partition all elements by whether they have bit $d$ set. Each pair of duplicates falls on the same side (equal numbers have equal bits), and $a$ and $b$ fall on different sides. XOR within one side gives one of them, say $a$; then $b=s\oplus a$.

**Single number II.** Every element appears three times except one, which appears once. XOR does not cancel triples, so count bits instead: for each position $i$, the number of elements with bit $i$ set is $3k$ plus the bit of the single element; so the single element's bit $i$ is that count modulo 3. With 32 positions this is $O(32n)$ time, $O(1)$ space. For negative numbers in Python, count the 32-bit patterns (`x & 0xFFFFFFFF`) and convert the result to signed at the end. The method generalizes to "every element appears $k$ times except one that appears $r$ times with $r\not\equiv0\pmod k$": the counts modulo $k$ are either $0$ or $r$ in each position.

There is also a constant-time-per-element **state machine** for $k=3$. For each bit position, the count modulo 3 is a state in $\lbrace 0,1,2\rbrace$ encoded by two bits, `ones` and `twos` (state 1 is `ones=1, twos=0`, state 2 is `ones=0, twos=1`). On input bit $x$, the transitions are $0\to1\to2\to0$ when $x=1$ and no change when $x=0$. They are realized for all 32 positions at once by

```python
# fragment
ones = (ones ^ x) & ~twos
twos = (twos ^ x) & ~ones
```

*Derivation.* In the first line, if `twos` is 0 the bit of `ones` toggles with $x$ (state $0\to1$ or $1\to$ "pending"); if `twos` is 1 the state is 2, and `ones` must stay 0 whatever $x$ is. In the second line, which uses the *new* `ones`, `twos` toggles with $x$ unless `ones` is now 1. Checking all six (state, input) combinations shows the pair follows $0\to1\to2\to0$. After processing all elements, positions where the single element has a 1 are in state 1, so `ones` is the answer. In an interview, the counting solution is the expected one; the state machine is an optional extension whose derivation (as a two-bit counter per position) is more convincing than its recitation.

**XOR swap.** `a ^= b; b ^= a; a ^= b` swaps two integers without a temporary. *Proof.* After the first line $a=a_0\oplus b_0$; after the second, $b=b_0\oplus a_0\oplus b_0=a_0$; after the third, $a=a_0\oplus b_0\oplus a_0=b_0$. It fails when both names refer to the same storage location (swapping `arr[i]` with `arr[j]` when $i=j$ zeros the element), it is slower than a register swap on modern processors, and in Python `a, b = b, a` is the idiom. It is worth knowing only as an illustration of XOR's self-inverse property.

**Prefix XOR.** As with sums, $P_i=a_0\oplus\dots\oplus a_{i-1}$ gives the XOR of any subarray as $P_r\oplus P_l$. Counting subarrays with XOR equal to $k$ uses a hash map of prefix values, exactly like subarray sums equal to $k$ (Chapter 111): for each $r$, add the number of earlier prefixes equal to $P_r\oplus k$. **Count triplets** $i< j\le k$ with $a_i\oplus\dots\oplus a_{j-1}=a_j\oplus\dots\oplus a_k$ reduces to pairs $i< k+1$ with $P_i=P_{k+1}$, each contributing $k-i$ choices of $j$.

## Reversal, addition and representation puzzles

**Reverse bits** of a 32-bit unsigned integer. Loop 32 times: shift the result left by one, add bit 0 of $x$, shift $x$ right. The result must be shifted *before* adding each new bit, so that the first bit read from $x$ (its least significant) ends up in position 31 after the remaining 31 shifts; shifting after adding would leave the result one position too high. A divide-and-conquer version swaps adjacent halves at every scale: swap the two 16-bit halves, then the bytes within each half (`(x & 0xFF00FF00) >> 8 | (x & 0x00FF00FF) << 8`), then nibbles, pairs, and single bits, five steps in all. When the function is called many times, a 256-entry lookup table of reversed bytes reverses four bytes and reassembles them.

**Sum of two integers without `+`.** Binary addition at each position produces a sum bit $a\oplus b$ (without carry) and a carry $`a\mathbin{\&}b`$ into the next position. So $`a+b=(a\oplus b)+((a\mathbin{\&}b)\ll1)`$, and repeating with the new pair until the carry is 0 computes the sum. *Termination.* For non-negative numbers, each iteration moves the lowest set bit of the carry at least one position up (the new carry is the old carry AND something, shifted left), so after at most $w$ iterations in fixed width the carry is shifted out. In Python, with negative numbers, the carry can grow forever (the infinite ones of a negative number never shift out), so the loop must run on 32-bit masked values and convert the final result to signed:

```python
# fragment
def add(a, b):
    M = 0xFFFFFFFF
    a, b = a & M, b & M
    while b:
        a, b = (a ^ b) & M, ((a & b) << 1) & M
    return a if a < 0x80000000 else a - (1 << 32)
```

This is a frequent source of failure in Python interviews, and explaining why the mask is needed (Python integers have unbounded width) is part of the expected answer. Subtraction is addition of the negation, $a-b=a+(\lnot b+1)$.

**Integer square roots and division without division** are sometimes asked as bit puzzles: division of non-negative integers by repeated subtraction of shifted divisors (long division in base 2), taking $O(w)$ steps: for $k$ from the top down, if $d\ll k\le$ the remainder, subtract it and set bit $k$ of the quotient. Overflow cases (dividing the most negative 32-bit value by $-1$) must be clamped as the problem states.

**Bitwise AND of a range.** The AND of all integers in $[l,r]$ is the common binary prefix of $l$ and $r$ followed by zeros: any bit below the highest position where they differ takes both values in the range (the range crosses a boundary where that lower block goes from all ones to all zeros). Compute it by shifting both right until equal, counting shifts, and shifting back; or by repeatedly clearing the lowest set bit of $r$ while $r>l$.

## Gray codes

A **Gray code** orders all $2^n$ bit strings of length $n$ so that consecutive strings differ in exactly one bit. The standard **reflected** Gray code is $g(i)=i\oplus(i\gg1)$. *Proof.* Going from $i$ to $i+1$ flips the trailing ones of $i$ and the zero above them: a block of bits $0\thinspace1^t$ becomes $1\thinspace0^t$, so $i\oplus(i+1)=1^{t+1}$ (in the low $t+1$ positions). Then $g(i)\oplus g(i+1)=(i\oplus(i+1))\oplus((i\oplus(i+1))\gg1)=1^{t+1}\oplus1^t$, which has exactly one set bit, at position $t$. The sequence is a permutation because $g$ is invertible: $i$ is the prefix XOR of $g$'s bits from the top, $i=g\oplus(g\gg1)\oplus(g\gg2)\oplus\cdots$.

The name "reflected" comes from the recursive construction: the code for $n$ bits is the code for $n-1$ bits with a 0 prepended, followed by the same code *reversed* with a 1 prepended. The junction differs only in the new top bit, and the end of the list differs from the start only in the top bit too, so the reflected code is cyclic. Gray codes are used where intermediate states of a changing counter are read asynchronously (rotary encoders, clock-domain crossing of counters), because a single-bit change cannot produce a wildly wrong transitional value; in algorithms they order an enumeration of subsets so that each step adds or removes one element, which turns an $O(n)$ recomputation per subset into an $O(1)$ update.

## Sets as bitmasks

A subset $S$ of a universe $\lbrace 0,\dots,n-1\rbrace$ is represented by the integer $\sum_{i\in S}2^i$. Set operations become single instructions: **union** `a | b`, **intersection** `a & b`, **difference** `a & ~b`, **symmetric difference** `a ^ b`, **complement** within the universe `full ^ a` where `full = (1 << n) - 1`, **membership** `a >> i & 1`, **subset test** $A\subseteq B$ as `a & b == a` (equivalently `a & ~b == 0`), and **size** as the popcount. For $n\le64$ on a 64-bit machine these are one instruction each; in Python, small integers are fast and large ones still give word-level parallelism.

**Enumerating all subsets.** The integers $0$ to $2^n-1$ are exactly the subsets of an $n$-element universe, so `for mask in range(1 << n)` visits each once. Listing the elements of each costs $O(n)$, for $O(n2^n)$ in total, which is optimal for listing them all (Chapter 118).

**Iterating over the set bits** of a mask in $O(\text{popcount})$ steps: while the mask is non-zero, take `low = mask & -mask`, process index `low.bit_length() - 1`, and clear it with `mask ^= low` (or `mask &= mask - 1`).

**Enumerating all submasks** of a mask $m$ in decreasing order:

```python
# fragment
sub = m
while True:
    visit(sub)
    if sub == 0:
        break
    sub = (sub - 1) & m
```

*Why it works.* The submasks of $m$ correspond to the integers $0..2^{|m|}-1$ written in the bit positions of $m$ (compressing $m$'s positions to consecutive ones). Decrementing $s$ in that compressed representation flips the lowest set bit of $s$ to 0 and all lower positions of $m$ to 1. Computing $s-1$ in the full representation does the same at the lowest set bit but also turns on bits *outside* $m$ below it; AND-ing with $m$ removes exactly those. So `(sub - 1) & m` is the next smaller submask, and the loop visits all $2^{|m|}$ of them in decreasing order, ending at 0 (which needs the explicit check because $`(0-1)\mathbin{\&}m=m`$ would restart the cycle).

**Total cost over all masks is $3^n$.** Summing $2^{|m|}$ over all masks $m$ counts pairs (submask, mask); each element independently is in neither, in the mask only, or in both, giving three choices per element: $\sum_m2^{|m|}=3^n$. So a DP that, for every mask, iterates over its submasks costs $O(3^n)$: about $3.5\times10^9$ for $n=20$, too slow in Python, while $n\le 13$ or 14 is comfortable. When the transition is a sum over submasks, the sum-over-subsets transform of Chapter 120 reduces the cost to $O(n2^n)$.

**Gosper's hack** enumerates all masks with exactly $k$ bits set in increasing order. Given such a mask $x$, the next one is computed by

```python
# fragment
c = x & -x                 # lowest set bit
r = x + c                  # carry ripples through the lowest block of ones
x = (((r ^ x) >> 2) // c) | r
```

*Why.* Let the lowest block of consecutive ones in $x$ have length $t$, starting at the lowbit $c$. Adding $c$ clears that block and sets the bit above it, giving $r$; this is the smallest change that increases $x$ while moving one bit up. The bits of the block that were cleared, minus the one that moved up, must be placed at the very bottom to make the next number as small as possible. $r\oplus x$ is a block of $t+1$ ones starting at $c$; shifting by 2 and dividing by $c$ moves it to the bottom and shortens it to $t-1$ ones; OR-ing with $r$ completes the next mask. It is useful for iterating over $k$-subsets in combinatorial searches; `itertools.combinations` is the idiomatic Python alternative.

### Check an entire interval of occupied slots

Number eight slots from 0 to 7, with slot 0 represented by the rightmost bit. A bit equal to 1 means occupied. Suppose slots 1 and 5 are occupied, so the state is binary $00100010$. Can a request reserve the three consecutive slots starting at slot 2?

First make three low bits equal to 1. The value $2^3-1=7$ is binary $111$. Shift it left by two places to get $00011100$. A bitwise AND retains positions where both operands have a 1. Applying it to the occupancy and request mask gives zero, so all three requested slots are free. A bitwise OR sets all bits from either operand. It produces $00111110$, preserving the old reservations and adding slots 2, 3 and 4.

A later request for slots 4 and 5 uses mask $00110000$. Both of those bits are already set, so that request fails. Validate the range before constructing the mask to keep bits inside the eight declared slots. In this example a successful empty reservation leaves the state as it was.

```python
def reserve_slots(occupied, start, length, width=8):
    if start < 0 or length < 0 or start + length > width:
        raise ValueError("reservation must fit the declared width")
    request_bits = ((1 << length) - 1) << start
    if occupied & request_bits:
        return None
    return occupied | request_bits

claimed = reserve_slots(0b00100010, 2, 3)
assert claimed == 0b00111110
assert reserve_slots(claimed, 4, 2) is None
assert reserve_slots(claimed, 8, 0) == claimed
```

For a fixed machine word, this uses a constant number of operations. With arbitrary-width integers, the number of machine words used to store and operate on the mask can grow with the declared width.

## Bitmask signatures and compact states

A mask often summarizes the relevant part of an object so that pairwise comparisons become constant time.

**Maximum product of word lengths.** Given words, find the maximum of $|u|\cdot|v|$ over pairs of words sharing no letters. Represent each word by the 26-bit mask of its letters; two words share no letter if and only if their masks AND to 0. Precomputing masks makes each pair test $O(1)$, for $O(n^2+L)$ total with $L$ the total length. Keeping only the longest word for each distinct mask (in a dictionary) can shrink $n$ considerably.

**Palindrome permutation.** A string's letters can be permuted into a palindrome if and only if at most one letter occurs an odd number of times. Toggling bit $c$ for each occurrence of letter $c$ tracks parities, and the condition is that the final mask has at most one bit set: `m & (m - 1) == 0`. XOR tracks parity because toggling twice returns to the starting value.

**Prefix parity masks.** Combining the parity mask with prefix states solves a family of substring problems. For **the longest substring in which every vowel appears an even number of times**, keep the parity mask of the five vowels for each prefix; a substring $s[l..r)$ has all-even vowel counts if and only if the prefix masks at $l$ and $r$ are equal; store the first index at which each of the 32 masks occurs and maximize $r-l$. For **counting "wonderful" substrings** (at most one letter among `a` to `j` with odd count), a substring qualifies if its two prefix masks are equal or differ in exactly one bit; for each prefix, add the counts of the previously seen equal mask and of the ten masks at Hamming distance one, for $O(10n)$ total.

**Smallest sufficient team.** Given required skills ($k\le16$) and people with skill sets, find a smallest team covering all skills. Map skills to bits; each person is a mask. DP over skill masks: `dp[mask]` is the smallest team covering `mask`, and for each person, `dp[mask | p]` can be updated from `dp[mask]` plus that person. With $2^{16}$ states and $n$ people this is $O(n2^k)$, and storing for each state the previous state and person reconstructs the team. This is a set-cover instance, NP-hard in general, made tractable by the small number of skills.

**N-queens with bitmasks.** Represent the occupied columns, the "down" diagonals and the "up" diagonals of the current row as three masks. The free positions are `~(cols | d1 | d2) & full`; iterate over them with the lowbit loop; when placing at bit $p$, recurse with `cols | p`, `(d1 | p) << 1` and `(d2 | p) >> 1` (the diagonals shift by one position per row). This replaces set lookups by a handful of integer operations per node and is several times faster in Python.

## Bitsets as word-level parallelism

A Python integer can serve as an array of bits on which shifts and logical operations act on 64 bits per machine instruction (more precisely, on the 30-bit digits CPython uses internally, still in C). **Subset sum** with target $T$: start with `bits = 1` (sum 0 reachable) and, for each element $x$, set `bits |= bits << x`; then sum $t$ is reachable if bit $t$ is set. Each update costs $O(T/w)$ word operations instead of $O(T)$ Python operations, so $n=200$ elements with $T=10^5$ takes milliseconds. Masking with `(1 << (T + 1)) - 1` after each step bounds the integer's size. The same idea speeds up reachability (rows of an adjacency matrix as bitsets, transitive closure in $`O(n^3/w)`$), and counting triangles (popcount of the AND of two neighbour bitsets). In C++ the `std::bitset` class makes the same technique explicit; mentioning the $1/w$ speed-up and its limits (the complexity class does not change) is a mark of fluency.

## Linear algebra over two elements: XOR bases

Since XOR is vector addition over $\mathbb F_2$, questions about XORs of subsets are linear-algebra questions. The set of all XORs of subsets of an array is the **span** of its elements, a vector subspace; its size is $2^r$ where $r$ is the **rank**. A **linear basis** can be maintained greedily: keep `basis[b]`, a vector whose highest set bit is $b$ (or empty). To insert $x$, scan from the top bit down; whenever $x$ has bit $b$ set and `basis[b]` exists, replace $x$ by $x\oplus$`basis[b]`; if $x$ reaches a bit $b$ with no basis vector, store it there; if $x$ becomes 0, it was already in the span. This is Gaussian elimination, one vector at a time, $O(w)$ per insertion.

**Maximum subset XOR.** Start from 0 and, from the top bit down, XOR in `basis[b]` whenever that increases the current value. *Why greedy is correct.* Basis vectors have distinct leading bits, so the decision for bit $b$ (whether the result has it set) is made by `basis[b]` alone without disturbing higher bits already decided, and taking the 1 at the highest possible position dominates all choices at lower positions. **Minimum non-zero subset XOR**, **the $k$-th smallest subset XOR** (after reducing the basis so that each leading bit appears in only one vector, the $k$-th smallest value corresponds to the binary digits of $k$ selecting basis vectors), and **whether a value is a subset XOR** follow similarly. These appear in quantitative-firm interviews and competitive programming; a related but different problem, the maximum XOR of *two* elements, is solved with a binary trie (Chapter 122) or with a greedy prefix-set method that fixes the answer bit by bit from the top.

## Theory of word-level algorithms

The sections above prove the bit identities one at a time. Three further results turn them into algorithms that interviewers at quantitative and systems-heavy firms ask about: transforms that make convolutions over XOR and over subsets fast, constant-time word operations without hardware support, and the analysis of bitset algorithms as parallelism of width $w$ (the machine word, 64 bits).

### The Walsh–Hadamard transform and XOR convolution

The **XOR convolution** of two functions on $n$-bit masks is $h(z)=\sum_{x\oplus y=z}f(x)g(y)$: for example, the number of pairs from two multisets whose XOR is $z$. Computed directly it costs $4^n$. The **Walsh–Hadamard transform** $\hat f(s)=\sum_x(-1)^{\mathrm{pc}(x\wedge s)}f(x)$, with $\mathrm{pc}$ the population count, diagonalises it.

The functions $\chi_s(x)=(-1)^{\mathrm{pc}(x\wedge s)}$ are the **characters** of the group of $n$-bit masks under XOR: $\chi_s(x\oplus y)=\chi_s(x)\chi_s(y)$, because the parity of the bits of $x\oplus y$ selected by $s$ is the sum modulo 2 of the parities for $x$ and $y$. Then

```math
\hat h(s)=\sum_z\chi_s(z)\sum_{x\oplus y=z}f(x)g(y)=\sum_{x,y}f(x)g(y)\chi_s(x)\chi_s(y)=\hat f(s)\thinspace\hat g(s),
```

the **convolution theorem**: XOR convolution becomes pointwise multiplication. The characters are orthogonal, $\sum_s\chi_s(x)\chi_s(y)=2^n[x=y]$ (for $x\ne y$, half of the masks $s$ give $+1$ and half $-1$, split by any bit where $x$ and $y$ differ), so applying the transform twice multiplies by $2^n$, and the inverse is the transform divided by $2^n$. The transform factorises over bits: processing one bit at a time with the butterfly $(a,b)\mapsto(a+b,a-b)$ computes it in $O(n2^n)$ operations, as the fast Fourier transform does for cyclic convolution, of which this is the analogue on $(\mathbb Z/2)^n$. AND and OR convolutions are diagonalised in the same way by the superset and subset zeta transforms of Chapter 120.

### Subset convolution

The **subset convolution** $h(S)=\sum_{T\subseteq S}f(T)g(S\setminus T)$ combines a set's disjoint splits; it appears in DPs over partitions (covering a set by disjoint pieces, Steiner trees on few terminals). Enumerating submasks costs $3^n$, by the identity proved earlier in this chapter. The zeta transform alone computes $\sum_{T\cup U=S}f(T)g(U)$, which allows overlapping $T$ and $U$. **Ranked** transforms fix this (Björklund, Husfeldt, Kaski and Koivisto, 2007): split $f$ by the size of its argument, $f_i(S)=f(S)[\vert S\vert=i]$, likewise $g$; zeta-transform each rank; for each total rank $k$ multiply pointwise $\sum_i\hat f_i\hat g_{k-i}$; Möbius-transform back; and read $h(S)$ from rank $\vert S\vert$. *Why it is exact:* the rank-$`k`$ result at $S$ counts pairs $T,U$ with $T\cup U=S$ and $\vert T\vert+\vert U\vert=k$; at $k=\vert S\vert$, $\vert T\cup U\vert=\vert T\vert+\vert U\vert$ forces $T\cap U=\emptyset$. The cost is $O(n^22^n)$ instead of $3^n$, which for $n=20$ is $4\times10^8$ against $3.5\times10^9$.

```python
import random, time

def t123_wht(a):
    """In-place Walsh-Hadamard transform: a[s] <- sum_x (-1)^popcount(x & s) a[x]."""
    a = list(a)
    h = 1
    while h < len(a):
        for i in range(0, len(a), 2 * h):
            for j in range(i, i + h):
                x, y = a[j], a[j + h]
                a[j], a[j + h] = x + y, x - y
        h *= 2
    return a

def t123_xor_convolution(f, g):
    F, G = t123_wht(f), t123_wht(g)
    H = t123_wht([x * y for x, y in zip(F, G)])
    return [v // len(f) for v in H]                      # the transform is its own inverse up to 2^n

t123_rng = random.Random(123)
for t123_bits in range(0, 9):
    n = 1 << t123_bits
    f = [t123_rng.randint(-5, 5) for _ in range(n)]
    g = [t123_rng.randint(-5, 5) for _ in range(n)]
    brute = [0] * n
    for x in range(n):
        for y in range(n):
            brute[x ^ y] += f[x] * g[y]
    assert t123_xor_convolution(f, g) == brute
t123_values = [t123_rng.randrange(1 << 12) for _ in range(5000)]
t123_hist = [0] * (1 << 12)
for v in t123_values:
    t123_hist[v] += 1
t123_pairs = t123_xor_convolution(t123_hist, t123_hist)
t123_target = t123_values[0] ^ t123_values[1]
t123_ordered = t123_pairs[t123_target] - (len(t123_values) if t123_target == 0 else 0)
t123_seen, t123_brute_pairs = {}, 0
for v in t123_values:                                   # count unordered pairs with XOR = target by hashing
    t123_brute_pairs += t123_seen.get(v ^ t123_target, 0)
    t123_seen[v] = t123_seen.get(v, 0) + 1
assert t123_ordered // 2 == t123_brute_pairs
print(f'XOR convolution matches brute force for sizes 1..256; pairs of 5,000 values with XOR {t123_target}: '
      f'{t123_ordered // 2} (hashing agrees)')
def t123_zeta(f, n):
    f = list(f)
    for i in range(n):
        for m in range(1 << n):
            if m >> i & 1:
                f[m] += f[m ^ (1 << i)]
    return f

def t123_mobius(f, n):
    f = list(f)
    for i in range(n):
        for m in range(1 << n):
            if m >> i & 1:
                f[m] -= f[m ^ (1 << i)]
    return f

def t123_subset_convolution(f, g, n):
    size = 1 << n
    pc = [bin(m).count('1') for m in range(size)]
    fr = [t123_zeta([f[m] if pc[m] == k else 0 for m in range(size)], n) for k in range(n + 1)]
    gr = [t123_zeta([g[m] if pc[m] == k else 0 for m in range(size)], n) for k in range(n + 1)]
    h = [0] * size
    for k in range(n + 1):
        hk = [sum(fr[i][m] * gr[k - i][m] for i in range(k + 1)) for m in range(size)]
        hk = t123_mobius(hk, n)
        for m in range(size):
            if pc[m] == k:
                h[m] = hk[m]
    return h

for t123_n in range(0, 8):
    size = 1 << t123_n
    f = [t123_rng.randint(-3, 3) for _ in range(size)]
    g = [t123_rng.randint(-3, 3) for _ in range(size)]
    brute = [sum(f[t] * g[m ^ t] for t in range(size) if t & m == t) for m in range(size)]
    assert t123_subset_convolution(f, g, t123_n) == brute
print('ranked zeta transforms compute subset convolution exactly for n = 0..7')

t123_DEBRUIJN = 0x077CB531                              # contains every 5-bit pattern exactly once, cyclically
t123_TABLE = [0] * 32
for i in range(32):
    t123_TABLE[((t123_DEBRUIJN << i) & 0xFFFFFFFF) >> 27] = i
def t123_ctz(x):
    return t123_TABLE[(((x & -x) * t123_DEBRUIJN) & 0xFFFFFFFF) >> 27]
assert all(t123_ctz(x) == (x & -x).bit_length() - 1 for x in [t123_rng.randrange(1, 1 << 32) for _ in range(10000)] + [1 << k for k in range(32)])
assert len({((t123_DEBRUIJN << i) & 0xFFFFFFFF) >> 27 for i in range(32)}) == 32
print('de Bruijn multiplication gives the index of the lowest set bit for all tested 32-bit words')
```

The XOR convolution through three transforms matches the $4^n$ double loop for every size from 1 to 256, and counts the pairs of 5,000 random 12-bit values with a given XOR (3,037 for the drawn target) in agreement with a hashing count. The ranked construction matches the direct $3^n$ subset convolution for every $n$ up to 7, and the de Bruijn lookup (next subsection) agrees with `bit_length` on 10,000 random words and all powers of two.

### Constant-time word operations: de Bruijn multiplication

The index of the lowest set bit (count trailing zeros) is one hardware instruction on modern processors (`tzcnt`, `bsf`), as are the population count and the highest set bit; Python exposes them as `int.bit_length` and, since 3.10, `int.bit_count`. Without hardware support, a classic trick computes it with one multiplication. A **de Bruijn sequence** $B(2,5)$ is a cyclic binary string of length 32 in which every 5-bit pattern appears exactly once as a window. Treat it as a 32-bit constant $D$ whose top five bits are zero. Isolate the lowest set bit, $x\wedge(-x)=2^k$; then $2^kD$ shifted right by 27 is the 5-bit window starting at position $k$, and since all windows differ, a 32-entry table maps it back to $k$. This is the word-RAM argument that the operations of Chapter 123 cost $O(1)$ each, which the analysis of Fenwick trees and bitmask DPs relies on.

### Bitsets: parallelism of width $w$

Operations on a bitset of $n$ bits stored in machine words cost $O(n/w)$, so algorithms whose inner loop is a Boolean operation over a row gain a factor $w$. Warshall's transitive closure with each row stored as a bitset does, for every intermediate vertex $k$ and every row $i$ that reaches $k$, one OR of row $k$ into row $i$: $O(n^3/w)$. Boolean matrix multiplication by the **method of the Four Russians** (Arlazarov, Dinic, Kronrod and Faradzhev, 1970) precomputes, for groups of $\log n$ rows, all $n$ possible OR combinations, saving another $\log n$ factor: $O(n^3/(w\log n))$. In Python, an integer is a bitset whose operations run in C over 30-bit digits, which gives the same effect: the subset-sum bitset of Chapter 119 and the closure below are an order of magnitude faster than loops over Boolean lists. The asymptotic class does not change, and for graphs it is often better to compute closure by a traversal from each vertex, $O(n(n+m))$, when the graph is sparse; bitsets win when the reachable sets are large.

```python
def t123_closure_bitset(n, edges):
    rows = [1 << i for i in range(n)]
    for u, v in edges:
        rows[u] |= 1 << v
    for k in range(n):                                   # Warshall: rows that reach k inherit k's row
        bit, row_k = 1 << k, rows[k]
        for i in range(n):
            if rows[i] & bit:
                rows[i] |= row_k
    return rows

def t123_closure_lists(n, edges):
    reach = [[i == j for j in range(n)] for i in range(n)]
    for u, v in edges:
        reach[u][v] = True
    for k in range(n):
        for i in range(n):
            if reach[i][k]:
                rk, ri = reach[k], reach[i]
                for j in range(n):
                    if rk[j]:
                        ri[j] = True
    return reach

t123_n = 300
t123_edges = [(t123_rng.randrange(t123_n), t123_rng.randrange(t123_n)) for _ in range(600)]
t123_t0 = time.perf_counter(); t123_fast = t123_closure_bitset(t123_n, t123_edges)
t123_t1 = time.perf_counter(); t123_slow = t123_closure_lists(t123_n, t123_edges)
t123_t2 = time.perf_counter()
assert all((t123_fast[i] >> j & 1) == t123_slow[i][j] for i in range(t123_n) for j in range(t123_n))
print(f'transitive closure of {t123_n} vertices: bitset rows {1e3 * (t123_t1 - t123_t0):.1f} ms, boolean lists {1e3 * (t123_t2 - t123_t1):.0f} ms; '
      f'average reachable set {sum(bin(r).count("1") for r in t123_fast) / t123_n:.0f} vertices')
```

On a random directed graph with 300 vertices and 600 edges, whose vertices reach 183 others on average, the bitset closure took 2.4 to 2.8 ms and the list version 37 to 67 ms in three recorded runs (the slower under load), and they agree on every pair.

## Python-specific pitfalls

Several mistakes recur in Python interviews and are worth listing as a checklist with reasons. Negative numbers have infinitely many leading ones: loops that shift until zero do not terminate, `bin(-5)` is `'-0b101'` rather than a two's complement string, and counting bits of a negative number requires choosing a width and masking. Results that must be 32-bit need masking at every step where they could exceed the width, and a final signed conversion. `~x` is $-x-1$, not "flip 32 bits"; for a 32-bit complement write `x ^ 0xFFFFFFFF`. `1 << n` for large $n$ creates a large integer silently rather than overflowing, which hides bugs that a fixed-width language would expose. Shifts bind more loosely than arithmetic (`1 << n - 1` is `1 << (n-1)`). Finally, clever bit tricks should be explained or wrapped in well-named helper functions: an interviewer who cannot verify a one-line expression will not give credit for it, and a set with a comment is often the better engineering answer. Bit tricks are justified when they change complexity (single number in $O(1)$ space, bitset DP), when the state must be hashable and compact (bitmask DP), or when the problem explicitly asks for them.

## Implementation laboratory

The laboratory implements each technique of the chapter and checks it against a direct definition on random and exhaustive inputs, including negative numbers and 32-bit boundary values.

```python
import random, itertools
from collections import Counter, defaultdict

rng = random.Random(123)
M32 = 0xFFFFFFFF
def signed32(u):
    return u - (1 << 32) if u & 0x80000000 else u
def popcount(x):
    return bin(x).count("1")          # int.bit_count() needs Python 3.10

# Identities: ~x == -x - 1, lowest-bit tricks, power of two and four.
for x in list(range(-300, 300)) + [rng.randint(-2**70, 2**70) for _ in range(2000)]:
    assert ~x == -x - 1
    if x != 0:
        low = x & -x
        assert low > 0 and low & (low - 1) == 0 and x % low == 0 and (x // low) % 2 != 0
        assert x & (x - 1) == x - low
for x in range(1, 5000):
    is_pow2 = x & (x - 1) == 0
    assert is_pow2 == (x in {1 << k for k in range(13)})
    pow4 = is_pow2 and (x.bit_length() - 1) % 2 == 0
    assert pow4 == (x in {4 ** k for k in range(7)}) == (is_pow2 and x % 3 == 1)
    assert (1 << (x - 1).bit_length()) == min(1 << k for k in range(14) if (1 << k) >= x)
    y = x ^ (x >> 1)
    assert (y & (y + 1) == 0) == all(a != b for a, b in zip(bin(x)[2:], bin(x)[3:]))

# Shifts and modulo in Python's infinite two's complement.
for x in range(-1000, 1000):
    for k in range(6):
        assert x >> k == x // 2 ** k and x & (2 ** k - 1) == x % 2 ** k

# Popcount: naive, Kernighan, SWAR, and DP tables.
def pc_kernighan(x):
    c = 0
    while x:
        x &= x - 1; c += 1
    return c
def pc_swar(x):
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) & M32) >> 24
for _ in range(20000):
    x = rng.getrandbits(32)
    assert pc_kernighan(x) == pc_swar(x) == popcount(x)
n = 5000
dp1 = [0] * (n + 1); dp2 = [0] * (n + 1)
for i in range(1, n + 1):
    dp1[i] = dp1[i >> 1] + (i & 1)
    dp2[i] = dp2[i & (i - 1)] + 1
assert dp1 == dp2 == [popcount(i) for i in range(n + 1)]

# Total Hamming distance by contribution.
def total_hamming(a):
    n = len(a); total = 0
    for b in range(32):
        c = sum(x >> b & 1 for x in a)
        total += c * (n - c)
    return total
for _ in range(200):
    a = [rng.getrandbits(10) for _ in range(rng.randint(0, 12))]
    assert total_hamming(a) == sum(popcount(x ^ y) for x, y in itertools.combinations(a, 2))
print("identities, popcount and contribution checks pass")
```

The single-number family, with the bit-count and state-machine solutions for triples:

```python
def single_number(a):
    r = 0
    for x in a:
        r ^= x
    return r

def single_number_iii(a):
    s = single_number(a)
    d = s & -s
    x = 0
    for v in a:
        if v & d:
            x ^= v
    return sorted((x, s ^ x))

def single_number_ii_count(a, k=3):
    r = 0
    for b in range(32):
        c = sum((v & M32) >> b & 1 for v in a)
        if c % k:
            r |= 1 << b
    return signed32(r)

def single_number_ii_fsm(a):
    ones = twos = 0
    for x in a:
        ones = (ones ^ x) & ~twos
        twos = (twos ^ x) & ~ones
    return ones

def missing_number(a):
    r = len(a)
    for i, x in enumerate(a):
        r ^= i ^ x
    return r

for _ in range(500):
    vals = rng.sample(range(-10**6, 10**6), rng.randint(1, 8))
    single, rest = vals[0], vals[1:]
    a = [single] + rest * 2; rng.shuffle(a)
    assert single_number(a) == single
    b = [single] + rest * 3; rng.shuffle(b)
    assert single_number_ii_count(b) == single_number_ii_fsm(b) == single
    if len(vals) >= 2:
        c = vals[:2] + vals[2:] * 2; rng.shuffle(c)
        assert single_number_iii(c) == sorted(vals[:2])
    n = rng.randint(1, 30); arr = list(range(n + 1)); m = arr.pop(rng.randrange(n + 1)); rng.shuffle(arr)
    assert missing_number(arr) == m

# Generalization: every value k times except one value r times (r % k != 0).
for k, r in [(4, 1), (5, 2), (4, 3)]:
    for _ in range(100):
        vals = rng.sample(range(-5000, 5000), 6)
        a = [vals[0]] * r + vals[1:] * k; rng.shuffle(a)
        res = 0
        for b in range(32):
            c = sum((v & M32) >> b & 1 for v in a) % k
            assert c in (0, r)
            if c:
                res |= 1 << b
        assert signed32(res) == vals[0]
print("single-number family passes")
```

Reversal, addition without `+`, range AND, and the XOR swap:

```python
def reverse_bits(x):
    r = 0
    for _ in range(32):
        r = (r << 1) | (x & 1); x >>= 1
    return r

def reverse_bits_dc(x):
    x = ((x >> 16) | (x << 16)) & M32
    x = ((x & 0xFF00FF00) >> 8) | ((x & 0x00FF00FF) << 8)
    x = ((x & 0xF0F0F0F0) >> 4) | ((x & 0x0F0F0F0F) << 4)
    x = ((x & 0xCCCCCCCC) >> 2) | ((x & 0x33333333) << 2)
    x = ((x & 0xAAAAAAAA) >> 1) | ((x & 0x55555555) << 1)
    return x

def add32(a, b):
    a, b = a & M32, b & M32
    steps = 0
    while b:
        a, b = (a ^ b) & M32, ((a & b) << 1) & M32
        steps += 1
    assert steps <= 32
    return signed32(a)

def range_and(l, r):
    shift = 0
    while l != r:
        l >>= 1; r >>= 1; shift += 1
    return l << shift

for _ in range(5000):
    x = rng.getrandbits(32)
    assert reverse_bits(x) == reverse_bits_dc(x) == int(format(x, "032b")[::-1], 2)
    a, b = rng.randint(-2**31, 2**31 - 1), rng.randint(-2**31, 2**31 - 1)
    assert add32(a, b) == signed32((a + b) & M32)
for l in range(0, 200):
    for r in range(l, min(l + 70, 260)):
        acc = -1
        for v in range(l, r + 1):
            acc &= v
        assert range_and(l, r) == acc
xs = [5, 9]
i = j = 0
xs[i] ^= xs[j]; xs[j] ^= xs[i]; xs[i] ^= xs[j]
assert xs[0] == 0          # XOR swap of a location with itself destroys the value
print("reversal, addition, range AND checks pass")
```

Gray codes, subset and submask enumeration, Gosper's hack:

```python
def gray(i):
    return i ^ (i >> 1)
def gray_inverse(g):
    i = 0
    while g:
        i ^= g; g >>= 1
    return i
def reflected(n):
    if n == 0:
        return [0]
    prev = reflected(n - 1)
    return prev + [(1 << (n - 1)) | x for x in reversed(prev)]

for n in range(1, 11):
    codes = [gray(i) for i in range(1 << n)]
    assert codes == reflected(n)
    assert sorted(codes) == list(range(1 << n))
    assert all(popcount(a ^ b) == 1 for a, b in zip(codes, codes[1:] + codes[:1]))
    assert all(gray_inverse(gray(i)) == i for i in range(1 << n))

def submasks(m):
    out, sub = [], m
    while True:
        out.append(sub)
        if sub == 0:
            break
        sub = (sub - 1) & m
    return out
for n in range(0, 9):
    total = 0
    for m in range(1 << n):
        s = submasks(m)
        assert s == sorted({x for x in range(1 << n) if x & m == x}, reverse=True)
        total += len(s)
    assert total == 3 ** n

def gosper(n, k):
    if k == 0:
        yield 0; return
    x = (1 << k) - 1
    while x < 1 << n:
        yield x
        c = x & -x
        r = x + c
        x = (((r ^ x) >> 2) // c) | r
for n in range(0, 11):
    for k in range(0, n + 1):
        got = list(gosper(n, k))
        want = sorted(sum(1 << i for i in comb) for comb in itertools.combinations(range(n), k))
        assert got == want
print("Gray code, submask (3^n) and Gosper checks pass")
```

Bitmask signatures, prefix parity masks, set cover over skills, bitmask N-queens, and the bitset subset sum:

```python
def max_product(words):
    best_by_mask = {}
    for w in words:
        m = 0
        for ch in w:
            m |= 1 << (ord(ch) - 97)
        best_by_mask[m] = max(best_by_mask.get(m, 0), len(w))
    items = list(best_by_mask.items()); best = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[i][0] & items[j][0] == 0:
                best = max(best, items[i][1] * items[j][1])
    return best
for _ in range(300):
    words = ["".join(rng.choice("abcdefg") for _ in range(rng.randint(1, 5))) for _ in range(rng.randint(0, 8))]
    brute = max([len(u) * len(v) for u, v in itertools.combinations(words, 2) if not set(u) & set(v)], default=0)
    assert max_product(words) == brute

def longest_even_vowels(s):
    first = {0: 0}; mask = 0; best = 0
    for i, ch in enumerate(s, 1):
        j = "aeiou".find(ch)
        if j >= 0:
            mask ^= 1 << j
        if mask in first:
            best = max(best, i - first[mask])
        else:
            first[mask] = i
    return best

def wonderful(s):
    count = Counter({0: 1}); mask = 0; total = 0
    for ch in s:
        mask ^= 1 << (ord(ch) - 97)
        total += count[mask]
        for b in range(10):
            total += count[mask ^ (1 << b)]
        count[mask] += 1
    return total

for _ in range(300):
    s = "".join(rng.choice("abeiou") for _ in range(rng.randint(0, 25)))
    brute = max([r - l for l in range(len(s) + 1) for r in range(l, len(s) + 1)
                 if all(s[l:r].count(v) % 2 == 0 for v in "aeiou")])
    assert longest_even_vowels(s) == brute
    t = "".join(rng.choice("abcd") for _ in range(rng.randint(1, 18)))
    brute_w = sum(1 for l in range(len(t)) for r in range(l + 1, len(t) + 1)
                  if sum(v % 2 for v in Counter(t[l:r]).values()) <= 1)
    assert wonderful(t) == brute_w

def smallest_team(req_skills, people):
    idx = {s: i for i, s in enumerate(req_skills)}; full = (1 << len(req_skills)) - 1
    masks = [sum(1 << idx[s] for s in p if s in idx) for p in people]
    dp = {0: []}
    for i, pm in enumerate(masks):
        for m, team in list(dp.items()):
            nm = m | pm
            if nm not in dp or len(dp[nm]) > len(team) + 1:
                dp[nm] = team + [i]
    return dp[full]
for _ in range(150):
    k = rng.randint(1, 5); skills = [f"s{i}" for i in range(k)]
    people = [[s for s in skills if rng.random() < 0.4] for _ in range(rng.randint(1, 6))]
    if set().union(*map(set, people)) != set(skills):
        continue
    best = min(r for r in range(1, len(people) + 1) for c in itertools.combinations(people, r)
               if set().union(*map(set, c)) == set(skills))
    team = smallest_team(skills, people)
    assert len(team) == best and set().union(*(set(people[i]) for i in team)) == set(skills)

def n_queens(n):
    full = (1 << n) - 1
    def go(cols, d1, d2):
        if cols == full:
            return 1
        total, free = 0, ~(cols | d1 | d2) & full
        while free:
            p = free & -free; free ^= p
            total += go(cols | p, ((d1 | p) << 1) & full, (d2 | p) >> 1)
        return total
    return go(0, 0, 0)
assert [n_queens(n) for n in range(1, 11)] == [1, 0, 0, 2, 10, 4, 40, 92, 352, 724]

def subset_sum_bits(a, T):
    bits, cap = 1, (1 << (T + 1)) - 1
    for x in a:
        bits = (bits | (bits << x)) & cap
    return bits >> T & 1 == 1
for _ in range(300):
    a = [rng.randint(1, 20) for _ in range(rng.randint(0, 8))]; T = rng.randint(0, 60)
    brute = any(sum(c) == T for r in range(len(a) + 1) for c in itertools.combinations(a, r))
    assert subset_sum_bits(a, T) == brute
print("signatures, parity masks, team DP, N-queens and bitset checks pass")
```

The XOR linear basis, with maximum subset XOR, span size and membership, against enumeration of all subsets:

```python
class XorBasis:
    def __init__(self, bits=20):
        self.b = [0] * bits
    def insert(self, x):
        for i in reversed(range(len(self.b))):
            if not x >> i & 1:
                continue
            if self.b[i] == 0:
                self.b[i] = x
                return True
            x ^= self.b[i]
        return False                      # already in the span
    def max_xor(self):
        r = 0
        for i in reversed(range(len(self.b))):
            if (r ^ self.b[i]) > r:
                r ^= self.b[i]
        return r
    def contains(self, x):
        for i in reversed(range(len(self.b))):
            if x >> i & 1 and self.b[i]:
                x ^= self.b[i]
        return x == 0
    def rank(self):
        return sum(1 for v in self.b if v)

for _ in range(300):
    a = [rng.getrandbits(rng.randint(1, 10)) for _ in range(rng.randint(0, 10))]
    span = {0}
    for x in a:
        span |= {s ^ x for s in span}
    B = XorBasis(10)
    for x in a:
        B.insert(x)
    assert B.max_xor() == max(span) and 2 ** B.rank() == len(span)
    assert all(B.contains(v) == (v in span) for v in range(1 << 10))
print("XOR basis checks pass")
```

All checks pass in the recorded run. Two results are worth noting because they are easy to state wrongly. The submask enumeration visits exactly $3^n$ (mask, submask) pairs for every $n$ up to 8, matching the counting argument, and the addition loop never needed more than 32 iterations on 5,000 random signed pairs once values were masked to 32 bits, which is the bound the termination argument gives. The XOR swap of a location with itself does zero it, which is the reason to avoid the trick on array elements.

## Interview questions with model answers

**"How is $-5$ represented in 32-bit two's complement, and why is that representation used?"** As $2^{32}-5$, the pattern `1111...1011`: flip the bits of 5 (`...0101` becomes `...1010`) and add 1. Two's complement makes signed and unsigned addition, subtraction and multiplication the same operations modulo $2^w$, gives a single zero, and makes the sign the top bit.

**"Why does `x & (x - 1)` remove the lowest set bit?"** Subtracting one borrows through the trailing zeros, turning the lowest 1 into 0 and the zeros below into ones while leaving the higher bits unchanged; the AND keeps the unchanged higher bits and clears everything from that position down.

**"How do you count set bits, and which method do you prefer?"** A built-in (`bin(x).count('1')` or `int.bit_count()` in Python 3.10+, `__builtin_popcount` in C), Kernighan's loop for an explanation in $O(\text{popcount})$, or the divide-and-conquer method without branches. For all numbers up to $n$, the DP $`\text{pc}(i)=\text{pc}(i\gg1)+(i\mathbin{\&}1)`$.

**"Why does XOR find the single number?"** XOR is associative and commutative with $x\oplus x=0$ and $x\oplus0=x$, so the XOR of the array is the XOR of the values that appear an odd number of times; with every other value appearing twice, that is the single one.

**"What goes wrong with bit tricks in Python that would work in Java?"** Integers are unbounded and negative numbers behave as if they had infinitely many leading ones, so loops that shift until zero do not terminate on negatives, results do not wrap at 32 bits, and `~x` is $-x-1$. Masking with `0xFFFFFFFF` and converting to signed at the end emulates 32-bit arithmetic.

**"How do you iterate over all subsets of a set of size 20 that are submasks of a given mask?"** `sub = (sub - 1) & mask` from `sub = mask` down to 0; iterating over all masks and their submasks costs $3^n$ in total, which for $n=20$ is about $3.5\times10^9$ and too slow, so a sum-over-subsets transform or a different state is needed.

**"When are bitmasks the right choice over sets?"** When the universe is small (up to about 20 for DP states, up to 64 for word-sized sets), when the state must be hashable and compact (DP keys), when set operations dominate the cost, or when word-level parallelism changes the running time (bitsets). Otherwise, a set is more readable.

## Hard interview questions with worked answers

**Q1. "Given an array where every element appears three times except one, which appears once, find it in linear time and constant space, and handle negative numbers in Python."** Count, for each of the 32 bit positions, how many elements have that bit set (using `v & 0xFFFFFFFF` so that negatives contribute their 32-bit patterns); the single element's bit is the count modulo 3. Assemble the 32-bit result and convert to signed. Time $O(32n)$, space $O(1)$. If asked for a faster constant, derive the two-bit counter `ones`, `twos` per position. A follow-up asks for the general case "every element appears $k$ times except one appearing $r$ times": counts modulo $k$ are 0 or $r$, so a set bit is detected by a non-zero remainder.

```python
assert single_number_ii_count([-2, -2, 1, 1, 4, 1, 4, 4, -4, -2]) == -4
assert single_number_ii_fsm([-2, -2, 1, 1, 4, 1, 4, 4, -4, -2]) == -4
```

**Q2. "Count the substrings of a string over `a`–`j` in which at most one letter occurs an odd number of times."** The parity of each letter's count in a substring is the XOR of two prefix parity masks. A substring qualifies when the two masks are equal (all even) or differ in exactly one bit. Scanning prefixes, keep a counter of the masks seen; for each new prefix mask, add the count of the same mask and of the ten masks obtained by flipping one bit. Time $O(10n)$, space $O(2^{10})$. Brute force over substrings is $O(n^2)$ with incremental counts, and the laboratory checks the fast version against it.

```python
assert wonderful("aba") == 4 and wonderful("aabb") == 9 and wonderful("he") == 2
```

**Q3. "Find the maximum XOR obtainable by XOR-ing any subset of an array of 64-bit numbers."** The set of subset XORs is the span of the numbers over $\mathbb F_2$. Build a linear basis by Gaussian elimination (insert each number, reducing by existing basis vectors with the same leading bit), then greedily XOR basis vectors from the highest leading bit down whenever the result increases. Time $O(64n)$. The greedy is correct because each basis vector is the only one with its leading bit, so choosing it decides that bit without affecting higher ones, and a higher set bit beats any combination of lower ones.

```python
B = XorBasis(8)
for v in [9, 8, 5]:
    B.insert(v)
assert B.max_xor() == 13 and B.rank() == 3
```

**Q4. "Given $n\le 10^5$ numbers below $2^{20}$, count pairs $(i< j)$ with $`a_i\mathbin{\&}a_j=0`$."** For each number $x$, the valid partners are numbers whose masks are submasks of the complement $\bar x$ (within 20 bits). Compute $f[m]$ = number of elements equal to $m$, then the sum-over-subsets transform $F[m]=\sum_{s\subseteq m}f[s]$ in $O(20\cdot2^{20})$ (Chapter 120); the number of ordered pairs is $\sum_xF[\bar x]$, from which we subtract the pairs of an element with itself (only $x=0$ satisfies $`x\mathbin{\&}x=0`$) and halve. Enumerating submasks per element would cost up to $2^{20}$ each. This combines the representation (masks), the counting argument (complements), and the transform, and an interviewer can follow up by asking for the pairs with AND equal to a given value.

```python
def count_and_zero_pairs(a, bits):
    F = [0] * (1 << bits)
    for x in a:
        F[x] += 1
    for b in range(bits):
        for m in range(1 << bits):
            if m >> b & 1:
                F[m] += F[m ^ (1 << b)]
    full = (1 << bits) - 1
    ordered = sum(F[full ^ x] for x in a) - a.count(0)
    return ordered // 2
for _ in range(100):
    a = [rng.getrandbits(6) for _ in range(rng.randint(0, 15))]
    assert count_and_zero_pairs(a, 6) == sum(1 for x, y in itertools.combinations(a, 2) if x & y == 0)
```

**Q5. "Implement integer division of 32-bit signed integers without `*`, `/` or `%`, truncating toward zero, and clamp overflow."** Work with absolute values and the sign separately. For $k$ from 31 down to 0, if $(|d|\ll k)\le$ the remaining dividend, subtract it and add $2^k$ to the quotient: base-2 long division, $O(32)$ steps. Apply the sign; the only overflow is $-2^{31}/(-1)=2^{31}$, which must be clamped to $2^{31}-1$. In Python, the unbounded integers make the shifted divisor safe; in a fixed-width language, compare $(\text{dividend}\gg k)\ge|d|$ instead to avoid overflowing the shift.

```python
def divide(a, b):
    if a == -2**31 and b == -1:
        return 2**31 - 1
    neg = (a < 0) != (b < 0)
    a, b = abs(a), abs(b); q = 0
    for k in range(31, -1, -1):
        if (a >> k) >= b:
            a -= b << k; q |= 1 << k
    return -q if neg else q
for _ in range(3000):
    a, b = rng.randint(-2**31, 2**31 - 1), rng.choice([1, -1]) * rng.randint(1, 2**rng.randint(1, 31))
    want = (abs(a) // abs(b)) * (1 if (a < 0) == (b < 0) else -1)
    assert divide(a, b) == max(-2**31, min(2**31 - 1, want))
```

## Exercises

**Exercise 123.1.** Write $-1$, $-2$ and $-2^{31}$ as 32-bit patterns in hex, and explain why $-(-2^{31})$ overflows.

*Solution.* $-1$ is `0xFFFFFFFF`; $-2$ is `0xFFFFFFFE` (flip `0x00000002` to `0xFFFFFFFD` and add 1); $-2^{31}$ is `0x80000000`. Negating `0x80000000` flips it to `0x7FFFFFFF` and adds 1, giving `0x80000000` again: the positive value $2^{31}$ is outside the range, so the result wraps to the same pattern.

**Exercise 123.2.** Prove that for $x\ne0$, $`x\mathbin{\&}(-x)`$ is a power of two that divides $x$, and that $`x/(x\mathbin{\&}-x)`$ is odd.

*Solution.* By the borrow argument, $`x\mathbin{\&}(-x)=2^t`$ where $t$ is the number of trailing zeros of $x$. Then $x=2^t\cdot q$ where $q$ is $x$ shifted right by $t$, whose bit 0 is the lowest set bit of $x$, so $q$ is odd. The laboratory checks both facts on random integers of both signs.

**Exercise 123.3.** Give an $O(1)$ expression that turns off the rightmost run of consecutive ones of a positive integer (for example, `10111000` becomes `10000000`).

*Solution.* `((x | (x - 1)) + 1) & x`. `x | (x - 1)` fills the trailing zeros with ones, so the rightmost run extends down to bit 0; adding 1 clears that whole run and sets the bit above it; AND-ing with $x$ removes that new bit (it was 0 in $x$, since it is just above the run) and keeps the higher bits.

```python
for x in range(1, 3000):
    b = bin(x)[2:]
    k = len(b.rstrip("0")); j = len(b[:k].rstrip("1"))
    want = int(b[:j] + "0" * (len(b) - j), 2) if j else 0
    assert ((x | (x - 1)) + 1) & x == want
```

**Exercise 123.4.** Show that the number of 1 bits summed over all integers from $0$ to $2^k-1$ is $k2^{k-1}$, and compute the total number of set bits from 1 to $n$ in $O(\log n)$.

*Solution.* Each of the $k$ positions is 1 in exactly half of the $2^k$ numbers. For general $n$, count per position $b$: in the numbers $0..n$, bit $b$ cycles with period $2^{b+1}$, being 1 in the second half of each period, so the count is $\lfloor (n+1)/2^{b+1}\rfloor 2^b+\max(0,\ (n+1)\bmod 2^{b+1}-2^b)$. Summing over $b\le\log_2n$ gives $O(\log n)$.

```python
def ones_upto(n):
    total, b = 0, 0
    while (1 << b) <= n:
        period = 1 << (b + 1)
        total += (n + 1) // period * (1 << b) + max(0, (n + 1) % period - (1 << b))
        b += 1
    return total
assert all(ones_upto(n) == sum(popcount(i) for i in range(n + 1)) for n in range(0, 600))
```

**Exercise 123.5.** An array of length $n+1$ contains values in $1..n$; exactly one value is repeated, possibly several times (so some values may be missing), and the array must not be modified. Why do XOR tricks fail here, and what works in $O(1)$ extra space?

*Solution.* XOR cancellation needs to know how often each value occurs; when the duplicate can appear an unknown number of times and other values may be missing, the XOR of all elements and $1..n$ mixes the missing and repeated values. Two $O(1)$-space methods work: Floyd's cycle detection on the function $i\mapsto a_i$ (Chapter 112), and binary search on the value with counting (for a candidate $m$, more than $m$ elements are $\le m$ if and only if the duplicate is $\le m$), which costs $O(n\log n)$. A bit-by-bit variant compares, for each bit, the count of elements with that bit set against the count among $1..n$: positions where the array has more ones are exactly the duplicate's set bits.

**Exercise 123.6.** Prove that the reflected Gray code is cyclic: $g(2^n-1)$ and $g(0)$ differ in exactly one bit.

*Solution.* $g(0)=0$ and $g(2^n-1)=(2^n-1)\oplus(2^{n-1}-1)=2^{n-1}$, which has exactly one set bit.

**Exercise 123.7.** Generate the sequence of subsets of $\lbrace 0,\dots,n-1\rbrace$ in Gray-code order and report, for each step, which element is added or removed. Why is this useful for computing, for every subset, a sum of pairwise interactions?

*Solution.* At step $i\ge1$ the changed element is the index of the lowest set bit of $i$ (from the proof: the flipped position is the number of trailing ones of $i-1$, which equals the number of trailing zeros of $i$). Whether it is added or removed is read from the new code. With pairwise interactions $w_{jk}$, adding element $j$ changes the total by $\sum_{k\in S}w_{jk}$, which costs $O(n)$ per step (or $O(1)$ with maintained per-element sums updated in $`O(n)`$), instead of $O(n^2)$ to recompute; over all $2^n$ subsets that is $O(n2^n)$.

```python
n = 6
codes = [gray(i) for i in range(1 << n)]
for i in range(1, 1 << n):
    j = ((i & -i).bit_length() - 1)
    assert codes[i] ^ codes[i - 1] == 1 << j
```

**Exercise 123.8.** Using the contribution technique, compute the sum over all pairs $i< j$ of $a_i\oplus a_j$ in $O(32n)$.

*Solution.* For bit $b$ with $c$ elements having it set, exactly $c(n-c)$ pairs have bit $b$ set in their XOR, contributing $c(n-c)2^b$. Sum over $b$.

```python
def pair_xor_sum(a):
    n = len(a)
    return sum((c := sum(x >> b & 1 for x in a)) * (n - c) << b for b in range(32))
for _ in range(200):
    a = [rng.getrandbits(12) for _ in range(rng.randint(0, 10))]
    assert pair_xor_sum(a) == sum(x ^ y for x, y in itertools.combinations(a, 2))
```

**Exercise 123.9.** Show that the XOR of all pairwise ANDs $`a_i\mathbin{\&}b_j`$ (over all $i,j$ of two arrays) equals $`(\bigoplus_ia_i)\mathbin{\&}(\bigoplus_jb_j)`$.

*Solution.* Work bit by bit. At a fixed position, $`a_i\mathbin{\&}b_j`$ is the product of the bits, and XOR is addition modulo 2, so the XOR over all pairs is $\sum_i\sum_ja_ib_j=(\sum_ia_i)(\sum_jb_j)\pmod 2$ (distributivity in $\mathbb F_2$), which is the AND of the two XORs at that position.

```python
for _ in range(300):
    A = [rng.getrandbits(8) for _ in range(rng.randint(1, 6))]
    Bv = [rng.getrandbits(8) for _ in range(rng.randint(1, 6))]
    lhs = 0
    for x in A:
        for y in Bv:
            lhs ^= x & y
    assert lhs == single_number(A) & single_number(Bv)
```

**Exercise 123.10.** In the subset-sum bitset, why is the update `bits | (bits << x)` correct for 0/1 items (each used at most once), while the array DP must iterate targets in decreasing order?

*Solution.* The shift reads the old value of `bits` entirely before the OR assigns the new value, so each sum is extended by $x$ at most once per item. The array DP updates in place; iterating upwards would let `dp[t]` read a `dp[t - x]` that was already updated by the same item, reusing it. Decreasing order reads only old values, which is what the whole-word shift does automatically.

**Exercise 123.11.** Prove that for a mask $m$ with $k$ set bits, the loop `sub = (sub - 1) & m` starting at $m$ produces each of the $2^k$ submasks exactly once before reaching 0.

*Solution.* Define the compression map that reads the bits of a submask at $m$'s positions as a $k$-bit number; it is a bijection between submasks and $0..2^k-1$ and preserves order. The step `(sub - 1) & m` corresponds to subtracting 1 in the compressed number: the lowest set bit of `sub` (necessarily at a position of $m$) becomes 0, the positions of $m$ below it become 1 (they were 0 in `sub`, borrowed to 1 by the subtraction, and kept by the AND), the non-$`m`$ positions below it become 0 after the AND, and higher positions are unchanged. So the loop visits compressed values $2^k-1,2^k-2,\dots,0$, each once.

**Exercise 123.12.** Design a function that returns the next larger integer with the same number of set bits as $x$ and explain each step on $x=$ `0b0110_1100`.

*Solution.* Gosper's hack: $`c=x\mathbin{\&}-x=`$ `0b100`; $r=x+c=$ `0b0111_0000` (the run `11` at bits 2–3 carried into bit 4); $r\oplus x=$ `0b0001_1100` (the run and the new bit); shifting right by 2 gives `0b111` and dividing by $c=4$ gives `0b1`; OR with $r$ gives `0b0111_0001`, which has four set bits and is the next such number.

```python
x = 0b01101100
c = x & -x; r = x + c; nxt = (((r ^ x) >> 2) // c) | r
assert nxt == 0b01110001 == min(y for y in range(x + 1, 512) if popcount(y) == popcount(x))
```

## Fundamentals and follow-up

### Bit masks and powers of two

**Fundamentals.** For the nonnegative integer $x=6$, clear its lowest set bit using $`x\mathbin{\&}(x-1)`$. What is the result?

**Follow-up.** Explain the binary identity and use it to test for a power of two among nonnegative integers.

### Worked solutions

**Fundamentals.** In binary, 6 is 110 and 5 is 101. Their bitwise AND is 100, which is 4.

**Follow-up.** Subtracting one clears the lowest one bit and turns every lower zero into a one. Higher bits stay unchanged. AND with the original preserves the higher bits and clears the lowest one bit and all lower positions. A positive integer is a power of two exactly when this operation yields zero. Check positivity explicitly so zero is excluded.

## Further reading

Henry S. Warren Jr., *Hacker's Delight* (2nd edition, 2012): chapters 2 (basics, including the rightmost-bit identities), 5 (counting bits), 7 (rearranging bits, including reversal) and 13 (Gray code); the standard reference for every identity in this chapter. Donald Knuth, *The Art of Computer Programming*, Volume 4A (2011), section 7.1.3 ("Bitwise tricks and techniques"), with Gosper's hack and broadword computing, and section 7.2.1.1 on Gray codes. Frank Gray's patent "Pulse code communication" (US 2,632,058, 1953) introduced the reflected binary code. The Python documentation of integer types ("Bitwise Operations on Integer Types" in the standard library reference) states the infinite two's complement semantics. For XOR bases and related linear algebra over $\mathbb F_2$, see the treatment of Gaussian elimination in any linear algebra text (Chapter 1 of the ML part) and the "XOR basis" article of the CP-Algorithms collection; for sum-over-subsets transforms, Chapter 120.

**Primary course material (Appendix G).** [G04: Competitive Programmer's Handbook](source:G04).
