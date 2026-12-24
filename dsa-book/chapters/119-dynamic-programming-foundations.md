# Dynamic programming: foundations and core families

A purse contains two coins with the same value. Depending on the question, you may be counting combinations of denominations, sequences of payments, or subsets of the physical coins. Those choices can give different answers even on an input of three items.

**Dynamic programming** (DP) solves a problem by first solving smaller versions of it and keeping their results in a table. The most important step comes before any code: say in words what one entry of the table means. Then find out which smaller answers are needed for an entry, and which entries are known from the beginning. If the solution itself is wanted and not only its value, also decide how to recover it from the table.

## From brute force to dynamic programming

**Start with a recursion that is obviously correct.** Take a staircase with $n$ steps, where each move climbs one or two steps. In how many ways can we climb it? Let $f(n)$ be this number. The first move climbs either one step, and $n-1$ remain, or two steps, and $n-2$ remain. These cases do not overlap and cover everything, so

```math
f(n)=f(n-1)+f(n-2),\qquad f(0)=f(1)=1.
```

The value $f(0)=1$ says that there is one way to climb nothing, which is to do nothing. The recursion is correct, but a program that follows it literally is very slow. It computes the same values again and again, and the number of calls grows like $1.618^n$.

It helps to see the repetition once. To compute $f(4)$, the function calls $f(3)$ and $f(2)$. The call $f(3)$ calls $f(2)$ and $f(1)$. So $f(2)$ is computed twice, from the beginning each time.

```text
f(4)
├── f(3)
│   ├── f(2) ── f(1), f(0)
│   └── f(1)
└── f(2) ── f(1), f(0)          the same work again
```

Let $C(n)$ be the number of calls, counting the first one. Each of $f(0)$ and $f(1)$ is one call, and $C(n)=1+C(n-1)+C(n-2)$. This gives 1, 1, 3, 5, 9, 15 calls for $n=0,\dots,5$. For $n=30$ it gives 2,692,537 calls, although only the 31 values $f(0),\dots,f(30)$ are ever needed. Dynamic programming is the decision to compute each of these values once and to remember it.

**Identify the state.** The arguments of the recursion are called the **state**. Here the state is one number, the steps that remain. It has only $n+1$ possible values, although the recursion makes an exponential number of calls. Two properties make DP possible. **Overlapping subproblems** means that the same state is needed many times. **Optimal substructure** means that the answer for a state can be built from the answers for smaller states.

A state must contain enough information, but no more than that. If two situations with the same state can have different futures, something is missing, and the state must be enlarged. If the state contains something that does not affect the future, such as the list of all earlier moves, remove it, because it only creates more states. Finding the smallest state that is still sufficient is the main skill in this chapter.

Two small tests make "sufficient" concrete. Suppose the rule changes, and you may not take two double steps in a row. Standing on stair 4 no longer tells you which moves are allowed, because it matters whether you arrived by a double step. The stair number is now insufficient, and the state must be the pair (stair, whether the last move was double). In the other direction, suppose the state contains the stair and the full list of moves so far. The answers would be correct, but two different lists that reach stair 4 have the same future, so the list is redundant and destroys the savings.

The question to ask is: *if two histories arrive at the same state, is every future decision equally possible and equally valuable for both?* If the answer is yes, the state is sufficient.

**Memoize, or work from the top down.** Keep the recursion, but store the result of each state when it is computed for the first time, for example in a dictionary or with `functools.cache`. When it is needed again, look it up. Each state is then computed once, so the running time is the number of states times the work for one state (Chapter 108). This is the shortest way from the recursion to a fast program, and it computes only the states that are really needed. The disadvantages are the cost of the function calls and the limit on the depth of recursion in Python.

Here is the same recursion with a memory. The only additions are the lookup at the start and the assignment at the end.

```python
def stairs_memo(n):
    memo = {0: 1, 1: 1}
    def f(i):
        if i not in memo:
            memo[i] = f(i - 1) + f(i - 2)
        return memo[i]
    return f(n)

assert [stairs_memo(n) for n in range(6)] == [1, 1, 2, 3, 5, 8]
```

There are $n+1$ states and each one does one addition, so the time is $O(n)$. The second time a value is requested, the answer comes from the dictionary.

**Tabulate, or work from the bottom up.** Fill a table with a loop, in an order in which everything that an entry needs is already there. For the stairs, set `dp[0] = dp[1] = 1` and compute `dp[i] = dp[i-1] + dp[i-2]` for $i=2,\dots,n$. There is no recursion, and the loop is usually faster in Python. Because the order is visible, we can also see which old entries are no longer needed and save memory.

The states can be drawn as a graph, with an arrow from each state to the states that need it. There is no cycle, since a state cannot need itself. The order of filling the table is a topological order of this graph (Chapter 116).

For $n=5$ the table is filled from left to right:

| $i$ | 0 | 1 | 2 | 3 | 4 | 5 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| `dp[i]` | 1 | 1 | 2 | 3 | 5 | 8 |

Each new entry adds the two entries on its left. Since only those two are used, two variables can replace the whole table.

**State five things aloud in an interview.** First, what an entry means, in words, such as "`dp[i]` is the largest amount that can be robbed from the first $`i`$ houses". Second, the **transition**, the rule that computes an entry from others, with one sentence of justification, usually by asking what the last decision was. Third, the **base cases**, the entries known without computing. Fourth, the order of filling. Fifth, which entry is the answer. Most mistakes come from a difference between the stated meaning and the code. "The first $`i`$ elements" and "ending at element $`i`$" are two different meanings, and writing the chosen one down prevents mixing them.

**Reconstruct the solution.** The table contains the best *value*. To get the choices that lead to it, there are two methods. Store at every state which choice was the best one. Or, when the table is full, start at the answer, find out which earlier entry it came from, go there, and repeat until a base case is reached.

The house-robber table in the next section shows both the filling and the walk back on five numbers.

**Save memory.** If an entry needs only a few entries just before it, the older ones can be forgotten. The staircase needs two variables, and a table with two indices often needs only two rows. The price is that the walk back is no longer possible, since the entries are gone. For the longest common subsequence there is a method that recovers the solution with little memory all the same. It is called Hirschberg's algorithm and is explained in the theory section.

## One-dimensional sequence problems

**House robber.** The houses in a row contain the amounts $a_1,\dots,a_n$. Two neighbouring houses cannot both be robbed. What is the largest total? Let `dp[i]` be the best total from the first $i$ houses. Look at house $i$. If we skip it, the best is `dp[i-1]`. If we rob it, house $i-1$ is forbidden, and we add $a_i$ to the best of the first $i-2$ houses:

```math
\text{dp}[i]=\max\bigl(\text{dp}[i-1],\ \text{dp}[i-2]+a_i\bigr),\qquad \text{dp}[0]=0,\quad \text{dp}[1]=a_1.
```

In code, where lists start at 0, $a_i$ is `a[i-1]`. Two variables are enough for the value.

In **House robber II** the houses form a circle, so the first and the last are neighbours too. At least one of the two is not robbed. So solve the ordinary problem twice, once without the first house and once without the last, and take the larger result. Many problems on a circle can be cut open in this way.

Take $a=[2,7,9,3,1]$. Fill the table by comparing "skip the last house" with "rob it":

| $i$ | House value | Skip: `dp[i-1]` | Rob: `dp[i-2]` + value | `dp[i]` |
| :-: | :-: | :-: | :-: | :-: |
| 0 | – | – | – | 0 |
| 1 | 2 | 0 | 2 | 2 |
| 2 | 7 | 2 | $0+7=7$ | 7 |
| 3 | 9 | 7 | $2+9=11$ | 11 |
| 4 | 3 | 11 | $7+3=10$ | 11 |
| 5 | 1 | 11 | $11+1=12$ | 12 |

The best total is 12. To find the houses, walk back from $i=5$. Since `dp[5]` differs from `dp[4]`, house 5 was robbed, and we move to $i=3$. Since `dp[3]` differs from `dp[2]`, house 3 was robbed, and we move to $i=1$. House 1 was robbed too. The houses are 1, 3 and 5, with values $2+9+1=12$.

If the five houses form a circle, houses 1 and 5 cannot both be robbed. Without the last house the best is 11, from $[2,7,9,3]$. Without the first it is 10, from $[7,9,3,1]$. The answer is 11. Every legal choice omits the first or the last house, so it is included in at least one of the two cases.

**Why does the state not record whether the last house was robbed?** Because "rob house $i$" jumps to the best result for $i-2$ houses, where house $i-1$ is not available at all. Another correct design keeps two values per house, robbed and not robbed. Both are valid; do not mix their transitions.

**Decode ways.** The letters A to Z are written as the numbers 1 to 26, without separators. In how many ways can a string of digits be read? Let `dp[i]` be the number of ways for the first $i$ digits. The last letter used either one digit or two. If digit $i$ is not `0`, it can stand alone, and we add `dp[i-1]`. If digits $i-1$ and $i$ form a number from 10 to 26, they can stand together, and we add `dp[i-2]`. Zeros cause most errors. `"06"` is not a valid pair, and `"0"` alone is not a letter.

For `"226"` the values of `dp` are 1, 1, 2, 3. At the last digit, the 6 alone extends the two decodings of `"22"`, and the pair 26 extends the one decoding of `"2"`. The total is $2+1=3$: 2·2·6, 22·6 and 2·26. For `"100"` the values are 1, 1, 1, 0. The first zero is accepted only as part of 10. The second zero cannot stand alone, and 00 is not a code, so there is no decoding.

The value `dp[0] = 1` often looks strange. It says that the empty string can be decoded in one way, by writing nothing. Without it, the pair `"10"` would be counted $\text{dp}[0]=0$ times.

**Word break.** Can a string be segmented into dictionary words? `dp[i]` is true if the first $i$ characters can be segmented: true if some $j< i$ has `dp[j]` true and `s[j:i]` in the dictionary. $O(n^2)$ substring checks, or $O(nL)$ with $L$ the maximum word length, plus the cost of hashing substrings; a trie avoids rehashing (Chapter 122).

Take `"catsandog"` with the words `cat`, `cats`, `and`, `sand`, `dog`. Position 0 is reachable. The words `cat` and `cats` make positions 3 and 4 reachable. From 4, `and` reaches 7, and from 3, `sand` also reaches 7. Only `og` remains, which is not a word. The word `dog` begins at position 6, but position 6 is not reachable. The answer is false.

```python
def word_break_positions(s, words):
    words, longest = set(words), max(map(len, words), default=0)
    reachable = [True] + [False] * len(s)
    for i in range(1, len(s) + 1):
        reachable[i] = any(reachable[j] and s[j:i] in words
                           for j in range(max(0, i - longest), i))
    return reachable

table = word_break_positions("catsandog", ["cat", "cats", "and", "sand", "dog"])
assert [i for i, ok in enumerate(table) if ok] == [0, 3, 4, 7]
```

A greedy choice of the longest matching word is wrong. With the words `a`, `ab` and `bc`, the string `"abc"` can be split as `a|bc`, but the greedy choice takes `ab` and is left with `c`.

**Coin change (fewest coins).** Coins of certain values are available in unlimited number. What is the smallest number of coins that gives the amount $A$? Let `dp[a]` be the answer for the amount $a$. If the last coin has the value $c$, the others make the amount $a-c$ and should be as few as possible. We do not know the last coin, so we try all of them:

```math
\text{dp}[a]=1+\min_{c\le a}\text{dp}[a-c],\qquad \text{dp}[0]=0.
```

If no coin fits or no choice works, the value is $\infty$. With $k$ kinds of coins the time is $O(Ak)$. Taking the largest coin first does not always give the best answer (Exercise 108.4 and the example below).

Use coins 1, 3 and 4 and the amount 6. For each amount, try every coin as the *last* coin:

| Amount | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Fewest coins | 0 | 1 | 2 | 1 | 1 | 2 | 2 |
| One possible last coin | – | 1 | 1 | 3 | 4 | 1 | 3 |

For amount 6, the last coin 1 leaves 5 and gives $1+2=3$ coins; the last coin 3 leaves 3 and gives $1+1=2$; the last coin 4 leaves 2 and gives $1+2=3$. The minimum is 2, using $3+3$. The greedy rule "take the largest coin that fits" gives $4+1+1$, three coins.

**Why is using the best answer for the smaller amount correct?** Remove the last coin $c$ from an optimal solution for $a$. The remaining coins must be an optimal solution for $a-c$. If a smaller set made $a-c$, adding $c$ to it would beat the solution that we called optimal. This is called a *cut-and-paste argument*, and it is the usual way to prove optimal substructure.

**Coin change II (number of combinations).** Count the ways to make amount $A$, where order does not matter (1+2 and 2+1 are the same combination). The loop order decides what is counted:

```python
# fragment
dp = [1] + [0] * A
for c in coins:                   # outer loop over coins: combinations
    for a in range(c, A + 1):
        dp[a] += dp[a - c]
```

Why does the order of the loops matter? With the coins outside, `dp[a]` counts, after coin $c$, the combinations that use only the coins processed so far. Every combination is built in one fixed order: first all coins of the first kind, then all of the second, and so on. So it is counted once. With the amounts outside, any coin may come last at any amount. Then 1+2 and 2+1 are two different sequences, and both are counted. This is the right answer to another question: in how many ways can we climb $A$ stairs if the steps in `coins` are allowed?

Compare the two loops for coins 1 and 2 and amount 3. With coins outside, the table shows amounts 0 to 3:

| Step | 0 | 1 | 2 | 3 |
| :-- | :-: | :-: | :-: | :-: |
| Start | 1 | 0 | 0 | 0 |
| After coin 1 | 1 | 1 | 1 | 1 |
| After coin 2 | 1 | 1 | 2 | 2 |

The answer 2 stands for $1+1+1$ and $1+2$. With amounts outside, amount 1 gets 1 way; amount 2 gets $\text{dp}[1]+\text{dp}[0]=2$; and amount 3 gets $\text{dp}[2]+\text{dp}[1]=3$. The answer 3 stands for $1+1+1$, $1+2$ and $2+1$, because either coin may be the last one.

Other problems follow the same pattern. In *perfect squares*, the coins are 1, 4, 9 and so on. In *minimum cost climbing stairs*, each stair has a price, and the last step came from one or two stairs below. In the *triangle* problem, each entry is reached from the two above it. For *binary strings without two consecutive ones*, a string ends in 0, which may follow any valid string of length $n-1$, or in 01, which may follow any of length $n-2$. This gives the recursion of the stairs again.

**Kadane's algorithm** (Chapter 111) is a DP too. The state is the best subarray that ends *exactly at* position $i$. It either extends the best one that ends at $i-1$ or starts anew. The state "best subarray within the first $i$ elements" would not work, because it does not say whether the subarray touches position $i$ and can be extended. With "ending exactly at $i$", remember that the answer is the maximum over all $i$ and not the last entry.

## Knapsack problems

![A one-array DP must preserve the intended previous-state dependency.](../diagrams/dsa-dp-iteration.pdf)

**0/1 knapsack.** There are $n$ items. Item $i$ has the weight $w_i$ and the value $v_i$. A knapsack can carry a total weight of $W$. Which items give the largest total value? Each item is taken once or not at all, which explains the name 0/1. Let `dp[i][c]` be the best value using only the first $i$ items and capacity $c$. Item $i$ is either left out, or it is taken, which uses up $w_i$ of the capacity:

```math
\text{dp}[i][c]=\max\big(\text{dp}[i-1][c],\ \text{dp}[i-1][c-w_i]+v_i\big)\quad(c\ge w_i).
```

If $c< w_i$, the item does not fit and the first option is the only one. There are about $nW$ entries, and each takes constant time, so time and memory are $O(nW)$.

One row is enough, because row $i$ needs only row $i-1$. But the direction of the loop over $c$ matters. **It must run from large capacities to small ones.** When we update `dp[c]`, we read `dp[c - w_i]`, which lies to the left. Going from right to left, that entry has not been changed yet and belongs to the row without item $i$. Going from left to right, it has already been changed and may contain item $i$, so the item could be taken a second time.

**The full table on three items.** Item A weighs 2 and has value 3, item B weighs 3 and has value 4, and item C weighs 4 and has value 5. The capacity is 5.

| Items allowed | $c=0$ | 1 | 2 | 3 | 4 | 5 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| none | 0 | 0 | 0 | 0 | 0 | 0 |
| A | 0 | 0 | 3 | 3 | 3 | 3 |
| A, B | 0 | 0 | 3 | 4 | 4 | 7 |
| A, B, C | 0 | 0 | 3 | 4 | 5 | 7 |

The 7 in the third row is $\max(3,\ 3+4)$: skipping B leaves 3, while taking B leaves capacity 2, where item A gives 3. In the last cell, taking C leaves capacity 1, which gives $0+5=5$, so skipping C keeps 7.

To recover the items, start at the last cell. The value 7 equals the cell above it, so C is not needed. The next 7 differs from the 3 above it, so B was taken, and the capacity drops to $5-3=2$. There the value 3 differs from the 0 above it, so A was taken. The set is A and B.

**One row, in the wrong direction.** Take only item A and one row of zeros. Going forward, cell 2 becomes 3. Then cell 4 reads cell 2, which is already updated, and becomes $3+3=6$. The item has been used twice. Going backward, cell 4 reads cell 2 while it is still 0, and becomes 3.

**"At most $W$" or "exactly $W$".** Starting with zeros everywhere means that unused capacity is allowed. If the total weight must be exactly $W$, set only `dp[0]` to 0 and every other entry to $-\infty$, which means "impossible". The transition does not change.

**Unbounded knapsack.** If every item may be used any number of times, taking it a second time is allowed, and this is what the loop from left to right does. The rule is again $\text{dp}[c]=\max(\text{dp}[c],\ \text{dp}[c-w_i]+v_i)$. Coin change is the same problem, with "fewest coins" or "number of ways" in place of the value.

**Subset sum.** Can we choose some of the numbers so that their sum is exactly $T$? Here an entry is true or false. The sum $t$ is reachable with the new number $x$ if it was reachable before, or if $t-x$ was. In code this is `dp[t] |= dp[t - x]`, with $t$ from large to small. The problem *partition equal subset sum* asks whether a list can be divided into two groups with the same sum. Each group must then have half of the total, so we ask for the subset sum $T=\text{total}/2$. In Python, the whole row can be stored in the bits of one integer, and one step becomes `bits |= bits << x` (Chapter 123).

For $[1,5,11,5]$ the total is 22, so the target is 11. The reachable sums are $\lbrace0\rbrace$, then $\lbrace0,1\rbrace$ after the 1, then $\lbrace0,1,5,6\rbrace$ after the 5. The item 11 reaches 11 from 0, so the answer is yes: $11$ against $1+5+5$. If the total is odd, the answer is no without any search.

The bitset is the same table written in binary. Bit $t$ is 1 when the sum $t$ is reachable. Start with `1`, where only sum 0 is reachable. For the element 2, the shift gives `100`, and the union is `101`: sums 0 and 2. For the element 3, shift `101` by three places to get `101000`, and the union is `101101`: sums 0, 2, 3 and 5.

**Target sum.** Put a plus or a minus before each number so that the result is $T$. In how many ways is this possible? The problem can be turned into subset sum. We choose which numbers get a plus, and their sum $P$ must have one particular value, $P=(\text{total}+T)/2$. If this is negative or not a whole number, there is no way. Otherwise count the subsets with sum $P$.

The formula comes from two equations. Let $P$ be the sum of the numbers with a plus and $N$ the sum of those with a minus. Every number is in one group, so $P+N=\text{total}$. The required result is $P-N=T$. Adding the equations gives $2P=\text{total}+T$. For $[1,2,3]$ and $T=2$ we get $P=(6+2)/2=4$. Only the subset $\lbrace1,3\rbrace$ has sum 4, so there is one assignment, $+1-2+3=2$. For $T=1$, the number $6+1$ is odd, so there is none.

**Bounded knapsack.** If there are $k_i$ copies of item $i$, we could treat them as $k_i$ separate items. It is better to tie them into bundles of 1, 2, 4, … copies. Every number of copies can be put together from bundles, and there are only about $\log_2k_i$ of them. Then the 0/1 method applies. Chapter 120 shows a method that needs only constant time per entry, using a sliding-window maximum.

For example, 13 copies are replaced by bundles of 1, 2, 4 and 6 copies. The bundles 1, 2 and 4 make every number from 0 to 7. Adding the bundle of 6 makes 6 to 13. So every number from 0 to 13 is possible and no larger one, with 4 objects instead of 13. In general, use powers of two while they fit and put the rest in a last bundle.

**When the capacity is huge but the values are small**, exchange their roles. Let `dp[v]` be the smallest weight with which the value $v$ can be reached exactly. The table then has one entry for each possible total value, and the time is $O(n\sum_iv_i)$. If the weights and the values are both large but $n\le40$, split the items into two halves and combine their subsets, a method called *meet in the middle* (Chapter 118).

The value-indexed table answers a different question, "what is the lightest way to earn exactly $v$?" The final answer is the largest $v$ whose lightest weight is at most $W$. In the example above, value 7 has lightest weight 5, value 8 has weight 6, and value 9 has weight 7. With capacity 5 the answer is again 7.

### Practice with denominations and labeled objects

For amount 3 and denominations 1 and 2, there are two multisets, one using three ones and one using a one and a two. There are three sequences, 1–1–1, 1–2 and 2–1. If the denomination list contains two copies of 1, these counts stay the same. The copies specify the same unlimited supply. If the input describes individual physical coins, the copies may matter and a different problem counts subsets of those coin positions. Zero is excluded from unbounded counting because arbitrarily many zero coins could be added to any solution without changing its total.

### Count subsets when zeros change the answer

Consider three labeled items with values $[0,0,2]$. How many subsets have sum 2 if each item can be used once? You must choose the item with value 2. Either zero can be included or left out independently, giving $2\cdot2=4$ subsets. A zero is relevant to counting even when it leaves the target sum unchanged.

Let $D_i(s)$ be the number of subsets of the first $i$ items with sum $s$. Without any item, only the empty subset exists, and its sum is zero. So $D_0(0)=1$, and $D_0(s)=0$ for every positive $s$. Let the next item have the value $x$. A subset with sum $s$ either omits it, or includes it and has sum $s-x$ without it:

```math
D_{i+1}(s)=D_i(s)+D_i(s-x),
```

where the last term is present only if $s\ge x$. For $x=0$, both terms are the same number, and the count doubles. This is right, because each subset can be used with or without the zero.

A one-row implementation visits sums from the target down to $x$. For $x>0$, the smaller sum $s-x$ still holds its value from before the item was processed. For $x=0$, both reads use the same old value and the assignment doubles it once. In the example the count at zero moves from 1 to 2 to 4, then adding the 2 copies that count to sum 2.

```python
def count_subsets(values, target):
    counts = [1] + [0] * target
    for value in values:
        for subtotal in range(target, value - 1, -1):
            counts[subtotal] += counts[subtotal - value]
    return counts[target]

assert count_subsets([0, 0, 2], 2) == 4
assert count_subsets([1, 1], 1) == 2
assert count_subsets([], 0) == 1
assert count_subsets([0, 0], 1) == 0
```

This version assumes nonnegative integer values and a nonnegative target. It uses $O(T+1)$ table entries and $O(n(T+1))$ additions for target $T$ and $n$ items. Exact counts can be large, so those bounds count arithmetic operations without charging separately for the number of bits.

## Longest increasing subsequence

A **subsequence** is obtained by deleting some elements and keeping the order of the others. We look for the longest one whose values strictly increase, called LIS for short.

**The direct DP takes $`O(n^2)`$.** Let `dp[i]` be the length of the longest increasing subsequence that ends exactly at position $i$. The element before $a_i$ in it can be any earlier, smaller element $a_j$. So

```math
\text{dp}[i]=1+\max_{j< i,\ a_j< a_i}\text{dp}[j],
```

where the maximum counts as 0 if there is no such $j$. The answer is the largest entry of `dp`. To recover the subsequence, remember for each $i$ which $j$ was used.

For $a=[10,9,2,5,3,7,101,18]$:

| $a_i$ | 10 | 9 | 2 | 5 | 3 | 7 | 101 | 18 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `dp[i]` | 1 | 1 | 1 | 2 | 2 | 3 | 4 | 4 |

The 7 can follow 2, 5 or 3. The best of these have length 2, so 7 gets $1+2=3$. The answer 4 is the maximum of the row. It is reached by both 101 and 18, for example with 2, 5, 7, 18.

A common mistake is to define `dp[i]` as the best length *within* the first $i$ elements. That number does not say which value the subsequence ends with, so we cannot decide whether the next element may be added. "Ending at $i$" supplies the missing information.

**A faster method takes $`O(n\log n)`$.** Think about which information is useful while we read the numbers from left to right. Among all increasing subsequences of length 3 found so far, the best one to have is the one with the *smallest last element*, because it is the easiest to extend. So for each length keep only this number. In code, `tails[k]` is the smallest last element of an increasing subsequence of length $k+1$.

The list `tails` is always strictly increasing. A subsequence of length $k+1$ ending in `tails[k]` contains one of length $k$ that ends in something smaller, so `tails[k-1]` is smaller too.

For a new number $x$, find the first entry that is at least $x$, by binary search with `bisect_left`. If all entries are smaller, $x$ extends the longest subsequence, so append it. Otherwise replace the entry found by $x$. The entry before it is smaller than $x$, so $x$ can end a subsequence of that length, and with a smaller last element than before. No other entry changes. A later entry could be replaced only if $x$ could follow the entry just before it, which is not smaller than $x$. An earlier entry is already smaller than $x$. In the end, the length of `tails` is the answer.

Two warnings. `tails` itself need not be a subsequence of the input, since its entries can come from different subsequences. To recover a real one, store for each number the position at which it was placed and the element that stood before it at that moment (Exercise 119.17 gives the code). If equal neighbours are allowed, so that the values only must not decrease, use `bisect_right`.

On the same list, `tails` changes as follows:

| Read | Action | `tails` |
| :-: | :-- | :-- |
| 10 | append | 10 |
| 9 | replace 10 | 9 |
| 2 | replace 9 | 2 |
| 5 | append | 2, 5 |
| 3 | replace 5 | 2, 3 |
| 7 | append | 2, 3, 7 |
| 101 | append | 2, 3, 7, 101 |
| 18 | replace 101 | 2, 3, 7, 18 |

Replacing 5 by 3 loses nothing. A pair ending in 3 can be extended by every number that could extend a pair ending in 5, and also by 4 and 5. Here the final array happens to be a real subsequence. For $[3,4,1]$ it is not: the array ends as 1, 4, but 1 comes after 4 in the input. The length 2 is still right.

**Russian doll envelopes.** An envelope fits into another if its width *and* its height are strictly smaller. How many can be nested? Sort the envelopes by width. Then only the heights matter, and we look for the longest increasing subsequence of the heights. There is one difficulty: two envelopes with the same width do not fit into each other, even if their heights increase. So among equal widths, put the larger height first. Their heights then decrease, and an increasing subsequence can contain at most one of them.

The same idea solves other problems. To count the longest increasing subsequences, store for each position a length and a number of ways. In *largest divisible subset*, replace "smaller" by "divides" after sorting. In *longest chain of pairs*, one pair may follow another if it starts after the other ends.

The tie rule matters even for two envelopes, $(6,4)$ and $(6,7)$. They have equal widths, so neither fits in the other and the answer is 1. With heights ascending the list is 4, 7, whose LIS has length 2, which is wrong. With heights descending it is 7, 4, whose LIS has length 1.

## Two-sequence problems

If the input consists of two sequences, the state is usually a pair $(i,j)$. It stands for the first $i$ elements of one and the first $j$ elements of the other. The transition asks what happens to the last elements of these two beginnings. Below, $a_i$ is the $i$-th letter of $a$ and $b_j$ the $j$-th letter of $b$, counted from 1. In code they are `a[i-1]` and `b[j-1]`.

**Longest common subsequence** (LCS). What is the length of the longest sequence that is a subsequence of both strings? Let `dp[i][j]` be the answer for the first $i$ letters of $a$ and the first $j$ of $b$. If the last letters are equal, pair them. If they differ, they cannot both be used as the last letter of the result, so one of them can be dropped:

```math
\text{dp}[i][j]=
\begin{cases}
\text{dp}[i-1][j-1]+1 & \text{if } a_i=b_j,\\
\max\bigl(\text{dp}[i-1][j],\ \text{dp}[i][j-1]\bigr) & \text{if } a_i\ne b_j.
\end{cases}
```

If one of the beginnings is empty, the length is 0.

Why is it always safe to pair equal last letters? Take a longest common subsequence that does not pair them with each other. If it uses neither, we could add the pair and get a longer one, which is impossible. If it uses one of them, it is paired with an earlier letter of the other string. Exchange this pair for the pair of last letters. The length stays the same, and the order is still right, because both letters are the last ones.

The time is $O(mn)$ for strings of lengths $m$ and $n$. For the length alone, two rows are enough, so the memory is $O(\min(m,n))$.

For $a=$ `abcde` and $b=$ `ace` the table is:

| | empty | a | c | e |
| :-- | :-: | :-: | :-: | :-: |
| empty | 0 | 0 | 0 | 0 |
| a | 0 | 1 | 1 | 1 |
| b | 0 | 1 | 1 | 1 |
| c | 0 | 1 | 2 | 2 |
| d | 0 | 1 | 2 | 2 |
| e | 0 | 1 | 2 | 3 |

When the letters are equal, add 1 to the cell *diagonally* up and left. When they differ, copy the larger of the cell above and the cell on the left. The answer is 3.

To recover the subsequence, begin in the bottom right corner. If the letters are equal, write the letter and go diagonally. Otherwise go to a neighbour, above or left, that has the same value as the current cell. Here we write `e`, move up past `d`, write `c`, move up past `b`, and write `a`. Reversing gives `ace`.

**Edit distance**, also called Levenshtein distance, is the smallest number of operations that turn string $a$ into string $b$. An operation inserts a letter, deletes a letter or replaces one letter by another. Let `dp[i][j]` be the distance between the first $i$ letters of $a$ and the first $j$ of $b$. If the last letters are equal, nothing has to be done for them, and the value is $\text{dp}[i-1][j-1]$. If they differ, the last operation is one of three:

```math
\text{dp}[i][j]=1+\min
\begin{cases}
\text{dp}[i-1][j] & \text{(delete } a_i),\\
\text{dp}[i][j-1] & \text{(insert } b_j),\\
\text{dp}[i-1][j-1] & \text{(replace } a_i \text{ by } b_j).
\end{cases}
```

The base cases are `dp[i][0] = i`, deleting everything, and `dp[0][j] = j`, inserting everything.

Edit distance is used to correct spelling and to measure the errors of speech recognition. In biology, sequences are compared with scores in place of unit costs. The Needleman–Wunsch algorithm compares two whole sequences, and the Smith–Waterman algorithm finds the best matching parts of them. Tools that show the difference between two files use the LCS of their lines.

**Read the three moves from the meaning of the cell.** The cell `dp[i][j]` is the cost of turning the first $i$ letters of $a$ into the first $j$ letters of $b$. If the last operation deletes the last letter of $a$, the first $i-1$ letters must already have become the $j$ letters of $b$: this is the cell above. If it inserts the last letter of $b$, the $i$ letters must have become the first $j-1$ letters of $b$: the cell on the left. If it substitutes, both last letters are settled together: the diagonal cell.

For `horse` and `ros`:

| | empty | r | o | s |
| :-- | :-: | :-: | :-: | :-: |
| empty | 0 | 1 | 2 | 3 |
| h | 1 | 1 | 2 | 3 |
| o | 2 | 2 | 1 | 2 |
| r | 3 | 2 | 2 | 2 |
| s | 4 | 3 | 3 | 2 |
| e | 5 | 4 | 4 | 3 |

The cell for `h` and `r` is $1+\min(1,1,0)=1$, a substitution. The cell for `ho` and `ro` copies the diagonal value 1, because both end in `o`.

Now walk back from the final 3. The letters `e` and `s` differ, and the cell above has value 2, so `e` is deleted. The letters `s` and `s` are equal, so go diagonally at no cost. The letters `r` and `o` differ, and the cell above has value 1, so `r` is deleted. The letters `o` and `o` are equal. Finally `h` is substituted by `r`. In reading order this is `horse`, `rorse`, `rose`, `ros`: three edits. A different valid path may exist when several neighbours have the same value.

**Why is it safe not to pay when the last letters are equal?** Edits of nearby cells differ by at most 1: `dp[i-1][j]` and `dp[i][j-1]` are each at least `dp[i-1][j-1] - 1`, because one extra letter can change the distance by at most one. So deletion and insertion, which add 1, cannot be cheaper than the free diagonal move.

**Distinct subsequences.** In how many ways can $t$ be obtained from $s$ by deleting letters? Let `dp[i][j]` be the number of ways to find the first $j$ letters of $t$ within the first $i$ letters of $s$. Letter $i$ of $s$ is either not used, which gives `dp[i-1][j]` ways, or, if it equals letter $j$ of $t$, it can be matched with it, which gives `dp[i-1][j-1]` more. The empty string can always be found in one way, by deleting everything, so `dp[i][0] = 1`.

For $t=$ `ab` and $s=$ `abb`, keep the counts for the empty prefix, for `a` and for `ab`. They begin as $(1,0,0)$. Reading `a` gives $(1,1,0)$. Reading the first `b` gives $(1,1,1)$. Reading the second `b` gives $(1,1,2)$: the old occurrence is kept, and the new `b` completes the same `a` a second time. The answer is 2.

**Interleaving string.** Can the string $c$ be made by mixing $a$ and $b$, where the letters of each keep their order? Let `dp[i][j]` be true if the first $i+j$ letters of $c$ can be made from the first $i$ of $a$ and the first $j$ of $b$. The last of these letters came either from $a$ or from $b$. In the first case it equals $a_i$, and `dp[i-1][j]` must be true. In the second case it equals $b_j$, and `dp[i][j-1]` must be true.

Two pointers that always take from $a$ when possible are not enough. Let $a=$ `ab`, $b=$ `ac` and $c=$ `acab`. If the first `a` is taken from $a$, the next letter `c` is available in neither string: $a$ offers `b` and $b$ offers `a`. If it is taken from $b$, then `c` follows from $b$, and `ab` from $a$, so the answer is true. The table keeps both possibilities. It needs no third index, because the position in $c$ is always $i+j$.

**Longest common substring.** A *substring* must consist of consecutive letters, unlike a subsequence. The next section treats it, because the change in the rule is small but easy to get wrong. For long strings there are faster methods based on suffix structures (Chapter 126).

**Regular expression matching.** Does a whole text match a pattern in which `.` stands for any letter and `*` means "zero or more copies of the letter before it"? Let `dp[i][j]` be true if the first $i$ letters of the text match the first $j$ signs of the pattern. An ordinary sign or `.` must match the last letter, and then `dp[i-1][j-1]` decides. For a star there are two possibilities. The starred letter occurs zero times, so we skip both signs and look at `dp[i][j-2]`. Or it matches the last letter of the text and may match more letters before it. Then we remove one letter of the text and *keep* the star: `dp[i-1][j]`.

**Wildcard matching** has `?` for exactly one letter and `*` for any text, including the empty one. Here the star is a sign of its own. It matches nothing, `dp[i][j-1]`, or one more letter, `dp[i-1][j]`.

The two kinds of star are easy to confuse. In a regular expression, `a*` means "zero or more copies of `a`", so the star belongs to the character before it. The pattern `c*a*b` matches `aab`: zero copies of `c`, two of `a`, one `b`. In a wildcard pattern, `*` stands alone and matches any text, so `c*b` matches `caab` but does not match `aab`. Chapter 120 gives full code for both.

### A substring ends as soon as the characters differ

We look for the longest run of consecutive letters that occurs in both strings. Let $D[i,j]$ be the length of the longest common run that ends exactly at letter $i$ of the first string and letter $j$ of the second. If these letters are equal, the run that ended just before them grows by one, so $D[i,j]=D[i-1,j-1]+1$. If they differ, no common run ends here, so $D[i,j]=0$. With the LCS we could keep the best earlier value at this point. Here a difference destroys the run. The answer is the largest entry of the whole table, because the longest run can end anywhere.

For abxcd and abyd, the longest common substring is ab, of length two. The common subsequence abd has length three because it can skip the mismatches. In the implementation, the current row starts at zero and the preceding row supplies every dependency. Its space usage is linear in the shorter sequence, and time is the product of the lengths.

```python
def common_substring_length(a, b):
    if len(b) > len(a):
        a, b = b, a
    previous = [0] * (len(b) + 1)
    best = 0
    for item in a:
        current = [0] * (len(b) + 1)
        for j, other in enumerate(b, 1):
            if item == other:
                current[j] = previous[j - 1] + 1
                best = max(best, current[j])
        previous = current
    return best

assert common_substring_length("abxcd", "abyd") == 2
assert common_substring_length("abc", "zabcx") == 3
assert common_substring_length("", "abc") == 0
```

## Grid paths

**Unique paths.** A robot goes from the top left to the bottom right corner of a grid with $m$ rows and $n$ columns, moving only right or down. How many paths are there? It enters a cell from above or from the left, so `dp[i][j] = dp[i-1][j] + dp[i][j-1]`. The result is also $\binom{m+n-2}{m-1}$, because a path has $m+n-2$ moves and we choose which $m-1$ of them go down (Chapter 109). A cell with an obstacle gets 0.

**Minimum path sum.** Every cell has a cost. Take the smaller of the two values and add the cost of the cell.

**Maximal square.** Find the largest square that contains only 1s. Let `dp[i][j]` be the side of the largest such square whose bottom right corner is the cell $(i,j)$. If the cell is 0, the side is 0. If it is 1,

```math
\text{dp}[i][j]=1+\min\bigl(\text{dp}[i-1][j],\ \text{dp}[i][j-1],\ \text{dp}[i-1][j-1]\bigr).
```

Why the minimum? A square of side $s$ with its corner here contains three squares of side $s-1$ whose corners are the cell above, the cell on the left and the diagonal one. So all three must have at least $s-1$. Conversely, if they do, these squares together with the cell cover the whole square of side $s$.

**Dungeon game.** A knight crosses the grid, and each cell raises or lowers the health, which must always stay above zero. What is the smallest health at the start? This table must be computed **backwards** from the exit. The health needed on entering a cell depends on what still lies ahead, so the state is "the health needed to finish from here".

Three small tables show these rules. In a $3\times3$ grid the numbers of paths are 1, 1, 1 in the first row, 1, 2, 3 in the second and 1, 3, 6 in the third. The 6 equals $\binom42$: choose which 2 of the 4 moves go down.

For minimum path sum, take the costs $[1,3,1]$, $[1,5,1]$, $[4,2,1]$. The best costs of reaching each cell are $[1,4,5]$, $[2,7,6]$, $[6,8,7]$. The last value is $1+\min(6,8)=7$. In the first row only the left neighbour exists, and in the first column only the upper one, so these cells are running sums.

For the maximal square, take the rows $[1,0,1]$, $[1,1,1]$, $[1,1,1]$. The sides are $[1,0,1]$, $[1,1,1]$, $[1,2,2]$. The last cell has neighbours 1 above, 2 on the left and 1 on the diagonal, so its side is $1+1=2$ and the largest area is 4.

For the dungeon, let `need[i][j]` be the smallest health with which we may *enter* the cell. If the cheaper next cell needs $q$, then after adding the cell's value $v$ we must have at least $q$, and we must always have at least 1. So the need is $\max(1,q-v)$. With rows $[-2,-3,3]$, $[-5,-10,1]$, $[10,30,-5]$, the last cell needs $\max(1,1+5)=6$, the cell above it $\max(1,6-1)=5$, and the corner on the top right $\max(1,5-3)=2$. Continuing in this way, the start needs 7. A forward table fails because two facts about a path matter, its current health and its lowest health so far, and neither path need be better in both.

## Interval DP

In some problems the smaller problems are not beginnings of the input but pieces from its middle. The state is then an interval $[i,j]$. The answer for an interval is built from shorter intervals inside it, so the table is filled in order of increasing length.

**Longest palindromic subsequence.** A palindrome reads the same in both directions. Let `dp[i][j]` be the length of the longest palindromic subsequence of the letters from $i$ to $j$. If the two end letters are equal, they can surround the best palindrome between them. If not, at least one of them is not used:

```math
\text{dp}[i][j]=
\begin{cases}
\text{dp}[i+1][j-1]+2 & \text{if } s_i=s_j,\\
\max\bigl(\text{dp}[i+1][j],\ \text{dp}[i][j-1]\bigr) & \text{if } s_i\ne s_j.
\end{cases}
```

A single letter has the value 1 and an empty interval the value 0.

**Palindromic substrings** must be consecutive. A piece is a palindrome if its two ends are equal and the part between them is a palindrome. This gives a table of true and false. Without a table, start at each of the $2n-1$ possible centres, a letter or the gap between two letters, and extend to both sides as long as the letters agree. This takes $O(n^2)$ time and $O(1)$ memory. Manacher's algorithm needs only $O(n)$ time (Chapter 126).

**Palindrome partitioning II** asks for the smallest number of cuts so that every piece is a palindrome. Let `cuts[i]` be the answer for the first $i$ letters. Try every palindrome that ends at letter $i$ as the last piece. If it starts at the first letter, no cut is needed. Otherwise add one cut to the answer for the letters before it. With the table of palindromes ready, this takes $O(n^2)$.

For `abca`, every single letter has length 1. The pair `bc` has length 1. For the whole string the ends are both `a`, so the answer is $2+1=3$, for example `aba`. The order of evaluation matters: the cell $(i,j)$ needs $(i+1,j-1)$, $(i+1,j)$ and $(i,j-1)$, which are all shorter intervals. Loop over lengths, or let $i$ run downwards and $j$ upwards.

**Matrix-chain multiplication.** A product of several matrices can be computed in different orders. The result is the same, but the work is not. Which order is the cheapest? Let `dp[i][j]` be the smallest cost of multiplying the matrices $i$ to $j$. The *last* multiplication joins the product of the matrices $i$ to $k$ with the product of the matrices $k+1$ to $j$, for some $k$. We try all of them:

```math
\text{dp}[i][j]=\min_{i\le k< j}\bigl(\text{dp}[i][k]+\text{dp}[k+1][j]+p_{i-1}\,p_k\,p_j\bigr),\qquad \text{dp}[i][i]=0.
```

There are $O(n^2)$ intervals and up to $n$ values of $k$ for each, so the time is $O(n^3)$.

In this formula matrix $i$ has $p_{i-1}$ rows and $p_i$ columns. Multiplying a $p\times q$ matrix by a $q\times r$ matrix with the ordinary method costs $pqr$ multiplications, since each of the $pr$ results needs $q$ products. Take sizes $p=[10,30,5,60]$, so $A$ is $10\times30$, $B$ is $30\times5$ and $C$ is $5\times60$. Computing $(AB)C$ costs $10\cdot30\cdot5+10\cdot5\cdot60=1500+3000=4500$. Computing $A(BC)$ costs $30\cdot5\cdot60+10\cdot30\cdot60=9000+18000=27000$. The result is the same matrix, but the second order is six times as expensive.

**Burst balloons** (bursting balloon $i$ earns $a_{i-1}a_ia_{i+1}$ with current neighbours; maximize the total): thinking about which balloon to burst **first** fails, because the neighbours change. Think instead about which balloon in the open interval $(i,j)$ is burst **last**: its neighbours at that time are the interval's boundaries $i$ and $j$, and the two sides are independent subproblems: $\text{dp}[i][j]=\max_{i< k< j}\text{dp}[i][k]+\text{dp}[k][j]+a_ia_ka_j$, with sentinel balloons of value 1 at both ends. Choosing the "last" decision to make subproblems independent is a powerful general idea in interval DP.

Take the balloons $[3,1,5]$ with a 1 added at each end, so the values at positions 0 to 4 are 1, 3, 1, 5, 1. If one balloon lies between the borders, only one choice exists. This gives `dp[0][2]` $=1\cdot3\cdot1=3$, `dp[1][3]` $=3\cdot1\cdot5=15$ and `dp[2][4]` $=1\cdot5\cdot1=5$. For the whole interval, try each balloon as the last one:

| Last balloon | Left part | Right part | Final burst | Total |
| :-- | :-: | :-: | :-: | :-: |
| 3 at position 1 | 0 | `dp[1][4]` = 30 | $1\cdot3\cdot1=3$ | 33 |
| 1 at position 2 | `dp[0][2]` = 3 | `dp[2][4]` = 5 | $1\cdot1\cdot1=1$ | 9 |
| 5 at position 3 | `dp[0][3]` = 30 | 0 | $1\cdot5\cdot1=5$ | 35 |

Here `dp[1][4]` is the larger of $5+3=8$ and $15+15=30$, and `dp[0][3]` is the larger of $15+15=30$ and $3+5=8$. The best total is 35: burst 1 for 15, then 3 for $1\cdot3\cdot5=15$, then 5 for 5. With $[3,1,5,8]$ the same method gives 167.

Two more problems have this form. In *minimum cost to cut a stick*, each cut costs the length of the piece being cut. Choose the *first* cut in a piece, and the two parts are separate problems. In an *optimal binary search tree*, the keys are searched with known frequencies. Choose the root of an interval of keys, and its left and right parts are separate problems. Chapter 120 shows how the second can be solved in $O(n^2)$ time.

## State-machine DP

In some problems we are always in one of a few situations, and each new element may move us to another one. Such a system is called a **state machine** or automaton. The DP keeps one value for each situation, the best result with which we can be in it now.

**Best time to buy and sell stock** variants: with unlimited transactions, the states are "holding" and "not holding": $\text{hold}=\max(\text{hold},\ \text{free}-p)$, $\text{free}=\max(\text{free},\ \text{hold}+p)$, computed from the previous day's values. **With a cooldown** (a day of rest after selling), add a "just sold" state: $\text{sold}=\text{hold}+p$, $`\text{rest}=\max(\text{rest},\ \text{sold}_{\text{prev}})`$, and buying is allowed only from `rest`. **With a transaction fee**, subtract the fee on selling. **With at most $k$ transactions**, index the states by the number of transactions used: $\text{hold}[t]$ and $\text{free}[t]$ for $t=0..k$, $O(nk)$; when $k\ge n/2$ the limit is not binding and the unlimited version applies. Updating all states "simultaneously" from the previous day's values (with temporary copies or careful update order) is the usual implementation detail.

Both values are amounts of cash. `free` is the best cash when no share is held, and `hold` is the best cash after paying for a share that is still held. This is why `hold` can be negative. For prices 7, 1, 5, 3, 6, 4 with unlimited transactions:

| Price | `hold` | `free` | Event |
| :-: | :-: | :-: | :-- |
| start | $-\infty$ | 0 | no share yet |
| 7 | $-7$ | 0 | |
| 1 | $-1$ | 0 | buying at 1 is better |
| 5 | $-1$ | 4 | sell at 5 |
| 3 | 1 | 4 | buy again: $4-3$ |
| 6 | 1 | 7 | sell: $1+6$ |
| 4 | 3 | 7 | |

The answer is 7. Finish with `free`, since a held share is worth nothing in this problem. The start value of `hold` is $-\infty$, not 0: a 0 would allow selling a share that was never bought.

With a cooldown and prices 1, 2, 3, 0, 2 the three states are:

| Price | `hold` | `sold` | `rest` |
| :-: | :-: | :-: | :-: |
| 1 | $-1$ | $-\infty$ | 0 |
| 2 | $-1$ | 1 | 0 |
| 3 | $-1$ | 2 | 1 |
| 0 | 1 | $-1$ | 2 |
| 2 | 1 | 3 | 2 |

On the day with price 0, `rest` was 1 on the day before, so buying gives $1-0=1$. The larger value 2 was `sold` on that day and may not be used yet. The answer is $\max(3,2)=3$: buy at 1, sell at 2, rest, buy at 0, sell at 2.

Other problems of this kind differ only in what the situations are. In *paint house*, neighbouring houses must have different colours, and the situation is the colour of the last house. In *student attendance record*, a student may be absent at most once and late at most twice in a row, so we remember the number of absences and the length of the current run of late days. To count strings that do not contain a forbidden word, remember how many letters of the word have just been matched (Chapter 126).

## Choosing jobs with different profits

Each job has a start time, an end time and a profit. Two chosen jobs may not overlap, but one may start exactly when another ends. Find the largest total profit. This is **weighted interval scheduling**. When all profits are equal, choosing the earliest end first is optimal (Chapter 121). With different profits that rule can fail: a short job of profit 1 can block a long job of profit 100.

Sort the jobs by end time. Let `best[i]` be the best profit using only the first $i$ jobs in this order. The last job is either left out, which gives `best[i-1]`, or chosen. If it is chosen, the other jobs must end no later than its start. Because the jobs are sorted by end, these are exactly the first $q$ jobs for some number $q$, and binary search finds it. Hence

```math
\text{best}[i]=\max\big(\text{best}[i-1],\ \text{best}[q]+\text{profit}_i\big).
```

Here is an example with six jobs. The column $q$ counts the jobs that end no later than the start of the current job.

| Job | Start, end | Profit | $q$ | Leave out | Choose | `best` |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | 1, 3 | 5 | 0 | 0 | 5 | 5 |
| 2 | 2, 5 | 6 | 0 | 5 | 6 | 6 |
| 3 | 4, 6 | 5 | 1 | 6 | $5+5=10$ | 10 |
| 4 | 6, 7 | 4 | 3 | 10 | $10+4=14$ | 14 |
| 5 | 5, 8 | 11 | 2 | 14 | $6+11=17$ | 17 |
| 6 | 7, 9 | 2 | 4 | 17 | $14+2=16$ | 17 |

The answer is 17, from jobs 2 and 5. Sorting and $n$ binary searches cost $O(n\log n)$.

```python
from bisect import bisect_right

def best_jobs(jobs):
    jobs = sorted(jobs, key=lambda job: job[1])
    ends = [end for _, end, _ in jobs]
    best = [0]
    for i, (start, end, profit) in enumerate(jobs):
        q = bisect_right(ends, start, 0, i)         # earlier jobs that end by `start`
        best.append(max(best[i], best[q] + profit))
    chosen, i = [], len(jobs)
    while i:                                        # walk back to recover the jobs
        if best[i] == best[i - 1]:
            i -= 1
        else:
            chosen.append(jobs[i - 1])
            i = bisect_right(ends, jobs[i - 1][0], 0, i - 1)
    return best[-1], chosen[::-1]

six_jobs = [(1, 3, 5), (2, 5, 6), (4, 6, 5), (6, 7, 4), (5, 8, 11), (7, 9, 2)]
assert best_jobs(six_jobs) == (17, [(2, 5, 6), (5, 8, 11)])
assert best_jobs([(0, 1, 1), (0, 9, 100)]) == (100, [(0, 9, 100)])
```

## Dropping eggs: change the question to shrink the table

A building has $n$ floors. There is an unknown floor $F$, from 0 to $n$, such that an egg breaks when dropped from any floor above $F$ and survives from $F$ or below. You have $k$ identical eggs. An egg that survives can be used again, and a broken one cannot. How many drops are needed in the worst case to find $F$?

With one egg there is no freedom. If you skip a floor and the egg breaks, you cannot find out about the skipped floor. So you must go up one floor at a time, which needs $n$ drops. With many eggs, binary search needs about $\log_2 n$ drops. Two eggs lie in between.

**The direct recurrence.** Let $E(n,k)$ be the answer. Drop the first egg from floor $x$. If it breaks, the $x-1$ floors below remain, with $k-1$ eggs. If it survives, the $n-x$ floors above remain, with $k$ eggs. We choose $x$, but the worst case chooses the result:

```math
E(n,k)=1+\min_{1\le x\le n}\max\big(E(x-1,k-1),\ E(n-x,k)\big),
```

with $E(0,k)=0$ and $E(n,1)=n$. There are $nk$ states with up to $n$ choices each, so the cost is $O(kn^2)$. For three floors and two eggs, choose $x=2$. In both cases one floor remains, so $E(3,2)=1+1=2$.

**Ask the reverse question.** Let $R(m,k)$ be the largest number of floors that can be handled with $m$ drops and $k$ eggs. After the first drop, $m-1$ drops remain. If the egg breaks, we can handle $R(m-1,k-1)$ floors below. If it survives, we can handle $R(m-1,k)$ floors above. The floor used for the drop is settled as well. Therefore

```math
R(m,k)=R(m-1,k-1)+R(m-1,k)+1,
```

with $R(0,k)=R(m,0)=0$. There is no minimum over $x$ any more, because the equation itself says where to drop: from floor $R(m-1,k-1)+1$.

| Drops $m$ | 1 egg | 2 eggs | 3 eggs |
| :-: | :-: | :-: | :-: |
| 1 | 1 | 1 | 1 |
| 2 | 2 | 3 | 3 |
| 3 | 3 | 6 | 7 |
| 4 | 4 | 10 | 14 |

The answer is the first $m$ with $R(m,k)\ge n$. With two eggs, $R(m,2)=m+(m-1)+\dots+1=m(m+1)/2$. For 100 floors, 13 drops cover only 91 floors and 14 cover 105, so the answer is 14. The first drop is from floor 14. If the egg survives, the next is from $14+13=27$, then 39, and so on. Each step is one floor shorter because one drop has been used.

```python
def egg_drops(floors, eggs):
    if floors < 0 or eggs < 1: raise ValueError("need floors >= 0 and eggs >= 1")
    reach, drops = [0] * (eggs + 1), 0
    while reach[eggs] < floors:
        drops += 1
        for k in range(eggs, 0, -1):              # backwards: read values of the previous drop
            reach[k] += reach[k - 1] + 1
    return drops

def egg_direct(floors, eggs):
    table = [list(range(floors + 1))]             # one egg
    for _ in range(eggs - 1):
        fewer, row = table[-1], [0]
        for n in range(1, floors + 1):
            row.append(1 + min(max(fewer[x - 1], row[n - x]) for x in range(1, n + 1)))
        table.append(row)
    return table[-1][floors]

assert egg_drops(100, 2) == 14 and egg_drops(100, 1) == 100 and egg_drops(3, 2) == 2
assert all(egg_drops(n, k) == egg_direct(n, k) for n in range(25) for k in range(1, 5))
```

The table has one row of $k$ entries, and the time is $O(km)$, where $m$ is the answer. The general lesson is to look at which quantity is small. The number of floors may be huge, but the number of drops is not. The same exchange of "answer" and "index" appears in the $O(n\log n)$ LIS method, which indexes by length, and in the knapsack indexed by value.

## Is it a DP, and is the code right?

**Greedy, DP or shortest path?** Use a greedy method when you can prove that one local choice is always part of some optimal solution. Coins 1, 3 and 4 show what happens without such a proof. Use DP when several choices must be compared and the states can be ordered so that every state depends only on earlier ones. If the states form cycles, no such order exists. For example, a robot that moves in all four directions on a grid with costs can return to a cell. With nonnegative costs this is a shortest-path problem for Dijkstra's algorithm (Chapter 116).

**When the state seems too large.** First remove information that other parts determine, as in the interleaving problem, where $i+j$ gives the third position. Then ask whether one situation is always at least as good as another. If one plan has spent less *and* earned more than another at the same item, the second plan can be deleted. It is **dominated**. Keeping only the plans that are not dominated can be much smaller than the full table, although in the worst case it is not.

**The usual mistakes.** Most wrong answers come from a few causes. The code uses a different meaning of `dp[i]` from the one stated, usually "the first $i$ items" against "ending at item $i$". The base case of a count is 0 instead of 1. An impossible state has the value 0 instead of infinity, so it looks like an excellent free solution. The loops read a cell before it is filled, or, in a one-row table, after it has been overwritten. The answer is read from the last cell when it should be the maximum of all cells. In Python, `[[0] * m] * n` creates $n$ references to the *same* row, so a change in one row appears in all of them; write `[[0] * m for _ in range(n)]`.

**A reliable check.** Write the plain recursion first, without memory. Run it and the fast version on a few hundred random inputs of size at most 8, including empty inputs and zeros. This is how the laboratory at the end of the chapter tests each program. A difference on a tiny input can then be followed by hand.

## Counting modulo a prime

Counting DPs often produce huge numbers, and problems ask for the count modulo $10^9+7$. Reduce after every addition and multiplication (Chapter 109); in Python this keeps numbers small and fast. Subtraction modulo $p$ is safe in Python because `%` returns non-negative values; in other languages add $p$ before reducing.

## Theory of dynamic programming

The method above (state, transition, base case, order, answer) is how dynamic programs are built. This section supplies the theory an expert interviewer probes behind it: why a recurrence over states is correct and what algebra it needs; how to recover an optimal alignment in linear space; why edit distance and the longest common subsequence are not expected to have much faster algorithms; how pseudo-polynomial time relates to NP-hardness, and how to approximate knapsack to any accuracy; and the duality theorem behind the patience-sorting algorithm for the longest increasing subsequence.

### Dynamic programming as paths in a DAG, over a semiring

Every dynamic program can be drawn as a graph. The states are the vertices. An edge from $u$ to $v$ means that the value of $v$ uses the value of $u$, and the edge is labelled with what this step contributes, for example the price of a coin. The graph has no cycles, so it is a **DAG**. A path from a base state to a state $v$ is one complete sequence of decisions that leads to $v$. The DP combines the results of all these paths. It takes their minimum, or their maximum, or adds them up.

There may be exponentially many paths, but the DP never lists them. It keeps one number per vertex and works edge by edge. Bellman (1957) called the reason the **principle of optimality**: to find the best over all paths into $v$, it is enough to know the best over all paths into each vertex $u$ just before it.

When is this allowed? Two operations are involved. One *combines* the results of different paths; write it as $\oplus$. The other *extends* a path by an edge; write it as $\otimes$. For cheapest paths, $\oplus$ is the minimum and $\otimes$ is ordinary addition. The condition is that a common extension can be done before or after combining:

```math
a\otimes(b\oplus c)=(a\otimes b)\oplus(a\otimes c).
```

This is the **distributive law**, known from ordinary numbers as $a(b+c)=ab+ac$. Two operations with this law and the usual rules (the order of combining does not matter, brackets may be moved, and there are neutral elements for both operations) form a **semiring**. The common cases are:

| Question | Combine paths with | Extend a path with |
|---|---|---|
| Cheapest | minimum | $+$ |
| Most valuable | maximum | $+$ |
| Number of ways | $+$ | $\times$ |
| Is it possible? | or | and |
| Most probable | maximum | $\times$ |

The last line is the Viterbi algorithm. So the same graph answers several questions if only the two operations are changed. If you have solved the "fewest" version of a problem, you have nearly solved the "how many" version.

In plain words, distributivity says that a common last step can be added after the comparison. Suppose two routes reach $u$ with costs 3 and 5, and the edge from $u$ to $v$ costs 2. Extending both routes and then comparing gives $\min(3+2,5+2)=5$. Comparing first and then extending gives $\min(3,5)+2=5$. The second way needs only one number at $u$. The same holds for counting. With 3 routes to $u$ and 2 parallel edges from $u$ to $v$, the total is $3\cdot2=6$, and it does not matter whether the 3 routes came from one group or from groups of 1 and 2, since $1\cdot2+2\cdot2=3\cdot2$.

A cost rule for which this fails needs a larger state. Suppose the cost of a path is its *largest edge minus its smallest edge*. The cheapest path to $u$ may be a bad beginning after the next edge is added, so keeping only one number per vertex is wrong.

There is one difference that causes many wrong counts. The minimum does not mind if the same solution is reached by several paths, because $\min(a,a)=a$. An operation with this property is called **idempotent**. A sum does mind, since $a+a$ is not $a$. **For counting, every object must therefore correspond to exactly one path.** The coins are the standard example. If any coin can follow any other, a path is an *ordered* sequence, and 1+2 and 2+1 are two paths. To count combinations, the graph must be built so that each has one path only. Processing the coins in a fixed order does this.

```python
import bisect, itertools, random

def t119_dag_dp(n_states, edges, start, plus, times, zero, one):
    """Generic DP over a DAG whose states 0..n-1 are in topological order: value of all paths from start."""
    value = [zero] * n_states
    value[start] = one
    for u in range(n_states):
        for v, label in edges.get(u, []):
            value[v] = plus(value[v], times(value[u], label))
    return value

t119_coins, t119_amount = (1, 2, 5), 12
# states are amounts; edges add one coin. Ordered sequences of coins are paths.
t119_edges = {a: [(a + c, c) for c in t119_coins if a + c <= t119_amount] for a in range(t119_amount + 1)}
t119_count = t119_dag_dp(t119_amount + 1, t119_edges, 0, lambda x, y: x + y, lambda x, c: x, 0, 1)
t119_fewest = t119_dag_dp(t119_amount + 1, t119_edges, 0, min, lambda x, c: x + 1, float('inf'), 0)
t119_feasible = t119_dag_dp(t119_amount + 1, t119_edges, 0, lambda x, y: x or y, lambda x, c: x, False, True)
t119_brute = sum(1 for k in range(t119_amount + 1) for seq in itertools.product(t119_coins, repeat=k)
                 if sum(seq) == t119_amount)
assert t119_count[t119_amount] == t119_brute
print(f'one DAG, three semirings for amount {t119_amount}: ordered ways {t119_count[t119_amount]} '
      f'(brute force {t119_brute}), fewest coins {t119_fewest[t119_amount]}, reachable {t119_feasible[t119_amount]}')
```

The code ran one graph with three pairs of operations. The states are the amounts from 0 to 12, and the edges add a coin of 1, 2 or 5. Counting gives 372 paths, which are the ordered sequences, as a complete list confirmed. The minimum gives 3 coins, and the last version reports that the amount is possible.

### Linear-space alignment: Hirschberg's algorithm

The *length* of an LCS needs only two rows, but the walk back needs the whole table of $mn$ entries. For two sequences of 100,000 letters that is $10^{10}$ entries. **Hirschberg's algorithm** (1975) finds the subsequence itself with $O(m+n)$ memory, at about twice the time.

The idea is divide and conquer. Cut $a$ in the middle into $a_1$ and $a_2$. In an optimal solution, $a_1$ is matched with some beginning of $b$ and $a_2$ with the rest. If we knew where $b$ must be cut, we would have two independent smaller problems. So for every position $k$ we compute two numbers: the LCS length of $a_1$ and the first $k$ letters of $b$, and the LCS length of $a_2$ and the remaining letters. The first numbers, for all $k$, are the last row of one table, and two rows of memory are enough to compute it. The second numbers come from the same computation with both strings reversed. Cut $b$ where the sum is largest, and solve the two parts in the same way.

A small example shows the split. Let $a=$ `abcb` and $b=$ `acb`, so $a_1=$ `ab` and $a_2=$ `cb`. Cut $b$ after $k$ letters:

| $k$ | Prefix of $b$ | LCS with `ab` | Suffix of $b$ | LCS with `cb` | Sum |
| :-: | :-: | :-: | :-: | :-: | :-: |
| 0 | empty | 0 | `acb` | 2 | 2 |
| 1 | `a` | 1 | `cb` | 2 | 3 |
| 2 | `ac` | 1 | `b` | 1 | 2 |
| 3 | `acb` | 2 | empty | 0 | 2 |

The best cut is $k=1$. The algorithm now solves the two smaller problems (`ab`, `a`) and (`cb`, `cb`) and joins their answers `a` and `cb`. All four numbers in the third column are the last row of *one* LCS table, which is why they cost no more than a single computation of the length.

**Why it is correct.** Write $b[:k]$ for the first $k$ letters of $b$ and $b[k:]$ for the rest. Any common subsequence of $a$ and $b$ has a first part whose letters lie in $a_1$ and a second part whose letters lie in $a_2$. In $b$, the first part ends before the second begins, so some cut $k$ separates them. Conversely, common subsequences of the two pairs can be joined. Therefore

```math
\mathrm{LCS}(a,b)=\max_{0\le k\le n}\bigl(\mathrm{LCS}(a_1,b[:k])+\mathrm{LCS}(a_2,b[k:])\bigr).
```

**Why it is not slower than twice the ordinary method.** The first level computes two tables of $\frac m2$ rows and $n$ columns, together $mn$ entries. The next level has the two problems with sizes $\frac m2$ by $k$ and $\frac m2$ by $n-k$. Together they have $\frac m2k+\frac m2(n-k)=\frac12mn$ entries, whatever $k$ is. Each further level halves this again. The total is

```math
mn\left(1+\tfrac12+\tfrac14+\cdots\right)\le2mn.
```

The same scheme works for edit distance, and programs that align long DNA sequences use it.

### Why alignment is quadratic: conditional lower bounds

Edit distance and LCS have resisted strongly subquadratic algorithms for fifty years. The best general improvement is a logarithmic factor: the "four Russians" technique precomputes all small blocks of the table and achieves $O(n^2/\log n)$ for constant alphabets (Masek and Paterson, 1980), and bit-parallel algorithms compute LCS rows $w$ cells at a time, $O(n^2/w)$ on a word RAM. Fine-grained complexity explains the barrier (Chapter 105): an $O(n^{2-\varepsilon})$ algorithm for edit distance would refute the strong exponential time hypothesis (Backurs and Indyk, STOC 2015), and the same holds for LCS (Abboud, Backurs and Vassilevska Williams, FOCS 2015; Bringmann and Künnemann, FOCS 2015). The reductions encode orthogonal-vectors instances as strings whose alignments must "choose" a pair of vectors. Practical speed-ups therefore change the problem: banded DP when the distance is at most $k$ ($`O(nk)`$), approximation (edit distance can be approximated within a constant factor in subquadratic time, a 2018 breakthrough by Chakraborty, Das, Goldenberg, Koucký and Saks), or filtering with hashes and seeds.

### Pseudo-polynomial time and an approximation scheme for knapsack

The knapsack table takes $O(nW)$ time. This looks like a polynomial, but running time is measured against the *length of the input*, and the number $W$ is written with only about $\log_2W$ digits. In terms of this length, $W$ is exponential. Such an algorithm, which is polynomial in the *values* of the numbers but not in their lengths, is called **pseudo-polynomial**.

Knapsack is NP-hard, so nobody expects a truly polynomial algorithm (Chapter 127 explains the term). This can be seen from subset sum, which is known to be NP-hard. Give each number $x$ to an item with weight $x$ and value $x$, and take $T$ as the capacity. A total value of $T$ is possible exactly when some subset has the sum $T$. So whoever could solve knapsack quickly could also solve subset sum quickly.

For some problems, small numbers do not help either. **Bin packing** asks for the fewest boxes of a given capacity that hold all items. It stays NP-hard even when all numbers are small, that is, bounded by a polynomial in $n$. Such problems are called **strongly NP-hard**. They have no pseudo-polynomial algorithm unless P = NP.

The size of the input is what makes the difference. Writing the capacity 1,000 takes 10 bits, and writing 1,000,000 takes 20 bits. The input has only 10 more bits, but the table is 1,000 times as large. By contrast, sorting twice as many numbers takes only a little more than twice as long. When a problem gives a limit such as $n\le100$ and $W\le10^5$, the DP does about $10^7$ steps and is practical. When $W$ can be $10^{18}$, it is not.

We can still come as close to the best value as we like. The starting point is the table indexed by value: for each total value $s$, store the smallest weight with which it can be reached. If $V$ is the sum of all values, this takes $O(nV)$. It is fast if the values are small numbers. The idea of Ibarra and Kim (1975) is to *make* them small by rounding.

Let $\varepsilon$ be the error we accept, for example 0.1 for 10 percent. Remove the items that are heavier than the capacity. Let $v_{\max}$ be the largest value that remains. Choose the unit

```math
K=\frac{\varepsilon\,v_{\max}}{n}
```

and measure each value in whole units, rounded down: $v_i'=\lfloor v_i/K\rfloor$. Then solve the problem exactly for the values $v_i'$. Each of them is at most $v_{\max}/K=n/\varepsilon$, so their sum is at most $n^2/\varepsilon$, and the table takes $O(n^3/\varepsilon)$ time. This is polynomial in $n$ and in $1/\varepsilon$. A method that reaches any chosen accuracy in such a time is called a **fully polynomial-time approximation scheme**, or FPTAS.

Let $S$ be the set that the method returns and $O$ a truly optimal set, with value $\mathrm{OPT}$. Then

Before reading the guarantee, look at the rounding on one example. The values are 60, 100 and 120, the weights are 10, 20 and 30, the capacity is 50, and $\varepsilon=0.5$. Then $K=0.5\cdot120/3=20$, and the rounded values are 3, 5 and 6. The best rounded choice is the last two items, with $5+6=11$. Their true value is 220, which is also the true optimum here. In general, rounding down loses less than $K$ for each item. With at most $n$ items the loss is less than $nK=\varepsilon v_{\max}$. Choosing $K$ in this way makes the loss a chosen fraction of the largest value.

```math
\sum_{i\in S}v_i\ge K\sum_{i\in S}v_i'\ge K\sum_{i\in O}v_i'\ge\sum_{i\in O}(v_i-K)\ge\mathrm{OPT}-nK=\mathrm{OPT}-\varepsilon v_{\max}\ge(1-\varepsilon)\mathrm{OPT},
```

Go through this chain from left to right.

The first step holds because rounding down gives $Kv_i'\le v_i$. The second holds because $S$ is the best set for the rounded values, so $O$ cannot be better there. In the third, rounding loses less than one unit per item, so $Kv_i'>v_i-K$. For the fourth, $O$ has at most $n$ items, so the total loss is at most $nK=\varepsilon v_{\max}$. For the last step, the most valuable item fits into the knapsack on its own, so $v_{\max}\le\mathrm{OPT}$, and the loss is at most $\varepsilon\cdot\mathrm{OPT}$.

So the result has at least the fraction $1-\varepsilon$ of the best possible value. Strongly NP-hard problems with whole-number values of moderate size cannot have such a scheme unless P = NP. In this sense knapsack is one of the easier NP-hard problems.

```python
def t119_lcs_row(a, b, counter):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            counter[0] += 1
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev

def t119_hirschberg(a, b, counter):
    if not a or not b:
        return ''
    if len(a) == 1:
        return a if a in b else ''
    mid = len(a) // 2
    forward = t119_lcs_row(a[:mid], b, counter)
    backward = t119_lcs_row(a[mid:][::-1], b[::-1], counter)
    k = max(range(len(b) + 1), key=lambda j: forward[j] + backward[len(b) - j])
    return t119_hirschberg(a[:mid], b[:k], counter) + t119_hirschberg(a[mid:], b[k:], counter)

def t119_is_subsequence(s, t):
    it = iter(t)
    return all(ch in it for ch in s)

t119_rng = random.Random(119)
for _ in range(300):
    a = ''.join(t119_rng.choice('ACGT') for _ in range(t119_rng.randint(0, 30)))
    b = ''.join(t119_rng.choice('ACGT') for _ in range(t119_rng.randint(0, 30)))
    s = t119_hirschberg(a, b, [0])
    assert len(s) == t119_lcs_row(a, b, [0])[-1] and t119_is_subsequence(s, a) and t119_is_subsequence(s, b)
for t119_n in (200, 800):
    a = ''.join(t119_rng.choice('ACGT') for _ in range(t119_n))
    b = ''.join(t119_rng.choice('ACGT') for _ in range(t119_n))
    counter = [0]
    s = t119_hirschberg(a, b, counter)
    print(f'n={t119_n}: Hirschberg LCS length {len(s)}, cells computed {counter[0]:,} = {counter[0] / t119_n ** 2:.2f} mn '
          f'(bound 2mn), memory O(n) per row')
def t119_knapsack_exact(weights, values, capacity):
    best = [0] * (capacity + 1)
    for w, v in zip(weights, values):
        for c in range(capacity, w - 1, -1):
            best[c] = max(best[c], best[c - w] + v)
    return best[capacity]

def t119_knapsack_fptas(weights, values, capacity, eps):
    """Ibarra-Kim scaling: exact DP over scaled values; returns the true value of the chosen set."""
    items = [(w, v) for w, v in zip(weights, values) if w <= capacity]
    if not items:
        return 0
    K = eps * max(v for _, v in items) / len(items)
    scaled = [int(v // K) for _, v in items]
    top = sum(scaled)
    INF = float('inf')
    lightest = [0] + [INF] * top              # lightest[s] = minimum weight reaching scaled value s
    chosen = [frozenset()] + [None] * top
    for i, ((w, v), sv) in enumerate(zip(items, scaled)):
        for s in range(top, sv - 1, -1):
            if lightest[s - sv] + w < lightest[s]:
                lightest[s], chosen[s] = lightest[s - sv] + w, chosen[s - sv] | {i}
    best = max(s for s in range(top + 1) if lightest[s] <= capacity)
    return sum(items[i][1] for i in chosen[best])

t119_worst = {0.5: 1.0, 0.1: 1.0}
for _ in range(200):
    n = t119_rng.randint(1, 15)
    weights = [t119_rng.randint(1, 30) for _ in range(n)]
    values = [t119_rng.randint(1, 1000) for _ in range(n)]
    capacity = t119_rng.randint(1, 100)
    exact = t119_knapsack_exact(weights, values, capacity)
    for eps in t119_worst:
        approx = t119_knapsack_fptas(weights, values, capacity, eps)
        assert approx <= exact and (exact == 0 or approx >= (1 - eps) * exact)
        if exact:
            t119_worst[eps] = min(t119_worst[eps], approx / exact)
print('FPTAS worst ratio over 200 instances:', {eps: round(r, 3) for eps, r in t119_worst.items()})
```

In the tests, Hirschberg's algorithm returned a common subsequence of optimal length for 300 random pairs of strings. With strings of 200 and 800 letters, it computed $1.99mn$ and $2.00mn$ entries, in agreement with the bound. On 200 random knapsack instances, the approximation gave at least 0.89 of the best value with $\varepsilon=0.5$ and at least 0.977 with $\varepsilon=0.1$. The guarantees are 0.5 and 0.9.

### Patience sorting, Mirsky's theorem and Erdős–Szekeres

The fast LIS method can be seen as a card game. Deal the numbers one after another onto piles. Each number goes on the leftmost pile whose top card is at least as large. If there is none, it starts a new pile on the right. The numbers in a pile never increase from bottom to top, and `tails` is the list of the top cards.

**Theorem.** The number of piles equals the length of the longest strictly increasing subsequence. It is also the smallest number of non-increasing subsequences into which the numbers can be divided.

*Step 1: no increasing subsequence is longer than the number of piles.* Two numbers of an increasing subsequence cannot be in the same pile, because within a pile the later number is never larger. So each pile contains at most one of them. The same argument works for *every* division into non-increasing subsequences, not only for our piles. Hence every division has at least LIS many parts.

*Step 2: there is an increasing subsequence with one number from each pile.* When a number $x$ is placed on a pile that is not the first, look at the top card of the pile to its left at that moment. This card is smaller than $x$, otherwise $x$ would have been placed there. It also came earlier. Draw a link from $x$ to it. Now start with any number in the last pile and follow the links to the first pile. Read backwards, this is an increasing subsequence with one number from each pile.

Together: the piles are at most as many as the LIS is long (step 2), and the LIS is at most as long as any division has parts (step 1). Our piles are one such division. So all these numbers are equal. $\square$

This is a case of a general theorem. In a set where some elements are ordered and others are not comparable, a **chain** is a group in which any two are comparable, and an **antichain** is a group in which no two are. Mirsky's theorem says that the longest chain is as long as the smallest number of antichains that cover the set. Here two numbers are ordered if the earlier one is also the smaller one. Chains are the increasing subsequences, and antichains are the non-increasing ones. Dilworth's theorem is the version with chains and antichains exchanged.

For $[10,9,2,5,3,7,101,18]$ the piles are $10,9,2$, then $5,3$, then $7$, then $101,18$. The tops are 2, 3, 7 and 18, the same as `tails`. There are four piles, and the LIS has length four. Follow the links from 18: when it was placed, the top of the third pile was 7; when 7 was placed, the top of the second was 3; when 3 was placed, the top of the first was 2. This gives the subsequence 2, 3, 7, 18.

A consequence is the **Erdős–Szekeres theorem** (1935): every sequence of more than $rs$ different numbers has an increasing subsequence of length $r+1$ or a decreasing one of length $s+1$. For $r=s=2$, any five different numbers contain three that increase or three that decrease. The proof uses the piles. If the longest increasing subsequence has length at most $r$, there are at most $r$ piles. More than $rs$ numbers on $r$ piles put more than $s$ on some pile. Since the numbers are different, they decrease from bottom to top. The bound cannot be improved: the four numbers 2, 1, 4, 3 contain neither three increasing nor three decreasing ones.

```python
def t119_patience(seq):
    """Greedy cover by non-increasing piles; returns the piles."""
    piles, tops = [], []
    for x in seq:
        i = bisect.bisect_left(tops, x)          # leftmost pile whose top is >= x
        if i == len(piles):
            piles.append([x]); tops.append(x)
        else:
            piles[i].append(x); tops[i] = x
    return piles

def t119_lis_brute(seq):
    return max((k for k in range(len(seq) + 1) for sub in itertools.combinations(seq, k)
                if all(p < q for p, q in zip(sub, sub[1:]))), default=0)

for _ in range(300):
    seq = [t119_rng.randint(0, 6) for _ in range(t119_rng.randint(0, 10))]
    piles = t119_patience(seq)
    assert all(all(p >= q for p, q in zip(pile, pile[1:])) for pile in piles)
    assert len(piles) == t119_lis_brute(seq)
for r, s in ((3, 3), (4, 5), (6, 6)):
    for _ in range(200):
        perm = t119_rng.sample(range(1000), r * s + 1)
        longest_up = len(t119_patience(perm))
        longest_down = len(t119_patience([-x for x in perm]))
        assert longest_up > r or longest_down > s
print('patience piles = LIS on 300 sequences; Erdos-Szekeres holds on 600 permutations of length rs + 1')
```

The program checked the theorem on 300 random sequences with repeated values, by comparing the number of piles with a search over all subsequences. It also checked the Erdős–Szekeres bound on 600 random orders of $rs+1$ numbers.

## Implementation laboratory

The laboratory implements every DP of the chapter and checks each against a brute force (exhaustive search over choices) on small random inputs; it also demonstrates the two loop-order subtleties (combinations versus compositions in coin change, and backward versus forward capacity loops in knapsack).

```python
import random, itertools, bisect, math
from functools import cache

rng = random.Random(119)

def check(fast, slow, gen, trials=500):
    for _ in range(trials):
        args = gen()
        assert fast(*args) == slow(*args), (args, fast(*args), slow(*args))

def rob(a):
    prev2 = prev1 = 0
    for x in a:
        prev2, prev1 = prev1, max(prev1, prev2 + x)
    return prev1
def rob_circle(a):
    return a[0] if len(a) == 1 else max(rob(a[1:]), rob(a[:-1])) if a else 0
def rob_brute(a, circle=False):
    best = 0
    for mask in range(1 << len(a)):
        idx = [i for i in range(len(a)) if mask >> i & 1]
        if any(j - i == 1 for i, j in zip(idx, idx[1:])):
            continue
        if circle and len(a) > 1 and 0 in idx and len(a) - 1 in idx:
            continue
        best = max(best, sum(a[i] for i in idx))
    return best
check(rob, rob_brute, lambda: ([rng.randint(0, 9) for _ in range(rng.randint(0, 10))],))
check(rob_circle, lambda a: rob_brute(a, True), lambda: ([rng.randint(0, 9) for _ in range(rng.randint(0, 10))],))

def decode_ways(s):
    dp = [1] + [0] * len(s)
    for i in range(1, len(s) + 1):
        if s[i - 1] != "0":
            dp[i] += dp[i - 1]
        if i >= 2 and 10 <= int(s[i - 2:i]) <= 26:
            dp[i] += dp[i - 2]
    return dp[-1]
def decode_brute(s):
    if not s:
        return 1
    total = 0
    if s[0] != "0":
        total += decode_brute(s[1:])
        if len(s) >= 2 and 10 <= int(s[:2]) <= 26:
            total += decode_brute(s[2:])
    return total
check(decode_ways, decode_brute, lambda: ("".join(rng.choice("0122367") for _ in range(rng.randint(0, 9))),))

def word_break(s, words):
    words, L = set(words), max(map(len, words), default=0)
    dp = [True] + [False] * len(s)
    for i in range(1, len(s) + 1):
        dp[i] = any(dp[j] and s[j:i] in words for j in range(max(0, i - L), i))
    return dp[-1]
def word_break_brute(s, words):
    return s == "" or any(s.startswith(w) and word_break_brute(s[len(w):], words) for w in words if w)
check(word_break, word_break_brute, lambda: ("".join(rng.choice("ab") for _ in range(rng.randint(0, 9))),
                                            ["".join(rng.choice("ab") for _ in range(rng.randint(1, 3))) for _ in range(3)]))

def denominations(coins, amount):
    coins = set(coins)
    if amount < 0 or any(c <= 0 for c in coins):
        raise ValueError("use positive denominations and a nonnegative amount")
    return coins

def coin_min(coins, A):
    coins = denominations(coins, A)
    dp = [0] + [math.inf] * A
    for a in range(1, A + 1):
        dp[a] = 1 + min((dp[a - c] for c in coins if c <= a), default=math.inf)
    return dp[A] if dp[A] < math.inf else -1
def coin_combinations(coins, A):
    coins = denominations(coins, A)
    dp = [1] + [0] * A
    for c in coins:
        for a in range(c, A + 1):
            dp[a] += dp[a - c]
    return dp[A]
def coin_sequences(coins, A):
    coins = denominations(coins, A)
    dp = [1] + [0] * A
    for a in range(1, A + 1):
        for c in coins:
            if c <= a:
                dp[a] += dp[a - c]
    return dp[A]
assert coin_combinations([1, 1], 1) == 1
assert coin_sequences([1, 1], 1) == 1
assert coin_combinations([], 0) == coin_sequences([], 0) == 1
assert coin_min([], 1) == -1
for solve in (coin_min, coin_combinations, coin_sequences):
    try:
        solve([0, 1], 1)
    except ValueError:
        pass
    else:
        raise AssertionError("zero is not a denomination")

def coin_brute(coins, A):
    multisets = [c for r in range(A + 1) for c in itertools.combinations_with_replacement(sorted(coins), r) if sum(c) == A]
    sequences = sum(len(set(itertools.permutations(m))) for m in multisets)
    return (min((len(m) for m in multisets), default=-1), len(multisets), sequences)
for _ in range(300):
    coins = sorted(set(rng.randint(1, 5) for _ in range(rng.randint(1, 3)))); A = rng.randint(0, 10)
    assert (coin_min(coins, A), coin_combinations(coins, A), coin_sequences(coins, A)) == coin_brute(coins, A)
print("coins [1, 2, 5], amount 5: combinations", coin_combinations([1, 2, 5], 5), "ordered sequences", coin_sequences([1, 2, 5], 5))

def knapsack_01(items, W):
    dp = [0] * (W + 1)
    for w, v in items:
        for c in range(W, w - 1, -1):          # backwards: each item at most once
            dp[c] = max(dp[c], dp[c - w] + v)
    return dp[W]
def knapsack_forward(items, W):              # the forward loop = unbounded knapsack
    dp = [0] * (W + 1)
    for w, v in items:
        for c in range(w, W + 1):
            dp[c] = max(dp[c], dp[c - w] + v)
    return dp[W]
def knapsack_brute(items, W, unbounded=False):
    if unbounded:
        @cache
        def best(c):
            return max([0] + [v + best(c - w) for w, v in items if w <= c])
        return best(W)
    return max(sum(v for w, v in s) for r in range(len(items) + 1) for s in itertools.combinations(items, r)
               if sum(w for w, v in s) <= W)
for _ in range(300):
    items = [(rng.randint(1, 6), rng.randint(1, 9)) for _ in range(rng.randint(0, 6))]; W = rng.randint(0, 12)
    assert knapsack_01(items, W) == knapsack_brute(items, W)
    assert knapsack_forward(items, W) == knapsack_brute(items, W, unbounded=True)
print("items [(3, 5)], W = 9: 0/1 backward loop", knapsack_01([(3, 5)], 9), " forward loop", knapsack_forward([(3, 5)], 9))

def target_sum_ways(nums, T):
    total = sum(nums)
    if (total + T) % 2 or abs(T) > total:
        return 0
    P = (total + T) // 2; dp = [1] + [0] * P
    for x in nums:
        for s in range(P, x - 1, -1):
            dp[s] += dp[s - x]
    return dp[P]
check(target_sum_ways, lambda nums, T: sum(sum(s * x for s, x in zip(signs, nums)) == T for signs in itertools.product((1, -1), repeat=len(nums))),
      lambda: ([rng.randint(0, 4) for _ in range(rng.randint(0, 7))], rng.randint(-6, 6)))

def can_partition(nums):
    total = sum(nums)
    if total % 2:
        return False
    bits = 1
    for x in nums:
        bits |= bits << x
    return bool(bits >> (total // 2) & 1)
check(can_partition, lambda nums: any(2 * sum(c) == sum(nums) for r in range(len(nums) + 1) for c in itertools.combinations(nums, r)),
      lambda: ([rng.randint(1, 9) for _ in range(rng.randint(0, 8))],))

def lis_quadratic(a):
    dp = [1] * len(a)
    for i in range(len(a)):
        for j in range(i):
            if a[j] < a[i]:
                dp[i] = max(dp[i], dp[j] + 1)
    return max(dp, default=0)
def lis_patience(a, strict=True):
    tails = []
    for x in a:
        k = (bisect.bisect_left if strict else bisect.bisect_right)(tails, x)
        if k == len(tails):
            tails.append(x)
        else:
            tails[k] = x
    return len(tails)
def lis_brute(a, strict=True):
    ok = (lambda c: all(x < y for x, y in zip(c, c[1:]))) if strict else (lambda c: all(x <= y for x, y in zip(c, c[1:])))
    return max((len(c) for r in range(len(a) + 1) for c in itertools.combinations(a, r) if ok(c)), default=0)
for _ in range(400):
    a = [rng.randint(0, 6) for _ in range(rng.randint(0, 10))]
    assert lis_quadratic(a) == lis_patience(a) == lis_brute(a)
    assert lis_patience(a, strict=False) == lis_brute(a, strict=False)

def max_envelopes(env):
    env = sorted(env, key=lambda e: (e[0], -e[1]))
    return lis_patience([h for _, h in env])
def envelopes_brute(env):
    best = 0
    for r in range(len(env) + 1):
        for p in itertools.permutations(env, r):
            if all(a[0] < b[0] and a[1] < b[1] for a, b in zip(p, p[1:])):
                best = max(best, r)
    return best
check(max_envelopes, envelopes_brute, lambda: ([(rng.randint(1, 4), rng.randint(1, 4)) for _ in range(rng.randint(0, 6))],), 200)

def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            cur[j] = prev[j - 1] + 1 if a[i - 1] == b[j - 1] else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]
def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = prev[j - 1] if a[i - 1] == b[j - 1] else 1 + min(prev[j], cur[j - 1], prev[j - 1])
        prev = cur
    return prev[-1]
@cache
def edit_brute(a, b):
    if not a or not b:
        return len(a) + len(b)
    if a[0] == b[0]:
        return edit_brute(a[1:], b[1:])
    return 1 + min(edit_brute(a[1:], b), edit_brute(a, b[1:]), edit_brute(a[1:], b[1:]))
def distinct_subsequences(s, t):
    dp = [1] + [0] * len(t)
    for ch in s:
        for j in range(len(t), 0, -1):          # backwards so each character of s is used once per j
            if t[j - 1] == ch:
                dp[j] += dp[j - 1]
    return dp[-1]
def interleave(a, b, c):
    if len(a) + len(b) != len(c):
        return False
    dp = [[False] * (len(b) + 1) for _ in range(len(a) + 1)]; dp[0][0] = True
    for i in range(len(a) + 1):
        for j in range(len(b) + 1):
            if i and a[i - 1] == c[i + j - 1] and dp[i - 1][j]: dp[i][j] = True
            if j and b[j - 1] == c[i + j - 1] and dp[i][j - 1]: dp[i][j] = True
    return dp[-1][-1]
rs = lambda n: "".join(rng.choice("abc") for _ in range(rng.randint(0, n)))
for _ in range(400):
    a, b = rs(7), rs(7)
    subs = lambda s: {"".join(c) for r in range(len(s) + 1) for c in itertools.combinations(s, r)}
    assert lcs(a, b) == max(len(x) for x in subs(a) & subs(b))
    assert edit_distance(a, b) == edit_brute(a, b)
    t = rs(3)
    assert distinct_subsequences(a, t) == sum(1 for c in itertools.combinations(range(len(a)), len(t)) if "".join(a[i] for i in c) == t)
    c = rs(6); x, y = rs(3), rs(3)
    def brute_il(a, b, c):
        if len(a) + len(b) != len(c): return False
        for pos in itertools.combinations(range(len(c)), len(a)):
            ai = iter(a); bi = iter(b)
            if "".join(next(ai) if k in pos else next(bi) for k in range(len(c))) == c:
                return True
        return False
    assert interleave(x, y, c) == brute_il(x, y, c)
    order = sorted(rng.sample(range(len(x) + len(y)), len(x))) if x + y else []
    xi, yi = iter(x), iter(y)
    woven = "".join(next(xi) if k in order else next(yi) for k in range(len(x) + len(y)))
    assert interleave(x, y, woven)

def maximal_square(grid):
    m, n = len(grid), len(grid[0]); dp = [[0] * (n + 1) for _ in range(m + 1)]; best = 0
    for i in range(m):
        for j in range(n):
            if grid[i][j]:
                dp[i + 1][j + 1] = 1 + min(dp[i][j + 1], dp[i + 1][j], dp[i][j]); best = max(best, dp[i + 1][j + 1])
    return best * best
def dungeon(d):
    m, n = len(d), len(d[0]); need = [[math.inf] * (n + 1) for _ in range(m + 1)]
    need[m][n - 1] = need[m - 1][n] = 1
    for i in range(m - 1, -1, -1):
        for j in range(n - 1, -1, -1):
            need[i][j] = max(1, min(need[i + 1][j], need[i][j + 1]) - d[i][j])
    return need[0][0]
for _ in range(300):
    m, n = rng.randint(1, 5), rng.randint(1, 5)
    g = [[int(rng.random() < 0.7) for _ in range(n)] for _ in range(m)]
    best = max([s * s for s in range(1, min(m, n) + 1) for i in range(m - s + 1) for j in range(n - s + 1)
                if all(g[i + a][j + b] for a in range(s) for b in range(s))], default=0)
    assert maximal_square(g) == best
    d = [[rng.randint(-6, 4) for _ in range(n)] for _ in range(m)]
    def min_health_brute():
        best = math.inf
        for moves in set(itertools.permutations("D" * (m - 1) + "R" * (n - 1))):
            i = j = 0; total = d[0][0]; lowest = total
            for mv in moves:
                i, j = (i + 1, j) if mv == "D" else (i, j + 1); total += d[i][j]; lowest = min(lowest, total)
            best = min(best, max(1, 1 - lowest))
        return best
    assert dungeon(d) == min_health_brute()

def longest_pal_subseq(s):
    n = len(s); dp = [[0] * n for _ in range(n)]
    for i in range(n - 1, -1, -1):
        dp[i][i] = 1
        for j in range(i + 1, n):
            dp[i][j] = dp[i + 1][j - 1] + 2 if s[i] == s[j] else max(dp[i + 1][j], dp[i][j - 1])
    return dp[0][n - 1] if n else 0
def min_pal_cuts(s):
    n = len(s); pal = [[False] * n for _ in range(n)]; cuts = [0] * n
    for j in range(n):
        cuts[j] = j
        for i in range(j + 1):
            if s[i] == s[j] and (j - i < 2 or pal[i + 1][j - 1]):
                pal[i][j] = True
                cuts[j] = 0 if i == 0 else min(cuts[j], cuts[i - 1] + 1)
    return cuts[-1] if n else 0
def burst_balloons(a):
    a = [1] + a + [1]; n = len(a); dp = [[0] * n for _ in range(n)]
    for length in range(2, n):
        for i in range(n - length):
            j = i + length
            dp[i][j] = max(dp[i][k] + dp[k][j] + a[i] * a[k] * a[j] for k in range(i + 1, j))
    return dp[0][n - 1]
def burst_brute(a):
    if not a:
        return 0
    return max((a[i - 1] if i else 1) * a[i] * (a[i + 1] if i + 1 < len(a) else 1) + burst_brute(a[:i] + a[i + 1:]) for i in range(len(a)))
def matrix_chain(p):
    n = len(p) - 1; dp = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            dp[i][j] = min(dp[i][k] + dp[k + 1][j] + p[i] * p[k + 1] * p[j + 1] for k in range(i, j))
    return dp[0][n - 1] if n else 0
@cache
def chain_brute(p):
    if len(p) <= 2:
        return 0
    return min(chain_brute(p[:k + 1]) + chain_brute(p[k:]) + p[0] * p[k] * p[-1] for k in range(1, len(p) - 1))
for _ in range(300):
    s = rs(8)
    assert longest_pal_subseq(s) == max((r for r in range(len(s) + 1) for c in itertools.combinations(s, r) if c == c[::-1]), default=0)
    if s:
        def cuts_brute(s):
            return 0 if s == s[::-1] else min(1 + cuts_brute(s[i:]) for i in range(1, len(s)) if s[:i] == s[:i][::-1])
        assert min_pal_cuts(s) == cuts_brute(s)
    a = [rng.randint(1, 5) for _ in range(rng.randint(0, 6))]
    assert burst_balloons(a) == burst_brute(a)
    p = tuple(rng.randint(1, 9) for _ in range(rng.randint(2, 7)))
    assert matrix_chain(list(p)) == chain_brute(p)

def stock_cooldown(prices):
    hold, sold, rest = -math.inf, -math.inf, 0
    for p in prices:
        hold, sold, rest = max(hold, rest - p), hold + p, max(rest, sold)
    return max(sold, rest)
def stock_k(prices, k):
    hold = [-math.inf] * (k + 1); free = [0] * (k + 1)
    for p in prices:
        for t in range(k, 0, -1):
            free[t] = max(free[t], hold[t] + p)
            hold[t] = max(hold[t], free[t - 1] - p)
    return max(free)
def stock_brute(prices, k=None, cooldown=False):
    @cache
    def go(i, holding, used, cool):
        if i == len(prices):
            return 0
        best = go(i + 1, holding, used, False)
        if holding:
            best = max(best, prices[i] + go(i + 1, False, used, cooldown))
        elif not cool and (k is None or used < k):
            best = max(best, -prices[i] + go(i + 1, True, used + 1, False))
        return best
    return go(0, False, 0, False)
for _ in range(300):
    prices = [rng.randint(1, 9) for _ in range(rng.randint(0, 9))]; k = rng.randint(0, 3)
    assert stock_cooldown(prices) == stock_brute(prices, cooldown=True)
    assert stock_k(prices, k) == stock_brute(prices, k=k)
print("all dynamic-programming checks pass")
```

All checks pass in the recorded run: every DP agrees with an exhaustive search on 200–500 random small inputs, including house robber in a line and a circle, decode ways with zeros, word break, the three coin-change questions (the run prints 4 combinations and 9 ordered sequences for amount 5 with coins 1, 2 and 5), the 0/1 and unbounded knapsacks (the run prints 5 for one item of weight 3 and value 5 with capacity 9 under the backward loop, and 15 under the forward loop, which takes the item three times), target sum, equal partition with a bitset, LIS by both methods and for non-strict order, Russian-doll envelopes with the descending tie-break, LCS, edit distance, distinct subsequences, interleaving, maximal square, the dungeon game computed backwards, longest palindromic subsequence, minimum palindrome cuts, burst balloons, matrix-chain ordering, and the stock problems with a cooldown and with at most $k$ transactions.

## Interview questions with model answers

**"How do you recognize a DP problem?"** The brute-force recursion revisits the same subproblems (overlapping subproblems), and optimal answers are built from optimal answers of subproblems; typical phrasings are counting ways, minimum or maximum over choices, and feasibility over sequences.

**"Top-down or bottom-up?"** Top-down is faster to derive and computes only reachable states; bottom-up avoids recursion limits and call overhead and enables memory optimization. Either is acceptable; say why you chose.

**"Why does the 0/1 knapsack loop run backwards over capacity?"** So that `dp[c - w]` still refers to the state before the current item was considered; a forward loop allows reusing the item and solves the unbounded problem.

**"Why does the coin-change combinations loop put coins outside?"** It builds combinations in a canonical coin order, counting each multiset once; amounts outside counts ordered sequences.

**"Is the `tails` array in patience sorting an LIS?"** No; it stores the minimum tail for each length, possibly from different subsequences; its length equals the LIS length.

## Hard interview questions with worked answers

**Q1. "Edit distance with $m,n$ up to $10^5$ but the answer known to be at most $k=100$."** Only cells with $|i-j|\le k$ can have values at most $k$, so compute a diagonal band of width $2k+1$: $O(k\cdot\max(m,n))$ time. (Ukkonen's and Myers' algorithms refine this to $O((m+n)k)$ and $O((m+n)D)$.)

**Q2. "Count the number of LIS (strictly increasing subsequences of maximum length)."** Alongside `dp[i]` (length of the LIS ending at $i$), keep `cnt[i]` (number of such subsequences): for each $j< i$ with $a_j< a_i$, if `dp[j] + 1 > dp[i]` then set `dp[i] = dp[j] + 1, cnt[i] = cnt[j]`, else if equal add `cnt[j]`. The answer sums `cnt[i]` over $i$ with maximal `dp[i]`. $O(n^2)$; $O(n\log n)$ with a Fenwick tree over values storing (length, count) pairs (Chapter 124).

**Q3. "The interviewer says your memoized solution is $O(n^2)$ states but runs out of memory at $n=10^4$. What do you do?"** $10^8$ states with Python objects in a dictionary or `lru_cache` need many gigabytes. Convert to bottom-up and keep only the rows that the transition needs (often two rows of $10^4$ integers), or use a NumPy array of a fixed-width integer type; if reconstruction is needed, use Hirschberg's divide and conquer or store compact choice bits.

## Exercises

**Exercise 119.1.** State the five parts (state, transition, base, order, answer) for "minimum number of perfect squares summing to $n$" and give the complexity.

*Solution.* State `dp[k]` = minimum number of squares summing to $k$; transition $\text{dp}[k]=1+\min_{s^2\le k}\text{dp}[k-s^2]$; base `dp[0] = 0`; order $k$ increasing; answer `dp[n]`. $O(n\sqrt n)$. (Lagrange's four-square theorem bounds the answer by 4, which allows an $O(\sqrt n)$ number-theoretic solution.)

**Exercise 119.2.** Explain why `distinct_subsequences` iterates $j$ backwards in its one-row form.

*Solution.* `dp[j]` must be updated from `dp[j - 1]` as it was before processing the current character of $s$; iterating $j$ upwards would use `dp[j - 1]` already updated with the same character, letting one character of $s$ match two positions of $t$. It is the same reason as the backward capacity loop of the 0/1 knapsack.

**Exercise 119.3.** Give the DP for the minimum number of coins when each coin can be used at most once, and its loop order.

*Solution.* A 0/1 knapsack minimizing count: `dp[a] = min(dp[a], dp[a - c] + 1)` for each coin, with $a$ descending.

```python
def coin_min_once(coins, A):
    dp = [0] + [math.inf] * A
    for c in coins:
        for a in range(A, c - 1, -1):
            dp[a] = min(dp[a], dp[a - c] + 1)
    return dp[A] if dp[A] < math.inf else -1
assert coin_min_once([1, 2, 5], 11) == -1 and coin_min_once([1, 2, 5, 3], 11) == 4 and coin_min_once([5, 5, 1], 10) == 2
```

**Exercise 119.4.** Count the ways to decode a digit string where `1`–`26` map to letters (`"226"` has three decodings), and handle zeros correctly.

*Solution.* `dp[i]` = number of decodings of the first $i$ digits: add `dp[i-1]` if digit $i$ is not `0` (a one-digit code), and `dp[i-2]` if the two digits ending at $i$ form a number from 10 to 26. Base `dp[0] = 1`. A `0` can only be the second digit of `10` or `20`, which the rules enforce; a string with an unmatched zero has zero decodings. $O(n)$ time, $O(1)$ memory with two variables.

```python
import random, itertools
from functools import lru_cache

def num_decodings(s):
    prev2, prev = 0, 1                        # dp[i-2], dp[i-1] with dp[0] = 1
    for i, ch in enumerate(s):
        cur = prev if ch != "0" else 0
        if i and 10 <= int(s[i - 1:i + 1]) <= 26: cur += prev2
        prev2, prev = prev, cur
    return prev if s else 0

def brute_decodings(s):
    if not s: return 1
    total = 0
    if s[0] != "0": total += brute_decodings(s[1:])
    if len(s) >= 2 and 10 <= int(s[:2]) <= 26: total += brute_decodings(s[2:])
    return total
r = random.Random(1194)
for _ in range(500):
    s = "".join(r.choice("0122367") for _ in range(r.randint(1, 10)))
    assert num_decodings(s) == brute_decodings(s)
```

**Exercise 119.5.** Find the maximum-area square of 1s in a binary matrix.

*Solution.* `dp[i][j]` = side of the largest all-ones square with bottom-right corner $(i,j)$: zero if the cell is 0, otherwise $1+\min(\text{dp}[i-1][j],\text{dp}[i][j-1],\text{dp}[i-1][j-1])$. *Why the minimum.* A square of side $s$ ending at $(i,j)$ exists exactly when squares of side $s-1$ end at the three neighbours (they overlap to cover all but the corner cell). $O(mn)$.

```python
def max_square(M):
    if not M: return 0
    n, m = len(M), len(M[0]); dp = [[0] * (m + 1) for _ in range(n + 1)]; best = 0
    for i in range(n):
        for j in range(m):
            if M[i][j]:
                dp[i + 1][j + 1] = 1 + min(dp[i][j + 1], dp[i + 1][j], dp[i][j]); best = max(best, dp[i + 1][j + 1])
    return best * best
for _ in range(300):
    M = [[1 if r.random() < 0.7 else 0 for _ in range(r.randint(1, 5))]]; M += [[1 if r.random() < 0.7 else 0 for _ in M[0]] for _ in range(r.randint(0, 4))]
    n, m = len(M), len(M[0])
    brute = max([s * s for s in range(1, min(n, m) + 1) for i in range(n - s + 1) for j in range(m - s + 1)
                 if all(M[a][b] for a in range(i, i + s) for b in range(j, j + s))], default=0)
    assert max_square(M) == brute
```

**Exercise 119.6.** House robber on a circle: houses are in a ring, adjacent houses cannot both be robbed; maximize the total.

*Solution.* The first and last houses are adjacent, so at most one of them is robbed: solve the line problem on houses $0..n-2$ and on $1..n-1$ and take the better (with $n=1$ handled separately). Each line problem is the recurrence `best[i] = max(best[i-1], best[i-2] + a_i)`.

```python
def rob_line(a):
    take = skip = 0
    for x in a: take, skip = skip + x, max(take, skip)
    return max(take, skip)
def rob_circle(a):
    if len(a) == 1: return a[0]
    return max(rob_line(a[:-1]), rob_line(a[1:]))
for _ in range(300):
    a = [r.randint(0, 9) for _ in range(r.randint(1, 10))]; n = len(a)
    brute = max(sum(a[i] for i in S) for k in range(n + 1) for S in itertools.combinations(range(n), k)
                if all((j - i) % n not in (1, n - 1) or n == 1 for i in S for j in S if i < j))
    assert rob_circle(a) == brute
```

**Exercise 119.7.** Compute the minimum path sum from the top to the bottom of a triangle of numbers, moving to adjacent numbers on the row below, using $O(n)$ extra memory.

*Solution.* Process rows from the bottom up: `best[j] = row[j] + min(best[j], best[j+1])`, overwriting a single array that starts as the last row. Bottom-up avoids the boundary cases of the top-down version and leaves the answer in `best[0]`.

```python
def triangle_min(tri):
    best = list(tri[-1])
    for row in reversed(tri[:-1]):
        best = [row[j] + min(best[j], best[j + 1]) for j in range(len(row))]
    return best[0]
for _ in range(300):
    n = r.randint(1, 7); tri = [[r.randint(-5, 9) for _ in range(i + 1)] for i in range(n)]
    def paths(i, j):
        if i == n - 1: return [tri[i][j]]
        return [tri[i][j] + s for s in paths(i + 1, j) + paths(i + 1, j + 1)]
    assert triangle_min(tri) == min(paths(0, 0))
```

**Exercise 119.8.** Count the distinct paths from the top-left to the bottom-right of a grid with obstacles, moving right or down, and explain why the answer for an empty $m\times n$ grid is $\binom{m+n-2}{m-1}$.

*Solution.* `ways[i][j] = ways[i-1][j] + ways[i][j-1]` for free cells and 0 for obstacles, with `ways[0][0] = 1` if the start is free. In an empty grid every path is a sequence of $m-1$ downs and $n-1$ rights in some order, and choosing the positions of the downs among the $m+n-2$ moves determines the path.

```python
import math
def unique_paths(G):
    n, m = len(G), len(G[0]); ways = [[0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            if G[i][j]: continue
            ways[i][j] = 1 if (i, j) == (0, 0) else (ways[i - 1][j] if i else 0) + (ways[i][j - 1] if j else 0)
    return ways[-1][-1]
for m_ in range(1, 7):
    for n_ in range(1, 7):
        assert unique_paths([[0] * n_ for _ in range(m_)]) == math.comb(m_ + n_ - 2, m_ - 1)
for _ in range(200):
    G = [[1 if r.random() < 0.2 else 0 for _ in range(r.randint(1, 5))]]; G += [[1 if r.random() < 0.2 else 0 for _ in G[0]] for _ in range(r.randint(0, 4))]
    n, m = len(G), len(G[0])
    @lru_cache(None)
    def count(i, j):
        if i >= n or j >= m or G[i][j]: return 0
        if (i, j) == (n - 1, m - 1): return 1
        return count(i + 1, j) + count(i, j + 1)
    assert unique_paths(G) == count(0, 0)
```

**Exercise 119.9.** Best time to buy and sell a stock with a cooldown of one day after each sale; maximize profit with unlimited transactions.

*Solution.* A state machine over days with three states: holding a share, just sold (cooldown next day), and free (not holding, may buy). Transitions: `hold = max(hold, free - p)`, `sold = hold + p`, `free = max(free, sold)` (using the previous day's values). The answer is `max(sold, free)` at the end. $O(n)$.

```python
def max_profit_cooldown(prices):
    hold, sold, free = float("-inf"), float("-inf"), 0
    for p in prices:
        hold, sold, free = max(hold, free - p), hold + p, max(free, sold)
    return max(sold, free, 0)
def brute_profit(prices):
    @lru_cache(None)
    def go(i, holding, cooldown):
        if i == len(prices): return 0
        best = go(i + 1, holding, False)
        if holding: best = max(best, prices[i] + go(i + 1, False, True))
        elif not cooldown: best = max(best, -prices[i] + go(i + 1, True, False))
        return best
    return go(0, False, False)
for _ in range(400):
    prices = [r.randint(1, 9) for _ in range(r.randint(0, 9))]
    assert max_profit_cooldown(prices) == brute_profit(prices)
```

## Graded practice: dynamic programming

The first exercises need only the definitions and a pencil. The later ones are at interview level. Their themes are common in published question collections, but no company is named because we have not confirmed where a given question was asked. For every problem, first write one sentence that begins "`dp[i]` is …". If you cannot finish the sentence, the state is not ready.

### Warm-up

**Exercise 119.10.** Each stair has a cost, paid when you step on it: 10, 15, 20. You may start on the first or the second stair, and climb one or two stairs at a time. Find the smallest cost to get past the last stair.

*Solution.* Let `dp[i]` be the smallest cost to *stand at position* $i$ before paying for it, where position 3 is past the last stair. Starting is free at positions 0 and 1, so `dp[0] = dp[1] = 0`. Then `dp[2]` $=\min(0+15,\ 0+10)=10$ and `dp[3]` $=\min(10+20,\ 0+15)=15$. Step on the stair of cost 15 and jump past the end. A solution that defines `dp[i]` as the cost *including* stair $i$ is also right, but then the answer is the minimum of the last two entries.

**Exercise 119.11.** Fill the minimum-coin table for coins 2 and 5 and amounts 0 to 7. How many combinations make 7?

*Solution.* The table is 0, $\infty$, 1, $\infty$, 2, 1, 3, 2. Amount 1 is impossible. Amount 3 would need amount 1, so it is impossible too. Amount 6 uses $2+2+2$, since taking a 5 leaves the impossible amount 1. Amount 7 uses $5+2$. This is the only combination for 7: with no 5 the sum is even, and with one 5 the rest must be 2.

**Exercise 119.12.** Give a sufficient state for each problem: (a) paint a row of houses with three colours so that neighbours differ, at least cost; (b) 0/1 knapsack in which at most $m$ items may be taken; (c) the shortest path in a grid if one wall may be removed; (d) count the strings of length $n$ over `A` and `B` without three equal letters in a row; (e) the largest product of a contiguous subarray.

*Solution.* (a) The number of houses painted and the colour of the last one. (b) The number of items considered, the remaining capacity and the number of items taken. (c) The cell and whether the removal has been used; since moves go in all directions, this is a BFS on pairs and not a table filled row by row. (d) The length, and the length of the final run, 1 or 2. By symmetry the letter is not needed for counting. (e) The position, with both the largest and the smallest product ending there, because a negative number turns the smallest product into the largest.

**Exercise 119.13.** Fill the LCS table for `ABCB` and `BDCB`, and recover one common subsequence of the largest length.

*Solution.* The rows after the zero row are A: 0, 0, 0, 0, 0; B: 0, 1, 1, 1, 1; C: 0, 1, 1, 2, 2; B: 0, 1, 1, 2, 3. The answer is 3. From the corner, `B` matches, then `C` matches. We are then at `AB` and `BD`. The letters differ, and the cell on the left has the same value 1, so go left. Then `B` matches. The subsequence is `BCB`.

**Exercise 119.14 (debugging).** This function should decide whether a list can be split into two parts with equal sums. Find a smallest failing input and repair it.

```python
# fragment
def can_split(nums):
    total = sum(nums)
    if total % 2: return False
    dp = [True] + [False] * (total // 2)
    for x in nums:
        for t in range(x, total // 2 + 1):
            dp[t] = dp[t] or dp[t - x]
    return dp[-1]
```

*Solution.* For $[1,3]$ the target is 2. The forward loop makes sum 1 reachable, and then uses the *same* 1 again to reach 2. It returns true, but 1 and 3 are not equal. Each number may be used once, so the sums must run downwards: `range(total // 2, x - 1, -1)`. No list with a single number fails for positive numbers, since a number larger than half the total never enters the loop.

**Exercise 119.15 (debugging).** A candidate saves memory in the LCS by using one row. Why does it return 2 for `a` and `aa`?

```python
# fragment
def lcs_length(a, b):
    row = [0] * (len(b) + 1)
    for x in a:
        for j, y in enumerate(b, 1):
            row[j] = row[j - 1] + 1 if x == y else max(row[j], row[j - 1])
    return row[-1]
```

*Solution.* A match needs the diagonal value from the *previous* row. When cell $j$ is computed, cell $j-1$ has already been replaced by its new value. So the single letter `a` is matched with both letters of `aa`. Reversing the loop does not help here, because the other case needs the *new* value on the left. Save the old value before replacing it.

```python
import random as _g119r, itertools as _g119it
_g119rng = _g119r.Random(119)

def g119_lcs_length(a, b):
    row = [0] * (len(b) + 1)
    for x in a:
        diagonal = 0                              # previous row, column j - 1
        for j, y in enumerate(b, 1):
            old = row[j]
            row[j] = diagonal + 1 if x == y else max(row[j], row[j - 1])
            diagonal = old
    return row[-1]

def g119_subsequences(s):
    return {"".join(c) for k in range(len(s) + 1) for c in _g119it.combinations(s, k)}

assert g119_lcs_length("a", "aa") == 1
for _ in range(300):
    a, b = ("".join(_g119rng.choice("abc") for _ in range(_g119rng.randint(0, 6))) for _ in range(2))
    assert g119_lcs_length(a, b) == max(map(len, g119_subsequences(a) & g119_subsequences(b)))
```

### Interview level

**Exercise 119.16 (coding).** There are $n$ houses and $K$ colours. Painting house $i$ with colour $c$ costs `cost[i][c]`. Neighbouring houses must have different colours. Find the smallest total cost, first in $O(nK^2)$ and then in $O(nK)$ time.

*Solution.* Let `dp[c]` be the smallest cost for the houses so far when the last one has colour $c$. For the next house, `new[c]` is `cost[i][c]` plus the smallest old value over colours *other than* $c$. Computing this minimum separately for each colour costs $K^2$ per house. But the minimum over the other colours is almost always the overall minimum. Only for the colour that attains it do we need the second smallest value. Find these two values once per house. With $K=1$ and more than one house no painting exists.

```python
def g119_paint(cost):
    if not cost: return 0
    previous = [0] * len(cost[0])
    for i, row in enumerate(cost):
        order = sorted(range(len(row)), key=previous.__getitem__)[:2]   # a linear scan also works
        first = order[0]
        low = previous[first]
        second = previous[order[1]] if len(order) > 1 else float('inf')
        if i == 0: second = low = 0
        previous = [c + (second if colour == first else low) for colour, c in enumerate(row)]
    return min(previous)

for _ in range(300):
    n, colours = _g119rng.randint(1, 5), _g119rng.randint(1, 4)
    cost = [[_g119rng.randint(0, 9) for _ in range(colours)] for _ in range(n)]
    options = [sum(cost[i][c] for i, c in enumerate(p)) for p in _g119it.product(range(colours), repeat=n)
               if all(x != y for x, y in zip(p, p[1:]))]
    assert g119_paint(cost) == min(options, default=float('inf'))
```

The sort is used for short code and costs $O(K\log K)$; a scan for the two smallest values gives the promised $O(nK)$.

**Exercise 119.17 (coding).** Return an actual longest strictly increasing subsequence in $O(n\log n)$ time, not only its length.

*Solution.* Store *indices* instead of values. For each length, keep the index of the smallest tail. When element $i$ is placed at position $k$, the element before it in a subsequence of length $k+1$ is the one that is at position $k-1$ *at this moment*. Record it as the parent of $i$. Later replacements do not change recorded parents. At the end, follow the parents from the last position.

```python
from bisect import bisect_left as _g119bl

def g119_lis(a):
    tails, where, parent = [], [], [-1] * len(a)
    for i, x in enumerate(a):
        k = _g119bl(tails, x)
        if k: parent[i] = where[k - 1]
        tails[k:k + 1] = [x]; where[k:k + 1] = [i]          # replace, or append when k is the end
    out, i = [], where[-1] if where else -1
    while i >= 0: out.append(a[i]); i = parent[i]
    return out[::-1]

assert g119_lis([10, 9, 2, 5, 3, 7, 101, 18]) == [2, 3, 7, 18] and g119_lis([3, 4, 1]) == [3, 4]
for _ in range(400):
    a = [_g119rng.randint(0, 7) for _ in range(_g119rng.randint(0, 8))]
    got, choices = g119_lis(a), [c for k in range(len(a) + 1) for c in _g119it.combinations(a, k)]
    assert tuple(got) in choices and all(x < y for x, y in zip(got, got[1:]))
    assert len(got) == max(len(c) for c in choices if all(x < y for x, y in zip(c, c[1:])))
```

**Exercise 119.18 (coding).** Return a shortest list of edits that turns $a$ into $b$, and check it by applying it.

*Solution.* Fill the edit-distance table. Then walk back from the corner. At each cell, take a move whose cost explains the value of the cell. The list is produced from right to left, so reverse it. In the test, the script is applied by copying letters: `keep` copies one letter of $a$, `delete` skips one, `insert` writes a new letter, and `replace` does both.

```python
def g119_edit_script(a, b):
    m, n = len(a), len(b)
    d = [[i + j if i == 0 or j == 0 else 0 for j in range(n + 1)] for i in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    script, i, j = [], m, n
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            script.append(('keep' if a[i - 1] == b[j - 1] else 'replace', b[j - 1])); i -= 1; j -= 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            script.append(('delete', a[i - 1])); i -= 1
        else:
            script.append(('insert', b[j - 1])); j -= 1
    return d[m][n], script[::-1]

def g119_apply(a, script):
    out, i = [], 0
    for action, letter in script:
        if action != 'delete': out.append(letter if action != 'keep' else a[i])
        if action != 'insert': i += 1
    assert i == len(a)
    return "".join(out)

assert g119_edit_script("horse", "ros")[0] == 3
for _ in range(300):
    a, b = ("".join(_g119rng.choice("abc") for _ in range(_g119rng.randint(0, 6))) for _ in range(2))
    distance, script = g119_edit_script(a, b)
    assert g119_apply(a, script) == b and sum(x != 'keep' for x, _ in script) == distance
    assert g119_edit_script(b, a)[0] == distance
```

The random test shows that the script has the claimed length and works. That no shorter script exists follows from the recurrence, which the laboratory compares with an exhaustive search.

**Exercise 119.19 (coding).** Stones have positive integer weights. Smashing two stones of weights $x\ge y$ leaves one of weight $x-y$. You choose the pairs. What is the smallest possible final weight?

*Solution.* After all smashes, the final weight is a sum of the original weights with signs plus and minus. For example, $x-(y-z)=x-y+z$. So the final weight is the difference between two groups, $\vert\text{total}-2S\vert$, where $S$ is the sum of one group, and it can never be below the smallest such difference. That smallest difference can also be reached: always smash a stone of one group against a stone of the other, and leave what remains in the group of the heavier stone. The difference of the groups stays the same. In the end one group is empty. If several stones remain in the other group, then moving the lightest one across would make the difference smaller, which contradicts the choice of the best split. So one stone, or none, remains.

The task is therefore a subset sum: find the reachable sum closest to half the total. Smashing the two heaviest stones each time is a different problem (Chapter 115) and is not optimal here.

```python
def g119_last_stone(stones):
    reach, total = 1, sum(stones)
    for x in stones: reach |= reach << x
    return min(abs(total - 2 * s) for s in range(total + 1) if reach >> s & 1)

def g119_smash(stones):
    if len(stones) < 2: return sum(stones)
    return min(g119_smash(tuple(sorted(s for k, s in enumerate(stones) if k not in (i, j))
                                + [abs(stones[i] - stones[j])] * (stones[i] != stones[j])))
               for i in range(len(stones)) for j in range(i))

assert g119_last_stone([31, 26, 33, 21, 40]) == 5
for _ in range(150):
    stones = tuple(_g119rng.randint(1, 12) for _ in range(_g119rng.randint(1, 5)))
    assert g119_last_stone(stones) == g119_smash(stones)
```

**Exercise 119.20 (coding).** From a list of numbers, choosing a value $v$ earns $v$, but deletes every copy of $v-1$ and $v+1$. Other copies of $v$ can then be chosen as well. Maximize the total.

*Solution.* Once $v$ is chosen, taking all its copies costs nothing more. So the value $v$ has total worth $v\cdot\text{count}(v)$, and two consecutive values cannot both be chosen. This is the house robber on the number line. For $[2,2,3,3,3,4]$ the worths of 2, 3 and 4 are 4, 9 and 4. Choose either 3 alone, for 9, or 2 and 4, for 8. If the values are large but few, sort the distinct values and check whether neighbours differ by exactly 1.

```python
from collections import Counter as _g119C

def g119_delete_earn(nums):
    count, take, skip, last = _g119C(nums), 0, 0, None
    for v in sorted(count):
        best = max(take, skip)
        take, skip = v * count[v] + (skip if last == v - 1 else best), best
        last = v
    return max(take, skip)

assert g119_delete_earn([2, 2, 3, 3, 3, 4]) == 9
for _ in range(300):
    nums = [_g119rng.randint(1, 8) for _ in range(_g119rng.randint(0, 8))]
    values = set(nums)
    sets = [c for k in range(len(values) + 1) for c in _g119it.combinations(sorted(values), k)
            if all(y - x > 1 for x, y in zip(c, c[1:]))]
    assert g119_delete_earn(nums) == max(sum(v for v in nums if v in c) for c in sets)
```

**Exercise 119.21 (coding).** Find the length of the longest arithmetic subsequence, which is a subsequence with a constant difference between neighbours. For $[9,4,7,2,10]$ the answer is 3, from 4, 7, 10.

*Solution.* "The longest one ending at $i$" is not sufficient. To extend it, we must know its difference. So let `dp[i][d]` be the largest length for a subsequence that ends at $i$ with difference $d$. For each $j< i$, set $d=a_i-a_j$ and use $\text{dp}[j][d]+1$, or 2 if no such entry exists. The differences are kept in a dictionary, because most of them do not occur. There are $O(n^2)$ pairs, so time and memory are $O(n^2)$ on average for hashing. For a fixed $d$, a later equal value $a_j$ has a length at least as large, so overwriting an entry is safe.

```python
def g119_arithmetic(a):
    if len(a) < 3: return len(a)
    dp, best = [], 2
    for i, x in enumerate(a):
        dp.append({})
        for j in range(i):
            d = x - a[j]
            dp[i][d] = dp[j].get(d, 1) + 1
            best = max(best, dp[i][d])
    return best

assert g119_arithmetic([9, 4, 7, 2, 10]) == 3
for _ in range(400):
    a = [_g119rng.randint(0, 7) for _ in range(_g119rng.randint(0, 8))]
    good = [k for k in range(len(a) + 1) for c in _g119it.combinations(a, k)
            if len({y - x for x, y in zip(c, c[1:])}) <= 1]
    assert g119_arithmetic(a) == max(good)
```

**Exercise 119.22 (coding).** Each string consists of zeros and ones. Choose the largest number of strings that together use at most $m$ zeros and $n$ ones.

*Solution.* This is a 0/1 knapsack with two capacities. Let `dp[i][j]` be the largest number of strings with at most $i$ zeros and $j$ ones. For a string with $z$ zeros and $w$ ones, try $\text{dp}[i-z][j-w]+1$. *Both* loops run downwards, so the value that is read has not yet used the current string. The time is $O(Lmn)$ for $L$ strings. The state needs both numbers: a string that is short may still use up the one symbol that is scarce.

```python
def g119_zeros_ones(strings, m, n):
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for s in strings:
        z, w = s.count("0"), s.count("1")
        for i in range(m, z - 1, -1):
            for j in range(n, w - 1, -1):
                dp[i][j] = max(dp[i][j], dp[i - z][j - w] + 1)
    return dp[m][n]

assert g119_zeros_ones(["10", "0001", "111001", "1", "0"], 5, 3) == 4
for _ in range(200):
    strings = ["".join(_g119rng.choice("01") for _ in range(_g119rng.randint(1, 4))) for _ in range(_g119rng.randint(0, 6))]
    m, n = _g119rng.randint(0, 6), _g119rng.randint(0, 6)
    fits = [k for k in range(len(strings) + 1) for c in _g119it.combinations(strings, k)
            if "".join(c).count("0") <= m and "".join(c).count("1") <= n]
    assert g119_zeros_ones(strings, m, n) == max(fits)
```

**Exercise 119.23 (coding).** How many ways are there to obtain the sum $T$ with $n$ distinguishable dice, each with faces 1 to $f$? Remove the factor $f$ from the direct solution.

*Solution.* Let `ways[t]` be the number of ways with the dice used so far. The last die shows a face from 1 to $f$, so the new `ways[t]` is the sum of the old `ways[t-1]` to `ways[t-f]`. This costs $O(nTf)$. These are $f$ *consecutive* entries, so prefix sums give each sum by one subtraction and the total cost becomes $O(nT)$. With two ordinary dice and $T=7$ the answer is 6. For $T=2$ it is 1, not 2: both dice show 1, and there is only one such outcome.

```python
def g119_dice(n, f, target):
    ways = [1] + [0] * target
    for _ in range(n):
        prefix = [0]
        for w in ways: prefix.append(prefix[-1] + w)          # prefix[t] = ways[0] + ... + ways[t-1]
        ways = [prefix[t] - prefix[max(0, t - f)] for t in range(target + 1)]
    return ways[target]

assert (g119_dice(2, 6, 7), g119_dice(2, 6, 2), g119_dice(0, 6, 0)) == (6, 1, 1)
for n, f, t in _g119it.product(range(1, 5), range(1, 5), range(0, 18)):
    assert g119_dice(n, f, t) == sum(sum(p) == t for p in _g119it.product(range(1, f + 1), repeat=n))
```

**Exercise 119.24 (coding).** Break a list of words into lines of width $W$. One space separates words on a line. A line with $e$ empty places at its end costs $e^2$, and every line counts, including the last. Minimize the total cost. Show that filling each line as much as possible is not optimal.

*Solution.* Let `best[i]` be the smallest cost for the first $i$ words. The last line contains words $j+1$ to $i$ for some $j$, if they fit. Its cost is added to `best[j]`. Use word lengths 3, 2, 2, 5 and $W=6$. The greedy lines hold $3+1+2=6$ letters and spaces, then 2, then 5, with costs $0+16+1=17$. Putting the first word alone gives 3, then $2+1+2=5$, then 5, with costs $9+1+1=11$. The square punishes one very short line more than several slightly short ones. The time is $O(nW)$, because at most $W$ words of positive length fit on a line.

```python
def g119_wrap(lengths, width):
    best = [0] + [float('inf')] * len(lengths)
    for i in range(1, len(lengths) + 1):
        used = -1                                  # no space before the first word of a line
        for j in range(i - 1, -1, -1):
            used += lengths[j] + 1
            if used > width: break
            best[i] = min(best[i], best[j] + (width - used) ** 2)
    return best[-1]

assert g119_wrap([3, 2, 2, 5], 6) == 11
for _ in range(200):
    words, width = [_g119rng.randint(1, 5) for _ in range(_g119rng.randint(1, 7))], _g119rng.randint(5, 9)
    costs = []
    for cuts in _g119it.product((0, 1), repeat=len(words) - 1):
        lines = [[words[0]]]
        for w, cut in zip(words[1:], cuts):
            if cut: lines.append([w])
            else: lines[-1].append(w)
        empty = [width - sum(line) - len(line) + 1 for line in lines]
        if min(empty) >= 0: costs.append(sum(e * e for e in empty))
    assert g119_wrap(words, width) == min(costs)
```

**Exercise 119.25 (coding).** What is the smallest number of letters that must be inserted, anywhere, to make a string a palindrome?

*Solution.* Let $L$ be the length of a longest palindromic subsequence. The letters of that subsequence are already matched in pairs, possibly with one in the middle. Each of the other $n-L$ letters needs one partner, so $n-L$ insertions are enough. Fewer are impossible. In the final palindrome, delete the inserted letters and also the mirror position of each one. With $q$ insertions, at most $q$ original letters are deleted, and what remains is a palindromic subsequence of the original string. So $L\ge n-q$, that is, $q\ge n-L$. For `abca` the answer is $4-3=1$: `abcba`.

```python
def g119_insertions(s):
    n, row = len(s), [0] * len(s)                 # row[j]: interval from i to j
    for i in range(n - 1, -1, -1):
        diagonal = 0
        for j in range(i + 1, n):
            old = row[j]
            row[j] = diagonal if s[i] == s[j] else 1 + min(row[j], row[j - 1])
            diagonal = old
    return row[-1] if n else 0

assert g119_insertions("abca") == 1
for _ in range(300):
    s = "".join(_g119rng.choice("abc") for _ in range(_g119rng.randint(0, 7)))
    longest = max(len(t) for t in g119_subsequences(s) if t == t[::-1])
    assert g119_insertions(s) == len(s) - longest
```

**Exercise 119.26 (coding).** Unlimited stock transactions are allowed, but each sale costs a fee. Only one share may be held. Find the largest profit, and explain why "sell whenever tomorrow is lower" fails.

*Solution.* Subtract the fee when selling. For prices 1, 3, 2, 8, 4, 9 and fee 2, buy at 1, sell at 8, buy at 4 and sell at 9: $(7-2)+(5-2)=8$. The simple rule sells at 3 for a gain of $3-1-2=0$ and buys again at 2, so it pays two fees for the rise from 1 to 8 and earns 4 instead of 5 on it. Holding through a small fall can be better than paying another fee. The state machine compares both possibilities on every day.

```python
def g119_fee(prices, fee):
    hold, free = float('-inf'), 0
    for p in prices:
        hold, free = max(hold, free - p), max(free, hold + p - fee)
    return free

def g119_fee_brute(prices, fee, i=0, held=False):
    if i == len(prices): return 0
    trade = prices[i] - fee if held else -prices[i]
    stay = g119_fee_brute(prices, fee, i + 1, held)
    # ending with a share is allowed but can never help, since the purchase was paid for
    return max(stay, trade + g119_fee_brute(prices, fee, i + 1, not held))

assert g119_fee([1, 3, 2, 8, 4, 9], 2) == 8
for _ in range(300):
    prices = [_g119rng.randint(0, 9) for _ in range(_g119rng.randint(0, 8))]
    assert g119_fee(prices, 2) == g119_fee_brute(prices, 2)
```

**Exercise 119.27 (coding, machine learning).** Two sensor signals show the same movement at different speeds. *Dynamic time warping* matches every point of one signal with at least one point of the other. The matches keep the time order, and the first and last points are matched with each other. The cost is the sum of the absolute differences of the matched values. Compute the smallest cost, and state how this differs from edit distance.

*Solution.* Let `d[i][j]` be the smallest cost for the first $i$ and first $j$ points when point $i$ is matched with point $j$. The previous match was $(i-1,j)$, $(i,j-1)$ or $(i-1,j-1)$, so the cost is $\vert x_i-y_j\vert$ plus the smallest of the three. The border entries are infinite, except that both empty prefixes cost 0. The signals 1, 2, 3 and 1, 2, 2, 3 have cost 0, because the single 2 is matched twice. In edit distance an extra item costs a fixed amount. Here it can be matched again with its neighbour, and pays only the difference. The result is not a metric: it is 0 for two different signals. The time is $O(mn)$, and a band around the diagonal is often used to forbid extreme warping and to save time.

```python
def g119_dtw(x, y):
    row = [0] + [float('inf')] * len(y)
    for a in x:
        new = [float('inf')]
        for j, b in enumerate(y, 1):
            new.append(abs(a - b) + min(row[j], new[j - 1], row[j - 1]))
        row = new
    return row[-1]

def g119_warp(x, y, i=0, j=0):
    here = abs(x[i] - y[j])
    if (i, j) == (len(x) - 1, len(y) - 1): return here
    return here + min(g119_warp(x, y, i + s, j + t) for s, t in ((1, 0), (0, 1), (1, 1))
                      if i + s < len(x) and j + t < len(y))

assert g119_dtw([1, 2, 3], [1, 2, 2, 3]) == 0
for _ in range(200):
    x, y = ([_g119rng.randint(0, 5) for _ in range(_g119rng.randint(1, 5))] for _ in range(2))
    assert g119_dtw(x, y) == g119_warp(x, y)
```

**Exercise 119.28 (coding, machine learning).** A unigram tokenizer gives each piece of its vocabulary a probability. The score of a segmentation is the product of the probabilities of its pieces. Find the segmentation with the largest score. How would you change the code to obtain the total probability of all segmentations?

*Solution.* This is word break with the best score in place of true or false. Let `best[i]` be the largest log probability of a segmentation of the first $i$ letters. Its last piece is `s[j:i]`, so add the log probability of that piece to `best[j]`. Logarithms turn the product into a sum and avoid numbers that are too small to represent. For `hug` with probabilities `h` 0.2, `u` 0.1, `g` 0.1, `hu` 0.15 and `ug` 0.2, the scores are $0.2\cdot0.1\cdot0.1=0.002$, $0.15\cdot0.1=0.015$ and $0.2\cdot0.2=0.04$. The best is `h`, `ug`.

For the total, replace the maximum of the products by their sum: $0.002+0.015+0.04=0.057$. The states and edges stay the same, and only the semiring changes. In log space the sum becomes a log-sum-exp.

```python
import math as _g119m

def g119_tokenize(s, probability):
    longest = max(map(len, probability))
    best, total, back = [0.0], [1.0], [0]
    for i in range(1, len(s) + 1):
        options = [(best[j] + _g119m.log(probability[s[j:i]]), j)
                   for j in range(max(0, i - longest), i) if s[j:i] in probability]
        score, j = max(options, default=(float('-inf'), 0))
        best.append(score); back.append(j)
        total.append(sum(total[j] * probability[s[j:i]] for _, j in options))
    if best[-1] == float('-inf'): return None, 0.0
    pieces, i = [], len(s)
    while i: pieces.append(s[back[i]:i]); i = back[i]
    return pieces[::-1], total[-1]

pieces, total = g119_tokenize("hug", {"h": .2, "u": .1, "g": .1, "hu": .15, "ug": .2})
assert pieces == ["h", "ug"] and abs(total - 0.057) < 1e-12
assert g119_tokenize("hx", {"h": .5}) == (None, 0.0)
```

**Exercise 119.29 (reasoning).** An interviewer asks for the edit distance of two strings of $10^4$ and $10^5$ letters. You propose the usual table. The questions that follow are: how much memory, how long, can several cores help, and what changes if the edits themselves are needed?

*Solution.* The table has $10^9$ cells. With four bytes each it would need 4 GB. For the distance alone, two rows along the *shorter* string are enough, about $2\cdot10^4$ numbers. The time stays at $10^9$ cell updates. The actual time depends on the machine, so measure it, but a plain Python loop is not suitable and compiled code is.

A cell needs its neighbours above, on the left and on the diagonal. So cells of one row cannot be computed independently, because each needs the cell on its left. Cells on one *anti-diagonal*, where $i+j$ is constant, do not depend on each other and can be computed in parallel. In practice, whole blocks are processed in this order, so that cores exchange data less often.

If the edits are needed, two rows are not enough to walk back. Hirschberg's method recovers them in linear memory with about twice the work. An alternative is to store two bits per cell for the direction, here 250 MB. If the two strings are known to be similar, with distance at most $k$, compute only a band around the diagonal. Here the lengths already differ by 90,000, so the distance is at least 90,000 and a narrow band is impossible. A good answer notices this, because it rules out the standard shortcut.

The next block recomputes the small examples of this chapter, so that a wrong digit in the text would stop it.

```python
def g119_check_examples():
    inf = float('inf')
    calls = [1, 1]
    for n in range(2, 31): calls.append(1 + calls[-1] + calls[-2])
    assert calls[:6] == [1, 1, 3, 5, 9, 15] and calls[30] == 2692537
    def robber(a):
        dp = [0, a[0]]
        for x in a[1:]: dp.append(max(dp[-1], dp[-2] + x))
        return dp
    assert robber([2, 7, 9, 3, 1]) == [0, 2, 7, 11, 11, 12]
    assert robber([2, 7, 9, 3])[-1] == 11 and robber([7, 9, 3, 1])[-1] == 10
    def decode(s):
        dp = [1]
        for i in range(1, len(s) + 1):
            dp.append((dp[i - 1] if s[i - 1] != '0' else 0)
                      + (dp[i - 2] if i > 1 and 10 <= int(s[i - 2:i]) <= 26 else 0))
        return dp
    assert decode("226") == [1, 1, 2, 3] and decode("100") == [1, 1, 1, 0]
    def fewest(coins, A):
        dp = [0]
        for a in range(1, A + 1): dp.append(1 + min((dp[a - c] for c in coins if c <= a), default=inf))
        return dp
    assert fewest([1, 3, 4], 6) == [0, 1, 2, 1, 1, 2, 2]
    assert fewest([2, 5], 7) == [0, inf, 1, inf, 2, 1, 3, 2]
    assert g119_ways([2, 5], 7)[-1][-1] == 1
    assert g119_ways([1, 2], 3) == [[1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 2, 2]]
    rows = [[0] * 6]
    for w, v in ((2, 3), (3, 4), (4, 5)):
        rows.append([max(rows[-1][c], rows[-1][c - w] + v if c >= w else 0) for c in range(6)])
    assert rows[1:] == [[0, 0, 3, 3, 3, 3], [0, 0, 3, 4, 4, 7], [0, 0, 3, 4, 5, 7]]
    bits = 1 | 1 << 2
    assert (bits, bits | bits << 3) == (0b101, 0b101101)
    assert {sum(c) for k in range(5) for c in _g119it.combinations((1, 2, 4, 6), k)} == set(range(14))
    a, dp, tails, log = [10, 9, 2, 5, 3, 7, 101, 18], [], [], []
    for i, x in enumerate(a):
        dp.append(1 + max((dp[j] for j in range(i) if a[j] < x), default=0))
        k = _g119bl(tails, x); tails[k:k + 1] = [x]; log.append(list(tails))
    assert dp == [1, 1, 1, 2, 2, 3, 4, 4]
    assert log == [[10], [9], [2], [2, 5], [2, 3], [2, 3, 7], [2, 3, 7, 101], [2, 3, 7, 18]]
    def lcs(a, b):
        t = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
        for i, x in enumerate(a, 1):
            for j, y in enumerate(b, 1):
                t[i][j] = t[i - 1][j - 1] + 1 if x == y else max(t[i - 1][j], t[i][j - 1])
        return t
    assert lcs("abcde", "ace") == [[0] * 4, [0, 1, 1, 1], [0, 1, 1, 1], [0, 1, 2, 2], [0, 1, 2, 2], [0, 1, 2, 3]]
    assert lcs("ABCB", "BDCB")[1:] == [[0] * 5, [0, 1, 1, 1, 1], [0, 1, 1, 2, 2], [0, 1, 1, 2, 3]]
    t = [[i + j if not i * j else 0 for j in range(4)] for i in range(6)]
    for i, x in enumerate("horse", 1):
        for j, y in enumerate("ros", 1):
            t[i][j] = min(t[i - 1][j] + 1, t[i][j - 1] + 1, t[i - 1][j - 1] + (x != y))
    assert t == [[0, 1, 2, 3], [1, 1, 2, 3], [2, 2, 1, 2], [3, 2, 2, 2], [4, 3, 3, 2], [5, 4, 4, 3]]
    count, log = [1, 0, 0], []
    for x in "abb":
        for j in (2, 1): count[j] += count[j - 1] * (x == "ab"[j - 1])
        log.append(list(count))
    assert log == [[1, 1, 0], [1, 1, 1], [1, 1, 2]]
    G, best = [[1, 3, 1], [1, 5, 1], [4, 2, 1]], {}
    for i in range(3):
        for j in range(3):
            best[i, j] = G[i][j] + (0 if i == j == 0 else min(best.get((i - 1, j), inf), best.get((i, j - 1), inf)))
    assert list(best.values()) == [1, 4, 5, 2, 7, 6, 6, 8, 7]
    M, side = [[1, 0, 1], [1, 1, 1], [1, 1, 1]], {}
    for i in range(3):
        for j in range(3):
            side[i, j] = M[i][j] and 1 + min(side.get(c, 0) for c in ((i - 1, j), (i, j - 1), (i - 1, j - 1)))
    assert list(side.values()) == [1, 0, 1, 1, 1, 1, 1, 2, 2]
    D, need = [[-2, -3, 3], [-5, -10, 1], [10, 30, -5]], {}
    for i in (2, 1, 0):
        for j in (2, 1, 0):
            q = 1 if i == j == 2 else min(need.get((i + 1, j), inf), need.get((i, j + 1), inf))
            need[i, j] = max(1, q - D[i][j])
    assert (need[2, 2], need[1, 2], need[0, 2], need[0, 0]) == (6, 5, 2, 7)
    def burst(a):
        a, d = [1] + a + [1], {}
        for gap in range(1, len(a)):
            for i in range(len(a) - gap):
                d[i, i + gap] = max((d[i, k] + d[k, i + gap] + a[i] * a[k] * a[i + gap]
                                     for k in range(i + 1, i + gap)), default=0)
        return d
    d = burst([3, 1, 5])
    assert (d[0, 2], d[1, 3], d[2, 4], d[0, 3], d[1, 4], d[0, 4]) == (3, 15, 5, 30, 30, 35)
    assert burst([3, 1, 5, 8])[0, 5] == 167
    hold, free, log = -inf, 0, []
    for p in (7, 1, 5, 3, 6, 4):
        hold, free = max(hold, free - p), max(free, hold + p); log.append((hold, free))
    assert log == [(-7, 0), (-1, 0), (-1, 4), (1, 4), (1, 7), (3, 7)]
    hold, sold, rest, log = -inf, -inf, 0, []
    for p in (1, 2, 3, 0, 2):
        hold, sold, rest = max(hold, rest - p), hold + p, max(rest, sold); log.append((hold, sold, rest))
    assert log == [(-1, -inf, 0), (-1, 1, 0), (-1, 2, 1), (1, -1, 2), (1, 3, 2)]
    ends, best = [e for _, e, _ in six_jobs], [0]
    for i, (s, e, p) in enumerate(six_jobs): best.append(max(best[i], best[sum(x <= s for x in ends[:i])] + p))
    assert best == [0, 5, 6, 10, 14, 17, 17]
    R = [[0] * 4]
    for _ in range(14): R.append([0] + [R[-1][k - 1] + R[-1][k] + 1 for k in (1, 2, 3)])
    assert [r[1:] for r in R[1:5]] == [[1, 1, 1], [2, 3, 3], [3, 6, 7], [4, 10, 14]]
    assert (R[13][2], R[14][2], R[13][1] + 1) == (91, 105, 14)
    split = [(lcs("ab", "acb"[:k])[-1][-1], lcs("cb", "acb"[k:])[-1][-1]) for k in range(4)]
    assert split == [(0, 2), (1, 2), (1, 1), (2, 0)] and lcs("abcb", "acb")[-1][-1] == 3
    assert [int(v // 20) for v in (60, 100, 120)] == [3, 5, 6]
    assert (len(bin(1000)) - 2, len(bin(10 ** 6)) - 2) == (10, 20)
    from itertools import permutations as _pm, combinations as _cb
    mono = lambda p: any(a < b < c or a > b > c for a, b, c in _cb(p, 3))
    assert all(mono(p) for p in _pm(range(5))) and not mono((2, 1, 4, 3))
    def pal(s):
        n = len(s); d = [[0] * (n + 1) for _ in range(n + 1)]
        for i in range(n - 1, -1, -1):
            d[i][i] = 1
            for j in range(i + 1, n): d[i][j] = d[i + 1][j - 1] + 2 if s[i] == s[j] else max(d[i + 1][j], d[i][j - 1])
        return d[0][n - 1]
    assert pal('abca') == 3 and pal('bb') == 2
    noones = [sum('11' not in format(v, '0%db' % n) for v in range(2 ** n)) for n in range(1, 7)]
    assert noones == [2, 3, 5, 8, 13, 21]
    def regex(t, p):
        d = [[False] * (len(p) + 1) for _ in range(len(t) + 1)]; d[0][0] = True
        for i in range(len(t) + 1):
            for j in range(1, len(p) + 1):
                if p[j - 1] == '*':
                    d[i][j] = d[i][j - 2] or (i > 0 and p[j - 2] in (t[i - 1], '.') and d[i - 1][j])
                else: d[i][j] = i > 0 and p[j - 1] in (t[i - 1], '.') and d[i - 1][j - 1]
        return d[-1][-1]
    import re, itertools
    for p in ('c*a*b', 'a.*b', '.*', 'a*a', 'ab*c*'):
        for n in range(5):
            for t in itertools.product('abc', repeat=n):
                assert regex(''.join(t), p) == bool(re.fullmatch(p, ''.join(t)))
    return 'small examples confirmed'

def g119_ways(coins, A):
    rows = [[1] + [0] * A]
    for c in coins:
        row = list(rows[-1])
        for a in range(c, A + 1): row[a] += row[a - c]
        rows.append(row)
    return rows

print(g119_check_examples())
```

## Fundamentals and follow-up

### Dynamic programming state

**Fundamentals.** Starting on stair zero, you can climb one or two steps per move. How many sequences of moves reach stair three?

**Follow-up.** Derive a recurrence for the number $W(n)$ of ways to reach stair $n$ for $n\ge0$, with explicit bases.

### Worked solutions

**Fundamentals.** The sequences are $1+1+1$, $1+2$ and $2+1$, giving three ways.

**Follow-up.** There is one empty sequence to reach zero, so $W(0)=1$. Only one move reaches one, so $W(1)=1$. For $n\ge2$, partition sequences by final move size. Removing that last move gives a bijection to sequences for stair $n-1$ or $n-2$, hence $W(n)=W(n-1)+W(n-2)$.

## Further reading

Richard Bellman, *Dynamic Programming* (1957). Thomas Cormen et al., *Introduction to Algorithms* (4th edition, 2022), chapter 14. Jeff Erickson, *Algorithms* (2019), chapter 3 ("Dynamic programming"), which develops DP from recursion exactly as this chapter does. Michael Fredman, "On computing the length of longest increasing subsequences" (Discrete Mathematics, 1975), and David Aldous and Persi Diaconis, "Longest increasing subsequences: from patience sorting to the Baik–Deift–Johansson theorem" (Bulletin of the AMS, 1999). Daniel Hirschberg, "A linear space algorithm for computing maximal common subsequences" (Communications of the ACM, 1975). Esko Ukkonen, "Algorithms for approximate string matching" (Information and Control, 1985).

**Primary course material (Appendix G).** [G01: Algorithms](source:G01); [G02: MIT 6.006 Introduction to Algorithms, Spring 2020: lecture and recitation notes](source:G02); [G04: Competitive Programmer's Handbook](source:G04).
