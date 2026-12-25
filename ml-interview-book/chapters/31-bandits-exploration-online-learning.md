# Bandits, exploration, and online learning

Suppose two versions of a headline are available. Each time a reader arrives, you choose one version and observe whether that reader clicks. You see the result only for the headline you showed. If you send most readers to the current favourite, you get more clicks now, but you may learn too little about the other choice. This is a **bandit problem**. The name comes from the slot machine, the "one-armed bandit": a player stands in front of several machines, does not know which one pays best, and must find out with his own money. Therefore each choice is called an **arm**, and choosing it is called pulling the arm.

The difficulty is that every choice does two jobs at once. It earns something now, and it brings information for later. Using what we believe to be best is called **exploitation**. Trying something else in order to learn is called **exploration**. This chapter is about the right balance, about how much the learning must cost at least, and about what one can and cannot conclude from the data that such a system leaves behind.

**What you should know.** You need averages, probabilities and derivatives, and for one section matrices. Compared with the decision processes of Chapter 27, everything here is simpler in one respect: a choice brings a reward and changes nothing else. Showing a headline to one reader does not change how the next reader responds. So there is only one state, no discount is needed, and the whole difficulty is the unknown. Where this assumption fails, we say so. The last sections return to problems with many states.

## The stochastic multi-armed bandit

### Three offers and ten visitors

Our delivery robot has a small web shop, and the shop can greet each visitor with one of three offers, A, B or C. A visitor either buys, which earns 1 euro, or does not. The true purchase rates are 0.5 for A, 0.7 for B and 0.3 for C. The shop does not know them.

To be able to calculate on paper, we write down in advance how the visitors will answer. Entry number $k$ in a row is the answer of the $k$-th visitor *who sees this offer*. The shop reveals the entries of a row one after the other, by showing the offer.

| offer | rate | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.5 | 1 | 0 | 1 | 0 | 1 | 1 | 0 | 0 | 1 | 0 |
| B | 0.7 | 0 | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 0 | 1 |
| C | 0.3 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 0 |

Somebody who knows the rates shows B to all ten visitors and sells 7 times. What does a careful beginner do? He shows each offer once. A sells, B and C do not. The observed averages are now 1, 0 and 0, so he continues with A. The next answers of A are 0, 1, 0, 1, 1, 0, 0. The average of A falls to 0.5, but it never falls to 0, and 0 is what he believes about B. So he shows A to all remaining visitors and sells 4 times. He has made no mistake in his calculations. He was unlucky once, with the first visitor of B, and his own rule prevents him from ever finding out.

This is the central effect of the chapter. *A wrong belief about an arm that we use is corrected by the next data. A wrong belief about an arm that we avoid stays wrong.*

### Setting and regret

There are $K$ arms. In round $t=1,2,\ldots,T$ we choose an arm $a_t$ and receive a reward $r_t$. If we choose arm $a$, the reward is drawn, independently of everything before, from a fixed distribution with the mean $\mu_a$. The means are unknown. The word **stochastic** in the title refers to this assumption of fixed random distributions. A rule that chooses $a_t$ from the past choices and rewards is called a policy or simply an algorithm. The number of rounds $T$ is called the **horizon**.

How do we measure success? The sum of the rewards alone says little, because a problem with better offers gives more to everybody. We compare with somebody who knows the best arm. Let $\mu^\ast=\max_a\mu_a$ be the best mean, and let the **gap** $\Delta_a=\mu^\ast-\mu_a$ be what we lose on average with one pull of arm $a$. In the shop the gaps are 0.2 for A, 0 for B and 0.4 for C. The **regret** is the expected loss compared with the best arm:

```math
\mathcal R_T=T\mu^\ast-\mathbb E\Big[\sum_{t=1}^T\mu_{a_t}\Big]=\sum_a\Delta_a\thinspace \mathbb E[N_a(T)].
```

Here $N_a(T)$ is the number of pulls of arm $a$ in the first $T$ rounds. Why are the two expressions equal? A round with arm $a$ costs $\mu^\ast-\mu_a=\Delta_a$, so sort the rounds by arm and count. The second form is called the **regret decomposition**, and it is used in almost every proof below. It says that we only have to find out *how often each bad arm is pulled*.

The regret uses the means $\mu_{a_t}$ and not the random rewards. Therefore one often says **pseudo-regret**. The careful beginner showed A eight times and C once. His pseudo-regret is $8\cdot0.2+1\cdot0.4=2.0$ euros. Counted with the answers in the table he lost $7-4=3$ euros. The difference is luck, which no algorithm can influence.

If the regret grows like a constant times $T$, we say that it is **linear**: the learner never stops making the same mistake. We want it to grow more slowly, so that the regret per round, $\mathcal R_T/T$, goes to zero.

### Naive strategies

**Always take the best average (greedy).** We saw how it fails. How often does it fail? Suppose there are two arms with the rates $p$ and $q$, each is tried once, and the good arm answers 0 while the bad one answers 1. This happens with probability $(1-p)q$. The average of the bad arm is then positive forever, the average of the good one is 0 forever, and from here on we lose $\Delta$ in every round. For $p=0.7$ and $q=0.5$ the probability is $0.3\cdot0.5=0.15$. So the regret is at least about $0.15\cdot0.2\cdot T$. It is linear.

**Explore, then commit.** Pull each arm $m$ times, then take the one with the best average until the end. This is what a company does when it runs a test and then launches the winner. Let us calculate it for two arms with the gap $\Delta$. The first phase costs $m\Delta$, because the bad arm is pulled $m$ times. The second phase costs up to $T\Delta$ if we commit to the wrong arm. How probable is that?

We need a bound on how far an average can be from its mean. We derive it below, under the name of Hoeffding. Here is the result. We call a random number $X$ with the mean $\mu$ **$\sigma$-sub-Gaussian** if its random fluctuations are not larger than those of a normal distribution with the standard deviation $\sigma$, in the precise sense that $`\mathbb E[e^{\lambda(X-\mu)}]\le e^{\lambda^2\sigma^2/2}`$ for every number $\lambda$. For such numbers, the average of $m$ independent draws exceeds its mean by $b$ or more with a probability of at most $\exp(-mb^2/(2\sigma^2))$. A reward between 0 and 1 is 1/2-sub-Gaussian.

Take $\sigma=1$. The difference of the two averages has the mean $\Delta$. Its "variance" $\sigma^2$ in the sense above is $\frac1m+\frac1m=\frac2m$. We commit to the wrong arm if the difference is $\Delta$ below its mean. So the probability is at most $\exp(-\Delta^2/(2\cdot\frac2m))=\exp(-m\Delta^2/4)$, and

```math
\mathcal R_T\le m\Delta+T\Delta\exp(-m\Delta^2/4).
```

The first term grows with $m$, the second falls. Set the derivative with respect to $m$ to zero: $\Delta=T\Delta\cdot\frac{\Delta^2}4\exp(-m\Delta^2/4)$. Solving for $m$ gives $m=\frac4{\Delta^2}\log\frac{T\Delta^2}4$. (Here and everywhere $\log$ is the natural logarithm.) At this $m$ the second term is $\frac4\Delta$, so the regret is at most $\frac4\Delta\big(1+\log\frac{T\Delta^2}4\big)$. It grows only like the logarithm of $T$.

The catch is visible in the formula: the best $m$ contains $\Delta$, which is exactly what we do not know. If we fix $m$ without knowing $\Delta$, nature may choose the most unpleasant gap. The second term $T\Delta e^{-m\Delta^2/4}$ is largest at $\Delta=\sqrt{2/m}$. (Its derivative contains the factor $1-m\Delta^2/2$.) There it is about $0.86\thinspace T/\sqrt m$. Balancing the cost of exploring, at most $m$, with $T/\sqrt m$ gives $m\approx T^{2/3}$, and a worst-case regret of the order $T^{2/3}$. We will see that rules that decide *during* the experiment when an arm has been seen often enough reach $\sqrt T$ up to small factors. For a million visitors that is the difference between 10,000 and 1,000.

**$`\epsilon`$-greedy.** In each round, choose a random arm with the small probability $\epsilon$, and the arm with the best average otherwise. No arm is forgotten forever, so the greedy failure is repaired. But a constant $\epsilon$ never stops. Each bad arm is pulled at least about $\epsilon T/K$ times, so the regret is at least $\frac{\epsilon T}K\sum_a\Delta_a$, which is linear again. With $\epsilon=0.1$ the shop loses $0.1\cdot\frac{0.2+0.4}3=0.02$ euros per visitor until the end of time.

So let $\epsilon$ fall. How fast? Try $\epsilon_t=cK/t$ (and 1 as long as this is above 1). Each arm then receives about $\sum_{s\le t}\frac cs\approx c\log t$ random trials until round $t$. These cost about $c\log T\sum_a\Delta_a$ in total, which is logarithmic. And how often is the average misleading? With $c\log t$ observations, the bound above gives an error probability of the form $e^{-\text{const}\cdot c\Delta^2\log t}=t^{-\text{const}\cdot c\Delta^2}$. If $c\Delta^2$ is large enough, the sum of these numbers over all rounds is finite, and the errors cost only a constant. If $c$ is too small, the sum grows like a power of $T$. This is the content of a theorem of Auer, Cesa-Bianchi and Fischer (2002). They use the schedule $\epsilon_t=\min(1,cK/(d^2t))$ with $0< d\le\min_{a:\Delta_a>0}\Delta_a$ for rewards in [0, 1] and a sufficiently large $c$. So the smallest gap must be known again, at least roughly. A second weakness remains for every schedule. The exploration is *undirected*: a clearly bad arm is tried as often as a promising one.

### Hoeffding's inequality in the form we need

Before we can direct the exploration we must say how uncertain an average is. Let $X_1,\ldots,X_n$ be independent numbers between 0 and 1 with the same mean $\mu$, and $\hat\mu_n$ their average. We want to bound the probability that $\hat\mu_n$ is at least $b$ above $\mu$.

*Step 1: from a probability to an average.* For a positive random number $Y$ and a level $y>0$, $P(Y\ge y)\le\mathbb E[Y]/y$. This is Markov's inequality: if $Y$ were above $y$ more often, its average would be larger. We apply it to $Y=e^{\lambda\sum_i(X_i-\mu)}$ with a free number $\lambda>0$. The event $\hat\mu_n-\mu\ge b$ is the same as $Y\ge e^{\lambda nb}$. Since the draws are independent, the mean of the product is the product of the means:

```math
P(\hat\mu_n-\mu\ge b)\le e^{-\lambda nb}\Big(\mathbb E\big[e^{\lambda(X_1-\mu)}\big]\Big)^n .
```

*Step 2: Hoeffding's lemma.* We claim $\mathbb E[e^{\lambda(X-\mu)}]\le e^{\lambda^2/8}$ for a number $X$ in [0, 1]. Let $\psi(\lambda)$ be the logarithm of the left side. Then $\psi(0)=0$. The first derivative is the mean of $X-\mu$ when each value $x$ is weighted with $e^{\lambda x}$, normalized to a probability. At $\lambda=0$ this is the ordinary mean, so $\psi'(0)=0$. The second derivative is the *variance* of $X$ under the same weights. A number in [0, 1] is never farther than 1/2 from 1/2, so its variance is at most 1/4. A function that starts at 0 with the slope 0 and whose second derivative is at most 1/4 stays below $\frac14\cdot\frac{\lambda^2}2=\frac{\lambda^2}8$. This is the claim, and it also shows why a reward in [0, 1] is 1/2-sub-Gaussian.

*Step 3: choose the best factor.* The bound is $\exp(-\lambda nb+n\lambda^2/8)$. The exponent is smallest at $\lambda=4b$, with the value $-2nb^2$. The other side works in the same way with $-X$. So

```math
P\big(\hat\mu_n-\mu\ge b\big)\le e^{-2nb^2},
\qquad
P\big(\mu-\hat\mu_n\ge b\big)\le e^{-2nb^2}.
```

Read it backwards as well. If we accept an error probability $\delta$, the distance is $b=\sqrt{\log(1/\delta)/(2n)}$. *By hand:* after 50 visitors, with $\delta=0.05$, it is $\sqrt{3.0/100}\approx0.17$. Four times as many visitors halve it.

```python
# Hoeffding's inequality against the exact binomial tail (rate 0.5, n = 20).
from math import ceil, comb, exp
import numpy as np

def tail(n, p, b):
    """Exact chance that the mean of n answers lies at least b above p."""
    first = ceil(n * (p + b) - 1e-9)
    return sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(first, n + 1))

for p in (0.5, 0.05):
    for b in (0.1, 0.2, 0.3):
        print("rate %.2f, n = 20, b = %.1f: exact %.5f, bound %.5f"
              % (p, b, tail(20, p, b), exp(-2 * 20 * b * b)))

# The error of using a fixed-n bound at a moment chosen by looking at the data:
# stop at the first n <= 1000 at which the mean of fair coins leaves the interval.
rng = np.random.default_rng(1)
coins = rng.integers(0, 2, (4000, 1000))
n = np.arange(1, 1001)
gap = abs(coins.cumsum(1) / n - 0.5)
fixed = np.sqrt(np.log(2 / 0.05) / (2 * n))
union = np.sqrt(np.log(2 * 1000 / 0.05) / (2 * n))
print("outside at n = 1000 only:   fixed %.3f" % (gap[:, -1] > fixed[-1]).mean())
print("outside at some n <= 1000:  fixed %.3f, union bound %.4f"
      % ((gap > fixed).any(1).mean(), (gap > union).any(1).mean()))
```

| rate, distance $b$, 20 visitors | exact probability | bound |
|---|---:|---:|
| 0.5, 0.2 above | 0.0577 | 0.2019 |
| 0.5, 0.3 above | 0.0059 | 0.0273 |
| 0.05, 0.2 above | 0.0026 | 0.2019 |

The bound is safe but not tight. It is especially loose for a rate near 0, since it uses the variance 1/4 for everybody, while a rate of 0.05 has the variance 0.0475. We will come back to this with KL-UCB.

The last two printed lines concern a different danger. Suppose we watch the average of 1,000 coin throws and ask at *every* moment whether it lies in the interval that is right for a fixed $n$. At the end it lies outside in 0.8 percent of the runs. At *some* moment it lies outside in 11.4 percent of the runs, although the interval promised 5. A bandit algorithm looks at its averages at every moment. So it needs a wider interval, and the next proof shows how much wider.

### Upper confidence bounds

An average of 0.7 from ten observations does not carry the same evidence as an average of 0.7 from ten thousand. The idea of an **upper confidence bound** (UCB) is to judge each arm not by its average but by the largest mean that is still plausible, and to choose the arm for which this number is largest. The principle is called **optimism in the face of uncertainty**. Why is optimism reasonable? If we are optimistic about an arm and right, we earn well. If we are wrong, we learn that quickly, because we pull the arm, and its bound falls. Pessimism has no such repair, as the first example showed.

UCB1 (Auer, Cesa-Bianchi and Fischer, 2002) tries each of the $K$ arms once and then chooses the arm with the largest index

```math
U_a(t)=\hat\mu_{a,N_a(t-1)}+\sqrt{\frac{2\log t}{N_a(t-1)}}.
```

Here $N_a(t-1)$ counts the pulls through round $t-1$, and $\hat\mu_{a,n}$ is the average of the first $n$ rewards from arm $a$. The bonus is Hoeffding's distance for the error probability $\delta=t^{-4}$, because $\log(t^4)/(2n)=2\log(t)/n$. It shrinks when we pull the arm. It grows slowly when we do not, so every arm gets another chance from time to time, but more and more rarely.

**Worked example.** At round 100 an arm pulled nine times has the average 0.50. Another arm pulled ninety times has 0.65. The first index is $0.50+\sqrt{2\log(100)/9}\approx1.51$. The second is $0.65+\sqrt{2\log(100)/90}\approx0.97$. UCB1 chooses the first arm. The index is a score for a decision, so it can exceed one even when all rewards are in [0, 1].

The next program plays our table with three rules: greedy, UCB1, and KL-UCB, which will be explained later.

```python
# Three offers, ten visitors, on paper. Entry k of a list is the answer of the
# k-th visitor who sees this offer: 1 = buys, 0 = does not.
from math import log, sqrt
ANSWERS = {"A": [1, 0, 1, 0, 1, 1, 0, 0, 1, 0],
           "B": [0, 1, 1, 1, 0, 1, 1, 1, 0, 1],
           "C": [0, 0, 1, 0, 0, 1, 0, 0, 1, 0]}
RATE = {"A": 0.5, "B": 0.7, "C": 0.3}

def kl(p, q):
    first = p * log(p / q) if p > 0 else 0.0
    return first + ((1 - p) * log((1 - p) / (1 - q)) if p < 1 else 0.0)

def kl_index(mean, n, t):
    low, high = mean, 1 - 1e-9
    for _ in range(50):
        mid = (low + high) / 2
        low, high = (mid, high) if n * kl(mean, mid) <= log(t) else (low, mid)
    return low

def play(index):
    """Show every offer once, then always the offer with the largest index."""
    n, s, shown, bought = dict.fromkeys("ABC", 0), dict.fromkeys("ABC", 0), "", 0
    for t in range(1, 11):
        if t <= 3:
            offer = "ABC"[t - 1]
        else:
            offer = max("ABC", key=lambda a: index(s[a] / n[a], n[a], t))
        answer = ANSWERS[offer][n[offer]]
        n[offer] += 1
        s[offer] += answer
        shown += offer
        bought += answer
    regret = sum(n[a] * (0.7 - RATE[a]) for a in "ABC")
    return shown, bought, regret

rules = {"greedy": lambda mean, n, t: mean,
         "UCB1": lambda mean, n, t: mean + sqrt(2 * log(t) / n),
         "KL-UCB": kl_index}
for name, index in rules.items():
    shown, bought, regret = play(index)
    print("%-7s shows %s, sells %d, pseudo-regret %.1f" % (name, shown, bought, regret))
print("always B sells", sum(ANSWERS["B"]))
```

| rule | offers shown | sold | pseudo-regret |
|---|---|---:|---:|
| greedy | ABCAAAAAAA | 4 | 2.0 |
| UCB1 | ABCABCABAB | 5 | 1.6 |
| KL-UCB | ABCAAAAAAB | 5 | 1.8 |

UCB1 looks almost as if it took turns. With so few visitors the bonus is larger than all differences. Look at round 6: C has an average of 0 from one visitor and still gets a second one, since $\sqrt{2\log6}=1.89$. This is a fair picture of UCB1. It never locks itself in, and at the beginning it pays for that.

**Why the number of inferior pulls is logarithmic.** We now prove it. Assume independent rewards in [0, 1] with a fixed distribution for each arm. As in our table, imagine that the answers of each arm are written down in advance and revealed one by one.

*Step 1: one arm, one count.* For a fixed $n$, Hoeffding's inequality with $b=\sqrt{2\log(t)/n}$ says that the average of the first $n$ answers is more than $b$ away from the mean, on a given side, with probability at most $e^{-2nb^2}=t^{-4}$.

*Step 2: the count is random.* In round $t$ the algorithm uses $n=N_a(t-1)$, and this number depends on the earlier answers. An unlucky arm is pulled less. So we may not insert it as if it had been fixed before. We do something cruder: we demand that the inequality holds for *all* counts $n=1,\ldots,t-1$ at once. The probability that at least one of several events happens is at most the sum of their probabilities (the *union bound*). So the probability of a violation is at most $(t-1)t^{-4}\le t^{-3}$. If there is no violation at any count, there is none at the random count.

*Step 3: when can a bad arm win?* Let $`a^*`$ be a best arm and $a$ an arm with the gap $\Delta_a>0$. Suppose that in round $t$ neither the best arm was underestimated nor $a$ overestimated by more than the bonus. Then the index of the best arm is at least its true mean, $`U_{a^*}(t)\ge\mu^*`$. And the index of $a$ is at most $\mu_a$ plus *twice* the bonus: once because the average may be too high, once because we add it. If $N_a(t-1)>8\log(T)/\Delta_a^2$, then twice the bonus is

```math
2\sqrt{\frac{2\log t}{N_a(t-1)}}<2\sqrt{\frac{2\log T\thinspace\Delta_a^2}{8\log T}}=\Delta_a ,
```

so $U_a(t)<\mu_a+\Delta_a=\mu^\ast$, and arm $a$ loses the comparison. In words: after about $8\log(T)/\Delta_a^2$ pulls, arm $a$ can only be chosen if one of the two rare errors happens.

*Step 4: count.* Pulls while $N_a(t-1)\le8\log(T)/\Delta_a^2$: at most $8\log(T)/\Delta_a^2+1$. Pulls afterwards: at most the expected number of rounds with an error, $\sum_{t\ge3}2t^{-3}$, which is less than 1. Together

```math
\mathbb E[N_a(T)]\le \frac{8\log T}{\Delta_a^2}+2 .
```

Each pull of $a$ costs $\Delta_a$. So arm $a$ contributes at most $\frac{8\log T}{\Delta_a}+2\Delta_a$ to the regret. Notice what happened: a *smaller* gap makes the bound *larger*. An almost equal arm costs little per pull but needs very many pulls to be told apart, and the number of pulls wins, since it grows with $1/\Delta^2$.

Is this bound useful in numbers? For A, with the gap 0.2 and 1,000 visitors, it says at most 1,384 pulls. That is more than there are visitors. With 100,000 visitors it says 2,305 pulls. The theorem describes the growth. For the actual size one must simulate.

**A bound without gaps.** If a gap is tiny, $1/\Delta$ explodes, but then the arm is also harmless. Choose a border $h>0$. All arms with a gap of at most $h$ together cost at most $Th$, because we pull one arm per round. Each arm with a larger gap costs at most $8\log T/h+2$. The total $Th+8K\log T/h+2K$ is smallest at $h=\sqrt{8K\log T/T}$ and gives $2\sqrt{8KT\log T}+2K$, that is, $O(\sqrt{KT\log T})$ regret for $2\le K\le T$. If there are as many arms as rounds or more, use the trivial bound $\mathcal R_T\le T$.

### The lower bound

Could a cleverer algorithm have a regret that does not grow at all? No. Lai and Robbins (1985) proved that logarithmic regret is unavoidable. Here is the idea before the formula.

To stop pulling C, the shop must be sure that C is not secretly the best offer. There is a world in which C sells at a rate slightly above 0.7 and everything else is the same. In this other world, neglecting C would be a serious mistake. The shop can tell the two worlds apart only by showing C. The evidence from one visitor against the wrong world is, on average, the **Kullback-Leibler divergence** (KL divergence) of the two answer distributions. For yes-or-no answers with the rates $p$ and $q$ it is

```math
\mathrm{kl}(p,q)=p\log\frac pq+(1-p)\log\frac{1-p}{1-q}.
```

It is the mean logarithm of "how much more probable is this answer in my world than in the other one". After $n$ visitors the wrong world still looks right with a probability of about $e^{-n\thinspace\mathrm{kl}}$. An error of this kind costs up to $T$, so the probability must be as small as about $1/T$. That requires $n\approx\log T/\mathrm{kl}$.

To make this a theorem, one must exclude silly algorithms such as "always show B", which is perfect in one world and terrible in the others. An algorithm is called **consistent** if on every instance its regret grows more slowly than every power $T^p$ with $p>0$. For every consistent algorithm and every suboptimal arm,

```math
\liminf_{T\to\infty}\frac{\mathbb E[N_a(T)]}{\log T}\ge\frac{1}{D_{\rm KL}(\nu_a\Vert\nu^\ast)} .
```

Here $\nu_a$ is the reward distribution of arm $a$ and $\nu^\ast$ that of the best arm. More precisely, one takes the smallest divergence between $\nu_a$ and any distribution of the model class whose mean is above $\mu^\ast$. The section "How the Lai-Robbins lower bound is actually proved" carries out the proof.

*By hand.* For A, $\mathrm{kl}(0.5,0.7)=0.0872$, so it must be shown about $11.5\log T$ times, each time at the cost 0.2. For C, $\mathrm{kl}(0.3,0.7)=0.339$, so $2.95\log T$ times at the cost 0.4. Together the regret must grow at least like $3.47\log T$. For nearby rates, $\mathrm{kl}\approx\Delta^2/(2\mu(1-\mu))$, so the $1/\Delta$ in the regret of UCB1 is unavoidable as well. Only the constant can be improved. KL-UCB, which builds its bounds from the KL divergence instead of Hoeffding's inequality, reaches exactly this rate for yes-or-no rewards.

If nature may choose the worst gap for a given $T$, every algorithm has a regret of the order $\sqrt{KT}$ on some instance. This is the **minimax** lower bound, written $\Omega(\sqrt{KT})$. UCB1 misses it only by the factor $\sqrt{\log T}$.

### Thompson sampling

There is a completely different way to explore, and it is older than all others (Thompson, 1933). Keep for each arm not a number but a *belief*: how plausible is each possible rate? Then, for each visitor, draw one rate at random from each belief, and show the offer whose drawn rate is the largest. An offer about which we know little has a wide belief. Its draws scatter, and sometimes one of them wins. An offer that is known to be bad has a narrow belief at a low rate and practically never wins.

**The Beta posterior.** For yes-or-no answers the calculation is easy. Let $\theta$ be the unknown rate. Before the data, let every $\theta$ in [0, 1] be equally plausible. After $S$ purchases and $F$ refusals, Bayes' rule says: new belief = old belief times probability of the data, scaled so that the total is 1. The probability of the data is $\theta^S(1-\theta)^F$, one factor for each answer. So the belief is proportional to $\theta^S(1-\theta)^F$. The distribution with a density proportional to $\theta^{a-1}(1-\theta)^{b-1}$ is called $\mathrm{Beta}(a,b)$. So the posterior is $\mathrm{Beta}(1+S,1+F)$, and the uniform start is Beta(1, 1). Its mean is $a/(a+b)$. An update means adding 1 to one of two counters. If we start with $\mathrm{Beta}(a_0,b_0)$, we get $\mathrm{Beta}(a_0+S,b_0+F)$: the prior acts like $a_0+b_0$ earlier visitors.

**Gaussian rewards.** Suppose the rewards scatter around the unknown mean with a known variance $\sigma^2$, and the belief about the mean is normal with the mean $m$ and the variance $v$. After one reward $r$, the belief is again normal. The precisions, which are the inverses of the variances, are added: $\frac1{v'}=\frac1v+\frac1{\sigma^2}$. The new mean moves towards the reward by the share $k=v/(v+\sigma^2)$, so $m'=m+k(r-m)$. *By hand:* start with $m=0$, $v=1$ and $\sigma^2=1$, and observe 1.2. Then $k=\frac12$, $m'=0.6$, $v'=\frac12$. After $n$ rewards with the average $\bar r$ this becomes $m=\frac n{n+1}\bar r$ and $v=\frac1{n+1}$.

**Probability matching.** Thompson sampling plays each arm with exactly the probability that, according to our present belief, this arm is the best. The reason is short. The true rates are, for us, one draw from the belief. The sampled rates are another draw from the same belief. So "arm $a$ has the largest sampled rate" is exactly as probable as "arm $a$ has the largest true rate". Whenever the chance of being the best is small but not zero, the arm is tried accordingly often.

Thompson sampling reaches the Lai-Robbins bound for yes-or-no rewards (Kaufmann, Korda and Munos, 2012; Agrawal and Goyal, 2012, showed the first logarithmic bound). It is easy to program, it needs no tuning constant, and it copes well with results that arrive late, because its random choices are not all the same. It extends to complicated models whenever one can draw from the posterior, if necessary approximately, for example with an ensemble of networks.

```python
# Thompson sampling: the posterior, the chance of each offer, and the propensities.
import numpy as np
from math import exp, factorial, pi, sqrt

grid = (np.arange(20000) + 0.5) / 20000

def density(a, b):
    """Beta(a, b) on the grid, for whole numbers a and b."""
    w = grid ** (a - 1) * (1 - grid) ** (b - 1)
    return w / w.sum()

def chance_best(params):
    """P(offer is the best) for independent Beta posteriors, without sampling."""
    d = [density(a, b) for a, b in params]
    below = [np.cumsum(x) - x / 2 for x in d]
    out = []
    for i in range(len(d)):
        others = np.prod([below[j] for j in range(len(d)) if j != i], axis=0)
        out.append(float((d[i] * others).sum()))
    return out

# Bayes' rule on a grid for the answers 1, 1, 0 gives Beta(3, 2).
belief = np.ones_like(grid) / len(grid)
for answer in (1, 1, 0):
    belief = belief * (grid if answer else 1 - grid)
    belief /= belief.sum()
print("largest difference to Beta(3, 2): %.1e" % abs(belief - density(3, 2)).max())
print("posterior mean %.3f" % (grid @ belief))

post = [(8, 4), (2, 2)]
rng = np.random.default_rng(0)
draws = np.stack([rng.beta(a, b, 200000) for a, b in post])
print("A 7 of 10, B 1 of 2: P(B is best) = %.4f, share of draws %.4f"
      % (chance_best(post)[1], (draws[1] > draws[0]).mean()))
print("three offers, 1 of 2, 1 of 2, 0 of 2:",
      np.round(chance_best([(2, 2), (2, 2), (1, 3)]), 3))

# Gaussian rewards: prior N(0, 1), noise variance 1, three rewards.
m, v = 0.0, 1.0
for r in (1.2, 0.4, 1.4):
    k = v / (v + 1.0)
    m, v = m + k * (r - m), (1 - k) * v
print("Gaussian posterior: mean %.3f, variance %.3f" % (m, v))
```

The program confirms the counting rule on a grid of rates and calculates the probability of being best without random numbers. For our three offers after two visitors each, with 1, 1 and 0 purchases, the chances are 0.455, 0.455 and 0.090. We will need these numbers again: they are the *propensities* that a serious system writes into its log.

### Choose from the same observation history

Arm A has seven successes in ten pulls. Arm B has one success in two pulls. What does each rule do next? A greedy rule chooses A because $7/10>1/2$. With probability $\epsilon$, an $\epsilon$-greedy rule instead samples uniformly between both arms. With $\epsilon=0.1$, its overall probability of choosing B is $0.1/2=0.05$.

For UCB1 use the average plus $\sqrt{2\log t/n_a}$, where $n_a$ counts the pulls of that arm. We take $t=12$, the number of completed pulls. (With the number of the coming round, 13, the values change in the second decimal and the decision does not.) A scores about $0.7+0.705=1.405$ and B about $0.5+1.576=2.076$, so UCB1 chooses B. These are scores for a comparison and can exceed one.

For Thompson sampling, a uniform prior gives the posteriors Beta(8, 4) and Beta(2, 2). Their means are $8/12$ and $2/4$, but Thompson sampling does not compare the means. It compares one draw from each. If this round draws 0.61 and 0.82, it chooses B. A later draw may choose A with the same observations. The program above gives the probability: B is chosen in 27.5 percent of the cases.

So the three rules treat the same history very differently: 5 percent, 100 percent and 27.5 percent for B.

### An honest comparison

Textbooks often show one problem and one figure in which the author's favourite wins. We try to be fair. There are three kinds of problems, each with 5,000 visitors. In the *easy* ones, the best of five offers has the rate 0.7, the others at most 0.5. In the *hard* ones, the best of ten offers has 0.30, all others 0.25. In the *drifting* ones, all five rates are drawn anew after every 1,000 visitors. Each rule has at most one free number $c$. We choose it on 200 problems and measure on 1,000 *other* problems of the same kind. Besides the mean regret we print the value that is exceeded by only 5 percent of the runs, because an average can hide disasters.

Three details need an explanation. "UCB" uses the bonus $\sqrt{c\log t/n}$, so UCB1 is $c=2$. The versions with "forgetting" multiply all counters by a number slightly below 1 after each visitor, so that old answers lose their weight. For them, $c$ is this number. EXP3 comes from the section on adversarial bandits, and $c$ multiplies its theoretical learning rate.

```python
# An honest comparison: many random problems at once, one setting per rule, chosen
# on other problems of the same kind.
import numpy as np

T = 5000

def make(kind, runs, rng):
    """Success rates with the shape (time blocks, runs, offers)."""
    if kind == "easy":                      # best 0.7, the others at most 0.5
        p = rng.uniform(0.2, 0.5, (1, runs, 5))
        p[0, :, 0] = 0.7
    elif kind == "hard":                    # best 0.30, nine others at 0.25
        p = np.full((1, runs, 10), 0.25)
        p[0, :, 0] = 0.30
    else:                                   # drift: new rates every 1,000 visitors
        p = rng.uniform(0.1, 0.9, (5, runs, 5))
    return rng.permuted(p, axis=2) if kind != "drift" else p

def kl(p, q):
    p, q = np.clip(p, 1e-9, 1 - 1e-9), np.clip(q, 1e-9, 1 - 1e-9)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))

def kl_ucb(mean, n, level):
    low, high = mean, np.ones_like(mean)
    for _ in range(12):
        mid = (low + high) / 2
        ok = n * kl(mean, mid) <= level
        low, high = np.where(ok, mid, low), np.where(ok, high, mid)
    return low

def simulate(rule, c, rates, seed):
    """Regret of every run. c is the only free number of a rule."""
    rng = np.random.default_rng(seed)
    blocks, runs, K = rates.shape
    row = np.arange(runs)
    n, s, regret = np.zeros((runs, K)), np.zeros((runs, K)), np.zeros(runs)
    loss = np.zeros((runs, K))              # only for EXP3
    for t in range(1, T + 1):
        p = rates[(t - 1) * blocks // T]
        mean = s / np.maximum(n, 1e-9)
        if rule == "EXP3":
            w = np.exp(-c * np.sqrt(np.log(K) / (K * T))
                       * (loss - loss.min(1, keepdims=True)))
            prob = w / w.sum(1, keepdims=True)
            a = (prob.cumsum(1) < rng.random((runs, 1))).sum(1).clip(0, K - 1)
        elif rule.startswith("Thompson"):   # posterior samples, uniform prior
            a = rng.beta(1 + s, 1 + n - s).argmax(1)
        elif t <= K:
            a = np.full(runs, t - 1)
        elif rule == "commit":              # c visitors per offer, then the best
            a = np.full(runs, (t - 1) % K) if t <= c * K else choice
            if t == int(c * K):
                choice = (s + 1e-6 * rng.random(s.shape)).argmax(1)
        elif rule in ("eps fixed", "eps falling"):
            eps = c if rule == "eps fixed" else min(1, c * K / t)
            a = np.where(rng.random(runs) < eps, rng.integers(0, K, runs),
                         (mean + 1e-6 * rng.random(mean.shape)).argmax(1))
        elif rule == "UCB":                 # c = 2 is UCB1
            a = (mean + np.sqrt(c * np.log(t) / n)).argmax(1)
        elif rule == "UCB, forgetting":     # counts shrink with the factor c
            total = n.sum(1, keepdims=True)
            a = (mean + np.sqrt(0.5 * np.log(total) / n)).argmax(1)
        elif rule == "KL-UCB":
            a = kl_ucb(mean, n, c * np.log(t)).argmax(1)
        if "forgetting" in rule:
            n *= c
            s *= c
        r = rng.random(runs) < p[row, a]
        if rule == "EXP3":
            loss[row, a] += (1 - r) / prob[row, a]
        n[row, a] += 1
        s[row, a] += r
        regret += p.max(1) - p[row, a]
    return regret

SETTINGS = {"commit": [10, 30, 100, 300],
            "eps fixed": [0.01, 0.03, 0.1, 0.2],
            "eps falling": [1, 3, 10, 30, 100],
            "UCB": [0.05, 0.1, 0.25, 0.5, 1, 2],
            "KL-UCB": [0.1, 0.25, 0.5, 1],
            "Thompson": [0],
            "UCB, forgetting": [0.99, 0.995, 0.999, 0.9997],
            "Thompson, forgetting": [0.99, 0.995, 0.999, 0.9997],
            "EXP3": [1, 2, 4, 8]}

def report(rule, c, rates, note=""):
    x = simulate(rule, c, rates, 4)
    print("  %-21s c = %-6s mean %6.1f +- %4.1f   worst 5%% above %6.1f%s"
          % (rule, c, x.mean(), x.std() / len(x) ** 0.5, np.quantile(x, 0.95), note))

for kind in ("easy", "hard", "drift"):
    tune = make(kind, 200, np.random.default_rng(1))
    test = make(kind, 1000, np.random.default_rng(2))
    print("%s: regret after %d visitors" % (kind, T))
    for rule, values in SETTINGS.items():
        best = min(values, key=lambda v: simulate(rule, v, tune, 3).mean())
        report(rule, best, test)
    for c in (0.05, 2):
        report("UCB", c, test, "  (not chosen)")
```

| rule, setting chosen for each kind | easy | hard | drifting |
|---|---:|---:|---:|
| explore, then commit | 87 | 168 | 1,129 |
| $`\epsilon`$-greedy, fixed | 92 | 128 | 802 |
| $`\epsilon`$-greedy, falling | 47 | 113 | 863 |
| UCB, bonus chosen | 23 | 103 | 364 |
| UCB1 as in the theorem, $c=2$ | 145 | 208 | 364 |
| KL-UCB, chosen | 24 | 113 | 385 |
| Thompson sampling, nothing to choose | 29 | 144 | 631 |
| UCB with forgetting | 87 | 198 | 256 |
| Thompson with forgetting | 48 | 168 | 281 |
| EXP3 | 99 | 199 | 403 |

For comparison, purely random choices lose about 1,400, 225 and 1,330 euros. What do we see?

First, UCB1 with the constant of the theorem is poor in the first two worlds. In the hard one it is hardly better than chance. The constant 2 is needed for the proof, not for the shop. A smaller bonus is much better, *but* only if somebody has told us how small. With $c=0.05$, which is too small, 5 percent of the easy runs lose more than 1,042 euros.

Second, in the hard world a tuned $\epsilon$-greedy rule beats Thompson sampling, 113 to 144. This contradicts the usual story. The reason is the short horizon. The gap is 0.05, so telling two offers apart takes thousands of visitors, and there are only 5,000 for ten offers. Whoever explores honestly has no time left to earn. The impatient rules gamble. The last column of the program shows the price: in their worst 5 percent they lose 244 to 250, more than random play, while Thompson sampling loses 221.

Third, look at "explore, then commit" in the easy world. The mean, 87, is *larger* than the value exceeded by 5 percent, 53. A few runs commit to a wrong offer and lose hundreds of euros. An average over 20 runs would probably have missed them.

Fourth, in the drifting world everything that never forgets suffers, and Thompson sampling, the elegant winner of many comparisons, loses 631 against 281 for its forgetful version. The textbook UCB1, so clumsy before, is suddenly good, because its large bonus keeps it looking around.

There is no best algorithm in this table, only better and worse assumptions. If nothing is known, Thompson sampling is a sound start: it needs no constant, and it was never the worst. The experiment has its limits. Our "chosen" settings profit from 200 similar problems, which a real shop does not have. And ten rules on three artificial worlds do not prove anything about a fourth.

### Bandits versus A/B testing

An **A/B test** (Chapter 4) gives each version to a fixed share of the visitors until a planned end and then compares. It is the first phase of "explore, then commit". Half of the visitors see the worse version, and in return the difference is measured as precisely as possible. A bandit moves visitors to the better version as soon as the evidence grows. It loses less during the experiment and learns less about the worse version. Its averages are also biased, as we will calculate below, so a naive confidence interval can be wrong.

Ask what the result is for. If the decision will stand for years, if somebody will publish the difference, if there are side effects that must be measured, or if the visitors change over the weeks, then use a test with a fixed allocation. If the choice is short-lived, such as a headline for today, if the result comes quickly, and if there are many versions, use a bandit. There are also practical reasons for the test: it is simple to explain, all standard methods apply, and a mistake in the program does not steer the traffic. A mixture is common: a bandit for most of the traffic and a small share with fixed, equal allocation for honest estimates.

A third goal lies in between. In **best-arm identification**, or pure exploration, we want to *name* the best arm with a small error probability $\delta$ and as few pulls as possible, and the rewards during the search do not count. Two well-known methods are *successive elimination*, which pulls all remaining arms equally often and drops an arm as soon as its upper bound falls below the lower bound of another one, and *LUCB*, which in each round pulls the present leader and its strongest rival. Both need of the order of $\sum_a\Delta_a^{-2}\log(1/\delta)$ pulls. The theory follows in a later section.

## Contextual bandits

### Setting

So far the shop treated all visitors alike. But a regular customer and a new one may prefer different offers. In a **contextual bandit** we first see a description $x_t$ of the situation, the **context**: features of the user, the query, the time of the day. Then we choose an action, and then we see the reward *of this action only*. The best action now depends on the context, and the comparison is made with the best *rule*, not with the best single arm.

It helps to place this between its neighbours. In supervised learning, a label tells us which answer would have been right, and thereby the value of all other answers too. Here we learn only the value of what we did. This is called **partial feedback** or **bandit feedback**. In the full reinforcement learning of Chapter 27, an action also changes the next situation. Here it does not, so there is no question of which early action deserves the credit for a late reward. Recommendation, the choice of advertisements and personalization are usually treated as contextual bandits. This is an assumption. If today's recommendation changes what the user wants next week, the bandit does not see it.

One could run a separate bandit for each context. With two kinds of customers this is right. With a thousand different descriptions, each bandit would start from zero, although similar customers behave similarly. So we need a model that carries knowledge from one context to another.

### LinUCB

**The model.** For each possible action in the present context we have a vector of $d$ known features, $\phi(x,a)$. We assume that the mean reward is linear in them: $\mathbb E[r\mid x,a]=\theta^\top\phi(x,a)$ with one unknown vector $\theta$. (In the *disjoint* version, each arm has its own vector $\theta_a$ and the features describe only the context.) To save space we write $\phi_s$ for the features of the action chosen in round $s$.

**The estimate.** We choose the vector that explains the past rewards best, with a small penalty for large entries. This is ridge regression: minimize $\sum_s(r_s-\theta^\top\phi_s)^2+\lambda\Vert\theta\Vert^2$ with a number $\lambda>0$. Setting the derivative to zero gives $\big(\lambda I+\sum_s\phi_s\phi_s^\top\big)\theta=\sum_sr_s\phi_s$. Call the matrix $A_t$ and the right side $b_t$. Then $\hat\theta_t=A_t^{-1}b_t$. The matrix $A_t$ counts what we have seen. If the features are (1, 0) for arm 1 and (0, 1) for arm 2, it is diagonal and contains the number of pulls of each arm, plus $\lambda$. So it is the natural generalization of $N_a$.

**The uncertainty.** For a single arm, the bonus was a constant divided by $\sqrt{N_a}$. For a feature vector $\phi$, the quantity that replaces $1/N_a$ is $\phi^\top A_t^{-1}\phi$. If many past feature vectors point in the direction of $\phi$, it is small. If we have never looked in this direction, it is large, even if we have a million observations in other directions. More precisely, if the noise is sub-Gaussian, the true $\theta$ lies with high probability in the ellipsoid $\lbrace\theta:\Vert\theta-\hat\theta_t\Vert_{A_t}\le\beta_t\rbrace$, where $\Vert v\Vert_A=\sqrt{v^\top Av}$ is a length that counts well-known directions more. The radius $\beta_t$ grows like $\sqrt{d\log t}$ (Abbasi-Yadkori, Pál and Szepesvári, 2011).

**Optimism.** Now ask, as before: what is the largest reward that is still plausible for $\phi$? We need the maximum of $\theta^\top\phi$ over the ellipsoid. Write $\theta=\hat\theta_t+v$. Then

```math
v^\top\phi=\big(A_t^{1/2}v\big)^\top\big(A_t^{-1/2}\phi\big)\le\Vert A_t^{1/2}v\Vert\thinspace\Vert A_t^{-1/2}\phi\Vert\le\beta_t\sqrt{\phi^\top A_t^{-1}\phi} .
```

The first inequality is the one of Cauchy and Schwarz, and the second uses $\Vert A_t^{1/2}v\Vert=\Vert v\Vert_{A_t}\le\beta_t$. Equality is reached when $v$ points in the direction of $A_t^{-1}\phi$. So the index of an action is

```math
\mathrm{UCB}(x,a)=\hat\theta_t^\top\phi(x,a)+\beta_t\sqrt{\phi(x,a)^\top A_t^{-1}\phi(x,a)} .
```

This rule is **LinUCB**. Li et al. (2010) used it to choose news articles for the visitors of a portal.

**The update.** After each round, $A_t$ grows by $\phi\phi^\top$. We do not have to invert it again, which would cost of the order of $d^3$ operations. The Sherman-Morrison formula (Chapter 1) gives the new inverse in $d^2$:

```math
\big(A+\phi\phi^\top\big)^{-1}=A^{-1}-\frac{A^{-1}\phi\phi^\top A^{-1}}{1+\phi^\top A^{-1}\phi} .
```

To check it, multiply the right side by $A+\phi\phi^\top$. With $u=\phi^\top A^{-1}\phi$, the terms that contain $A^{-1}\phi\phi^\top$ have the factor $1-\frac1{1+u}-\frac u{1+u}=0$, and $I$ remains.

*By hand.* Two features, $\lambda=1$, so $A=I$. We choose twice an action with the features (1, 0), with the rewards 1 and 0, and once an action with (0.6, 0.8) and the reward 1. Then $A$ has the entries $1+1+1+0.36=3.36$ and $1+0.64=1.64$ on the diagonal and 0.48 beside it, and $b=(1.6,0.8)$.

```python
# One LinUCB step in two dimensions, with the inverse updated by Sherman-Morrison.
import numpy as np

A_inv, b = np.eye(2), np.zeros(2)            # lambda = 1
visits = [((1.0, 0.0), 1.0), ((1.0, 0.0), 0.0), ((0.6, 0.8), 1.0)]
for x, r in visits:
    x = np.array(x)
    Ax = A_inv @ x
    A_inv = A_inv - np.outer(Ax, Ax) / (1 + x @ Ax)
    b = b + r * x
theta = A_inv @ b
A = np.eye(2) + sum(np.outer(x, x) for x, _ in visits)
print("A =", A.round(2).tolist(), " theta =", theta.round(3))
print("inverse as computed directly:", np.allclose(A_inv, np.linalg.inv(A)))
for name, x in (("known direction (1, 0)", (1, 0)), ("new direction   (0, 1)", (0, 1))):
    x = np.array(x, float)
    width = np.sqrt(x @ A_inv @ x)
    print("%s: estimate %.3f, width %.3f, optimistic value %.3f"
          % (name, x @ theta, width, x @ theta + width))

# The largest value over the ellipse, found by trying 100,000 points of its border.
angle = np.linspace(0, 2 * np.pi, 100000)
circle = np.stack([np.cos(angle), np.sin(angle)])
root = np.linalg.cholesky(A_inv)             # root @ root.T = A_inv
print("largest second coordinate on the ellipse: %.3f"
      % (theta[:, None] + root @ circle)[1].max())
```

The action (1, 0) has the estimate 0.424 and the width 0.557, the action (0, 1) has 0.364 and 0.798. With $\beta=1$, the sums are 0.982 and 1.161. So LinUCB takes the second one, whose direction is less known. The last line looks for the largest second coordinate on the ellipse by brute force and finds the same 1.161.

The regret of LinUCB is $\tilde O(d\sqrt T)$, where the tilde means that logarithmic factors are left out. The number of actions does not appear. The proof is given in the theory section. The model is a real assumption, however. If the rewards are not linear in the features, the ellipsoid shrinks around a wrong vector, and the rule becomes sure of it.

### Linear Thompson sampling, and whether to explore at all

Ridge regression has a second reading. If the noise is normal with the variance $v^2$ and the prior belief about $\theta$ is normal around 0 with the variance $v^2/\lambda$ in each direction, the posterior is the normal distribution with the mean $\hat\theta_t$ and the covariance matrix $v^2A_t^{-1}$. So **linear Thompson sampling** draws $\tilde\theta\sim\mathcal N(\hat\theta_t,v^2A_t^{-1})$ and acts as if this were the truth. With neural networks, one can use the outputs of the last hidden layer as features and do the same for the last layer only (*neural-linear* bandits), or train an ensemble and pick one member at random.

Is exploration always necessary? Sometimes the visitors do it for us. If the contexts vary strongly, even a greedy rule is pushed into different actions, and it learns about all directions.

```python
# Linear contextual bandits: does one have to explore if the visitors differ?
import numpy as np

def run(rule, world, d=5, K=10, T=2000, runs=100, noise=0.5, seed=0):
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=(runs, d))
    theta /= np.linalg.norm(theta, axis=1, keepdims=True)
    A_inv = np.tile(np.eye(d), (runs, 1, 1))
    b, regret, row = np.zeros((runs, d)), np.zeros(runs), np.arange(runs)
    fixed = rng.normal(size=(runs, K, d)) / np.sqrt(d)
    for _ in range(T):
        # "fixed": always the same ten items; "changing": new items every time
        X = fixed if world == "fixed" else rng.normal(size=(runs, K, d)) / np.sqrt(d)
        est = np.einsum("rij,rj->ri", A_inv, b)
        if rule == "LinTS":                       # one draw of theta per visitor
            L = np.linalg.cholesky(A_inv)
            est = est + noise * np.einsum("rij,rj->ri", L, rng.normal(size=(runs, d)))
        score = np.einsum("rkj,rj->rk", X, est)
        if rule.startswith("LinUCB"):
            width = np.sqrt(np.einsum("rki,rij,rkj->rk", X, A_inv, X))
            score = score + float(rule.split()[1]) * width
        a = score.argmax(1)
        if rule == "random 5%":
            a = np.where(rng.random(runs) < 0.05, rng.integers(0, K, runs), a)
        x = X[row, a]
        value = np.einsum("rkj,rj->rk", X, theta)
        r = value[row, a] + noise * rng.normal(size=runs)
        Ax = np.einsum("rij,rj->ri", A_inv, x)    # Sherman-Morrison for all runs
        A_inv -= Ax[:, :, None] * Ax[:, None] / (1 + (x * Ax).sum(1))[:, None, None]
        b += r[:, None] * x
        regret += value.max(1) - value[row, a]
    return regret.mean(), regret.std() / runs**0.5

for world in ("fixed", "changing"):
    print(world, "items:", ", ".join("%s %.0f +- %.0f" % ((rule,) + run(rule, world))
          for rule in ("greedy", "random 5%", "LinUCB 0.5", "LinUCB 2.5", "LinTS")))
```

| regret after 2,000 visitors | always the same ten items | new items for every visitor |
|---|---:|---:|
| greedy | 308 | 14 |
| 5 percent at random | 115 | 81 |
| LinUCB, $\beta=0.5$ | 57 | 13 |
| LinUCB, $\beta=2.5$ | 45 | 25 |
| linear Thompson sampling | 24 | 22 |

With fixed items the greedy rule is by far the worst. With changing items it is as good as the best, and random exploration only costs. Bastani, Bayati and Khosravi (2021) prove such a result under a condition on the variety of the contexts. In a large comparison on supervised data sets, Bietti, Agarwal and Langford (2021) found a method based on optimism best and the simple greedy rule a close second. So measure whether you need to explore. But note the asymmetry of the table. Exploring without need costs a little. Not exploring when it is needed costs a lot, and the greedy system does not notice it.

### Learning from logged bandit data

Every shop has a history. For each visitor the log contains the context $x_i$, the action $a_i$ and the reward $r_i$. The rule that acted at that time is called the **logging policy** $\mu$. Now somebody proposes a new rule $\pi$. Would it have been better? We cannot simply look, because for most visitors the new rule would have done something else, and the answer to that is missing.

The way out is to weight. Suppose the old rule showed offer B in 20 percent of the cases, and the new rule always shows B. The visitors who saw B are a random fifth of all visitors, if B was chosen by chance. If each of them speaks for five visitors, they represent everybody. In general, a row counts with the weight "how much more often would the new rule have done this", $w_i=\pi(a_i\mid x_i)/\mu(a_i\mid x_i)$. The probability $\mu(a_i\mid x_i)$ is called the **propensity**. This gives the estimate by **inverse propensity scoring** (IPS):

```math
\hat V_{\mathrm{IPS}}(\pi)=\frac1n\sum_{i=1}^n\frac{\pi(a_i\mid x_i)}{\mu(a_i\mid x_i)}r_i .
```

Its mean is the true value of the new rule, provided that two conditions hold. The recorded propensities must be right. And the old rule must have had a positive probability for every action the new one would take. This second condition is called **support** or overlap. If the old rule never showed an action, the log contains nothing about it, and no weight can change that.

*By hand.* Three visitors saw B (propensity 0.2, rewards 1, 0, 1), and twelve saw something else. For the rule "always B", the weights are 5, 5, 5 and twelve zeros. The estimate is $(5+0+5)/15=0.67$.

The weakness is the noise. One row with a propensity of 0.01 counts like 100 visitors. There are four common repairs.

**Cutting** the weights at a maximum, say 10, limits the influence of single rows. The estimate is then too low on average (for rewards that are not negative), because the cut rows would have deserved more.

**Self-normalized IPS** (SNIPS) divides by the sum of the weights instead of $n$. In the example: $(5+0+5)/(5+5+5)=0.67$. Here it makes no difference, since the weights happen to add up to 15. In general they do not, and then SNIPS is the better reading: an ordinary weighted average, which never leaves the range of the rewards.

**A reward model** $\hat q(x,a)$ predicts the reward of every action. Then one needs no weights: average the predictions for the actions of the new rule. This is quiet but trusts the model completely.

**Doubly robust** estimation combines both: take the prediction of the model, and correct it with the weighted errors that the model makes on the rows of the log. We derive its properties in the section "Why importance weighting is unbiased and why its variance explodes".

The next program compares them on 2,000 simulated logs with 1,000 rows each. There are five offers and two kinds of customers. The old rule preferred bad offers, so the new one differs strongly from it. The largest weight is 21.

```python
# Judging a new rule from the log of an old one: seven estimators, 2,000 logs each.
import numpy as np
rng = np.random.default_rng(5)
K, n, logs = 5, 1000, 2000
base = np.array([0.05, 0.10, 0.20, 0.30, 0.15])
lift = np.array([0.25, 0.10, 0.05, -0.15, 0.30])

def rate(x):                                 # purchase rate, x = 0 new, 1 regular
    return base + x[..., None] * lift

def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def estimates(logger, target, wrong_propensity=False, model_ok=True):
    x = rng.integers(0, 2, (logs, n))
    mu, pi = logger[x], target[x]
    a = (mu.cumsum(-1) < rng.random((logs, n, 1))).sum(-1).clip(0, K - 1)
    pick = lambda table: np.take_along_axis(table, a[..., None], -1)[..., 0]
    r = (rng.random((logs, n)) < pick(rate(x))) * 1.0
    prop = np.full_like(r, 1 / K) if wrong_propensity else pick(mu)
    w = pick(pi) / prop
    model = 0.8 * rate(x) + 0.05 if model_ok else 0 * rate(x) + 0.15
    direct = (pi * model).sum(-1)
    left = r - pick(model)
    return {"reward model only": direct.mean(1),
            "IPS": (w * r).mean(1),
            "IPS, weights cut at 10": (np.minimum(w, 10) * r).mean(1),
            "self-normalized IPS": (w * r).sum(1) / w.sum(1),
            "doubly robust": (direct + w * left).mean(1),
            "doubly robust, cut at 10": (direct + np.minimum(w, 10) * left).mean(1),
            "average of the log": r.mean(1)}, (w.sum(1) ** 2 / (w**2).sum(1)).mean()

context = rate(np.array([0, 1]))
logger = softmax(-8 * context)               # an old rule that was rather bad
target = softmax(12 * context)               # the new rule
truth = (target * context).sum(-1).mean()
print("largest weight %.0f, true value of the new rule %.3f"
      % ((target / logger).max(), truth))
for title, wrong, ok in (("all fine", False, True), ("useless model", False, False),
                         ("wrong propensities", True, True)):
    res, ess = estimates(logger, target, wrong, ok)
    print("%s, effective sample size %.0f of %d" % (title, ess, n))
    for name, v in res.items():
        print("  %-25s bias %+.4f  spread %.4f  error %.4f"
              % (name, v.mean() - truth, v.std(), np.sqrt(((v - truth) ** 2).mean())))
hole = logger.copy()
hole[:, 3] = 0                               # offer 4 was never shown
hole /= hole.sum(1, keepdims=True)
res, _ = estimates(hole, target)
print("offer 4 missing in the log:", ", ".join(
    "%s %.3f" % (k, res[k].mean()) for k in
    ("IPS", "self-normalized IPS", "doubly robust")))
```

| error (root of the mean square) | all fine | useless reward model | wrong propensities |
|---|---:|---:|---:|
| reward model only | 0.015 | 0.175 | 0.015 |
| IPS | 0.067 | 0.068 | 0.221 |
| IPS, weights cut at 10 | 0.109 | 0.109 | 0.221 |
| self-normalized IPS | 0.053 | 0.054 | 0.087 |
| doubly robust | 0.052 | 0.059 | 0.020 |
| doubly robust, cut at 10 | 0.033 | 0.074 | 0.020 |
| average of the log | 0.164 | 0.164 | 0.165 |

The true value is 0.325. Look at the first column. The winner is the plain reward model, which is always 0.015 too low but has almost no noise. Is the doubly robust estimate not the best, then? The second column answers: with a useless model, the plain model is wrong by 0.175. The third column shows the other side: if the propensities are wrong, IPS fails, and the doubly robust estimate is saved by the model. So double robustness is an insurance, not a promise to win. In practice we do not know in which column we are. The *effective sample size*, $(\sum w_i)^2/\sum w_i^2$, is printed too. It is 86. So these 1,000 rows tell us about the new rule roughly as much as 86 visitors who really saw it.

The last line of the output repeats the experiment with a log in which offer 4 was never shown. IPS says 0.230, although the truth is 0.325, and nothing in the calculation gives a warning.

**Learning a rule from the log.** One can also search for the rule with the largest estimated value. This is called **counterfactual risk minimization** (Swaminathan and Joachims, 2015). Here the noise becomes dangerous in a new way. A search over many rules finds those whose estimate is too high by luck, for example rules with huge weights on a few lucky rows. So the search must punish the variance of the estimate or cut the weights. There is a second trap. Suppose all rewards are positive. Then IPS praises every rule that agrees often with the log, whether the rows were good or bad. If all rewards are negative, it praises rules that avoid the log altogether, and these have the estimate 0. The authors call this *propensity overfitting*, and the self-normalized estimate avoids it (Swaminathan and Joachims, 2015b).

### Weight a logged slate and wait for its outcome

A **slate** is an ordered list that is displayed together, for example the first five results of a search. If a logging policy puts A in the first position with probability $1/2$, and then puts B second with probability $1/5$ given that choice, the probability of showing exactly (A, B) is $(1/2)(1/5)=1/10$. For a new rule that always shows (A, B) in this context, a row with this list gets the weight 10. Showing the same items in the opposite order gets the weight zero, because that is a different slate.

With ten items and five places there are 30,240 different lists. Each one is then so rare that the weights explode. One can do better if the reward has structure. Suppose the clicks at a place depend only on the item at this place. Then we may weight each place on its own, with the probability that *this item was at this place*. The weights are far smaller. But this is an assumption about the readers.

```python
# A list of two out of four products: whole-list weights against place-wise weights.
import numpy as np
from itertools import permutations
rng = np.random.default_rng(7)
LISTS = np.array(list(permutations(range(4), 2)))        # 12 lists
click = np.array([[0.10, 0.20, 0.30, 0.15],              # place 1
                  [0.05, 0.10, 0.15, 0.08]])             # place 2

def rates(together):
    """Mean number of clicks per place; 'together' adds an effect of the pair."""
    p = np.stack([click[0][LISTS[:, 0]], click[1][LISTS[:, 1]]], 1)
    if together:                                         # 2 is ignored next to 1
        p[(LISTS[:, 0] == 2) & (LISTS[:, 1] == 1), 1] = 0.0
    return p

def run(together, n=2000, logs=4000):
    p = rates(together)
    show = rng.integers(0, 12, (logs, n))                # all lists equally likely
    clicks = rng.random((logs, n, 2)) < p[show]
    goal = np.flatnonzero((LISTS == [2, 1]).all(1))[0]   # new rule: always (2, 1)
    whole = ((show == goal) * 12 * clicks.sum(-1)).mean(1)
    same = LISTS[show] == [2, 1]                         # does the place agree?
    placewise = (same * 4 * clicks).sum(-1).mean(1)      # P(product at place) = 1/4
    return p[goal].sum(), whole, placewise

for together in (False, True):
    truth, whole, place = run(together)
    print("pair effect %-5s true clicks %.3f | whole list %.3f +- %.3f | "
          "place by place %.3f +- %.3f"
          % (together, truth, whole.mean(), whole.std(), place.mean(), place.std()))
```

Four products, two places, all twelve lists equally likely, 2,000 rows. Without an effect between the products, both estimates are right (0.40), and the estimate place by place scatters half as much, 0.028 against 0.053. If product 1 is ignored when it stands behind product 2, the truth falls to 0.30. The whole-list estimate finds it. The estimate place by place says 0.366 with a small spread. It is precise and wrong. Swaminathan et al. (2017) develop the general version of this idea, in which the value of a list is a sum of unknown contributions of the places.

**When is the reward known?** Define the reward before reading the logs. Take a purchase within seven days. A row that is only two days old and has no purchase is *pending*. A row that is eight days old and has no purchase is an observed zero. If the pending rows are counted as zeros, new offers look worse than old ones, just because they are new. Either evaluate only rows that are old enough, or model explicitly that the outcome is still unknown (**censoring**).

For self-normalized IPS, divide the weighted rewards by the sum of the weights. If two rows that are old enough and agree with the new rule have the rewards (1, 0) and the logged probabilities (0.1, 0.9), the result is $10/(10+10/9)=0.9$. If no row agrees with a deterministic new rule, the denominator is zero, and this estimate is undefined. If the logging policy never shows some list the new rule would display, collecting more data under the same logging policy cannot fill that gap.

## When the simple model does not fit

The basic bandit assumes fixed rates, immediate answers, one choice at a time, few arms and no limits. Real systems violate each of these. This section takes them one after another, with the smallest change that helps.

### Rates that change

UCB1 and Thompson sampling treat an answer from last month like one from today. Their certainty grows with the number of answers, and so they stop looking. If the rates change, there are three common repairs. A **sliding window** uses only the last $W$ answers. **Discounting** multiplies all counters by a number $\gamma$ slightly below 1 in each round, so that an answer that is $s$ rounds old counts $\gamma^s$. A **change detector** watches the recent average of the arm in use and starts anew when it jumps.

What value should $\gamma$ have? The total weight of all answers is at most $1+\gamma+\gamma^2+\cdots=1/(1-\gamma)$. So $\gamma=0.999$ remembers about 1,000 rounds. The memory should be somewhat shorter than the time between two changes. If it is too short, there are not enough data to tell the arms apart. In our comparison, 0.995 to 0.999 was best for changes every 1,000 visitors, while the same forgetting made the rules worse in the worlds without change.

Forgetting must also bring back uncertainty about the arms that are *not* played. In the Beta version this happens by itself: their counters shrink, the belief becomes wide again, and the arm gets a new chance. Garivier and Moulines (2011) analysed discounting and windows. With $S$ sudden changes in $T$ rounds, the unavoidable regret is of the order $\sqrt{KST}$, up to logarithms. Besbes, Gur and Zeevi (2014) treat gradual changes that are limited in their total size.

Before you use such a method, ask whether the change is really a change. If lunch orders rise every day at noon, the time of the day belongs into the context. A model that knows the hour does not have to forget anything.

### Late answers and batches

A click comes after seconds, a purchase after hours, a cancelled subscription after months. Meanwhile other visitors arrive. A deterministic rule such as UCB has a problem here. As long as no new answer arrives, its indices hardly change, so it gives *the same* arm to everybody. Thompson sampling draws anew for each visitor and automatically mixes.

```python
# Answers that arrive late: Thompson sampling and UCB with batches of visitors.
import numpy as np

def run(rule, batch, delay, runs=400, T=6000, seed=0):
    """Counts are refreshed once per batch and only contain answers that are old."""
    rng = np.random.default_rng(seed)
    rates = rng.permuted(np.tile([0.10, 0.08, 0.06, 0.06, 0.04], (runs, 1)), axis=1)
    K, row = rates.shape[1], np.arange(runs)[:, None]
    seen_n, seen_s = np.zeros((runs, K)), np.zeros((runs, K))
    regret, waiting = np.zeros(runs), []
    for start in range(0, T, batch):
        while waiting and waiting[0][0] <= start:
            _, a, r = waiting.pop(0)
            np.add.at(seen_n, (row, a), 1)
            np.add.at(seen_s, (row, a), r)
        if rule == "Thompson":
            shape = (runs, batch, K)
            a = rng.beta(1 + seen_s[:, None], 1 + (seen_n - seen_s)[:, None],
                         shape).argmax(-1)
        else:                                 # one index for the whole batch
            n = np.maximum(seen_n, 1e-9)
            index = seen_s / n + np.sqrt(0.5 * np.log(start + 2) / n)
            a = np.repeat(index.argmax(1)[:, None], batch, 1)
        r = rng.random((runs, batch)) < rates[row, a]
        regret += (0.10 - rates[row, a]).sum(1)
        waiting.append((start + batch + delay, a, r))
    return regret.mean(), regret.std() / runs**0.5

for batch, delay in ((1, 0), (100, 0), (100, 400), (100, 1900), (1000, 0)):
    cells = ["%s %.0f +- %.1f" % ((rule,) + run(rule, batch, delay))
             for rule in ("Thompson", "UCB")]
    print("batch %4d, extra delay %4d: regret %s" % (batch, delay, ", ".join(cells)))
```

| visitors decided at once, extra delay | Thompson sampling | UCB |
|---|---:|---:|
| 1, 0 | 49 | 109 |
| 100, 0 | 49 | 114 |
| 100, 400 | 57 | 128 |
| 100, 1,900 | 100 | 194 |
| 1,000, 0 | 62 | 161 |

Five offers with rates between 0.04 and 0.10 and 6,000 visitors. Batches of 100 cost Thompson sampling nothing. Even batches of 1,000 cost little. This is not an accident. Perchet et al. (2016) show for two arms that a very small number of batches almost reaches the best possible worst-case regret. The reason is that the logarithm of the evidence matters: a few checks at growing distances, for example after 100, 1,000 and 10,000 visitors, are enough. For delays, Joulani, György and Szepesvári (2013) show that in the stochastic setting the delay only *adds* to the regret, while against an adversary it multiplies it. Roughly, one loses what one would lose by playing blindly for the length of the delay.

Two practical remarks. Update with the answers that are complete, not with "no click yet". And if the real goal comes very late, use an early signal that predicts it, but check now and then that it still does.

### Budgets and safety

Often the choice has a cost, and there is a budget. Then the best plan is usually not one arm but a mixture. This problem is called **bandits with knapsacks** (Badanidiyuru, Kleinberg and Slivkins, 2018). A simple solution uses a **price** for the scarce resource. Choose the arm with the largest "value minus price times cost". Raise the price when we spend more than planned per round, and lower it otherwise. The price finds the right level by itself.

A modern example is the choice of a language model. A small model costs 1 cent per answer, a middle one 4, a large one 20. (These numbers are invented.) Easy requests are answered well by all of them, hard ones only by the large one. The program uses Thompson sampling for the quality and an automatic price for the money.

```python
# A budget: which language model answers a request? Three models, two kinds of
# requests, and a price for money that adapts itself.
import numpy as np
RATE = np.array([[0.90, 0.94, 0.96],         # easy request: small, middle, large
                 [0.30, 0.60, 0.85]])        # hard request
COST = np.array([1.0, 4.0, 20.0])            # cents per answer (assumed)

def run(rule, budget, T=20000, seed=0):
    rng = np.random.default_rng(seed)
    n, s, price = np.zeros((2, 3)), np.zeros((2, 3)), 0.0
    good = spent = 0.0
    for t in range(T):
        x = int(rng.random() < 0.4)          # 40 percent are hard; we can see it
        if rule == "bandit":
            draw = rng.beta(1 + s[x], 1 + n[x] - s[x])
            a = int((draw - price * COST).argmax())
        else:
            a = rule
        r = rng.random() < RATE[x, a]
        n[x, a] += 1
        s[x, a] += r
        good += r
        spent += COST[a]
        price = max(0.0, price + 0.0002 * (COST[a] - budget))
    return good / T, spent / T

for a, name in enumerate(("small", "middle", "large")):
    print("always %-7s right %.3f, cost %5.2f cents" % ((name,) + run(a, 1e9)))
for budget in (3, 6, 9, 12):
    print("bandit, budget %2d: right %.3f, cost %5.2f cents"
          % ((budget,) + run("bandit", budget)))

# The best mixture that knows everything (a small linear program).
from scipy.optimize import linprog
share = np.array([0.6, 0.4])
for budget in (3, 6, 9, 12):
    c = -(share[:, None] * RATE).ravel()
    A_ub = [(share[:, None] * COST).ravel()]
    A_eq = [[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]]
    res = linprog(c, A_ub=A_ub, b_ub=[budget], A_eq=A_eq, b_eq=[1, 1])
    print("best possible, budget %2d: %.3f, large model for hard requests: %.0f%%"
          % (budget, -res.fun, 100 * res.x[5]))
```

| budget per answer, in cents | bandit: share of right answers | cost | best possible |
|---:|---:|---:|---:|
| 3 | 0.798 | 3.00 | 0.793 |
| 6 | 0.842 | 6.00 | 0.839 |
| 9 | 0.884 | 8.99 | 0.885 |
| 12 | 0.904 | 11.97 | 0.906 |

"Always large" reaches 0.920 for 20 cents. With 9 cents, the bandit reaches 0.884, which is the best possible value up to luck. (Two values lie slightly above the best possible *mean*, since this is one run with 20,000 requests.) It has learned to send the hard requests to the large model. The best plan with 6 cents sends only 59 percent of the hard requests to the large model. Such a mixture is typical when a budget binds.

**Safety limits.** Sometimes a bad arm is not only expensive but unacceptable. A **conservative bandit** (Wu et al., 2016) promises that at every moment the total reward stays above, say, 90 percent of what the old, known arm would have brought. The idea is a savings account. After 1,000 visitors with the old offer at 0.5, we have earned 500 and must have at least 450. So we may risk 50 euros on tests. A new arm is tried only if, in the worst case that is still plausible, the account remains in the allowed range. At the beginning the account is empty, so the system must start with the old arm. In practice, simpler guardrails do most of the work: a small maximum share for new arms, a list of forbidden combinations, and an automatic stop if a warning metric crosses a line.

### More arms than one can try

A video platform has millions of items, and most of them will be shown to few people. UCB1 begins by trying each arm once. With more arms than visitors it never gets beyond this phase. What helps is to give up the wish to find the very best.

```python
# More offers than one can learn about: 500 offers, 5,000 visitors.
import numpy as np

def run(rule, m, K=500, T=5000, runs=100, seed=0):
    """Use only the first m offers (the rates are random, so any m will do)."""
    rng = np.random.default_rng(seed)
    rates = rng.random((runs, K))
    p, row = rates[:, :m], np.arange(runs)
    n, s, regret = np.zeros((runs, m)), np.zeros((runs, m)), np.zeros(runs)
    for t in range(1, T + 1):
        if rule == "Thompson":
            a = rng.beta(1 + s, 1 + n - s).argmax(1)
        elif t <= m:
            a = np.full(runs, t - 1)
        else:
            bonus = np.sqrt(0.5 * np.log(t) / n) if rule == "UCB" else 0
            a = (s / n + bonus).argmax(1)
        r = rng.random(runs) < p[row, a]
        n[row, a] += 1
        s[row, a] += r
        regret += rates.max(1) - p[row, a]
    return regret.mean()

for rule in ("UCB", "Thompson", "greedy"):
    print("%-9s" % rule, "  ".join("%3d offers: %4.0f" % (m, run(rule, m))
                                    for m in (10, 30, 100, 500)))
```

| regret with 5,000 visitors, 500 offers with random rates | use 10 | use 30 | use 100 | use all 500 |
|---|---:|---:|---:|---:|
| UCB | 520 | 417 | 742 | 1,478 |
| Thompson sampling | 462 | 206 | 208 | 531 |
| greedy | 540 | 208 | 149 | 475 |

Every rule does better with a well-chosen number of random offers than with all of them. Among 100 random ones, the best has a rate near 0.99, and that is good enough. And the greedy rule wins. If an offer disappoints, it takes the next one, and among many good offers it soon finds one that does not disappoint. Bayati et al. (2020) report the same effect and prove for yes-or-no rewards that a greedy rule on a well-chosen subset has the best possible order of regret when the number of arms is at least $\sqrt T$. The advice changes with the distribution: if good offers are rare, a small sample misses them.

The second way is structure. If arms have features, one observation teaches something about similar arms. That is the linear model above, or a Gaussian process when similar settings, such as two prices, should have similar rewards (Chapter 55).

### Comparisons, rankings and combinations

Three variants are asked about often enough to know them.

**Dueling bandits.** The feedback is not a number but a comparison: we show two answers, and the user says which is better. Now "best" needs a definition. If some arm beats every other one with a probability above 1/2, it is called the *Condorcet winner*. It need not exist. Take the preferences "A beats B, B beats C, C beats A", each with 60 percent. Then no arm beats all others, and one must choose another goal, for example the arm that wins most often against a random opponent. Bengs et al. (2021) give an overview. *Double Thompson sampling* (Wu and Liu, 2016) draws a whole table of win probabilities and picks a likely winner, then draws again and picks its strongest rival. The comparison of language models by users has this form.

**Cascading bandits.** A reader goes through a list from the top and clicks the first item that attracts him. Suppose he clicks at place 3 of 5. Then we know that he looked at places 1 and 2 and did not like them. That is evidence *against* them. About places 4 and 5 we know nothing, since he probably never looked. So items 1 and 2 get a 0, item 3 gets a 1, and the others get no entry. If there is no click at all, all five get a 0. Kveton et al. (2015) combine this bookkeeping with UCB and show regret bounds. The mistake to avoid is to write a 0 for items that nobody has seen.

**Combinatorial semi-bandits.** We choose a set, for example five products for a page or the streets of a route, and see the outcome of each element, not only the total. Then one keeps an index per element and gives these optimistic numbers to an ordinary optimizer, such as a shortest-path program. If the elements can be judged separately, we learn five things at once.

## Adversarial bandits and online learning

Everything so far assumed that rewards come from fixed random distributions, or at least from slowly changing ones. Now we drop this assumption completely. The rewards may be chosen by an opponent who knows our algorithm. This sounds hopeless, but it is not, and the resulting methods appear far from bandits: in boosting, in the theory of optimizers, and in the solution of games. In this part we follow the custom of the field and speak of *losses*, numbers in [0, 1] that we want to keep small. A loss is one minus a reward.

### Prediction with expert advice

**The setting.** Every morning, $N$ experts tell our robot which street to take. In the evening it learns how each piece of advice would have turned out, also the advice it did not follow. This is called **full information**. Formally: in round $t$ the learner chooses a probability $p_t(i)$ for each expert $i$. An adversary chooses a loss $\ell_t(i)\in[0,1]$ for each expert. The learner suffers the mean loss $p_t^\top\ell_t=\sum_ip_t(i)\ell_t(i)$ and then sees all losses.

With what can we compare ourselves? Not with the best choice in each round, since an opponent could make this impossible: whatever we prefer, he gives it the loss 1. A fair comparison is with the best *single* expert, chosen afterwards:

```math
\mathcal R_T=\sum_{t=1}^Tp_t^\top\ell_t-\min_i\sum_{t=1}^T\ell_t(i) .
```

Why must the learner choose at random? Suppose it follows one expert, and the opponent knows which one. He gives this expert the loss 1 and all others 0. After $T$ rounds the learner has lost $T$. The $T$ losses are distributed over $N$ experts, so some expert has at most $T/N$. The regret is at least $T(1-\frac1N)$. No deterministic rule can escape this, not even UCB.

**The algorithm.** *Hedge*, also called multiplicative weights, gives each expert the weight $w_t(i)=\exp\big(-\eta\sum_{s< t}\ell_s(i)\big)$, and plays with probabilities proportional to the weights. The number $\eta>0$ is the learning rate. *By hand:* two experts, $\eta=\log2$, so that a loss of 1 halves a weight. At the start $p=(\frac12,\frac12)$. The losses are (1, 0). The weights become 1/2 and 1, so $p=(\frac13,\frac23)$. If the next losses are (1, 0) again, the weights are 1/4 and 1, and $p=(\frac15,\frac45)$. The learner moves to the better expert quickly, but never gives the other one up completely.

**Theorem.** With $\eta=\sqrt{8\log N/T}$, the regret of Hedge is at most $\sqrt{(T/2)\log N}$, whatever the losses are.

*Proof.* We watch the sum of the weights, $W_t=\sum_iw_t(i)$. At the start $W_1=N$. We estimate its final value in two ways.

*From below.* The sum is at least as large as the weight of the best expert alone. If his total loss is $L^\ast$, then $W_{T+1}\ge e^{-\eta L^\ast}$, so $\log(W_{T+1}/W_1)\ge-\eta L^\ast-\log N$.

*From above.* In one round, each weight is multiplied by $e^{-\eta\ell_t(i)}$, and the weights are proportional to $p_t$. So the ratio $W_{t+1}/W_t$ is the mean of $e^{-\eta\ell_t(i)}$ when $i$ is drawn from $p_t$. Now $\ell_t(i)$ is a random number in [0, 1] with the mean $p_t^\top\ell_t$. Hoeffding's lemma, which we proved above, with $\lambda=-\eta$, gives

```math
\log\frac{W_{t+1}}{W_t}=\log\sum_ip_t(i)e^{-\eta\ell_t(i)}\le-\eta\thinspace p_t^\top\ell_t+\frac{\eta^2}8 .
```

Add this over all rounds. The left sides telescope to $\log(W_{T+1}/W_1)$. Combined with the bound from below, $-\eta L^\ast-\log N\le-\eta\sum_tp_t^\top\ell_t+\eta^2T/8$. Reorder and divide by $\eta$:

```math
\mathcal R_T=\sum_tp_t^\top\ell_t-L^\ast\le\frac{\log N}\eta+\frac{\eta T}8 .
```

A small $\eta$ makes the first term large (we learn too slowly), a large $\eta$ the second (we react too strongly). They are equal at $\eta=\sqrt{8\log N/T}$, and the sum is $\sqrt{(T/2)\log N}$. $\square$

Look at what the proof does *not* use: any assumption about where the losses come from. And look at the price for many experts. It is only $\log N$. With a million experts and 10,000 rounds the bound is 263, or 0.026 per round. If the horizon is unknown, one uses $\eta_t$ of the order $\sqrt{\log N/t}$ and loses a constant factor.

**Where it appears.** In boosting (AdaBoost, Chapter 9), the *examples* play the role of the experts. An example that the present weak learner gets right is a "loss" and loses weight, so the next learner concentrates on the difficult ones. Hedge also gives approximate solutions of linear programs, strategies for games (below), and portfolios that are rebalanced online. With log loss and $\eta=1$ it becomes Bayes' rule: the weight of a model is multiplied by the probability that it gave to the observation.

### Adversarial bandits: EXP3

Now we see only the loss of the arm that we played. Hedge needs all of them. The solution is the same trick as with the logs: replace the unknown vector by an estimate that is right on average. Let $a_t$ be the arm drawn from $p_t$, and

```math
\hat\ell_t(i)=\frac{\ell_t(i)\mathbf 1[a_t=i]}{p_t(i)} .
```

The symbol $\mathbf 1[\cdot]$ is 1 if the statement is true and 0 otherwise. So the arm that was played gets its loss divided by its probability, and all others get 0. **EXP3** (Auer et al., 2002) is Hedge with these estimates. The name stands for "exponential weights for exploration and exploitation".

**Mean and variance.** Assume that the losses of this round were fixed *before* the learner draws its arm. (If the opponent could wait for the draw, nothing would help.) The estimate for arm $i$ is $\ell_t(i)/p_t(i)$ with probability $p_t(i)$ and 0 otherwise. Its mean is $\ell_t(i)$. The mean of its square is $\ell_t(i)^2/p_t(i)$. So the variance is $\ell_t(i)^2(1/p_t(i)-1)$. For the loss 1 and the probability 0.01, the estimate is usually zero and occasionally 100, with the variance 99.

**Theorem.** Suppose the losses do not depend on the random choices of the learner. With $\eta=\sqrt{2\log K/(TK)}$ the expected regret of EXP3 is at most $\sqrt{2TK\log K}$.

*Proof.* We repeat the proof of Hedge, but the estimates can be larger than 1, so Hoeffding's lemma is not available. We use instead that $e^{-x}\le1-x+\frac{x^2}2$ for all $x\ge0$, and that $\log(1+y)\le y$. With $x=\eta\hat\ell_t(i)$,

```math
\log\frac{W_{t+1}}{W_t}\le-\eta\sum_ip_t(i)\hat\ell_t(i)+\frac{\eta^2}2\sum_ip_t(i)\hat\ell_t(i)^2 .
```

Take the mean over the draw of $a_t$. The first sum is just the loss of the arm that was played. In the second sum something nice happens. The mean of $\hat\ell_t(i)^2$ is $\ell_t(i)^2/p_t(i)$, and it is multiplied by $p_t(i)$. The dangerous probability cancels, and $\sum_i\ell_t(i)^2\le K$ remains. For the bound from below, take any fixed arm $j$: $\log(W_{T+1}/W_1)\ge-\eta\sum_t\hat\ell_t(j)-\log K$, and the mean of the sum is the true total loss $L_j$. Together,

```math
\mathbb E\Big[\sum_t\ell_t(a_t)\Big]-L_j\le\frac{\log K}\eta+\frac{\eta TK}2 ,
```

and the choice of $\eta$ makes both terms equal. $\square$

Compare with full information: $\sqrt{(T/2)\log K}$ became $\sqrt{2TK\log K}$. Seeing one loss out of $K$ costs the factor $2\sqrt K$. This is what we should expect. With one look per round, each arm is seen about $T/K$ times.

**The family.** The original version adds a share $\gamma$ of uniform exploration, so that every probability is at least $\gamma/K$. The proof shows that the *mean* regret does not need it. But single runs can be bad, because the estimates are sometimes huge. *EXP3-IX* (Neu, 2015) divides by $p_t(i)+\gamma$ instead of $p_t(i)$. This makes the estimate a little too small, tames the large values, and gives bounds that hold with high probability. **EXP4** mixes the advice of $N$ experts that may each recommend a distribution over the arms, for example $N$ rules for a contextual bandit, and has a regret of the order $\sqrt{KT\log N}$. *Tsallis-INF* (Zimmert and Seldin, 2021) replaces the exponential by another function, so that the probabilities fall more slowly with the loss difference. The authors prove the optimal order both against an adversary and for fixed random rewards, without knowing which case it is. Such a guarantee is called "best of both worlds".

```python
# EXP3 and two relatives against a deterministic rule, with friendly and hostile
# opponents. Losses are 0 or 1.
import numpy as np

def tsallis(loss, eta):
    """Probabilities p_i = 4 / (eta (loss_i - x))^2 with x chosen so that sum = 1."""
    x = loss.min(1, keepdims=True) - 2 / eta  # here the sum is at least 1
    for _ in range(12):                      # Newton's method for x
        p = 4 / (eta * (loss - x)) ** 2
        slope = (eta * p**1.5).sum(1, keepdims=True)
        x = x - (p.sum(1, keepdims=True) - 1) / slope
    return p / p.sum(1, keepdims=True)

def run(rule, world, K=10, T=10000, runs=300, seed=0):
    rng = np.random.default_rng(seed)
    row, est = np.arange(runs), np.zeros((runs, K))
    n, s = np.zeros((runs, K)), np.zeros((runs, K))
    total, arms = np.zeros(runs), np.zeros((runs, K))
    eta = np.sqrt(2 * np.log(K) / (K * T))
    for t in range(1, T + 1):
        if rule == "UCB1":
            bonus = np.sqrt(2 * np.log(t) / np.maximum(n, 1e-9))
            guess = (1 - s / np.maximum(n, 1e-9) + bonus).argmax(1)
            p = np.eye(K)[guess]
        elif rule == "Tsallis-INF":
            p = tsallis(est, 2 / np.sqrt(t))
        else:
            w = np.exp(-eta * (est - est.min(1, keepdims=True)))
            p = w / w.sum(1, keepdims=True)
        a = (p.cumsum(1) < rng.random((runs, 1))).sum(1).clip(0, K - 1)
        if world == "random":                # offer 1 loses less often
            loss = (rng.random((runs, K)) < np.r_[0.3, np.full(K - 1, 0.5)]) * 1.0
        else:                                # hits the most probable offer
            loss = np.eye(K)[p.argmax(1)]
        got = loss[row, a]
        total += got
        arms += loss
        n[row, a] += 1
        s[row, a] += got
        gamma = eta / 2 if rule == "EXP3-IX" else 0.0
        est[row, a] += got / (p[row, a] + gamma)
    regret = total - arms.min(1)
    return regret.mean(), np.quantile(regret, 0.95)

for world in ("random", "hostile"):
    print("%-8s" % world, "  ".join("%s %4.0f (%4.0f)" % ((r,) + run(r, world))
          for r in ("UCB1", "EXP3", "EXP3-IX", "Tsallis-INF")))
print("bound for EXP3: %.0f" % np.sqrt(2 * 10000 * 10 * np.log(10)))
```

| regret, 10 arms, 10,000 rounds: mean (worst 5 percent) | UCB1 | EXP3 | EXP3-IX | Tsallis-INF |
|---|---:|---:|---:|---:|
| fixed random losses, 0.3 against 0.5 | 528 (585) | 429 (519) | 521 (618) | 268 (360) |
| opponent who hits the most probable arm | 9,000 (9,000) | 168 (249) | 172 (256) | 190 (281) |

The second line is the reason for this section. The opponent looks at the probabilities and gives a loss to the arm with the largest one. UCB1 has only one possible choice, so it loses in *every* round, while the best fixed arm loses in one of ten. The random rules hardly care. (Strictly, our theorem does not cover this opponent, since he reacts to the probabilities. There are versions of the theorem that do.) The first line contains a surprise. One expects a specialist for random rewards to win there. UCB1 with its cautious constant does not. (With a smaller bonus it would, as the earlier comparison showed.) In this experiment EXP3-IX did not show its advantage.

When should one use an adversarial method? If somebody really reacts to us: spam, fraud, auctions, games. If rewards change in unknown ways and we want a guarantee. For ordinary clicks, the methods for random rewards with some forgetting are usually more efficient, since they may average.

### Online convex optimization

**One frame for many algorithms.** In each round the learner chooses a point $w_t$ in a convex set, for example the parameters of a model. The adversary shows a convex function $f_t$, for example the loss on the example of today. The learner pays $f_t(w_t)$. The regret compares with the best fixed point $u$. The experts are a special case: the points are probability vectors, and $f_t(p)=p^\top\ell_t$.

**Online gradient descent** does the obvious: $w_{t+1}=\Pi(w_t-\eta g_t)$, where $g_t=\nabla f_t(w_t)$ and $\Pi$ moves a point that has left the set back to the nearest point inside. This is stochastic gradient descent, but now without the assumption that the examples are random (Zinkevich, 2003).

*Proof of its bound.* Let $D$ be the largest distance between two points of the set, and let $\Vert g_t\Vert\le G$. How does the squared distance to the comparison point $u$ change? The projection does not increase it, since $u$ lies in the set. So

```math
\Vert w_{t+1}-u\Vert^2\le\Vert w_t-\eta g_t-u\Vert^2=\Vert w_t-u\Vert^2-2\eta g_t^\top(w_t-u)+\eta^2\Vert g_t\Vert^2 .
```

Solve for the middle term. A convex function lies above its tangent, so $f_t(w_t)-f_t(u)\le g_t^\top(w_t-u)$. In words: when we pay more than $u$, the gradient points away from $u$, and the step brings us nearer to it. We cannot come nearer forever. Add over all rounds. The distances telescope:

```math
\sum_t\big(f_t(w_t)-f_t(u)\big)\le\frac{\Vert w_1-u\Vert^2}{2\eta}+\frac\eta2\sum_t\Vert g_t\Vert^2\le\frac{D^2}{2\eta}+\frac{\eta G^2T}2 ,
```

and $\eta=\frac D{G\sqrt T}$ gives $DG\sqrt T$. $\square$

*By hand.* The set is $[-1,1]$, so $D=2$. The losses are $f_t(w)=w$ and $f_t(w)=-w$ in turn, so $G=1$. For $T=4$, $\eta=1$. Start at 0. Then $w$ takes the values $0,-1,0,-1$, and the losses are $0,1,0,1$. The best fixed point pays 0 in total. The regret is 2, and the bound is 4.

If the functions are strongly curved, one can do better. Suppose $f_t(u)\ge f_t(w_t)+g_t^\top(u-w_t)+\frac m2\Vert u-w_t\Vert^2$ with $m>0$ (*strong convexity*). Then each round gives the additional term $-\frac m2\Vert w_t-u\Vert^2$. With the falling step $\eta_t=\frac1{mt}$, it cancels exactly the terms with the distances, since $\frac1{\eta_t}-\frac1{\eta_{t-1}}=m$. What remains is half the sum of $\eta_tG^2$, at most $G^2(1+\log T)/(2m)$, a logarithm instead of a root.

**Follow the regularized leader.** The simplest idea would be to choose the point that was best so far. It is called "follow the leader", and it can fail badly. In the example above, let the first loss be $\frac12w$ and then alternate $-w$, $w$, $-w$. The leader jumps from one end to the other and is wrong each time. It pays 1 per round, while $u=0$ pays nothing. The cure is a penalty $R(w)$ that holds the point back:

```math
w_{t+1}=\arg\min_w\Big[\eta\sum_{s\le t}g_s^\top w+R(w)\Big].
```

We have replaced each $f_s$ by its tangent, which is allowed because of the inequality used in the proof. Different penalties give well-known algorithms. Let $G_t=\sum_{s\le t}g_s$. With $R(w)=\frac12\Vert w\Vert^2$ and no constraint, setting the derivative to zero gives $w_{t+1}=-\eta G_t$, which is gradient descent started at 0. On probability vectors with $R(p)=\sum_ip_i\log p_i$, the condition is $\eta G_{t,i}+\log p_i+1=\text{const}$, so $p_i\propto e^{-\eta G_{t,i}}$. That is Hedge. *Mirror descent* (Chapter 5) describes the same algorithms step by step instead of from the whole sum. For a linear loss on the probability vectors, its step with this penalty multiplies $p_i$ by $e^{-\eta g_{t,i}}$ and normalizes.

Why not always use the ordinary squared length? For $N$ experts, the diameter of the set of probability vectors is $\sqrt2$, but the gradients, which are the loss vectors, can have the length $\sqrt N$. Gradient descent then has a bound of the order $\sqrt{NT}$. The entropy measures the vectors in a way that fits the set and gives $\sqrt{T\log N}$. So the geometry decides whether many experts are cheap.

**The way to AdaGrad.** Look again at the bound of online gradient descent, and treat each coordinate $i$ on its own, with its own step and its own width $D$. The best fixed step for the coordinate is $\eta_i=D/\sqrt{\sum_tg_{t,i}^2}$. We do not know the sum in advance, but we can use the sum so far. This is AdaGrad: divide the step of each coordinate by the root of its accumulated squared gradients (Chapter 5). The gain is large if gradients are sparse. Take a word that appears in 1 of 100 examples, over 10,000 rounds. Its sum is $\sqrt{100}=10$ times a constant instead of $\sqrt{10000}=100$, so its regret is ten times smaller, and its steps are ten times larger.

**From regret to generalization.** Suppose the functions $f_t(w)=\text{loss}(w,z_t)$ come from independent examples $z_t$. Let $F(w)$ be the expected loss on a new example. When the learner chooses $w_t$, it has not seen $z_t$. So the mean of $f_t(w_t)$ is the mean of $F(w_t)$: every example first serves as a test. Average over the rounds, and use that a convex function of an average is at most the average of the function. For $\bar w=\frac1T\sum_tw_t$ and the best fixed $u$,

```math
\mathbb E[F(\bar w)]\le\mathbb E\Big[\frac1T\sum_tF(w_t)\Big]\le F(u)+\frac{\mathbb E[\mathcal R_T]}T .
```

This is called **online-to-batch conversion**. It turns $DG\sqrt T$ into the error $DG/\sqrt T$ for one pass of SGD, without any argument about the size of the model class.

### Two learners play against each other

Let two players repeat a **zero-sum game**. The first has the moves $i$, the second the moves $j$, and the table $A$ says how much the second pays to the first. If they play at random with the probabilities $p$ and $q$, the mean payment is $p^\top Aq$. A **Nash equilibrium** is a pair of strategies from which neither can improve alone. How could one find it? Remarkably, it is enough that both players learn with no regret.

**Theorem.** Let the players choose $p_t$ and $q_t$, and let their regrets after $T$ rounds be $R_1$ and $R_2$. Let $\bar p$ and $\bar q$ be their average strategies. Then neither player can improve on $(\bar p,\bar q)$ by more than $\frac{R_1+R_2}T$.

*Proof.* Let $S=\sum_tp_t^\top Aq_t$ be what the first player received. His regret compares with his best fixed move against the same opponents: $`\max_i\sum_t(Aq_t)_i-S=R_1`$. The sum over $t$ of $Aq_t$ is $T\thinspace A\bar q$, so $`T\max_i(A\bar q)_i=S+R_1`$. In the same way the second player, who wants to pay little, has $`S-T\min_j(\bar p^\top A)_j=R_2`$. Add the two equations and divide by $T$. The unknown $S$ disappears:

```math
\max_i(A\bar q)_i-\min_j(\bar p^\top A)_j=\frac{R_1+R_2}T .
```

The value $\bar p^\top A\bar q$ lies between the two numbers on the left. So the first player can gain at most the difference by changing his strategy, and so can the second. $\square$

With Hedge, $R_1+R_2$ grows like $\sqrt T$ (times a constant for the size of the payments), so the difference goes to zero like $1/\sqrt T$. As a by-product, this proves von Neumann's minimax theorem. The best guaranteed values of the two players are equal, because the left side is an upper bound for their difference and becomes as small as we like.

The theorem speaks about the *average* over time. What do the players do in the last round? We test it with a version of rock-paper-scissors in which a victory with rock counts double.

```python
# Two learners play a zero-sum game against each other. In this version of
# rock-paper-scissors a win with rock counts double.
import numpy as np
A = np.array([[0.0, -1.0, 2.0],              # what the row player wins
              [1.0, 0.0, -1.0],
              [-2.0, 1.0, 0.0]])

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def gap(p, q):
    """How much both players together could still win by one best reply."""
    return (A @ q).max() - (p @ A).min()

def play(eta, T, optimistic):
    G, H = np.array([0.5, 0.0, 0.0]), np.zeros(3)   # start a little off balance
    g_old, h_old = np.zeros(3), np.zeros(3)
    P, Q = np.zeros(3), np.zeros(3)
    for t in range(1, T + 1):
        p = softmax(eta * (G + optimistic * g_old))
        q = softmax(eta * (H + optimistic * h_old))
        g, h = A @ q, -(p @ A)               # payoffs of all moves
        G, H, g_old, h_old = G + g, H + h, g, h
        P += p
        Q += q
    regret = (G - [0.5, 0, 0]).max() + H.max()      # row plus column, see the text
    return gap(P / T, Q / T), gap(p, q), regret / T, P / T

for T in (100, 1000, 10000):
    for name, opt in (("Hedge", 0), ("optimistic Hedge", 1)):
        average, last, regret, P = play(0.1, T, opt)
        print("T = %5d  %-17s gap of the average %.4f, of the last play %.4f, "
              "regret / T %.4f" % (T, name, average, last, regret))
print("average play of the row player:", P.round(3))
```

| rounds | Hedge: gap of the average | gap of the last play | optimistic Hedge: gap of the average | gap of the last play |
|---:|---:|---:|---:|---:|
| 100 | 0.055 | 0.49 | 0.026 | 0.26 |
| 1,000 | 0.034 | 2.05 | 0.0068 | 0.040 |
| 10,000 | 0.020 | 2.99 | 0.0007 | 0.0000 |

The gap says how much both players together could still gain. The average approaches the equilibrium, which is $(\frac14,\frac12,\frac14)$. But the play itself moves *away* from it. The players chase each other in growing circles: much rock, therefore much paper, therefore much scissors. This is why the average must be stored, and it is the same circling that disturbs the training of generative adversarial networks (Chapter 23). The *optimistic* version counts the last loss vector twice, as a guess that the next one will be similar. In such games, this damps the circles. Daskalakis et al. (2018) show the convergence of the last play for bilinear zero-sum games, with gradient steps. Syrgkanis et al. (2015) show faster rates for the averages.

If the game has more than two players or is not zero-sum, no regret does not lead to a Nash equilibrium in general. The average *joint* play approaches a weaker notion, a coarse correlated equilibrium. Programs that play poker use a relative of this idea, regret matching, in every situation of the game.

## Exploration in deep reinforcement learning

Now back to problems with many states. The principles are the same, but one difficulty is new. In a bandit, every arm is one step away. In a decision process, an unknown place may lie many steps away, and *on the way* the agent must do things that look useless.

**Why random actions are not enough.** A robot stands before a door that opens after 50 right moves in a row, with two possible moves each time. A wrong move leads back to the start. If the robot moves at random, one attempt succeeds with probability $2^{-50}$. It will need about $10^{15}$ attempts. The usual $\epsilon$-greedy rule does not help. As long as no reward was seen, the "greedy" move is arbitrary, and the random moves undo each other. An **entropy bonus** (Chapter 29) does not help either. It keeps the policy random, but it does not *look* for anything. It only prevents an early commitment. We need exploration that is directed and that persists over many steps. Chapter 28 calculates the time for such a lock and shows that an optimistic table opens it after a number of steps that grows only with the square of the length.

**Counting bonuses.** Give an extra reward $\beta/\sqrt{N(s,a)}$ for action $a$ in state $s$, where $N$ counts the visits. This is the UCB bonus as a reward. Since it is part of the reward, the values carry it backwards: a state from which an unknown state can be reached becomes attractive itself. With tables this has guarantees (see the theory section).

**Counts for pictures.** In a video game, almost every picture is new, so every count is 1. We need a count that includes *similar* states. Bellemare et al. (2016) train a model of the probability of pictures and ask how much this probability rises after one more look. Suppose a picture has the probability $\rho$ before and $\rho'$ after one more training step. If the model were a table, then $\rho=\frac Nn$ and $\rho'=\frac{N+1}{n+1}$ with the unknown count $N$ among $n$ pictures. Two equations, two unknowns: $N=\frac{\rho(1-\rho')}{\rho'-\rho}$. This **pseudo-count** can be calculated for every model. *By hand:* $\rho=0.02$ and $\rho'=0.03$ give $0.02\cdot0.97/0.01=1.94$, so the picture is treated as if seen about twice.

**Prediction errors as novelty.** *Curiosity* (ICM; Pathak et al., 2017) trains a network to predict the next state and rewards the agent where the prediction is wrong. It predicts features and not pixels. The features come from a network that must guess which action was taken between two states, so they contain mainly what the agent can influence. *Random network distillation* (RND; Burda et al., 2019) is simpler. Take a network with random, fixed weights. Train a second network to give the same output on the visited states. On familiar states it succeeds, on unfamiliar ones it does not, and this error is the bonus.

**The noisy television.** Put a television with random pictures into the world of a curious agent. The next picture can never be predicted, so the reward never ends, and the agent sits down and watches. The mistake is to confuse two kinds of surprise. One comes from *not knowing yet* and disappears by learning. The other comes from *chance* and remains. RND avoids one version of the problem, because its target is a deterministic function of the state, but new random pictures are still new inputs. In principle the right reward is *progress*: how much did my prediction improve? Let us try all three.

```python
# Curiosity in a flat with four rooms. Each look shows a number. A small linear
# predictor per room tries to foresee it. Three kinds of reward for looking.
import numpy as np
ROOMS = ("empty room", "television", "simple pattern", "hard pattern")

def look(room, rng):
    """The number shown, and the two features the predictor may use."""
    u = rng.normal()
    if room == 0:
        return 1.0, np.array([1.0, u])                    # always the same
    if room == 1:
        return 2 * rng.normal(), np.array([1.0, u])       # noise, never predictable
    if room == 2:
        return 2 * u, np.array([1.0, u])                  # learnable
    return 2 * u + 0.5 * rng.normal(), np.array([1.0, u / 4])   # learnable, slowly

def explore(reward, steps=3000, runs=40):
    share, error = np.zeros((2, 4)), np.zeros(4)
    for seed in range(runs):
        rng = np.random.default_rng(seed)
        w, n = np.zeros((4, 2)), np.zeros(4)
        fast, slow = np.full(4, 4.0), np.full(4, 8.0)     # two averages of the error
        for t in range(steps):
            score = {"rarity": 1 / np.sqrt(n + 1), "surprise": fast,
                     "progress": abs(slow - fast)}[reward]
            a = int(rng.integers(4) if rng.random() < 0.1 else score.argmax())
            y, f = look(a, rng)
            miss = y - w[a] @ f
            w[a] += 0.02 * miss * f
            fast[a] += 0.05 * (miss**2 - fast[a])
            slow[a] += 0.01 * (miss**2 - slow[a])
            n[a] += 1
            share[2 * t // steps, a] += 2 / steps / runs
        error += (w[:, 1] - np.array([0, 0, 2, 8])) ** 2 / runs
    return share, error

for reward in ("rarity", "surprise", "progress"):
    share, error = explore(reward)
    print("%-9s first half %s, second half %s, error of the hard pattern %.2f"
          % (reward, (100 * share[0]).round().astype(int).tolist(),
             (100 * share[1]).round().astype(int).tolist(), error[3]))
print("rooms:", ", ".join(ROOMS))
```

| reward for looking | share of the television, first half | second half | remaining error on the hard pattern |
|---|---:|---:|---:|
| rarity, $1/\sqrt N$ | 25% | 25% | 9.9 |
| surprise | 77% | 91% | 29.7 |
| progress | 16% | 38% | 8.0 |

Surprise behaves as feared: 91 percent television. Progress learns the hard pattern best, slightly better than rarity. But look at its second half. When everything learnable is learned, the television wins again with 38 percent. The estimated progress is the difference between two noisy averages of the error, and for pure noise this difference wavers most. So "reward the progress" is the right principle with a difficult estimate. The humble count was not fooled at all, since there are only four rooms to count.

**Noise in the parameters.** *Noisy networks* (Fortunato et al., 2018) add random noise to the weights of the value network, with a size per weight that is learned. One draw of the noise changes the behaviour in all states together, and the network can learn to make the noise small where it is not useful. How persistent the exploration is depends on how often the noise is drawn anew. **Bootstrapped DQN** (Osband et al., 2016) trains several value heads on different samples of the data. At the start of an episode it picks one head at random and follows it to the end. This is an approximation of Thompson sampling. A head that happens to believe that the door is worth reaching will try the *whole* sequence. This persistence is called **deep exploration**.

**What was achieved, and the limits.** Several of these methods improved results on the game Montezuma's Revenge, famous for its rare rewards. A sober look came from Ali Taïga et al. (2021). In a common test bed, the bonuses raised the score on that game but gave no meaningful gain over the simple $\epsilon$-greedy rule on the other hard games, and were often worse on easy ones. *Go-Explore* (Ecoffet et al., 2019) reported far higher scores on this game with another idea: remember interesting places, *return* to them first without exploring, and explore from there. In the simulator this was easy, because states can be stored. For a real task the first question is therefore not which bonus to take. Can demonstrations, a better start distribution, a denser reward with a correct shaping (Chapter 27), or a simulator that can be reset make the exploration easy?

## Mechanisms in depth: what the guarantees assume

The algorithms above are short, but each guarantee depends on how the data were collected. Interviewers often probe exactly these points. Why does a confidence interval for an adaptively sampled arm need extra care? How is a lower bound proved, and not only recited? Why do estimates from logs explode? And why is the average reward of an arm in a bandit log biased, even when every reward is honest? This section derives these facts on examples that are small enough to list completely.

### Concentration when the sample size is random

Hoeffding's inequality concerns a fixed number $n$ of independent draws. In a bandit, the number of pulls $N_a(t)$ is chosen by the algorithm after it has seen earlier rewards. So the average $\hat\mu_a$ is not an average of a fixed number of draws. Applying Hoeffding with $n=N_a(t)$ as if this count had been fixed is a common error.

*A small example of the error.* Throw a fair coin and stop at the first head, or after two throws. The possible records are H, TH and TT, with the probabilities $\frac12,\frac14,\frac14$ and the averages $1,\frac12,0$. The mean of the average is $\frac12+\frac18=\frac58$, not 1/2. No throw was unfair. The rule for stopping looked at the result.

The standard repair uses the *reward table* that we drew at the beginning. Imagine that, before the game starts, nature writes an infinite independent sequence $X_{a,1},X_{a,2},\ldots$ for every arm, and the $j$-th pull of arm $a$ reveals $X_{a,j}$. The choices of the algorithm decide only how far down each column it reads. This changes nothing about the game, because a draw has the same distribution whether it is made now or was made in advance. The average of the first $s$ entries, $\bar X_{a,s}$, belongs to a fixed number of independent draws, so Hoeffding applies to it for each fixed $s$. We give each $s$ the error probability $\delta/t$ and add the errors over $s=1,\ldots,t$:

```math
P\Big(\exists s\le t:\ |\bar X_{a,s}-\mu_a|>\sqrt{\tfrac{\log(2t/\delta)}{2s}}\Big)\le\delta
```

for rewards in [0, 1]. The symbol $\exists$ means "there is", and the 2 inside the logarithm counts the two sides. If the bad event does not happen, the bound holds for every $s$, so in particular for the random index $s=N_a(t)$, whatever the algorithm did.

The price is the additional $\log t$ inside the root. This is why the bonus of UCB1 contains $\log t$ and not a constant. *By hand:* after 50 visitors, with $\delta=0.05$, the fixed interval has the radius $\sqrt{3.69/100}=0.19$, and the one that holds at all moments up to round 1,000 has $\sqrt{10.6/100}=0.33$.

Intervals that hold at all times at once are called **confidence sequences**. Better constructions replace $\log t$ by $\log\log t$, which is the smallest possible growth (Howard et al., 2021, derive such sequences under weak conditions). They too must pay something for the random moment. An interval for a fixed $n$, evaluated at an $n$ that depends on the data, is not valid in general.

### The data in a bandit log are biased even when every reward is honest

Take two arms whose rewards are 1 or 0 with probability 1/2 each. Pull each arm once. Then pull once more the arm whose reward was higher, and in a tie arm 1. Estimate $\mu_1$ by the average of arm 1's pulls. The first two rewards $(r_1,r_2)$ have four equally likely outcomes:

| $(r_1,r_2)$ | Arm 1 pulled again? | $\mathbb E[\hat\mu_1\mid r_1,r_2]$ |
|---|---|---:|
| (1, 0) | yes | 0.75 |
| (0, 1) | no | 0 |
| (1, 1) | yes (tie) | 0.75 |
| (0, 0) | yes (tie) | 0.25 |

In the first line, for example, arm 1 has the reward 1 and gets a second one, which is 0.5 on average. The average of the two is $(1+0.5)/2=0.75$. The expected estimate is $(0.75+0+0.75+0.25)/4=0.4375$, below the true mean 0.5.

Look at the second line to see the mechanism. An arm with an unlucky first reward is pulled less, so its low average is not corrected by later draws. A lucky high average is followed by more pulls and moves back towards the truth. The errors in the two directions are treated differently. Nie et al. (2018) prove that sample means are systematically too low when the collection rule satisfies natural conditions of this kind.

This matters when bandit logs are reused for reports: the arm that "lost" looks worse than it is. Three remedies are common: weights with the known allocation probabilities, a share of the traffic with fixed equal allocation, or estimators designed for adaptive data. The next section tries them.

### Intervals and tests after a bandit

Suppose the shop ran a bandit for a month and now wants to report a rate with a 95 percent interval. The bias is one problem. A second one is less known. Even for very large samples, the average need not be normally distributed. If two arms are equally good, the bandit does not split the visitors evenly. By chance it prefers one or the other, and the share remains random forever. Then the estimate is a mixture of many normal distributions with different widths. Zhang, Janson and Murphy (2020) prove this failure for the usual estimate when there is no unique best arm.

What helps is that we know the propensities. Let $e_t$ be the probability with which arm 1 was chosen for visitor $t$, and $\hat m_t$ any guess of the rate that uses only *earlier* visitors. Consider the score

```math
\Gamma_t=\hat m_t+\frac{\mathbf 1[a_t=1]}{e_t}\big(r_t-\hat m_t\big).
```

Given the past, its mean is $\hat m_t+(\mu_1-\hat m_t)=\mu_1$, whatever the guess and whatever the algorithm did. So the scores are not independent, but each has the right mean given everything before. For such sequences there is a version of the central limit theorem, provided that their variances behave regularly. The variance of $\Gamma_t$ grows like $1/e_t$. When $e_t$ is small, single scores are huge, and the normal approximation is poor. Hadad et al. (2021) therefore average the scores with weights such as $\sqrt{e_t}$, which make the contributions equally variable.

```python
# Two offers with the same rate 0.3. Which intervals are honest after a bandit?
import numpy as np

def collect(design, runs, T, rng, floor=0.05):
    """Batches of 20 visitors. Returns choices, answers and logged propensities."""
    batch, blocks = 20, T // 20
    s, n = np.zeros((runs, 2)), np.zeros((runs, 2))
    A, R, E = [], [], []
    for _ in range(blocks):
        if design == "test":
            e = np.full(runs, 0.5)
        else:
            x = rng.beta(1 + s[:, 0], 1 + n[:, 0] - s[:, 0], (500, runs))
            y = rng.beta(1 + s[:, 1], 1 + n[:, 1] - s[:, 1], (500, runs))
            e = np.clip((x > y).mean(0), floor, 1 - floor)    # P(show offer 1)
        first = rng.random((batch, runs)) < e
        r = (rng.random((batch, runs)) < 0.3) * 1.0
        for arm, mask in enumerate((first, ~first)):
            n[:, arm] += mask.sum(0)
            s[:, arm] += (mask * r).sum(0)
        A.append(first), R.append(r), E.append(np.tile(e, (batch, 1)))
    return np.concatenate(A), np.concatenate(R), np.concatenate(E)

def weighted(a, r, e, power):
    """Augmented inverse weighting; terms get the weight e ** power."""
    n = np.vstack([np.zeros(a.shape[1]), a.cumsum(0)[:-1]])
    s = np.vstack([np.zeros(a.shape[1]), (a * r).cumsum(0)[:-1]])
    guess = (s + 0.5) / (n + 1)                   # uses earlier visitors only
    score = guess + a * (r - guess) / e
    h = e**power
    est = (h * score).sum(0) / h.sum(0)
    return est, np.sqrt((h**2 * (score - est) ** 2).sum(0)) / h.sum(0)

rng = np.random.default_rng(11)
for design in ("test", "bandit"):
    a, r, e = collect(design, 4000, 1000, rng)
    n = a.sum(0)
    mean = (a * r).sum(0) / n
    se = np.sqrt(mean * (1 - mean) / n)
    print("%s: offer 1 was shown to %.0f of 1000 on average" % (design, n.mean()))
    radius = np.sqrt(np.log(2 * 1000 / 0.05) / (2 * n))       # valid at every n
    rows = (("plain mean", mean, 1.96 * se), ("union-bound interval", mean, radius),
            ("inverse weights", *weighted(a, r, e, 0.0)),
            ("weights, stabilized", *weighted(a, r, e, 0.5)))
    for name, est, half in rows:
        half = half if name in ("plain mean", "union-bound interval") else 1.96 * half
        print("  %-21s bias %+.4f  covers 0.3 in %.1f%%  mean half width %.3f"
              % (name, est.mean() - 0.3, 100 * (abs(est - 0.3) <= half).mean(),
                 half.mean()))
```

| two equal offers, rate 0.3, 1,000 visitors | bias | how often the 95% interval contains 0.3 | mean half width |
|---|---:|---:|---:|
| fixed test, plain mean | −0.0005 | 95.1% | 0.040 |
| bandit, plain mean | −0.0098 | 92.7% | 0.045 |
| bandit, inverse weights | +0.0006 | 95.2% | 0.055 |
| bandit, inverse weights stabilized with $\sqrt{e_t}$ | −0.0049 | 94.8% | 0.048 |
| bandit, interval valid at all times | −0.0098 | 100.0% | 0.119 |

The bandit here is Thompson sampling, limited so that each offer keeps at least 5 percent. With the plain mean, the bias is one percentage point, and the interval misses the truth in 7.3 percent of the cases instead of 5. The scores with inverse weights are right, but wider. The interval that is valid at all times is always right and three times as wide. So one can have an honest report from a bandit, and one pays for it in precision. The cheapest way is to decide before the experiment that no arm falls below a minimum share, and to log the propensities.

### How the Lai-Robbins lower bound is actually proved

We now make the idea with the two worlds exact. The proof has three steps. The evidence that a history contains is counted. A good algorithm must behave differently in the two worlds. And different behaviour is impossible without evidence.

*Step 1: count the evidence.* Let $\nu$ and $\nu'$ be two worlds that differ only in the reward distribution of arm $a$. Let $P_\nu$ and $P_{\nu'}$ be the probabilities of complete histories $a_1,r_1,\ldots,a_T,r_T$ under one fixed algorithm. The probability of a history is a product. For each round there is one factor for the choice, which depends only on the algorithm and the past, and one for the reward. When we divide the probabilities of the *same* history in the two worlds, all factors for the choices cancel, because the algorithm is the same. The factors for the rewards of the other arms cancel too. One ratio $`\nu_a(r_t)/\nu'_a(r_t)`$ remains for each pull of arm $a$. Take the logarithm and the mean in the world $\nu$. Each pull of $a$ contributes $`D_{\rm KL}(\nu_a\Vert\nu'_a)`$ on average, whenever it happens. So

```math
D_{\rm KL}(P_\nu\Vert P_{\nu'})=\mathbb E_\nu[N_a(T)]\thinspace D_{\rm KL}(\nu_a\Vert\nu'_a).
```

This identity is called the *divergence decomposition*. It says that an adaptive algorithm cannot create evidence by cleverness. Every pull of the arm brings the same portion on average, and nothing else brings any.

```python
# The change of measure, checked by listing every possible history.
from itertools import product
from math import log

def greedy_after_two(history):
    """Pull 1, then 2, then the arm with the better mean (ties: arm 1)."""
    if len(history) < 2:
        return len(history)
    mean = []
    for arm in (0, 1):
        r = [y for a, y in history if a == arm]
        mean.append(sum(r) / len(r))
    return 0 if mean[0] >= mean[1] else 1

def law(rates, T):
    """Probability of every sequence of rewards, together with its actions."""
    out = {}
    for rewards in product((0, 1), repeat=T):
        history, p = [], 1.0
        for y in rewards:
            a = greedy_after_two(history)
            p *= rates[a] if y else 1 - rates[a]
            history.append((a, y))
        out[tuple(history)] = p
    return out

def kl(p, q):
    return p * log(p / q) + (1 - p) * log((1 - p) / (1 - q))

T = 10
P, Q = law((0.6, 0.4), T), law((0.6, 0.7), T)    # only arm 2 differs
histories = sum(P[h] * log(P[h] / Q[h]) for h in P)
pulls = sum(P[h] * sum(a == 1 for a, _ in h) for h in P)
print("KL of the histories   %.10f" % histories)
print("E[N_2] * kl(0.4, 0.7) %.10f   (E[N_2] = %.4f)" % (pulls * kl(0.4, 0.7), pulls))
few_P = sum(p for h, p in P.items() if sum(a == 1 for a, _ in h) <= T / 2)
few_Q = sum(p for h, p in Q.items() if sum(a == 1 for a, _ in h) <= T / 2)
print("P(arm 2 pulled at most 5 times): %.3f if bad, %.3f if best" % (few_P, few_Q))
print("kl of these two numbers %.4f <= KL of the histories" % kl(few_P, few_Q))
```

The program lists all $2^{10}$ reward sequences of a small game with ten rounds. Both sides are 0.5588303273.

*Step 2: a good algorithm behaves differently.* Choose $`\nu'_a`$ with a mean strictly above $\mu^\ast$, so that $a$ is the only best arm in the world $\nu'$. Assume that the algorithm is consistent: on each fixed instance its regret divided by $T^b$ goes to zero for every $b>0$. We write this as $o(T^b)$. In the world $\nu$, each pull of $a$ costs a fixed positive gap, so $\mathbb E_\nu N_a(T)=o(T^b)$. In the world $\nu'$, each pull of *another* arm costs a fixed positive gap, so $\mathbb E_{\nu'}[T-N_a(T)]=o(T^b)$.

Let $E$ be the event "arm $a$ was pulled at most $T/2$ times", and let $p=P_\nu(E)$ and $q=P_{\nu'}(E)$. In the first world $E$ is almost certain, in the second almost impossible. Markov's inequality makes this quantitative for any fixed $0< b<1$: $1-p=P_\nu(N_a>T/2)\le2\mathbb E_\nu[N_a]/T=o(T^{b-1})$, and in the same way $q=o(T^{b-1})$.

*Step 3: different behaviour needs evidence.* If we look only at whether $E$ happened, and not at the whole history, we cannot distinguish the worlds better than before. KL divergence never increases when information is thrown away. So

```math
D_{\rm KL}(P_\nu\Vert P_{\nu'})\ge p\log\frac{p}q+(1-p)\log\frac{1-p}{1-q}\ge p\log\frac1q-\log2.
```

For the second inequality, split the logarithms. The terms $p\log p+(1-p)\log(1-p)$ are the negative entropy of a yes-or-no variable, which is at least $-\log2$. The term $-(1-p)\log(1-q)$ is not negative and may be dropped.

Now let $T$ grow. $p$ goes to one, and $q=o(T^{b-1})$ gives $\log(1/q)\ge(1-b)\log T$ for large $T$. So the divergence, divided by $\log T$, is at least $1-b$ in the limit. Here $b$ was arbitrary, so it is at least 1. Insert the identity of step 1. For each such alternative of finite positive divergence,

```math
\liminf_{T\to\infty}\frac{\mathbb E_\nu N_a(T)}{\log T}\ge
\frac{1}{D_{\rm KL}(\nu_a\Vert\nu'_a)}.
```

The strongest bound takes the alternative that is hardest to exclude, the smallest divergence among those that make arm $a$ the best. For yes-or-no rewards with $\mu^\ast<1$, let the rate in $\nu'$ approach $\mu^\ast$ from above. This gives $\mathrm{kl}(\mu_a,\mu^\ast)$ in the denominator. $\square$ (The original paper is [Lai and Robbins, Asymptotically Efficient Adaptive Allocation Rules](https://doi.org/10.1016/0196-8858(85)90002-8).)

**The worst-case bound** $\Omega(\sqrt{KT})$ uses the same identity in another way. Start with the world in which all arms have the mean 1/2. The $T$ pulls are distributed over $K$ arms, so some arm $a$ satisfies $\mathbb E[N_a]\le T/K$. In a second world, raise only the mean of this neglected arm by $\Delta$. How much evidence is there about the difference? By the identity, at most $\frac TK\thinspace\mathrm{kl}(\frac12,\frac12+\Delta)\approx\frac{2T\Delta^2}K$. Pinsker's inequality translates a divergence $D$ into a limit for the change of any probability: at most $\sqrt{D/2}$, here $\Delta\sqrt{T/K}$. So the expected number of pulls of $a$ changes by at most $T$ times this. Choose $\Delta=\frac14\sqrt{K/T}$. Then the change is at most about $\frac T4$, and in the second world arm $a$ still gets at most about $\frac TK+\frac T4\le\frac34T$ pulls. In all other rounds the algorithm loses $\Delta$. The regret is at least about $\frac T4\cdot\frac14\sqrt{K/T}=\sqrt{KT}/16$. The hard instances have gaps that are just small enough to stay invisible with the number of pulls that one can afford per arm.

### Thompson sampling as probability matching

For two arms with the posteriors Beta(3, 1) and Beta(1, 1) (arm 1 has two successes and no failure, arm 2 is untried), how often does Thompson sampling play arm 2? We need $P(\theta_2>\theta_1)$. The density of Beta(3, 1) is $3x^2$, so $\theta_1$ lies below $x$ with probability $x^3$. And $\theta_2$ is uniform. So

```math
P(\theta_2>\theta_1)=\int_0^1 x^3\thinspace dx=\frac14.
```

The untried arm is still played a quarter of the time, and this share falls by itself as the belief about arm 1 becomes narrower. Nobody chose an exploration constant. The amount of exploration is the probability that exploring is right.

The same property is a weakness when the belief is wrong. A prior that is sure that new offers are bad suppresses them. A model that is too certain, for example because it ignores that rates drift during the week, explores too little. Phan, Abbasi-Yadkori and Domke (2019) show that even a small constant error of an approximate posterior can lead to linear regret. In problems with drift, discounting or a window keeps the belief from freezing on old evidence.

Randomization also makes Thompson sampling convenient when answers are late. If 10,000 decisions must be made before any reward arrives, a deterministic UCB index gives all of them to the same arm, while posterior samples spread them according to the present uncertainty. UCB versions for batches exist, but they must add the variety explicitly.

### Why importance weighting is unbiased and why its variance explodes

**The mean.** Take one context, a logging policy $\mu$ and a new policy $\pi$. A row has the action $a$ with probability $\mu(a)$ and contributes $w\thinspace r$ with the weight $w=\pi(a)/\mu(a)$. If $r(a)$ is the mean reward of action $a$, then

```math
\mathbb E_{a\sim\mu}[w\thinspace r(a)]=\sum_a\mu(a)\frac{\pi(a)}{\mu(a)}r(a)=\sum_a\pi(a)r(a).
```

The probability of the old policy cancels, and the value of the new one remains. The division requires $\mu(a)>0$ wherever $\pi(a)>0$. Where this fails, the sum silently leaves out the action.

**The variance.** The mean of the square is $\sum_a\mu(a)\frac{\pi(a)^2}{\mu(a)^2}\mathbb E[r^2\mid a]=\sum_a\frac{\pi(a)^2}{\mu(a)}\mathbb E[r^2\mid a]$. Now only *one* factor $\mu(a)$ has cancelled, and one is left in the denominator. Actions that the new policy likes and the old one rarely took dominate.

*By hand.* The old policy takes action 2 with probability 0.2, the new one always. The reward of action 2 is 1 with probability 0.6 and 0 otherwise. The weight is 5 on rows with action 2 and 0 elsewhere. The mean square is $\frac1{0.2}\cdot0.6=3$. The variance is $3-0.6^2=2.64$. If we could run the new policy, one row would have the variance $0.6\cdot0.4=0.24$. So we need about eleven times as many logged rows for the same precision. Why eleven and not five, the inverse of 0.2? Because zeros and fives scatter more than the rewards themselves. The effective sample size $(\sum_iw_i)^2/\sum_iw_i^2$ is near $0.2n$ here. It counts only the rows on which the two policies agree. It is a rough guide, not a variance.

**Doubly robust.** Let $\hat q(x,a)$ be a model of the rewards. The estimator is

```math
\hat V_{\mathrm{DR}}=\frac1n\sum_i\Big[\sum_a\pi(a\mid x_i)\hat q(x_i,a)+w_i\big(r_i-\hat q(x_i,a_i)\big)\Big].
```

The first part is the opinion of the model about the new policy. The second is a correction by the errors on the log. Let $q(x,a)$ be the true mean reward, and assume that $\hat q$ is fixed or was fitted on *other* data.

If the propensities are right, the correction has the mean $\sum_a\pi(a\mid x)\big(q(x,a)-\hat q(x,a)\big)$, by the same calculation as above. Added to the first part, $\hat q$ cancels, and $\sum_a\pi(a\mid x)q(x,a)$ remains. So the estimate is unbiased for *any* model. If instead the propensities are wrong but $\hat q=q$, the errors $r_i-\hat q$ have the mean zero for every action, so any weights times these errors have the mean zero, and the first part is already right. One of the two must be right, not both. This is the double robustness (Dudík, Langford and Li, 2011).

*By hand.* In the example above, let the model say $\hat q(2)=0.5$. The first part is 0.5. A row with action 2 adds $5(r-0.5)$, that is, 2.5 or −2.5. The mean of the correction is $0.2\cdot(0.6\cdot2.5-0.4\cdot2.5)=0.1$, together 0.6. The variance is $0.2\cdot6.25-0.1^2=1.24$ instead of 2.64. With the perfect model it would be $0.2\cdot25\cdot0.24=1.2$. So even a perfect model leaves the noise of the rewards, multiplied by the weights.

Neither property helps when the old policy never took an action that the new one needs. No weight recovers information about actions with zero probability, and what the model says there is a guess that nobody tested.

**Self-normalized IPS** uses $\sum_iw_ir_i/\sum_iw_i$. The normalized weights are not negative and sum to one, so the estimate stays between the smallest and the largest observed reward. Plain IPS can give a click rate of 140 percent. The denominator is now random, which introduces a small bias that vanishes with more data. Why does it often reduce the noise? If by chance too many rows with large weights come in, numerator and denominator are both too large, and the error partly cancels. A tiny total weight remains a warning that the two policies hardly agree. For a deterministic new policy, rows with another action have the weight zero, and the others keep their inverse propensities.

**Practice.** Two rows that agree with the new policy have the rewards 1 and 0, and their propensities were 0.1 and 0.9. The estimator gives $(10\cdot1+(1/0.9)\cdot0)/(10+1/0.9)=0.9$. The unweighted average of the same rows is 0.5. The two calculations coincide if all agreeing rows have the same propensity. If no row agrees, the self-normalized estimate is undefined, and the sample does not provide an estimate by this method. [Swaminathan and Joachims, The Self-Normalized Estimator for Counterfactual Learning](https://papers.neurips.cc/paper_files/paper/2015/hash/39027dfad5138c9ca0c474d71db915c3-Abstract.html).

### EXP3's variance and the role of explicit exploration

EXP3 divides by its own probabilities, so its estimates have the same disease as IPS: the mean square of $\hat\ell_t(i)$ is $\ell_t(i)^2/p_t(i)$. Why does the regret bound not explode? In the proof the squares appear only in the combination $\eta\sum_ip_t(i)\hat\ell_t(i)^2$. An arm with a tiny probability has a huge estimate, but it also has a tiny influence. In the mean, $p_t(i)\cdot\frac1{p_t(i)}=1$, and the sum is at most $\eta K$. This is where the factor $K$ enters, and why the regret becomes $\sqrt{2TK\log K}$.

That is a statement about the mean. In a single run, the good arm may be unlucky early and get a tiny probability. Then its loss estimates are zero almost always, and once in a long time gigantic. The mean is right, and the typical run is not. The original EXP3 mixes in uniform exploration with the rate $\gamma$, so that every $p_t(i)\ge\gamma/K$. Neu (2015) shows that this is not necessary for bounds that hold with high probability. It is enough to divide by $p_t(i)+\gamma$, an *implicit* exploration. The estimate becomes slightly too small, which is a form of optimism about losses, and no longer has extreme values.

### A worked design question: headline selection with delayed clicks

An interviewer asks for a bandit that chooses among eight headlines for a news article that is popular for about six hours. How would one argue?

*Bandit or test?* The horizon is short, so the lost clicks matter more than a precise estimate of every headline. A bandit is appropriate. *Which one?* Clicks arrive with a delay of a few minutes and the traffic is large, so decisions are made in batches. Thompson sampling with Beta posteriors handles this naturally. *Do rates change?* Click rates move with the time of the day and the audience. If all headlines rise and fall together, their order does not change, and little is lost, but old answers and new ones are then not comparable. So discount old data or include the time in a model. *Where to start?* Past headlines show which rates are normal, about 4 percent say, and how much they differ. This gives a prior such as Beta(20, 480), which counts like 500 earlier readers with 4 percent (*empirical Bayes*). In the section on practice we test what this prior is really worth.

The follow-up questions use the earlier subsections. Suppose the newsroom wants to report that "headline 3 beat headline 5 by 20 percent". The adaptive log is biased, and the losing arm has few readers. A small share of readers with equal allocation, or estimates weighted with the logged allocation probabilities, supports such a claim. Suppose the team later wants to judge a new personalized rule from the log. Then the probabilities of Thompson sampling are the propensities, and they must have been recorded at the time of the decision. Recomputing them afterwards from a changed posterior gives wrong weights. If the click is only a stand-in for reading the article, compare it with the reading time. A bandit optimizes exactly the reward it is given, and the headline with the most clicks may be the one that disappoints most.

### Executable bandit checks

```python
# Bandit derivation checks: adaptive-sampling bias, divergence identities, DR unbiasedness.
def bandit_derivation_checks():
    import numpy as np
    from itertools import product
    # Exact enumeration of the two-round greedy example.
    total = 0.
    for r1, r2 in product([0, 1], repeat=2):
        again = r1 >= r2
        mean = (r1 + 0.5) / 2 if again else r1      # E[(r1 + r)/2] with r ~ Bernoulli(0.5)
        total += mean / 4
    assert np.isclose(total, 0.4375)
    # Probability matching for Beta(3,1) against Beta(1,1).
    from scipy.integrate import quad
    assert abs(quad(lambda x: x**3, 0, 1)[0] - 0.25) < 1e-12   # P(theta2 > theta1) = E[F1(theta2)]
    # IPS variance in the worked example, by exact expectation.
    mu, pi, q = np.array([.8, .2]), np.array([0., 1.]), np.array([.3, .6])
    w = pi / mu
    second = (mu * w**2 * q).sum()                  # E[(w r)^2] with Bernoulli rewards
    assert np.isclose(second - (pi @ q)**2, 2.64)
    # Doubly robust: unbiased with a wrong reward model and correct propensities.
    qhat = np.array([.9, .1])
    dr = sum(mu[a] * ((pi @ qhat) + w[a] * (q[a] - qhat[a])) for a in range(2))
    assert np.isclose(dr, pi @ q)
    # ... and with wrong propensities but a correct model.
    wrong_w = pi / np.array([.5, .5])
    dr2 = sum(mu[a] * ((pi @ q) + wrong_w[a] * (q[a] - q[a])) for a in range(2))
    assert np.isclose(dr2, pi @ q)
    # EXP3 second moment: sum_i p_i E[hat l_i^2] = sum_i l_i^2.
    p, loss = np.array([.7, .2, .1]), np.array([.4, .9, 1.])
    assert np.isclose(sum(p[i] * p[i] * (loss[i] / p[i])**2 for i in range(3)), (loss**2).sum())
    print('Bandits: adaptive mean', total, 'IPS variance', second - (pi @ q)**2,
          'DR estimate', dr)
bandit_derivation_checks()
```

The program confirms the numbers of this section by listing or by exact means: the biased average 0.4375, the quarter for the untried arm, the variance 2.64, the two halves of double robustness, and the sum of squares in EXP3. The lower-bound arguments are proofs for large $T$; the full versions are in Lattimore and Szepesvári (2020). No simulation can establish them.

## Theory in depth: optimal indices, Bayesian optimality, structure and exploration in MDPs

The earlier sections prove the bounds of UCB1, Hedge and EXP3, and the lower bounds that frame them. This part answers the questions that remain. Can one close the gap between UCB1 and the lower bound? Why does Thompson sampling work? What would a perfect Bayesian do, and when can we calculate it? How many pulls does it take to *name* the best arm? How is the bound for linear bandits proved? How can one use any regression model for contextual bandits? And what is known about exploration in decision processes and with language models? Each part comes with a laboratory. Their function names begin with `t31_`.

### Closing the gaps: KL-UCB and MOSS

UCB1 has the right order, but not the right constant. Its bonus comes from Hoeffding's inequality, which treats every yes-or-no arm as if it had the variance 1/4. *Pinsker's inequality* says how much is lost: $\mathrm{kl}(p,q)\ge2(p-q)^2$. The proof is short. As a function of $q$, both sides are 0 at $q=p$. The derivative of the left side is $\frac{q-p}{q(1-q)}$, that of the right side $4(q-p)$, and $\frac1{q(1-q)}\ge4$. So the left side grows faster on both sides of $p$.

Therefore UCB1 works with $2\Delta_a^2$ where the true evidence is $\mathrm{kl}(\mu_a,\mu^\ast)$, and it explores too much, most of all for rates near 0 or 1. *By hand:* for the rates 0.03 and 0.10 we have $2\Delta^2=0.0098$ and $\mathrm{kl}=0.0365$. The evidence per visitor is almost four times larger than UCB1 believes. Click rates lie in this region.

**KL-UCB** (Garivier and Cappé, 2011) uses the divergence itself. The index is the largest rate that is still plausible in the light of the data:

```math
U_a(t)=\max\Big\lbrace q\in[\hat\mu_a,1]:\ N_a(t)\thinspace\mathrm{kl}(\hat\mu_a,q)\le\log t+c\log\log t\Big\rbrace .
```

The left side grows with $q$, so we find the largest $q$ by halving an interval again and again (bisection). A bad arm is played only while its index is at least $\mu^\ast$, that is, while $N_a\thinspace\mathrm{kl}(\hat\mu_a,\mu^\ast)$ is at most about $\log t$. So it is pulled about $\log T/\mathrm{kl}(\mu_a,\mu^\ast)$ times. This is exactly the Lai-Robbins rate. The authors prove that KL-UCB reaches the bound for yes-or-no rewards.

**MOSS** (Audibert and Bubeck, 2009) repairs another gap. In the worst case UCB1 has the additional factor $\sqrt{\log T}$. MOSS uses the bonus $\sqrt{\max(\log(T/(KN_a)),0)/N_a}$. If all arms were pulled equally often, each would get $T/K$ pulls. An arm that already has more than that gets no bonus at all: we have looked enough. Its regret is $O(\sqrt{KT})$, which matches the minimax lower bound up to a constant. In this form it needs to know $T$.

The laboratory uses five arms with the small rates 0.10, 0.07, 0.05, 0.05 and 0.03, where Hoeffding is loosest.

```python
# KL-UCB and MOSS against UCB1 on Bernoulli arms with small means (20 runs in parallel).
import numpy as np
def t31_klucb_checks():
    mus = np.array([0.10, 0.07, 0.05, 0.05, 0.03]); K, T, M = len(mus), 20000, 20
    def kl(p, q):
        p = np.clip(p, 1e-12, 1 - 1e-12); q = np.clip(q, 1e-12, 1 - 1e-12)
        return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
    def klucb_index(phat, n, t):
        lo, hi = phat.copy(), np.ones_like(phat); bound = np.log(t) / n      # largest q with n kl(phat, q) <= log t
        for _ in range(25):
            mid = (lo + hi) / 2; ok = kl(phat, mid) <= bound; lo = np.where(ok, mid, lo); hi = np.where(ok, hi, mid)
        return lo
    out = {}; rows = np.arange(M)
    for name in ("UCB1", "MOSS", "KL-UCB"):
        r = np.random.default_rng(3101); n = np.zeros((M, K)); s = np.zeros((M, K)); reg = np.zeros(M)
        U = r.random((T, M))
        for t in range(1, T + 1):
            if t <= K: a = np.full(M, t - 1)
            else:
                ph = s / n
                if name == "UCB1": idx = ph + np.sqrt(2 * np.log(t) / n)
                elif name == "MOSS": idx = ph + np.sqrt(np.maximum(np.log(T / (K * n)), 0) / n)
                else: idx = klucb_index(ph, n, t)
                a = idx.argmax(1)
            n[rows, a] += 1; s[rows, a] += U[t - 1] < mus[a]; reg += mus.max() - mus[a]
        out[name] = reg.mean()
    lr = sum((mus.max() - m) / kl(m, mus.max()) for m in mus[1:]) * np.log(T)
    return out, lr
t31_kl, t31_lr = t31_klucb_checks()
print("mean regret over 20 runs at T = 20,000: " + ", ".join("%s %.1f" % kv for kv in t31_kl.items()) + "; Lai-Robbins asymptote sum Delta/kl * log T = %.1f" % t31_lr)
```

| 20,000 rounds, mean of 20 runs | regret |
|---|---:|
| UCB1 | 444.2 |
| MOSS | 150.6 |
| KL-UCB | 87.2 |
| Lai-Robbins expression $\sum_a\Delta_a\log T/\mathrm{kl}(\mu_a,\mu^\ast)$ | 132.0 |

KL-UCB lies *below* the lower bound. Is this a contradiction? No. The bound is a statement about the limit $T\to\infty$. At this horizon the lower-order terms are negative and still matter.

One warning belongs to all optimized algorithms. Fan and Glynn (2021) show that rules which reach the Lai-Robbins constant have a regret distribution with a very heavy tail: rarely, but not rarely enough, the best arm is unlucky at the start and is then neglected for a very long time. More exploration than "optimal" buys protection against that. We saw this in our comparison, in the last column of the output.

### Why Thompson sampling works: the information ratio

Russo and Van Roy (2016) explain Thompson sampling with a balance sheet. Each round costs regret and brings information about which arm is the best. The information is limited. So if every euro of regret buys enough information, the total regret is limited too.

To write this down, we take the Bayesian view: the instance itself is drawn from a known prior, and we average over it. Let $A^\ast$ be the best arm, which is random for us. The **entropy** $H(A^\ast)=-\sum_aP(A^\ast=a)\log P(A^\ast=a)$ measures how uncertain we are about it. With $K$ arms it is at most $\log K$. In round $t$, let $\Delta_t$ be the expected regret given the history, and let $I_t$ be the **mutual information** between $A^\ast$ and what we see in this round, that is, the expected decrease of the entropy of $A^\ast$. The *information ratio* is

```math
\Gamma_t=\frac{\Delta_t^2}{I_t},
```

the squared regret paid per unit of information.

**Theorem.** If $\Gamma_t\le\Gamma$ in all rounds, then $\mathbb E\big[\sum_{t\le T}\Delta_t\big]\le\sqrt{\Gamma\thinspace H(A^\ast)\thinspace T}$.

*Proof.* By definition $\Delta_t=\sqrt{\Gamma_tI_t}\le\sqrt{\Gamma}\sqrt{I_t}$. The sum of $T$ square roots is at most $\sqrt T$ times the root of the sum (Cauchy-Schwarz). So $\mathbb E\sum_t\Delta_t\le\sqrt{\Gamma T\thinspace\mathbb E\sum_tI_t}$. The information of all rounds together is the total decrease of the entropy of $A^\ast$. It cannot be larger than the entropy at the start, $H(A^\ast)$. $\square$

**Why the ratio is at most $`K/2`$ for Thompson sampling.** Let $\alpha_a$ be the present probability that $a$ is the best arm. By probability matching, it is also the probability that we play $a$. Let $d_a$ be the difference between the expected reward of $a$ in the case that $a$ is the best arm, and its expected reward without this knowledge. The best arm earns on average $\sum_a\alpha_a\mathbb E[r\mid a,A^\ast=a]$, and we earn $\sum_a\alpha_a\mathbb E[r\mid a]$. So the regret is $\Delta_t=\sum_a\alpha_ad_a$.

Now the information. When we play $a$ (probability $\alpha_a$), the answer tells us something about every candidate for $A^\ast$. Keep only the part about the candidate $a$ itself (weight $\alpha_a$ again). By Pinsker's inequality its divergence is at least $2d_a^2$. So $I_t\ge2\sum_a\alpha_a^2d_a^2$. Finally, Cauchy-Schwarz with $K$ terms:

```math
\Delta_t^2=\Big(\sum_a\alpha_ad_a\Big)^2\le K\sum_a\alpha_a^2d_a^2\le\frac K2I_t .\qquad\square
```

So the Bayesian regret of Thompson sampling is at most $\sqrt{\frac12KT\log K}$. If the prior knows more, the entropy is smaller, and so is the bound. For linear bandits, Russo and Van Roy get $d/2$ in place of $K/2$.

The balance sheet also shows where Thompson sampling is wasteful. It never plays an arm that surely is not the best, even if this arm would tell us everything. Imagine a button that earns nothing but reveals which offer is the best one. Thompson sampling never presses it. *Information-directed sampling* (Russo and Van Roy, 2018) chooses the probabilities that make the information ratio itself as small as possible, and it presses the button.

These are statements averaged over the prior. Without a prior, for each fixed instance, Kaufmann, Korda and Munos (2012) and Agrawal and Goyal (2013) proved that Thompson sampling reaches the Lai-Robbins constant for yes-or-no rewards. The latter also give a worst-case bound of the order $\sqrt{KT\log T}$.

```python
# Thompson sampling: the information ratio of a two-armed Beta-Bernoulli posterior, and Bayesian regret against
# the Russo-Van Roy bound sqrt(K T log(K) / 2).
import numpy as np
from math import lgamma
def t31_information_ratio(a1, b1, a2, b2, n=4000):
    x = (np.arange(n) + 0.5) / n
    def beta_pdf(a, b): return np.exp((a - 1) * np.log(x) + (b - 1) * np.log(1 - x) + lgamma(a + b) - lgamma(a) - lgamma(b)) / n
    f1, f2 = beta_pdf(a1, b1), beta_pdf(a2, b2); F2 = np.cumsum(f2) - f2 / 2; F1 = np.cumsum(f1) - f1 / 2
    p1 = (f1 * F2).sum(); p2 = 1 - p1                           # P(arm 1 is best), P(arm 2 is best)
    if min(p1, p2) < 1e-4: return None                          # nearly certain posteriors: ratio is 0/0
    m1, m2 = (f1 * x).sum(), (f2 * x).sum()
    e1_best1 = (f1 * x * F2).sum() / p1; e2_best2 = (f2 * x * F1).sum() / p2        # E[theta_i | i is best]
    e1_best2 = (m1 - p1 * e1_best1) / p2; e2_best1 = (m2 - p2 * e2_best2) / p1      # E[theta_i | other is best]
    regret = p1 * e1_best1 + p2 * e2_best2 - (p1 * m1 + p2 * m2)                      # TS plays arm i w.p. p_i
    kl = lambda p, q: p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
    info = p1 * (p1 * kl(e1_best1, m1) + p2 * kl(e1_best2, m1)) + p2 * (p1 * kl(e2_best1, m2) + p2 * kl(e2_best2, m2))
    return regret ** 2 / info
def t31_ts_checks():
    r = np.random.default_rng(3102)
    ratios = [x for x in (t31_information_ratio(*(1 + r.integers(0, 30, 4))) for _ in range(200)) if x is not None]
    K, T, M = 5, 1000, 4000
    theta = r.random((M, K)); a = np.ones((M, K)); b = np.ones((M, K)); reg = np.zeros(M); rows = np.arange(M)
    for t in range(T):
        arm = r.beta(a, b).argmax(1); y = r.random(M) < theta[rows, arm]
        a[rows, arm] += y; b[rows, arm] += 1 - y; reg += theta.max(1) - theta[rows, arm]
    return max(ratios), len(ratios), reg.mean(), reg.std() / np.sqrt(M), np.sqrt(0.5 * K * T * np.log(K))
t31_gmax, t31_nvalid, t31_breg, t31_bse, t31_bound = t31_ts_checks()
print("largest information ratio of Thompson sampling over %d two-armed posteriors: %.3f (bound K/2 = 1)" % (t31_nvalid, t31_gmax))
print("Bayesian regret of Thompson sampling, K=5, T=1000, uniform prior: %.1f +- %.1f; bound sqrt(K T log K / 2) = %.1f" % (t31_breg, t31_bse, t31_bound))
assert t31_gmax <= 1.0 and t31_breg < t31_bound
```

For 173 pairs of Beta posteriors, the laboratory calculates the ratio exactly by numerical integration (27 more are so certain that it would be 0/0). The largest value is 0.492, about half of the bound $K/2=1$. In 4,000 problems with five arms and 1,000 rounds, the Bayesian regret is $16.9\pm0.2$, and the bound is 63.4.

### The Bayes-optimal bandit and the Gittins index

Thompson sampling uses the belief, but it does not plan. What would a perfect planner do? Let future rewards be discounted by $\gamma$ and let the arms have a prior. Then the problem is a decision process whose state is our *knowledge*: the vector of all posteriors. If we pull an arm, its two counters change in a way whose probabilities we can calculate. This is a belief state as in Chapter 27, where a coin with unknown bias was guessed, and the whole is called a *Bayes-adaptive* MDP (Chapter 32). In principle we can solve it by dynamic programming. But the number of states is the *product* of the numbers for the single arms. Beyond two or three arms this is hopeless.

**Gittins' theorem** (Gittins, 1979) says that we need not solve it jointly. Each arm gets a number that depends only on its own state $x$, and playing the arm with the largest number is optimal. The number is

```math
\nu(x)=\sup_{\tau\ge1}\frac{\mathbb E\big[\sum_{t< \tau}\gamma^tr_t\mid x\big]}{\mathbb E\big[\sum_{t< \tau}\gamma^t\mid x\big]} .
```

Here $\tau$ is a **stopping time**, a rule that decides after each reward whether to go on with this arm. The denominator is the discounted time that we spend on it. So the index is the best reward *per unit of discounted time* that this arm can offer, if we may leave it whenever we like. "sup" is the best value over all such rules.

*By hand.* An offer is either perfect (always 1) or useless (always 0), each with probability 1/2, and $\gamma=0.8$. The best rule is obvious: try once, stop if it fails, and stay forever if it works. The discounted reward is $\frac12\cdot\frac1{1-0.8}=2.5$. The discounted time is $1+\frac12\cdot\frac{0.8}{1-0.8}=3$. The index is $2.5/3=0.833$. The offer is worth 0.5 on average, but trying it is as attractive as a sure offer of 0.833. The difference is the value of the information.

There is a second reading, which gives an algorithm. Suppose that instead of the arm we can have a fixed payment $\lambda$ per round. For small $\lambda$ we prefer to try the arm at least once, for large $\lambda$ we take the payment at once. The index is the $\lambda$ at which we are indifferent. This is called *calibration*. For each $\lambda$ we solve a small decision problem with one arm: continue, or take $\lambda/(1-\gamma)$ forever.

*Why does it work?* The proof idea of Weber (1992) is a game with a fee. Whoever pulls an arm pays a fee per round. The fee of an arm is set to its index, the largest fee at which a player would still just agree to play. When the arm becomes better, the fee stays. When it becomes so bad that the player would leave, the fee is lowered until he just stays. In this game, playing one arm brings zero profit on average. So over all arms no policy can make a profit, and the reward of a policy is at most the fees it pays. The policy that always plays the arm with the highest fee has two properties. It never abandons an arm in the middle of a good phase, so it earns exactly its fees. And since the fees of each arm only fall, it pays the high fees first, when they are discounted least. So it pays the largest possible discounted total, and nobody can earn more.

The conditions are essential: independent arms, arms that change only when they are played, geometric discounting and an infinite horizon. With a fixed end, an arm is less worth exploring near the end, and no index is exact. If arms change while they rest (*restless bandits*), one uses Whittle's index, which is a heuristic. If arms are correlated, one arm teaches about the others, and single numbers cannot express this. This is one reason why Thompson sampling and UCB are used instead. The other is that they need no exact prior.

```python
# The Gittins index for Beta-Bernoulli arms by calibration, checked against Bayes-optimal dynamic programming,
# and the Bayes-discounted reward of Gittins, Thompson sampling and greedy play.
import numpy as np
from functools import lru_cache
def t31_gittins_checks():
    g, N = 0.8, 60                                               # discount; truncation depth of the one-arm problem
    lam = np.linspace(0, 1, 2001)                                 # retirement rewards per step
    # One-arm retirement problem: V(a, b; lam) = max(lam / (1-g), p (1 + g V(a+1, b)) + (1-p) g V(a, b+1)).
    index = {}; nxt = None
    for n in range(N, -1, -1):                                   # n = number of pulls so far; a = 1 + successes
        a = np.arange(1, n + 2)[:, None]; b = (n + 2 - a); p = a / (a + b)
        if nxt is None: cont = np.maximum(lam, p) / (1 - g)      # beyond the truncation: act myopically forever
        else: cont = p * (1 + g * nxt[1:]) + (1 - p) * g * nxt[:-1]
        V = np.maximum(lam / (1 - g), cont)
        for i, ai in enumerate(a[:, 0]):                         # index = smallest lam at which retiring is optimal
            index[(int(ai), int(n + 2 - ai))] = lam[np.argmax(lam / (1 - g) >= cont[i] - 1e-12)]
        nxt = V
    # Bayes-optimal play of two arms by dynamic programming over both posteriors, truncated at 40 total pulls.
    Dmax = 40
    @lru_cache(maxsize=None)
    def W(a1, b1, a2, b2):
        p1, p2 = a1 / (a1 + b1), a2 / (a2 + b2)
        if a1 + b1 + a2 + b2 - 4 >= Dmax: return max(p1, p2) / (1 - g)
        q1 = p1 * (1 + g * W(a1 + 1, b1, a2, b2)) + (1 - p1) * g * W(a1, b1 + 1, a2, b2)
        q2 = p2 * (1 + g * W(a1, b1, a2 + 1, b2)) + (1 - p2) * g * W(a1, b1, a2, b2 + 1)
        return max(q1, q2)
    agree = total = 0
    for n1 in range(0, 9):
        for n2 in range(0, 9 - n1):
            for s1 in range(n1 + 1):
                for s2 in range(n2 + 1):
                    a1, b1, a2, b2 = 1 + s1, 1 + n1 - s1, 1 + s2, 1 + n2 - s2
                    if abs(index[(a1, b1)] - index[(a2, b2)]) < 2e-3: continue      # within grid resolution
                    p1, p2 = a1 / (a1 + b1), a2 / (a2 + b2)
                    q1 = p1 * (1 + g * W(a1 + 1, b1, a2, b2)) + (1 - p1) * g * W(a1, b1 + 1, a2, b2)
                    q2 = p2 * (1 + g * W(a1, b1, a2 + 1, b2)) + (1 - p2) * g * W(a1, b1, a2, b2 + 1)
                    total += 1; agree += (q1 > q2) == (index[(a1, b1)] > index[(a2, b2)])
    # Bayes-discounted reward from the uniform prior: one known arm (mean 0.6) against one unknown arm.
    r = np.random.default_rng(3103); M, H = 200000, 40
    theta = r.random(M); a = np.ones(M); b = np.ones(M); val = {"Gittins": 0.0, "Thompson": 0.0, "greedy": 0.0}
    ginv = np.array([[index.get((int(x), int(y)), 0.0) for y in range(1, 62)] for x in range(1, 62)])
    for name in val:
        a[:] = 1; b[:] = 1; tot = np.zeros(M); U = np.random.default_rng(3104).random((H, M))
        for t in range(H):
            if name == "Gittins": pull = ginv[a.astype(int) - 1, b.astype(int) - 1] > 0.6
            elif name == "Thompson": pull = r.beta(a, b) > 0.6
            else: pull = a / (a + b) > 0.6
            y = U[t] < theta
            tot += g ** t * np.where(pull, y, 0.6); a += pull & y; b += pull & ~y
        val[name] = tot.mean()
    return index[(1, 1)], index[(2, 1)], index[(1, 2)], agree, total, val
t31_g11, t31_g21, t31_g12, t31_agree, t31_tot, t31_val = t31_gittins_checks()
print("Gittins indices at discount 0.8: Beta(1,1) %.4f, Beta(2,1) %.4f, Beta(1,2) %.4f (posterior means 0.5, 0.667, 0.333)" % (t31_g11, t31_g21, t31_g12))
print("index policy agrees with two-armed Bayes-optimal DP in %d of %d posterior pairs" % (t31_agree, t31_tot))
print("known arm 0.6 vs unknown Beta(1,1) arm, Bayes-discounted reward over 40 steps: " + ", ".join("%s %.4f" % kv for kv in t31_val.items()))
assert t31_agree == t31_tot and t31_g11 > 0.5
```

| posterior | mean | Gittins index for $\gamma=0.8$ |
|---|---:|---:|
| Beta(1, 1) | 0.5 | 0.6415 |
| Beta(2, 1) | 0.667 | 0.7600 |
| Beta(1, 2) | 0.333 | 0.4430 |

The laboratory also solves the joint problem for two arms, cut off after 40 pulls. In all 478 pairs of posteriors with up to eight pulls whose indices differ by more than the grid, the joint solution chooses the arm with the larger index. The last lines compare rules when a sure offer of 0.6 competes with an unknown one, over 40 discounted rounds. The index policy earns 3.0973. The greedy rule earns 2.9996: it never tries the unknown offer, because 0.5 is less than 0.6. Thompson sampling earns 2.9857, less than greedy. It explores as if there were an unlimited future, but with $\gamma=0.8$ only about five rounds count.

### Best-arm identification

Now the rewards during the search do not count. We want to name the best arm, be wrong with probability at most $\delta$, and use as few pulls as possible. Examples are a test before a launch, the choice of a hyperparameter, or the choice of a model on a paid benchmark.

**The lower bound.** As with Lai and Robbins, we must collect evidence against every world in which another arm is the best. Let $\mathrm{Alt}(\mu)$ be the set of these worlds $\lambda$. We may choose which share $w_a$ of the pulls goes to arm $a$. One pull then brings on average $\sum_aw_a\mathrm{KL}(\mu_a,\lambda_a)$ units of evidence against $\lambda$. The most dangerous world is the one with the least evidence, and we choose the shares to make this minimum as large as possible:

```math
T^\ast(\mu)^{-1}=\sup_{w\in\Delta_K}\ \inf_{\lambda\in\mathrm{Alt}(\mu)}\ \sum_aw_a\thinspace\mathrm{KL}(\mu_a,\lambda_a).
```

($\Delta_K$ is the set of all shares that sum to 1.) To be wrong with probability at most $\delta$ in both worlds one needs $\mathrm{kl}(\delta,1-\delta)\approx\log(1/\delta)$ units, by the same step 3 as in the proof above. So $\mathbb E_\mu[\tau]\ge T^\ast(\mu)\thinspace\mathrm{kl}(\delta,1-\delta)$ for the number $\tau$ of pulls. This is the theorem of Garivier and Kaufmann (2016). Their method **track-and-stop** estimates the best shares from the present data, pulls the arms in these shares, and stops when the evidence against every alternative exceeds a threshold of the order $\log(1/\delta)$. It reaches the bound as $\delta\to0$.

*By hand, two normal arms* with the same variance $\sigma^2$ and the gap $\Delta$. The divergence between two normal distributions whose means differ by $x$ is $x^2/(2\sigma^2)$. The nearest world without a winner moves both means to a common point $m$. With the shares $w$ and $1-w$ the evidence is $\frac{w(\mu_1-m)^2+(1-w)(\mu_2-m)^2}{2\sigma^2}$. The best $m$ is the weighted average, and this gives $\frac{w(1-w)\Delta^2}{2\sigma^2}$. It is largest at $w=\frac12$, with the value $\frac{\Delta^2}{8\sigma^2}$. So $T^\ast=8\sigma^2/\Delta^2$, and equal shares are best. With $\sigma=1$, $\Delta=0.5$ and $\delta=0.01$ we need at least $32\cdot4.50=144$ pulls.

```python
# Best-arm identification with fixed confidence: two Gaussian arms, uniform sampling and a GLR stopping rule,
# against the lower bound E[tau] >= T* kl(delta, 1 - delta) with T* = 8 sigma^2 / Delta^2.
import numpy as np
def t31_bai_checks():
    r = np.random.default_rng(3105); mu = np.array([0.5, 0.0]); sigma, M = 1.0, 2000
    Tstar = 8 * sigma ** 2 / (mu[0] - mu[1]) ** 2
    kl = lambda d: d * np.log(d / (1 - d)) + (1 - d) * np.log((1 - d) / d)
    out = []
    for delta in (0.1, 0.01, 0.001):
        taus, errs = [], 0
        for rep in range(M):
            s = np.zeros(2); n = 0
            while True:
                s += mu + sigma * r.normal(size=2); n += 1               # one sample of each arm per round
                diff = (s[0] - s[1]) / n
                Z = n * diff ** 2 / (4 * sigma ** 2)                     # generalized likelihood ratio statistic
                if Z > np.log((1 + np.log(2 * n)) / delta): break        # stopping threshold
            taus.append(2 * n); errs += diff < 0
        lb = Tstar * kl(delta)
        out.append((delta, np.mean(taus), lb, errs / M))
    return Tstar, out
t31_Tstar, t31_bai = t31_bai_checks()
for delta, tau, lb, err in t31_bai:
    print("delta %.3f: mean samples %.0f, lower bound T* kl(delta, 1-delta) = %.0f (ratio %.2f), error rate %.4f" % (delta, tau, lb, tau / lb, err))
```

| $\delta$ | mean number of pulls | lower bound | ratio | share of errors |
|---:|---:|---:|---:|---:|
| 0.1 | 117 | 56 | 2.08 | 0.0045 |
| 0.01 | 201 | 144 | 1.40 | 0.0005 |
| 0.001 | 269 | 221 | 1.22 | 0 |

The rule alternates between the arms and stops when the *likelihood ratio* statistic $n\hat\Delta^2/(4\sigma^2)$ exceeds $\log((1+\log2n)/\delta)$. This statistic compares how well the data fit "arm 1 and arm 2 as observed" and "both equal". The ratio to the lower bound falls towards 1 as $\delta$ becomes smaller. The errors are far below $\delta$: the threshold is cautious.

**Other forms.** With a *fixed budget* we have a fixed number of pulls and want the smallest error. Kaufmann, Cappé and Garivier (2016) show that the two forms can have different difficulty. A simple method for a fixed budget is **successive halving**: divide the budget into phases, pull all remaining arms equally often in a phase, and drop the worse half. With 16 arms and 640 pulls there are four phases of 160: 10 pulls for each of 16 arms, 20 for 8, 40 for 4, 80 for 2. *Hyperband* (Li et al., 2018) applies it to hyperparameters, where a pull means training a configuration a little longer.

**Regret and identification are in conflict.** A rule with logarithmic regret pulls bad arms so rarely that it cannot be certain quickly, and a rule that identifies quickly keeps pulling the second best arm and pays for it. So say in an interview which of the two is wanted, before you name an algorithm.

### Linear bandits: the proof behind $d\sqrt T$

The regret bound of LinUCB has two parts. One is statistical: the true vector stays in the ellipsoid at all times. The other is pure geometry: one cannot be surprised often in $d$ dimensions.

**The confidence set** (Abbasi-Yadkori, Pál and Szepesvári, 2011). Let the noise be $\sigma$-sub-Gaussian, $\Vert\theta\Vert\le S$, and $V_t=\lambda I+\sum_{s\le t}x_sx_s^\top$, where $x_s$ is the feature vector chosen in round $s$. (We called this matrix $A_t$ before.) With probability at least $1-\delta$, for all $t$ at once,

```math
\Vert\hat\theta_t-\theta\Vert_{V_t}\le\beta_t=\sigma\sqrt{2\log(1/\delta)+\log\frac{\det V_t}{\det\lambda I}}+\sqrt\lambda S .
```

The full proof needs a tool for processes in time, and we only give the idea. The error of ridge regression comes from the noise vector $\sum_sx_s\varepsilon_s$ and from the penalty, which produces the last term. For a fixed direction $v$, the quantity $\exp\big(\frac1\sigma v^\top\sum_sx_s\varepsilon_s-\frac12\sum_s(v^\top x_s)^2\big)$ has a mean of at most 1 at every time, because in each round the second term pays for the first, whatever the algorithm chooses. Average this over a normal distribution of directions $v$. The average has a closed form that contains the determinant, and its mean is still at most 1. A nonnegative process of this kind (a *supermartingale*) exceeds $1/\delta$ at *some* time with a probability of at most $\delta$. This is why no union bound over the time is needed.

**The elliptical potential lemma.** For any sequence of vectors with $\Vert x_t\Vert\le1$,

```math
\sum_{t=1}^T\min\big(1,\Vert x_t\Vert^2_{V_{t-1}^{-1}}\big)\le2\log\frac{\det V_T}{\det\lambda I}\le2d\log\Big(1+\frac T{d\lambda}\Big).
```

In words: the squared widths add up to only a logarithm. *By hand in one dimension* with $x_t=1$ and $\lambda=1$: $V_{t-1}=t$, so the widths are $\frac1t$, and their sum is about $\log T$. The lemma says that nothing worse can happen in $d$ dimensions, apart from the factor $d$.

*Proof.* The determinant of $V_t$ is the product of its eigenvalues, a measure of the total knowledge. How does it grow? Write $V_t=V_{t-1}+x_tx_t^\top=V_{t-1}^{1/2}(I+zz^\top)V_{t-1}^{1/2}$ with $z=V_{t-1}^{-1/2}x_t$. The matrix $I+zz^\top$ stretches the direction $z$ by $1+\Vert z\Vert^2$ and leaves the others alone. So $\det V_t=\det V_{t-1}\thinspace(1+u_t)$ with $u_t=\Vert z\Vert^2=\Vert x_t\Vert^2_{V_{t-1}^{-1}}$. Taking logarithms and adding, $\sum_t\log(1+u_t)=\log\frac{\det V_T}{\det\lambda I}$. And $\min(1,u)\le2\log(1+u)$ for $u\ge0$ (Exercise 31.6). This is the first inequality.

For the second, the product of $d$ eigenvalues is at most the $d$-th power of their mean. Their sum, the trace, is $d\lambda+\sum_t\Vert x_t\Vert^2\le d\lambda+T$. So $\det V_T\le(\lambda+T/d)^d$. Divide by $\lambda^d$. $\square$

**The regret.** Suppose the true vector lies in the ellipsoid in all rounds. Let $x_t$ be the chosen vector and $`x_t^*`$ the best one. Optimism means that the index of $x_t$ is at least the index of $`x_t^*`$, which is at least its true value. So the regret of the round is at most the index of $x_t$ minus its true value. That is at most twice the bonus, as with UCB1: $\rho_t\le2\beta_{t-1}\Vert x_t\Vert_{V_{t-1}^{-1}}$. If the mean rewards lie in $[-1,1]$, also $\rho_t\le2$. So $\rho_t\le2\beta_T\min(1,\Vert x_t\Vert_{V_{t-1}^{-1}})$ when $\beta_T\ge1$. By Cauchy-Schwarz the sum is at most $\sqrt T$ times the root of the sum of squares, and the lemma bounds the squares:

```math
\mathcal R_T\le\sqrt{T\sum_t\rho_t^2}\le2\beta_T\sqrt{2dT\log(1+T/(d\lambda))}=O\big(d\sqrt T\log T\big).
```

One factor $\sqrt d$ comes from $\beta_T$, the other from the lemma. The number of actions never appears. Dani, Hayes and Kakade (2008) proved that $d\sqrt T$ cannot be improved in general. The logarithm of the determinant is the *information gain* of the design. The same quantity governs bandits with Gaussian processes (GP-UCB; Srinivas et al., 2010; Chapter 55).

```python
# Linear bandits: the elliptical potential lemma and LinUCB's regret against its bound.
import numpy as np
def t31_linear_checks():
    r = np.random.default_rng(3106); d, K, T, lam, sig, delta = 5, 20, 5000, 1.0, 0.1, 0.05
    theta = r.normal(size=d); theta /= np.linalg.norm(theta); S = 1.0
    V = lam * np.eye(d); b = np.zeros(d); logdet0 = d * np.log(lam)
    pot = 0.0; reg = 0.0; maxdet_err = 0.0
    for t in range(T):
        X = r.normal(size=(K, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)    # unit-norm actions
        Vinv = np.linalg.inv(V); th = Vinv @ b
        beta = sig * np.sqrt(2 * np.log(1 / delta) + np.linalg.slogdet(V)[1] - logdet0) + np.sqrt(lam) * S
        width = np.sqrt(np.einsum('ij,jk,ik->i', X, Vinv, X))
        a = int(np.argmax(X @ th + beta * width)); x = X[a]
        u = x @ Vinv @ x; pot += min(1.0, u)
        ld_before = np.linalg.slogdet(V)[1]; V += np.outer(x, x)
        maxdet_err = max(maxdet_err, abs(np.linalg.slogdet(V)[1] - ld_before - np.log(1 + u)))    # matrix determinant lemma
        b += x * (x @ theta + sig * r.normal()); reg += (X @ theta).max() - x @ theta
    pot_bound = 2 * d * np.log(1 + T / (d * lam))
    reg_bound = 2 * beta * np.sqrt(T * pot_bound)
    return maxdet_err, pot, pot_bound, reg, reg_bound
t31_de, t31_pot, t31_potb, t31_reg, t31_regb = t31_linear_checks()
print("determinant identity error %.1e; elliptical potential sum %.1f <= 2 d log(1 + T/(d lambda)) = %.1f" % (t31_de, t31_pot, t31_potb))
print("LinUCB regret over 5,000 rounds %.1f <= bound 2 beta_T sqrt(T * potential bound) = %.1f" % (t31_reg, t31_regb))
assert t31_de < 1e-9 and t31_pot <= t31_potb and t31_reg <= t31_regb
```

In dimension 5 with 20 random actions per round, the determinant identity holds up to rounding errors. The sum of the squared widths is 35.4, and the lemma allows 69.1. The regret after 5,000 rounds is 2.2, and the bound says 1,908.6. So the bound is valid and almost a thousand times too large here. It covers the worst sequences of actions, and we have friendly random ones, for which, as we saw, even a greedy rule learns.

**Is Thompson sampling as good here?** Averaged over a prior, yes. For a fixed vector, the known proofs need a posterior that is artificially widened, and they give $d^{3/2}\sqrt T$ (Agrawal and Goyal, 2013b). Hamidi and Bayati (2020) show that this widening is really needed in the worst case. Gopalan (December 2026, preprint) reports related random rules that reach $d\sqrt T$ with one call of a linear optimizer per round.

### Contextual bandits by reduction to regression, and online convex optimization

LinUCB needs a linear model. What if we want to use a neural network or a forest of trees? Two families of methods exist.

**EXP4** treats each possible rule as an expert and has a regret of the order $\sqrt{KT\log N}$ for $N$ rules. But it stores one weight per rule. For all networks of a given size this is impossible. **Oracle-efficient** methods therefore use a supervised learner as a tool ("oracle") that they may call. The simplest is $\epsilon$-greedy on the predictions, with $\epsilon_t$ falling like $t^{-1/3}$. Its regret is of the order $T^{2/3}$, like that of explore-then-commit and for the same reason: the exploration ignores what is known.

**SquareCB** (Foster and Rakhlin, 2020) reaches the best rate with a small change. Let $\hat y_a$ be the predicted reward of action $a$ in the present context, and $\hat b$ the action with the best prediction. Play

```math
p(a)=\frac1{K+\gamma(\hat y_{\hat b}-\hat y_a)}\quad(a\ne\hat b),\qquad p(\hat b)=1-\sum_{a\ne\hat b}p(a).
```

This is called **inverse gap weighting**: an action is explored in inverse proportion to how much worse the model thinks it is. *By hand:* $K=3$, $\gamma=100$, predictions 0.50, 0.48 and 0.20. The second gets $1/(3+2)=0.2$, the third $1/(3+30)=0.03$, the first the remaining 0.77.

*Why this formula?* It makes sure that regret can only come from bad predictions. Let $f_a$ be the true mean rewards in this context, and $a^\ast$ the truly best action. The expected regret in this round is

```math
\sum_ap(a)(f_{a^\ast}-f_a)=\sum_ap(a)(\hat y_{\hat b}-\hat y_a)+\sum_ap(a)(\hat y_a-f_a)+(f_{a^\ast}-\hat y_{\hat b}).
```

*First sum:* what we knowingly give up. Let $h_a$ be the predicted gap of action $a$, the bracket in this sum. Each term with $a\ne\hat b$ is $\frac{h_a}{K+\gamma h_a}\le\frac1\gamma$, so the sum is at most $\frac{K-1}\gamma$. *Second sum:* we overestimated the actions we play. We use $x\le\frac\gamma2x^2+\frac1{2\gamma}$, which is true for every $x$ because $(\gamma x-1)^2\ge0$. *Third part:* we underestimated the best action. It equals $(f_{a^\ast}-\hat y_{a^\ast})-(\hat y_{\hat b}-\hat y_{a^\ast})$. Use the same trick with $\gamma p(a^\ast)$ in place of $\gamma$: the first bracket is at most $\frac{\gamma p(a^\ast)}2(f_{a^\ast}-\hat y_{a^\ast})^2+\frac1{2\gamma p(a^\ast)}$. And now the formula for $p$ pays off: $\frac1{p(a^\ast)}=K+\gamma h$, where $h$ is the predicted gap of $a^\ast$. So the last fraction is $\frac K{2\gamma}+\frac h2$, and the second bracket, which is $-h$, removes the gap. (If $a^\ast=\hat b$, then $p(a^\ast)\ge\frac1K$, and it is even simpler.) Together,

```math
\text{regret of the round}\le\frac{3K}{2\gamma}+\gamma\sum_ap(a)(\hat y_a-f_a)^2 .
```

An unlikely action may be badly predicted, but it was played with a probability that fits exactly. The sum on the right, added over the rounds, is what a good online regression keeps small. Call it $E_T$. With $\gamma=\sqrt{3KT/(2E_T)}$ the total regret is at most $\sqrt{6KTE_T}$, and thus of the order $\sqrt{KT}$ if $E_T$ grows slowly. This needs *realizability*: the true reward function must be among those the regression can represent. (Our constants come from this short derivation and are not those of the paper.) Simchi-Levi and Xu (2022) show that even an ordinary offline regression, called only about $\log T$ times, is enough.

**Online convex optimization** was derived above. The laboratory checks the bound of online gradient descent on 5,000 quadratic losses in the unit ball, together with a contextual bandit with 8 actions.

```python
# Contextual bandits by reduction to regression: inverse-gap weighting (SquareCB) against epsilon-greedy,
# and online gradient descent's regret bound.
import numpy as np
def t31_squarecb_checks():
    r = np.random.default_rng(3107); d, K, T = 6, 8, 20000
    W = r.normal(size=(K, d)) / np.sqrt(d)
    def run(rule, seed):
        rr = np.random.default_rng(seed); A = np.stack([np.eye(d)] * K); B = np.zeros((K, d)); reg = 0.0
        for t in range(1, T + 1):
            x = rr.normal(size=d); mean = 1 / (1 + np.exp(-W @ x))                 # reward probabilities
            yhat = np.array([np.linalg.solve(A[k], B[k]) @ x for k in range(K)])   # per-action ridge regression oracle
            best = int(np.argmax(yhat))
            if rule == "IGW":
                gam = np.sqrt(K * t)                                              # learning rate of order sqrt(K T)
                p = 1 / (K + gam * (yhat[best] - yhat)); p[best] = 0; p[best] = 1 - p.sum()
            else:
                eps = min(1.0, (K / t) ** (1 / 3)); p = np.full(K, eps / K); p[best] += 1 - eps
            a = rr.choice(K, p=p); y = float(rr.random() < mean[a])
            A[a] += np.outer(x, x); B[a] += y * x; reg += mean.max() - mean[a]
        return reg
    return {rule: np.mean([run(rule, s) for s in range(3)]) for rule in ("IGW", "eps-greedy t^(-1/3)")}
def t31_ogd_checks():
    r = np.random.default_rng(3108); T, d, Dn, G = 5000, 3, 2.0, 2.0          # ball of radius 1 (diameter 2), |grad| <= 2
    zs = r.normal(size=(T, d)); zs /= np.maximum(1, np.linalg.norm(zs, axis=1, keepdims=True))
    eta = Dn / (G * np.sqrt(T)); w = np.zeros(d); loss = 0.0
    for z in zs:                                                                 # losses f_t(w) = |w - z_t|^2
        loss += ((w - z) ** 2).sum(); w = w - eta * 2 * (w - z)
        nw = np.linalg.norm(w); w = w / max(1.0, nw)                             # projection onto the unit ball
    wstar = zs.mean(0); wstar /= max(1.0, np.linalg.norm(wstar)); best = ((zs - wstar) ** 2).sum()
    return loss - best, Dn * G * np.sqrt(T)
t31_cb = t31_squarecb_checks(); t31_ogd, t31_ogdb = t31_ogd_checks()
print("contextual bandit, 8 actions, 20,000 rounds, mean regret over 3 runs: " + ", ".join("%s %.0f" % kv for kv in t31_cb.items()))
print("online gradient descent regret %.1f <= D G sqrt(T) = %.1f" % (t31_ogd, t31_ogdb))
assert t31_ogd <= t31_ogdb
```

| laboratory | result | comparison |
|---|---:|---:|
| inverse gap weighting, regret after 20,000 rounds | 907 | 1,183 with $\epsilon_t=(K/t)^{1/3}$ |
| online gradient descent, regret | 60.5 | bound $DG\sqrt T=282.8$ |

The rewards in the bandit follow a logistic curve, and the regression is linear, so the model is slightly wrong. The comparison rests on three runs and one setting per rule. It shows that the method works with a wrong model here, not that it always wins.

### Exploration in MDPs: lower bounds and optimistic algorithms

Consider episodes of $H$ steps in a process with $S$ states and $A$ actions, and let $T$ be the total number of steps. Before all else, how hard is it at least? Hide a difficult bandit with $A$ arms in each of the $S$ states. There are $T/H$ episodes, and each mistake can cost the reward of a whole episode, up to $H$. The worst case of a bandit with $SA$ arms and $T/H$ rounds, multiplied by $H$, is $H\sqrt{SA\cdot T/H}=\sqrt{HSAT}$. This is a sketch, but the order is the established lower bound. If the transition probabilities may be different at every stage of the episode, there are $HS$ hidden bandits, and it becomes $\sqrt{H^2SAT}$. Three families of algorithms come near it.

**Optimism.** Estimate the model from counts, add to each reward a bonus that covers the uncertainty, and plan with dynamic programming. The bonus travels backwards through the values, so the plan heads for unknown regions. *UCB-VI* (Azar, Osband and Munos, 2017) uses bonuses that take the variance of the next value into account. Its regret is $\tilde O(\sqrt{HSAT}+H^2S^2A+H\sqrt T)$, which matches the lower bound when $T\ge H^3S^3A$ and $SA\ge H$. *UCRL2* (Jaksch, Ortner and Auer, 2010) is the earlier version for problems without episodes, with a regret of the order $DS\sqrt{AT}$. Here $D$ is the *diameter*, the time one needs to get from any state to any other. Q-learning without a model can also be optimistic: with a UCB bonus and the step size $\frac{H+1}{H+n}$ it has $\tilde O(\sqrt{H^3SAT})$ (Jin et al., 2018), in the setting with stage-dependent transitions, a factor $\sqrt H$ above the lower bound. The step size is larger than $\frac1n$ so that the later, better targets count more.

**Posterior sampling.** *PSRL* (Osband, Russo and Van Roy, 2013) draws a whole world from the posterior at the start of each episode and follows the best plan for it until the end. This is Thompson sampling for decision processes. Its expected regret is $\tilde O(\tau S\sqrt{AT})$ for episodes of length $\tau$. Drawing once per episode and not once per step is essential, because only then does the agent carry out a complete plan.

**Many states.** In a *linear* MDP, rewards and transition probabilities are linear in $d$ known features. An optimistic least-squares value iteration (LSVI-UCB; Jin et al., 2020) then has a regret of the order $\sqrt T$ that does not depend on the number of states. Foster et al. (2021) introduce the *decision-estimation coefficient*, a number that measures how much estimation error a decision problem forces us to pay. They prove that it is both necessary and sufficient for learning from few samples, for bandits and for reinforcement learning in one frame.

Two practical lessons follow. The bonuses of the proofs are far too large, as with UCB1. Programs scale them down and lose the guarantee. And undirected exploration fails exactly where these methods succeed, when the reward requires a long sequence of unlikely actions.

The laboratory uses *RiverSwim*. Six states lie along a river. Swimming upstream works only with probability 0.35 per step, and at the upper end waits a large reward of 1. Drifting downstream is easy and brings 0.005.

```python
# Exploration in an episodic MDP (RiverSwim): epsilon-greedy Q-learning against optimistic value iteration
# with count-based bonuses (UCB-VI style), regret measured exactly against the optimal policy.
import numpy as np
def t31_riverswim_checks():
    S, A, H, Kep = 6, 2, 20, 3000
    P = np.zeros((S, A, S)); R = np.zeros((S, A))
    for s in range(S):
        P[s, 0, max(s - 1, 0)] = 1.0                                       # "left": drift with the current
        if s == 0: P[s, 1, 0], P[s, 1, 1] = 0.6, 0.4
        elif s == S - 1: P[s, 1, s], P[s, 1, s - 1] = 0.6, 0.4
        else: P[s, 1, s + 1], P[s, 1, s], P[s, 1, s - 1] = 0.35, 0.6, 0.05
    R[0, 0] = 0.005; R[S - 1, 1] = 1.0
    def evaluate(pi):                                                      # pi[h, s, a] -> value from state 0
        V = np.zeros(S)
        for h in reversed(range(H)): V = (pi[h] * (R + P @ V)).sum(1)
        return V[0]
    V = np.zeros(S); opt = np.zeros((H, S, A))
    for h in reversed(range(H)):
        Q = R + P @ V; opt[h] = np.eye(A)[Q.argmax(1)]; V = Q.max(1)
    vstar = evaluate(opt); out = {}
    for method, scale in (("eps-greedy Q-learning", 0), ("optimistic VI, theory bonus", 1.0), ("optimistic VI, bonus x 0.1", 0.1)):
        r = np.random.default_rng(3109); regret = 0.0; curve = []
        Qt = np.zeros((H + 1, S, A)); n = np.zeros((S, A)); cnt = np.zeros((S, A, S)); rs = np.zeros((S, A))
        for k in range(Kep):
            if scale:
                Ph = np.where(n[..., None] > 0, cnt / np.maximum(n, 1)[..., None], 1.0 / S)
                Rh = np.where(n > 0, rs / np.maximum(n, 1), 0.0)
                bonus = scale * H * np.sqrt(np.log(S * A * H * Kep / 0.1) / (2 * np.maximum(n, 1)))
                V = np.zeros(S); pi = np.zeros((H, S, A))
                for h in reversed(range(H)):
                    Q = np.minimum(Rh + Ph @ V + bonus, H - h); pi[h] = np.eye(A)[Q.argmax(1)]; V = Q.max(1)
            else:
                pi = np.stack([0.05 + 0.9 * np.eye(A)[Qt[h].argmax(1)] for h in range(H)])  # epsilon = 0.1
            regret += vstar - evaluate(pi)
            s = 0
            for h in range(H):
                a = r.choice(A, p=pi[h, s]); s2 = r.choice(S, p=P[s, a])
                if scale: n[s, a] += 1; cnt[s, a, s2] += 1; rs[s, a] += R[s, a]
                else:
                    n[s, a] += 1; alpha = (H + 1) / (H + n[s, a])                # step size of Jin et al. (2018)
                    Qt[h, s, a] += alpha * (R[s, a] + Qt[h + 1, s2].max() - Qt[h, s, a])
                s = s2
            if k + 1 in (300, 1000, 3000): curve.append(regret)
        out[method] = curve
    return vstar, out
t31_vstar, t31_rs = t31_riverswim_checks()
print("RiverSwim, horizon 20, optimal value %.3f; cumulative regret after 300 / 1,000 / 3,000 episodes:" % t31_vstar)
for k, v in t31_rs.items(): print("  %-28s %s" % (k, " / ".join("%.1f" % x for x in v)))
```

| regret after episodes | 300 | 1,000 | 3,000 |
|---|---:|---:|---:|
| Q-learning with $\epsilon=0.1$ | 891 | 2,971 | 8,914 |
| optimistic planning, bonus of the theory | 903 | 3,042 | 9,160 |
| optimistic planning, a tenth of the bonus | 217 | 275 | 332 |

The best plan earns 3.06 per episode. Q-learning loses almost all of it in each episode, for 3,000 episodes. Be fair to it, however: its table starts with zeros, and the program breaks ties in favour of the first action, which is "downstream". A table with high initial values would explore. The bonus of the theory is no better at this horizon, since after 3,000 episodes it is still larger than the rewards. With a tenth of it, the agent finds the upper end early, and the regret almost stops growing.

### Bandits and language models, 2024 to December 2026

Bandits and language models meet in four places. All statements in this section come from the abstracts of the papers. We did not repeat their experiments.

**Can a language model explore?** Give a model the text "there are five buttons" and the history of the game, and let it choose. Krishnamurthy et al. (2024) tried GPT-3.5, GPT-4 and Llama 2 with many prompts. Only one configuration explored satisfactorily: GPT-4 with written reasoning and a history that was summarized from outside as counts and averages. Nie et al. (2024) taught small models with examples from optimal algorithms and exceeded larger models. Harris and Slivkins (2025) separate the two jobs. For exploiting numerical data, all models they studied were worse than a simple linear regression. (Models with written reasoning were the most promising there, but often too slow or too expensive.) For exploring large sets of actions with a meaning, such as possible titles, they are useful, because they can propose good candidates. Chen and Hamada (December 2026) find that models represent the uncertainty of an arm internally but *avoid* it, and that this improves if the task is not phrased as earning a reward. A transformer that is trained from the start on many bandit problems, to predict the best arm from a history, behaves differently: it explores like posterior sampling (Lee et al., 2023; Chapter 30). Wang et al. (December 2026) tested 20 models on changing bandits. The best one matches a strong Bayesian baseline, yet all leading models are disturbed by outdated entries in their context.

**Let the algorithm explore and the model understand.** If a model is a poor gambler but a good reader, divide the work. Arumugam and Griffiths (2025) carry out posterior sampling step by step with a language model in the roles "describe what you believe", "draw a hypothesis" and "act on it". Xiang, Zhang and Qin (December 2026) let the model only write down the belief in a machine-readable form, and leave the drawing and planning to ordinary programs. This fits a simple experience: a call to a random generator is cheaper and more honest than asking a model to "be random".

**Exploration while collecting feedback.** For training with human feedback, one must decide which answers to show to people. Dwaracherla et al. (2024) choose pairs with double Thompson sampling and an uncertainty estimate, and report high performance with far fewer questions. *XPO* (Xie et al., 2024) adds an exploration bonus to online preference optimization with a change of one line and proves a guarantee.

**Choosing and judging models.** Which model should answer a request? This is a contextual bandit with costs, as in our example with the three models. Panda et al. (2025) start LinUCB from human preference data and handle the budget as a knapsack problem. For the question "which of these ten models is best on my task?", one needs best-arm identification. Lyu et al. (June 2026) compare models on the *same* questions, so that the difficulty of a question cancels, and drop the worst ones step by step. And to compare a new configuration with the old one from logs while looking at the result every day, Gao et al. (December 2026) combine doubly robust scores with confidence sequences.

**Post-bandit statistics** also moved in 2026. Wang, Chen and Lu (August 2026) derive the leading term of the bias for UCB1 and its relatives and find a trade-off: more exploration means less bias and more regret. Cuonzo et al. (December 2026) propose a version of Thompson sampling for clinical trials that compares a *finite* number of simulated future patients per arm. If the treatments are equally good, one simulated patient gives a balanced allocation. Infinitely many give ordinary Thompson sampling. With any finite number, they prove that the usual estimates are valid for large samples. Sahu and Wells (October 2026) treat reports about the *present* effect when rates drift, and show that they need continued exploration even of arms that are surely worse.

## Bandits in practice

### What a system must write down

The most valuable part of a bandit system is its log. For every decision store the context as it was at that moment, the set of allowed actions, the chosen action, its probability, the version of the rule, and an identifier under which the outcome arrives later. The probability must be the one with which the choice was *really* made, after all limits and rules. If a business filter removes an offer after the draw and another one is taken, the probability in the log is wrong.

For Thompson sampling there is no formula for the probability, but there are two simple ways. Calculate it numerically, as in the first program for the Beta posterior. Or simulate: draw 2,000 times, count how often each arm wins, lift all shares to a minimum (**floor**), and then *choose with these shares*. Then they are the true probabilities by construction, and it does not matter that they were estimated. The floor keeps later weights below a limit. With eight arms and a floor of 1 percent, no weight is larger than 100, and at most 7 percent of the traffic goes to arms that the bandit itself would not have chosen.

```python
# A small headline service: batches, late clicks, a floor, and an honest log.
import numpy as np

class Headlines:
    def __init__(self, K, prior=(1.0, 1.0), floor=0.01, seed=0):
        self.K, self.prior, self.floor = K, prior, floor
        self.rng = np.random.default_rng(seed)
        self.shown, self.clicked = np.zeros(K), np.zeros(K)
        self.log = []                             # one row per decision

    def propensities(self, draws=2000):
        """Chance that each headline has the largest draw, never below the floor."""
        a = self.prior[0] + self.clicked
        b = self.prior[1] + self.shown - self.clicked
        best = self.rng.beta(a, b, (draws, self.K)).argmax(1)
        p = np.bincount(best, minlength=self.K) / draws
        return self.floor + (1 - self.K * self.floor) * p

    def decide(self, m):
        """Choose for m readers with THESE probabilities, and write them down."""
        p = self.propensities()
        arms = self.rng.choice(self.K, m, p=p)
        first = len(self.log)
        self.log += [{"arm": a, "p": p.copy(), "click": None} for a in arms]
        return arms, range(first, first + m)

    def learn(self, row, click):
        """Called when the waiting time of a reader is over, click or not."""
        if self.log[row]["click"] is None:        # a repeated message changes nothing
            self.log[row]["click"] = click
            self.shown[self.log[row]["arm"]] += 1
            self.clicked[self.log[row]["arm"]] += click

def day(prior, seed, K=8, rounds=40, m=250, wait=2):
    """40 rounds of 250 readers; the result is known two rounds later."""
    world = np.random.default_rng(1000 + seed)
    rates = world.beta(20, 480, K)                # past headlines: about 4 percent
    svc, late, regret = Headlines(K, prior, seed=seed), [], 0.0
    for _ in range(rounds):
        arms, rows = svc.decide(m)
        regret += (rates.max() - rates[arms]).sum()
        late.append((rows, world.random(m) < rates[arms]))
        if len(late) > wait:
            for row, click in zip(*late.pop(0)):
                svc.learn(row, float(click))
    return svc, rates, regret, sum(c.sum() for _, c in late)

for name, prior in (("no knowledge, Beta(1, 1)", (1, 1)),
                    ("past headlines, Beta(20, 480)", (20, 480)),
                    ("too sure and wrong, Beta(200, 1800)", (200, 1800))):
    x = np.array([[day(prior, k, m=m)[2] for m in (25, 250)] for k in range(60)])
    print("%-36s lost clicks: 1,000 readers %.1f +- %.1f, 10,000 readers %.1f +- %.1f"
          % (name, x[:, 0].mean(), x[:, 0].std() / 60**0.5,
             x[:, 1].mean(), x[:, 1].std() / 60**0.5))

errors, balance = {"logged": [], "recomputed": []}, []
for k in range(60):
    svc, rates, _, _ = day((20, 480), k)
    done = [d for d in svc.log if d["click"] is not None]
    a = np.array([d["arm"] for d in done])
    r = np.array([d["click"] for d in done])
    P = np.array([d["p"] for d in done])
    balance.append(((a[:, None] == np.arange(8)) / P).mean(0))
    goal = int(np.argsort(rates)[-2])             # judge: always the second best
    logged = P[np.arange(len(a)), a]
    later = svc.propensities()[a]                 # the mistake: computed afterwards
    for name, q in (("logged", logged), ("recomputed", later)):
        w = (a == goal) / q
        errors[name].append([(w * r).mean() - rates[goal],
                             (w * r).sum() / w.sum() - rates[goal]])
print("one day: %d rows known, %d waiting" % (len(done), len(svc.log) - len(done)))
print("log check, mean of 1[arm]/p, one day:", balance[-1].round(2),
      " all days: %.3f" % np.mean(balance))
for name, e in errors.items():
    e = np.array(e)
    print("%-10s: error of IPS %+.4f +- %.4f, self-normalized %+.4f +- %.4f"
          % (name, e[:, 0].mean(), e[:, 0].std() / 60**0.5,
             e[:, 1].mean(), e[:, 1].std() / 60**0.5))
```

| what is measured | result |
|---|---:|
| lost clicks, 1,000 readers: no knowledge / past headlines / sure and wrong | 11.1 / 11.9 / 12.8 |
| lost clicks, 10,000 readers | 70.5 / 70.7 / 116.6 |
| error of IPS for a click rate of a few percent, logged propensities | +0.0004 ± 0.0013 |
| the same, propensities computed again at the end of the day | +0.0329 ± 0.0085 |

Three things are worth noting. The prior from past headlines, so plausible in an interview, does *not* help here. It tells the system what is normal, but it says the same about all eight headlines, and only their differences matter. A prior becomes valuable when it differs between arms, for example a prediction from the text of the headline, or when rates are so rare that the start takes very long. A prior that is too sure does harm: with the weight of 2,000 readers at 10 percent, every headline looks better the less it was shown, and the system keeps returning to bad ones.

The propensities that were calculated afterwards are wrong by a large factor, because an arm that lost in the end was still popular in the morning. The IPS estimate is then too high by 3.3 percentage points, nearly the whole click rate.

The *log check* in the output costs one line and finds many errors. For each arm, the mean of $\mathbf 1[a_t=a]/p_t(a)$ must be near 1, because its mean is $p_t(a)/p_t(a)$. If it is not, the probabilities in the log are not those of the real system.

### Cold start, position and other sources of error

**Cold start.** A new item has no data. Its features do. Predict its rate with a model, and use the prediction as the mean of its prior, with a weight that says how good such predictions were for past items. Reserve a small, fixed budget for new items, so that they do not compete with the most popular ones for every impression.

**Position bias.** An item at the top gets more clicks because more people look there. Suppose people look at place $k$ with probability $o_k$ and click with the item's own rate if they look. Then the click rate at the place is $o_k$ times the item's rate. Count each click with the weight $1/o_k$, or put the place into the model as a feature. *By hand:* item 1 has 100 clicks from 1,000 views at place 1 ($o_1=1$), item 2 has 60 from 1,000 at place 3 ($o_3=0.5$). The corrected rates are 0.10 and 0.12, and item 2 is better. One learns $o_k$ from a small share of traffic in which items change places at random.

**Interference and memory.** The model says that one visitor does not influence the next. Discounts that empty the stock, drivers who can only be in one place, and users who see the same headline five times violate this. Then the averages of the bandit answer the wrong question. Test with larger units, for example whole cities or days (Chapter 96).

**The wrong reward.** A bandit finds the arm that maximizes the number you gave it, quickly and without mercy. Clicks reward exaggeration. Use the reward that you really want, or the best early predictor of it, and watch at least one long-term quantity in a group that the bandit does not touch.

### Rolling it out

A sensible order is the following. First run a fixed test between the present system and a *very simple* alternative, in order to check logging and metrics. Then switch on the randomization with logged propensities at a small share of traffic, and check the log as above. Evaluate the planned rule from this log. Then let it act with a floor, an upper limit for the traffic of new arms, and an automatic return to the old system if errors, complaints or revenue cross a border. Keep a permanent small group with equal allocation. It is the unbiased ruler against which everything else is measured, and it makes the next rule possible.

And when should one not build a bandit at all? If there are two versions and a lasting decision, run a test. If results take months, the bandit has nothing to react to. If an attempt can harm someone, decide with experts and with trials that have fixed rules. If contexts are rich and every item gets many views anyway, a good prediction model with a little random exploration may be enough. A bandit is worth its complexity when there are many options, when they are replaced often, when answers come quickly, and when a wrong attempt is cheap.

## Implementation laboratory

The last program contains the algorithms in their shortest form. It is a good template for a programming interview: a bandit needs two arrays, `n` for the pulls and `s` for the sums of the rewards. The usual mistakes are a division by zero for arms that were never pulled, the update of the wrong arm, regret calculated from random rewards instead of means, and one shared random generator that makes runs dependent on each other.

```python
import numpy as np
rng = np.random.default_rng(0)

# Bernoulli bandit: regret of epsilon-greedy, UCB1, and Thompson sampling.
mus = np.array([0.5, 0.45, 0.4, 0.3, 0.2]); K = len(mus); T = 20000
def run(policy, seeds=20):
    regrets = []
    for sd in range(seeds):
        r = np.random.default_rng(sd); n = np.zeros(K); s = np.zeros(K); regret = 0.0
        for t in range(1, T + 1):
            a = policy(t, n, s, r)
            reward = r.random() < mus[a]; n[a] += 1; s[a] += reward; regret += mus.max() - mus[a]
        regrets.append(regret)
    return np.mean(regrets)
def eps_greedy(t, n, s, r, eps=0.05):
    if t <= K: return t - 1
    return r.integers(K) if r.random() < eps else int(np.argmax(s / n))
def ucb1(t, n, s, r):
    if t <= K: return t - 1
    return int(np.argmax(s / n + np.sqrt(2 * np.log(t) / n)))
def thompson(t, n, s, r):
    return int(np.argmax(r.beta(1 + s, 1 + n - s)))
gaps = mus.max() - mus
bound = sum(8 * np.log(T) / d + (1 + np.pi ** 2 / 3) * d for d in gaps if d > 0)
for name, pol in [("epsilon-greedy 0.05", eps_greedy), ("UCB1", ucb1), ("Thompson", thompson)]:
    print(f"{name:20s} mean regret over {T} rounds: {run(pol):7.1f}")
print(f"UCB1 regret bound: {bound:.0f};  linear regret of uniform play: {T * gaps.mean():.0f}")

# Lai-Robbins constant for these arms: sum over suboptimal arms of Delta / KL(mu_a || mu*).
kl = lambda p, q: p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
print("Lai-Robbins asymptotic regret ~", sum(d / kl(m, mus.max()) for m, d in zip(mus, gaps) if d > 0) * np.log(T))
# Reading the numbers: at this horizon UCB1's conservative bonus explores more than epsilon-greedy, but
# epsilon-greedy's regret keeps growing linearly in T while UCB1's grows like log T. The UCB1 bound is loose
# here, and the Lai-Robbins expression is an asymptotic rate, not a finite-time bound, so Thompson sampling
# can lie below it at moderate T.

# LinUCB with Sherman-Morrison updates on a linear contextual bandit.
d, n_actions = 8, 10; theta = rng.normal(size=d); theta /= np.linalg.norm(theta)
lam, beta = 1.0, 1.0
A_inv = np.eye(d) / lam; b = np.zeros(d); regret = 0.0
for t in range(3000):
    X = rng.normal(size=(n_actions, d)) / np.sqrt(d)            # one feature vector per action
    th = A_inv @ b
    ucb = X @ th + beta * np.sqrt(np.einsum("ij,jk,ik->i", X, A_inv, X))
    a = int(np.argmax(ucb)); x = X[a]
    r = x @ theta + 0.1 * rng.normal()
    Ax = A_inv @ x; A_inv -= np.outer(Ax, Ax) / (1 + x @ Ax); b += r * x   # Sherman-Morrison
    regret += (X @ theta).max() - x @ theta
print(f"LinUCB cumulative regret after 3000 rounds: {regret:.1f};  parameter error {np.linalg.norm(A_inv @ b - theta):.3f}")

# Hedge against adversarial losses: regret below sqrt(T/2 log N).
N, T2 = 50, 5000; eta = np.sqrt(8 * np.log(N) / T2)
L = np.zeros(N); learner = 0.0
for t in range(T2):
    p = np.exp(-eta * (L - L.min())); p /= p.sum()
    loss = rng.random(N) * 0.8; loss[7] *= 0.9               # expert 7 is slightly better
    learner += p @ loss; L += loss
print(f"Hedge regret {learner - L.min():.1f} <= bound {np.sqrt(T2 / 2 * np.log(N)):.1f}")

# EXP3 with importance-weighted loss estimates (bandit feedback).
gamma_e = np.sqrt(K * np.log(K) / ((np.e - 1) * T)); w = np.ones(K); reward_sum = 0.0
for t in range(T):
    p = (1 - gamma_e) * w / w.sum() + gamma_e / K
    a = rng.choice(K, p=p); r = float(rng.random() < mus[a]); reward_sum += r
    w[a] *= np.exp(gamma_e * (r / p[a]) / K); w /= w.max()
print(f"EXP3 regret on the stochastic instance: {T * mus.max() - reward_sum:.1f} (stochastic algorithms do better here)")
```

With 20 runs of 20,000 rounds, $\epsilon$-greedy with 0.05 has the regret 281, UCB1 361 and Thompson sampling 109. UCB1 explores more than $\epsilon$-greedy at this horizon, but the regret of $\epsilon$-greedy keeps growing linearly. The bound for UCB1 is 3,040, which is more than the 2,600 of random play. The Lai-Robbins expression is 188. Thompson sampling lies below it, because it is an asymptotic rate. LinUCB with the inverse updated by Sherman-Morrison has the regret 9.3 after 3,000 rounds. Hedge stays below its bound, 53 against 99. (Its losses here are random and not chosen by an adversary, in spite of the comment in the code.) EXP3 has 496 in one run. It pays for a protection that this problem does not need.

## Interview questions with model answers

**"Why does $\epsilon$-greedy with constant $\epsilon$ have linear regret?"** It never stops exploring. Each bad arm is pulled at least about $\epsilon T/K$ times, however clearly bad it is, so the loss per round never falls below $\frac\epsilon K\sum_a\Delta_a$. If $\epsilon$ falls like $c/t$ with a large enough $c$, the regret becomes logarithmic, but a good $c$ depends on the unknown gaps.

**"Explain UCB and its regret."** Play the arm with the highest optimistic estimate, the average plus a bonus $\sqrt{2\log t/N_a}$. An arm is chosen because it is good or because we know little about it, and in both cases we gain something. A bad arm is chosen only until twice its bonus is below its gap, about $8\log T/\Delta^2$ times. This gives the regret $O(\sum_a\log T/\Delta_a)$, which matches the Lai-Robbins lower bound up to constants. In practice the constant 2 is too cautious.

**"How does Thompson sampling explore?"** It draws one plausible world from the posterior and acts as if it were true. So each arm is played with the probability that it is the best, as far as we know. Uncertain arms are tried, clearly bad ones hardly ever. For yes-or-no rewards one keeps two counters per arm, and it is asymptotically optimal.

**"Bandit or A/B test for a website headline?"** If I want many clicks during one day, a bandit. If I want a reliable number for a decision that lasts, a test with fixed allocation, or a bandit with a minimum share per arm, logged probabilities and an analysis that uses them.

**"You have used A/B tests so far. Now there are several variants of a feature at once. Would you use a multi-armed bandit?"** *(Reported: DoorDash, PracHub, 2026, in our wording.)* I would first ask what the result is for. With many variants, a fixed test gives most customers a bad one, and a bandit moves away from them quickly. But deliveries influence each other, since couriers are shared, demand changes during the day, and the outcome that matters, a customer who returns, comes late. A bandit on clicks would optimize the wrong thing. My proposal: use a bandit or successive elimination to reduce ten variants to two, with an early metric and a minimum share for each. Then run a fixed test of the winner against the present version, with regions or time blocks as units, and with a guardrail such as the delivery time.

**"How would you judge exploration against exploitation in a bandit that sets bids for advertisements?"** *(Reported: The Trade Desk, PracHub, 2026, in our wording.)* The arms are bid levels or strategies, the context is the auction, and the reward is value minus price. The budget makes it a constrained problem, so I compare the value per euro and not the number of wins. I measure exploration by its price: the value lost in the explored auctions, against a small group that always uses the present best rule. I measure its use by the improvement of the rule some weeks later. A lost auction hides the value of the advertisement, so the feedback is censored: at a low bid we learn little. As guardrails I set a daily budget for exploration and a maximum bid. If the exploration no longer changes the decisions, I reduce it, but not to zero, because the market moves.

**"How do you evaluate a new recommendation policy from logs?"** Weight each logged reward with the ratio of the new to the old probability of the action (inverse propensity scoring), preferably self-normalized or doubly robust. Before that, check that the probabilities were recorded, that the old policy could show everything the new one wants, and how large the effective sample is.

**"What is the noisy TV problem?"** A bonus for prediction errors rewards pure chance forever. The agent sits in front of the noise. The bonus should pay for uncertainty that learning can remove, or for novelty with a deterministic target as in RND. Neither is perfect: RND still sees new random pictures as new, and learning progress is hard to measure in noise.

**"What changes if the rates are not constant?"** The algorithm must forget: discount the counts, use a window, or restart after a detected change. The memory should be a little shorter than the time between changes. First check whether the change is explained by something observable such as the hour. Then it belongs into the context.

**"Write Thompson sampling in five lines."** `s, n = zeros(K), zeros(K)`; in each round `a = argmax(rng.beta(1 + s, 1 + n - s))`; show `a` and get the reward `r`; `n[a] += 1`; `s[a] += r`. Then mention what is missing for production: the logged probability, a floor, late answers, and forgetting.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Bandit and online-learning questions appear in interviews for recommendation and advertising, for experimentation, and in quantitative research, where the size of bets and regret bounds are natural topics.

**Q1 (math). "Derive the UCB1 exploration bonus from Hoeffding's inequality."** For an arm with rewards in [0, 1], pulled $n$ times with the average $\hat\mu$, Hoeffding gives $P(\mu>\hat\mu+c)\le e^{-2nc^2}$. We want this probability to be small enough that all possible errors together cost only a constant. There are up to $t$ possible counts in round $t$, and the sum over rounds must converge. The choice $t^{-4}$ does it: $t\cdot t^{-4}=t^{-3}$, and $\sum t^{-3}$ is finite. Solving $e^{-2nc^2}=t^{-4}$ gives $c=\sqrt{2\ln t/n}$ (Auer, Cesa-Bianchi and Fischer, 2002). UCB1 plays the arm with the largest upper bound. So an arm is played because its average is high (exploitation) or because it has been tried rarely (exploration). A bad arm with the gap $\Delta$ is played $O(\ln T/\Delta^2)$ times, and the regret is $O(\sum_a\ln T/\Delta_a)$. The program below compares rules on four arms with gaps of 0.05 to 0.2 and shows that growth rates are not the whole story. After 20,000 rounds, UCB1 has a *larger* regret (328) than $\epsilon$-greedy with $\epsilon=0.1$ (224), because its bonus is cautious. But from 20,000 to 200,000 rounds, the regret of $\epsilon$-greedy grows eightfold, to 1,793, while that of UCB1 does not even double, to 608. Thompson sampling (Q3) is lowest throughout: 66 and 98. These are means of three runs.

**Q2 (math). "What is the best possible regret for a stochastic bandit?"** There are two answers. *For a fixed instance*, Lai and Robbins (1985) proved for every consistent algorithm (sub-polynomial regret on every instance) that $\liminf_T\mathcal R_T/\ln T\ge\sum_{a:\Delta_a>0}\Delta_a/\mathrm{KL}(\nu_a\Vert\nu^\ast)$. Here $\nu_a$ is the reward distribution of arm $a$. The reason: to stop playing $a$, one must exclude the world in which $a$ is slightly better than the best arm, with an error probability of about $1/T$. Each pull brings $\mathrm{KL}$ units of evidence, so $\ln T/\mathrm{KL}$ pulls are needed. For yes-or-no arms, KL-UCB and Thompson sampling reach this constant. *For the worst instance* at a given $T$, the regret is of the order $\sqrt{KT}$, and MOSS reaches it up to a constant. The hard instances have gaps of the order $\sqrt{K/T}$: too small to detect with $T/K$ pulls per arm, large enough to cost something.

**Q3 (stats). "Explain Thompson sampling for Bernoulli arms, and why it explores efficiently."** Give each arm a $\mathrm{Beta}(\alpha_a,\beta_a)$ prior, starting from Beta(1, 1). In each round, draw $\theta_a$ from each posterior, play the arm with the largest draw, and observe success or failure. Bayes' rule multiplies the density by $\theta$ or $1-\theta$, so the update is $\alpha_a\leftarrow\alpha_a+r$, $\beta_a\leftarrow\beta_a+1-r$. The probability of playing an arm equals the posterior probability that it is the best, because the draw and the unknown truth have the same distribution. Clearly bad arms rarely get a high draw, and uncertain ones get it often enough to be tried. It reaches the Lai-Robbins bound for such rewards (Kaufmann et al., 2012; Agrawal and Goyal, 2013), extends to structured problems, and copes with late feedback, since not all simultaneous decisions are the same. Its weaknesses: it needs a posterior, a wrong and too certain one is harmful, and it does not plan, so it explores too much when little time is left.

**Q4 (math). "What regret does explore-then-commit achieve, and why is it worse than UCB?"** Explore each of $K$ arms $m$ times, then commit to the best average. Take two arms with the gap $\Delta$ and 1-sub-Gaussian rewards. Exploration costs $m\Delta$. The wrong arm wins with a probability of at most $e^{-m\Delta^2/4}$ and then costs up to $T\Delta$. If $\Delta$ is known, $m\approx\frac4{\Delta^2}\ln\frac{T\Delta^2}4$ gives $O(\ln T/\Delta)$. If it is unknown, the best fixed $m$ is of the order $T^{2/3}$, with the worst-case regret $O(T^{2/3})$. Rules that adapt reach $O(\sqrt T)$ up to logarithms. The lesson is that one should decide during the experiment when an arm has been seen enough. A classic A/B test followed by a launch *is* explore-then-commit. That is why bandits are attractive when showing the worse option costs much, and why sequential tests, which may stop early, lie in between.

**Q5 (stats). "How do you evaluate a new recommendation policy from logs collected by an old one, and what must the logs contain?"** The inverse-propensity estimate is $\hat V=\frac1n\sum_i\frac{\pi(a_i\mid x_i)}{\mu(a_i\mid x_i)}r_i$, where $\mu$ is the probability with which the old policy showed the action. The probability cancels in the mean, so the estimate is unbiased if $\mu(a\mid x)>0$ wherever $\pi(a\mid x)>0$. So the logs must contain the context, the action, the outcome, the set of allowed actions, and the propensity *at the time of the decision*. A deterministic old policy makes the evaluation of a different policy impossible without strong assumptions. This is why production systems add some randomness. Large weights cause noise (Chapter 30, Q4). Cutting them reduces the noise and adds a bias. Self-normalized IPS divides by $\sum_iw_i$. It has a small bias and is often much more accurate. In the program below, the standard deviation falls from 0.024 to 0.015. Doubly robust estimates add a reward model. For lists of items, the number of possible actions explodes, and one uses structure, such as clicks that depend on the place, to keep the weights moderate.

**Q6 (math). "State the regret of the Hedge algorithm and sketch the proof."** With $N$ experts and losses in [0, 1], Hedge keeps weights $w_i=\exp(-\eta L_i)$, where $L_i$ is the total loss of expert $i$ so far, and plays in proportion to them. The regret against the best expert is at most $\frac{\ln N}\eta+\frac{\eta T}8$, and with $\eta=\sqrt{8\ln N/T}$ this is $\sqrt{T\ln N/2}$. For the proof, follow $\Phi_t=\ln\sum_iw_{i,t}$. It starts at $\ln N$. At the end it is at least $-\eta L^\ast$, the contribution of the best expert alone. In each round it *decreases* by at least $\eta$ times our expected loss, minus $\eta^2/8$. This is Hoeffding's lemma for the loss of a randomly drawn expert. Put the three facts together. The regret grows only with the logarithm of $N$, so one can compete with exponentially many experts. The same idea is behind boosting, EXP3 with regret $O(\sqrt{TK\ln K})$, and algorithms for zero-sum games. For log loss, $\eta=1$ gives Bayes' rule, and the regret against the best model is at most $\ln N$, independent of $T$.

**Q7 (stats). "You can repeatedly bet on a coin that lands heads with probability 0.6 at even odds. What fraction of your wealth should you bet each time?"** First ask what is to be maximized. The *expected* wealth grows most if we always bet everything, but then we are ruined almost surely. Wealth multiplies, so its logarithm adds up, and by the law of large numbers the long-run growth rate is the mean logarithm per bet. The **Kelly criterion** maximizes it. If we bet the fraction $f$, the wealth is multiplied by $1+f$ with probability $p$ and by $1-f$ with probability $q=1-p$. So $g(f)=p\ln(1+f)+q\ln(1-f)$. The derivative $\frac p{1+f}-\frac q{1-f}$ is zero at $f^\ast=p-q=0.2$. The growth is $g(0.2)=0.6\ln1.2+0.4\ln0.8\approx0.0201$ per bet. If a win pays $b$ times the stake, the formula is $f^\ast=p-q/b$. Betting too much is expensive: at $f=0.4$, twice Kelly, $g=0.6\ln1.4+0.4\ln0.6\approx-0.0024$. The wealth shrinks almost surely, although every single bet has a positive expected gain. The program shows both at once: the median falls, while the average over 10,000 players is astronomically large, because of a few lucky ones. In practice one bets less, for example half, because $p$ is only estimated and the curve is asymmetric. The link to online learning: with log-wealth as the reward, mixing over betting fractions like Hedge competes with the best constant fraction chosen in hindsight. Such portfolios are called universal, and the same mathematics gives the length of the best code for a sequence.

**Q8 (depth). "Your bandit runs on a problem whose reward rates change over time. What breaks, and what do you use?"** UCB and Thompson sampling treat all answers as equally current. The counts grow, the uncertainty shrinks, and the algorithm stops looking. If an arm that was bad becomes good, nobody notices. The remedies limit the past. Sliding-window UCB uses only the last $W$ rounds. Discounted UCB and discounted Thompson sampling give an answer that is $s$ rounds old the weight $\gamma^s$. Change detection restarts. With $S$ changes the regret is necessarily larger, of the order $\sqrt{KST}$ up to logarithms. The memory $1/(1-\gamma)$ must fit the time between changes. In our comparison, forgetting reduced the regret of Thompson sampling from 631 to 281 with changes and increased it from 29 to 48 without. In recommendation, many apparent changes are really contexts, such as the time of the day or the group of users. A contextual bandit handles them better, together with a modest amount of forced exploration.

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q1 and Q3: regret of constant epsilon-greedy, UCB1, and Thompson sampling at several horizons.
means = np.array([0.5, 0.45, 0.4, 0.3]); T = 200_000; checkpoints = (2_000, 20_000, 200_000)
def run(policy, seed):
    r = np.random.default_rng(seed); n = np.zeros(4); s = np.zeros(4); regret = 0.0; out = []
    for t in range(1, T + 1):
        if policy == 'ucb':
            a = t - 1 if t <= 4 else int(np.argmax(s / n + np.sqrt(2 * np.log(t) / n)))
        elif policy == 'eps':
            a = r.integers(4) if (r.random() < 0.1 or t <= 4) else int(np.argmax(s / np.maximum(n, 1)))
        else:
            a = int(np.argmax(r.beta(1 + s, 1 + n - s)))
        x = r.random() < means[a]; n[a] += 1; s[a] += x; regret += means.max() - means[a]
        if t in checkpoints: out.append(regret)
    return out
for pol in ('eps', 'ucb', 'ts'):
    res = np.mean([run(pol, k) for k in range(3)], 0)
    print(f"Q1/Q3 {pol:3s}: mean regret at T = 2k, 20k, 200k: {np.round(res, 1).tolist()}")
T = 20_000

# Q2: Lai-Robbins constant for these arms (Bernoulli KL).
kl = lambda p, q: p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
c = sum((means[0] - m) / kl(m, means[0]) for m in means[1:]); print(f"Q2 Lai-Robbins constant {c:.1f}, so regret >= about {c * np.log(T):.0f} at T={T} (asymptotically)")

# Q6: Hedge regret on random losses with N = 100 experts.
N, T6 = 100, 5000; losses = rng.random((T6, N)); losses[:, 7] *= 0.9   # expert 7 is slightly better
eta = np.sqrt(8 * np.log(N) / T6); L = np.zeros(N); alg = 0.0
for t in range(T6):
    w = np.exp(-eta * (L - L.min())); w /= w.sum(); alg += w @ losses[t]; L += losses[t]
print(f"Q6 Hedge regret {alg - L.min():.1f}, bound sqrt(T ln N / 2) = {np.sqrt(T6 * np.log(N) / 2):.1f}")

# Q5: IPS is unbiased with known propensities; self-normalized IPS has lower variance.
K = 5; n5 = 2000; mu = np.full(K, 1 / K); pi = np.array([0.6, 0.1, 0.1, 0.1, 0.1]); rew = np.array([0.8, 0.2, 0.3, 0.1, 0.5])
true_v = pi @ rew; ips, snips = [], []
for _ in range(2000):
    a = rng.integers(0, K, n5); r = rng.random(n5) < rew[a]; w = pi[a] / mu[a]
    ips.append(np.mean(w * r)); snips.append(np.sum(w * r) / np.sum(w))
print(f"Q5 true value {true_v:.3f}; IPS mean {np.mean(ips):.3f} sd {np.std(ips):.4f}; SNIPS mean {np.mean(snips):.3f} sd {np.std(snips):.4f}")

# Q7: Kelly growth rates.
g = lambda f, p=0.6: p * np.log(1 + f) + (1 - p) * np.log(1 - f)
print("Q7 growth at f=0.1, 0.2, 0.3, 0.4:", [round(g(f), 4) for f in (0.1, 0.2, 0.3, 0.4)])
wealth = np.ones(10000)
for _ in range(1000): wealth *= np.where(rng.random(10000) < 0.6, 1.4, 0.6)
print("Q7 median log-wealth per bet at twice Kelly, simulated:", round(np.median(np.log(wealth)) / 1000, 4), " mean wealth multiple (log10):", round(np.log10(wealth.mean()), 1))
```

**Q9 (math). "Why does KL-UCB beat UCB1, and when does the difference matter most?"** The bonus of UCB1 comes from Hoeffding's inequality, which by Pinsker replaces the true evidence $\mathrm{kl}(\mu_a,\mu^\ast)$ by the smaller $2\Delta_a^2$. (In addition its constant is four times larger than Hoeffding with $\log t$ would need.) KL-UCB takes the largest $q$ with $N_a\mathrm{kl}(\hat\mu_a,q)\le\log t$. So a bad arm is pulled about $\log T/\mathrm{kl}(\mu_a,\mu^\ast)$ times, the Lai-Robbins number. The difference is largest for rates near 0 or 1, where the variance is far below 1/4. In the laboratory with rates between 0.03 and 0.10, UCB1 has the regret 444 and KL-UCB 87. MOSS repairs something else, the worst case, and removes the $\sqrt{\log T}$ from $O(\sqrt{KT\log T})$.

**Q10 (math). "Sketch a regret bound for Thompson sampling."** Take the instance as random with a known prior. Define the information ratio $\Gamma_t=\Delta_t^2/I_t$: squared expected regret divided by the information about the best arm $A^\ast$ that this round brings. If $\Gamma_t\le\Gamma$, then $\mathbb E\sum_t\Delta_t\le\sqrt{\Gamma T\thinspace\mathbb E\sum_tI_t}\le\sqrt{\Gamma TH(A^\ast)}$. The first step is Cauchy-Schwarz. The second says that one cannot learn more about $A^\ast$ than was unknown at the start. Probability matching, Pinsker and Cauchy-Schwarz give $\Gamma\le K/2$, hence $\sqrt{\frac12KT\log K}$. Remember the structure: regret is paid only when information is gained. In the laboratory the ratio never exceeds 0.492, and the Bayesian regret is 16.9 against a bound of 63.4. For fixed instances there are separate proofs.

**Q11 (depth). "What is the Gittins index and why is it not used everywhere?"** For a discounted Bayesian bandit with independent arms, the optimal policy plays the arm with the largest index $\nu(x)$. This is the best discounted reward per discounted time that the arm can bring, if one may leave it at any moment (a supremum over stopping times). It is calculated for each arm alone, by comparison with a fixed payment, so the joint problem never has to be solved. The index contains the value of information: a completely unknown arm has 0.6415 at $\gamma=0.8$, more than its mean 0.5. It is not used everywhere because the theorem needs geometric discounting, an infinite horizon, independent arms that change only when played, and a right prior. A fixed end, contexts, correlated arms or arms that change while resting break it. Thompson sampling and UCB need none of this and still have guarantees.

**Q12 (math). "Prove the elliptical potential lemma and use it to bound LinUCB's regret."** Adding $x_tx_t^\top$ multiplies the determinant by $1+u_t$ with $u_t=\Vert x_t\Vert^2_{V_{t-1}^{-1}}$. So $\sum_t\log(1+u_t)$ is the logarithm of the ratio of the last and the first determinant. The determinant is at most the $d$-th power of the mean eigenvalue, which gives $d\log(1+T/(d\lambda))$. With $\min(1,u)\le2\log(1+u)$, the sum of the squared widths is at most twice this. If the true vector is in the ellipsoid, optimism gives a regret of at most $2\beta_T\min(1,\sqrt{u_t})$ per round. Cauchy-Schwarz: $\mathcal R_T\le2\beta_T\sqrt{2dT\log(1+T/(d\lambda))}=O(d\sqrt T\log T)$. The number of actions never appears. The price is the dimension, a linear model that is right, and a confidence set that holds at all times although the data are chosen adaptively.

**Q13 (depth). "Your RL agent never finds a sparse reward. What does theory say, and what would you change?"** Without direction, the time can grow exponentially with the length of the necessary sequence. For 50 right moves out of two each, random play needs about $10^{15}$ attempts. Optimistic algorithms and posterior sampling need polynomially many steps in small problems: regret of the order $\sqrt{HSAT}$ to $\sqrt{H^3SAT}$, against a lower bound of $\sqrt{HSAT}$. With linear features, the number of states is replaced by the dimension. In practice the constants of the theory are too large. In the laboratory the full bonus still explores after 3,000 episodes, and a tenth of it finds the reward early. So I would first look at the problem itself: a better start distribution, demonstrations, a shaped reward that keeps the best policy, or a shorter horizon. Then a scaled count bonus, pseudo-counts or RND, or an ensemble that acts with one member for a whole episode (Chapter 152). And I would compare with plain $\epsilon$-greedy, because on many benchmarks bonuses did not help.

**Q14 (data). "You get a log table with the columns user, action, reward, log propensity and target propensity. For some rows the log propensity is NULL, because these pages were served by a deterministic top-k rule. Estimate the engagement of the candidate policy."** *(Reported: Reddit, PracHub, 2026, in our wording.)* First count. The rows fall into three groups: usable, NULL, and positive but tiny. The NULL rows cannot be repaired. For them we know nothing about the actions that were not shown. Filling in 1 or a mean propensity would invent data. So the estimate speaks only about the traffic that was randomized, and I say what share that is and whether these users differ. On the usable rows, let $w$ be the target propensity divided by the log propensity. IPS is the sum of $wr$ divided by the number of usable rows, *including* those with $w=0$. SNIPS divides by the sum of $w$. In SQL: `SUM(w*r)/COUNT(*)` and `SUM(w*r)/SUM(w)`, after a join on a unique key, since a join that duplicates rows changes both. Next to them I report the mean of $w$ (it should be near 1), the effective sample size $(\sum w)^2/\sum w^2$, the largest weights, and the result with weights cut at 20. With 400,000 rows and an effective size of 3,100, this is an estimate from about 3,100 users. For the interval I resample users and not rows.

**Q15 (coding). "Implement a Bernoulli bandit simulator and compare three strategies. How do you make sure that the comparison is fair and right?"** Use one array of means, and per run the arrays `n` and `s`. Calculate the regret from the *means*, not from the rewards, which removes much noise. Test with cases whose answer is known: with equal means the regret is 0, uniform play has the regret $T$ times the mean gap, and `n` must sum to $T$. Give each run its own random generator. Use at least hundreds of runs, and show the distribution, not only the mean. In our comparison, "explore, then commit" had the mean 87 with 95 percent of the runs below 53. Shuffle the arms, or break ties at random. While writing this chapter, we had the best arm in the first place, and a rule without any data therefore chose it. Tune each rule with the same effort on other problems than those used for the report.

**Q16 (math). "Why do no-regret players approach a Nash equilibrium in a zero-sum game, and what does not converge?"** Let $S$ be the total payment to the first player. No regret says that his best fixed move against the average opponent would have earned at most $S+R_1$, so $`T\max_i(A\bar q)_i\le S+R_1`$. For the second player, $`T\min_j(\bar p^\top A)_j\ge S-R_2`$. Subtract: the gap between the two is at most $(R_1+R_2)/T$. This gap bounds what either could gain by leaving $(\bar p,\bar q)$. With Hedge it falls like $1/\sqrt T$. The strategies of the last round need not converge. In rock-paper-scissors they move in growing circles. Optimistic updates, which count the last gradient twice, damp them. For games that are not zero-sum, the average joint play gives only a coarse correlated equilibrium.

**Q17 (stats). "After a month of Thompson sampling you want to report the difference between two versions with a confidence interval. What is wrong with a t-test?"** Two things. The averages are biased downward, most of all for the arm that was abandoned: bad luck stops the sampling, good luck is corrected. And if the arms are nearly equal, the share of the traffic stays random, so the estimate is not normally distributed even for large samples. In our simulation, the usual 95 percent interval covered 92.7 percent. With logged propensities $e_t$, use the scores $\hat m_t+\frac{\mathbf 1[a_t=a]}{e_t}(r_t-\hat m_t)$, where $\hat m_t$ uses only earlier data. Each has the right mean given the past. Average them, possibly with weights such as $\sqrt{e_t}$, and use a central limit theorem for martingales. Or use a confidence sequence, which holds at every time and is wider. Best of all, plan ahead: a minimum share for each arm, or a separate group with equal allocation.

**Q18 (design). "Design the exploration for a video app with a million items, of which 50,000 are new every day."** A bandit with a million arms is hopeless, so exploration must use structure. The ordinary ranker handles items with much data. New items get a predicted rate from content features and from their creator, with an honest uncertainty. A fixed share of impressions, say 2 percent, is reserved for them, at places where a bad item costs little. Within this share, Thompson sampling chooses among the candidates that fit the user. An item leaves the pool after a small number of views, for example 200, if its upper bound is below the level of the ordinary items. Late signals such as "finished watching" are joined after a fixed waiting time. Clicks are corrected for the place. Each decision is logged with its probability. The success of the exploration is measured by a long-term comparison: two user groups *and* two separate item pools, because otherwise the group without exploration profits from what the other one has learned. A daily report shows the cost of the exploration and the number of items that were discovered by it.

**Q19 (depth). "A colleague uses a neural network with dropout as an approximate posterior for Thompson sampling, and it gets stuck. Why?"** Thompson sampling needs an uncertainty that is large where there are no data and shrinks as data arrive. Dropout noise depends mainly on the dropout rate and the weights, and does not go to zero with more data in the right way. So exploration can be too small early and never end later. Even a constant small error of the posterior can lead to linear regret (Phan et al., 2019). Riquelme et al. (2018) compared many approximations and found that methods that work well in supervised learning often did badly in bandits, among other reasons because their uncertainty adapts too slowly. I would try a Bayesian linear regression on the last layer, which has exact counts of the evidence in every direction, or an ensemble trained on different resamples and starts. And I would keep a small forced exploration as a safety net. Test it on a problem with known means before production.

**Q20 (math). "Give the regret decomposition, and use it to show that a policy with sublinear regret must pull every suboptimal arm a vanishing share of the time."** $\mathcal R_T=\sum_a\Delta_a\mathbb E[N_a(T)]$. All terms are nonnegative. So for each arm $\mathbb E[N_a(T)]\le\mathcal R_T/\Delta_a$, and the share $\mathbb E[N_a(T)]/T\le\mathcal R_T/(T\Delta_a)$ goes to zero. The converse holds as well for finitely many arms. And the share must not vanish too fast: by Lai and Robbins, a consistent policy pulls each bad arm at least of the order $\log T$ times. So learning needs a little, but endless, exploration.

**Q21 (depth). "Is the greedy algorithm ever right?"** Yes, in three situations. With contexts that vary enough, every direction is visited anyway, and in our experiment greedy had the regret 14, against 22 for Thompson sampling. With very many good arms and a short horizon, one can afford to drop an arm after the first disappointment. And with optimistic starting values, the first pulls are exploration in disguise. It is wrong when the same few items compete, when the best one can have bad luck at the start, and when nobody would notice. I would find out by a small randomized group, whose estimates show whether the greedy system neglects something.

**Q22 (math). "What is the price for seeing only the arm you pulled?"** With full information, the worst-case regret is of the order $\sqrt{T\log K}$. If we see only our own arm, it is $\sqrt{KT}$, because $T$ looks are shared by $K$ arms. The proof shows the place: the mean square of the weighted estimates sums to $K$ and not to 1. If a pull shows several arms, for example all cheaper prices at which the customer would also have bought, we are in between: the number of arms is replaced by the number of groups that one needs to see everything. The practical lesson is that one should look for additional feedback before looking for a better algorithm.

## Exercises

**Exercise 31.1.** Two arms have means 0.6 and 0.5. Using UCB1's bound, estimate how many times the worse arm is pulled in $10^6$ rounds.

*Solution.* $8\log(10^6)/0.1^2\approx8\cdot13.8/0.01$, about 11,000. This is an upper bound, about 1 percent of the rounds. Actual counts are usually smaller.

**Exercise 31.2.** Derive the LinUCB bonus as the maximum of $\theta^\top\phi$ over the ellipsoid $\Vert\theta-\hat\theta\Vert_A\le\beta$.

*Solution.* Write $\theta=\hat\theta+A^{-1/2}u$. Then $\Vert\theta-\hat\theta\Vert_A=\Vert u\Vert\le\beta$. So $\theta^\top\phi=\hat\theta^\top\phi+u^\top A^{-1/2}\phi$. By Cauchy-Schwarz the second term is at most $\beta$ times the length of $A^{-1/2}\phi$, which is $\sqrt{\phi^\top A^{-1}\phi}$. The value is reached when $u$ points in the direction of $A^{-1/2}\phi$ and has the length $\beta$.

**Exercise 31.3.** Show that the EXP3 loss estimate $\hat\ell(i)=\ell(i)\mathbf 1[a=i]/p(i)$ is unbiased.

*Solution.* The arm $i$ is drawn with probability $p(i)$. Then the estimate is $\ell(i)/p(i)$, otherwise 0. The mean is $p(i)\cdot\ell(i)/p(i)=\ell(i)$. We used that the loss was fixed before the draw and that $p(i)>0$.

**Exercise 31.4.** A logging policy recommends item A with probability 0.9 and B with 0.1. A new policy always recommends B. Using 1,000 logged events, about how many events inform the estimate, and what are the importance weights? How much larger is the variance than with 1,000 events of the new policy itself?

*Solution.* Only the roughly 100 events with B contribute, each with the weight $1/0.1=10$. If B is bought with probability $q$, the variance per event is $10q-q^2$ instead of $q-q^2$. The ratio is $\frac{10-q}{1-q}$. For rare purchases it is about 10. For $q=0.5$ it is 19. So "ten times", as one often hears, is the best case for yes-or-no rewards.

**Exercise 31.5.** Use Pinsker's inequality to show that for Bernoulli arms the KL-UCB index is never larger than the UCB index $\hat\mu+\sqrt{\log t/(2N)}$.

*Solution.* Take the index without the $\log\log$ term. If $q\ge\hat\mu$ satisfies $N\mathrm{kl}(\hat\mu,q)\le\log t$, then $2N(q-\hat\mu)^2\le N\mathrm{kl}(\hat\mu,q)\le\log t$, so $q\le\hat\mu+\sqrt{\log t/(2N)}$. This holds for every allowed $q$, so also for the largest one.

**Exercise 31.6.** Show that $\min(1,u)\le2\log(1+u)$ for $u\ge0$.

*Solution.* For $u\in[0,1]$, $\log(1+u)\ge u-u^2/2\ge u/2$, since $u^2\le u$. For $u>1$, $2\log(1+u)\ge2\log2\approx1.39>1$.

**Exercise 31.7.** For two Gaussian arms with variance $\sigma^2$ and gap $\Delta$, derive $T^\ast=8\sigma^2/\Delta^2$ for best-arm identification.

*Solution.* With the shares $(w,1-w)$, the nearest world without a winner moves both means to $m=w\mu_1+(1-w)\mu_2$. The distances are $(1-w)\Delta$ and $w\Delta$. Weight their squares with the shares and divide by $2\sigma^2$. Since $w(1-w)^2+(1-w)w^2=w(1-w)$, the evidence is $w(1-w)\Delta^2/(2\sigma^2)$. It is largest at $w=\frac12$, with the value $\Delta^2/(8\sigma^2)$. $T^\ast$ is its inverse.

**Exercise 31.8.** Derive the regret of online gradient descent with step $\eta$ and optimize $\eta$.

*Solution.* The projection does not increase the distance to $u$, so $\Vert w_{t+1}-u\Vert^2\le\Vert w_t-u\Vert^2-2\eta g_t^\top(w_t-u)+\eta^2G^2$. Convexity gives $f_t(w_t)-f_t(u)\le g_t^\top(w_t-u)$. Solve the first line for $g_t^\top(w_t-u)$ and add over the rounds. The distances telescope, and the regret is at most $\frac{D^2}{2\eta}+\frac{\eta G^2T}2$. The derivative with respect to $\eta$ is zero at $\eta=D/(G\sqrt T)$. The value is $DG\sqrt T$.

**Exercise 31.9.** (Easy.) Three arms have the means 0.9, 0.8 and 0.4. In 100 rounds an algorithm pulls them 70, 20 and 10 times. What is its pseudo-regret? What would uniform play have?

*Solution.* $20\cdot0.1+10\cdot0.5=7$. Uniform play: $100\cdot(0.1+0.5)/3=20$.

**Exercise 31.10.** (Easy.) After 40 visitors, offer A has 12 purchases in 30 views and offer B 3 in 10. Calculate the UCB1 indices for round 41. Which offer is shown?

*Solution.* $2\log41=7.43$. A: $0.4+\sqrt{7.43/30}=0.898$. B: $0.3+\sqrt{7.43/10}=1.162$. B is shown.

**Exercise 31.11.** (Easy.) The same data, Thompson sampling with uniform priors. Give the posteriors and their means. Which offer is shown more often?

*Solution.* Beta(13, 19) with the mean 0.406 and Beta(4, 8) with the mean 0.333. A is shown more often, in about 69 percent of the cases (calculated numerically in the last program), but B regularly.

**Exercise 31.12.** (Easy.) Hedge with two experts and $\eta=0.5$. The losses of three rounds are (1, 0), (1, 0) and (0, 1). Calculate the probabilities in each round, the mean loss of the learner and its regret.

*Solution.* Round 1: (0.5, 0.5), loss 0.5. Weights $e^{-0.5}$ and 1: (0.378, 0.622), loss 0.378. Weights $e^{-1}$ and 1: (0.269, 0.731), loss 0.731. The total is 1.609. The second expert has the loss 1. The regret is 0.609, and the bound $\frac{\log2}\eta+\frac{3\eta}8=1.574$.

**Exercise 31.13.** (Easy.) A new item was clicked 30 times in 500 views at place 4, where only 40 percent of the users look. An old item was clicked 80 times in 1,000 views at place 1, where all look. Which one is more attractive?

*Solution.* New: $0.06/0.4=0.15$. Old: 0.08. The new item, by almost a factor of two. The result depends on the estimate 0.4 and on the assumption that looking and liking are independent.

**Exercise 31.14.** (Easy.) With $\gamma=0.99$, how many observations does a discounted estimate effectively use? Rates change about every 50 rounds. Is $\gamma$ well chosen?

*Solution.* $1/(1-0.99)=100$, at least if the arm is used in every round. This is longer than the time between changes, so the estimate mixes old and new rates. Something like $\gamma=0.95$, with a memory of 20, fits better, although the estimates are then rough.

**Exercise 31.15.** (Medium.) How probable is it that the greedy rule locks itself onto the worse of two offers with the rates 0.7 and 0.5 after one trial each? Give a lower bound and explain why the true probability is larger.

*Solution.* The good offer fails and the bad one succeeds with probability $0.3\cdot0.5=0.15$. Then the average of the bad one stays positive and that of the good one 0, forever. In addition, if both succeed, the good one may be chosen, fail once, and fall below the average of the bad one, which is 1. Then the rule changes to the bad offer. It returns only if that average falls below the other one.

**Exercise 31.16.** (Medium.) Explore-then-commit for two arms with rewards in [0, 1] and $\Delta=0.1$, 10,000 rounds. Use the variance bound for [0, 1] to find a good $m$ and the bound on the regret.

*Solution.* Rewards in [0, 1] are 1/2-sub-Gaussian. The difference of the two averages then has the "variance" $\frac2m\cdot\frac14=\frac1{2m}$, so the error probability is at most $e^{-m\Delta^2}$. Minimizing $m\Delta+T\Delta e^{-m\Delta^2}$ gives $m=\frac1{\Delta^2}\log(T\Delta^2)=100\log100\approx461$. The regret is at most $46.1+1000\cdot0.01=56.1$. Always playing the wrong arm would cost 1,000.

**Exercise 31.17.** (Medium.) Show that a policy that pulls each arm once and then always the arm with the best *lower* confidence bound can have linear regret.

*Solution.* Suppose the good arm fails at its first pull and the bad one succeeds. A lower bound falls with uncertainty, and the good arm has the average 0 from one pull. So its lower bound is 0 minus a large distance, and it stays like that until the arm is pulled again. The average of the bad arm is never negative, and its distance is smaller because it has more pulls. So its lower bound is always the higher one, and the good arm is never pulled again. Pessimism is right when we cannot try anything (offline learning, Chapter 30), and wrong when we can.

**Exercise 31.18.** (Medium.) Derive the posterior for a normal mean from $n$ rewards with the known variance $\sigma^2$ and a prior with the mean 0 and the variance $v$. Compare the width with the bonus of UCB.

*Solution.* Precisions add: $\frac1{v_n}=\frac1v+\frac n{\sigma^2}$. The mean is $v_n\cdot\frac{n\bar r}{\sigma^2}$. For large $n$, the standard deviation is about $\sigma/\sqrt n$. The bonus of UCB is a multiple of this, with the factor $\sqrt{2\log t}$ (for a suitable constant). So Thompson sampling looks one random standard deviation up or down, and UCB always several up.

**Exercise 31.19.** (Medium.) Write down the propensities of $\epsilon$-greedy with $K=4$ and $\epsilon=0.2$. A row shows the greedy arm. What is its IPS weight for the policy "always the greedy arm"? And if the row shows another arm?

*Solution.* The greedy arm has $1-0.2+0.2/4=0.85$, each other arm 0.05. The weights are $1/0.85=1.18$ and 0. A common mistake is to log 0.8 for the greedy arm and to forget that the random choice can hit it too.

**Exercise 31.20.** (Medium.) The rewards of a log are changed from "1 = purchase" to "0 = purchase, −1 = no purchase". How do IPS, SNIPS and the doubly robust estimate change?

*Solution.* All rewards are smaller by 1. The true value is smaller by 1. SNIPS is a weighted average, so it falls by exactly 1. The doubly robust estimate also falls by 1 if its model is shifted in the same way. IPS falls by the mean of the weights, which is 1 only on average. So IPS depends on an arbitrary choice of the zero point, and a search for the best policy with IPS can give different answers for the two codings.

**Exercise 31.21.** (Medium.) Prove that the mean of the weights in IPS is 1, and turn this into a test of the log.

*Solution.* $\sum_a\mu(a)\frac{\pi(a)}{\mu(a)}=\sum_a\pi(a)=1$, if every action of $\pi$ has a positive $\mu$. In a log, calculate the average of the weights and its standard error. If it lies many standard errors away from 1, the propensities are wrong, or actions without support occur. For missing support, the mean of the weights is the share of $\pi$ that is covered.

**Exercise 31.22.** (Medium.) In the ten-visitor table, let a robot use $\epsilon$-greedy with $\epsilon=1$ for the first six visitors in the order A, B, C, A, B, C, and be greedy afterwards. Use the next entries of the table. What does it sell, and what is the pseudo-regret?

*Solution.* A: 1, 0. B: 0, 1. C: 0, 0. A and B both have the average 0.5. If ties go to A, the next entry of A is 1, its average is $\frac23$, then 0 ($\frac24$, a tie, A again), then 1 and 1. It sells $1+1+0+1+1$ from A and 1 from B, together 5. The pseudo-regret is $6\cdot0.2+2\cdot0.4=2.0$. If ties go to B, the entries are 1, 1, 0 and 1, it sells also 5, and the pseudo-regret is $2\cdot0.2+2\cdot0.4=1.2$. The money is the same, the quality of the decisions is not.

**Exercise 31.23.** (Medium.) An opponent sees which arm your deterministic algorithm will pull and gives it the loss 1, all others 0. Show that the regret is at least $T(1-1/K)$. Why does this not contradict the theorem about UCB1?

*Solution.* You lose $T$. The losses are spread over $K$ arms, so one arm has at most $T/K$. The theorem assumes rewards that are drawn independently from fixed distributions. Here they depend on your choice.

**Exercise 31.24.** (Medium.) An offer always pays 1 with probability $p$ and always 0 otherwise. Show that its Gittins index is $\frac p{1-\gamma(1-p)}$.

*Solution.* Try once, stay forever after a success, stop after a failure. The reward is $\frac p{1-\gamma}$. The time is $1+p\frac\gamma{1-\gamma}$, which is $1-\gamma(1-p)$ divided by $1-\gamma$. The ratio is $\frac p{1-\gamma(1-p)}$. For $p=\frac12$ and $\gamma=0.8$ it is $0.5/0.6=0.833$. For $\gamma=0$ it is $p$: without a future, information is worthless. For $\gamma\to1$ it goes to 1.

**Exercise 31.25.** (Hard.) UCB with the bonus $\sqrt{c\log t/n}$. Repeat the proof of UCB1. For which $c$ is the sum of the error probabilities finite?

*Solution.* Hoeffding gives $e^{-2c\log t}=t^{-2c}$ for a fixed count. The union over at most $t$ counts gives $t^{1-2c}$. The sum over $t$ is finite if $2c-1>1$, that is, for $c>1$. A bad arm then needs about $4c\log T/\Delta^2$ pulls. For $c=2$ this is the 8 in the theorem. Finer proofs work down to $c>\frac12$. In our comparison the best values were 0.25 and 0.1, which no such theorem covers, and they paid with rare large losses.

**Exercise 31.26.** (Hard.) Show that for any algorithm the sum of the regrets in two worlds is large if the worlds cannot be distinguished. Two arms, $\Delta$ given. In world 1 arm 1 is better by $\Delta$, in world 2 arm 2. Use $P_1(E)+P_2(E^c)\ge\frac12e^{-D}$, where $D$ is the divergence of the histories (the Bretagnolle-Huber inequality).

*Solution.* Let $E$ be "arm 1 is pulled at most $T/2$ times". In world 1, the regret is at least $\frac{T\Delta}2P_1(E)$, in world 2 at least $\frac{T\Delta}2P_2(E^c)$. The sum is at least $\frac{T\Delta}4e^{-D}$. For normal rewards with variance 1, let the arms have the means $(\Delta,0)$ and $(\Delta,2\Delta)$. Only arm 2 differs, by $2\Delta$, so $D=\mathbb E_1[N_2]\cdot2\Delta^2\le2T\Delta^2$. With $\Delta=\frac1{2\sqrt T}$, $D\le\frac12$ and the sum is at least $\frac{\sqrt T}8e^{-1/2}\approx0.076\sqrt T$. So in one of the worlds the regret is at least $0.038\sqrt T$.

**Exercise 31.27.** (Hard.) Prove $e^{-x}\le1-x+\frac{x^2}2$ for $x\ge0$, and show where the proof of EXP3 needs $x\ge0$.

*Solution.* Let $h(x)=1-x+\frac{x^2}2-e^{-x}$. Then $h(0)=0$, $h'(x)=-1+x+e^{-x}$, $h'(0)=0$, and $h''(x)=1-e^{-x}\ge0$ for $x\ge0$. So $h'$ and $h$ are not negative there. For $x< 0$ the inequality is false. In EXP3, $x=\eta\hat\ell\ge0$ because losses are not negative. If one works with rewards, the exponent is positive, and one needs $\eta/p(i)\le1$, which is why the original version forces uniform exploration.

**Exercise 31.28.** (Hard.) Calculate the variance of the doubly robust estimate for one context with the target policy "always action 2", the logging probability $\mu_2$, the reward variance $s^2$ and a model error $e=q-\hat q$. For which $e$ is it worse than IPS?

*Solution.* The correction is $\frac1{\mu_2}(r-\hat q)$ with probability $\mu_2$, and 0 otherwise. Its mean square is $\frac{s^2+e^2}{\mu_2}$ and its mean $e$. So the variance is $\frac{s^2+e^2}{\mu_2}-e^2=\frac{s^2}{\mu_2}+e^2\big(\frac1{\mu_2}-1\big)$. IPS is the case $\hat q=0$, $e=q$. So doubly robust is worse exactly if $\vert e\vert>\vert q\vert$, when the model is farther from the truth than the answer "always 0". With rare purchases this happens easily.

**Exercise 31.29.** (Hard.) Show that inverse gap weighting gives a probability distribution, and that $p(\hat b)\ge\frac1K$.

*Solution.* Each other action has $p(a)=\frac1{K+\gamma h}\le\frac1K$, since its predicted gap $h$ is not negative. There are $K-1$ of them, so their sum is at most $\frac{K-1}K$, and $p(\hat b)\ge\frac1K$. All values are positive and the sum is 1 by definition.

**Exercise 31.30.** (Hard.) Two players use online gradient descent in the game with the payment $xy$, $x,y\in[-1,1]$. Player 1 wants a large, player 2 a small payment. Both use the step $\eta$. Show that before the border is reached, the distance to the equilibrium (0, 0) grows in every round. What can still be said?

*Solution.* $x'=x+\eta y$ and $y'=y-\eta x$. So $x'^2+y'^2=(1+\eta^2)(x^2+y^2)$. The last strategies move away from the equilibrium. But both players have a regret of at most $DG\sqrt T$ with $D=2$ and $G=1$ for $\eta=\frac2{\sqrt T}$, so their averages are a $\frac4{\sqrt T}$-equilibrium.

**Exercise 31.31.** (Hard.) A deterministic UCB rule serves batches of $B$ visitors. Give a simple lower bound for its regret on an instance with $K$ arms before any answer has arrived for each arm, and compare it with batches that are divided evenly in the first round.

*Solution.* If a batch gets a single arm, trying all $K$ arms once takes $K$ batches. The cost is $B\sum_a\Delta_a$. If the first batch is divided evenly, all arms are known after one batch, for the cost $\frac BK\sum_a\Delta_a$. So the rule pays $K$ times as much. Thompson sampling divides the first batch evenly by itself, because all posteriors are equal.

**Exercise 31.32.** (Hard, programming.) Take the function `simulate` of the comparison and add a rule "explore with a floor": Thompson sampling, but each arm gets at least the probability 0.01. Predict what happens in the three worlds, then try it.

*Solution.* Each of the $K$ arms gets 1 percent. This adds about $0.01\cdot5000\cdot\sum_a\Delta_a$ of regret, about 70 euros in the easy world with $\sum_a\Delta_a\approx1.4$, and about 22 in the hard one. In the drifting world it helps, because an arm that has become good is found again. How much must be measured. The implementation: draw a uniform number for each run. With probability $0.01K$ replace the choice by a random arm, and otherwise keep the Thompson draw.

### Check the hand calculations

The last program repeats the small calculations of the text and the exercises.

```python
# The small hand calculations of this chapter.
from math import exp, log, sqrt
import numpy as np
from scipy.stats import beta as Beta

def near(x, y, tol=0.006):
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    return x.shape == y.shape and bool(np.all(abs(x - y) <= tol * abs(y) + 1e-9))

def kl(p, q):
    return p * log(p / q) + (1 - p) * log((1 - p) / (1 - q))

# Regret, explore-then-commit, bounds.
assert near([8 * 0.2 + 0.4, 0.3 * 0.5, 0.1 * (0.2 + 0.4) / 3], [2, 0.15, 0.02])
assert near(sqrt(2) * exp(-0.5), 0.86) and near(sqrt(log(20) / 100), 0.17, 0.02)
m, D, T = np.arange(1, 5000), 0.2, 20000
cost = m * D + T * D * np.exp(-m * D**2 / 4)
assert near(m[cost.argmin()], 4 / D**2 * log(T * D**2 / 4))
assert near(cost.min(), 4 / D * (1 + log(T * D**2 / 4)))
t = 2 * log(100)
assert near([0.5 + sqrt(t / 9), 0.65 + sqrt(t / 90)], [1.51, 0.97])
assert near([8 * log(1e3) / 0.04 + 2, 8 * log(1e5) / 0.04 + 2], [1384, 2305], 1e-3)
assert sum(2 / t**3 for t in range(3, 10**5)) < 1
# Divergences and the lower bound for the shop.
assert near([kl(0.5, 0.7), kl(0.3, 0.7), kl(0.03, 0.1)], [0.0872, 0.339, 0.0365])
assert near(0.2 / kl(0.5, 0.7) + 0.4 / kl(0.3, 0.7), 3.47)
assert near([1 / kl(0.5, 0.7), 1 / kl(0.3, 0.7), sqrt(2 * log(6))], [11.5, 2.95, 1.89])
# Same history, three rules; random play in the comparison.
t = 2 * log(12)
assert near([0.7 + sqrt(t / 10), 0.5 + sqrt(t / 2)], [1.405, 2.076])
assert near([0.35 * 0.8 * 5000, 0.05 * 0.9 * 5000], [1400, 225])
assert near((0.1 + 0.8 * 5 / 6 - 0.5) * 5000, 1333)
# Logs, slates, budgets, hidden lists.
assert near([(5 + 0 + 5) / 15, 10 / (10 + 10 / 9)], [0.67, 0.9])
assert 10 * 9 * 8 * 7 * 6 == 30240
assert near([3 - 0.36, (3 - 0.36) / 0.24], [2.64, 11])
x = np.array([2.5, -2.5, 0.0])
p = np.array([0.2 * 0.6, 0.2 * 0.4, 0.8])
assert near([p @ x, p @ x**2 - (p @ x) ** 2, 0.2 * 25 * 0.24], [0.1, 1.24, 1.2])
# Experts, games, online gradient descent, pseudo-counts.
w, loss, L = np.zeros(2), 0.0, np.array([[1, 0], [1, 0], [0, 1.0]])
for row in L:
    q = np.exp(-0.5 * w) / np.exp(-0.5 * w).sum()
    loss, w = loss + q @ row, w + row
assert near([loss, loss - w.min(), log(2) / 0.5 + 1.5 / 8], [1.609, 0.609, 1.574])
assert near([sqrt(5000 * log(1e6)), 0.02 * 0.97 / 0.01], [263, 1.94])
A = np.array([[0, -1, 2], [1, 0, -1], [-2, 1, 0.0]])
assert near(A @ [0.25, 0.5, 0.25] + 1, [1, 1, 1])
# Random sample sizes, best arm, Gittins index.
assert near([0.5 + 0.25 * 0.5, sqrt(log(40) / 100), sqrt(log(40000) / 100)],
            [0.625, 0.19, 0.33], 0.02)
assert near([32 * kl(0.01, 0.99), 2.5 / 3, 0.5 / (1 - 0.8 * 0.5)], [144, 0.833, 0.833])
# Inverse gap weighting: the example, and the inequality on random cases.
assert near([1 / 5, 1 / 33, 1 - 1 / 5 - 1 / 33], [0.2, 0.0303, 0.77])
rng = np.random.default_rng(0)
for _ in range(20000):
    K, g = int(rng.integers(2, 8)), float(np.exp(rng.uniform(-2, 6)))
    y, f = rng.random(K), rng.random(K)
    b = y.argmax()
    p = 1 / (K + g * (y[b] - y))
    p[b] = 0
    p[b] = 1 - p.sum()
    assert p @ (f.max() - f) <= 1.5 * K / g + g * p @ (y - f) ** 2 + 1e-9
# Exercises.
c = 2 * log(41)
assert near([0.4 + sqrt(c / 30), 0.3 + sqrt(c / 10)], [0.898, 1.162])
u = (np.arange(20000) + 0.5) / 20000
better = (Beta.pdf(u, 13, 19) * Beta.cdf(u, 4, 8)).mean()
assert near([13 / 32, 4 / 12, better], [0.406, 0.333, 0.686], 0.01)
assert near([100 * log(100), 100 * log(100) * 0.1 + 10], [461, 56.1])
assert near([0.06 / 0.4, 1 / 0.85, exp(-0.5) / 8], [0.15, 1.18, 0.076])
assert near([(10 - 0.5) / 0.5, 0.6 * log(1.2) + 0.4 * log(0.8)], [19, 0.0201])
assert near(0.6 * log(1.4) + 0.4 * log(0.6), -0.0024, 0.02)
for v in np.linspace(0, 50, 5001):
    assert min(1, v) <= 2 * log(1 + v) + 1e-12 and exp(-v) <= 1 - v + v * v / 2 + 1e-12
print("all small calculations of this chapter: passed")
```

## Fundamentals and follow-up

### Exploration cost

**Fundamentals.** One arm yields 0.7 expected reward and a second yields 0.5. What expected reward is lost when the second arm is chosen once?

**Follow-up.** Over 100 choices a learning rule takes the lower-mean arm an expected 15 times. Compute expected pseudo-regret and explain when the calculation is valid.

### Worked solutions

**Fundamentals.** The expected gap is $0.7-0.5=0.2$. This is what one choice of the second arm costs on average. A single realized reward can differ from either expectation: if rewards are 0 or 1, the second arm may well have paid 1 where the first would have paid 0.

**Follow-up.** Pseudo-regret compares the mean reward of the best arm with the mean reward of the selected arm in each round. Only the choices of the lower-mean arm cost something, 0.2 each. So it is $15\cdot0.2=3$. The calculation uses fixed arm means and the fact that the mean of a sum is the sum of the means. It does not need independence. So the times at which the arm is chosen may depend on earlier rewards. It would not be valid if the means changed during the 100 choices, or if a choice changed the later rewards.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Multiagent Learning (Fall 2026)](source:C03); [Stanford CS234 (Winter 2026)](source:C06). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

**Books and notes.** Lattimore and Szepesvári, *Bandit Algorithms* (Cambridge, 2020, freely available from the authors), is the standard reference. Slivkins, [*Introduction to multi-armed bandits*](https://arxiv.org/abs/1904.07272) (2019), is shorter. Russo et al., ["A tutorial on Thompson sampling"](https://arxiv.org/abs/1707.02038) (2018), has many programs. Orabona, [*Online Learning: A Modern Introduction Using Convex Optimization*](https://arxiv.org/abs/1912.13213), and Hazan, [*Introduction to Online Convex Optimization*](https://arxiv.org/abs/1909.05207), treat the adversarial side. *Algorithms for Decision Making* ([B07](source:B07)) covers exploration and bandits. The MIT 6.S890 notes on learning in games ([B24](source:B24)) develop no-regret learning, multiplicative weights and bandit feedback in games.

*Revised in December 2026.* What was read for this edition, and how far. For every arXiv link below the abstract was read and compared with the sentences of this chapter; the full papers were not read. None of their experiments was repeated. Many works of 2026 are preprints without review. Where a sentence gives a detail of a method that the abstract does not contain, such as the form of a bonus or a step size, it comes from the earlier edition or from textbook knowledge.

**Stochastic bandits.** Garivier and Cappé, ["The KL-UCB algorithm for bounded stochastic bandits and beyond"](https://arxiv.org/abs/1102.2490) (2011); Agrawal and Goyal, ["Analysis of Thompson sampling for the multi-armed bandit problem"](https://arxiv.org/abs/1111.1797) (2012) and ["Further optimal regret bounds for Thompson sampling"](https://arxiv.org/abs/1209.3353) (2013); Kaufmann, Korda and Munos, ["Thompson sampling: an asymptotically optimal finite-time analysis"](https://arxiv.org/abs/1205.4217) (2012); Chapelle and Li, ["An empirical evaluation of Thompson sampling"](https://papers.nips.cc/paper_files/paper/2011/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html) (2011, page seen as a summary), an early experimental study; Russo and Van Roy, ["An information-theoretic analysis of Thompson sampling"](https://arxiv.org/abs/1403.5341) (2016) and ["Learning to optimize via information-directed sampling"](https://arxiv.org/abs/1403.5556) (2018); Fan and Glynn, ["The fragility of optimized bandit algorithms"](https://arxiv.org/abs/2109.13595) (2021); Phan, Abbasi-Yadkori and Domke, ["Thompson sampling with approximate inference"](https://arxiv.org/abs/1908.04970) (2019).

**Best-arm identification.** Kaufmann, Cappé and Garivier, ["On the complexity of best-arm identification in multi-armed bandit models"](https://arxiv.org/abs/1407.4443) (2016); Garivier and Kaufmann, ["Optimal best arm identification with fixed confidence"](https://arxiv.org/abs/1602.04589) (2016); Jamieson and Talwalkar, ["Non-stochastic best arm identification and hyperparameter optimization"](https://arxiv.org/abs/1502.07943) (2016), for successive halving; Li et al., ["Hyperband"](https://arxiv.org/abs/1603.06560) (2018).

**Contextual bandits.** Li et al., ["A contextual-bandit approach to personalized news article recommendation"](https://arxiv.org/abs/1003.0146) (LinUCB, 2010) and ["Unbiased offline evaluation of contextual-bandit-based news article recommendation algorithms"](https://arxiv.org/abs/1003.5956) (2011); Abbasi-Yadkori, Pál and Szepesvári, ["Improved algorithms for linear stochastic bandits"](https://papers.nips.cc/paper_files/paper/2011/hash/e1d5be1c7f2f456670de3d53c7b54f4a-Abstract.html) (2011, page seen as a summary); Agrawal and Goyal, ["Thompson sampling for contextual bandits with linear payoffs"](https://arxiv.org/abs/1209.3352) (2013b); Hamidi and Bayati, ["On frequentist regret of linear Thompson sampling"](https://arxiv.org/abs/2006.06790) (2020); Gopalan, ["Efficient randomized sampling for linear bandits with optimal minimax regret"](https://arxiv.org/abs/2612.40460) (2026); Foster and Rakhlin, ["Beyond UCB"](https://arxiv.org/abs/2002.04926) (2020); Simchi-Levi and Xu, ["Bypassing the monster"](https://arxiv.org/abs/2003.12699) (2022); Bietti, Agarwal and Langford, ["A contextual bandit bake-off"](https://arxiv.org/abs/1802.04064) (2021); Bastani, Bayati and Khosravi, ["Mostly exploration-free algorithms for contextual bandits"](https://arxiv.org/abs/1704.09011) (2021); Riquelme, Tucker and Snoek, ["Deep Bayesian bandits showdown"](https://arxiv.org/abs/1802.09127) (2018); Srinivas et al., ["Gaussian process optimization in the bandit setting"](https://arxiv.org/abs/0912.3995) (GP-UCB, 2010).

**Learning from logs.** Dudík, Langford and Li, ["Doubly robust policy evaluation and learning"](https://arxiv.org/abs/1103.4601) (2011); Swaminathan and Joachims, ["Counterfactual risk minimization"](https://arxiv.org/abs/1502.02362) (2015) and ["The self-normalized estimator for counterfactual learning"](https://papers.neurips.cc/paper_files/paper/2015/hash/39027dfad5138c9ca0c474d71db915c3-Abstract.html) (2015b, page seen as a summary); Swaminathan et al., ["Off-policy evaluation for slate recommendation"](https://arxiv.org/abs/1605.04812) (2017); Saito and Joachims, ["Off-policy evaluation for large action spaces via embeddings"](https://arxiv.org/abs/2202.06317) (2022), who weight groups of similar actions; Saito et al., ["Open Bandit Dataset and Pipeline"](https://arxiv.org/abs/2008.07146) (2021), public logs of a fashion shop with software for these estimators; Gao et al., ["Anytime-valid off-policy evaluation for large language models"](https://arxiv.org/abs/2612.20518) (2026).

**Variants.** Garivier and Moulines, ["On upper-confidence bound policies for non-stationary bandit problems"](https://arxiv.org/abs/0805.3415) (2011); Besbes, Gur and Zeevi, ["Optimal exploration-exploitation in a multi-armed-bandit problem with non-stationary rewards"](https://arxiv.org/abs/1405.3316) (2014); Joulani, György and Szepesvári, ["Online learning under delayed feedback"](https://arxiv.org/abs/1306.0686) (2013); Perchet et al., ["Batched bandit problems"](https://arxiv.org/abs/1505.00369) (2016), and Gao et al., ["Batched multi-armed bandits problem"](https://arxiv.org/abs/1904.01763) (2019), for more than two arms; Badanidiyuru, Kleinberg and Slivkins, ["Bandits with knapsacks"](https://arxiv.org/abs/1305.2545) (2018); Wu et al., ["Conservative bandits"](https://arxiv.org/abs/1602.04282) (2016); Bayati et al., ["The unreasonable effectiveness of greedy algorithms in multi-armed bandit with many arms"](https://arxiv.org/abs/2002.10121) (2020); Bengs et al., ["Preference-based online learning with dueling bandits: a survey"](https://arxiv.org/abs/1807.11398) (2021); Wu and Liu, ["Double Thompson sampling for dueling bandits"](https://arxiv.org/abs/1604.07101) (2016); Kveton et al., ["Cascading bandits"](https://arxiv.org/abs/1502.02763) (2015) and ["Tight regret bounds for stochastic combinatorial semi-bandits"](https://arxiv.org/abs/1410.0949) (2015); Song, Russo and Pacchiano, ["Future information-directed sampling for Bayesian nonstationary bandits"](https://arxiv.org/abs/2609.33981) (2026), who explore for the arms that will be best later.

**Inference after adaptive sampling.** Nie et al., ["Why adaptively collected data have negative bias and how to correct for it"](https://arxiv.org/abs/1708.01977) (2018); Zhang, Janson and Murphy, ["Inference for batched bandits"](https://arxiv.org/abs/2002.03217) (2020); Hadad et al., ["Confidence intervals for policy evaluation in adaptive experiments"](https://arxiv.org/abs/1911.02768) (2021); Howard et al., ["Time-uniform, nonparametric, nonasymptotic confidence sequences"](https://arxiv.org/abs/1810.08240) (2021); Wang, Chen and Lu, ["Sharp characterization of bias in post-bandit inference"](https://arxiv.org/abs/2608.01069) (2026); Cuonzo et al., ["Predictive Thompson sampling"](https://arxiv.org/abs/2612.26596) (2026); Sahu and Wells, ["The price of current-effect inference in nonstationary multi-armed bandits"](https://arxiv.org/abs/2610.29982) (2026).

**Adversarial learning and games.** Neu, ["Explore no more"](https://arxiv.org/abs/1506.03271) (EXP3-IX, 2015); Zimmert and Seldin, ["Tsallis-INF"](https://arxiv.org/abs/1807.07623) (2021); Syrgkanis et al., ["Fast convergence of regularized learning in games"](https://arxiv.org/abs/1507.00407) (2015); Daskalakis et al., ["Training GANs with optimism"](https://arxiv.org/abs/1711.00141) (2018); Nguyen et al., ["On the convergence of alternating regret matching algorithms"](https://arxiv.org/abs/2611.02521) (2026), on the methods behind programs for poker.

**Exploration in decision processes.** Azar, Osband and Munos, ["Minimax regret bounds for reinforcement learning"](https://arxiv.org/abs/1703.05449) (2017); Jin et al., ["Is Q-learning provably efficient?"](https://arxiv.org/abs/1807.03765) (2018); Osband, Russo and Van Roy, ["(More) efficient reinforcement learning via posterior sampling"](https://arxiv.org/abs/1306.0940) (PSRL, 2013); Jin et al., ["Provably efficient reinforcement learning with linear function approximation"](https://arxiv.org/abs/1907.05388) (LSVI-UCB, 2020); Foster et al., ["The statistical complexity of interactive decision making"](https://arxiv.org/abs/2112.13487) (2021); Bellemare et al., ["Unifying count-based exploration and intrinsic motivation"](https://arxiv.org/abs/1606.01868) (2016); Pathak et al., ["Curiosity-driven exploration by self-supervised prediction"](https://arxiv.org/abs/1705.05363) (2017); Burda et al., ["Exploration by random network distillation"](https://arxiv.org/abs/1810.12894) (2019); Osband et al., ["Deep exploration via bootstrapped DQN"](https://arxiv.org/abs/1602.04621) (2016); Fortunato et al., ["Noisy networks for exploration"](https://arxiv.org/abs/1706.10295) (2018); Ecoffet et al., ["Go-Explore"](https://arxiv.org/abs/1901.10995) (2019); Ali Taïga et al., ["On bonus-based exploration methods in the Arcade Learning Environment"](https://arxiv.org/abs/2109.11052) (2021); Badia et al., ["Never give up"](https://arxiv.org/abs/2002.06038) (2020), an agent that learns many policies between exploring and exploiting.

**Language models.** Krishnamurthy et al., ["Can large language models explore in-context?"](https://arxiv.org/abs/2403.15371) (2024); Nie et al., ["EVOLvE"](https://arxiv.org/abs/2410.06238) (2024); Harris and Slivkins, ["Should you use your large language model to explore or exploit?"](https://arxiv.org/abs/2502.00225) (2025); Lee et al., ["Supervised pretraining can learn in-context reinforcement learning"](https://arxiv.org/abs/2306.14892) (2023); Arumugam and Griffiths, ["Toward efficient exploration by large language model agents"](https://arxiv.org/abs/2504.20997) (2025); Chen and Hamada, ["Language models monitor but avoid epistemic uncertainty mediated by instruction"](https://arxiv.org/abs/2612.18362) (2026); Wang et al., ["Dissecting in-context continual learning under passive and active non-stationarity"](https://arxiv.org/abs/2612.16519) (2026); Xiang, Zhang and Qin, ["RACER"](https://arxiv.org/abs/2612.21493) (2026); Dwaracherla et al., ["Efficient exploration for LLMs"](https://arxiv.org/abs/2402.00396) (2024); Xie et al., ["Exploratory preference optimization"](https://arxiv.org/abs/2405.21046) (2024); Panda et al., ["Adaptive LLM routing under budget constraints"](https://arxiv.org/abs/2508.21141) (2025); Lyu et al., ["Cutting LLM evaluation costs with SySRs"](https://arxiv.org/abs/2606.07726) (2026); Gharat, Karamchandani and Nair, ["Cost-aware best-LLM identification using dueling feedback"](https://arxiv.org/abs/2609.30360) (2026).

**Not opened again for this edition,** and cited from the earlier one or from the textbooks: Thompson (1933); Gittins (1979); Lai and Robbins (1985); Weber, "On the Gittins index for multiarmed bandits" (1992); Freund and Schapire (1997) for Hedge; Auer, Cesa-Bianchi and Fischer, "Finite-time analysis of the multiarmed bandit problem" (2002); [Auer et al., The Nonstochastic Multiarmed Bandit Problem](https://epubs.siam.org/doi/abs/10.1137/S0097539701398375) (EXP3 and EXP4, 2002); Zinkevich (2003); Dani, Hayes and Kakade (2008); Audibert and Bubeck (2009) for MOSS; Jaksch, Ortner and Auer (2010) for UCRL2.

**Programs.** All programs ran on a CPU with NumPy, and one with SciPy. The large comparison takes one to two minutes, the others together about two. The table of settings in that program is part of the result: other grids, other horizons or other rates would give other winners.

**Reported questions.** They come from PracHub: [an experience report for DoorDash](https://prachub.com/interview-experiences/doordash-data-scientist-interview-with-two-30-minute-rounds-2222), [a guide for The Trade Desk](https://prachub.com/interview-guide/the-trade-desk-data-scientist-interview-questions-guide-2026) and [a guide for Reddit](https://prachub.com/interview-guide/reddit-data-scientist-interview-questions-guide-2026). We saw them only as summaries in search results. The wording and the answers are ours. Whether and where these questions were really asked was not verified.
