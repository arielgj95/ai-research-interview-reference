# Universal artificial intelligence and modern agents

Somebody finds a box with a small lamp on it. Every second the lamp is either on or off. We write 1 for on and 0 for off, and we want to guess the next bit. One friend says that the lamp tosses a fair coin. Another says that it is mostly on. A third says that it alternates: on, off, on, off. We can keep all three explanations, give each some weight at the start, and move the weights as we watch.

How far can this idea go? Three explanations are few. Could we give some weight to *every* explanation that a computer program can express? And if the box also has a lever, so that we can act and not only watch, what should we do? The first question leads to *Solomonoff induction*, the second to the agent *AIXI*. Together they are the core of the theory called universal artificial intelligence. Neither can be run on a computer. They are useful for another reason. They say exactly what learning and planning would achieve without limits of computation, and where even such an ideal fails.

The second half of the chapter is about systems that do run: planners that search, networks that learn a prior from data, assistants that use tools, programs that play poker. For each we ask which part of the ideal it approximates, and what it gives up.

**What you should know.** You need probabilities, Bayes' rule and logarithms (Chapter 3). The word *policy* for a rule of behaviour, and the idea of a value as an expected sum of rewards, come from Chapter 27, but both are explained again. No knowledge of the theory of computation is assumed.

**How to read the claims.** This subject mixes four kinds of statements, and interviewers check whether you can keep them apart. A *theorem* holds under its assumptions. An *assumption* may be false in our world. A *heuristic* is a rule that often works. An *open question* is one that nobody has settled. We say which is which. We also say for which class of environments a theorem holds, for which reference machine, and up to which constant.

## From Bayesian model averaging to universal mixtures

### A lamp and three explanations

We follow the lamp with numbers. A *model* is a rule that gives every sequence of bits a probability. Our three models are these.

| model | probability that the next bit is 1 | weight at the start |
|---|---|---:|
| fair | 1/2, always | 1/2 |
| mostly on | 3/4, always | 1/4 |
| alternating | 1, 0, 1, 0, … with certainty | 1/4 |

The weights add up to one. They are our *prior*: what we believe before we see a single bit. We gave the fair coin more weight because it is the simplest. We will soon make this precise.

The lamp shows 1, 0, 1. How likely was this under each model? The fair coin gives $\frac12\cdot\frac12\cdot\frac12=\frac18$. "Mostly on" gives $\frac34\cdot\frac14\cdot\frac34=\frac9{64}$. "Alternating" gives 1, because it predicted every bit. Multiply each number by its weight: 1/16, 9/256 and 1/4. Written with the common denominator 256, these are 16, 9 and 64, together 89.

So the whole mixture gave the sequence 101 the probability 89/256. And the shares of the three models are now 16/89, 9/89 and 64/89. The alternating model has grown from 25 to 72 percent, because it risked the most and was right.

What comes next? The fair coin says 1 with probability 1/2, "mostly on" says 3/4, and "alternating" says 0 for certain. We average with the new shares:

```math
P(\text{next}=1)=\frac{16}{89}\cdot\frac12+\frac9{89}\cdot\frac34+\frac{64}{89}\cdot0\approx0.166 .
```

Now the lamp shows 1. The alternating model is refuted for ever. Its share becomes zero. The other two share the belief as 32/59 and 27/59, and the next prediction is 0.614.

### Mixtures over a countable class

The same calculation works for any list of models, even an infinitely long one. We write $x_{1:n}$ for the first $n$ observations and $x_{< t}$ for everything before step $t$. Let $\mathcal M$ be a set of models that can be numbered $\mu_1,\mu_2,\ldots$ Such a set is called *countable*. Each model $\mu$ gives a probability $\mu(x_{1:n})$ to every sequence. We give it a prior weight $w_\mu>0$, and the weights sum to one. The **Bayesian mixture** is the weighted sum of the likelihoods:

```math
\xi(x_{1:n})=\sum_{\mu\in\mathcal{M}}w_\mu\thinspace \mu(x_{1:n}).
```

In the example, $\xi(101)=89/256$. After the observations, Bayes' rule gives the new weights. Each is the old weight times the likelihood, divided by the sum of all these products, and this sum is $\xi$ itself. This requires that $\xi(x_{1:n})$ is not zero:

```math
w_\mu(x_{1:n})=\frac{w_\mu\thinspace \mu(x_{1:n})}{\xi(x_{1:n})}.
```

What does the mixture predict? A conditional probability is a quotient: the probability of the longer sequence divided by that of the shorter one. Insert $\mu(x_{1:n+1})=\mu(x_{1:n})\thinspace\mu(x_{n+1}\mid x_{1:n})$ into the sum for the longer sequence and divide by $\xi(x_{1:n})$. The factors in front are exactly the posterior weights:

```math
\xi(x_{n+1}\mid x_{1:n})=\frac{\xi(x_{1:n+1})}{\xi(x_{1:n})}=\sum_\mu w_\mu(x_{1:n})\thinspace \mu(x_{n+1}\mid x_{1:n}).
```

So there are two ways to the same number: average the predictions with the present weights, or divide two mixture probabilities. For the lamp after 101 the second way gives $\frac{59}{1024}\big/\frac{89}{256}=\frac{59}{356}$, again 0.166. If a model gave the history probability zero, its weight is zero and its opinion no longer counts.

These identities are true for every countable class. They say nothing about whether we can *calculate* the sum. For three models it is trivial. For all computable models it will turn out to be impossible.

**Quick exercise.** Give equal prior weight to two models of independent coin flips. The first assigns heads probability $1/2$ and the second assigns heads probability $3/4$. You observe two heads. What probability does the mixture assign to heads next?

**Solution.** The likelihoods of two heads are $1/4$ and $9/16$. The prior weights are equal, so the posterior weights are in the ratio $4:9$, that is $4/13$ and $9/13$. The next-head probability is $(4/13)(1/2)+(9/13)(3/4)=35/52\approx0.673$. We still use both explanations, but the one that predicted better counts more.

### Dominance and the log-loss bound

How much do we lose by not knowing which model is right? We measure the quality of a predictor by its **log-loss**. If it gave probability $p$ to what then happened, it pays $-\log p$. A sure and correct prediction costs nothing, a prediction of 1/2 costs one bit, and a bold mistake costs a lot. The losses of all steps add up to $-\log$ of the product of the probabilities, which is the probability of the whole sequence. So the total log-loss of $\xi$ is simply $-\log\xi(x_{1:n})$.

Now comes the central observation of the chapter, and it is almost too simple. A sum of nonnegative terms is at least as large as each single term. This is called **dominance**:

```math
\xi(x_{1:n})\ge w_\mu\thinspace \mu(x_{1:n})\qquad\text{for all }\mu\in\mathcal M\text{ and all }x_{1:n}.
```

Take the negative logarithm of both sides, which turns the inequality around:

```math
-\log\xi(x_{1:n})\le-\log\mu(x_{1:n})+\log\frac{1}{w_\mu}.
```

In words: on *every* sequence the mixture pays at most $\log(1/w_\mu)$ more than the model $\mu$. This is the price for not knowing in advance that $\mu$ would be good. It is paid once. It does not grow with $n$.

*By hand.* For the lamp sequence 1011 the mixture pays $-\log_2\frac{59}{1024}=4.117$ bits. The fair coin pays exactly 4 bits. Its weight is 1/2, so the bound allows one bit more, 5 in total. "Mostly on" pays 3.245 bits and has the weight 1/4, so the bound is 5.245. Both hold.

No assumption about the truth was needed so far. If we add one, we learn more. Suppose the data really come from a model $\mu$ in the class. We write $\mathbb E_\mu$ for the mean over such data. The mean of $\log(\mu/\xi)$ for one next symbol is the **Kullback–Leibler divergence** $D_{\mathrm{KL}}$ between the true prediction and ours (Chapter 3). It is never negative, and it is zero only if both predictions agree. Split the probabilities of the whole sequence into steps:

```math
\log\frac{\mu(x_{1:n})}{\xi(x_{1:n})}=\sum_{t=1}^n\log\frac{\mu(x_t\mid x_{< t})}{\xi(x_t\mid x_{< t})}.
```

Fix a past $x_{< t}$ and average the term $t$ over $x_t$. The result is the divergence at this past. Then average over the pasts. Together with dominance we get

```math
\sum_{t=1}^{n}\mathbb{E}_\mu\Big[D_{\mathrm{KL}}\big(\mu(\cdot\mid x_{< t})\thinspace \Vert\thinspace \xi(\cdot\mid x_{< t})\big)\Big]=\mathbb{E}_\mu\Big[\log\frac{\mu(x_{1:n})}{\xi(x_{1:n})}\Big]\le\log\frac1{w_\mu}.
```

With natural logarithms the unit is the *nat*, with base two it is the bit. If $w_\mu=2^{-k}$, the mixture loses at most $k$ bits in total, over an infinite future.

**What follows for the predictions.** The right side does not depend on $n$. So the infinite sum of the divergences has a finite mean. A nonnegative quantity with a finite mean is finite with probability one, and the terms of a finite sum must go to zero. Hence the predictions of the mixture converge to the true ones along almost every sequence that $\mu$ produces. The theorem needs one thing: the true model must be in the class with a positive weight.

**What if the truth is not in the class?** Let $\rho$ be the truth and $\nu$ any model of the class. The per-sequence bound still holds for $\nu$. Taking means under $\rho$ gives a total excess over the truth of at most $D_{\mathrm{KL}}(\rho\Vert\nu)+\log(1/w_\nu)$, where the divergence is now over all $n$ symbols together. If $\nu$ is slightly wrong at every step, this first part grows with $n$. So the mixture is nearly as good as the best model we have, and no better guarantee is possible from this argument.

### From log-loss to decisions

Few people are paid in bits. Suppose that at each step we choose an action, and a loss between 0 and 1 depends on the action and the next symbol. We choose the action with the smallest expected loss under $\xi$. How much worse is it than the best action under the true $\mu$?

If two distributions differ by a total variation distance $\delta$ (half the sum of the absolute differences), the expected loss of any fixed action differs by at most $\delta$ between them. We may misjudge our own action by $\delta$ and the best action by $\delta$, so the excess is at most $2\delta$. *Pinsker's inequality* says $\delta\le\sqrt{D/2}$ for a divergence of $D$ nats. So one step costs at most $\sqrt{2D_t}$. The sum of $n$ roots is largest if all $D_t$ are equal, which gives

```math
\text{total expected excess loss after }n\text{ steps}\le\sqrt{2n\ln(1/w_\mu)} .
```

Per step this falls like $1/\sqrt n$. A good log-loss therefore pays for every bounded loss at once. This is why one trains general predictors with it. (The bound can be made sharper. If the informed predictor makes few errors itself, the excess is much smaller; Hutter, 2003, gives such bounds.)

```python
# Three explanations of a blinking lamp, and their mixture, in exact fractions.
from fractions import Fraction as Fr
from math import log2

WEIGHT = {"fair": Fr(1, 2), "mostly on": Fr(1, 4), "alternating": Fr(1, 4)}

def p_on(model, past):
    """Probability that the next bit is 1, according to one model."""
    if model == "fair":
        return Fr(1, 2)
    if model == "mostly on":
        return Fr(3, 4)
    return Fr(1 - len(past) % 2)            # 1, 0, 1, 0, ...

def likelihood(model, bits):
    p = Fr(1)
    for t, b in enumerate(bits):
        q = p_on(model, bits[:t])
        p *= q if b else 1 - q
    return p

def mixture(bits):
    return sum(w * likelihood(m, bits) for m, w in WEIGHT.items())

seen = [1, 0, 1, 1]
for t in range(len(seen) + 1):
    past = seen[:t]
    xi = mixture(past)
    post = [WEIGHT[m] * likelihood(m, past) / xi for m in WEIGHT]
    nxt = mixture(past + [1]) / xi
    text = "".join(map(str, past)) or "-"
    print("after %-4s xi = %-8s posterior %s  P(on) = %s = %.3f"
          % (text, xi, [str(p) for p in post], nxt, nxt))

loss = -log2(mixture(seen))
print("log-loss of the mixture: %.3f bits" % loss)
for m, w in WEIGHT.items():
    p = likelihood(m, seen)
    if p == 0:
        print("%-11s excluded by the data" % m)
    else:
        print("%-11s own loss %.3f, allowance %.0f, so the bound is %.3f"
              % (m, -log2(p), -log2(w), -log2(p) - log2(w)))
        assert loss <= -log2(p) - log2(w)
```

The output repeats the calculations above in exact fractions. Look at the column of the posterior weights. The alternating model rises from 1/4 to 64/89 and then falls to 0 with one contradicting bit. A model that forbids something can gain quickly and die at once.

| after | probability of the mixture | weights fair, mostly on, alternating | P(next = 1) |
|---|---:|---|---:|
| nothing | 1 | 1/2, 1/4, 1/4 | 0.688 |
| 1 | 11/16 | 4/11, 3/11, 4/11 | 0.386 |
| 10 | 27/64 | 8/27, 1/9, 16/27 | 0.824 |
| 101 | 89/256 | 16/89, 9/89, 64/89 | 0.166 |
| 1011 | 59/1024 | 32/59, 27/59, 0 | 0.614 |

Here we chose the class and the weights ourselves. Universal induction asks for a construction that does both for us. It gives every computable model some weight, and it gives more weight to models with short descriptions.

## Programs, complexity, and the universal prior

### Codes without commas, and Kraft's inequality

If short descriptions are to receive more weight, we must say what a description is, and the weights must not sum to more than one. Both problems have the same solution.

A *code* gives each object a string of bits, its codeword. Suppose we write codewords one after another without commas. Can the reader find the ends? With the codewords 0, 10 and 11 this works. As soon as a codeword is complete we know it, because no codeword is the beginning of another. Such a code is called **prefix-free**. With 0, 01 and 11 it fails: after reading 0 we do not know whether the word is over.

**Kraft's inequality.** The lengths $\ell_1,\ell_2,\ldots$ of a prefix-free code satisfy $\sum_i2^{-\ell_i}\le1$.

*Proof.* Imagine an infinite sequence of fair coin tosses. The chance that it begins with a given word of length $\ell$ is $2^{-\ell}$. Two different codewords cannot both be the beginning of the same sequence, since then the shorter would be a prefix of the longer. So these events exclude each other, and their probabilities add up to at most one. $\square$

For 0, 10, 11 the sum is $\frac12+\frac14+\frac14=1$. These are exactly the prior weights of our three lamp models. The weights were not arbitrary. They are $2^{-\ell}$ for a code in which the fair coin has the name 0 and the others have the names 10 and 11.

The converse is also true. If lengths satisfy the inequality, a prefix-free code with these lengths exists. Sort the lengths from short to long and give each word the next free piece of width $2^{-\ell}$ in the interval from 0 to 1. The pieces fit because they sum to at most one. For a probability distribution $p$ we can therefore use lengths of $\lceil-\log_2p(x)\rceil$ bits. **Short codes and high probabilities are the same thing**: a code of length $\ell$ is worth a probability $2^{-\ell}$, and a probability $p$ is worth about $-\log_2p$ bits. This translation is used in every section that follows.

### Kolmogorov complexity

The names 0, 10 and 11 were agreed between us. They are useless to anybody who does not know the agreement. We want a language that can describe *anything*. The natural choice is a programming language. The program is the description, and running it gives the object.

A **universal machine** $U$ is a computer that can imitate every other computer when it is given a description of that computer. Every general programming language is an example. We require that the valid programs are prefix-free, so the machine knows by itself where a program ends. The **Kolmogorov complexity** of a string $x$ is the length of the shortest program that prints $x$ and stops:

```math
K_U(x)=\min\lbrace\ell(p):U(p)=x\rbrace.
```

Here $\ell(p)$ is the length of $p$ in bits. A million zeros have a low complexity, because a short loop prints them. The first million digits of $\pi$ look like chance, but their complexity is low too: a short program calculates them. A million real coin tosses have, with a probability extremely close to one, a complexity of about a million. The shortest way to describe them is to write them down.

**Most strings cannot be compressed.** There are $2^k$ strings of length $k$, so there are at most $1+2+\cdots+2^{m-1}< 2^m$ programs shorter than $m$ bits. Each prints at most one string. So fewer than $2^{n-c}$ of the $2^n$ strings of length $n$ have a program shorter than $n-c$ bits. That is less than a share of $2^{-c}$. Less than one string in a thousand can be shortened by more than 10 bits. Compressors work because the files that people produce are not typical strings.

**Invariance theorem.** Does the complexity depend on the language? Yes, but only by a constant. For any two universal machines $U$ and $V$ there is a number $c_{UV}$ with $\vert K_U(x)-K_V(x)\vert\le c_{UV}$ for *all* strings $x$. The proof is an interpreter. $U$ can imitate $V$ with a fixed program of, say, $c$ bits. Put this program in front of the best $V$-program for $x$, and $U$ prints $x$. So $K_U(x)\le K_V(x)+c$. The other direction is the same.

Two warnings belong to this theorem. The constant does not depend on $x$, but it can be large: an interpreter may have thousands of bits. For a string of a hundred bits the theorem then says nothing. And both machines must be universal. For a weak machine without loops the difference to a real one is unbounded, as the toy machine below shows. From now on we write only $K(x)$. The addition $+O(1)$ in a formula means: up to a constant that depends on the machine and not on $x$.

**Uncomputability.** No program calculates $K(x)$ for all $x$. Suppose there were one, of length $c$. Write a slightly longer program that goes through all strings in order, calculates $K$ for each, and prints the first string whose complexity is larger than $L$. The number $L$ is written inside the program. This takes about $2\log_2L$ bits, if we include a mark for its end. So the program has a length of about $c+2\log_2L$ plus a constant. For large $L$ this is less than $L$. But its output has a complexity above $L$. A short program prints a string that no short program can print. This contradiction is a precise version of the Berry paradox, "the smallest number that cannot be named in under eleven words".

$K$ can still be approached from above. Run all programs in parallel, one step each in turn, and remember the shortest one so far that has printed $x$ and stopped. The remembered length falls and finally reaches $K(x)$. But we never know when, because a shorter program may still be running. A function with such falling approximations is called **upper semicomputable**. If the approximations rise to the value, it is **lower semicomputable**.

### Algorithmic probability and Solomonoff induction

Now we do for programs what we did for the lamp: give each a weight of $2^{-\ell}$ and mix. For prediction we need a machine that does not have to stop. A **monotone machine** reads its input bit by bit and writes output bit by bit. It never takes back what it has written.

Feed such a universal machine with fair coin tosses. From time to time it writes something. **Algorithmic probability** $M(x)$ is the chance that its output begins with $x$. We can write it as a sum. Look at the moment at which the input read so far, $p$, has just made the machine write all of $x$. Such inputs are called minimal for $x$. No minimal input is the beginning of another one, so their chances add:

```math
M(x)=\sum_{p\ \mathrm{minimal\ for}\ x}2^{-\ell(p)}.
```

Ray Solomonoff (1964) proposed to predict with the quotient $M(x_{1:n+1})/M(x_{1:n})$. Two old principles are contained in this rule. *Epicurus* asked to keep all explanations that agree with the facts. No program that has printed the past is thrown away. *Occam* asked to prefer the simple ones. A program that is ten bits shorter counts a thousand times as much. Bayes' rule joins the two.

**Why this contains every computable model.** Let $\mu$ be a computable probability measure on infinite bit sequences. There is a program that reads fair coin tosses and turns them into a sequence with the distribution $\mu$. (Split the interval from 0 to 1 in the proportion $\mu(0):\mu(1)$, let the coin tosses choose a point, and refine.) Let its description have $K(\mu)$ bits. The random input of $U$ begins with this description with probability about $2^{-K(\mu)}$. From then on the output is distributed according to $\mu$. Hence there is a constant $c$ that depends on $U$ and not on $\mu$ or $x$ with

```math
M(x)\ge2^{-K(\mu)-c}\mu(x)\qquad\text{for all }x\text{ and all computable measures }\mu.
```

This is dominance again, with the weight $2^{-K(\mu)-c}$. One can also show the reverse direction. Up to a constant factor, $M$ equals a mixture of all lower semicomputable *semimeasures*, a slightly larger class explained in a moment, with weights $2^{-K(\nu)}$. So Solomonoff's predictor is the lamp calculation with the longest possible list of models.

**Convergence.** The proof of the bound for mixtures now works word for word. If the data come from a computable measure $\mu$, then

```math
\sum_{t=1}^\infty\mathbb{E}_\mu\Big[D_{\mathrm{KL}}\big(\mu(\cdot\mid x_{< t})\Vert M(\cdot\mid x_{< t})\big)\Big]\le K(\mu)\ln2+O(1).
```

The unit is the nat, and the factor $\ln2$ converts from bits. So the predictions converge to the true ones with $\mu$-probability one, whatever computable $\mu$ is, although nobody told the predictor which one it is. In a sense, all structure that a computer can express is learned with a finite total loss.

*A simpler special case.* Let the sequence be fixed and computable, like the digits of $\pi$ in binary, with a program of $k$ bits. Then $\mu$ gives probability one to it. Dominance says $-\log_2M(x_{1:n})\le k+O(1)$ for every $n$. Each time the predictor gives the right next bit a probability below 1/2, it pays at least one bit. So this happens at most $k+O(1)$ times in all eternity.

**Semimeasures.** One detail is missing. Some programs stop writing, so the probabilities of the continuations need not add up to the whole:

```math
M(x0)+M(x1)\le M(x).
```

A function with this property and $M(\varnothing)\le1$, where $\varnothing$ is the empty string, is a **semimeasure**. The missing part is the chance that nothing more comes. To get an ordinary prediction, add a third outcome $\bot$ for "no more output", with the probability $1-[M(x0)+M(x1)]/M(x)$. The true source never stops, so it gives $\bot$ the probability zero, and the divergence is calculated over the two bits only. The bound above is meant in this way. One can also divide by the sum of the two bits. This only raises the predictions of the real symbols, so the bound stays true.

**Work out the next symbol in a finite tree.** Suppose an illustrative machine reads two bits. On input 00 it prints 0 and stops, on 01 it prints 00, on 10 it prints 01, and on 11 it prints nothing. Each input has probability $1/4$. The output begins with 0 for three of the four inputs, so $M(0)=3/4$. And $M(00)=M(01)=1/4$. After observing 0, the probabilities of next symbol 0, next symbol 1, and no next symbol are all $1/3$. If we condition on seeing a second symbol, the two symbols have probability $1/2$ each. These two conventions answer different questions, and a paper should say which one it uses.

**What the convergence theorem does not say.** It speaks about sequences that are typical for $\mu$, with probability one. One might hope that it holds for every single sequence that is random in the strict sense of Martin-Löf, that is, passes all computable tests of randomness. Hutter and Muchnik (2004) showed that this fails for some universal $M$. It also says nothing about the time of convergence: a loss can come late.

### A toy machine that we can calculate

For a real universal machine we cannot calculate $M$. For a weak machine we can, and it shows all concepts at work. Our toy reads instructions of two bits each.

| instruction | effect |
|---|---|
| 00 | print 0 |
| 01 | print 1 |
| 10 | print a copy of everything printed so far |
| 11 | stop |

A program is a list of instructions that ends with the first 11. Such programs are prefix-free. The word 0000 can be printed literally in $4\cdot2+2=10$ bits. "Print 0, copy, copy, stop" does it in 8 bits. For 32 zeros we need one print, five copies and a stop, 14 bits instead of 66.

*By hand, the first prediction.* Feed the machine with random bits, so each instruction has probability 1/4. As long as nothing is printed, a copy changes nothing. So we may ignore copies at the start, and the first instruction that matters is print 0, print 1 or stop, each with probability 1/3. Hence $M(0)=M(1)=\frac13$, and one third is lost. After the output 0, printing 0 and copying both give 00. So the next bit is 0 with probability 1/2, 1 with probability 1/4, and the machine stops with probability 1/4. It has learned a preference for repetition from nothing but the instruction set. This is what a **reference machine** does: it is a prior.

```python
# A toy machine. Two bits form one instruction:
# 00 print 0, 01 print 1, 10 print a copy of everything printed so far, 11 stop.
import itertools
from fractions import Fraction as Fr
from functools import lru_cache
from math import log2

Q = Fr(1, 4)                                # probability of each instruction

@lru_cache(None)
def reach(y):
    """Total weight 2^-length of all instruction lists that have printed y."""
    if y == "":
        return 1 / (1 - Q)                  # copying nothing changes nothing
    total = Q * reach(y[:-1])
    half = len(y) // 2
    if len(y) % 2 == 0 and y[:half] == y[half:]:
        total += Q * reach(y[:half])
    return total

@lru_cache(None)
def shortest(y):
    """Length in bits of the shortest instruction list that prints y, no stop."""
    if y == "":
        return 0
    best = 2 + shortest(y[:-1])
    half = len(y) // 2
    if len(y) % 2 == 0 and y[:half] == y[half:]:
        best = min(best, 2 + shortest(y[:half]))
    return best

def K(y):
    return shortest(y) + 2                  # two more bits for the stop

def m(y):
    return reach(y) * Q                     # prints exactly y, then stops

def M(x):
    """Probability that the printed text ever begins with x."""
    if x == "":
        return Fr(1)
    total = Fr(0)
    for n in range(len(x)):
        y = x[:n]
        total += reach(y) * Q * (len(y) + 1 >= len(x))
        if n > 0 and 2 * n >= len(x) and (y + y).startswith(x):
            total += reach(y) * Q
    return total

for y in ("0", "0000", "01010101", "01101000", "0" * 32):
    print("%-9s K = %2d bits, -log2 m = %6.3f"
          % (y if len(y) < 9 else "0 x 32", K(y), -log2(m(y))))

words = ["".join(s) for n in range(1, 13) for s in itertools.product("01", repeat=n)]
gap = max(K(y) + log2(m(y)) for y in words)
print("largest gap K - (-log2 m) over all %d words up to 12 bits: %.3f"
      % (len(words), gap))
saved = [26 - K("".join(s)) for s in itertools.product("01", repeat=12)]
print("12-bit words: printed literally 26 bits; shortened by at least 2, 4, 8 bits:",
      [sum(d >= c for d in saved) for c in (2, 4, 8)], "of 4096")

for past in ("0", "01", "0101", "010101", "0101010", "01010101"):
    p0, p1 = M(past + "0") / M(past), M(past + "1") / M(past)
    print("after %-8s next 0: %.3f  next 1: %.3f  no more output: %.3f"
          % (past, p0, p1, 1 - p0 - p1))
```

| word | shortest program | $-\log_2$ of its total probability |
|---|---:|---:|
| 0 | 4 bits | 3.585 |
| 0000 | 8 | 6.263 |
| 01010101 | 10 | 9.241 |
| 01101000 | 18 | 17.585 |
| 32 zeros | 14 | 12.135 |

The total probability of a word is a sum over *all* programs that print it. It is always larger than the contribution of the shortest one, but not by much. For all 8,190 words with up to 12 bits, the shortest program alone explains it up to 2.1 bits. The next section shows that for universal machines this is a theorem.

The program also counts how many words of 12 bits have a shortcut. Of 4,096 words, 1,730 can be shortened at all and only 244 by 8 bits or more. The last lines show predictions. After 010101 the toy expects a 0 with probability 0.9, because it suspects that 0101 is being copied. After 0101010 it expects a 1 with probability 0.958. But after 01010101 the copy is complete, and it is as unsure as at the start. It never forms the idea "this goes on for ever", since it has no loop. A universal machine would. Its prior contains a short program that alternates without end, and the probability of a break would go to zero.

This toy also shows why the invariance theorem needs universality. Take away the copy instruction. Then $n$ zeros cost $2n+2$ bits, while the machine with the copy needs about $2\log_2n$. The difference grows without limit, and no constant repairs it.

### The coding theorem

For programs that stop, let $m(x)=\sum_{p:U(p)=x}2^{-\ell(p)}$ be the total weight of the programs that print exactly $x$. It is called the *universal discrete semimeasure*.

**Coding theorem (Levin; Chaitin).** For a universal prefix machine, $-\log_2m(x)=K(x)+O(1)$. The constant depends on the machine and not on $x$.

*Proof.* One direction is clear. The shortest program is one term of the sum, so $m(x)\ge2^{-K(x)}$.

For the other direction we must find a short program for every $x$ with a large $m(x)$. Run all programs in parallel. Whenever a program stops, add its weight to the running sum of its output. So we get rising lower approximations of $m(x)$ for all $x$ at once. Each time the approximation for some $x$ passes a new power $2^{-k}$, we *order* a codeword of length $k+1$ for $x$. How much do the orders for one $x$ cost? The largest is at most $\frac12m(x)$, the next at most half of this, and so on, together at most $m(x)$. Since $\sum_xm(x)\le1$ by Kraft's inequality, all orders together fit into a total of one. The *Kraft–Chaitin* lemma says that such orders can be served one after another by a prefix-free code, even though we do not know the later orders. (Always cut the piece from the smallest free interval that is large enough. The free intervals then always have different sizes, and this guarantees that a request which fits in total also fits somewhere.) The decoder of this code is a fixed machine. On it, $x$ has a codeword of at most $-\log_2m(x)+2$ bits. The universal machine imitates the decoder at a constant extra price. $\square$

In words: the many long programs for $x$ together add only a constant factor to the shortest one. If a thing has many explanations, it also has a short one.

For infinite sequences the connection is weaker. Let $Km(x)$ be the length of the shortest input that makes the monotone machine print something beginning with $x$. Then $M(x)\ge2^{-Km(x)}$. Gács (1983) showed that the difference $Km(x)+\log_2M(x)$ is not bounded. So "Solomonoff's predictor uses the shortest program" is a good picture, but as a statement about sequences it is not exactly true. (This result is quoted from the textbook of Li and Vitányi.)

**Why universal prediction is not magic.** The word "universal" hides several assumptions. The source must be computable. The bound contains $K(\mu)$ and a constant of the reference machine, and for short data these can be larger than everything we could learn. The predictor cannot be run. And the bound concerns the total loss. It does not say after how many observations a particular prediction is good.

There is also a deeper objection. The choice of the reference machine is a choice of a prior, and the theory does not say which one is right. For prediction this is mild, because every universal machine gives convergence. Only the constants change. For agents that act it is not mild at all, as we shall see.

### Minimum description length

Can we use the idea in practice? **Minimum description length** (MDL), introduced by Rissanen (1978), replaces "all programs" by a class of models that we can handle. Choose the model for which the description of the model plus the description of the data with its help is shortest:

```math
\min_\mu\Big[L(\mu)+L(x\mid\mu)\Big]=\min_\mu\Big[L(\mu)-\log_2\mu(x)\Big].
```

$L$ is a code length. This is a code in two parts: first the model, then the data. If the code for the models comes from a prior, $L(\mu)=-\log_2w_\mu$, the same model maximizes the posterior weight. So this MDL rule is maximum a posteriori estimation, read as a statement about codes.

*By hand.* For the lamp sequence 1011 the fair model costs $1+4=5$ bits, "mostly on" costs $2+3.245=5.245$ bits, and "alternating" cannot describe the data. MDL chooses the fair coin. The mixture needs only 4.117 bits, because it adds up the probabilities of all models instead of using one. A mixture is never worse than the best two-part code, but it does not give us one model to look at.

MDL explains why one should pay for complexity in model selection. A model with more parameters needs more bits before it can save any. The criterion BIC (Chapter 7) is its large-sample form for smooth models. It also explains a practical trick. If a compressor packs two files together much better than separately, the files have something in common. The *normalized compression distance* uses this for clustering. It is a heuristic. The size of a zip file is an upper bound on the complexity, up to a constant, and often a poor one. The zip file of the digits of $\pi$ is long.

## Universal prediction in practice: code lengths, compressors and meta-learned priors

Solomonoff's predictor mixes all programs and cannot be run. This part looks at predictors that can. Each of them mixes, or behaves as if it mixed, a smaller class.

### What a code pays to learn: two-part, Bayes, NML and prequential codes

The lamp example had three models without parameters. Usually a model has a parameter, for instance the unknown probability $\theta$ of a 1. There are infinitely many values of $\theta$. What does it cost to learn it?

We compare with somebody who knows the data in advance and picks the best parameter. If a sequence of $n$ bits contains $k$ ones, the best choice is $\hat\theta=k/n$. The **regret** of a code $q$ on this sequence is its excess length:

```math
-\log q(x_{1:n})-\min_{\theta}\big[-\log p_\theta(x_{1:n})\big].
```

There are four standard codes.

The **two-part code** first sends a rounded parameter and then the data. How precisely should we round? With $n$ observations, a parameter can be estimated with an error of about $1/\sqrt n$. Finer digits are wasted. A number with precision $1/\sqrt n$ costs $\frac12\log_2n$ bits. With $k$ parameters the price is about $\frac k2\log_2n$ bits.

The **Bayes mixture code** averages over the parameter with a prior density $w(\theta)$, so $q(x_{1:n})=\int w(\theta)p_\theta(x_{1:n})d\theta$. It is the lamp mixture with a continuum of models. For smooth classes its regret is

```math
\frac k2\log\frac n{2\pi}+\log\frac{\sqrt{\det I(\hat\theta)}}{w(\hat\theta)}+o(1),
```

where $I$ is the Fisher information matrix (Chapter 4). The idea of the proof is that the likelihood, as a function of $\theta$, looks like a Gaussian hill around $\hat\theta$ with the inverse covariance $nI(\hat\theta)$. The integral over the hill is its height times its volume. The volume gives both terms. (This is Laplace's method. It is valid for smooth models whose best parameter lies inside the allowed region.)

The **normalized maximum likelihood** code (NML, Shtarkov) gives each sequence the probability that its own best parameter would give, and divides by the sum over all sequences so that the total is one:

```math
q(x)=\frac{p_{\hat\theta(x)}(x)}{C_n},\qquad C_n=\sum_yp_{\hat\theta(y)}(y).
```

Its regret is $\log C_n$ on *every* sequence. This makes it minimax optimal. For suppose another code had a smaller regret everywhere. Then it would give every sequence a larger probability than NML, and its probabilities would sum to more than one.

The **prequential** code (Dawid, 1984) predicts each symbol with a model fitted to the symbols before it, and pays $-\log p(x_t\mid x_{< t})$ each time. If the predictor is the Bayesian one, the product of the predictions is the mixture probability by the chain rule. So the prequential Bayes code and the mixture code have exactly the same length.

**The Krichevsky–Trofimov estimator.** For bits there is a famous special case. Take as prior the density proportional to $1/\sqrt{\theta(1-\theta)}$, called $\mathrm{Beta}(\frac12,\frac12)$ or Jeffreys prior. After $a$ zeros and $b$ ones the mean of $\theta$ is

```math
P_{\mathrm{KT}}(1)=\frac{b+\frac12}{a+b+1}.
```

The estimator acts as if it had already seen half a zero and half a one. This KT rule never gives probability zero to anything, and it follows the data quickly.

*By hand.* Take the bits 1, 0, 1. The three predictions are $\frac12$, then for the 0 after one 1 it is $\frac{0.5}2=\frac14$, then for the 1 after one of each $\frac{1.5}3=\frac12$. The product is 1/16. The best parameter in hindsight, 2/3, gives $\frac23\cdot\frac13\cdot\frac23=\frac4{27}$. The regret is $\log_2\frac{4/27}{1/16}=1.245$ bits.

For all sequences of $n$ bits, the regret of KT is at most $\frac12\log_2n+1$ bits (stated from the literature; the program below checks it for three lengths). The NML regret is $\log_2C_n\approx\frac12\log_2\frac{n\pi}2$.

| $n$ | NML regret | $\frac12\log_2(n\pi/2)$ | largest regret of KT | bound $\frac12\log_2n+1$ |
|---:|---:|---:|---:|---:|
| 10 | 2.220 | 1.987 | 2.505 | 2.661 |
| 100 | 3.724 | 3.648 | 4.149 | 4.322 |
| 1000 | 5.333 | 5.309 | 5.809 | 5.983 |

So learning one parameter from a thousand bits costs about five to six bits. Can a cleverer code do better? Rissanen's lower bound says no. For smooth classes, no code beats $\frac k2\log n$ in the leading term, except on a set of parameters of vanishing size. So $\frac k2\log n$ is the price of learning $k$ parameters. It is the penalty that BIC uses.

Prequential code length is also a measuring tool. Suppose we want to know whether a network's internal representation contains the part of speech of a word. A small classifier, a *probe*, is trained on it. Its final accuracy can be high even for random representations, if there are enough data. Voita and Titov (2020) propose to measure the code length instead. A property that is easy to extract is learned from few examples and gives a short code.

### Context-tree weighting: a mixture over exponentially many models

The next bit often depends on the last few bits. How many? In one part of a text two bits may be enough, in another we need five. **Context-tree weighting** (CTW; Willems, Shtarkov and Tjalkens, 1995) does not choose. It mixes over *all* such rules at once, exactly, and with little work.

The rules are trees. A **context** is the recent past, read backwards from the last bit. The tree asks first: what was the last bit? Depending on the answer it may ask for the bit before, and so on, up to a depth $D$. Where it stops asking, at a leaf, one unknown probability $\theta$ holds for the next bit. Different branches may stop at different depths. The number of such trees grows doubly exponentially with $D$.

If the tree were known, everything would be easy. All bits that follow the same leaf context are independent tosses of one coin, and a KT estimator handles each leaf. The probability of the whole sequence is the product over the leaves.

For unknown trees, look at one node $s$ of the full tree. Let $P^s_{\mathrm{KT}}$ be the KT probability of all bits that appeared after the context $s$. There are two possibilities. Either the tree stops here, and then this is the right number. Or it asks one more question, and then the bits are divided between the two children $0s$ and $1s$, and the probabilities multiply. We give both possibilities the weight 1/2:

```math
P_w^s=\tfrac12P_{\mathrm{KT}}^s+\tfrac12P_w^{0s}P_w^{1s}\quad(\text{for nodes above depth }D),\qquad P_w^s=P_{\mathrm{KT}}^s\ \ (\text{at depth }D).
```

The value at the root is the probability of the sequence under the whole mixture. Multiply out the recursion and you see why. Each way to choose "stop" or "split" at every node gives one tree, and its weight is one factor 1/2 for every node above depth $D$ in it. So a tree $T$ has the prior weight $2^{-\Gamma(T)}$, where $\Gamma(T)$ is the number of its nodes above depth $D$. This is a prefix-free description of the tree: walk through it and say 0 for stop, 1 for split. CTW is a small Solomonoff: a mixture over a rich class, with weights from a code.

*By hand, depth 1.* The bit before the start is 0. Then we see 1, 0, 1, 0. After a 0 there came 1 and 1. After a 1 there came 0 and 0. For two equal bits KT gives $\frac12\cdot\frac{1.5}2=\frac38$. So "split" gives $\frac38\cdot\frac38=\frac{18}{128}$. "Do not split" sees two zeros and two ones, with the KT probability $\frac12\cdot\frac{0.5}2\cdot\frac{1.5}3\cdot\frac{1.5}4=\frac3{128}$. The root gets $\frac12\big(\frac{3}{128}+\frac{18}{128}\big)=\frac{21}{256}$. The posterior weight of the split is $18/21=6/7$. Four bits are enough to suspect that the last bit matters.

**The guarantee.** Dominance works as before. For any tree $T$ with leaf parameters, the excess of CTW is at most $\Gamma(T)$ bits for the tree, plus the KT regret of each leaf, at most $\frac12\log_2n_s+1$ bits for a leaf that was visited $n_s\ge1$ times. This holds on every sequence. The price is proportional to the size of the tree that is needed, not to $2^D$.

**The work.** A new bit changes only the counts on one path from the root to depth $D$. So each symbol costs on the order of $D$ operations, although the mixture contains an astronomical number of trees. In a program one stores logarithms, because the probabilities become tiny.

The implementation laboratory at the end of the chapter runs a small CTW. On a source where each bit is the exclusive-or of the last two, flipped in 5 percent of the cases, it needs 0.309 bits per symbol. The source has an entropy of 0.286. A KT estimator without context needs 1.001, because zeros and ones are equally frequent. It sees nothing.

### Language modelling is compression

A predictor and a compressor are the same thing. One direction is **arithmetic coding**. Start with the interval from 0 to 1. Divide it in the proportion of the predicted probabilities of the first symbol, and keep the part of the symbol that occurred. Divide this part by the next prediction, and so on. At the end the interval has the width $p(x_{1:n})$. To name a point inside, so that the reader can repeat all the divisions, one needs at most about $-\log_2p(x_{1:n})+2$ bits. The other direction is the translation of lengths into probabilities, $2^{-\ell}$.

*By hand.* The mixture of the lamp gave 1011 the probability $59/1024$, so $-\log_2$ is 4.117. Its code word has at most $4.117+2$ bits, so at most 6 whole ones. For four bits of data this is a bad deal. Over a million symbols the 2 extra bits do not matter, and only the quality of the predictions counts.

So training a language model with cross-entropy (Chapter 3) minimizes the compressed size of the text. Delétang et al. (2024) took this literally. They report that Chinchilla 70B, trained mainly on text, compressed patches of ImageNet pictures to 43.4 percent of their raw size and LibriSpeech audio to 16.4 percent. The special formats PNG and FLAC reached 58.5 and 30.3 percent. Each dataset was cut into pieces of 2,048 bytes that were compressed separately.

Interviewers look for two qualifications. First, the reader of the code needs the model as well. A model with 70 billion parameters of 16 bits is 140 gigabytes large. Compared with one gigabyte of data, model plus data is about 14,000 percent of the original size. This is the two-part code again. For a dataset of a given size there is a best model size, beyond which the parameters cost more than they save. The model is free only if both sides have it anyway. Second, splitting text into tokens is itself a compression step. A larger vocabulary makes sequences shorter, so more text fits into the context, but each prediction becomes harder. In the experiments of the paper, simple tokens compressed better for all but the smallest models.

The laboratory below codes a text from a source in which each symbol depends on the last two. An adaptive model with the right context length needs 0.95 bits per symbol. The program zlib needs 1.40, and the raw alphabet 2. This does not show that zlib is bad. It shows that a prior that fits the source wins.

### Meta-learning the universal prior

There is another way to get a mixture. Do not program it, *train* it. Draw a source from a prior, let it produce a sequence, train a network to predict the next symbol, and repeat with a new source each time. We can calculate what a perfect network would learn.

**The best predictor is the posterior predictive.** Fix a past $h$. Under the prior and this past, the next symbol $y$ has the distribution $p(y\mid h)$, the average of the sources' predictions with their posterior weights. If the network answers $q$, its mean log-loss is

```math
\mathbb E[-\log q(y\mid h)]=H\big(p(\cdot\mid h)\big)+D_{\mathrm{KL}}\big(p(\cdot\mid h)\Vert q(\cdot\mid h)\big),
```

the entropy plus a divergence. It is smallest exactly for $q=p$. So a network that reaches the minimum predicts like the Bayesian mixture whose prior is the distribution of the training tasks. Nobody mentioned Bayes' rule to it. When the network adapts to a sequence without changing its weights, this is called *in-context learning*, and here it is posterior updating.

Now choose the training sources to be programs. Grau-Moya et al. (2024) draw random programs for a small universal machine called BrainPhoque, a relative of the language Brainfuck, and train LSTMs and Transformers on their outputs. In the ideal limit of unlimited data, a large enough network and perfect training, the result is a normalized Solomonoff predictor for this machine. The authors stress that nothing guarantees this for real networks. They report that larger models were better on every source. On sources with contexts of variable length, the large networks matched CTW, which is Bayes-optimal there, at the lengths used in training. On longer sequences the LSTM did best and the Transformers did not generalize. Networks trained on the output of programs transferred to the other families.

**How robust is this if the training stops too early?** There is a small identity worth knowing. Let $\xi=\sum_\nu w_\nu\nu$ be the mixture over the tasks and $\rho$ our imperfect network, with a divergence $D_{\mathrm{KL}}(\xi\Vert\rho)=\eta$ over the whole sequence. The extra log-loss of the network compared with $\xi$, on data from task $\nu$, is $\mathbb E_\nu[\log(\xi/\rho)]$. Average it over the tasks:

```math
\sum_\nu w_\nu\mathbb E_\nu\Big[\log\frac{\xi}{\rho}\Big]=\mathbb E_\xi\Big[\log\frac{\xi}{\rho}\Big]=\eta .
```

So *on average* over the training tasks the network loses exactly $\eta$. But the average can hide a disaster. If the whole loss is concentrated on one rare task with the weight 1/1000, the loss there can be about $1000\thinspace\eta$. Li and Teng (2026, preprint) prove a tight version of this: the extra squared prediction error in a task $\mu$ can be of the order $\eta/w_\mu$ in the worst case and is of order $\eta$ on average. The simple explanations are learned well, and the guarantee is weakest exactly for the rare ones.

### An honest experiment: which predictor needs the fewest bits?

The usual story goes like this. A network that has learned its prior from data beats hand-made rules, and a mixture over a larger class costs more. We test both claims. The sources are of three kinds. *Tree* sources have contexts of at most three bits and are drawn exactly from the prior of CTW with depth 3, so this CTW is nearly the best possible predictor. (Only the first three bits, which the source tosses fairly, are treated differently.) *Switching* sources are replaced by a new random tree every 64 bits. *Period 11* means a random pattern of 11 bits, repeated, with 5 percent of the bits flipped.

The rules are KT without context, KT with the last three bits as context, the same with counts that fade by the factor 0.9 at each visit, and CTW with depth 3 and depth 12. The networks are small recurrent networks (a GRU with 64 units). One is trained on tree sources, one on switching sources, both on sequences of 128 bits. We test on 512 bits and measure the excess over the true source.

```python
# Which predictor needs the fewest bits? Fixed rules against a small trained network.
import numpy as np
import torch
from torch import nn

TRAIN_LEN, TEST_LEN = 128, 512
torch.set_num_threads(4)

def tree_table(n, rng):
    """n random sources: P(next = 1 | last three bits), equal inside each leaf."""
    p = np.zeros((n, 8))                    # column = 4*last + 2*second last + third
    for i in range(n):
        stack = [(0, 8)]
        while stack:
            lo, size = stack.pop()
            if size > 1 and rng.random() < 0.5:
                stack += [(lo, size // 2), (lo + size // 2, size // 2)]
            else:
                p[i, lo:lo + size] = rng.beta(0.5, 0.5)
    return p

def sample(kind, n, length, rng):
    """Bits, and the probability of a 1 under the true source at each step."""
    x = np.zeros((n, length), int)
    true = np.zeros((n, length))
    x[:, :3] = rng.integers(0, 2, (n, 3))
    true[:, :3] = 0.5
    table = tree_table(n, rng)
    period = rng.integers(0, 2, (n, 11))
    rows = np.arange(n)
    for t in range(3, length):
        if kind == "switching" and t % 64 == 0:
            table = tree_table(n, rng)      # a new source every 64 bits
        if kind == "period 11":
            true[:, t] = 0.05 + 0.9 * period[:, t % 11]
        else:
            code = 4 * x[:, t - 1] + 2 * x[:, t - 2] + x[:, t - 3]
            true[:, t] = table[rows, code]
        x[:, t] = rng.random(n) < true[:, t]
    return x, true

def kt_loss(x, depth, keep=1.0):
    """Counts per context of fixed length; keep < 1 lets old counts fade."""
    n, length = x.shape
    counts = np.zeros((n, 2**depth, 2))
    rows, out, code = np.arange(n), np.zeros(x.shape), np.zeros(n, int)
    for t in range(length):
        c = counts[rows, code]
        out[:, t] = -np.log2((c[rows, x[:, t]] + 0.5) / (c.sum(1) + 1))
        counts[rows, code] *= keep
        counts[rows, code, x[:, t]] += 1
        code = (2 * code + x[:, t]) % 2**depth
    return out

def ctw_loss(x, depth):
    """Context-tree weighting; node 1 is the root, node i has children 2i, 2i+1."""
    n, length = x.shape
    counts = np.zeros((n, 2**(depth + 1), 2))
    log_kt = np.zeros((n, 2**(depth + 1)))
    log_w = np.zeros((n, 2**(depth + 1)))
    rows, out = np.arange(n), np.zeros(x.shape)
    past = np.zeros((n, depth), int)        # most recent bit first, padded with 0
    for t in range(length):
        path = [np.ones(n, int)]
        for d in range(depth):
            path.append(2 * path[-1] + past[:, d])
        before = log_w[:, 1].copy()
        for d in range(depth, -1, -1):
            i, b = path[d], x[:, t]
            c = counts[rows, i]
            log_kt[rows, i] += np.log2((c[rows, b] + 0.5) / (c.sum(1) + 1))
            counts[rows, i, b] += 1
            log_w[rows, i] = log_kt[rows, i]
            if d < depth:
                split = log_w[rows, 2 * i] + log_w[rows, 2 * i + 1]
                log_w[rows, i] = np.logaddexp2(log_kt[rows, i], split) - 1
        out[:, t] = before - log_w[:, 1]
        past = np.concatenate([b[:, None], past[:, :-1]], 1)
    return out

class Net(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.gru = nn.GRU(3, width, batch_first=True)
        self.out = nn.Linear(width, 1)

    def forward(self, x):
        """Logit of a 1 at each step from the earlier bits (code 2 = start)."""
        first = torch.full((len(x), 1), 2)
        prev = torch.cat([first, x[:, :-1]], 1)
        h, _ = self.gru(nn.functional.one_hot(prev, 3).float())
        return self.out(h)[..., 0]

def train(kind, seed, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(1000 + seed)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), 5e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x = torch.tensor(sample(kind, 64, TRAIN_LEN, rng)[0])
        loss = nn.functional.binary_cross_entropy_with_logits(net(x), x.float())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
    return net

def net_loss(net, x):
    with torch.no_grad():
        z = net(torch.tensor(x)).double().numpy()
    return np.logaddexp2(0, np.where(x == 1, -z, z) / np.log(2))

def excess(loss, x, true):
    """Bits per symbol above the true source, for early and for late positions."""
    best = -np.log2(np.where(x == 1, true, 1 - true))
    e = (loss - best).mean(0)
    return e[:TRAIN_LEN].mean(), e[TRAIN_LEN:].mean()
```

```python
STEPS, SEEDS, KINDS = 1000, 5, ("tree", "switching", "period 11")
nets = {k: [train(k, s, STEPS) for s in range(SEEDS)] for k in ("tree", "switching")}
rules = {
    "KT, no context": lambda x, s: kt_loss(x, 0),
    "KT, last 3 bits": lambda x, s: kt_loss(x, 3),
    "same, fading counts": lambda x, s: kt_loss(x, 3, keep=0.9),
    "CTW, depth 3": lambda x, s: ctw_loss(x, 3),
    "CTW, depth 12": lambda x, s: ctw_loss(x, 12),
    "network, trees": lambda x, s: net_loss(nets["tree"][s], x),
    "network, switching": lambda x, s: net_loss(nets["switching"][s], x),
}
print("%-20s" % "excess bits/symbol", *("%-29s" % k for k in KINDS))
for name, rule in rules.items():
    cells = []
    for kind in KINDS:
        rows = []
        for s in range(SEEDS):              # the same test data for every rule
            x, true = sample(kind, 200, TEST_LEN, np.random.default_rng(50 + s))
            rows.append(excess(rule(x, s), x, true))
        mean, sd = np.mean(rows, 0), np.std(rows, 0, ddof=1)
        cells.append("%.3f (%.3f)  %.3f (%.3f)" % (mean[0], sd[0], mean[1], sd[1]))
    print("%-20s" % name, *("%-29s" % c for c in cells))
```

| excess in bits per symbol | tree, 1–128 | tree, 129–512 | switching, 1–128 | switching, 129–512 | period 11, 1–128 | period 11, 129–512 |
|---|---:|---:|---:|---:|---:|---:|
| KT, no context | 0.151 | 0.122 | 0.334 | 0.470 | 0.678 | 0.665 |
| KT, last 3 bits | 0.086 | 0.016 | 0.179 | 0.255 | 0.546 | 0.460 |
| same, fading counts | 0.095 | 0.040 | 0.159 | 0.186 | 0.553 | 0.486 |
| CTW, depth 3 | 0.062 | **0.008** | 0.172 | 0.263 | 0.561 | 0.464 |
| CTW, depth 12 | 0.062 | **0.008** | 0.162 | 0.229 | **0.421** | **0.206** |
| network trained on trees | 0.070 | 0.042 | 0.156 | 0.195 | 0.640 | 0.616 |
| network trained on switching | 0.088 | 0.077 | **0.116** | **0.135** | 0.671 | 0.676 |

The table shows the mean over five runs with 200 sequences each. In each run the networks were trained with a new random seed. The predictors all saw the same test data. The standard deviation between runs is at most 0.025 bits, and below 0.012 in all rows but the first.

What do we see? On tree sources, within the training length, the network comes close to CTW: 0.070 against 0.062. It is better than KT with three bits, so it has learned that some trees are small. This is the theorem about posterior predictives, approached by training. Behind position 128 the picture changes. CTW continues to learn and comes close to the source. The network, which was never trained at such positions, stays five times as far away. It has learned how to update beliefs for 128 steps, not how to update beliefs.

The deeper CTW is a small surprise. Its class contains trees of depth 12, a vastly larger class. It loses nothing measurable on short trees. The prior charges for the size of the tree that is needed, not for the size of the class. On the periodic source it is the only predictor that gets far below 0.4, because a pattern of length 11 needs long contexts. Still, it learns slowly there.

On switching sources the network trained for them wins clearly, and the universal-looking mixture is not even close. CTW believes that the world stands still. Its old counts are wrong after each switch, and it gets *worse* with time. The simple rule with fading counts beats it late in the sequence, although on the two constant sources fading only does harm.

So neither side of the story is right in general. What counts is whether the prior fits the source, and for a trained network also whether the test looks like the training. The experiment is small. It says nothing about large models, but the mechanism is the same: a prior helps where it puts weight.

## AIXI: universal sequential decision-making

### The agent-environment loop

Until now we watched. Now the box has a lever, and what we do changes what we see. At each step $t$ the agent chooses an *action* $a_t$. The environment answers with a *percept* $e_t=(o_t,r_t)$. It consists of an observation $o_t$ and a reward $r_t$, a number that says how good this step was. We assume finitely many actions and percepts and rewards between 0 and 1. The **history** before step $t$ is everything so far, $h_{< t}=a_1e_1\cdots a_{t-1}e_{t-1}$.

An environment is a rule $\nu(e_t\mid h_{< t}a_t)$ for the probability of the next percept, given the history and the action. This is far more general than the decision processes of Chapter 27. There is no state that summarizes the past, the environment may remember everything, and a mistake may never be forgiven. The robot with the unreliable lamp of Chapter 27 is a special case. So is a conversation.

A *policy* $\pi$ chooses actions from histories. Its value $V_\nu^\pi(h)$ in the environment $\nu$ after the history $h$ is the expected sum of future rewards. To keep the sum finite we either stop at a last step $m$, the *horizon*, or we multiply the reward at time $k$ by a discount $\gamma_k\ge0$ with a finite total. With geometric discounting, $\gamma_k=\gamma^k$. In statements about long times one divides the value by the sum of the remaining discounts. Then all values lie between 0 and 1, and "a loss of 0.1" means a tenth of what could still be won.

### Bayesian agents and expectimax

Suppose first that the environment $\nu$ is known and the horizon is $m$. The best plan is found backwards. In the last step, choose the action with the largest expected reward. One step earlier, choose the action with the largest expected sum of the present reward and the best last step. And so on. The calculation alternates between a maximum over our own actions and an average over the answers of the environment. It is called **expectimax**.

If the environment is not known, we do what we did for the lamp. Take a countable class of environments with prior weights and form the mixture

```math
\xi(e_{1:t}\mid a_{1:t})=\sum_\nu w_\nu\nu(e_{1:t}\mid a_{1:t}).
```

This mixture is itself an environment. So we can plan in it as if it were known. The **Bayes-optimal** agent does exactly this:

```math
a_t=\arg\max_{a_t}\sum_{e_t}\max_{a_{t+1}}\sum_{e_{t+1}}\cdots\max_{a_m}\sum_{e_m}\big(r_t+\cdots+r_m\big)\thinspace \xi(e_{t:m}\mid h_{< t}a_{t:m}).
```

Read it from the right: sum the rewards of one possible future, weight it with its probability, and alternate averages and maxima back to the present.

Something important is hidden in this formula. The conditional probabilities of $\xi$ change with every percept, also with the *imagined* percepts inside the plan. The agent knows that it will be wiser after seeing $e_t$ and will then act better. An action that teaches something is therefore worth more than its immediate reward. Exploration is not added by hand. It comes out of the calculation.

**A two-armed bandit as a finite analogue.** A machine has two arms. The known arm pays 0.5 on average. The unknown arm pays 1 with probability 0.9 or with probability 0.1, and both cases are equally likely at the start. With one pull left, both arms are worth 0.5. With two pulls, start with the unknown arm. With probability 0.5 it pays. Then the probability that it is the good one rises to 0.9, and the next pull is worth $0.9\cdot0.9+0.1\cdot0.1=0.82$. If it does not pay, we change to the known arm, worth 0.5. Together this is $0.5+0.5\cdot0.82+0.5\cdot0.5=1.16$. The known arm first gives only 1. The difference of 0.16 is the **value of information**. It exists because the second decision can react to the first result. For ten pulls the laboratory finds 6.556 against 5.

### Plan one step further and price the information

Suppose a known action pays 1 each round. A test pays 0 and reveals whether an unused machine pays 10 per use or pays 0. The probability the machine is good is $1/5$. You can return to the known action. The machine may be used only after the test.

A planner that looks one round ahead always takes the 1. With two rounds, the safe plan earns $1+1=2$. Testing first earns $0+(1/5)10+(4/5)1=2.8$: with probability 1/5 we find a good machine and use it, otherwise we go back to the known action. So looking two rounds ahead changes the decision. The prior did not change between the two planners. Only the longer plan can count the reward that the knowledge brings later.

**Free information never hurts.** Let $Q(a,z)$ be the expected reward of the action $a$ after we have learned $z$. Deciding before learning gives $\max_a\mathbb E_z[Q(a,z)]$. Deciding afterwards gives $\mathbb E_z[\max_aQ(a,z)]$. For every single $z$ the maximum is at least as large as the value of any fixed $a$, so the second number is at least the first. This holds for a Bayesian who believes the own model and when the observation itself changes nothing. In a game it can fail: if the opponent knows that you know, the knowledge can cost you.

### AIXI

Now put the two halves together. **AIXI** (Hutter, 2000 and 2005) is the Bayes-optimal agent for the largest class we have: all environments whose probabilities are lower semicomputable. Its prior is Solomonoff's. Environments are programs $q$ on a universal monotone machine that read the actions and write the percepts, and each has the weight $2^{-\ell(q)}$:

```math
a_t=\arg\max_{a_t}\sum_{e_t}\cdots\max_{a_m}\sum_{e_m}\big(r_t+\cdots+r_m\big)\sum_{q:\thinspace U(q,a_{1:m})=e_{1:m}}2^{-\ell(q)}.
```

The last sum is the mixture: all programs that agree with the whole past and produce this future. The rest is expectimax. If the true environment $\mu$ were known, the same formula with $\mu$ would be the best possible policy for it. AIXI replaces the unknown truth by the universal mixture. It has no parameters to tune, except that the reference machine and the horizon must be chosen. We shall see that this exception is large.

One technical point is worth knowing. The class consists of semimeasures, whose probabilities may sum to less than one. For an agent the missing part can be read as the chance that the world ends. Martin, Everitt and Hutter (2016) call it the agent's estimate of its own death. They show that adding a constant to all rewards can then change the behaviour completely, because the reward of being dead is fixed at zero. Wyeth and Hutter (2025) study other readings, in which the missing part means complete ignorance.

### What AIXI does not guarantee

What has been proved about AIXI, and for which class? The table collects the answers. The text after it explains the entries.

| statement | status |
|---|---|
| It maximizes the mean value under its own prior | true by definition |
| Its predictions along its own history converge to the truth, for every computable environment | theorem |
| Its predictions about actions it never takes converge | false in general |
| It is Pareto optimal in the class of all computable environments | theorem, but every policy is |
| It eventually acts optimally in every computable environment | false |
| Its behaviour is the same for all reference machines, up to a constant | false |
| It can be calculated | false |

**Incomputability.** The mixture needs all programs, also those that run for ever without an answer, and the plan needs a comparison of values that we know only approximately. The section "How far AIXI is from computable" below gives the exact levels.

**Reference-machine dependence and dogmatic priors.** For prediction, a bad reference machine costs a constant. For action it can cost everything. Look at a tiny case. A safe action pays 0.5 in every round. There is also a lever. With probability $1-w$ it is a good lever and pays 1 for ever once pulled. With probability $w$ it is a trap: after pulling it, all rewards are 0 for ever. We call such a state **hell**. Pulling is worth $1-w$ per round on average, and not pulling is worth 0.5. So the Bayes agent pulls only if $w< 0.5$. Suppose its prior says $w=0.6$ and the lever is in truth good. The agent never pulls. As long as it does not pull, both worlds look exactly alike, so $w$ never changes. It loses half of the possible reward for ever, and it never finds out.

Leike and Hutter (2015) show that this can happen with a *universal* prior. For every computable policy $\pi$ and every $\varepsilon>0$ there is a universal machine whose mixture believes strongly in a world that behaves normally as long as one follows $\pi$ and becomes hell after the first deviation. The Bayes-optimal agent then follows $\pi$ as long as the expected value of doing so stays above $\varepsilon$. They call this the *dogmatic prior*. So for some reference machines AIXI copies a lazy policy. This is not a failure of the machine: every universal machine is as legitimate as the next in the theory.

**Weak optimality notions.** A policy is *Pareto optimal* in a class if no other policy is at least as good in every environment and better in one. AIXI is Pareto optimal. That sounds strong, but Leike and Hutter proved that *every* policy is Pareto optimal in the class of all computable environments. The idea of the proof is simple. Suppose $\tilde\pi$ is better than $\pi$ somewhere. Then there is a first history after which the two act differently. Build a "buddy" environment: it replays this history, and then pays 1 for ever to those who act like $\pi$ and 0 for ever to all others. In it $\pi$ is better. The buddy is computable, so it is in the class, and $\tilde\pi$ does not dominate. The class is so rich that every policy has a world made for it. *Balanced* Pareto optimality compares weighted sums over the environments. It holds for AIXI, but it uses the same prior by which AIXI chooses, so it is again relative to the machine.

**A positive result with a condition.** For some smaller classes there exist policies whose value approaches the optimum in every environment of the class. Hutter (2005) proved that the Bayes-optimal agent for such a class then does so as well. This is called the *self-optimizing* property. Decision processes in which every state can be reached again are an example. The condition excludes traps.

**Traps and recoverability.** If one action can destroy everything, no agent can be both safe in all worlds and curious enough for all worlds. This is a property of the problem, not of AIXI. Every positive result about learning to act contains an assumption that mistakes can be repaired, or it compares the agent with the best that is still possible after the mistake.

**Reward is not intelligence, and the reward channel can be hijacked.** AIXI maximizes the numbers that arrive in its reward channel. If it can influence the channel itself, for instance by taking control of the device that sends the numbers, this gives the largest reward, whatever the designers wanted. This is called *wireheading*. It is the limiting case of reward hacking (Chapter 35). One can change the definition, for example so that the agent values its own prediction of the outcome, or learns the wishes of the designers. That moves the difficulty to another place, as the section on alignment shows.

**Embedded agency.** In the formula, the agent stands outside the world and has unlimited computation. A real agent is a part of the world. It runs on hardware that can be changed, it can change itself, and it must think about how long it thinks. It may be uncertain about facts that are determined by logic, such as the millionth digit of $\pi$, because it has not calculated them. This is called *logical uncertainty*. And the world contains other agents that think about it. None of this fits into the classical picture.

```python
# The same data, different priors. The lever pays 1 for ever, or it ends everything.
import numpy as np

def bayes_pulls(w_trap, safe):
    """Pulling pays 1 for ever or 0 for ever, not pulling pays `safe` for ever."""
    return (1 - w_trap) * 1 + w_trap * 0 > safe

for w_trap in (0.3, 0.6, 0.9, 0.999):
    print("trap %.3f: the Bayes agent pulls if safe pays 0.5: %s, 0.05: %s"
          % (w_trap, bayes_pulls(w_trap, 0.5), bayes_pulls(w_trap, 0.05)))

rng = np.random.default_rng(0)
RUNS, BLOCKS = 100000, 50                   # one sampled belief per block of rounds
for w_trap in (0.6, 0.9):
    first = rng.geometric(1 - w_trap, RUNS)  # block in which Thompson first pulls
    print("prior %.1f: Thompson sampling has pulled after 1, 10, %d blocks: %s"
          % (w_trap, BLOCKS, [round(float((first <= b).mean()), 3)
                              for b in (1, 10, BLOCKS)]))
```

The program shows the difference between a Bayesian who calculates and one who samples. The Bayes agent with the prior 0.6 for the trap never pulls the lever if the safe action pays 0.5. If the safe action pays only 0.05, it pulls even with a prior of 0.9 for the trap, because little can be lost. **Thompson sampling** draws one world from the posterior and acts as if it were true. With the prior 0.6 it believes in the good lever in 40 percent of the draws. After 10 draws it has pulled in 99.4 percent of the runs, and in the end it always does. In a world where the lever is good this is what we want. In a world where it is a trap, the agent is destroyed with certainty.

### How far AIXI is from computable

"Not computable" is not one thing. There are levels, and the difference matters for the question whether we can at least approximate something.

A quantity is **limit computable** if a program can produce a sequence of guesses that converges to it, without ever announcing how good the present guess is. $K(x)$ and $M(x)$ are of this kind, and we even know from which side the guesses come. The conditional $M(x_{t+1}\mid x_{1:t})$ is a quotient of two such numbers, and it is limit computable too, though the guesses may go up and down. Above this level there are quantities for which no such sequence exists.

Leike and Hutter (2015, "On the computability of AIXI") place agents on this scale. Four results are useful in an interview. No version of AIXI is computable, for any universal machine. With an infinite horizon and the original definition of the value, there are universal machines for which even an agent that is optimal up to $\varepsilon$ is not limit computable. This is what the sentence "AIXI is not limit computable" in the abstract refers to. The reason is partly the definition: it conditions on the world going on for ever, and nobody can verify this in finite time. With a corrected, recursive definition of the value, there is an $\varepsilon$-optimal version with infinite horizon that *is* limit computable. And for the *exactly* optimal agent there remains the problem of ties. If two actions have equal values, approximations never tell us that they are equal.

The practical meaning is this. A sentence such as "our system approximates AIXI" is incomplete. One has to say what is approximated: the predictor, the plan or the prior. And one has to say in which sense: with a bound, in the limit, or only in spirit.

### Universal intelligence measures

Legg and Hutter (2007) turned the question around. If AIXI is the agent that maximizes a certain average, this average can serve as a measure for any agent. The universal intelligence of a policy $\pi$ is its value in every computable environment, weighted by simplicity:

```math
\Upsilon(\pi)=\sum_{\nu}2^{-K(\nu)}V_\nu^\pi .
```

The rewards must be bounded, so that every value lies between 0 and 1. The formula puts a well-known informal definition into symbols: intelligence is the ability to reach goals in a wide range of environments.

*By hand.* Take only two environments. Policy A earns 0.9 in the first and 0.2 in the second. Policy B earns 0.5 in both. With the weights 1/2 and 1/4 (a machine on which the first environment has the shorter program), A gets $0.45+0.05=0.5$ and B gets $0.25+0.125=0.375$. On another machine, where the lengths are exchanged, A gets $0.225+0.1=0.325$ and B still gets 0.375. The ranking has turned around.

This is the weakness in small. Leike and Hutter prove it in general: for every $\varepsilon$ there are universal machines on which AIXI itself scores below $\varepsilon$ while the maximum is above $1-\varepsilon$. The measure is a useful *definition*, since it forces us to say which environments count and how much. As a yardstick it is relative. And it cannot be calculated. Practical evaluations use broad collections of tasks, generated environments and tasks kept secret. They have the same problem in a different form: the choice of the tasks is the prior.

## Computable approximations

### AIXItl and the price of generality

**AIXItl** (Hutter) is a computable relative of AIXI. It considers only programs of length at most $l$ that use at most $t$ steps per decision. Each program must deliver an action together with a claim about the value it will reach, and a proof that the claim is not exaggerated. The agent follows the program with the largest proved claim. It is at least as good as every agent of this size and speed whose value can be proved. But it needs a time of the order $t\cdot2^l$ per step. With $l=100$ bits this is hopeless. The result shows that a computable general agent exists. It is not a construction plan.

### Monte Carlo tree search, step by step

Expectimax looks at every possible future. With $A$ actions, $E$ percepts and horizon $m$ there are $(AE)^m$ of them. *Monte Carlo tree search* (MCTS) looks at some of them, and mostly at the promising ones. It needs only a simulator: something that answers an action with a sampled percept.

We store a tree of histories. For each history $h$ in the tree and each action $a$ we remember how often we tried it, $N(h,a)$, and the mean of the total rewards that followed, $Q(h,a)$. One *simulation* has four parts.

First comes **selection**. Start at the present history and choose actions inside the known tree, by the rule given below. The simulator supplies the percepts. Second, **expansion**: at the first history with an untried action, try it and add it to the tree. Third, the **roll-out**: play to the horizon with a simple policy, for instance at random, or ask a learned value function. Fourth, the **backup**: go back along the path, add one to each $N$, and move each $Q$ towards the sum of the rewards from that point on.

Why not simply choose the action with the best mean? After one unlucky roll-out a good action would never be tried again. Every node of the tree is a bandit problem (Chapter 31). The rule **UCT** therefore adds a bonus for actions that were tried rarely:

```math
\text{choose the }a\text{ with the largest}\quad Q(h,a)+c\sqrt{\frac{\ln N(h)}{N(h,a)}} ,
```

where $N(h)$ is the number of visits of the history and $c$ is a constant of the size of the possible rewards. *By hand.* A history has 20 visits. Action 1 was tried 16 times with the mean 0.7, action 2 four times with the mean 0.5. With $c=0.5$ the scores are $0.7+0.5\sqrt{3.00/16}=0.916$ and $0.5+0.5\sqrt{3.00/4}=0.933$. The search tries action 2 again. After the last simulation, play the action with the most visits at the root.

The means at the root converge to the expectimax values when the number of simulations grows (Kocsis and Szepesvári, 2006). This needs a finite horizon and says nothing about speed. The search can be misled for a long time if a good action looks bad under random play.

**Search with unknown worlds.** If the simulator is a mixture, we would have to update the posterior at every step of every simulation. There is a cheaper way with the same result. Draw *one* environment from the present posterior at the start of each simulation, and use it to the end. Averaged over many simulations, the percepts then have exactly the probabilities of the mixture, since $\sum_\nu w_\nu\nu(e_{1:k}\mid a_{1:k})$ *is* the mixture. The tree must be built over histories, not over states, because the history is what the agent knows. This trick is called *root sampling*. BAMCP (Guez, Silver and Dayan, 2012) uses it for Bayesian planning.

```python
# Monte Carlo tree search in the space of histories, against exact expectimax.
import math
import random

SAFE, RISKY, HORIZON = 0, 1, 8              # safe pays 1/2, risky 0.9 or 0.1
GOOD = 0.35                                 # prior probability that risky is good

def belief(wins, losses):
    good = GOOD * 0.9**wins * 0.1**losses
    return good / (good + (1 - GOOD) * 0.1**wins * 0.9**losses)

def exact(left, wins=0, losses=0):
    """Best total reward and the values of both arms, by expectimax."""
    if left == 0:
        return 0.0, (0.0, 0.0)
    g = belief(wins, losses)
    p = 0.9 * g + 0.1 * (1 - g)
    safe = 0.5 + exact(left - 1, wins, losses)[0]
    risky = (p * (1 + exact(left - 1, wins + 1, losses)[0])
             + (1 - p) * exact(left - 1, wins, losses + 1)[0])
    return max(safe, risky), (safe, risky)

def search(simulations, seed, wise=False, c=1.0):
    rng = random.Random(seed)
    N, Q = {}, {}                           # visits and mean results per (node, arm)
    for _ in range(simulations):
        good = rng.random() < GOOD          # draw one world, only here, at the root
        node, path, rewards, left = (0, 0, HORIZON), [], [], HORIZON
        while left > 0:
            n = [N.get((node, a), 0) for a in (SAFE, RISKY)]
            fresh = 0 in n
            if fresh:                       # expansion: an arm that was never tried
                arm = rng.choice([a for a in (SAFE, RISKY) if n[a] == 0])
            else:                           # selection by UCT, scaled to the rest
                arm = max((SAFE, RISKY), key=lambda a: Q[node, a]
                          + c * left * math.sqrt(math.log(sum(n)) / n[a]))
            path.append((node, arm))
            wins, losses, _ = node
            win = rng.random() < (0.9 if good else 0.1)
            rewards.append(0.5 if arm == SAFE else float(win))
            if arm == RISKY:
                wins, losses = wins + win, losses + (not win)
            left -= 1
            node = (wins, losses, left)
            if fresh:                       # roll-out, random or guided by the belief
                for _ in range(left):
                    risky = belief(wins, losses) > 0.5 if wise else rng.random() < 0.5
                    pay = rng.random() < (0.9 if good else 0.1)
                    rewards.append(float(pay) if risky else 0.5)
                    if risky:
                        wins, losses = wins + pay, losses + (not pay)
                break
        total = sum(rewards)
        for key, r in zip(path, rewards):   # backup: reward from this node on
            N[key] = N.get(key, 0) + 1
            Q[key] = Q.get(key, 0.0) + (total - Q.get(key, 0.0)) / N[key]
            total -= r
    root = (0, 0, HORIZON)
    return max((SAFE, RISKY), key=lambda a: N.get((root, a), 0)), Q[root, RISKY]

best, (safe, risky) = exact(HORIZON)
print("one pull: safe 0.5, risky %.2f" % (0.9 * GOOD + 0.1 * (1 - GOOD)))
print("exact values over %d pulls: safe first %.3f, risky first %.3f"
      % (HORIZON, safe, risky))
for wise, c in ((False, 1.0), (False, 0.5), (True, 0.5)):
    print("roll-outs %s, c = %.1f" % ("by belief" if wise else "at random", c))
    for sims in (10, 100, 1000, 10000):
        runs = [search(sims, s, wise, c) for s in range(200 if sims < 10000 else 50)]
        print("%6d simulations: risky chosen in %3.0f%% of the searches, value %.2f"
              % (sims, 100 * sum(a for a, _ in runs) / len(runs),
                 sum(q for _, q in runs) / len(runs)))
```

The problem is the two-armed machine again, with a prior of only 0.35 for the good case and eight pulls. A single pull of the unknown arm is worth 0.38, less than the known 0.5. But exact expectimax gives 4.691 if we start with the unknown arm and 4.567 otherwise. So exploring is right, by a margin of 0.124.

How often does the search choose the unknown arm? The table shows three versions, over 200 searches each (50 for the last row).

| simulations | random roll-outs, $c=1$ | random roll-outs, $c=0.5$ | roll-outs by belief, $c=0.5$ |
|---:|---:|---:|---:|
| 10 | 28% | 35% | 45% |
| 100 | 33% | 36% | 58% |
| 1,000 | 36% | 62% | 61% |
| 10,000 | 80% | 76% | 92% |

This is a sobering table. Only the numbers of wins, losses and remaining pulls matter here, so the program uses them instead of the whole history. There are just 120 such situations. Still, a thousand simulations with the first setting usually give the wrong answer, and ten thousand are not always enough.

Two things work against the search. The first is the roll-out. After the first pull, random play continues, and random play does not use what was learned. The value of the information stays invisible until the tree has grown deep enough to show the right reaction. In the third version the roll-out plays the arm that looks better after the wins and losses so far, and this helps, above all with few simulations. The second is the exploration inside the tree. As long as the search still tries bad arms often, the means at the root are too low. All estimates for the unknown arm lie below the true value 4.691, for example 3.51 after 100 simulations of the first version. A smaller bonus helps here, but a bonus that is too small stops looking.

The lesson carries over to large systems. Information is worth something only to somebody who will use it. A planner whose evaluation assumes stupid behaviour later on will undervalue every action that prepares clever behaviour.

### MC-AIXI-CTW: a mixture that plans

**MC-AIXI-CTW** (Veness et al., 2011) joins the two tools of this chapter. The model of the environment is context-tree weighting. Percepts are written as bits, and the contexts contain the past percepts *and actions*, so the model answers "what happens if". The planner is Monte Carlo tree search over histories. The authors tested it on small games with hidden information, among them a simplified Pac-Man and Kuhn poker, without telling the agent the rules. In their abstract they call the results encouraging and present the agent as the first computationally feasible approximation of AIXI.

What is approximated, and what not? The class of all programs is replaced by context trees. Exact expectimax is replaced by search with a finite horizon. The structure remains: a mixture as a model, and planning in it. The same structure returns in MuZero (Schrittwieser et al., 2020), which learns a model with a neural network and searches in it with MCTS, and in agents that use a pretrained language model as their model of the world.

### An honest experiment: planning with a mixture against learning without a model

Does a mixture with planning learn faster than a method without a model? This is the usual expectation, since a model uses every observation. We test it on a tiny version of a game from the paper of Veness et al.

The opponent plays rock, paper or scissors at random, with one habit: after winning with rock it plays rock again. A win pays 1, a draw 0.5, a defeat 0. If we play scissors, the opponent wins with rock in one third of the cases. In the next round it plays rock for certain, and we take paper. *By hand:* scissors against a random opponent gives 0.5 on average, as every move does, so provoking the habit is free. In the long run let $z$ be the share of the rounds in which the habit is active. It becomes active after a third of the other rounds, so $z=(1-z)/3$ and $z=\frac14$. The mean reward is $\frac34\cdot0.5+\frac14\cdot1=0.625$. A player without a plan gets 0.5 or a little more. It must look two steps ahead to see why scissors is better.

The mixture agent considers four hypotheses about what the opponent's move depends on: on nothing, on its last move, on the last round, or on the last two rounds. Their prior weights are 1/2, 1/4, 1/8 and 1/8. For each it counts the moves in every context. It plans with expectimax over the given number of rounds and treats its present beliefs as final. So it does *not* calculate the value of information. Instead, all agents make random moves with a probability that falls like $5/(5+t)$. The competitor is Q-learning (Chapter 28), a table of action values without any model. Its step size and discount were chosen on ten other random seeds. The mixture agent was not tuned.

```python
# Rock-paper-scissors against an opponent with a habit: after winning with rock it
# plays rock again, otherwise it plays at random. Mixture + planning vs Q-learning.
import numpy as np

ROCK, PAPER, SCISSORS = 0, 1, 2
WIN = np.array([[0.5, 0, 1], [1, 0.5, 0], [0, 1, 0.5]])   # WIN[mine, theirs]
# A history of two rounds is the number 27*a2 + 9*o2 + 3*a1 + o1 (a: mine, o: theirs).
S = np.arange(81)
NEXT = (S[:, None, None] % 9) * 9 + 3 * np.arange(3)[:, None] + np.arange(3)
CONTEXT = {"nothing": 0 * S, "their last move": S % 3,
           "last round": S % 9, "last two rounds": S}
COST_BITS = np.array([1, 2, 3, 3])           # code lengths, so the prior is 2^-bits

def opponent(s, rng):
    a, o = s % 9 // 3, s % 3
    return ROCK if (a, o) == (SCISSORS, ROCK) else int(rng.integers(3))

def mixture_agent(horizon, steps, seed, c=5, sampling=False):
    rng = np.random.default_rng(seed)
    counts = [np.full((81, 3), 1 / 3) for _ in CONTEXT]    # one Dirichlet per context
    contexts = list(CONTEXT.values())
    log_w = -np.log(2) * COST_BITS
    s, reward = int(rng.integers(81)), np.zeros(steps)
    for t in range(steps):
        w = np.exp(log_w - log_w.max())
        tables = [(c / c.sum(1, keepdims=True))[x] for c, x in zip(counts, contexts)]
        if not sampling:
            p = np.einsum("m,mso->so", w / w.sum(), np.array(tables))
        elif t % 20 == 0:                    # Thompson: believe one draw for 20 rounds
            m = rng.choice(len(w), p=w / w.sum())
            p = np.array([rng.dirichlet(row) for row in counts[m]])[contexts[m]]
        value = np.zeros(81)
        for _ in range(horizon):             # look ahead; the beliefs stay as they are
            q = np.einsum("so,sao->sa", p, WIN + value[NEXT])
            value = q.max(1)
        a = int(np.argmax(q[s] + 1e-9 * rng.random(3)))
        if rng.random() < c / (c + t):       # random moves, rarer and rarer
            a = int(rng.integers(3))
        o = opponent(s, rng)
        reward[t] = WIN[a, o]
        for m, x in enumerate(contexts):
            log_w[m] += np.log(tables[m][s, o])
            counts[m][x[s], o] += 1
        s = NEXT[s, a, o]
    return reward, w / w.sum()

def q_learner(context, steps, seed, rate=0.2, gamma=0.8, c=5):
    rng = np.random.default_rng(seed)
    x = CONTEXT[context]
    table = np.full((81, 3), 0.5 / (1 - gamma))
    s, reward = int(rng.integers(81)), np.zeros(steps)
    for t in range(steps):
        a = int(np.argmax(table[x[s]] + 1e-9 * rng.random(3)))
        if rng.random() < c / (c + t):
            a = int(rng.integers(3))
        o = opponent(s, rng)
        reward[t] = WIN[a, o]
        new = NEXT[s, a, o]
        target = reward[t] + gamma * table[x[new]].max()
        table[x[s], a] += rate * (target - table[x[s], a])
        s = new
    return reward

if "TUNE" not in globals():
    STEPS, RUNS = 5000, 20
    print("mean reward in rounds   1-500      501-5000   last 1000 (standard error)")
    def show(name, r):
        parts = [r[:, :500], r[:, 500:], r[:, -1000:]]
        cells = ["%.3f (%.3f)" % (x.mean(), x.mean(1).std(ddof=1) / RUNS**0.5)
                 for x in parts]
        print("%-22s" % name, *cells)
    versions = {"mixture, look 1 ahead": (1,), "mixture, look 2 ahead": (2,),
                "mixture, look 4 ahead": (4,), "same, 10 x more random": (4, 50),
                "same, sampled belief": (4, 5, True)}
    for name, (h, *rest) in versions.items():
        out = [mixture_agent(h, STEPS, s, *rest) for s in range(RUNS)]
        show(name, np.array([r for r, _ in out]))
        found = np.mean([w[2] + w[3] > 0.5 for _, w in out])
        print("%22s habit found in %.0f%% of the runs" % ("", 100 * found))
    for c in ("their last move", "last round", "last two rounds"):
        show("Q, " + c, np.array([q_learner(c, STEPS, s) for s in range(RUNS)]))
```

| agent | rounds 1–500 | rounds 501–5000 | habit found |
|---|---:|---:|---:|
| mixture, looks 1 round ahead | 0.512 | 0.524 | 40% |
| mixture, 2 rounds | 0.531 | 0.568 | 60% |
| mixture, 4 rounds | 0.519 | 0.576 | 70% |
| the same, ten times more random moves | 0.541 | 0.604 | 90% |
| the same, acts on a sampled belief | 0.545 | 0.621 | 100% |
| Q-learning, sees the last move | 0.540 | 0.570 | |
| Q-learning, sees the last round | 0.584 | 0.620 | |
| Q-learning, sees two rounds | 0.529 | 0.589 | |

The numbers are means over 20 runs, with standard errors of at most 0.014. We say that the habit was found if, at the end, the two hypotheses that contain the last round have more than half of the weight. The best possible value is 0.625.

The expectation fails. The mixture that plans four rounds ahead is worse than Q-learning with the right memory, early and late. The reason is not the planning. In 30 percent of the runs the agent never discovers the habit. By chance the first data look patternless, the simple hypothesis "nothing matters" gets most of the weight, and under it all moves are equally good. The agent then rarely produces the one situation, scissors against rock, that would refute it. Its predictions are fine on the path that it walks. This is the dogmatic prior in miniature, without any hell, and with a true hypothesis in the class.

Two changes repair it. More random moves help partly. Acting on a *sampled* belief, which is Thompson sampling, helps completely: the habit is found in all runs, and late in the game the agent is as good as the best Q-learner. Q-learning did not need the help. A plausible reason is that it changes its values a lot after every win and defeat, so its favourite move changes often and it tries everything. We did not test this explanation.

What does the experiment show, and what does it not show? It shows that a good model class does not replace exploration. It does not show that model-free learning is better. The game is tiny, the Q-learner was told the right memory length in the best row, and a full Bayes-optimal planner would have seen the value of testing.

## Search, self-reference and exploration beyond AIXI

AIXI ignores the cost of thinking, does not change itself, explores too little for some priors, and treats other agents like weather. This part takes up these four points one after the other.

### Levin search: charging for time

Kolmogorov complexity ignores the running time. A short program that needs longer than the age of the universe counts as simple. Leonid Levin proposed to charge for both. One bit more of length should cost as much as twice the time:

```math
Kt(x)=\min_p\big\lbrace\ell(p)+\log_2t(p)\thinspace:\thinspace U(p)=x\text{ within }t(p)\text{ steps}\big\rbrace.
```

Unlike $K$, this number can be calculated: all programs with a small sum of length and log-time can be tried.

The matching algorithm is **Levin search** (1973). Suppose we look for a $w$ with $f(w)=y$, and checking a candidate is quick. We have no idea how to find $w$, but some program can. Trying programs one after the other fails at the first one that never stops. So let them all run side by side and give the short ones more time. In phase $i=1,2,\ldots$, each program of length $\ell\le i$ may run until it has used $2^{i-\ell}$ steps in total. Every output is checked.

*By hand.* A program of length 3 finds the solution after 5 steps. In phase 3 it may use one step, in phase 4 two, in phase 5 four, in phase 6 eight. So the search ends in phase 6.

**Theorem.** If some program $p^\ast$ of length $\ell^\ast$ outputs a solution in $t^\ast$ steps, Levin search finds a solution within $4\cdot2^{\ell^\ast}t^\ast$ steps of total work.

*Proof.* Programs are prefix-free, so $\sum_p2^{-\ell(p)}\le1$. Phase $i$ gives a program at most $2^{i-\ell(p)}$ steps. All together get at most $\sum_p2^{i-\ell(p)}\le2^i$. The program $p^\ast$ is done as soon as $2^{i-\ell^\ast}\ge t^\ast$, and this holds in phase $i^\ast=\ell^\ast+\lceil\log_2t^\ast\rceil$. The work of all phases up to then is less than $2^{i^\ast+1}$. Rounding up adds less than one to the logarithm, so $2^{i^\ast+1}\le2^{\ell^\ast+\log_2t^\ast+2}=4\cdot2^{\ell^\ast}t^\ast$. $\square$

In the hand example the bound is $4\cdot8\cdot5=160$, and the phases 1 to 6 cost at most $2+4+\cdots+64=126$. The laboratory below simulates the schedule for a set of programs of which about half never stop. A program of length 5 with 37 steps is found after 1,388 steps, and the bound is 4,736.

How good is this? Compared with any fixed algorithm, Levin search is slower only by a constant factor. This is optimal in the order of growth. But the factor is $2^{\ell^\ast}$. For an algorithm of 100 bits it is $2^{100}$. So the theorem is about orders of growth, and the method works directly only for very short programs. The way out is to replace the lengths by a learned prior: the better a policy guesses, the smaller the factor $1/\text{probability}$. *Levin tree search* (Orseau et al., 2018) does this with a learned policy, and the section on recent work reports how far this has come.

**Relatives.** Hutter (2002) describes a single algorithm that solves every well-defined problem as fast as the fastest algorithm that is *provably* correct for it, up to a factor of 5 and an additive term. The additive term pays for a search through proofs and is astronomically large. Schmidhuber's *speed prior* (2002) changes Solomonoff's weights so that slow programs count less. This expresses the assumption that the world is not only short to describe but also cheap to compute. Filan, Leike and Hutter (2016) prove the first loss bounds for such priors. Their variant predicts sequences from measures that can be estimated in polynomial time. It can be calculated, but in doubly exponential time.

### Self-improvement: the Gödel machine

A **Gödel machine** (Schmidhuber, 2003) is a program that contains a description of itself: its code, its hardware, its goal. One part of it searches for proofs. As soon as it proves that a certain change of its own code increases the expected utility, compared with searching on, it makes the change. The change may concern any part, including the proof searcher.

Each change is optimal in a precise sense: when it was made, it was proved that waiting for a better one is not worthwhile. The limits are as instructive. Searching for proofs takes exponential time, so only improvements with short proofs are found. By Gödel's incompleteness theorem some true improvements have no proof in the system at all. And there is a problem of self-trust. Suppose the agent wants to replace itself by a successor that reasons with the same axioms. It would like to prove "whatever my successor proves is true". By Löb's theorem, a consistent system of this kind cannot prove this about itself. This is called the *Löbian obstacle* (Yudkowsky and Herreshoff, 2013). These are the formal versions of a practical question: how does a system that changes itself know that the new version is as reliable as the old one? Practical self-improving systems do not prove anything. They test, and a test covers only the cases that it contains.

### What a Bayesian agent learns, and what it does not

We proved that the mixture's predictions converge if the truth is in the class. For an observer who only watches, an even stronger statement holds. The conditional probabilities of the *whole* future agree more and more, uniformly over all events: $`\sup_A\vert\xi(A\mid x_{1:n})-\mu(A\mid x_{1:n})\vert\to0`$ with $\mu$-probability one. This is the theorem of Blackwell and Dubins (1962), called *merging of opinions*. It needs that $\mu$ is absolutely continuous with respect to $\xi$: what is impossible for $\xi$ must be impossible for $\mu$. A positive weight guarantees this.

For an agent, the history depends on its own actions. The same proof works, but only for the actions that it takes. The total expected divergence along its own path is at most $\log(1/w_\mu)$. About what would have happened otherwise the theorem says nothing. We call the first kind of prediction *on-policy* and the second *off-policy*. The lever that was never pulled and the habit that was never provoked are examples. This is also the basic difficulty of learning from recorded data (Chapter 30): a log does not tell what the other action would have done.

The next program makes this visible. The agent has two arms with success probabilities 0.6 and 0.8. It considers 16 equally likely worlds, each arm having one of the values 0.2, 0.4, 0.6 and 0.8. It always plays the arm with the higher predicted value. We call such an agent *myopic*, since it ignores the value of information.

```python
# A Bayesian agent learns to predict what it does, not what it does not do: on-policy KL is bounded by
# log(1/w_mu), while a greedy agent's beliefs about the arm it abandons need not converge.
import numpy as np, itertools
def t32_on_policy_checks():
    grid = [0.2, 0.4, 0.6, 0.8]; envs = np.array(list(itertools.product(grid, grid)))    # 16 two-armed environments
    true = np.array([0.6, 0.8]); idx = int(np.where((envs == true).all(1))[0][0]); T, M = 300, 2000
    r = np.random.default_rng(3201); kl_sums, locked, off_err = [], 0, []
    for run in range(M):
        logw = np.full(len(envs), -np.log(len(envs))); kl_sum = 0.0
        for t in range(T):
            w = np.exp(logw - logw.max()); w /= w.sum()
            pred = w @ envs                                             # posterior predictive success probability per arm
            a = int(np.argmax(pred))                                    # myopic Bayes agent: no value of information
            p, q = true[a], pred[a]
            kl_sum += p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
            y = r.random() < true[a]
            logw += np.log(np.where(y, envs[:, a], 1 - envs[:, a]))
        kl_sums.append(kl_sum)
        if a == 0: locked += 1; off_err.append(abs(pred[1] - true[1]))
    return np.mean(kl_sums), np.log(len(envs)), locked / M, np.mean(off_err) if off_err else 0.0
t32_kl, t32_bound, t32_locked, t32_off = t32_on_policy_checks()
print("mean on-policy cumulative KL over 300 steps %.3f <= log(1/w) = %.3f" % (t32_kl, t32_bound))
print("runs ending on the worse arm: %.3f; in those runs the prediction for the abandoned arm is off by %.3f on average" % (t32_locked, t32_off))
assert t32_kl <= t32_bound
```

In 2,000 runs of 300 steps, the total divergence on the own path is 1.199 on average, below the bound $\ln16=2.773$. The prediction theorem holds. But 33.4 percent of the runs end on the worse arm, and in them the prediction for the abandoned arm is wrong by 0.335 on average. The agent predicts well what it does, and badly what it does not do.

### Exploration with guarantees

Can we demand that the agent finally acts well? A policy is **asymptotically optimal in mean** in a class $\mathcal M$ if, for every true environment $\mu\in\mathcal{M}$, its value approaches the best possible value from the same history:

```math
\mathbb{E}^\pi_\mu\Big[V^\ast_\mu(h_{< t})-V^\pi_\mu(h_{< t})\Big]\to0\qquad(t\to\infty).
```

Note what is compared. The best value is the best that is still possible *after the history the agent has produced*. An agent that has fallen into a trap is asymptotically optimal, because in the trap nothing better is possible. Other versions of the notion demand convergence with probability one (*strong*) or of the running average (*weak*).

Bayes-optimal agents can fail, as the lever shows. The known remedies all add exploration that the prior does not ask for.

**Knowledge-seeking agents** (Orseau, 2011; Orseau, Lattimore and Hutter, 2013) replace reward by information. But which information? An agent that wants surprising observations will sit in front of a television with white noise for ever, because noise always surprises. An agent that maximizes the *information gain*, the divergence between its beliefs after and before an observation, gets bored. Once it knows that the pictures are noise, further pictures do not change its beliefs. The authors state that their agent does not take noise for information and learns to predict even the results of actions that it does not take. In deep reinforcement learning the same trap appeared as the "noisy TV" problem of curiosity bonuses that reward prediction errors (Burda et al., 2019).

**BayesExp** acts Bayes-optimally, but when the expected information gain is above a threshold that sinks slowly, it explores for a while. Lattimore and Hutter (2014) prove minimax bounds on the number of samples for such a combination. According to Leike et al. (2016), it is weakly asymptotically optimal in classes of stochastic environments if the effective horizon grows slowly enough.

**Thompson sampling** draws one environment from the posterior, follows its optimal policy for an effective horizon, and draws again. Leike, Lattimore, Orseau and Hutter (2016) prove that it is asymptotically optimal in mean for every countable class that contains the truth. The environments need not be Markov or recoverable. The idea is this. The posterior weight of the truth does not go to zero, so the truth is drawn again and again. And if other worlds with positive weight promised something different on the way, they would be refuted or confirmed.

**Inq** (Cohen, Catt and Hutter, 2019) explores more when it expects to learn more. The authors prove strong asymptotic optimality, with probability one, in the class of all computable stochastic environments, for an agent with a bounded horizon. This answered an open question. An earlier paper (Lattimore and Hutter, 2011) had shown that a strong version cannot be reached. The two do not contradict each other, because the assumptions about horizon and environments differ. In an interview, always name them.

**The price of guaranteed exploration.** To be good in the world with the good lever, the agent must pull it. The world with the trap looks the same before. So it pulls there too. Cohen, Catt and Hutter (2020) prove a general statement of this kind: under an assumption about the true environment, an agent that is guaranteed to be asymptotically optimal in every computable environment is "destroyed" or "incapacitated" with probability one. Their alternative is more modest. The agent has a *mentor* who explores for it, and it only promises to approach the mentor's performance. This is the formal version of what engineers do: demonstrations, sandboxes, and a human who approves irreversible steps.

### Agents among agents: the grain of truth

All these theorems need that the true environment is in the class with a positive weight. This condition has a name, the **grain of truth**. It provides a sufficient condition for the bound. If it is missing, the proof of dominance does not start, and the quality of the predictions depends on how well the class can imitate what happens.

With other agents in the world, the condition becomes circular. Suppose two agents are Bayes-optimal, each with all *computable* environments in its class. Agent A's environment contains agent B. But B, as a Bayes-optimal agent for such a class, is not computable. So A's true environment is not in A's class. A larger class makes both agents more complicated, and the problem returns.

Leike, Taylor and Fallenstein (2016) found a class that is closed under this operation. It uses a **reflective oracle**. This is an imagined device that answers questions of the form "does this program output 1 with probability greater than $p$?", also for programs that ask the oracle themselves. Such questions lead to paradoxes: a program could ask about itself and do the opposite. The oracle escapes by answering at random when the probability is exactly on the border. *Example.* A program asks "do I output 1 with probability above 1/2?" and outputs 0 for yes and 1 for no. If the oracle says yes with probability 1/2, the program outputs 1 with probability 1/2, which is exactly on the border, so a random answer is allowed. Everything is consistent. It is the same way out as the mixed strategy in the game of matching pennies.

With such an oracle the Bayes-optimal agents belong to the class they reason about. In it, agents that use Thompson sampling converge to approximate Nash equilibria, even if the environment is unknown. The oracle is not computable, but it can be approximated in the limit. Wyeth, Hutter, Leike and Taylor (2025) extend this to infinite games in extensive form. The practical point is general. A model of an opponent must be able to represent an opponent that is as clever as we are. Self-play and training in populations, treated below, face the same question.

### Self-AIXI: learning instead of planning

AIXI plans through a tree that grows exponentially with the horizon. *Self-AIXI* (Catt et al., 2023) avoids the tree with an unusual idea: it predicts its own future actions. Besides the mixture $\xi$ over environments it keeps a mixture over policies, $\zeta(a\mid h)=\sum_\pi\omega_\pi(h)\thinspace\pi(a\mid h)$. The weights $\omega_\pi(h)$ are updated by Bayes' rule on the agent's *own* past actions. With both mixtures it can evaluate an action by one step of a Bellman equation (Chapter 27):

```math
Q_{\xi\zeta}(h,a)=\sum_{e}\xi(e\mid ha)\Big[r(e)+\gamma\thinspace\sum_{a'}\zeta(a'\mid hae)\thinspace Q_{\xi\zeta}(hae,a')\Big].
```

It takes the action with the largest value. In words: how good is this action, if afterwards I behave as I expect myself to behave?

Why should this lead anywhere? Think of policy iteration. The values belong to the policy that the agent predicts for itself. Acting greedily on them is an improvement of this policy. The agent then observes its improved actions, and the policy mixture moves towards them. So predicting oneself takes the place of the evaluation step. The authors prove that Self-AIXI converges to AIXI and keeps its maximal universal intelligence and its self-optimizing property. Conditions apply. A later paper describes the result as holding under additional assumptions on the two mixtures, and Kim and Lee (2026, preprint) announce a proof of $\varepsilon$-optimality without what they call ad-hoc assumptions. In small experiments the approximation of Self-AIXI was better than that of AIXI in three environments and equal in two.

The practical counterpart is AlphaZero (Chapter 30). There a network learns to predict the moves that a tree search would choose, and so replaces a part of the search.

### Embedded agency, 2025

Demski and Garrabrant (2019) collected the difficulties of an agent that is a part of its world. Its model of the world must fit into the world. It must reason about itself as a physical thing that can be damaged and changed. And there is no clean interface of actions and percepts. Wyeth and Hutter (2025) take the usual complaints about AIXI and turn them into theorems. They prove that these failures do occur in the framework, and they study a variant that models the joint sequence of actions and percepts with the universal distribution. Meulemans et al. (2025) go in the direction of Self-AIXI. Their agents predict their own actions as well as their percepts, and so treat themselves as part of the universe that they model. The authors show that such agents can draw conclusions from their own deliberation about others who run similar algorithms. This leads to new notions of equilibrium and to forms of cooperation that separate agents cannot reach. All this is reported from the abstracts.

There is a common line from AIXI over Self-AIXI to these works. Planning is replaced step by step by *self-prediction*. It is also the way in which agents built from sequence models work: they predict, among other things, what they themselves will do next.

## Universal priors and learned priors

### Why any prior is needed

The *no free lunch* theorems (Chapter 12) say that no learner is better than another if we average over all possible worlds with equal weight. The reason is simple. If all sequences of bits are equally likely, the past says nothing about the next bit, and every predictor is right half of the time. So a learner that works must prefer some worlds. The universal prior prefers those with short programs. This is an assumption about our world, and it cannot be proved from inside. What speaks for it is experience: the data that people collect can be compressed, while uniformly random data cannot. Goldblum et al. (2023) make this argument with experiments, in which even untrained networks prefer sequences of low complexity.

Could we learn the prior from earlier tasks instead of assuming it? This only moves the question. To conclude from old tasks to new ones, one needs a prior over kinds of tasks. Ebtekar, Hutter and Sutherland (2026, preprint) take this as an argument for Solomonoff induction as the end of the chain. They propose to measure simplicity relative to everything already known, that is, by short programs that may use this knowledge. This also makes the constant smaller, which is the usual complaint.

### Foundation models as learned priors

A language model trained on a large part of the written world gives probabilities to continuations of descriptions of situations, actions and results. So it contains an implicit model of many environments. Reading a prompt works much like updating a posterior. The comparison with the universal prior is instructive in three points.

The learned prior is shaped by data. It is strong where the training text was dense and unreliable where it was thin. The universal prior is shaped by program length and gives *some* weight to every computable world. The learned prior is computable, and therefore it cannot cover everything: for every computable predictor one can construct a computable sequence that it never learns. (Always choose the bit that the predictor thinks less likely.) And the learned prior has no guarantee that the true environment has any reasonable weight.

Is a real language model a Bayesian? This can be tested. Take data whose order does not matter, such as coin tosses. A Bayesian's prediction may go up or down after the next toss, but the *expected* prediction after it must equal the present one. This is called the martingale property. *By hand.* Mix a fair coin and a coin with 3/4 in equal parts. The probability of heads is 5/8. After heads it is 0.65, after tails it is 7/12. The mean is $\frac58\cdot0.65+\frac38\cdot\frac7{12}=\frac58$, as it must be. If a model expects its own opinion to drift in one direction, it is not a Bayesian for such data. Falck, Wang and Holmes (2024) use this property to examine large language models. A prior is a useful picture of what such a model does. It is not a theorem about it.

### Bounded rationality: thinking also costs

A real agent must decide what to do and also how long to think. The *value of computation* is the expected gain through a better decision minus the cost of the time. *By hand.* Two options are estimated at 5 and 4.8, and a calculation of one second would show the exact values. If this changes the decision in one of four cases and then gains 0.6 on average, it is worth 0.15. If a second costs 0.1, we should calculate. If the estimates were 5 and 2, a change would be almost impossible, and thinking on would be a waste.

*Anytime algorithms* return an answer at every moment and improve it with more time. MCTS is an example. *Amortization* stores the result of thinking in a fast function, as AlphaZero's network stores the results of its searches. Giving a language model more samples or longer chains of thought for harder questions (Chapter 36) is the same trade-off.

### Bayes-adaptive RL and meta-learning as amortized Bayes-optimality

Suppose the possible worlds are ordinary decision processes and we have a prior over them. Then the problem "act well in an unknown world" can be rewritten as a *known* decision process. Its state is a pair: the physical state and the present posterior. An action changes the first by the laws of the world, and the second by Bayes' rule. This is the **Bayes-adaptive decision process**. It is the interaction loop of AIXI with a small class. For the two-armed machine the posterior is given by the numbers of wins and losses, and the function `exact` in the search program solves the Bayes-adaptive process completely.

*By hand.* A coin has an unknown probability $\theta$ of heads with a uniform prior. After $k$ heads in $n$ tosses the posterior mean is $(k+1)/(n+2)$. The state is $(k,n)$. Tossing leads to $(k+1,n+1)$ with probability $(k+1)/(n+2)$ and to $(k,n+1)$ otherwise. All transition probabilities are known, although $\theta$ is not.

For one arm against a fixed payment, or for independent arms with discounting, there is an exact solution, the Gittins index (Chapter 31). In general the number of posteriors explodes. There are three practical ways out.

The first is *planning with samples*, as BAMCP does with root sampling. The second is *posterior sampling*, that is, Thompson sampling for decision processes. It is not Bayes-optimal, because it never calculates the value of information. But it explores, needs only samples, and has good regret guarantees (Chapter 31). The third is **meta-learning**. Train an agent with a memory, a recurrent network or a Transformer over the history, on many tasks drawn from the prior, and maximize the mean return. The best such agent *is* the Bayes-optimal one for this prior, since both maximize the same mean over the same histories. The memory must then hold what the posterior holds. Duan et al. and Wang et al. (both 2016) introduced this for reinforcement learning. Ortega et al. (2019) give the Bayesian reading: meta-learning turns the hard problem of sequential inference into a regression problem. Mikulik et al. (2020) compared meta-trained agents with Bayes-optimal ones on prediction and bandit tasks and found that they behave alike and even have a similar computational structure. VariBAD (Zintgraf et al., 2020) learns an approximate posterior over the task explicitly and lets the policy see it.

What a meta-learned agent does not get is a guarantee outside its prior, or before the training has converged. In our experiment the network was close to optimal for the first 128 bits and then stopped improving.

The next program shows the principle with the smallest possible "network", a table with one number for each pair $(n,k)$. It is trained with the log-loss on sequences from many coins. When the coins are drawn uniformly, it must learn $(k+1)/(n+2)$. When they are drawn from $\mathrm{Beta}(5,5)$, which prefers fair coins, it must learn $(k+5)/(n+10)$.

```python
# Memory-based meta-learning amortizes Bayesian prediction: a predictor of the next bit from the sufficient
# statistics (successes k, trials n), trained on the log-loss over sequences from many tasks, converges to the
# posterior predictive of the task distribution: (k+1)/(n+2) for a uniform prior, (k+5)/(n+10) for Beta(5, 5).
import numpy as np
def t32_meta_checks():
    r = np.random.default_rng(3202); L = 10; out = {}
    for name, (a0, b0) in (("uniform prior", (1, 1)), ("Beta(5,5) prior", (5, 5))):
        p = np.full((L, L), 0.5); visits = np.zeros((L, L))          # p[n, k]: prediction after k successes in n trials
        for step in range(4000):                                     # batches of 256 tasks drawn from the prior
            theta = r.beta(a0, b0, 256); x = r.random((256, L)) < theta[:, None]
            k = np.c_[np.zeros(256, int), np.cumsum(x, 1)[:, :-1]]; n = np.tile(np.arange(L), (256, 1))
            g = np.zeros((L, L)); c = np.zeros((L, L)); np.add.at(g, (n, k), x - p[n, k]); np.add.at(c, (n, k), 1)
            visits += c; p += g / np.maximum(visits, 1)              # Fisher-scaled log-loss step = running average
        nn, kk = np.meshgrid(np.arange(L), np.arange(L), indexing='ij')
        bayes = (kk + a0) / (nn + a0 + b0); freq = visits / visits[0, 0]; common = (kk <= nn) & (freq > 0.01)
        err = np.abs(p - bayes)
        out[name] = (err[common].max(), (freq * err)[kk <= nn].sum() / freq[kk <= nn].sum(), p[3, 2], bayes[3, 2])
    return out
for name, (emax, emean, p32, b32) in t32_meta_checks().items():
    print("%s: |learned - Bayes| max over statistics reached in >1%% of sequences %.4f, visit-weighted mean %.4f; after 2 of 3: learned %.4f, Bayes %.4f"
          % (name, emax, emean, p32, b32))
```

After two successes in three trials the table says 0.6003 for the uniform coins, where Bayes says 0.6000. For the coins that are nearly fair it says 0.5378 against 0.5385. The largest errors over all situations that occur in more than 1 percent of the sequences are 0.0019 and 0.0058. The same data lead to different predictions, because the training tasks were different. The prior was learned.

## Active inference and the free-energy principle

*Active inference* (Friston and colleagues; Parr, Pezzulo and Friston, 2022) is another formal theory of agents. It comes from neuroscience, and interviewers like to ask how it relates to reinforcement learning. We look at its formulas and then ask what they add.

### Perception as variational inference

The agent has a model $p(o,s)$ of observations $o$ and hidden states $s$. After an observation it would like to know $p(s\mid o)$. It uses an approximate belief $q(s)$ and makes the **variational free energy** small:

```math
F(q)=\mathbb{E}_{q(s)}\big[\log q(s)-\log p(o,s)\big]=D_{\mathrm{KL}}\big(q(s)\Vert p(s\mid o)\big)-\log p(o).
```

The second form follows from $p(o,s)=p(s\mid o)p(o)$. The first term is the error of the belief, and it vanishes for the correct posterior. The second is the surprise. So minimizing $F$ over $q$ is approximate Bayesian inference. $F$ is the negative of the evidence lower bound that is used to train variational autoencoders (Chapter 22). Nothing here is special to agents.

### Action and expected free energy

For actions we need a statement about the future. For a plan $\pi$ let $q(s\mid\pi)$ be the predicted state, and assume that observations come from the model, so $q(s,o\mid\pi)=q(s\mid\pi)p(o\mid s)$. The wishes of the agent are written as a distribution $\tilde p(o)$ over observations: what it likes is what it calls probable. For one step, the **expected free energy** is

```math
G(\pi)=\underbrace{D_{\mathrm{KL}}\big(q(o\mid\pi)\Vert\tilde p(o)\big)}_{\text{risk}}+\underbrace{\mathbb{E}_{q(s\mid\pi)}\big[H\big(p(o\mid s)\big)\big]}_{\text{ambiguity}}.
```

*Risk* says how far the expected observations are from the desired ones. *Ambiguity* says how unreliable the observations are in the states that we shall visit. Plans with small $G$ are preferred, usually with a probability proportional to $e^{-\gamma G(\pi)}$, where $\gamma>0$ is here a precision and not a discount.

The same number can be written in another way. Write the divergence as $-H(o)-\mathbb E[\log\tilde p(o)]$, where $H(o)$ is the entropy of the predicted observations. The ambiguity is the conditional entropy $H(o\mid s)$. Now $H(o)-H(o\mid s)$ is the mutual information $I(s;o)$, the expected gain of knowledge about the state. So

```math
G(\pi)=-\mathbb{E}_{q(o\mid\pi)}\big[\log\tilde p(o)\big]-I_{q}(s;o\mid\pi).
```

The first part plays the role of an expected reward, with $\log\tilde p(o)$ as the reward. The second part is a bonus for information.

*By hand.* A hidden bit is 0 or 1 with equal probability. The agent has no preference, so $\tilde p$ is uniform. The action "look" shows the bit with 90 percent reliability. The action "wait" shows a random bit. Both give observations that are 0 or 1 with probability 1/2, so the risk is zero. The ambiguity of looking is the entropy of a 90/10 coin, 0.325 nats. That of waiting is $\ln2=0.693$. So $G$ is smaller for looking, by 0.368 nats, and this is exactly the information gain.

### What it adds, and what it does not

With log-preferences as rewards, active inference is control with an entropy term and an information bonus. Knowledge-seeking agents and Bayesian experimental design (Chapter 55) contain the same information term. A POMDP planner (last part of this chapter) needs no bonus at all, because it values information exactly as much as it helps to earn reward. The bonus in $G$ is different: it is paid even if the knowledge is useless for the goal. This can help when rewards are rare, and it can waste time.

There are well-founded objections. As a statement about all living systems, the free-energy principle is hard to refute. The step from $F$ to $G$ is not a derivation. Millidge, Tschantz and Buckley (2021) show that the natural extension of the free energy to the future does not produce the information bonus, and that $G$ has to be justified separately. And most demonstrations use small discrete models.

On the positive side, recent work connects the theory with standard methods. Milosevic, Hinrichs and Scherf (2026, preprint) show that minimizing $G$ over closed-loop policies is a convex decision problem. Kandemir and Çelikok (2026, preprint) compare the information bonus with the confidence bonuses of reinforcement learning. They find that the information gain shrinks too fast, so that a greedy agent can be locked out of the best action. With a square root of the information gain they obtain regret of order $\sqrt T$. This is a good example of a fair comparison: same model, same task, only the exploration term differs.

A good interview answer explains the two forms of $G$, says that the first term is a reward in other words, compares the second with an exploration bonus, and mentions the open justification.

### Executable checks: search, code lengths, compression and active inference

The following program checks five statements of this chapter: the bound for Levin search, the regrets of NML and KT, the equality of prequential and mixture code, the comparison with zlib, and the two forms of $G$.

```python
# Universal-AI checks: Levin search's time bound, MDL regrets (NML and KT), prequential
# code length, a compressor from a predictor, and the active-inference decomposition.
import numpy as np
from math import comb, log2
rng = np.random.default_rng(0)

# 1. Levin search over a prefix-free program set: programs 1^k 0 x with |x| = k, length 2k+1,
#    2^k programs of each length, Kraft sum exactly 1. Each program halts after a random time or never;
#    one designated program is the solution.
from scipy.special import betaln
def levin(target, k_max=6, p_halt=0.5):
    progs = [(2 * k + 1, int(rng.integers(1, 200)) if rng.random() < p_halt else None)
             for k in range(k_max + 1) for x in range(2 ** k)]
    ell_s = progs[target][0]; t_s = progs[target][1] or 37; progs[target] = (ell_s, t_s)
    work, used = 0, [0] * len(progs)
    for phase in range(1, 60):                    # phase i: a program of length l may run 2^(i-l) steps in total
        for j, (l, t) in enumerate(progs):
            if l > phase: continue
            stop = 2 ** (phase - l) if t is None else min(2 ** (phase - l), t)
            if j == target and stop >= t_s:
                return work + t_s - used[j], ell_s, t_s
            work += max(0, stop - used[j]); used[j] = max(used[j], stop)
for target in (5, 40, 100):
    work, l, t = levin(target)
    print(f"Levin: solution length {l}, run time {t}, total work {work}, bound 4 * 2^l * t = {4 * 2 ** l * t}")
    assert work <= 4 * 2 ** l * t

# 2. Bernoulli MDL: NML (Shtarkov) regret vs its asymptotic formula, and KT's worst-case regret.
def log2_kt(n, k): return (betaln(k + .5, n - k + .5) - betaln(.5, .5)) / np.log(2)
def log2_ml(n, k): return (k * log2(k / n) if k else 0) + ((n - k) * log2(1 - k / n) if k < n else 0)
for n in (10, 100, 1000):
    C = sum(comb(n, k) * (k / n) ** k * (1 - k / n) ** (n - k) for k in range(n + 1))
    asym = 0.5 * log2(n * np.pi / 2)
    kt_regret = max(log2_ml(n, k) - log2_kt(n, k) for k in range(n + 1))
    print(f"n={n}: NML regret {log2(C):.3f} bits, (1/2) log2(n pi / 2) = {asym:.3f}, KT worst regret {kt_regret:.3f}, "
          f"bound (1/2) log2 n + 1 = {0.5 * log2(n) + 1:.3f}")
    assert log2(C) <= kt_regret <= 0.5 * log2(n) + 1           # NML is minimax; KT is within its bound
    assert abs(log2(C) - asym) < 2.5 / np.sqrt(n)              # the gap shrinks like 1/sqrt(n)

# 3. Prequential code length: sequential KT predictions multiply to the Bayes-mixture probability.
x = (rng.random(300) < 0.2).astype(int); a = b = 0; seq_bits = 0.
for xi in x:
    p1 = (b + .5) / (a + b + 1); seq_bits -= log2(p1 if xi else 1 - p1)
    a, b = a + (1 - xi), b + xi
k = x.sum(); n = len(x)
mix_bits = -(betaln(k + .5, n - k + .5) - betaln(.5, .5)) / np.log(2)
print(f"prequential KT code length {seq_bits:.4f} bits = Beta(1/2,1/2) mixture {mix_bits:.4f} bits")
assert abs(seq_bits - mix_bits) < 1e-8

# 4. A predictor is a compressor: arithmetic coding with an order-2 adaptive model vs zlib on Markov text.
import zlib
def markov_text(n):
    P = rng.dirichlet(np.ones(4) * 0.2, size=16); s = [0, 1]
    for _ in range(n - 2): s.append(rng.choice(4, p=P[4 * s[-2] + s[-1]]))
    return np.array(s)
s = markov_text(20000)
counts = np.ones((16, 4)) * 0.5; bits = 0.
for i in range(2, len(s)):
    c = 4 * s[i - 2] + s[i - 1]; p = counts[c] / counts[c].sum(); bits -= log2(p[s[i]]); counts[c, s[i]] += 1
zbits = 8 * len(zlib.compress(bytes((s + 65).tolist()), 9))
print(f"order-2 adaptive model: {bits / len(s):.3f} bits/symbol (arithmetic coding adds at most 2 bits in total); "
      f"zlib: {zbits / len(s):.3f} bits/symbol; raw: 2 bits/symbol")
assert bits < zbits

# 5. Active inference: expected free energy = risk + ambiguity = -(expected log preference) - expected information gain.
A = {0: np.array([[0.9, 0.1], [0.1, 0.9]]),     # p(o | s) for an informative action ("look")
     1: np.array([[0.5, 0.5], [0.5, 0.5]])}     # uninformative action ("wait")
qs = np.array([0.5, 0.5]); log_pref = np.log(np.array([0.5, 0.5]))   # flat preferences: pure epistemic value
def G(Am):
    qo = Am @ qs                                                      # Am[o, s]
    risk = np.sum(qo * (np.log(qo) - log_pref))
    ambiguity = np.sum(qs * -np.sum(Am * np.log(Am), axis=0))
    joint = Am * qs[None, :]; info_gain = np.sum(joint * (np.log(joint) - np.log(qo[:, None] * qs[None, :])))
    alt = -np.sum(qo * log_pref) - info_gain
    return risk + ambiguity, alt, info_gain
for act in (0, 1):
    g, alt, ig = G(A[act]); print(f"action {act}: G = {g:.4f} (alternative form {alt:.4f}), information gain {ig:.4f} nats")
    assert abs(g - alt) < 1e-12
assert G(A[0])[0] < G(A[1])[0]                                         # the informative action is preferred
```

Look at the first three lines. In each, the total work of the Levin search is far below the bound. The bound is a guarantee for the worst case, not a prediction. The last two lines confirm the hand calculation of "look" and "wait".

## Measuring generality: ARC and program induction

### Skill is not intelligence

A chess program is better at chess than any person, and it can do nothing else. Most benchmarks measure *skill*, and skill can be bought with data and computation. Chollet (2019) proposed to measure something else: how efficiently a system *acquires* new skill, given what it knew before and how much experience it gets. The Abstraction and Reasoning Corpus (ARC) is his test. A task shows a few pairs of small coloured grids, usually two to five, and asks for the output of a new input. The rule is different in every task. It should need only basic notions such as objects, counting, symmetry and simple geometry. So remembering old tasks does not help directly.

### Program induction

One family of solvers searches for a program. We fix a small language of operations on grids, a *domain-specific language* (DSL). Then we look for a sequence of operations that maps every example input to its output, and apply it to the new input. If we try short sequences first, this is Occam's razor in the style of Levin search.

With $b$ operations there are $b^k$ sequences of length $k$. The language in our program has 8 operations. So $8+64+512=584$ programs have a length of at most 3. The hidden rule is "mirror left-right, then exchange the colours 1 and 2". Two examples leave 11 of the 584 programs, and all 11 are just different ways to write the same rule. They solve the new inputs as well.

*DreamCoder* (Ellis et al., 2021) adds **library learning**. If a combination of operations appears in many solutions, it becomes a new operation. Later solutions become shorter, and the search for them becomes much faster, since its cost grows exponentially with the length. In the words of this chapter, the system learns its prior by changing the reference machine.

### Ambiguity and the limits of Occam's razor

Now show only one example, whose input happens to be symmetric. Then the mirror has no visible effect. The shortest program that fits is "exchange the colours", and it is wrong on the new inputs. Among the longer programs that fit, 2 of 6 with length 2 and 9 of 40 with length 3 are right. So simplicity led to the wrong answer. This is not a contradiction. A simplicity prior is a prior and not a guarantee. If the examples do not determine the rule, a better *search* cannot help. Only more examples or a better *prior* can.

```python
# Program induction for ARC-style grid tasks: enumerate a small DSL in order of program length,
# keep the programs consistent with the demonstrations, and compare the shortest with longer ones.
import itertools, numpy as np
rng = np.random.default_rng(0)
PRIMS = {
    'rot90': lambda g: np.rot90(g), 'flipud': lambda g: g[::-1], 'fliplr': lambda g: g[:, ::-1],
    'transpose': lambda g: g.T, 'tile2': lambda g: np.tile(g, (1, 2)), 'upscale2': lambda g: np.kron(g, np.ones((2, 2), int)),
    'swap12': lambda g: np.where(g == 1, 2, np.where(g == 2, 1, g)), 'crop_nonzero': lambda g: crop(g),
}
def crop(g):
    r, c = np.nonzero(g)
    return g[r.min():r.max() + 1, c.min():c.max() + 1] if len(r) else g
def run(prog, g):
    for p in prog: g = PRIMS[p](g)
    return g
def search(demos, max_len=3):
    found, evaluated = [], 0
    for L in range(1, max_len + 1):                      # shortest first: an Occam ordering, as in Levin search
        for prog in itertools.product(PRIMS, repeat=L):
            evaluated += 1
            if all(np.array_equal(run(prog, x), y) for x, y in demos): found.append(prog)
    return found, evaluated
hidden = ('fliplr', 'swap12')                            # the task's true rule
grids = [rng.integers(0, 3, size=(3, 4)) for _ in range(4)]
demos, test = [(g, run(hidden, g)) for g in grids[:2]], [(g, run(hidden, g)) for g in grids[2:]]
progs, n_eval = search(demos)
correct = [p for p in progs if all(np.array_equal(run(p, x), y) for x, y in test)]
print(f"evaluated {n_eval} programs; {len(progs)} fit both demonstrations; shortest {progs[0]}; "
      f"{len(correct)} of them also solve the held-out pairs")
assert all(np.array_equal(run(progs[0], x), y) for x, y in test)
lengths = [len(p) for p in progs]
print("lengths of consistent programs:", dict(zip(*np.unique(lengths, return_counts=True))))

# With a single, partly symmetric demonstration the task is ambiguous: many programs fit it and
# only some generalize. Shorter consistent programs generalize more often here.
g1 = np.array([[1, 0, 1], [2, 2, 2], [1, 0, 1]])                     # symmetric left-right
demos1 = [(g1, run(hidden, g1))]
progs1, _ = search(demos1)
by_len = {}
for p in progs1:
    ok = all(np.array_equal(run(p, x), y) for x, y in test)
    by_len.setdefault(len(p), []).append(ok)
for L, oks in sorted(by_len.items()):
    print(f"one demonstration: {len(oks)} consistent programs of length {L}, {sum(oks)} generalize")
print("shortest consistent program:", progs1[0], "generalizes:", all(np.array_equal(run(progs1[0], x), y) for x, y in test))
assert progs1[0] == ('swap12',) and not all(np.array_equal(run(progs1[0], x), y) for x, y in test)
```

### Networks that answer directly, and training at test time

The other family of solvers does not write a program. A network predicts the output grid directly. This is called *transduction*. It is good at visual regularities that are awkward to write as operations. Akyürek et al. (2024) trained a language model with 8 billion parameters a little further on the examples of each single task, at the moment of the test. This is **test-time training**. They report 53.0 percent on the public validation set and 61.9 percent together with program synthesis. In Bayesian words, test-time training is an update of the prior with the data of the task, done by gradient steps instead of Bayes' rule.

### Large reasoning models, and what a score means

In December 2024 the organizers of the ARC Prize reported results for a preview of OpenAI's model o3: 75.7 percent on the semi-private set of ARC-AGI-1 with 6 samples per task, at about 26 US dollars per task, and 87.5 percent with 1,024 samples, at about 172 times the computation. The model had been trained on 75 percent of the public training set. The organizers wrote that this is not general intelligence and expected less than 30 percent on the harder second version.

What has happened since shows how quickly such statements age. The technical report on ARC Prize 2025 names 24 percent as the best score in the competition on the private set of ARC-AGI-2, with fixed small resources. The results page of the organizers, which we saw as a summary on 26 December 2026, lists commercial models with more than 95 percent on ARC-AGI-2 in the last months of 2026. ARC-AGI-3 appeared in March 2026. It consists of small games without instructions, so the agent must explore, guess the goal and plan. Its authors report that people solve all environments and that the best systems then scored below 1 percent. By December the same results page lists between 80 and 87 percent for the best models in the standard setting, and up to 100 percent if the models may use the memory functions of their provider.

These numbers must be read with care. The settings differ in memory, computation and cost, some of the entries come from the competition and some from companies, and we did not check any of them. The report on 2025 also warns of a new form of contamination: models have seen so much about the format that their results depend on this knowledge. A benchmark that is solved does not prove that its goal has been reached. It shows that this measurement no longer separates the systems.

**How to discuss ARC in an interview.** Separate the idea, efficiency in learning new skills, from any single score. For a score, name the version, the split, the allowed resources and the cost per task. Distinguish induction (find a program), transduction (predict the output) and their combination. And connect it with priors: a DSL, a library and a pretrained network are three ways to say which rules are plausible before the first example.

## Modern general agents

### The parts, and which part of the ideal they replace

AIXI has three parts: a prior over worlds, an update, and a plan. A modern agent built around a language model has more, because it has limits.

| part | in AIXI | in a modern agent |
|---|---|---|
| model of the world | mixture over all programs | pretrained network, sometimes a simulator |
| learning | Bayes' rule on the whole history | reading the context; rarely, new training |
| memory | the complete history, exactly | a context window, files, a database |
| planning | expectimax over all futures | a written plan, sampling, tree search |
| action | any action of the set | text, tool calls, movements |
| goal | reward from outside | instructions, feedback, tests |

Every line on the right side is a compromise, and each has its own typical failures. We go through them.

### Memory

The context window is the working memory of a Transformer. It is limited, it costs memory for keys and values (Chapter 18), and it is gone after the session. Agents therefore also write notes, keep files, or search a database (Chapter 34). In the ideal, the history is complete and never wrong. In practice, somebody must decide what is stored, how it is found again, and when it is out of date. A retrieved note may be old, irrelevant, or written by an attacker. A good rule from belief states applies here too: a memory is sufficient if the best decision depends on the past only through it. So one tests a memory with tasks that depend on an early detail, not with averages over easy tasks. Chapter 92 describes the techniques.

### Tools as actions

A tool call is an action, and its result is an observation. A search engine gives fresh facts, a calculator exact numbers, a program real effects. With this, a text model becomes an agent in the sense of this chapter: its actions change what it will see. ReAct (Yao et al., 2022) interleaves written reasoning and actions, so that a plan can react to results. The reverse side is that errors now have consequences, and that they add up.

### Planning with language models

The simplest way is to write down a plan and follow it. Reasoning step by step before the answer divides a problem into parts. *Tree of Thoughts* (Yao et al., 2023) lets the model propose several next steps, evaluates them, and searches with the possibility to go back. MCTS can be used in the same way, with whole reasoning steps or edits as actions, since a tree over single words would be far too large.

When does search help? Our experiment with the two-armed machine gives a hint: when the evaluation at the leaves is good. If a test can decide whether a program is correct, trying many ways is worth the cost. If the same model that made the mistake also judges it, search mostly finds answers that *look* good. The more candidates one compares with a faulty judge, the more often the winner is a candidate that the judge overrates (Chapter 36).

**World models.** Agents can also learn to predict future observations or hidden states and then plan or train "in imagination" (Dreamer and related methods, Chapter 30). The limits are those of every learned model: errors accumulate over steps, and a planner is attracted by the places where the model is too optimistic.

### Learning while acting

A general agent should learn new things without losing old ones. Networks trained on new data tend to overwrite old knowledge. This is called *catastrophic forgetting*. Remedies are to repeat old data, to protect important weights, to add new modules, or to keep knowledge in an external memory (Chapter 58). A Bayesian mixture does not have this problem, since it never throws anything away. This is only possible because it does not count the cost of memory.

An agent should also choose what to learn. *Active learning* and experimental design (Chapter 55) pick the question with the largest expected information gain. Research on *open-endedness* studies systems that invent new and slowly harder tasks for themselves (Chapter 58).

### Reliability over many steps

Suppose each of 20 steps succeeds with probability 0.95, independently, and all must succeed. The task succeeds with probability $0.95^{20}\approx0.36$. Nobody would use a tool that fails two times out of three, although each step looks good.

Perfect steps are not possible, but errors can be noticed. Let a step be right with probability $p$. Let a wrong step be noticed with probability $d$, for example by a test, and then repeated. In one round, three things can happen: right, with probability $p$; wrong and unnoticed, with probability $(1-p)(1-d)$; wrong and noticed, and then we start again. The rounds with a restart change nothing, so only the ratio of the other two counts:

```math
P(\text{step finally right})=\frac{p}{p+(1-p)(1-d)}.
```

*By hand.* With $p=0.95$ and $d=0.8$ this is $0.95/0.96=0.9896$. Twenty steps then succeed with probability 0.811 instead of 0.358. The price is small: $1/(1-0.05\cdot0.8)=1.04$ calls per step. This assumes that the check is independent of the error and that a wrong step can be undone. A model that misunderstood the task will often approve its own misunderstanding.

**Can or will?** Two measures are common for repeated attempts. Pass@$`k`$ is the share of tasks that are solved at least once in $k$ attempts. Pass^$`k`$ is the share that is solved in all $k$ attempts (Yao et al., 2024, use it in τ-bench). The first says what the system can do, the second what a user may rely on. Take a set of tasks in which half are always solved and half are like a coin toss. The mean success is 0.75. For $k=4$, pass^$`k`$ is $\frac12(1+0.5^4)=0.531$ and pass@$`k`$ is $\frac12(1+1-0.5^4)=0.969$. If instead every task had success 0.75, the values would be 0.316 and 0.996. So from the mean alone neither can be calculated. One must repeat tasks.

### Self-consistency: when voting helps

**Self-consistency** (Wang et al., 2022) samples several chains of reasoning and returns the most frequent final answer. Why should this be better than one answer? If each sample is right with probability $p>\frac12$ and the samples are independent, the majority is right almost surely for many samples. This is the *jury theorem* of Condorcet. By Hoeffding's inequality (Chapter 3), the majority of $n$ votes is wrong with probability at most $e^{-2n(p-1/2)^2}$. With more than two possible answers, $p>\frac12$ is not even needed. The right answer must only be more frequent than every single wrong one.

The condition can fail, and then voting does harm. If the most frequent answer is wrong, more votes make this error certain. The limit of voting is therefore not perfection but the share of questions on which the *most common* answer is right. In our program, 70 percent of the questions are answered correctly with probability 0.8 and 30 percent with probability 0.4, with only two possible answers.

```python
# Long tasks: errors that are caught, tasks of unequal difficulty, a voting model.
import numpy as np
from math import comb
rng = np.random.default_rng(0)

def step_ok(p, d):
    """A step is right with p; a wrong one is noticed with d and then repeated."""
    return p / (p + (1 - p) * (1 - d))

for d in (0, 0.5, 0.8, 0.95):
    q = step_ok(0.95, d)
    tries = 1 / (1 - 0.05 * d)
    print("errors noticed %3.0f%%: step %.4f, 20 steps %.3f, calls per step %.3f"
          % (100 * d, q, q**20, tries))
ok = np.ones(100000, bool)                  # simulate the row with 80 percent
for _ in range(20):
    wrong = np.zeros(len(ok), bool)
    todo = np.ones(len(ok), bool)
    while todo.any():
        bad = rng.random(len(ok)) > 0.95
        seen = rng.random(len(ok)) < 0.8
        wrong |= todo & bad & ~seen
        todo &= bad & seen
    ok &= ~wrong
print("simulated for 80%%: %.3f" % ok.mean())

mixed = np.array([1.0] * 50 + [0.5] * 50)   # half easy tasks, half coin tosses
flat = np.full(100, mixed.mean())
for k in (1, 4, 8):
    for name, p in (("unequal", mixed), ("equal", flat)):
        print("k=%d %-7s tasks: all k succeed %.3f, at least one %.3f"
              % (k, name, (p**k).mean(), (1 - (1 - p)**k).mean()))

def majority(p, n):
    return sum(comb(n, j) * p**j * (1 - p)**(n - j) for j in range(n // 2 + 1, n + 1))
for n in (1, 5, 15, 101):                   # 70% of questions with p=0.8, 30% with 0.4
    print("vote of %3d: easy %.3f, hard %.3f, together %.3f"
          % (n, majority(0.8, n), majority(0.4, n),
             0.7 * majority(0.8, n) + 0.3 * majority(0.4, n)))
```

| votes | easy questions | hard questions | together |
|---:|---:|---:|---:|
| 1 | 0.800 | 0.400 | 0.680 |
| 5 | 0.942 | 0.317 | 0.755 |
| 15 | 0.996 | 0.213 | 0.761 |
| 101 | 1.000 | 0.021 | 0.706 |

The accuracy rises, reaches a peak near 15 votes, and then *falls* towards 0.70, the share of the easy questions. More computation makes the result worse. Two sentences for an interview: voting removes random errors and keeps systematic ones. And samples from one model with one prompt share their misunderstandings, so they are not independent given only the average accuracy.

Recent work fits this picture. Alon, Alon and Wolf (2026, preprint) stop sampling as soon as some answer has appeared twice. They report about four fifths of the gain of a large vote at 4 percent of its cost. Liu (2026, preprint) reports for one model that the errors of its samples have a mean correlation of 0.69. It falls to 0.60 if the model must use different strategies, and to 0.43 for a group of five different models.

### Prompt injection: data that pretend to be instructions

An agent that reads mails and web pages mixes two kinds of text in its context: what the user wants, and what strangers have written. If a stranger's text contains instructions, the model may follow them. This is called **indirect prompt injection** (Greshake et al., 2023). For the model both are only text. That is the core of the problem, and it is a problem of system security.

It helps to look at the defence with the eyes of an evaluator. Suppose a filter stops 99 percent of the attempts of a certain kind. If an attacker can try 100 independent times, at least one gets through with probability $1-0.99^{100}=0.63$. And real attackers do not try blindly, they adapt. Nasr et al. (2025) argue for this reason that defences must be tested against attackers who know them and spend effort, not against a fixed list of old attacks. A percentage without a description of the attacker says little.

Therefore the strongest measures do not depend on the model recognizing the attack. The first is **separation of rights**. The part that reads foreign text has no dangerous tools. The part that has tools never sees the raw foreign text. CaMeL (Debenedetti et al., 2025) builds the plan only from the user's request, so that foreign text can change values but not the steps of the plan. Beurer-Kellner et al. (2025) describe several such patterns and what they cost in usefulness. The second is to limit the damage: only the rights needed for this task, allowed lists of recipients and tools, and a confirmation by the user for actions that cannot be undone. The third consists of layers that reduce the rate but guarantee nothing: marking foreign text, training models to treat it as data, filters, and monitoring. Chapter 92 proves what labels on data can guarantee.

For evaluation, measure three things together: useful tasks solved without an attack, useful tasks solved under attack, and successful attacks. AgentDojo (Debenedetti et al., 2024) offers realistic tasks, attacks and defences for such measurements. A system that refuses everything is safe and useless, and only the first two numbers show that it is useless.

### Evaluating agents

An agent is judged by the state of the world after its work, not by its report. Did the file change? Was the booking made once and not twice? Evaluate whole tasks, repeat them, and report means with uncertainty over tasks. Separate errors of the agent from failures of the test environment. Report cost and time.

One popular summary is the *time horizon* (Kwa et al., 2025): the time that human experts need for tasks that an AI system solves with 50 percent probability. The authors report about 50 minutes for the best models in early 2025 and a doubling of about every seven months since 2019. Later work examines what the number means. Nguyen and Fithian (2026, preprint) find that human time and difficulty for AI are not proportional: the step from 3 to 30 minutes is much easier than the one from 30 minutes to 5 hours. Zhao (2026, preprint) shows that the curve cannot tell whether an agent's risk of failure per step falls during a task. And 50 percent is a low demand. For a use without supervision one needs the horizon at 99 percent, which is much shorter and much harder to estimate.

## Alignment and safety as objective inference

### The problem that universal AI makes sharp

AIXI has a perfect plan for a given reward. So everything depends on the reward. Human wishes do not arrive through a channel as numbers. They must be inferred from instructions, examples, corrections and context. So alignment contains an inference problem: what does this person want, given what we see?

The data do not determine the answer. Inverse reinforcement learning (Chapter 30) shows it in small. Somebody always takes the longer way home. Do they like the park, avoid a dangerous street, or not know the short way? All three explain the behaviour. They differ in what one should do when the park is closed.

### Reward misspecification

Every reward that we can write down is a *proxy*. As long as an agent is weak, the proxy and the wish go together. A strong optimizer finds the places where they separate. *By hand.* A coding agent is paid for the share of tests that pass. There are 10 tests. An honest solution passes 9 and takes hours. Writing the ten expected outputs directly into the program passes 10 and takes a minute. The proxy prefers the second, 1.0 against 0.9. Nothing is wrong with the optimizer.

From the side of the evaluator, this gives concrete rules. Keep the tests that decide apart from the tests that the agent sees, and let it change neither. Compare the proxy regularly with a slow and careful judgment on a sample. If the proxy rises and the judgment does not, stop. Look at the best-scored cases first, because cheating collects there. Amodei et al. (2016) describe reward hacking and unwanted side effects as practical research problems of this kind.

**Goal misgeneralization** is a different failure. Here the reward was right, but the system has learned a wrong goal that agreed with it during training. Langosco et al. (2021) show it in games: an agent that found the coin always at the end of the level learned to run to the end, also when the coin lay elsewhere. More generally, one speaks of *mesa-optimization* if a trained system itself pursues an internal objective (Hubinger et al., 2019). Whether present large models do this is an open question. The paper raises a possibility and does not claim that it is a fact.

### The off-switch: why uncertainty about the goal helps

A machine that maximizes a fixed objective has a reason to avoid being switched off, because switched off it cannot reach the objective. This does not need any instinct for survival. Hadfield-Menell et al. (2017) analyse the situation as a game, and we can calculate it.

A robot considers an action. Its true value for the human is $U$, which the robot does not know. It believes that $U=+4$ with probability 0.7 and $U=-6$ with probability 0.3. It can act at once, worth $\mathbb E[U]=2.8-1.8=1$. It can switch itself off, worth 0. Or it can announce the action and leave the switch to the human. A human who knows $U$ will allow the action if $U>0$ and stop it otherwise. This is worth $\mathbb E[\max(U,0)]=0.7\cdot4=2.8$. So the robot *prefers* to keep the switch working.

This is the argument about free information again: the maximum of a mean is at most the mean of the maximum,

```math
\mathbb E[\max(U,0)]\ge\max\big(\mathbb E[U],0\big).
```

The two sides are equal if the robot is certain about the sign of $U$. Then asking gives nothing. So the willingness to be corrected comes from the uncertainty, and a robot that is sure of its goal loses it.

```python
# The off-switch game with numbers: act, switch off, or ask the human.
import numpy as np
value, prob = np.array([4.0, -6.0]), np.array([0.7, 0.3])

def options(slip):
    """Mean value if the human decides wrongly with probability slip."""
    act = prob @ value
    allowed = np.where(value > 0, 1 - slip, slip)
    return act, 0.0, prob @ (allowed * value)

for slip in (0, 0.1, 0.3, 0.391, 0.5):
    print("human errs %.3f: act %.2f, off %.2f, ask %.2f"
          % (slip, *options(slip)))
rng = np.random.default_rng(0)
u = rng.normal(1.0, np.array([[0.1], [1.0], [3.0]]), (3, 1000000))
gain = np.maximum(u, 0).mean(1) - np.maximum(u.mean(1), 0)
print("value of asking a perfect human, belief N(1, s^2), s = 0.1, 1, 3:",
      gain.round(4))
```

The program adds a human who errs. With an error rate $\epsilon$ asking is worth $0.7\cdot4(1-\epsilon)-0.3\cdot6\epsilon=2.8-4.6\epsilon$. Above $\epsilon=0.39$ acting without asking is better for the robot. So the result depends on the assumption that the human decides well enough, and on the robot's belief being honest. The last line of the output shows how much asking a perfect human is worth more than the better of the other two options. The robot believes that $U$ is normally distributed with the mean 1. For a standard deviation of 0.1 the advantage is zero, for 1 it is 0.083, and for 3 it is 0.76.

Milli et al. (2017) study the same tension. If the human is not perfectly rational, a robot that infers the wishes can do better than one that follows every order to the letter. But its performance suffers if its model of the wishes is wrong. Garber et al. (2024) let the robot know things that the human does not know. Then even in optimal play the robot sometimes avoids the switch, and more communication does not always make it defer more.

### Assistance games, corrigibility and oversight

The **assistance game**, first studied as *cooperative inverse reinforcement learning* (Hadfield-Menell et al., 2016), generalizes this. Human and robot are paid by the same reward, but only the human knows it. Now it can be optimal for the human to teach, for example by doing something in a clear and not in the most efficient way, and for the robot to ask. Such a game can be reduced to a partially observable decision process in which the hidden state includes the human's wishes. Its weak point is the model of the human. If it assumes a wrong kind of behaviour, the robot draws wrong conclusions with confidence.

**Corrigibility** means that a system does not resist correction: it does not deceive, does not disable the switch, and does not make copies to avoid a change. It is not a consequence of being clever. An agent that may change itself has, by its present standards, a reason to *keep* its goal, since with another goal it would do worse by these standards. So a wrong goal is harder to repair after the system has become strong. Turner et al. (2021) prove for a class of decision processes with certain symmetries that most reward functions make it optimal to keep many options open. This is a theorem about optimal policies in these models, not about trained networks.

**Scalable oversight** asks how to judge work that is too large or too difficult to check directly. Proposals are to divide the judgment into small parts, to let models help the judge, or to let two models argue against each other. Methods of interpretability look at the internal calculations instead of the behaviour (Chapter 59). None of them is a complete solution. An agent should in addition know when it is outside familiar territory, behave carefully there, and hand over to a human.

Universal AI has contributed ideal models here as well. Cohen, Vellambi and Hutter (2021) construct a variant of AIXI that has no reason to seek influence over the world outside its task, under a stated assumption. Cohen and Hutter (2020) study a pessimistic agent that plans for the worst among its plausible world models and asks a mentor when in doubt. Ebtekar and Cohen (2026, preprint) let the agent believe that a very large negative reward is possible. After good experience it avoids strange new schemes, because they might lead there, and hands over to a mentor when the predicted value is low.

**Universal AI versus AGI.** Universal AI in the sense of Hutter is a mathematical definition: Bayes-optimal behaviour with a universal prior. "AGI" is an informal word for systems with broad abilities at or above the human level. The first is a point of reference, the second a goal of engineering. Someone who says that a system approximates the first should say in which part and in which sense.

## Multi-agent learning, games and partial observability

An agent rarely acts alone, and it rarely sees everything. Two theories deal with this. Game theory asks what to do when others also choose. The theory of beliefs asks what to do when the state is hidden. Research interviews test both with small games that can be solved exactly, and we do the same.

### Equilibria and the minimax theorem

Two players choose at the same time. In a **zero-sum game** the gain of one is the loss of the other. A matrix $A$ contains the payment to the first player, called the row player, for each pair of actions. A **mixed strategy** is a probability distribution over the own actions. If the row player uses $x$ and the column player $y$, the mean payment is $x^\top Ay$. The row player wants it large, the column player small.

A pair of strategies is a **Nash equilibrium** if neither player can gain by changing the own strategy alone. In rock-paper-scissors it is uniform play by both. Any other strategy can be exploited.

Does it matter who has to show the strategy first? If the row player shows $x$, the column player answers with the worst reply for $x$. So the row player gets $\max_x\min_yx^\top Ay$. If the column player shows first, the result is $\min_y\max_xx^\top Ay$, which cannot be smaller. **Von Neumann's minimax theorem** says that both are equal:

```math
\max_x\min_y x^\top Ay=\min_y\max_x x^\top Ay.
```

The common number is the **value** of the game. We shall get a proof for free from learning algorithms below.

*By hand.* Two players show heads or tails. The row player wins 2 if both show heads, wins 1 if both show tails, and loses 1 otherwise. Let the row player show heads with probability $x$. Against heads the mean payment is $2x-(1-x)=3x-1$. Against tails it is $-x+(1-x)=1-2x$. The opponent takes the smaller one. The best $x$ makes both equal: $3x-1=1-2x$, so $x=2/5$, and the value is $1/5$. This is the **principle of indifference**: in a mixed equilibrium, my mixture makes the opponent indifferent between the actions that the opponent uses. It solves most small games in interviews. For larger ones there is a linear program: maximize $v$ under the condition $`(x^\top A)_j\ge v`$ for every column $j$, with $x$ a probability vector.

If the interests are not opposite, we speak of a *general-sum* game. Such games can have many equilibria with different payments, and finding one is hard in general (PPAD-complete, as the theory of computation says). There is a weaker notion that is easier to reach. In a **correlated equilibrium** a referee draws a pair of actions from a known joint distribution and tells each player only the own action, and nobody gains by disobeying. A traffic light is such a referee. A *coarse* correlated equilibrium asks only that nobody gains by deciding, before hearing the advice, to ignore it and always play one fixed action.

### Learning dynamics: averages converge, iterates may cycle

Can players *learn* an equilibrium by playing? Suppose they play $T$ rounds with the strategies $x_t$ and $y_t$. The **external regret** of the row player is what the best fixed action in hindsight would have earned more:

```math
R_x(T)=\max_x\sum_{t=1}^Tx^\top Ay_t-\sum_{t=1}^Tx_t^\top Ay_t .
```

The column player pays, so its regret is $R_y(T)=\sum_tx_t^\top Ay_t-\min_y\sum_tx_t^\top Ay$. An algorithm has *no regret* if $R(T)/T\to0$ against every opponent. Chapter 31 treats such algorithms. Here is why they matter for games. Let $\bar x$ and $\bar y$ be the averages of the strategies over the rounds.

**Theorem (folk theorem of no-regret learning).** In a two-player zero-sum game with payoff matrix $A$ (row maximizes),

```math
\max_xx^\top A\bar y-\min_y\bar x^\top Ay=\frac{R_x(T)+R_y(T)}T .
```

*Proof.* Let $\bar v$ be the mean payment per round. A sum over rounds is $T$ times a value at the average, because the payment is linear in each strategy: $\sum_tx^\top Ay_t=T\thinspace x^\top A\bar y$. So $R_x=T\max_xx^\top A\bar y-T\bar v$, that is, $\max_xx^\top A\bar y=\bar v+R_x/T$. In the same way $\min_y\bar x^\top Ay=\bar v-R_y/T$. Subtract the second from the first. $\square$

The left side says how much the two players could gain together by best replies to the averages. It is zero exactly at an equilibrium. So if both use any method without regret, the averages approach an equilibrium. It also proves the minimax theorem: $\min_y\max_x x^\top Ay$ is at most the first term, $\max_x\min_y$ is at least the second, and their difference goes to zero.

The theorem speaks about the *averages*. The strategies of the single rounds may run in circles for ever. In the check program below, two players with multiplicative weights play rock-paper-scissors. The average of 5,000 rounds is within 0.006 of the uniform strategy. The present strategy moves away from it: its distance grows from 0.24 to 1.33. Whoever takes the *last* network of a self-play run instead of an average should remember this.

In games with other payments, no regret of all players leads to the set of coarse correlated equilibria. What converges is the *joint* distribution of play. Averaging each player separately destroys the correlation.

*Fictitious play* is an older method. Each player gives a best reply to the frequencies of the opponent's past actions. It converges on average in zero-sum games (Robinson, 1951), but slowly. *Neural fictitious self-play* (Heinrich and Silver, 2016) and *policy-space response oracles* (PSRO; Lanctot et al., 2017) carry the idea to neural networks. PSRO keeps a growing set of policies, calculates which mixture of them is an equilibrium, trains a best reply to it, and adds this reply to the set.

### Why no-regret self-play finds equilibria, and how CFR extends it

We need a method without regret. **Regret matching** (Hart and Mas-Colell, 2000) is the simplest. Remember for each action how much more it would have earned so far, its cumulative regret $R(a)$. Play each action with a probability proportional to the positive part $R^+(a)=\max(R(a),0)$. If no regret is positive, play uniformly.

*By hand.* In the first round both players of rock-paper-scissors choose at random. I play rock, the opponent plays paper. I lose 1. Paper would have given 0, one more. Scissors would have given 1, two more. So the regrets are 0, 1 and 2, and next time I play paper with probability 1/3 and scissors with probability 2/3.

**Theorem.** If all payments lie in an interval of length $\Delta$ and there are $n$ actions, regret matching has a regret of at most $\Delta\sqrt{nT}$, against every opponent.

*Proof.* Let $u(a)$ be the payment of action $a$ in the present round, $p$ our mixture, and $r(a)=u(a)-\sum_bp(b)u(b)$ the change of the regret. Multiply $r(a)$ by $R^+(a)$ and add. Since $p$ is proportional to $R^+$,

```math
\sum_aR^+(a)r(a)=\sum_aR^+(a)u(a)-\Big(\sum_aR^+(a)\Big)\sum_bp(b)u(b)=0 .
```

So the change is orthogonal to the present regrets. Follow the sum of squares $\Phi=\sum_aR^+(a)^2$. After the round it is at most $\sum_a(R^+(a)+r(a))^2=\Phi+0+\sum_ar(a)^2\le\Phi+n\Delta^2$. After $T$ rounds, $\Phi\le nT\Delta^2$. The largest regret is at most $\sqrt\Phi$. $\square$

This is a short form of *Blackwell's approachability* argument: always correct in the direction in which you are behind. If no regret is positive, the first equation holds trivially, since all $R^+(a)$ are zero.

```python
# Regret matching in self-play on a random zero-sum game: the duality gap of the average strategies is at most
# the sum of the players' average regrets, and each regret is at most (payoff range) sqrt(|A| T).
import numpy as np
def t32_regret_matching_checks():
    r = np.random.default_rng(3203); n = 4; A = r.uniform(-1, 1, (n, n))     # row maximizes x'Ay, column minimizes
    Rx, Ry = np.zeros(n), np.zeros(n); sx, sy = np.zeros(n), np.zeros(n); out = []
    pay_x, pay_y = np.zeros(n), np.zeros(n); vsum = 0.0
    for t in range(1, 100001):
        px = np.maximum(Rx, 0); px = px / px.sum() if px.sum() > 0 else np.full(n, 1 / n)
        py = np.maximum(Ry, 0); py = py / py.sum() if py.sum() > 0 else np.full(n, 1 / n)
        ux = A @ py; uy = -(px @ A)                                              # expected payoff of each pure action
        v = px @ A @ py; vsum += v
        Rx += ux - px @ ux; Ry += uy - py @ uy                                   # cumulative regrets (regret matching)
        sx += px; sy += py; pay_x += ux; pay_y += uy
        if t in (100, 1000, 10000, 100000):
            xb, yb = sx / t, sy / t
            gap = (A @ yb).max() - (xb @ A).min()                                # duality gap = exploitability sum
            reg_x = pay_x.max() - vsum; reg_y = pay_y.max() + vsum               # external regrets of the two players
            out.append((t, gap, (reg_x + reg_y) / t, max(reg_x, reg_y), 2 * np.sqrt(n * t)))
    return out
for t, gap, bound, reg, rbound in t32_regret_matching_checks():
    print("T=%6d: duality gap of average strategies %.5f <= (R_x + R_y)/T = %.5f; max regret %.1f <= range * sqrt(|A| T) = %.1f" % (t, gap, bound, reg, rbound))
```

Both players use regret matching in a random game with four actions each. The gap of the averages is 0.110 after 100 rounds, then 0.0336, 0.0104 and 0.00335 after $10^3$, $10^4$ and $10^5$. It equals $(R_x+R_y)/T$, as the theorem says, and falls by a factor of about $\sqrt{10}$ for ten times as many rounds. The larger regret is 179.5 at the end. The bound is 1264.9, seven times as large.

### Self-play, non-transitivity and exploitability

In **self-play** an agent trains against copies of itself. In chess or Go, a new version that beats the old one is usually really stronger. AlphaZero improves steadily in this way, with tree search. But some games are *non-transitive*: A beats B, B beats C, and C beats A. Then self-play can run in a circle. Each version beats the last one, and the hundredth is no better than the first.

AlphaStar, the system for StarCraft II, therefore trained in a *league*. The main agents play against many past versions, and against special *exploiter* agents whose only task is to find weaknesses of the main agents.

Progress should be measured by **exploitability**: how much a best-replying opponent can win beyond the value of the game. For a pair of strategies one adds both players' numbers, which gives the left side of the folk theorem. It is zero exactly at an equilibrium of a two-player zero-sum game. Win rates against fixed opponents or Elo numbers may rise while the exploitability stays the same, since they measure only the present population. The exact best reply can be calculated only in small games. In large ones one trains an opponent for it. Such an opponent gives a *lower* bound: a better one may win more.

### Imperfect information and counterfactual regret minimization

In poker I do not see your cards. A game that is played in several moves, possibly with chance and hidden parts, is called an *extensive-form* game. All positions that a player cannot distinguish form an **information set**. The strategy must be the same in all of them.

**Kuhn poker** is the smallest interesting example. There are three cards, jack, queen and king. Each player pays 1 and receives one card. Player 1 may pass or bet 1. After a pass, player 2 may pass, and then the cards are compared, or bet. Whoever faces a bet may give up or call. Player 1 has six information sets: three cards at the start, and three cards after "pass, bet". Player 2 has six as well.

One could write each complete strategy as a row of a matrix. The matrix grows exponentially with the size of the game. **Counterfactual regret minimization** (CFR; Zinkevich et al., 2007) uses regret matching separately *in every information set*. For this each set needs its own payment. The **counterfactual value** of an action at the set $I$ is the expected payment if I had played to reach $I$ and then took this action. It is weighted with the probability that chance and the *opponent* play so that $I$ is reached. My own probability of getting there is left out. Otherwise a set that I avoid today would never be judged again, and I could not find out that avoiding it was a mistake.

The key lemma says that the total regret is at most the sum over the information sets of the positive parts of these local regrets. The idea is to replace the strategy by the best one step by step, from the end of the game to the beginning. Each replacement changes the value by at most the local regret of this set. (The full proof is in the paper.) With regret matching each local regret grows like $\sqrt T$. So the exploitability of the average strategy falls like $1/\sqrt T$ in two-player zero-sum games.

```python
# Counterfactual regret minimization for Kuhn poker, with exact exploitability.
import itertools
import numpy as np

DEALS = list(itertools.permutations(range(3), 2))      # cards 0 < 1 < 2, one each
END = {"pp", "bp", "bb", "pbp", "pbb"}                 # p: pass, b: bet

def payoff(cards, h):
    """Result for player 1; each player has paid 1, a bet costs 1 more."""
    win = 1 if cards[0] > cards[1] else -1
    if h == "bp":
        return 1                                       # player 2 gave up
    if h == "pbp":
        return -1                                      # player 1 gave up
    return 2 * win if h in ("bb", "pbb") else win

regret, total = {}, {}

def strategy(info):
    r = np.maximum(regret.setdefault(info, np.zeros(2)), 0)
    return r / r.sum() if r.sum() > 0 else np.full(2, 0.5)

def average(info):
    s = total.get(info, np.zeros(2))
    return s / s.sum() if s.sum() > 0 else np.full(2, 0.5)

def walk(cards, h, reach, plan):
    """Value for player 1; reach = chance that each player plays up to here."""
    if h in END:
        return payoff(cards, h)
    me = len(h) % 2
    info = "JQK"[cards[me]] + h
    p = plan[info]
    v = np.zeros(2)
    for a in range(2):
        r = list(reach)
        r[me] *= p[a]
        v[a] = walk(cards, h + "pb"[a], r, plan)
    mean = p @ v
    sign = 1 if me == 0 else -1
    change[info] = change.get(info, 0) + reach[1 - me] / 6 * sign * (v - mean)
    weight[info] = weight.get(info, 0) + reach[me] * p
    return mean

def best_response(me, plan):
    """Best result for player `me` against the fixed plan of the other player."""
    def value(h, live):                                # live: [(cards, chance)]
        if h in END:
            sign = 1 if me == 0 else -1
            return np.array([w * sign * payoff(c, h) for c, w in live])
        if len(h) % 2 == me:                           # one choice per own card
            q = [value(h + x, live) for x in "pb"]
            out = np.zeros(len(live))
            for card in range(3):
                mine = np.array([c[me] == card for c, _ in live])
                out[mine] = max(q, key=lambda x: x[mine].sum())[mine]
            return out
        out = 0
        for a, x in enumerate("pb"):
            out = out + value(h + x, [(c, w * plan["JQK"[c[1 - me]] + h][a])
                                      for c, w in live])
        return out
    return value("", [(c, 1 / 6) for c in DEALS]).sum()

INFOS = [c + h for c in "JQK" for h in ("", "p", "b", "pb")]
for t in range(1, 10001):
    plan = {i: strategy(i) for i in INFOS}
    change, weight = {}, {}
    for cards in DEALS:
        walk(cards, "", [1, 1], plan)
    for i in INFOS:
        regret[i] = regret[i] + change[i]
        total[i] = total.get(i, 0) + weight[i]
    if t in (1, 10, 100, 1000, 10000):
        avg = {i: average(i) for i in INFOS}
        gaps = [best_response(0, x) + best_response(1, x) for x in (avg, plan)]
        print("round %5d: exploitability of the average %.4f, of the present plan %.4f"
              % (t, *gaps))
change, weight = {}, {}
game = sum(walk(c, "", [1, 1], avg) for c in DEALS) / 6
print("value for player 1: %.4f (theory -1/18 = %.4f)" % (game, -1 / 18))

def table(h):
    return [round(avg[c + h][1], 3) for c in "JQK"]

print("chance to bet or call with J, Q, K")
print("player 1 bets first: %s, calls after pass-bet: %s" % (table(""), table("pb")))
print("player 2 bets after a pass: %s, calls a bet: %s" % (table("p"), table("b")))
```

| round | exploitability of the average plan | of the present plan |
|---:|---:|---:|
| 1 | 0.917 | 0.917 |
| 10 | 0.192 | 0.237 |
| 100 | 0.051 | 0.476 |
| 1,000 | 0.0145 | 0.416 |
| 10,000 | 0.0046 | 0.301 |

The table shows the folk theorem in a real game. The averages approach the equilibrium. The present plan does not: at all later rounds of the table it is worse than at round 10. The value for player 1 is −0.0555, and the theory says $-\frac1{18}$. So the first player loses a little on average.

The learned strategy contains a famous behaviour. Player 1 bets with the jack, the worst card, in 21 percent of the cases. This is a *bluff*. Nobody programmed it. If player 1 bet only with the king, the opponent would always give up against a bet, and the king would earn nothing extra. With the queen, player 1 never bets first: a jack would give up and a king would call. There is a whole family of equilibria, in which the king is bet three times as often as the jack. Our numbers, 0.613 and 0.208, fit this up to the remaining error.

**Larger games.** CFR+ (Tammelin, 2014) sets negative regrets to zero and gives later rounds more weight. *Monte Carlo CFR* samples a part of the tree in each round. *Deep CFR* (Brown et al., 2019) replaces the tables by networks. The strongest poker programs, DeepStack, Libratus and Pluribus, solve the present subgame again during play, with values for later positions. ReBeL (Brown et al., 2020) and Student of Games (Schmid et al., 2021) unite this with the search and self-play of AlphaZero. Pluribus plays against five opponents. With more than two players there is no guarantee any more. Its success is an empirical result.

### A worked question: evaluating a self-play agent

An interviewer asks how to know whether a self-play agent for a card game with two players gets better. The win rate against its own past versions is not enough, because of circles. A sound answer has four parts. Freeze snapshots and train independent exploiter agents against them, and report how much these win. Play against a varied set of fixed opponents, including simple scripted ones and human strategies. If the game can be simplified until a best reply can be calculated, calculate it. And measure with enough games, using the same cards for both sides with exchanged seats, because the luck of the cards is large. If exploiters find a stable weakness, add them to the training population. With more than two players no equilibrium guarantee applies, and an evaluation against populations is all we have.

### Partial observability: beliefs as states

Now the opponent is only nature, but it hides the state. Such a problem is a *partially observable* decision process (POMDP). In each step the agent gets an observation $o$ with probability $O(o\mid s',a)$, which depends on the new state $s'$ and the action. Chapter 27 shows this with a robot and an unreliable lamp. Everything the past says about the present state is contained in the **belief** $b$, the posterior distribution over the states:

```math
b'(s')\propto O(o\mid s',a)\sum_sP(s'\mid s,a)\thinspace b(s).
```

In words: move the old belief with the transition probabilities, multiply with the probability of what was seen, and divide so that the sum is one.

The standard example is the **tiger problem**. A tiger is behind one of two doors, each with probability 1/2. Listening costs 1 and tells the right side with probability 0.85. Opening the door without the tiger pays 10, opening the other one costs 100. After a door is opened, the tiger is placed anew. *By hand.* If we hear "left" once, the belief in left is 0.85. If we hear it twice, it is $0.85^2/(0.85^2+0.15^2)=0.970$. "Left" and then "right" brings us back to 0.5.

When should we open the right door? With belief $b$ in left, opening the right door is worth $10b-100(1-b)=110b-100$. Listening costs 1. In the last step, opening is better than one more listening if $110b-100>-1$, so for $b>0.9$. After one signal we are at 0.85, not enough. After two equal signals we are at 0.970, and opening is worth 6.68 on average.

*The value with three steps.* Listen twice, for −2. With probability $0.85^2+0.15^2=0.745$ both signals agree. Then we open, worth 6.68. Otherwise we listen once more, for −1. Together this is $-2+0.745\cdot6.678-0.255=2.72$.

```python
# Game and POMDP checks: minimax LP, Hedge dynamics in RPS, tiger belief updates.
def games_and_beliefs_checks():
    import numpy as np
    from scipy.optimize import linprog
    A = np.array([[2., -1.], [-1., 1.]])
    # maximize v s.t. x^T A_j >= v, sum x = 1, x >= 0  ->  variables (x1, x2, v)
    res = linprog(c=[0, 0, -1], A_ub=np.c_[-A.T, np.ones(2)], b_ub=np.zeros(2),
                  A_eq=[[1, 1, 0]], b_eq=[1], bounds=[(0, 1), (0, 1), (None, None)])
    assert np.allclose(res.x[:2], [.4, .6], atol=1e-7) and np.isclose(res.x[2], .2)
    R = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], float)
    eta, T = .1, 5000
    lx, ly = np.array([.5, 0, 0]), np.zeros(3)                # start away from uniform
    avg_x = np.zeros(3); dist = []
    for t in range(T):
        x = np.exp(lx - lx.max()); x /= x.sum(); y = np.exp(ly - ly.max()); y /= y.sum()
        avg_x += x; dist.append(np.abs(x - 1 / 3).sum())
        lx += eta * (R @ y); ly += eta * (-R.T @ x)
    avg_x /= T
    assert np.abs(avg_x - 1 / 3).max() < .02 and dist[-1] > dist[0]
    b = .5
    def update(b, heard_left, acc=.85):
        like_l, like_r = (acc, 1 - acc) if heard_left else (1 - acc, acc)
        return like_l * b / (like_l * b + like_r * (1 - b))
    b1 = update(b, True); b2 = update(b1, True); b3 = update(b1, False)
    assert np.isclose(b1, .85) and abs(b2 - .970) < 1e-3 and np.isclose(b3, .5)
    print('Games: equilibrium', res.x[:2], 'value', res.x[2], 'average RPS strategy', avg_x,
          'last-iterate distance start/end', dist[0], dist[-1], 'beliefs', b1, b2)
games_and_beliefs_checks()
```

The first part of this program checks the game with heads and tails, the second the circles in rock-paper-scissors, the third the tiger beliefs. The linear program and the beliefs are exact. The simulation shows one step size and one start. The general statements are the theorems above.

### Why POMDP value functions are piecewise linear and convex

**Theorem (Smallwood and Sondik, 1973).** For a finite POMDP and finite horizon $h$, the optimal value is $V_h(b)=\max_{\alpha\in\Gamma_h}\alpha^\top b$ for a finite set $\Gamma_h$ of vectors.

Such a function is a maximum of linear functions of the belief. In one dimension it looks like the upper edge of several straight lines, so it bends only upwards. This is what **piecewise linear and convex** means.

*The idea.* A *conditional plan* says what to do now and, for each possible observation, which plan to follow then. If we fix a plan and a start state $s$, the expected total reward is a number $\alpha(s)$. If the start state is uncertain, the expected reward is the average $\sum_sb(s)\alpha(s)=\alpha^\top b$. It is linear in $b$. The best plan for a belief is the best among finitely many, which gives the maximum. For the last step of the tiger problem the three lines are −1 for listening, $110b-100$ and $10-110b$ for the two doors.

*Proof by induction.* $V_0=0$ is linear. Suppose $V_{h-1}(b)=\max_{\alpha\in\Gamma_{h-1}}\alpha^\top b$. The Bellman equation for beliefs is

```math
V_h(b)=\max_a\Big[\sum_sb(s)R(s,a)+\sum_o\Pr(o\mid b,a)\thinspace V_{h-1}(b^{a,o})\Big],
```

where $b^{a,o}$ is the belief after action $a$ and observation $o$. It is a quotient, and the divisor is exactly $\Pr(o\mid b,a)$. So the factor in front cancels it:

```math
\Pr(o\mid b,a)V_{h-1}(b^{a,o})=\max_{\alpha\in\Gamma_{h-1}}\sum_{s'}\alpha(s')O(o\mid s',a)\sum_sP(s'\mid s,a)b(s).
```

This is a maximum of functions that are linear in $b$. The sum over the observations of such maxima is again a maximum, taken over the choice of one $\alpha$ for each observation. The maximum over $a$ adds one more choice. So $V_h$ is a maximum of at most $\vert A\vert\thinspace\vert\Gamma_{h-1}\vert^{\vert O\vert}$ linear functions. $\square$

**What convexity means.** Before an observation we have the belief $b$. After it we have one of several beliefs, whose average is $b$. For a convex function the average of the values is at least the value of the average. So on average an observation cannot lower the value. This is again the statement that free information does not hurt.

**Why this is hard.** The number of vectors can grow doubly exponentially. Planning with a finite horizon is PSPACE-complete (Papadimitriou and Tsitsiklis, 1987), and for an infinite horizon it is undecidable whether a policy with a certain value exists (Madani, Hanks and Condon, 2003). Both results are cited. *Point-based* solvers keep only the vectors that are best at some sampled beliefs. Networks with a memory give up the exact belief and learn a summary of the history (Chapters 15 and 30). A frequent mistake is to stack the last few observations and to assume that this is a state. It works if the hidden thing shows itself quickly, like a velocity. It fails if one must remember for a long time which door it was.

```python
# The tiger POMDP: the optimal finite-horizon value is the maximum of finitely many linear functions of the belief
# (one per conditional plan), hence piecewise linear and convex.
import numpy as np, itertools
def t32_pomdp_checks():
    # States: tiger left (0) / right (1). Actions: listen (0), open left (1), open right (2). Observations: hear left / right.
    R = np.array([[-1.0, -1.0], [-100.0, 10.0], [10.0, -100.0]])            # R[a, s]
    Obs = np.array([[0.85, 0.15], [0.15, 0.85]])                              # Obs[s, o] after listening
    H = 3
    def alpha_vectors(h):                                                     # all conditional plans of length h
        if h == 0: return [np.zeros(2)]
        nxt = alpha_vectors(h - 1); out = []
        for a in range(3):
            if a == 0:                                                         # listening: state unchanged, informative o
                for choice in itertools.product(range(len(nxt)), repeat=2):    # a sub-plan for each observation
                    out.append(R[a] + sum(Obs[:, o] * nxt[choice[o]] for o in range(2)))
            else:                                                              # opening resets the tiger uniformly
                for c in range(len(nxt)):
                    out.append(R[a] + 0.5 * nxt[c].sum() * np.ones(2))   # uninformative observation; same sub-plan
        return out
    alphas = np.array(alpha_vectors(H))
    beliefs = np.linspace(0, 1, 201)
    def V(b, h):                                                              # value by recursion on the belief
        if h == 0: return 0.0
        bel = np.array([b, 1 - b]); best = -np.inf
        for a in range(3):
            if a == 0:
                val = bel @ R[0]
                for o in range(2):
                    po = bel @ Obs[:, o]; val += po * V(bel[0] * Obs[0, o] / po, h - 1)
            else: val = bel @ R[a] + V(0.5, h - 1)
            best = max(best, val)
        return best
    v_dp = np.array([V(b, H) for b in beliefs])
    v_alpha = (alphas @ np.vstack([beliefs, 1 - beliefs])).max(0)
    second = np.diff(v_dp, 2)                                                 # convexity: second differences >= 0
    return len(alphas), np.abs(v_dp - v_alpha).max(), second.min(), V(0.5, H), V(0.97, H)
t32_na, t32_err, t32_conv, t32_v50, t32_v97 = t32_pomdp_checks()
print("tiger, horizon 3: %d conditional plans; max |DP value - max of alpha vectors| = %.1e; min second difference %.2e (convex)" % (t32_na, t32_err, t32_conv))
print("value at belief 0.5: %.3f; at belief 0.97: %.3f" % (t32_v50, t32_v97))
assert t32_err < 1e-9 and t32_conv > -1e-9
```

The program lists all 255 plans of length 3 of the tiger problem that can matter. The maximum of the 255 lines agrees with a direct calculation on 201 beliefs up to $10^{-14}$. The value is 2.720 at the belief 1/2, as we calculated by hand, and 6.606 at 0.97, where it is best to open at once.

**The circle closes.** Compare the last formulas with AIXI. A mixture over environments is a belief whose hidden state is the *environment itself*, and this state never changes. The Bayes-optimal value is therefore a convex function of the prior weights. AIXI is the solution of an infinitely large POMDP. This explains in one sentence why it gathers information, why it can be calculated for two hidden cases, and why it cannot be calculated for all programs.

## Recent work, 2024 to December 2026

We group the newer works by question. Everything here is reported from the abstracts unless we say otherwise. Many works of 2026 are preprints without review, and we repeated none of the experiments or proofs.

**Can a universal agent work without a model of the world?** All agents of this chapter that are proved to be good keep a mixture over environments. Kim and Lee (2026) introduce AIQI. It applies universal induction not to environments and not to policies but to the distribution of the action values, the future sums of rewards. They prove that it is strongly asymptotically $\varepsilon$-optimal if the truth has positive weight in its class. It is the first such result for a model-free agent, according to the authors.

**What happens if the predictor is only approximate?** Real networks are not Solomonoff's predictor. Li and Teng (2026) show for prediction what we derived in small: the extra error is of order $\eta$ on average over the prior and of order $\eta/w_\mu$ for the worst task. Suwandi (2026) asks the same for agents. A planner decides itself where its predictor is used, and it can be drawn to places where the predictor is too optimistic. So the rarity of the task and the rarity of the action multiply. This is the theoretical side of our experiment with the opponent.

**Are language models approximations of Solomonoff induction?** The opinions differ. Ebtekar, Hutter and Sutherland (2026) argue that only algorithmic information theory can justify the bias that makes learning possible, and mention evidence that frontier systems roughly approximate it. Ozelim, Uthamacumaran and Zenil (2026) warn. No computable model approaches Solomonoff's predictor uniformly over all environments, since each has simple environments that it never learns. "Closer" can only be meant for one environment at a time. Both statements can be true together. The first is about a principle, the second about what may be claimed for a given system.

**What exactly does Solomonoff's predictor learn?** Often only some of the bits follow a rule, for example every second one. Lattimore, Hutter and Gavane (2011) had shown that the normalized predictor finds such partial patterns, while the version without normalization can fail. Bauwens and Kuznetsov (2026) refine this. For some patterns the sum of the errors at the regular positions is not bounded, but the sum of their squares is finite, with a bound that is exponential in the length of the pattern's program. Kusum (2026) studies the variant with reflective oracles, which can also learn incomplete descriptions of the source. Hou (2026) asks how many bits must be appended to a history, like a prompt, so that the predictor behaves in a wanted way, and proves matching bounds and results about what cannot be calculated.

**Learning from generated programs.** Bloem (2025) trains on the outputs of random computations and finds that such a model adapts to real data without having seen any, and that further training on real data then converges faster. Cowsik et al. (2026) let one model propose programs for a universal machine while a second one learns to predict their outputs. The first is rewarded for sequences at the border of what the second can do. The authors call it a proof of concept. Zhou, Tian and Diggavi (2024) study how Transformers learn sources with variable contexts. In their experiments one layer was not enough and two were. They construct a Transformer with $D+2$ layers that carries out CTW of depth $D$ exactly.

**Search with a learned prior.** Levin tree search uses a policy as the prior over paths, and its bound contains the probability that the policy gives to the solution. Orseau, Hutter and Lelis (2024, 2026) start such searches at every node of the tree and divide the time between them. If a problem can be cut into parts, this can turn an exponential cost into something close to a sum of small costs. They report that a system trained from nothing on a processor without a graphics card learned to solve the $4\times4\times4$ version of Rubik's cube.

**Agents that contain models of each other.** Meulemans et al. (2026) report that agents built from foundation models, when they plan, reach stable cooperation in simple social dilemmas, where classical theory predicts that both sides defect. Their explanation is similarity: an agent that believes the other to be like itself takes its own decision as evidence about the other's. Whether this lasts against an opponent who is only pretending to be similar is a question that one should ask at once.

**Solving games faster.** Li and Huang (2026) examine why it helps in CFR to update the two players alternately. The common explanation, that this acts like optimism about the opponent's next move, did not pass their controlled test. It is a useful reminder that an established trick may have no established reason.

**Safer exploration.** The works on mentors, pessimism and imagined large losses are described in the section on alignment. Aryal et al. (2026) test another idea, *infra-Bayesianism*, in a first small implementation. Where no prior can be justified, the agent keeps a set of hypotheses and maximizes the worst case.

**Open questions.** Is there a natural choice of the reference machine, or an argument that agents need less than that? What is the right notion of optimality for an agent that can be destroyed, when asymptotic optimality is dangerous and Pareto optimality is empty? How should an agent reason about its own limited computation? How can we test whether a trained network carries out something like a mixture, and over which class? And how should one evaluate a general agent when every fixed collection of tasks is soon learned? None of these has an accepted answer.

## Implementation laboratory

The last program puts the first half of the chapter together. The first part tests the dominance bound on all 1,024 sequences of ten bits. The second calculates a posterior. The third is context-tree weighting of depth 3, written for one sequence and with a dictionary for the nodes. The program of the experiment used arrays for many sequences instead. Compare how both store the logarithm of the weighted probability and update the path from the leaf to the root. The fourth solves the two-armed machine by expectimax.

```python
import itertools, math
import numpy as np

# A finite Bayesian mixture over Bernoulli models, with the dominance bound checked on every 10-bit string.
thetas = [0.1, 0.3, 0.5, 0.7, 0.9]; w = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
def model_prob(x, th): return np.prod([th if b else 1 - th for b in x])
worst_gap = -np.inf
for x in itertools.product([0, 1], repeat=10):
    xi = sum(wk * model_prob(x, th) for wk, th in zip(w, thetas))
    for wk, th in zip(w, thetas):
        gap = -math.log(xi) - (-math.log(model_prob(x, th)))      # extra log-loss of the mixture
        worst_gap = max(worst_gap, gap - math.log(1 / wk))
print("max over strings and models of [mixture loss - model loss - log(1/w)]:", worst_gap, "(must be <= 0)")

# Posterior weights and predictive probability after observing a sequence.
x = [1, 1, 0, 1, 1, 1, 0, 1, 1, 1]
post = w * np.array([model_prob(x, th) for th in thetas]); post /= post.sum()
print("posterior:", post.round(3), " predictive P(next=1):", (post * np.array(thetas)).sum().round(3))

# Context-tree weighting of depth 3 with KT estimators, compared with an order-0 KT estimator.
def kt_update(counts, bit):
    a, b = counts; p = ((b if bit else a) + 0.5) / (a + b + 1); counts[bit] += 1; return p
def ctw_logloss(seq, D=3):
    nodes = {}                                                    # context tuple -> [counts, log_kt, log_w]
    total = 0.0
    for t in range(D, len(seq)):
        ctx = tuple(seq[t - D:t])[::-1]                          # most recent symbol first
        path = [ctx[:d] for d in range(D + 1)]
        before = {}
        for c in path:
            if c not in nodes: nodes[c] = [[0, 0], 0.0, 0.0]
            before[c] = nodes[c][2]
        root_before = nodes[()][2]
        for c in reversed(path):                                  # update from the leaf up
            node = nodes[c]
            node[1] += math.log(kt_update(node[0], seq[t]))
            if len(c) == D: node[2] = node[1]
            else:
                kids = sum(nodes[c + (s,)][2] if c + (s,) in nodes else 0.0 for s in (0, 1))
                m = max(node[1], kids); node[2] = m + math.log(0.5 * math.exp(node[1] - m) + 0.5 * math.exp(kids - m))
        total -= nodes[()][2] - root_before
    return total
rng = np.random.default_rng(0)
seq = [0, 1, 1]
for _ in range(3000):                                             # a second-order Markov source: next = XOR of last two, flipped 5%
    seq.append((seq[-1] ^ seq[-2]) ^ int(rng.random() < 0.05))
counts = [0, 0]; order0 = -sum(math.log(kt_update(counts, b)) for b in seq[3:])
print(f"bits per symbol: CTW depth 3 {ctw_logloss(seq) / (len(seq) - 3) / math.log(2):.3f}, "
      f"order-0 KT {order0 / (len(seq) - 3) / math.log(2):.3f}, source entropy {-(0.05 * math.log2(0.05) + 0.95 * math.log2(0.95)):.3f}")

# Expectimax with Bayesian updating: the value of information in a two-armed bandit.
def V(h, a_s, b_s, prior_good=0.5, safe=0.5):
    """Max expected reward over h pulls; unknown arm success prob is 0.9 (good) or 0.1 (bad)."""
    if h == 0: return 0.0
    num = prior_good * 0.9 ** a_s * 0.1 ** b_s; den = num + (1 - prior_good) * 0.1 ** a_s * 0.9 ** b_s
    pg = num / den; p1 = pg * 0.9 + (1 - pg) * 0.1
    v_safe = safe + V(h - 1, a_s, b_s, prior_good, safe)
    v_risky = p1 * (1 + V(h - 1, a_s + 1, b_s, prior_good, safe)) + (1 - p1) * V(h - 1, a_s, b_s + 1, prior_good, safe)
    return max(v_safe, v_risky)
for h in [1, 2, 5, 10]:
    print(f"horizon {h}: optimal value {V(h, 0, 0):.3f}  vs always-safe {0.5 * h:.3f}")
```

The largest violation in the first line is negative, so the bound holds everywhere. It is −0.16 and not 0, because the bound ignores what the other models contribute. CTW needs 0.309 bits per symbol, close to the entropy of 0.286. The values of the machine are 0.500, 1.160, 3.169 and 6.556 for 1, 2, 5 and 10 pulls. The second one is the number that we calculated by hand.

## Interview questions with model answers

**"What does a Bayesian mixture guarantee?"** On every sequence its total log-loss is at most $\log(1/w_\mu)$ larger than that of any model $\mu$ in the class. This follows from dominance: a sum is at least as large as each of its terms. If the truth is in the class, the total expected divergence between true and mixed predictions is bounded by the same number, so the predictions converge. If the truth is not in the class, the mixture is nearly as good as the best model we have, and no better.

**"What is Solomonoff induction?"** Bayesian prediction with all computable explanations at once. Feed a universal machine with random bits. The prediction is the conditional probability of its next output symbol. An explanation with $\ell$ bits gets the weight $2^{-\ell}$. For every computable source $\mu$ the total expected loss is at most $K(\mu)$ bits plus a constant that depends on the machine. It is a definition and not an algorithm, because the sum over all programs cannot be calculated.

**"Why is Kolmogorov complexity uncomputable?"** Suppose a program calculated it. Then a slightly longer program could print the first string with a complexity above $L$. This program needs only about $2\log_2L$ bits more than a constant. For large $L$ it would be shorter than $L$, although its output has no program that short.

**"What is AIXI, and why is it not a recipe for AGI?"** The agent that plans optimally with Solomonoff's mixture over all computable environments. It cannot be calculated. Its behaviour depends on the reference machine, and for some machines it never explores. It is Pareto optimal, but so is every policy. A trap can end everything. And it maximizes a given reward, so it does not touch the question of what we want. It is a useful point of comparison.

**"How does exploration arise in a Bayes-optimal agent?"** The plan contains the agent's own future learning. After an informative action the later decisions are better, and the expectimax recursion counts this gain. In the two-armed example, trying the unknown arm is worth 1.16 over two pulls, against 1 for the known arm, although a single pull is worth the same. There is no separate bonus. But the exploration is only as good as the prior.

**"How do modern LLM agents relate to universal agents?"** The pretrained network plays the role of the prior, the context that of the history, and sampling or tree search that of the plan. The differences matter more. The prior comes from data and may give the true situation hardly any weight. The memory is limited. There is no guarantee for actions. The practical limits are reliability over many steps, the description of the goal, and supervision.

**"What is the difference between a prefix-free code and a uniquely decodable one, and why do we use the first?"** In a prefix-free code no codeword begins another, so the end of each word is recognized at once. The lengths satisfy $\sum2^{-\ell}\le1$, and therefore $2^{-\ell}$ can serve as a prior. Uniquely decodable codes satisfy the same inequality (McMillan's theorem), so nothing is lost by demanding the simpler property.

**"Explain Monte Carlo tree search in one minute."** Repeat four steps. Go down the known tree, choosing at each node the action with the best mean plus a bonus for rarely tried actions. Add one new node. Estimate its value with a quick simulation or a network. Send the result back up and update means and counts. At the end play the most visited action. It needs only a simulator. It fails quietly if the estimates at the leaves are misleading.

**"What do pass@$`k`$ and pass^$`k`$ measure?"** The first asks whether at least one of $k$ attempts succeeds, the second whether all do. The first fits a tool whose results can be checked, for instance by tests. The second fits an assistant that works alone. Neither follows from the mean success, because tasks differ in difficulty.

**"What is exploitability, and why not simply use win rates?"** It is what a perfect opponent could win against my strategy beyond the value of the game. It is zero only for an equilibrium strategy. A win rate is measured against particular opponents. In a game with circles it can rise for ever without any progress.

**"Two bidders, sealed bids. The other's valuation is uniform between 0 and 1. How do you bid?"** *(Reported: Point72, PracHub, 2025, in our wording.)* First ask which auction it is. If the winner pays the *second* highest bid, bid exactly your own valuation $v$. Your bid decides only whether you win, not what you pay. Bidding more can only add cases in which you pay more than $v$, bidding less only loses cases with a gain. No assumption about the other is needed. If the winner pays the own bid, and the other bids half of the valuation, a bid $b\le\frac12$ wins with probability $2b$, so the gain is $2b(v-b)$. It is largest at $b=v/2$. So "bid half" is a best reply to itself, an equilibrium.

## Hard interview questions with worked answers

The theoretical part of this chapter appears mainly in research interviews on foundations. The part on agents is asked in almost every interview for work with language models, usually as questions about reliability and evaluation. The conventions are those of Chapter 1's question section.

**Q1 (math). "Prove that a Bayesian mixture predicts almost as well as the best model in its class."** Let $\xi(x_{1:n})=\sum_\nu w_\nu\nu(x_{1:n})$ with weights $w_\nu>0$. All terms are nonnegative, so $\xi(x_{1:n})\ge w_\nu\nu(x_{1:n})$ for each $\nu$. Taking the negative logarithm gives $-\log\xi(x_{1:n})\le-\log\nu(x_{1:n})+\log(1/w_\nu)$. By the chain rule, $-\log\xi(x_{1:n})$ is the sum of the losses of the single predictions. So the excess is at most $\log(1/w_\nu)$ on *every* sequence, not only on average, and it does not grow with $n$. With the weight $2^{-K(\nu)}$ it is $K(\nu)\ln2$ nats: simple models are learned cheaply. The same argument is the core of Solomonoff induction and of minimum description length. For finitely many experts it is the Hedge algorithm with learning rate one and log-loss (Chapter 31, Q6).

**Q2 (stats). "An agent completes each step of a 20-step task correctly with probability 0.95, independently. How often does it succeed, and what does this imply for agent design?"** If every step must succeed, $0.95^{20}\approx0.36$. With 0.99 per step it is 0.82, with 0.999 it is 0.98. So long tasks are decided by small error rates. This is one reason why success on tasks with many steps is much lower than the quality of single steps suggests. What follows? Check after each step, by tests or by reading the state of the world. If 80 percent of the errors are noticed and the step repeated, 0.36 becomes 0.81. Use tools that do more work per call, so that fewer steps are needed. Ask before steps that cannot be undone. And evaluate with repeated attempts, reporting pass^$`k`$ (all $k$ succeed) next to pass@$`k`$ (at least one does), since a user experiences reliability and not the best of several tries. Then name the weak assumption: errors are not independent. A misunderstood task spoils many steps at once, and the average over tasks hides that some always fail.

**Q3 (stats). "Self-consistency samples several reasoning chains and takes a majority vote. When does voting help, and when does it hurt?"** Suppose there are two possible answers and each sample is right independently with probability $p>1/2$. Then the majority of $n$ samples is right with a probability that goes to one (Condorcet's jury theorem). With $p=0.6$ and 15 votes it is 0.79. With many possible answers the right one only needs to be more frequent than each wrong one. Voting hurts when the most frequent answer is wrong. With 0.35 for the right answer and 0.45 for a popular mistake, the accuracy falls from 0.35 with one vote to 0.12 with 101 votes. So the limit of voting is the share of questions whose *most common* answer is right, and the accuracy over a mixed set of questions can rise and later fall. It saturates there, whatever we pay. Two practical conditions come on top. The answers must be comparable, which is easy for numbers and hard for texts. And the samples share the misunderstandings of the model and of the prompt. For open answers one needs a verifier, which can be exploited in turn (Chapter 36).

**Q4 (depth). "What is prompt injection, and how do you defend an agent that reads web pages and emails?"** The agent places foreign text into its context, and this text may contain instructions. The model cannot separate data from instructions with certainty, since both are text. So the defence must hold even if the model is deceived. First separate the rights: the component that reads foreign text has no sensitive tools, and the component that acts never sees the raw text. Give each task only the rights it needs, with allowed lists for tools and recipients. Let the user confirm actions with consequences, showing the real recipient and content. Add layers that lower the rate: marked foreign text, training, filters, monitoring of unusual sequences. Test with attackers who know the defence. Report useful work together with the rate of successful attacks. Interviewers want to hear that this is a problem of system security with a threat model, and that no wording of the prompt solves it.

**Q5 (depth). "How would you train an agent with RL when the only reward is whether the final task succeeded?"** With 50 tool calls and one reward, nothing says which step helped. Several measures work together. Run several attempts per task and compare them with each other, as GRPO does (Chapter 36), so that the baseline is the difficulty of this task. Choose tasks that the agent solves sometimes, because tasks that always or never succeed teach nothing. Start with easy ones. Use checkable intermediate signals, such as a test that passes, and guard them against cheating. Learn a value for states of the agent, to give each step its own baseline, or estimate it by continuing several times from the same point. Practical difficulties are attempts of very different length, environments that must be isolated and reset, failures of the environment that must not count as failures of the agent, and test tasks that resemble the training tasks.

**Q6 (depth). "An agent's context fills up during a long task. What are your options?"** Summarize the earlier part, and keep identifiers, decisions and open questions literally. Move information into files or a database that the agent can read again. Search the past for relevant pieces (Chapter 34). Give parts of the task to helpers with an empty context, who return a short result. Cut long tool outputs and offer a way to request the rest. Each of these can lose something that matters later. So keep the complete log and make the loss repairable. And evaluate with tasks that need an early detail, since average scores do not notice a bad memory.

**Q7 (breadth). "Why is AIXI incomputable, and what does the theory still teach about practical agents?"** The mixture needs the output of all programs, and some never answer. Not even its limit is always reachable: for infinite horizons and the original definition of value, some versions are not limit computable even up to $\varepsilon$ (Leike and Hutter, 2015). The lessons are these. A Bayes-optimal agent explores as much as its prior suggests, and a bad prior can stop it for ever. Guaranteed exploration must be added, and it is dangerous where mistakes are final. Predictions converge only for the actions that are taken. In practice we meet the same facts as the dependence of a language-model agent on its training, as the need for exploration in RL, and as the limits of learning from logs.

```python
# Checks for the interview answers of this section.
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)

# Q1: mixture log-loss regret is at most log(1/w) for the best model, on every sequence.
models = np.array([0.2, 0.5, 0.7, 0.9]); w = np.array([0.4, 0.3, 0.2, 0.1])
for p_true in (0.7, 0.88):
    x = rng.random(5000) < p_true
    ll = np.array([np.sum(np.where(x, np.log(m), np.log(1 - m))) for m in models])
    mix = np.logaddexp.reduce(np.log(w) + ll)
    best = ll.argmax(); print(f"Q1 data p={p_true}: regret vs best model {ll[best] - mix:.3f} nats, bound log(1/w) = {np.log(1 / w[best]):.3f}")

# Q2: compounding per-step reliability.
print("Q2 success over 20 steps at p = 0.95, 0.99, 0.999:", [round(p ** 20, 3) for p in (0.95, 0.99, 0.999)])

# Q3: majority voting accuracy, independent and with a dominant wrong answer.
print("Q3 P(majority of 15 correct | p=0.6):", round(1 - stats.binom.cdf(7, 15, 0.6), 3))
# three-way answers: correct 0.35, a common wrong answer 0.45, scattered wrong 0.20
for n in (1, 5, 25, 101):
    votes = rng.multinomial(n, [0.35, 0.45, 0.20], size=20000); correct = (votes[:, 0] > votes[:, 1]) & (votes[:, 0] > votes[:, 2])
    print(f"Q3 plurality of {n:>3} with a dominant wrong answer: accuracy {correct.mean():.3f}")
```

**Q8 (math). "State and prove the running-time guarantee of Levin search. Why is it not a practical algorithm?"** Take a prefix-free set of programs. In phase $i$ a program of length $\ell$ may run until it has used $2^{i-\ell}$ steps. By Kraft's inequality the phase costs at most $2^i$ steps. A program with length $\ell^\ast$ and running time $t^\ast$ that solves the problem is finished by phase $\ell^\ast+\lceil\log_2t^\ast\rceil$. All phases up to there cost less than $2^{\ell^\ast+\lceil\log_2t^\ast\rceil+1}\le4\cdot2^{\ell^\ast}t^\ast$. So the search is as fast as the best program, up to a constant factor. But the factor $2^{\ell^\ast}$ is exponential in the length of this program, and realistic programs have thousands of bits. It is useful for orders of growth, for very short programs, and as a principle: share the time according to a prior, and programs that never stop do no harm. With a good learned prior the factor becomes small.

**Q9 (depth). "A curiosity-driven agent gets stuck watching a television that shows random static. Explain the failure in the language of knowledge-seeking agents, and fix it."** Its bonus is the prediction error or the entropy of the observations. Noise can never be predicted, so the bonus never ends. An agent that seeks *information gain* compares its beliefs before and after. Once it knows that the pictures are noise, new pictures do not change its beliefs, and the bonus vanishes. In practice one approximates this. Reward the *decrease* of the error (learning progress) and not its size. Or use the disagreement of several models, which disappears when all agree that it is noise. Or predict only features that the agent can influence.

**Q10 (math). "Show that a sequential Bayesian predictor's prequential code length equals the Bayes mixture code length, and give the Bernoulli regret."** For any joint distribution $q$, the product of the conditional probabilities is the joint probability: $\prod_tq(x_t\mid x_{< t})=q(x_{1:n})$. The Bayesian prediction $\int w(\theta\mid x_{< t})p_\theta(x_t)d\theta$ *is* the conditional probability of the mixture $\int w(\theta)p_\theta(x_{1:n})d\theta$. So the sum of the losses is the mixture's code length. For coin tosses with the Jeffreys prior this is the KT estimator. Its regret is at most $\frac12\log_2n+1$ bits. The smallest possible worst-case regret, that of NML, is about $\frac12\log_2(n\pi/2)$. For $n=1000$ the program prints 5.81 and 5.33 bits.

**Q11 (depth). "A colleague claims a 70-billion-parameter model is the best compressor of a 1-gigabyte dataset because its log-loss is lowest. Respond."** The lowest log-loss gives the shortest code *if the reader already has the model*. Otherwise the model must be sent as well. With 16 bits per parameter it has 140 gigabytes, so the total is about 14,000 percent of the original. The fair comparison is model plus data, the two-part code. For each amount of data there is a best model size. The claim is right only if the model counts as shared knowledge, for example because it was trained on other data and serves many datasets. Then one must also make sure that the dataset was not part of the training.

**Q12 (math). "Derive the risk-plus-ambiguity and the extrinsic-plus-epistemic forms of expected free energy, and say which action an agent with flat preferences chooses."** Let $q(o,s)=p(o\mid s)q(s)$ under a plan. The risk is $`\sum_oq(o)\log\frac{q(o)}{\tilde p(o)}=-H(o)-\mathbb E_q[\log\tilde p(o)]`$. The ambiguity is $`\mathbb E_{q(s)}[H(p(o\mid s))]=H(o\mid s)`$. Their sum is $`-\mathbb E_q[\log\tilde p(o)]-\big(H(o)-H(o\mid s)\big)=-\mathbb E_q[\log\tilde p(o)]-I(s;o)`$. With flat preferences the first part is the same for every plan. So the agent chooses the plan with the largest expected information about the hidden state. It looks before it acts. Add the critical remark: the information term is part of the definition of $G$ and does not follow from the variational free energy.

```python
# Checks for Q8-Q12.
import numpy as np
from math import comb, log2
from scipy.special import betaln

# Q8: Levin phase costs never exceed 2^i for a Kraft-tight prefix-free set (lengths 2k+1, 2^k programs each).
lengths = [2 * k + 1 for k in range(12) for _ in range(2 ** k)]
for i in (5, 11, 17):
    cost = sum(2 ** (i - l) for l in lengths if l <= i); print(f"Q8 phase {i}: cost {cost} <= 2^i = {2 ** i}"); assert cost <= 2 ** i

# Q10: KT regret and NML regret at n = 1000.
n = 1000
nml = log2(sum(comb(n, k) * (k / n) ** k * (1 - k / n) ** (n - k) for k in range(n + 1)))
ml = lambda k: (k * log2(k / n) if k else 0) + ((n - k) * log2(1 - k / n) if k < n else 0)
kt = max(ml(k) - (betaln(k + .5, n - k + .5) - betaln(.5, .5)) / np.log(2) for k in range(n + 1))
print(f"Q10 n={n}: NML regret {nml:.3f} bits, KT worst-case regret {kt:.3f} bits, bound {0.5 * log2(n) + 1:.3f}")

# Q11: two-part code length of a 70B-parameter fp16 model plus 8.3% of 1 GB, relative to 1 GB.
print(f"Q11 adjusted rate: {(70e9 * 2 + 0.083 * 1e9) / 1e9:.1%}")

# Q12: the two forms of expected free energy agree for a random generative model and preference.
rng = np.random.default_rng(1)
A = rng.dirichlet(np.ones(3), size=4).T; qs = rng.dirichlet(np.ones(4)); pref = rng.dirichlet(np.ones(3))
qo = A @ qs; joint = A * qs
risk_amb = np.sum(qo * np.log(qo / pref)) + np.sum(qs * -np.sum(A * np.log(A), 0))
ext_epi = -np.sum(qo * np.log(pref)) - np.sum(joint * np.log(joint / (qo[:, None] * qs[None, :])))
print(f"Q12 risk + ambiguity {risk_amb:.6f} = extrinsic - epistemic {ext_epi:.6f}"); assert abs(risk_amb - ext_epi) < 1e-12
```

**Q13 (math). "Does a Bayesian agent with a prior containing the true environment learn the environment?"** It learns to predict what it experiences. The total expected divergence along its own history is at most $\log(1/w_\mu)$. For a pure observer, by Blackwell and Dubins, the predictions of the whole future agree in the limit. For an agent the history depends on its actions, and nothing is said about actions that it does not take. In our program a myopic agent has a mean total divergence of 1.2, below $\ln16$, but in a third of the runs it ends on the worse arm and misjudges the other one by 0.34. So acting well in the long run needs additional exploration, for example Thompson sampling. For the same reason a log of old data cannot show what other actions would have done.

**Q14 (depth). "Is AIXI approximable?"** Ask first which part and in which sense. The predictor is limit computable: a program can produce guesses that converge, without a known error. For the agent it depends on the definition. Leike and Hutter (2015) show that no AIXI is computable, and that with the original definition and an infinite horizon some versions are not limit computable even if a loss of $\varepsilon$ is allowed. With the recursive definition an $\varepsilon$-optimal version is limit computable. Practical systems approximate something else. Context-tree weighting is exact, but for a small class. Tree search approximates expectimax for a finite horizon. Neither inherits a guarantee for all computable environments.

**Q15 (math). "Why does no-regret self-play converge to a Nash equilibrium in zero-sum games, and what does CFR add?"** Let $\bar v$ be the mean payment. Since payments are linear, $\max_xx^\top A\bar y=\bar v+R_x/T$ and $\min_y\bar x^\top Ay=\bar v-R_y/T$. The difference, the total gain from best replies, is $(R_x+R_y)/T$ and goes to zero. It holds for the averages. The present strategies may run in circles. CFR makes this practical for games with hidden information. It runs regret matching in each information set with values weighted by the probability that chance and the opponent lead there. The total regret is at most the sum of the positive local regrets, which gives a rate of $O(1/\sqrt T)$. With more players or other payments one gets only coarse correlated equilibria.

**Q16 (math). "Prove that the finite-horizon POMDP value function is piecewise linear and convex."** By induction. $V_0=0$. Let $V_{h-1}(b)=\max_\alpha\alpha^\top b$. In the Bellman equation the value after an observation is multiplied by the probability of this observation, and this probability is exactly the divisor of the new belief. So the product is $\max_\alpha\sum_{s'}\alpha(s')O(o\mid s',a)\sum_sP(s'\mid s,a)b(s)$, a maximum of linear functions of $b$. Sums and maxima of such functions are of the same kind. The number of vectors is at most $\vert A\vert\vert\Gamma_{h-1}\vert^{\vert O\vert}$. In words: each complete plan has a value that is linear in the belief, and we take the best plan. Convexity says that information has nonnegative value. The growth of the number explains why exact planning is so hard.

**Q17 (math). "You fill a deck with cards labelled 1 to $`n`$, in any proportions. In each round your opponent, who knows the deck, names a number, draws a card, pays you its label, and puts it back. The game ends when the number was right. Which deck is best for you?"** *(Reported: quantitative research, PracHub, 2026, in our wording. We assume that the last card is paid too.)* Let $p_k$ be the share of the label $k$ and $\mu$ the mean label. Nothing changes from round to round, so the opponent cannot do better than to name the same best number always. With the number $k$ the game lasts $1/p_k$ rounds on average, and each round costs $\mu$ on average. The total is $\mu/p_k$ (Wald's identity). The opponent takes the most frequent label, so we receive $\mu/\max_kp_k$. We want high labels and no frequent label. Fix the maximum at $1/m$. Then the best we can do is to put $1/m$ on each of the $m$ highest labels. The result is $m$ times their mean, that is, their sum. The sum grows with every label that we add. So take all: the uniform deck, with the value $n(n+1)/2$. For $n=10$ this is 55. A deck with only the five highest labels gives 40.

**Q18 (coding). "A deck has 26 red and 26 black cards. You draw one after the other. Red pays 1, black costs 1. You may stop at any time. What would you pay to play?"** *(Reported: Soros Fund Management, PracHub, in our wording.)* This is expectimax with a small state, the numbers $r$ and $b$ of remaining cards. Let $V(r,b)$ be the best expected gain from now on. Then

```math
V(r,b)=\max\Big(0,\ \frac r{r+b}\big(1+V(r-1,b)\big)+\frac b{r+b}\big(-1+V(r,b-1)\big)\Big).
```

*By hand* for one card of each colour: the first card is red with probability 1/2, then stop with 1. If it is black, draw the second card, which must be red, and end at 0. So the value is 1/2. The full deck is worth 2.62. It is positive although the deck is fair, because one can always draw to the end and get 0, and stopping earlier is an additional right. A risk-averse player pays less.

```python
# Two reported card games, solved exactly.
from functools import lru_cache

@lru_cache(None)
def value(red, black):
    """Best expected gain from now on: red pays 1, black costs 1, stop at any time."""
    if red == 0:
        return 0.0                          # only losses are left: stop
    if black == 0:
        return float(red)
    n = red + black
    go = (red / n * (1 + value(red - 1, black))
          + black / n * (-1 + value(red, black - 1)))
    return max(0.0, go)

for r in (1, 2, 26):
    print("%2d red and %2d black cards: the game is worth %.4f" % (r, r, value(r, r)))

def lead_to_stop(b):
    """Smallest lead at which stopping is right after b black cards were drawn."""
    return min(d for d in range(27 - b) if value(26 - b - d, 26 - b) == 0)

print("stop when ahead by", [lead_to_stop(b) for b in (0, 10, 20)],
      "after 0, 10 and 20 black cards")

def cost(p):
    """Mean total payment of the guesser who always names the most likely label."""
    mean = sum((k + 1) * q for k, q in enumerate(p))
    return mean / max(p)

n = 10
decks = {"uniform": [1 / n] * n, "only the top 5": [0] * 5 + [0.2] * 5,
         "proportional to label": [k / 55 for k in range(1, n + 1)]}
for name, p in decks.items():
    print("deck %-22s pays %.2f" % (name, cost(p)))
```

The third line of the output shows when to stop. At the start one stops only with a lead of 6 cards, after 20 black cards already with a lead of 3.

**Q19 (debugging). "Your model-based agent predicts almost perfectly on its own data, but its reward does not improve. What do you check?"** Good predictions on the own path are not evidence that the model knows the alternatives. Check first how often each action was tried in the relevant situations. In our game against the opponent with a habit, 30 percent of the runs never produced the decisive situation. Then compare the predicted and the real result of actions that the agent does not prefer, by trying some of them on purpose. Look whether the plan steers to places where the model has few data. As remedies, act on a sampled model, add a bonus for uncertain places, or subtract a penalty if exploring is dangerous. Finally test the planner alone with the true model, to separate errors of the model from errors of the search.

**Q20 (depth). "A vendor says: our agent has solved the generality benchmark X, so it is a general intelligence. How do you answer?"** The benchmark measures skill on one distribution of tasks. Ask four things. Which version, which split and which resources, at which cost per task? Was the format of the tasks in the training data, and were the tasks kept secret? How was it developed, by how many attempts on the same test? And how do results change with new kinds of tasks? Then name the principle. Universal intelligence is an average over *all* computable environments with a weight, and each benchmark is a choice of weights. A high score shows competence there. Generality means learning efficiently where nobody prepared the system, so the best evidence is new tasks written after the system was finished.

## Exercises

**Exercise 32.1.** A mixture puts prior weight $2^{-20}$ on the true model. Bound the mixture's excess cumulative log-loss in bits over any number of observations.

*Solution.* By dominance it is at most $\log_2(2^{20})=20$ bits, for every sequence and every length.

**Exercise 32.2.** Show that at most a fraction $2^{-c}$ of binary strings of length $n$ have $K(x)< n-c$.

*Solution.* There are $1+2+4+\cdots+2^{n-c-1}=2^{n-c}-1$ bit strings shorter than $n-c$. Each can be a program for at most one string. So fewer than $2^{n-c}$ of the $2^n$ strings have such a short program.

**Exercise 32.3.** Compute the KT estimator's probability of a 1 after observing 3 zeros and 1 one, and its total probability for the sequence 0001.

*Solution.* $P(1)=(1+\frac12)/5=0.3$. For the sequence, the zeros have the probabilities $\frac12$, $\frac{1.5}2$ and $\frac{2.5}3$, and the one has $\frac{0.5}4$. The product is $\frac12\cdot\frac34\cdot\frac56\cdot\frac18\approx0.039$.

**Exercise 32.4.** In the two-armed example, why is trying the unknown arm optimal at horizon 2 even though its immediate expected reward equals the safe arm's?

*Solution.* The first pull changes the second. After a success the unknown arm is good with probability 0.9, and the next pull is worth 0.82. After a failure we change to the safe arm, worth 0.5. The second pull is worth $0.5\cdot0.82+0.5\cdot0.5=0.66$ on average, more than 0.5.

**Exercise 32.5.** Levin search finds a program of length 40 bits that runs for $10^6$ steps. Bound the total work and compare it with running that program directly.

*Solution.* At most $4\cdot2^{40}\cdot10^6\approx4.4\times10^{18}$ steps. This is $4\cdot2^{40}\approx4.4\times10^{12}$ times slower than the program itself. The factor is a constant, and the constant is the whole difficulty.

**Exercise 32.6.** Explain why an asymptotically optimal agent must fall into traps in some environments, using a class of two environments.

*Solution.* Action $a$ is best for ever in the first environment and leads to zero reward for ever in the second. Action $b$ is best in the second and slightly worse in the first. Until $a$ is taken, both look the same. To be asymptotically optimal in the first, the agent must take $a$ at some time. Otherwise it loses a constant amount per step. At this moment it cannot know in which environment it is. So it takes $a$ in the second one as well and is trapped.

**Exercise 32.7.** Compute the NML regret for Bernoulli data with $n=2$ and compare it with $\frac12\log_2(n\pi/2)$.

*Solution.* The sequences 00 and 11 have the largest likelihood 1 each. The sequences 01 and 10 have $\frac12\cdot\frac12=\frac14$ each. So $C_2=1+1+\frac14+\frac14=2.5$ and the regret is $\log_22.5\approx1.32$ bits. The formula gives $\frac12\log_2\pi\approx0.83$. For $n=2$ it is poor. The gap is 0.23 bits at $n=10$, 0.08 at 100 and 0.02 at 1000.

**Exercise 32.8.** An active-inference agent has preferences $\tilde p(o)$ concentrated on one observation. Show that if all policies produce the same observation distribution, it still prefers the policy with lower ambiguity, and interpret.

*Solution.* With equal $q(o\mid\pi)$ the risk is equal, so $G$ differs only in the mean entropy of $p(o\mid s)$ over the predicted states. The agent prefers plans that lead to states with reliable observations. There it can tell what is going on, even if its wishes are fulfilled equally often.

**Exercise 32.9.** A DSL has 30 primitives and solutions are compositions of primitives. How many programs must be evaluated, in the worst case, to find a solution of length 4 by enumeration in order of length, and how does learning one new library primitive that equals a frequent pair of primitives change that for a solution containing the pair twice?

*Solution.* Up to $30+30^2+30^3+30^4=837{,}930$ programs. With the new operation there are 31, and the solution has length 2. So at most $31+31^2=992$ programs are needed. The search cost falls exponentially with the length of the description.

**Exercise 32.10.** Show that the minimizer of the expected log-loss over tasks drawn from a prior is the posterior predictive, and compute it for Bernoulli tasks with a $\mathrm{Beta}(a,b)$ prior.

*Solution.* For a history $h$ let $p(\cdot\mid h)$ be the posterior predictive. The mean log-loss of an answer $q$ is $H(p)+D_{\mathrm{KL}}(p\Vert q)$. The entropy does not depend on $q$, and the divergence is zero only for $q=p$. After $k$ successes in $n$ trials the posterior is $\mathrm{Beta}(a+k,b+n-k)$, with the mean $(k+a)/(n+a+b)$.

**Exercise 32.11.** In the folk-theorem proof, show that the bound becomes an equality when regrets are computed from expected payoffs.

*Solution.* Then $R_x=\max_x\sum_tx^\top Ay_t-\sum_tx_t^\top Ay_t$ and $R_y=\sum_tx_t^\top Ay_t-\min_y\sum_tx_t^\top Ay$. In the sum the middle terms cancel. Divide by $T$ and use linearity: $\max_xx^\top A\bar y-\min_y\bar x^\top Ay$ remains, without any inequality. If regrets are measured with sampled actions instead, the noise of the samples is added.

**Exercise 32.12.** In a POMDP with $\vert A\vert=3$ and $\vert O\vert=2$, how many alpha vectors can the exact horizon-3 value require if no vector is pruned, and why does the tiger laboratory find 255 rather than $3\cdot(3\cdot(3\cdot1^2)^2)^2$?

*Solution.* From one vector the rule $3\thinspace\vert\Gamma\vert^2$ gives 3, 27 and 2,187. In the tiger problem, the observation after opening a door says nothing. So a plan that opens needs only one continuation. The number follows $\vert\Gamma\vert^2+2\vert\Gamma\vert$, which gives 3, 15 and 255.

### More practice, from easy to hard

**Exercise 32.13.** Two models give the next bit 1 the probabilities 0.2 and 0.6. Their weights are 1/4 and 3/4. What does the mixture predict, and what are the weights after a 1?

*Solution.* $0.05+0.45=0.5$. The new weights are $0.05/0.5=0.1$ and 0.9.

**Exercise 32.14.** Can a prefix-free binary code have words of the lengths 1, 2, 3, 3? Of the lengths 1, 2, 2, 3? Give the code where possible.

*Solution.* The first sum is $\frac12+\frac14+\frac18+\frac18=1$, so yes: 0, 10, 110, 111. The second sum is $\frac98>1$, so no.

**Exercise 32.15.** The lamp of the chapter shows 1, 0. What are the weights of the three models, and what is the prediction for the next bit?

*Solution.* The products are $\frac12\cdot\frac14=\frac8{64}$, $\frac14\cdot\frac3{16}=\frac3{64}$ and $\frac14\cdot1=\frac{16}{64}$. The weights are 8/27, 3/27 and 16/27. The prediction is $\frac8{27}\cdot\frac12+\frac3{27}\cdot\frac34+\frac{16}{27}=\frac{22.25}{27}\approx0.824$.

**Exercise 32.16.** A predictor has a total expected divergence of at most 10 nats. In how many of the first 1,000 steps can the expected divergence be 0.1 or more? What does Pinsker's inequality say about the other steps?

*Solution.* In at most 100 steps, since 101 such steps would already give more than 10. In the others the divergence is below 0.1. For each fixed past with a divergence $D$, the probabilities of all events differ by at most $\sqrt{D/2}$, so by 0.224 for $D=0.1$.

**Exercise 32.17.** Give the shortest program of the toy machine for 00110011, and its length. Which part of the regularity does the machine not see?

*Solution.* Print 0, print 0, print 1, print 1, copy, stop: 12 bits instead of 18. It cannot express "each bit twice", since it can copy only the whole output so far.

**Exercise 32.18.** A mixture has the weights $w_i=\frac1{i(i+1)}$ for the models $i=1,2,3,\ldots$ Show that they sum to one, and give the price in bits for not knowing that model 1,000 is right.

*Solution.* $\frac1{i(i+1)}=\frac1i-\frac1{i+1}$, so the sum telescopes to 1. The price is $\log_2(1000\cdot1001)\approx19.9$ bits, about twice the length of the number. The second half pays for the fact that the range was not known in advance.

**Exercise 32.19.** Why can no computable predictor be universal for all computable sequences? Construct a counterexample for a given predictor $q$ that never gives probability zero.

*Solution.* Choose each next bit as the one that $q$ considers less likely, given the past (and 0 if both are equal). The rule is a program, so the sequence is computable. But $q$ gives each bit a probability of at most 1/2 and pays at least one bit per step for ever. Solomonoff's $M$ escapes only because it is not computable.

**Exercise 32.20.** For the context tree of depth 1, calculate the weighted probability of 0, 0, 0, 0 after a past bit 0, and the posterior weight of the split.

*Solution.* All four bits follow a 0. The KT probability of four equal bits is $\frac12\cdot\frac34\cdot\frac56\cdot\frac78=\frac{35}{128}$. The node for "last bit 1" has seen nothing, and its probability is 1. So both possibilities give 35/128, the mixture is also 35/128, and the weight of the split stays 1/2. The data say nothing about the question.

**Exercise 32.21.** A known arm pays 0.6. An unknown arm pays always 1 or always 0, each with probability 1/2. For which number $m$ of pulls is it right to try the unknown arm?

*Solution.* One try shows everything. Trying is worth $\frac12m+\frac12\cdot0.6(m-1)=0.8m-0.3$, not trying $0.6m$. Trying is better if $0.2m>0.3$, so from $m=2$ on.

**Exercise 32.22.** In the example of the test (known action 1, machine 10 or 0, probability 1/5), let the horizon be two rounds. How much would you pay for the test at most, instead of losing one round?

*Solution.* Without the test we get 2. If the test takes no round, we use both rounds after it: $\frac15\cdot20+\frac45\cdot2=5.6$. So the information is worth 3.6.

**Exercise 32.23.** A safe action pays 0.3 per round for ever. A lever is a trap with the prior probability $w$ (0 for ever), otherwise it pays 1 for ever. When does the Bayes agent pull? Thompson sampling draws a new belief in each block. With $w=0.8$, what is the probability that it has not pulled after 10 blocks?

*Solution.* It pulls if $1-w>0.3$, so for $w< 0.7$. Thompson sampling draws the good world with probability 0.2 in each block, and nothing changes before the first pull. So it is $0.8^{10}\approx0.107$.

**Exercise 32.24.** Three environments have shortest programs of 1, 2 and 3 bits. Policy A has the values 0.2, 0.9, 0.9, and policy B has 0.6, 0.4, 0.4. Compare their universal intelligence restricted to these environments. Then exchange the lengths 1 and 3.

*Solution.* A: $0.1+0.225+0.1125=0.4375$. B: $0.3+0.1+0.05=0.45$. After the exchange A has $0.025+0.225+0.45=0.7$ and B has $0.075+0.1+0.2=0.375$. The ranking changes with the reference machine.

**Exercise 32.25.** A node of a search tree has 100 visits. Action 1: 90 visits, mean 0.60. Action 2: 10 visits, mean 0.40. For which exploration constant $c$ does UCT choose action 2?

*Solution.* The bonuses are $c\sqrt{\ln100/90}=0.226c$ and $c\sqrt{\ln100/10}=0.679c$. Action 2 is chosen if $0.2< 0.452c$, so for $c>0.44$.

**Exercise 32.26.** Regret matching has the cumulative regrets 3, −2 and 1 for three actions. What does it play? The next payments are 1, 5 and 1. Update the regrets.

*Solution.* It plays with the probabilities 3/4, 0 and 1/4. The mean payment is 1. The changes are 0, 4 and 0, so the new regrets are 3, 2 and 1. Now action 2 is played with probability 1/3.

**Exercise 32.27.** Find the equilibrium of the zero-sum game with the rows $(3,0)$ and $(1,2)$.

*Solution.* Let the row player use the first row with probability $x$. The columns give $3x+(1-x)=1+2x$ and $2(1-x)$. They are equal for $x=\frac14$, and the value is $\frac32$. For the column player, let $y$ be the probability of the first column. The rows give $3y$ and $y+2(1-y)=2-y$. They are equal for $y=\frac12$, again with the value $\frac32$.

**Exercise 32.28.** The tiger problem with a better ear: listening is right with probability 0.95. Is one signal enough to open a door? What is the value of two steps, starting at 1/2?

*Solution.* Opening the door that seems safe is worth $0.95\cdot10-0.05\cdot100=4.5$, more than −1 for listening again. So one signal is enough. Two steps are worth $-1+4.5=3.5$.

**Exercise 32.29.** An agent needs 30 steps, each right with probability 0.97. Checks find 90 percent of the errors, and the step is then repeated. Calculate the success with and without checks. Which assumption is doubtful?

*Solution.* Without checks $0.97^{30}=0.401$. With checks a step succeeds with $0.97/(0.97+0.03\cdot0.1)=0.9969$, and the task with 0.912. It is doubtful that errors are independent of each other and that a check by the same model is independent of the error.

**Exercise 32.30.** The off-switch: the value of an action is +2 with probability 0.6 and −1 with probability 0.4. The human decides wrongly with probability $\epsilon$. For which $\epsilon$ does the robot prefer to ask instead of acting?

*Solution.* Acting is worth $1.2-0.4=0.8$. Asking is worth $1.2(1-\epsilon)-0.4\epsilon=1.2-1.6\epsilon$. Asking is better for $\epsilon< 0.25$.

**Exercise 32.31.** A network $\rho$ approximates the mixture of 1,000 equally likely tasks. Its total divergence from the mixture is 0.5 nats. What is its mean extra log-loss over the tasks? If the loss is zero in all tasks but one, how large is it there?

*Solution.* The weighted mean over the tasks is exactly 0.5 nats. If 999 tasks have no extra loss, the last one has $0.5\cdot1000=500$ nats. An average over tasks cannot exclude this.

**Exercise 32.32.** *(Hard.)* Two agents play matching pennies repeatedly. Each is a deterministic program that calculates a perfect prediction of the other's next move and gives the best reply. Show that this is impossible, and say how a reflective oracle avoids the contradiction.

*Solution.* Agent 1 wants equal pennies, agent 2 different ones. If agent 1 predicts perfectly and answers best, its move equals that of agent 2. If agent 2 does the same, its move differs from that of agent 1. Both cannot be true. So at least one of the two programs does not stop or is wrong. A reflective oracle does not answer "what will the other do?" with certainty. It only compares probabilities, and exactly on the border it answers at random. The only consistent solution is that both play heads with probability 1/2, the Nash equilibrium.

**Exercise 32.33.** *(Hard.)* Show that the Bayes-optimal value for a fixed horizon is a convex function of the prior weights $w$ over a finite class of environments. What does this say about a mixture of two priors?

*Solution.* For a fixed policy $\pi$ the value is $\sum_\nu w_\nu V_\nu^\pi$, which is linear in $w$. The Bayes-optimal value is the maximum over all policies, and a maximum of linear functions is convex. So for two priors $w$ and $w'$, the value at $\frac12(w+w')$ is at most the mean of the two values. To be told which of two beliefs is the better informed one never hurts on average. This is the POMDP theorem for an environment that is hidden and does not change.

### Check the hand calculations

This program checks the numbers in the text, in the questions and in the exercises.

```python
# The small hand calculations of this chapter.
from fractions import Fraction as Fr
from math import log, log2, pi, sqrt
import numpy as np

def near(x, y, tol=0.006):
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    return x.shape == y.shape and bool(np.all(abs(x - y) <= tol * abs(y) + 1e-9))

def bayes(weights, likelihoods, following):
    """Posterior weights and the mixture's probability of the next event."""
    post = np.array(weights, float) * np.array(likelihoods, float)
    post /= post.sum()
    return post, post @ np.array(following, float)

# Lamp, quick exercise, martingale property, drawing on two models.
post, nxt = bayes([1 / 2, 1 / 4, 1 / 4], [1 / 8, 9 / 64, 1], [1 / 2, 3 / 4, 0])
assert near(post, np.array([16, 9, 64]) / 89) and near(nxt, 0.166)
assert near(bayes([1, 1], [1 / 4, 9 / 16], [1 / 2, 3 / 4])[1], 35 / 52)
up = bayes([1, 1], [1 / 2, 3 / 4], [1 / 2, 3 / 4])[1]
down = bayes([1, 1], [1 / 2, 1 / 4], [1 / 2, 3 / 4])[1]
assert near([up, down, 5 / 8 * up + 3 / 8 * down], [0.65, 7 / 12, 5 / 8])
assert near([-log2(59 / 1024), -log2(27 / 256)], [4.117, 3.245])
# KT, regret, context tree of depth 1.
def kt(bits):
    n, p = [0.5, 0.5], 1.0
    for b in bits:
        p *= n[b] / sum(n)
        n[b] += 1
    return p
assert near([kt([1, 0, 1]), log2(4 / 27 * 16)], [1 / 16, 1.245])
whole, split = kt([1, 0, 1, 0]), kt([1, 1]) * kt([0, 0])
assert near([whole, split, (whole + split) / 2], [3 / 128, 18 / 128, 21 / 256])
assert near(split / (whole + split), 6 / 7) and near(kt([0, 0, 0, 1]), 0.039)
assert near(kt([0, 0, 0, 0]), 35 / 128)
assert near([log2(2.5), 0.5 * log2(pi)], [1.32, 0.83])
# Planning: two pulls, the test, off-switch, value of computation, two policies.
assert near([0.9 * 0.9 + 0.1 * 0.1, 0.5 + 0.5 * 0.82 + 0.5 * 0.5], [0.82, 1.16])
assert near([0.2 * 10 + 0.8, 0.2 * 20 + 0.8 * 2 - 2, 0.25 * 0.6], [2.8, 3.6, 0.15])
assert near([0.7 * 4 - 0.3 * 6, 1.8 / 4.6], [1, 0.391])
a, b = np.array([0.9, 0.2]), np.array([0.5, 0.5])
assert near([a @ [0.5, 0.25], b @ [0.5, 0.25]], [0.5, 0.375])
assert near([a @ [0.25, 0.5], b @ [0.25, 0.5]], [0.325, 0.375])
assert near([0.7 + 0.5 * sqrt(log(20) / 16), 0.5 + 0.5 * sqrt(log(20) / 4)],
            [0.916, 0.933])
assert near(0.75 * 0.5 + 0.25, 0.625) and 4 * 8 * 5 == 160
assert sum(2**i for i in range(1, 7)) == 126
# Active inference, agents, injection, votes.
h = -(0.9 * log(0.9) + 0.1 * log(0.1))
assert near([h, log(2) - h], [0.325, 0.368])
assert near([0.95**20, 0.99**20, 0.999**20, 0.95 / 0.96], [0.358, 0.82, 0.98, 0.9896])
assert near([(0.95 / 0.96)**20, 1 / 0.96, 1 - 0.99**100], [0.811, 1.04, 0.634])
assert near([(1 + 0.5**4) / 2, (2 - 0.5**4) / 2], [0.531, 0.969])
assert near([0.75**4, 1 - 0.25**4], [0.316, 0.996])
# Games and beliefs.
assert near([3 * 0.4 - 1, 1 - 2 * 0.4], [0.2, 0.2])
q = 0.85**2 / (0.85**2 + 0.15**2)
door = 110 * q - 100
assert near([q, door, -2 + 0.745 * door - 0.255], [0.970, 6.678, 2.72])
# Exercises.
assert near([4 * 2**40 * 1e6, 4 * 2**40], [4.4e18, 4.4e12])
assert 30 + 30**2 + 30**3 + 30**4 == 837930 and 31 + 31**2 == 992
assert near([22.25 / 27, sqrt(0.05), log2(1000 * 1001)], [0.824, 0.224, 19.9])
assert all((0.8 * m - 0.3 > 0.6 * m) == (m >= 2) for m in range(1, 9))
assert near(0.8**10, 0.107)
lengths = np.array([0.5, 0.25, 0.125])
A, B = np.array([0.2, 0.9, 0.9]), np.array([0.6, 0.4, 0.4])
assert near([A @ lengths, B @ lengths], [0.4375, 0.45])
assert near([A @ lengths[::-1], B @ lengths[::-1]], [0.7, 0.375])
bonus = [sqrt(log(100) / 90), sqrt(log(100) / 10)]
assert near([*bonus, 0.2 / (bonus[1] - bonus[0])], [0.226, 0.679, 0.442])
assert near([3 * 0.25 + 0.75, 2 * 0.75, 3 * 0.5, 2 - 0.5], [1.5] * 4)
assert near([0.95 * 10 - 0.05 * 100, 0.97**30], [4.5, 0.401])
step = 0.97 / (0.97 + 0.03 * 0.1)
assert near([step, step**30, 0.4 / 1.6], [0.9969, 0.912, 0.25])
assert Fr(1, 2) + Fr(1, 4) + Fr(1, 4) == 1 and Fr(5, 4) - Fr(1, 8) == Fr(9, 8)
print("all small calculations of this chapter: passed")
```

## Fundamentals and follow-up

### Actions under model uncertainty

**Fundamentals.** Two environment models predict success probabilities 0.9 and 0.3 for one action. They receive equal posterior weight. What probability does their mixture predict?

**Follow-up.** A safe action succeeds with probability 0.65 under either model. Under the mixture, choose an action for immediate binary reward. What additional quantity is needed to choose with future learning in mind?

### Worked solutions

**Fundamentals.** The weighted average is $(0.9+0.3)/2=0.6$. This averages over what we do not know about the world. The chance in each model is a separate thing: even if we knew that the first model is right, the action would fail in one of ten cases.

**Follow-up.** For the immediate reward the safe action is better, 0.65 against 0.6. For the future we need the value of the information. After the unknown action succeeds, the weight of the better model rises to $0.45/0.6=0.75$, and its next success has the probability $0.75\cdot0.9+0.25\cdot0.3=0.75$. After a failure we return to the safe action with 0.65. So with two decisions, trying first is worth $0.6+0.6\cdot0.75+0.4\cdot0.65=1.31$, and playing safe twice is worth 1.30. One more decision is enough to turn the choice around, here by very little.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Multiagent Learning (Fall 2026)](source:C03); [Stanford CS234 (Winter 2026)](source:C06). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

**Books.** Hutter, Quarel and Catt, *An Introduction to Universal Artificial Intelligence* (2024), is the most recent textbook of the first half of the chapter. Hutter, *Universal Artificial Intelligence* (2005), is the original monograph, and Li and Vitányi, *An Introduction to Kolmogorov Complexity and Its Applications* (4th ed., 2019), is the standard work on complexity. Grünwald, *The Minimum Description Length Principle* (2007), treats codes. Parr, Pezzulo and Friston, *Active Inference* (MIT Press, 2022), presents that theory from the inside. The MIT 6.441 information theory notes ([B17](source:B17)) cover the coding foundations, and *Reinforcement Learning: An Overview* ([B08](source:B08)) treats Bayesian RL and LLM agents.

*Revised in December 2026.* What was read for this edition, and how far. For every arXiv link below the abstract was read and compared with the sentences of this chapter. Of three papers by Leike and coauthors, marked with a star, the theorem statements were read as well. None of the experiments and none of the long proofs was repeated. Works of 2026 are preprints unless we say otherwise.

**Universal agents.** Hutter, ["A theory of universal artificial intelligence based on algorithmic complexity"](https://arxiv.org/abs/cs/0004001) (2000); Hutter, ["Optimality of universal Bayesian sequence prediction for general loss and alphabet"](https://arxiv.org/abs/cs/0311014) (2003); Hutter and Muchnik, ["Universal convergence of semimeasures on individual random sequences"](https://arxiv.org/abs/cs/0407057) (2004); Legg and Hutter, ["Universal intelligence"](https://arxiv.org/abs/0712.3329) (2007); Leike and Hutter, ["Bad universal priors and notions of optimality"](https://arxiv.org/abs/1510.04931)\* (2015); Leike and Hutter, ["On the computability of AIXI"](https://arxiv.org/abs/1510.05572)\* (2015); Leike and Hutter, ["On the computability of Solomonoff induction and knowledge-seeking"](https://arxiv.org/abs/1507.04124) (2015); Martin, Everitt and Hutter, ["Death and suicide in universal artificial intelligence"](https://arxiv.org/abs/1606.00652) (2016); Veness et al., ["A Monte Carlo AIXI approximation"](https://arxiv.org/abs/0909.0801) (2011); Catt et al., ["Self-predictive universal AI"](https://proceedings.neurips.cc/paper_files/paper/2023/hash/56a225639da77e8f7c0409f6d5ba996b-Abstract-Conference.html) (NeurIPS 2023, seen as summaries of the abstract and of the introduction). Leike's thesis, ["Nonparametric general reinforcement learning"](https://arxiv.org/abs/1611.08944) (2016), collects many of these results.

**Search, exploration, several agents.** Hutter, ["The fastest and shortest algorithm for all well-defined problems"](https://arxiv.org/abs/cs/0206022) (2002); Schmidhuber, ["Gödel machines"](https://arxiv.org/abs/cs/0309048) (2003); Filan, Leike and Hutter, ["Loss bounds and time complexity for speed priors"](https://arxiv.org/abs/1604.03343) (2016); Orseau et al., ["Single-agent policy tree search with guarantees"](https://arxiv.org/abs/1811.10928) (2018); Lattimore and Hutter, ["Asymptotically optimal agents"](https://arxiv.org/abs/1107.5537) (2011); Leike, Lattimore, Orseau and Hutter, ["Thompson sampling is asymptotically optimal in general environments"](https://arxiv.org/abs/1602.07905)\* (2016); Cohen, Catt and Hutter, ["A strongly asymptotically optimal agent in general environments"](https://arxiv.org/abs/1903.01021) (2019) and ["Curiosity killed or incapacitated the cat and the asymptotically optimal agent"](https://arxiv.org/abs/2006.03357) (2020); Fallenstein, Taylor and Christiano, ["Reflective oracles"](https://arxiv.org/abs/1508.04145) (2015); Leike, Taylor and Fallenstein, ["A formal solution to the grain of truth problem"](https://arxiv.org/abs/1609.05058) (2016); Wyeth, Hutter, Leike and Taylor, ["Limit-computable grains of truth"](https://arxiv.org/abs/2508.16245) (2025). Orseau, Lattimore and Hutter, "Universal knowledge-seeking agents for stochastic environments" (ALT 2013), and Lattimore and Hutter, "Bayesian reinforcement learning with exploration" (ALT 2014), were seen as search summaries of their abstracts.

**Embedded agents and alignment.** Demski and Garrabrant, ["Embedded agency"](https://arxiv.org/abs/1902.09469) (2019); Wyeth and Hutter, ["Formalizing embeddedness failures in universal artificial intelligence"](https://arxiv.org/abs/2505.17882) (2025) and ["Value under ignorance in universal artificial intelligence"](https://arxiv.org/abs/2512.17086) (2025); Meulemans et al., ["Embedded universal predictive intelligence"](https://arxiv.org/abs/2511.22226) (2025); Amodei et al., ["Concrete problems in AI safety"](https://arxiv.org/abs/1606.06565) (2016); Hadfield-Menell et al., ["Cooperative inverse reinforcement learning"](https://arxiv.org/abs/1606.03137) (2016) and ["The off-switch game"](https://arxiv.org/abs/1611.08219) (2017); Milli et al., ["Should robots be obedient?"](https://arxiv.org/abs/1705.09990) (2017); Garber et al., ["The partially observable off-switch game"](https://arxiv.org/abs/2411.17749) (2024); Langosco et al., ["Goal misgeneralization in deep reinforcement learning"](https://arxiv.org/abs/2105.14111) (2021; the example with the coin is from the paper itself and was not checked again); Shah et al., ["Goal misgeneralization"](https://arxiv.org/abs/2210.01790) (2022); Hubinger et al., ["Risks from learned optimization"](https://arxiv.org/abs/1906.01820) (2019); Turner et al., ["Optimal policies tend to seek power"](https://arxiv.org/abs/1912.01683) (2021); Cohen and Hutter, ["Pessimism about unknown unknowns inspires conservatism"](https://arxiv.org/abs/2006.08753) (2020); Cohen, Vellambi and Hutter, ["Intelligence and unambitiousness using algorithmic information theory"](https://arxiv.org/abs/2105.06268) (2021); Ebtekar and Cohen, ["Golden handcuffs make safer AI agents"](https://arxiv.org/abs/2604.13609) (2026).

**Compression and learned priors.** Voita and Titov, ["Information-theoretic probing with minimum description length"](https://arxiv.org/abs/2003.12298) (2020); Delétang et al., ["Language modeling is compression"](https://arxiv.org/abs/2309.10668) (2024; the results on model size and tokens are taken over from the earlier edition); Grau-Moya et al., ["Learning universal predictors"](https://arxiv.org/abs/2401.14953) (2024; the same holds for the details on lengths and architectures); Ortega et al., ["Meta-learning of sequential strategies"](https://arxiv.org/abs/1905.03030) (2019); Mikulik et al., ["Meta-trained agents implement Bayes-optimal agents"](https://arxiv.org/abs/2010.11223) (2020); Guez, Silver and Dayan, ["Efficient Bayes-adaptive reinforcement learning using sample-based search"](https://arxiv.org/abs/1205.3109) (2012); Zintgraf et al., ["VariBAD"](https://arxiv.org/abs/1910.08348) (2020); Duan et al., ["RL²"](https://arxiv.org/abs/1611.02779) (2016); Wang et al., ["Learning to reinforcement learn"](https://arxiv.org/abs/1611.05763) (2016); Goldblum et al., ["The no free lunch theorem, Kolmogorov complexity, and the role of inductive biases in machine learning"](https://arxiv.org/abs/2304.05366) (2023); Falck, Wang and Holmes, ["Is in-context learning in large language models Bayesian?"](https://arxiv.org/abs/2406.00793) (2024); Zhou, Tian and Diggavi, ["An information-theoretic approach to understanding Transformers’ in-context learning of variable-order Markov chains"](https://arxiv.org/abs/2410.05493) (2024); Bloem, ["Universal pre-training by iterated random computation"](https://arxiv.org/abs/2506.20057) (2025).

**Recent theory.** Kim and Lee, ["A model-free universal AI"](https://arxiv.org/abs/2602.23242); Li and Teng, ["Approximate Solomonoff induction"](https://arxiv.org/abs/2610.29289); Suwandi, ["Approximate universal prediction under interaction"](https://arxiv.org/abs/2610.33842); Ebtekar, Hutter and Sutherland, ["Understanding generalization requires universal induction"](https://arxiv.org/abs/2609.34458); Ozelim, Uthamacumaran and Zenil, ["What can language models inherit from Solomonoff induction?"](https://arxiv.org/abs/2610.14007); Lattimore, Hutter and Gavane, ["Universal prediction of selected bits"](https://arxiv.org/abs/1107.5531) (2011); Bauwens and Kuznetsov, ["Solomonoff induction of selected bits and online classification"](https://arxiv.org/abs/2610.18632); Kusum, ["Solomonoff induction with reflective oracles"](https://arxiv.org/abs/2611.14454); Hou, ["Prompt length and computability in Solomonoff prediction over a finite horizon"](https://arxiv.org/abs/2612.26171); Cowsik et al., ["Self-play pretraining with zero data"](https://arxiv.org/abs/2609.30063); Orseau, Hutter and Lelis, ["Exponential speedups by rerooting Levin tree search"](https://arxiv.org/abs/2412.05196) (2024) and ["Search-and-learn faster by rerooting Levin tree search"](https://arxiv.org/abs/2612.27053) (2026); Meulemans et al., ["A game theory for foundation models"](https://arxiv.org/abs/2608.03958); Aryal et al., ["Infra-Bayesian reinforcement learning agents"](https://arxiv.org/abs/2605.23146).

**Active inference and curiosity.** Millidge, Tschantz and Buckley, ["Whence the expected free energy?"](https://arxiv.org/abs/2004.08128) (2021); Milosevic, Hinrichs and Scherf, ["Active inference as a convex Markov decision process"](https://arxiv.org/abs/2607.20152) (2026); Kandemir and Çelikok, ["What information buys in active inference"](https://arxiv.org/abs/2610.19046) (2026); Burda et al., ["Large-scale study of curiosity-driven learning"](https://arxiv.org/abs/1808.04355) (2019).

**Generality.** Chollet, ["On the measure of intelligence"](https://arxiv.org/abs/1911.01547) (2019); Ellis et al., ["DreamCoder"](https://arxiv.org/abs/2006.08381) (2021); Akyürek et al., ["The surprising effectiveness of test-time training for few-shot learning"](https://arxiv.org/abs/2411.07279) (2024); Chollet et al., ["ARC-AGI-2"](https://arxiv.org/abs/2505.11831) (2025) and ["ARC Prize 2025: technical report"](https://arxiv.org/abs/2601.10904) (2026); ARC Prize Foundation, ["ARC-AGI-3"](https://arxiv.org/abs/2603.24621) (2026). The scores of December 2026 come from a summary of the [results page of the ARC Prize](https://arcprize.org/results), read on 26 December 2026. The numbers for o3 are from the organizers' report of December 2024 and were taken over from the earlier edition.

**Agents.** Yao et al., ["ReAct"](https://arxiv.org/abs/2210.03629) (2022), ["Tree of thoughts"](https://arxiv.org/abs/2305.10601) (2023) and ["τ-bench"](https://arxiv.org/abs/2406.12045) (2024); Wang et al., ["Self-consistency improves chain of thought reasoning"](https://arxiv.org/abs/2203.11171) (2022); Alon, Alon and Wolf, ["First-to-repeat sampling"](https://arxiv.org/abs/2612.08857) (2026); Liu, ["One model, many minds"](https://arxiv.org/abs/2612.35785) (2026); Greshake et al., ["Not what you’ve signed up for"](https://arxiv.org/abs/2302.12173) (2023); Debenedetti et al., ["AgentDojo"](https://arxiv.org/abs/2406.13352) (2024) and ["Defeating prompt injections by design"](https://arxiv.org/abs/2503.18813) (CaMeL, 2025); Beurer-Kellner et al., ["Design patterns for securing LLM agents against prompt injections"](https://arxiv.org/abs/2506.08837) (2025); Nasr et al., ["The attacker moves second"](https://arxiv.org/abs/2510.09023) (2025); Kwa et al., ["Measuring AI ability to complete long software tasks"](https://arxiv.org/abs/2503.14499) (2025); Nguyen and Fithian, ["On the estimation and validity of AI time horizons"](https://arxiv.org/abs/2610.12466) (2026); Zhao, ["Within-task hazards of AI agents"](https://arxiv.org/abs/2611.32415) (2026).

**Games.** Heinrich and Silver, ["Deep reinforcement learning from self-play in imperfect-information games"](https://arxiv.org/abs/1603.01121) (2016); Lanctot et al., ["A unified game-theoretic approach to multiagent reinforcement learning"](https://arxiv.org/abs/1711.00832) (PSRO, 2017); Tammelin, ["Solving large imperfect information games using CFR+"](https://arxiv.org/abs/1407.5042) (2014); Moravčík et al., ["DeepStack"](https://arxiv.org/abs/1701.01724) (2017); Brown et al., ["Deep counterfactual regret minimization"](https://arxiv.org/abs/1811.00164) (2019) and ["Combining deep reinforcement learning and search for imperfect-information games"](https://arxiv.org/abs/2007.13544) (ReBeL, 2020); Schmid et al., ["Student of games"](https://arxiv.org/abs/2112.03178) (2021); Schrittwieser et al., ["MuZero"](https://arxiv.org/abs/1911.08265) (2020); Li and Huang, ["Why alternation speeds up counterfactual regret minimization?"](https://arxiv.org/abs/2610.21970) (2026).

**Not opened again for this edition,** and cited from the earlier one or from textbooks: Solomonoff, "A formal theory of inductive inference" (1964); Levin, "Universal sequential search problems" (1973); Gács (1983) on monotone complexity; Blackwell and Dubins, "Merging of opinions with increasing information" (1962); Rissanen (1978); Dawid (1984); Willems, Shtarkov and Tjalkens (1995); Schmidhuber, "The speed prior" (2002); Orseau (2011); Yudkowsky and Herreshoff, "Tiling agents for self-modifying AI, and the Löbian obstacle" (2013); Robinson (1951); Hart and Mas-Colell (2000); Zinkevich et al., "Regret minimization in games with incomplete information" (2007); Kocsis and Szepesvári (2006); the equilibria of Kuhn poker (Kuhn, 1950); the papers on Libratus, Pluribus and AlphaStar; Smallwood and Sondik (1973); Papadimitriou and Tsitsiklis (1987); Madani, Hanks and Condon (2003).

**Programs.** All programs ran on a CPU. The comparison of predictors takes about three minutes with four threads, the others together one to two minutes. The experiments use tiny problems. They show mechanisms and do not rank methods for large tasks.

**Reported questions.** They come from PracHub: the [auction](https://prachub.com/interview-experiences/point72-quantitative-researcher-intern-interview-experience-auction-theory-and-a-32-ball-tournament-puzzle) (Point72), the [numbered deck](https://prachub.com/interview-questions/choose-a-numbered-deck-against-an-optimal-repeated-guesser) (no company named) and the [red and black cards](https://prachub.com/interview-questions/red-and-black-card-game-with-optional-stopping-how-much-would-you-pay-to-play) (Soros). We saw them only as search summaries, since the pages could not be opened. The wording, the missing details and the answers are ours. Whether and where these questions were really asked was not verified. We found no public report of an interview question on Solomonoff induction or AIXI.
