# Probability, logic, and estimation problems

A host opens a door and shows a goat. A coin is tossed until two heads appear in a row. A city wants an estimate of how many piano tuners it needs. Each question starts with a different story, but the first step is the same. Decide how the observations were produced and what you are trying to calculate.

For the host, you need to know whether opening a door was mandatory and how the host chose it. For the coin, one head at the end of the sequence matters because it can be the first half of the pattern. For the city, start with the number of pianos, how often they need tuning, and how many tunings a person can do in a year. This chapter works through those decisions in the calculations. The same habits help when a model evaluation samples users unevenly or an experiment ends as soon as the result looks favorable.

## A method for unfamiliar problems

**Six steps.** When a probability problem arrives in prose, translate it before computing. *First, define the experiment*: what is random and how is it sampled? If a family is "randomly selected", is every family equally likely, or every child? If a host opens a door, does the host choose uniformly among legal doors? These rules are part of the mathematical problem. *Second, name the events and random variables*, for example $A=\lbrace\text{the chosen coin is biased}\rbrace$ and $B=\lbrace\text{the toss shows heads}\rbrace$, so that an informal phrase cannot silently change meaning. *Third, condition only on what was observed*, and include the protocol that produced the observation. *Fourth, choose a representation*: a tree for sequential experiments, a table for a small finite sample space, indicator variables for expected counts, a recursion for waiting times, a state graph for games and stopping problems. *Fifth, compute and check*: probabilities lie in $[0,1]$ and sum to one, limiting cases behave sensibly, and orders of magnitude are plausible. If a disease has prevalence $10^{-4}$, a test with a 1% false-positive rate cannot make a single positive result imply 99% probability of disease. *Sixth, identify the assumption that controls the answer*, and say how the answer changes if it fails. This last step is what distinguishes research reasoning from puzzle recall.

**Sample spaces are models.** A sample space $\Omega$ lists elementary outcomes, but the probability measure on it matters as much. For two fair dice, the natural outcomes are the 36 ordered pairs, each with probability $1/36$; the eleven sums are not equally likely. "Choose a random chord of a circle" is incomplete until the mechanism is given, and different natural mechanisms give different answers (Problem 61.19). Before saying "all cases are equally likely", say what the cases are and why the generating process makes them equiprobable.

**Conditioning filters information.** For $P(B)>0$, $P(A\mid B)=P(A\cap B)/P(B)$: observing $B$ deletes the outcomes outside $B$ and renormalizes. Conditioning can create dependence. Two independent fair bits $X$ and $Y$ become perfectly dependent given $X+Y=1$. This is the elementary form of collider bias (Chapter 4). The law of total probability, $P(A)=\sum_iP(A\mid B_i)P(B_i)$ over a partition, reverses the operation and is the natural first step whenever an unobserved branch (which urn, which coin, which subpopulation) exists.

**Updating odds with evidence.** Let $H_1$ and $H_0$ be two hypotheses, and let $E$ be the observation. The odds in favor of $H_1$ over $H_0$ are the ratio of their probabilities. Bayes' rule gives $P(H_i\mid E)=P(E\mid H_i)P(H_i)/P(E)$ for each hypothesis. Divide the formula for $H_1$ by the formula for $H_0$. The common $P(E)$ cancels, leaving

```math
\frac{P(H_1\mid E)}{P(H_0\mid E)}
=\frac{P(H_1)}{P(H_0)}\times\frac{P(E\mid H_1)}{P(E\mid H_0)}.
```

This ratio form assumes the probabilities in the denominators are positive. The first factor is the odds before observing $E$. The second is the likelihood ratio, which says how many times more probable the observation is under $H_1$ than under $H_0$. For observations $E_1$ and $E_2$, multiply their individual likelihood ratios only when the observations are independent under each hypothesis. In other cases use the probability of observing both under each hypothesis. The double-alarm exercise works through a case where this distinction changes the answer.

**Symmetry needs exchangeability.** In a uniformly random permutation, every object is equally likely to occupy every position, which makes many probabilities immediate. But symmetry is often claimed where the observation protocol breaks it. A random time is more likely to fall in a long interval than a short one, even though all intervals come from the same distribution (Problem 61.17).

**Indicators and linearity of expectation.** For an event $A$, the indicator $I_A$ has $\mathbb E[I_A]=P(A)$. If $X$ counts how many objects have a property, $X=\sum_iI_i$ and $\mathbb E[X]=\sum_iP(I_i=1)$, with no independence required. This is the most productive tool in the chapter.

**Complements and inclusion–exclusion.** "At least one" is usually easiest through its complement, $1-P(\text{none})$, which for independent events is $1-\prod_i(1-p_i)$. For overlapping events, $P(A\cup B)=P(A)+P(B)-P(A\cap B)$, and the union bound $P(\bigcup_iA_i)\le\sum_iP(A_i)$ is often enough.

**Recursion over a sufficient state.** Waiting-time problems become linear equations once the state contains exactly the information relevant to the future. With $E_s$ the expected remaining time from state $s$, $E_s=1+\sum_{s'}P(s'\mid s)E_{s'}$, the Bellman equation of a Markov reward process (Chapter 27). To wait for a coin pattern, the state is the longest suffix of the tosses so far that is also a prefix of the pattern.

**Stopping times.** A stopping time $\tau$ is a random time decided by the observations up to that time. Replacing a fixed horizon by a data-dependent $\tau$ can change expectations. The optional stopping theorem says that a martingale's expectation is preserved at $\tau$ under conditions such as bounded $\tau$, or $\mathbb E[\tau]< \infty$ with bounded increments. A symmetric random walk started at 0 and stopped when it first reaches $+1$ ends at $+1$ with probability one, although every fixed-time expectation is 0; the conditions fail because $\mathbb E[\tau]=\infty$. State why the conditions hold, or solve a finite recursion directly; the theorem, its proof and its failure modes are in the next section.

**Invariants and backward induction.** In games and puzzles, an invariant is a quantity no legal move changes, and a monovariant one that changes in one direction only. Finite games of perfect information are solved backward: a position is winning if some move leads to a losing position, and losing if every move leads to a winning one. With numerical payoffs this becomes minimax, $V(s)=\max_a\min_bV(T(s,a,b))$.

**Controlled approximation.** For small $x$, $\log(1-x)\approx-x$ and $(1-x)^n\approx e^{-nx}$. Such approximations expose the scale of an answer, as the $\sqrt{365}$ of the birthday problem shows.

**Simulation checks a model; it does not replace one.** A simulation answers the model that was coded. If the Monty Hall host is coded wrongly, a million trials make the wrong answer precise. Derive, predict qualitatively, simulate independently, and investigate disagreements. Under interview pressure, narrate in the same order: experiment, events, the key symmetry or recursion, computation, check, and the assumption that could change the result. "The answer depends on how the host chooses; I assume the host always opens a goat door, uniformly when there is a choice" is correct modelling, not hesitation.

## Theory behind the trick questions

Most trick questions in probability exploit one of five gaps between the words of a problem and its mathematics: the words state a fact but not the process that revealed it; a sampling process favours large units; a stopping rule or a symmetry is assumed to be harmless when it is not; or the question asks for a "probability" without saying which bet or score the number must serve. This section gives the theory behind each gap, with proofs where they are short. Chapter 3 introduces martingales, stopping times and the inspection paradox; the results here sharpen those statements and give their conditions. The trick-question bank at the end of the chapter applies them.

### Conditioning on an observation protocol

**The model.** Let $\omega$ be the hidden state, drawn from a prior $P$ on a finite or countable set $\Omega$ (which card was drawn, where the prize is, the sexes of two children). What reaches the solver is an observation $O$, produced by a *protocol*: a conditional distribution $K(o\mid\omega)=P(O=o\mid\omega)$ that says, for each hidden state, how likely each report is. A protocol can be deterministic ("the up face is shown"), randomized ("the host opens a goat door at random when two are available") or strategic ("the parent mentions a child of the sex they prefer"). The joint law of $(\omega,O)$ is $P(\omega)K(o\mid\omega)$, and the only correct posterior is

```math
P(\omega\mid O=o)=\frac{P(\omega)K(o\mid\omega)}{\sum_{\omega'}P(\omega')K(o\mid\omega')}.
```

**Equally likely atoms.** Counting arguments are this formula in disguise. They are valid when the solver enumerates the atoms of the *joint* experiment, the pairs of a hidden state and the protocol's internal randomness, and when those atoms are equally likely by construction. In the three-card problem (Problem 61.11), the atoms are the six (card, face up) pairs; each has probability $\frac13\times\frac12=\frac16$ because a card is chosen uniformly and then a face uniformly. The cards themselves are not the right atoms once a face is seen, because the observation "red is up" has probability 1 under the red–red card and $\frac12$ under the mixed card. Every counting solution in this chapter states which atoms it counts and why they are equiprobable.

**Naive conditioning.** The tempting alternative is to treat the observation as the bare statement $\omega\in A$, where $A_o=\lbrace\omega:K(o\mid\omega)>0\rbrace$ is the set of states consistent with what was said, and to compute $P(\omega\mid\omega\in A_o)=P(\omega)/P(A_o)$ on $A_o$. The two answers agree only under a condition on the protocol.

**Proposition (coarsening at random).** Fix an observation $o$ with $P(O=o)>0$. Naive conditioning on $A_o$ gives the protocol posterior for every prior $P$ if and only if $K(o\mid\omega)$ is constant over $\omega\in A_o$.

*Proof.* On $A_o$ the protocol posterior is proportional to $P(\omega)K(o\mid\omega)$ and the naive posterior to $P(\omega)$. If $K(o\mid\cdot)=c$ on $A_o$, the two are proportional, both sum to one, and hence they are equal. Conversely, if they are equal for every prior, take the uniform prior on any two states $\omega_1,\omega_2\in A_o$: the protocol posterior is $K(o\mid\omega_i)/(K(o\mid\omega_1)+K(o\mid\omega_2))$ and the naive one is $\frac12$, so $K(o\mid\omega_1)=K(o\mid\omega_2)$. $\square$

The condition is called *coarsening at random* (CAR): the coarse report $\omega\in A$ must be equally likely to be made whichever state in $A$ holds. Heitjan and Rubin (1991) introduced it for incomplete data, where it is the condition under which the mechanism that hides part of each record can be ignored. Grünwald and Halpern (2003, "Updating probabilities", *Journal of Artificial Intelligence Research* 19) analysed it as a condition for naive updating to be correct, with puzzles of the Monty Hall kind as examples, and found that once the possible reports overlap, CAR holds only in restricted situations. With a known protocol, the safe procedure is always the explicit formula above.

**Consequences for interview questions.** "At least one child is a boy" is a CAR report when a random two-child family is asked whether it has a boy and answers truthfully: the answer "yes" has probability 1 in each of $BB$, $BG$ and $GB$, so naive conditioning (answer $\frac13$) is right. "The child who opened the door is a boy" is not CAR for the event "at least one boy": its probability is 1 under $BB$ and $\frac12$ under $BG$ and $GB$, and the posterior of $BB$ becomes $\frac12$. "I see a red face" in the three-card problem fails CAR on the event "the card has a red face" for the same reason. A host who knows where the prize is and must avoid it fails CAR on "the prize is not behind door 3", because the report "door 3" is twice as likely when the prize is behind door 2 as when it is behind your door 1. Each of these is a case of the Proposition, not a separate paradox. The practical rule is to write the protocol, $K(o\mid\omega)$, for every hidden state before computing anything; where the problem statement does not determine it, the honest answer gives the posterior as a function of the unknown protocol parameter (Problems 61.89, 61.92 and 61.93 do this).

```python
# Laboratory: conditioning on a protocol versus conditioning on the truth of a statement.
from fractions import Fraction as Fr
import numpy as np, itertools

def protocol_posterior(prior, kernel, obs):
    """prior: {state: P(state)}; kernel(state) -> {observation: P(obs | state)}."""
    w = {s: p * kernel(s).get(obs, 0) for s, p in prior.items()}
    z = sum(w.values())
    return {s: v / z for s, v in w.items() if v}

def naive_posterior(prior, event):
    z = sum(p for s, p in prior.items() if event(s))
    return {s: p / z for s, p in prior.items() if event(s)}

# Three cards; the state is (card, which face is up), all six equally likely.
pt_prior = {(c, f): Fr(1, 6) for c in ("RR", "RW", "WW") for f in (0, 1)}
see_up = lambda s: {s[0][s[1]]: Fr(1)}                                  # you see the up face
told_has_red = lambda s: {("red" if "R" in s[0] else "no red"): Fr(1)}  # someone reports whether a red face exists
for name, kern, obs in [("see a red face", see_up, "R"), ("told 'has a red face'", told_has_red, "red")]:
    post = protocol_posterior(pt_prior, kern, obs)
    print(f"{name:24s} P(RR) = {sum(v for s, v in post.items() if s[0] == 'RR')}")
naive = naive_posterior(pt_prior, lambda s: "R" in s[0])
print(f"{'naive: card has red':24s} P(RR) = {sum(v for s, v in naive.items() if s[0] == 'RR')}")

# The CAR proposition: naive conditioning on A equals the protocol posterior iff P(obs | s) is constant on A.
pt_rng = np.random.default_rng(6101)
agree_const, agree_nonconst = [], []
for trial in range(2000):
    prior = pt_rng.dirichlet(np.ones(5))
    A = pt_rng.random(5) < 0.6
    if A.sum() < 2: continue
    const = trial % 2 == 0
    lik = np.where(A, pt_rng.uniform(0.1, 1.0) if const else pt_rng.uniform(0.1, 1.0, 5), 0.0)
    post = prior * lik / (prior * lik).sum()
    naive_p = prior * A / (prior * A).sum()
    (agree_const if const else agree_nonconst).append(np.allclose(post, naive_p))
print(f"naive = protocol posterior: constant likelihood on A {np.mean(agree_const):.3f}, non-constant {np.mean(agree_nonconst):.3f}")
```

The laboratory reproduces $P(RR)=\frac23$ after seeing a red face and $\frac12$ after being told that the card has a red face, the latter equal to naive conditioning. Over random five-state problems, naive conditioning matched the protocol posterior in every trial with a constant likelihood on $A$ and in none with a non-constant one, as the Proposition requires.

### What a stopping rule changes, and what it does not

**The likelihood principle in this setting.** For a parameter $\theta$ and observed data $x$, a Bayesian posterior depends on the data only through the likelihood function $\theta\mapsto P(x\mid\theta)$, up to a constant factor. Two experiments whose likelihoods for the observed data are proportional therefore give the same posterior. The likelihood principle (Birnbaum 1962) elevates this to a rule for all inference; frequentist tail probabilities violate it because they depend on outcomes that could have occurred but did not.

**Proposition (ignorable stopping and reporting).** Suppose the data are revealed sequentially, and the decision to stop, or to report one item rather than another, depends only on what has already been revealed, together with randomization independent of $\theta$. Then the likelihood of the observed record is the fixed-design likelihood times a factor that does not depend on $\theta$, and the posterior is unchanged by the rule.

*Proof.* Write the record as $x_1,\dots,x_\tau$ with $\tau$ the stopping time. Its probability is the product of the data terms $P(x_t\mid x_{< t},\theta)$ for $t\le\tau$ and of the probabilities of the decisions to continue after each $t< \tau$ and to stop at $\tau$. The stopping factors depend on the observed $x$ and on independent randomization only, so they are constants in $\theta$. $\square$

The contrast with the previous section is the point. A host's choice depends on the *hidden* prize location, a parent's report may depend on the *unobserved* sex of the other child, and a filter on a benchmark may depend on unobserved correctness; those protocols change the likelihood and cannot be ignored. A stopping rule that looks only at revealed data can be ignored by a Bayesian, but it still changes frequentist error rates (Problem 61.63) and the bias of fixed-sample estimators (Chapter 63, Q13, and the streak bias of Problem 61.132).

**A worked contrast (Lindley and Phillips 1976).** Twelve tosses give nine heads and three tails. If $n=12$ was fixed, the likelihood is $\binom{12}9p^9(1-p)^3$; if tossing continued until the third tail, it is $\binom{11}9p^9(1-p)^3$, because the last toss must be a tail. The two are proportional, so any prior gives the same posterior; with a uniform prior it is $\mathrm{Beta}(10,4)$ in both cases. The one-sided p-values for $p>\frac12$ differ: $P(X\ge9)$ for a binomial is 0.073, while the probability of at least nine heads before the third tail is 0.033. One experimenter rejects at the 5% level and the other does not, with identical data.

```python
# Laboratory: a data-dependent stopping rule leaves the likelihood unchanged up to a constant.
from scipy import stats
import numpy as np
from math import comb
ls_p = np.linspace(0.01, 0.99, 99)
lik_binom = np.array([comb(12, 9) * p ** 9 * (1 - p) ** 3 for p in ls_p])
lik_negbin = np.array([comb(11, 9) * p ** 9 * (1 - p) ** 3 for p in ls_p])   # last toss is the third tail
ratio = lik_binom / lik_negbin
print(f"likelihood ratio binomial/negative binomial: min {ratio.min():.4f}, max {ratio.max():.4f} (constant = {comb(12, 9) / comb(11, 9):.4f})")
post_b = lik_binom / lik_binom.sum(); post_n = lik_negbin / lik_negbin.sum()
print(f"posterior means under a uniform prior: {np.sum(ls_p * post_b):.4f} and {np.sum(ls_p * post_n):.4f}")
p_binom = stats.binom.sf(8, 12, 0.5)                    # P(X >= 9 | n = 12)
p_negbin = stats.nbinom.sf(8, 3, 0.5)                  # heads before the third tail >= 9
print(f"one-sided p-values for 'p > 1/2': binomial {p_binom:.4f}, negative binomial {p_negbin:.4f}")
# Simulated check of the negative-binomial tail under the stopping rule.
ls_rng = np.random.default_rng(6102)
tosses = ls_rng.random((200_000, 60)) < 0.5                  # True = head
tails_cum = np.cumsum(~tosses, axis=1); assert (tails_cum[:, -1] >= 3).all()
heads = np.argmax(tails_cum >= 3, axis=1) + 1 - 3            # tosses up to the third tail, minus the tails
print(f"simulated P(at least 9 heads before the third tail | p = 1/2) = {np.mean(heads >= 9):.4f}")
```

The likelihood ratio is the constant 4 over the whole grid, the posterior means agree (0.7143, the mean $10/14$ of the $\mathrm{Beta}(10,4)$ posterior), and the p-values are 0.0730 and 0.0327; simulation of the stopping rule gives 0.0320 for the second.

### Size-biased sampling and the renewal picture

**Definition.** Let $X\ge0$ have finite positive mean. The *size-biased* version $X^\ast$ of $X$ has distribution $P(X^\ast\in dx)=x\thinspace P(X\in dx)/\mathbb E[X]$; for a discrete variable, $P(X^\ast=n)=nP(X=n)/\mathbb E[X]$. It describes what is seen when a unit is selected with probability proportional to its size: a class chosen by picking a random student, a family chosen by picking a random child, a document chosen by picking a random token, a node chosen as the endpoint of a random edge, an interval chosen by picking a random time.

**Properties.** For any function $g$, $\mathbb E[g(X^\ast)]=\mathbb E[Xg(X)]/\mathbb E[X]$. In particular

```math
\mathbb E[X^\ast]=\frac{\mathbb E[X^2]}{\mathbb E[X]}=\mathbb E[X]+\frac{\mathrm{Var}(X)}{\mathbb E[X]},
```

which exceeds $\mathbb E[X]$ unless $X$ is constant. More strongly, $X^\ast$ is stochastically larger than $X$: $P(X^\ast>t)=\mathbb E[X\mathbb 1[X>t]]/\mathbb E[X]\ge P(X>t)$, because $X$ and $\mathbb 1[X>t]$ are both nondecreasing functions of $X$ and therefore nonnegatively correlated. Size bias is not a small-sample effect and does not disappear with more data; it is a property of the selection rule.

**The renewal picture.** Let buses, failures or requests arrive with independent gaps $T_1,T_2,\dots$ of common law $T$ with $\mathbb E[T]< \infty$ and $\mathbb E[T^2]< \infty$, and inspect the process at a uniform time far from the origin. Over a long horizon of $n$ gaps, the total time covered by gaps whose length lies in a set $B$ is $\sum_{i\le n}T_i\mathbb 1[T_i\in B]$, and by the law of large numbers its fraction of the total time tends to $\mathbb E[T\mathbb 1[T\in B]]/\mathbb E[T]$. So the gap containing the inspection time is distributed as $T^\ast$. Given that gap's length $\ell$, the inspection time is uniform inside it, so the residual waiting time is $R=UT^\ast$ with $U$ uniform on $[0,1]$ and independent, which gives

```math
\mathbb E[R]=\frac{\mathbb E[T^2]}{2\mathbb E[T]},\qquad P(R>r)=\mathbb E\Big[\frac{(T^\ast-r)_+}{T^\ast}\Big]=\frac{\mathbb E[(T-r)_+]}{\mathbb E[T]},
```

so $R$ has density $P(T>r)/\mathbb E[T]$, the *equilibrium* distribution of renewal theory. The age, the time since the last arrival, has the same law by time reversal. For exponential gaps (a Poisson process) the formula gives $R\sim T$: the expected wait equals the mean gap, not half of it, and the gap you land in has mean $2\mathbb E[T]$, consistent with memorylessness. For constant gaps the wait is half the gap, which is the minimum possible: among gap laws with the same mean, variability can only lengthen the wait. Feller (1971, volume 2, chapter XI) is the standard reference.

**Spacings of uniform points.** If $n$ independent uniform points cut $[0,1]$, the $n+1$ spacings $(L_1,\dots,L_{n+1})$ are exchangeable with the uniform (flat Dirichlet) distribution on the simplex, so $\mathbb E[L_i]=1/(n+1)$ and $\mathbb E[L_i^2]=2/((n+1)(n+2))$. The spacing that contains an independent uniform point $V$ is size-biased: its mean is $\sum_i\mathbb E[L_i\cdot L_i]=(n+1)\mathbb E[L_1^2]=2/(n+2)$, almost twice the mean spacing. The *longest* spacing follows from the representation of the spacings as $E_i/\sum_jE_j$ with $E_1,\dots,E_m$ independent standard exponentials and $m=n+1$. The normalized vector is independent of the sum $S=\sum_jE_j$ (a property of the gamma family), so $\mathbb E[\max_iE_i]=\mathbb E[S]\thinspace\mathbb E[\max_iL_i]=m\thinspace\mathbb E[\max_iL_i]$. The maximum of $m$ independent exponentials is a sum of independent exponential waiting times with rates $m,m-1,\dots,1$ (after each minimum, the remaining ones restart by memorylessness), so $\mathbb E[\max_iE_i]=H_m=\sum_{k=1}^m1/k$ and $\mathbb E[\max_iL_i]=H_m/m$. On a circle of circumference 1, $n$ points make $n$ arcs with the same Dirichlet law, so the longest arc has mean $H_n/n$ and the arc containing a fixed point has mean $2/(n+1)$.

```python
# Laboratory: length-biased gaps and residual waiting times in a renewal process.
import numpy as np
sb_rng = np.random.default_rng(6103)
for name, draw, m1, m2 in [
        ("exponential mean 10", lambda n: sb_rng.exponential(10.0, n), 10.0, 200.0),
        ("gamma shape 4, mean 10", lambda n: sb_rng.gamma(4.0, 2.5, n), 10.0, 125.0),
        ("constant 10", lambda n: np.full(n, 10.0), 10.0, 100.0),
        ("uniform(0, 20)", lambda n: sb_rng.uniform(0, 20, n), 10.0, 400 / 3)]:
    gaps = draw(400_000); ends = np.cumsum(gaps)
    t = sb_rng.uniform(ends[1000], ends[-1000], 200_000)       # inspect far from the origin
    k = np.searchsorted(ends, t)
    covering = gaps[k]; residual = ends[k] - t
    print(f"{name:24s} mean gap {gaps.mean():6.3f} | covering gap {covering.mean():6.3f} (E[T^2]/E[T] = {m2 / m1:6.3f})"
          f" | wait {residual.mean():6.3f} (E[T^2]/(2E[T]) = {m2 / (2 * m1):6.3f})")
```

All four gap laws have mean 10. The measured covering gaps were 20.06, 12.49, 10.00 and 13.32, and the measured waits 10.01, 6.25, 5.00 and 6.66, each within simulation error of $\mathbb E[T^2]/\mathbb E[T]$ and $\mathbb E[T^2]/(2\mathbb E[T])$.

### Martingales and optional stopping

**Statement.** Let $M_0,M_1,\dots$ be a martingale with respect to the information $\mathcal F_t$ revealed up to time $t$ (Chapter 3), and let $\tau$ be a stopping time: whether $\tau=t$ can be decided from $\mathcal F_t$. Then $\mathbb E[M_\tau]=\mathbb E[M_0]$ under each of the following conditions: (i) $\tau\le n$ for a constant $n$; (ii) $\mathbb E[\tau]< \infty$ and the increments are bounded, $\vert M_{t+1}-M_t\vert\le c$; (iii) $\tau< \infty$ with probability one and the stopped process is bounded, $\vert M_{t\wedge\tau}\vert\le c$ for all $t$. (Uniform integrability of the stopped process is the general condition; see Williams, *Probability with Martingales*, 1991, chapter 10.)

*Proof.* The stopped value telescopes:

```math
M_{\tau\wedge n}=M_0+\sum_{t=0}^{n-1}\mathbb 1[\tau>t]\thinspace(M_{t+1}-M_t).
```

The indicator $\mathbb 1[\tau>t]$ is known at time $t$, so $\mathbb E[\mathbb 1[\tau>t]\thinspace(M_{t+1}-M_t)]=\mathbb E[\mathbb 1[\tau>t]\thinspace\mathbb E[M_{t+1}-M_t\mid\mathcal F_t]]=0$, and $\mathbb E[M_{\tau\wedge n}]=\mathbb E[M_0]$ for every $n$. Under (i), take $n$ equal to the bound. Under (ii), $\vert M_{\tau\wedge n}\vert\le\vert M_0\vert+c\tau$, which is integrable, and $M_{\tau\wedge n}\to M_\tau$ because $\tau$ is finite, so dominated convergence gives the limit. Under (iii), the bound $c$ dominates directly. $\square$

**Where it fails, and why that is the trick.** A fair walk started at 0 and stopped at the first visit to $+1$ ends at $+1$ with probability one, so $\mathbb E[M_\tau]=1\ne0$: here $\tau$ is finite but $\mathbb E[\tau]=\infty$ and the walk can go arbitrarily low before stopping, so (ii) and (iii) both fail. The doubling strategy, which doubles the stake after every loss, wins one unit with probability one if the bettor has unlimited credit; with any credit limit, $\tau$ becomes bounded, (i) applies, and the expected gain is exactly zero (Problem 61.117). Questions of the form "find a stopping rule that beats a fair game" are answered by checking which condition holds; questions of the form "compute a probability or an expected time" are often solved by choosing a martingale for which a condition holds.

**Wald's identities.** If $S_t=\sum_{i\le t}X_i$ with independent, identically distributed increments of mean $\mu$ and variance $\sigma^2$, and $\tau$ is a stopping time with $\mathbb E[\tau]< \infty$, then $\mathbb E[S_\tau]=\mu\thinspace\mathbb E[\tau]$, and if $\mu=0$, $\mathbb E[S_\tau^2]=\sigma^2\mathbb E[\tau]$. The second gives the expected duration of the fair gambler's ruin started at $i$ and stopped at 0 or $N$. With $S_t$ the displacement from $i$, the walk ends at $N$ with probability $i/N$ (by the first identity), so $\mathbb E[S_\tau^2]=(N-i)^2\frac iN+i^2\frac{N-i}N=i(N-i)$, and therefore $\mathbb E[\tau]=i(N-i)$, as in Problem 61.37.

**Pattern martingales (Li 1980).** Let letters be drawn independently with probabilities $p_a$, and let $w=w_1\dots w_k$ be a pattern. Before each draw a new gambler arrives with one unit and bets it on the next letter being $w_1$ at fair odds (a winning bet of $x$ on letter $a$ returns $x/p_a$); if he wins he bets everything on $w_2$, and so on, leaving the game at his first loss or after completing $w$. Every bet is fair, so the casino's net gain, $t$ minus the total holdings of the gamblers still in play, is a martingale started at 0. At the first occurrence $\tau$ of $w$, the gamblers still in play are exactly those whose arrival time began a suffix of $w$ that is also a prefix of $w$; the one who arrived $j$ draws earlier holds $1/P(w_1\dots w_j)$. Define the *correlation*

```math
x\circ y=\sum_{j=1}^{\min(\vert x\vert,\vert y\vert)}\frac{\delta_j(x,y)}{P(y_1\dots y_j)},
```

where $\delta_j(x,y)=1$ if the last $j$ letters of $x$ equal the first $j$ letters of $y$ and 0 otherwise.

At $\tau$ the gamblers hold $w\circ w$ in total, the increments of the martingale are bounded and $\mathbb E[\tau]< \infty$, so condition (ii) gives $\mathbb E[\tau]-w\circ w=0$:

```math
\mathbb E[\tau_w]=w\circ w .
```

For a fair coin this is Conway's formula of Problem 61.35 (HTH: $2+8=10$). For two patterns $A$ and $B$, neither containing the other, stop at the first occurrence of either. Gamblers betting on $A$ then hold $A\circ A$ if $A$ occurred and $B\circ A$ if $B$ occurred, so $\mathbb E[\tau]=p_A(A\circ A)+p_B(B\circ A)$, where $p_A$ and $p_B$ are the probabilities that $A$ or $B$ comes first. Gamblers betting on $B$ give $\mathbb E[\tau]=p_A(A\circ B)+p_B(B\circ B)$. Subtracting,

```math
\frac{p_A}{p_B}=\frac{B\circ B-B\circ A}{A\circ A-A\circ B},
```

Conway's odds for Penney's game (Problems 61.112 and 61.113).

```python
# Laboratory: optional stopping, where it holds and where it fails.
import numpy as np
os_rng = np.random.default_rng(6104)
# (a) Bounded stopping time: a fair walk stopped at +3, at -5, or at time 50, whichever is first.
steps = os_rng.choice([-1, 1], size=(200_000, 50)); paths = np.cumsum(steps, axis=1)
hit = (paths >= 3) | (paths <= -5)
tau = np.where(hit.any(axis=1), hit.argmax(axis=1), 49)
print(f"bounded tau: E[M_tau] = {paths[np.arange(len(tau)), tau].mean():+.4f} (theory 0)")
# (b) Unbounded tau with E[tau] finite and bounded increments: exit from (-5, 3). Wald: E[M_tau^2] = E[tau] = 15.
steps = os_rng.choice([-1, 1], size=(100_000, 2000)); paths = np.cumsum(steps, axis=1)
hit = (paths >= 3) | (paths <= -5); assert hit.any(axis=1).all()
tau = hit.argmax(axis=1); end = paths[np.arange(len(tau)), tau]
print(f"exit from (-5, 3): E[M_tau] = {end.mean():+.4f}, P(+3) = {(end == 3).mean():.4f} (theory 5/8 = 0.625), "
      f"E[tau] = {(tau + 1).mean():.3f} (theory 15)")
# (c) Failure: stop at +1 only. M_tau = 1 always; E[min(tau, n)] grows like sqrt(n).
for n in [100, 1_000, 10_000]:
    s = os_rng.choice([-1, 1], size=(20_000, n)).astype(np.int8)
    p = np.cumsum(s, axis=1, dtype=np.int32); hit = p >= 1
    t = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, n)
    print(f"stop at +1, horizon {n:6d}: P(hit) {hit.any(axis=1).mean():.3f}, E[min(tau, n)] {t.mean():8.1f}, "
          f"E[M at min(tau, n)] {p[np.arange(len(t)), t - 1].mean():+.3f}")
```

```python
# Laboratory: pattern martingales. Conway's correlation, expected waits and first-occurrence odds,
# checked against an exact Markov-chain solution over the automaton of the patterns.
from fractions import Fraction as Fr
import itertools

def pattern_corr(x, y, probs):
    """x o y: sum over j of 1/P(y[:j]) when the length-j suffix of x equals the length-j prefix of y."""
    total = Fr(0)
    for j in range(1, min(len(x), len(y)) + 1):
        if x[len(x) - j:] == y[:j]:
            w = Fr(1)
            for c in y[:j]: w /= probs[c]
            total += w
    return total

def exact_race(patterns, probs):
    """Expected time to the first occurrence of any pattern and the probability each comes first."""
    prefixes = sorted({p[:j] for p in patterns for j in range(len(p) + 1)}, key=len)
    def nxt(s, c):
        s = s + c
        while s not in prefixes: s = s[1:]
        return s
    live = [s for s in prefixes if s not in patterns]
    idx = {s: i for i, s in enumerate(live)}; n = len(live)
    def solve(rhs):                       # (I - Q) x = rhs by exact Gauss-Jordan elimination
        A = [[Fr(int(i == j)) for j in range(n)] + [rhs[i]] for i in range(n)]
        for i, s in enumerate(live):
            for c, q in probs.items():
                t = nxt(s, c)
                if t in idx: A[i][idx[t]] -= q
        for col in range(n):
            piv = next(r for r in range(col, n) if A[r][col] != 0); A[col], A[piv] = A[piv], A[col]
            A[col] = [v / A[col][col] for v in A[col]]
            for r in range(n):
                if r != col and A[r][col] != 0:
                    f = A[r][col]; A[r] = [a - f * b for a, b in zip(A[r], A[col])]
        return {s: A[idx[s]][n] for s in live}
    wait = solve([Fr(1)] * n)[""]
    first = {pat: solve([sum(q for c, q in probs.items() if nxt(s, c) == pat) for s in live])[""] for pat in patterns}
    return wait, first

coin = {"H": Fr(1, 2), "T": Fr(1, 2)}
words = ["".join(w) for w in itertools.product("HT", repeat=3)]
bad = 0
for a, b in itertools.permutations(words, 2):
    w, first = exact_race([a, b], coin)
    odds_a = pattern_corr(b, b, coin) - pattern_corr(b, a, coin); odds_b = pattern_corr(a, a, coin) - pattern_corr(a, b, coin)
    bad += first[a] != odds_a / (odds_a + odds_b)
print(f"Conway odds formula vs exact chain, all 56 ordered pairs of length-3 patterns: {bad} mismatches")
print("single-pattern waits (Conway, exact):",
      {w: (str(pattern_corr(w, w, coin)), str(exact_race([w], coin)[0])) for w in ["HHH", "HTH", "HHT", "HTHT"]})
```

With the bounded stopping time the mean stopped value was $-0.004$, and on exit from $(-5,3)$ it was $-0.007$, with $P(+3)=0.624$ against $\frac58$ and $\mathbb E[\tau]=15.000$ against Wald's $3\times5=15$. When stopping only at $+1$, the walk reached $+1$ by the horizon in 92.6%, 97.4% and 99.1% of runs for horizons of 100, 1,000 and 10,000 steps, while the mean truncated stopping time grew from 14.5 to 48.7 to 170.6, roughly like the square root of the horizon, and the mean truncated value stayed within sampling error of zero: the missing unit of expectation sits on the rare paths that are still far below zero at the horizon. Conway's odds matched the exact chain on all 56 ordered pairs of length-3 patterns, and the expected waits for HHH, HTH, HHT and HTHT were 14, 10, 8 and 20 by both methods.

### Symmetry arguments and their conditions

A symmetry argument claims $P(A)=P(B)$ because some bijection $\phi$ of the sample space onto itself preserves probabilities and maps $A$ onto $B$. The proof obligation is to exhibit $\phi$ and to check that it preserves the measure under the stated protocol. *Exchangeability*, invariance of a joint law under permutations of coordinates, supplies such bijections for shuffled decks, uniform permutations and independent identically distributed draws, and it holds without independence (draws without replacement are exchangeable but dependent). Three patterns recur. Relabelling: when ants bounce off each other, exchanging the labels of two colliding ants maps the bouncing system onto a system of ants that pass through each other, which preserves every label-free quantity (Problem 61.103). Insertion: the probability that a given card immediately follows the first ace is computed by removing the card and inserting it at a determined place, a bijection between $51!$ orderings and the favourable orderings (Problem 61.108). Two-sided ties: in the boarding problem every random choice treats the first and the last passenger's seats identically, so the process ends in one or the other with equal probability (Problem 61.109). Symmetry fails when the protocol breaks it: a random time does not treat long and short gaps alike, and a host with a door preference does not treat the two unopened doors alike. Linearity of expectation, by contrast, needs no symmetry and no independence; it needs only that the counted quantity be a sum of indicators.

### Scoring rules: which probability a question asks for

A probability can be defined operationally as the number that minimizes the expected loss of a proper scoring rule, such as the Brier loss $(\mathbb 1[E]-q)^2$ or the logarithmic loss $-\log q$ for an event $E$ that occurs, $-\log(1-q)$ otherwise; for a single forecast the minimizer is $q=P(E)$. Some questions make the number of forecasts depend on the hidden state. If state $s$ has probability $\pi_s$ and leads to $n_s$ identical forecasts, each scored, the expected total Brier loss is $\sum_s\pi_sn_s(\mathbb 1[s\in E]-q)^2$, which is minimized at

```math
q^\ast=\frac{\sum_{s\in E}\pi_sn_s}{\sum_s\pi_sn_s},
```

the probability of $E$ under the size-biased law with weights $n_s$; the logarithmic loss has the same minimizer. "The probability of heads" therefore has two defensible values in the Sleeping Beauty problem (Problem 61.129): $\frac12$ when each run of the experiment is scored once, and $\frac13$ when each awakening is scored. The dispute between halfers and thirders is in part a dispute about which question is being asked; the scoring rule makes the question explicit, which is what an interviewer can reasonably expect.

## Conditional probability and information protocols

**Problem 61.1 (Monty Hall).** Three doors hide one prize. You pick door 1. The host, who knows where the prize is, always opens another door with a goat (choosing uniformly if both are goats) and offers a switch. Should you switch?

*Solution.* Let $C$ be the prize door and $H$ the opened door. The host's protocol gives $P(H=3\mid C=1)=\frac12$, $P(H=3\mid C=2)=1$, and $P(H=3\mid C=3)=0$. With uniform priors, Bayes gives $P(C=1\mid H=3)=\frac{(1/2)(1/3)}{(1/2)(1/3)+1\cdot(1/3)}=\frac13$ and $P(C=2\mid H=3)=\frac23$. Switching wins with probability $2/3$. A case argument gives the same result: the first pick is wrong with probability $2/3$, and then the host is forced to reveal the other goat, so switching wins exactly when the first pick was wrong. The host's choice carries information because it depends on the hidden state; "two doors remain, so each has one half" ignores the protocol.

**Problem 61.2 (an ignorant host).** The host does not know where the prize is, opens door 2 or 3 at random, and happens to reveal a goat. What is the probability that switching wins?

*Solution.* Given that door 3 was opened and shows a goat, $C=3$ is excluded, and under $C=1$ and $C=2$ the host opened door 3 with the same probability $\frac12$. The posterior is $\frac12$ for each, so switching wins with probability $\frac12$. The visible state is identical to Problem 61.1; only the protocol differs. The laboratory finds 0.668 and 0.501.

### Put both host protocols in one table

Condition on the same visible outcome in both games: door 3 opened and showed a goat. The prize starts behind each door with probability $1/3$. For each possible prize door, multiply its prior by the chance of this particular observation.

| Prize door | Joint probability, informed host | Joint probability, random host |
| --- | ---: | ---: |
| 1 | $(1/3)(1/2)=1/6$ | $(1/3)(1/2)=1/6$ |
| 2 | $(1/3)(1)=1/3$ | $(1/3)(1/2)=1/6$ |
| 3 | $0$ | $0$ |
| Total probability of the observation | $1/2$ | $1/3$ |

You chose door 1 originally, so a switch now wins precisely when the prize is behind door 2. Divide the door-2 entry by the total in its column. This gives $(1/3)/(1/2)=2/3$ and $(1/6)/(1/3)=1/2$. The random host still opens door 3 half the time when the prize is there. That row contributes zero because those openings reveal the prize, so they are excluded by the observation.

```python
from fractions import Fraction

for likelihoods, expected in (([Fraction(1, 2), 1, 0], Fraction(2, 3)),
                              ([Fraction(1, 2), Fraction(1, 2), 0], Fraction(1, 2))):
    joint = [Fraction(1, 3) * probability for probability in likelihoods]
    assert joint[1] / sum(joint) == expected
```

**Problem 61.3 (two children).** A family has two children; sexes are independent and equally likely. (a) You are told that at least one is a boy. What is the probability that both are? (b) You meet one of the children, chosen at random, and it is a boy. What is the probability that the other is a boy? (c) You are told that the older child is a boy. Same question.

*Solution.* (a) The ordered outcomes $BB,BG,GB,GG$ are equally likely; conditioning on "at least one boy" removes $GG$, so the answer is $\frac13$. (b) The observed child is a random member of the family, and the unobserved sibling is independent of it, so the answer is $\frac12$. (c) The younger child is independent, so the answer is $\frac12$. Statements that sound alike are different observations. If a parent volunteers "I have a boy", the answer depends on how the parent chooses what to say: a parent of a boy and a girl who mentions either sex with equal probability gives answer (b), not (a).

**Problem 61.4 (the Tuesday boy).** Each child's sex and weekday of birth are independent and uniform. Given that at least one child is a boy born on a Tuesday, what is the probability that both children are boys?

*Solution.* Each child has one of 14 equally likely sex–day types, so there are $14^2=196$ ordered pairs. The pairs with no Tuesday boy number $13^2=169$, so 27 pairs satisfy the condition. Among two-boy pairs, $7^2=49$ day combinations exist, of which $6^2=36$ contain no Tuesday, leaving 13. The answer is $13/27$, close to $\frac12$ because the specific detail almost identifies one child. The number is correct only if the conditioning event is literally "at least one Tuesday-born boy"; if the speaker picked a child at random and reported its sex and day, the answer is $\frac12$.

**Problem 61.5 (base rates).** A disease has prevalence 0.001. A test has sensitivity 0.99 and false-positive rate 0.01. A random person tests positive. What is the probability of disease? What if a second, conditionally independent test is also positive?

*Solution.* $P(D\mid+)=\frac{0.99\times0.001}{0.99\times0.001+0.01\times0.999}=0.0902$. In frequencies: of 100,000 people, 100 are ill and 99 test positive, while 999 of the 99,900 healthy test positive, so 99 of about 1,098 positives are true. The likelihood ratio of a positive is $0.99/0.01=99$, but the prior odds are $1:999$. A second independent positive multiplies the odds by 99 again, giving $P(D\mid++)=\frac{0.001\times0.99^2}{0.001\times0.99^2+0.999\times0.01^2}=0.9075$. The conditional independence carries the conclusion: if both tests fail for the same reason, such as contamination of one sample, squaring the error rate is wrong.

**Problem 61.6 (positive predictive value).** A classifier has sensitivity 0.95 and specificity 0.90 on a condition with prevalence 0.02. What is its PPV?

*Solution.* $\frac{0.95\times0.02}{0.95\times0.02+0.10\times0.98}=0.162$. Specificity matters more than sensitivity when the condition is rare.

**Problem 61.7 (sensor fusion).** A machine fails on 2% of days. Sensor A alarms with probability 0.9 on failure days and 0.1 otherwise; sensor B with 0.8 and 0.05. Given failure status, the sensors are independent. Both alarm. What is the probability of failure?

*Solution.* The unnormalized weights are $0.02\times0.9\times0.8=0.0144$ and $0.98\times0.1\times0.05=0.0049$, so $P(F\mid A,B)=0.746$. If both sensors read the same temperature probe, their false alarms are correlated, the independence assumption fails, and 0.746 may be a serious overestimate.

**Problem 61.8 (loaded die).** A die is fair with probability 0.9 and loaded with probability 0.1; the loaded die shows 6 with probability $\frac12$ and each other face with probability $\frac1{10}$. You roll a 6. What is the probability that the die is loaded?

*Solution.* $\frac{0.1\times0.5}{0.1\times0.5+0.9\times(1/6)}=\frac{0.05}{0.2}=\frac14$.

**Problem 61.9 (biased coins).** A bag contains a fair coin and a coin with heads probability $\frac34$. You pick one at random and see three heads. What is the probability you picked the biased coin?

*Solution.* With equal priors, the posterior odds equal the likelihood ratio $(3/4)^3:(1/2)^3=27:8$, so the probability is $27/35$. Updating after each toss and multiplying the ratios at the end give the same result.

**Problem 61.10 (two fair coins and a double-headed coin).** A box holds two fair coins and one double-headed coin. (a) A coin chosen at random shows heads once. What is the probability it is double-headed? (b) It shows heads twice. What is the probability the next toss is heads?

*Solution.* (a) The prior weights $\frac13$ and $\frac23$ times the likelihoods 1 and $\frac12$ give equal products $\frac13$ and $\frac13$, so the posterior is $\frac12$. It is one half because prior and likelihood happen to balance, not because "there are two possibilities". (b) After two heads, the weights are $\frac13\times1$ against $\frac23\times\frac14$, so the double-headed coin has posterior $\frac23$, and the predictive probability of heads is $\frac23\times1+\frac13\times\frac12=\frac56$.

**Problem 61.11 (the three-card problem).** Three cards are red on both sides, blue on both sides, and red on one side and blue on the other. A random card is placed with a random side up, and the visible side is red. What is the probability that the hidden side is red?

*Solution.* Each of the six faces is equally likely to be visible. Three faces are red, and two of them belong to the red–red card, so the answer is $\frac23$, not $\frac12$. Observation favours cards with more red faces. Problems 61.84 to 61.86 vary the protocol: removing a card, being told rather than shown, and looking twice.

**Problem 61.12 (Bertrand's box).** Boxes contain two gold coins, two silver coins, and one of each. A random box is chosen and a random coin drawn from it; it is gold. What is the probability that the other coin is gold?

*Solution.* $P(GG\mid G)=\frac{1\times1/3}{1\times1/3+\frac12\times1/3}=\frac23$, the same structure as Problem 61.11.

**Problem 61.13 (conditional dice).** Two fair dice are rolled. Find (a) the probability that at least one die shows 5, given that the sum is 8; (b) the probability that the sum is 8, given that at least one die shows 6; (c) the same, given that at least one shows 3; (d) the probability that the sum is 7, given that the maximum is 4; (e) the probability that the sum is 8 when a randomly chosen one of the two dice is shown to be a 6.

*Solution.* Work with ordered outcomes. (a) Sum 8 has five outcomes, $(2,6)$, $(3,5)$, $(4,4)$, $(5,3)$, and $(6,2)$, two of which contain a 5: $\frac25$. (b) "At least one 6" has 11 outcomes, and sum 8 occurs in $(6,2)$ and $(2,6)$: $\frac2{11}$. (c) Likewise 11 outcomes, with $(3,5)$ and $(5,3)$: $\frac2{11}$. (d) Maximum 4 has seven outcomes, $(4,1),(4,2),(4,3),(4,4),(1,4),(2,4),(3,4)$, and sum 7 occurs twice: $\frac27$. (e) The other die is uniform, so the answer is $\frac16$. The difference between (b) and (e) is the observation protocol again.

**Problem 61.14 (the prosecutor's fallacy).** A DNA profile occurs in one in a million unrelated people. A suspect matches. Is the probability of innocence $10^{-6}$?

*Solution.* No. $10^{-6}$ approximates $P(\text{match}\mid\text{innocent})$, not $P(\text{innocent}\mid\text{match})$. The latter needs the prior odds, which depend on how the suspect was found. Searching a database of ten million unrelated people would produce about ten innocent matches; a match for a suspect identified independently is far stronger evidence. Laboratory error, relatives, and population structure enter the likelihoods too.

**Problem 61.15 (sequential evidence).** A hypothesis has prior probability 0.01. Each independent piece of evidence has likelihood ratio 3. How many pieces are needed for the posterior to exceed $\frac12$?

*Solution.* The prior odds are $1/99$, and after $n$ pieces the odds are $3^n/99$. The posterior exceeds $\frac12$ when the odds exceed 1, that is $3^n>99$. Since $3^4=81$ and $3^5=243$, five pieces are needed. In log-odds, $\log O_n=\log O_0+\sum_t\log\Lambda_t$, which is why log-likelihood ratios are the natural currency of sequential inference.

**Problem 61.16 (multiple testing).** One hundred independent true null hypotheses are each tested at level 0.05. What is the probability of at least one false positive? What about twenty?

*Solution.* $1-0.95^{100}=0.994$ and $1-0.95^{20}=0.642$. A per-test error rate is not a family-wise error rate. Bonferroni tests each at $\alpha/m$ and controls the family-wise rate; Benjamini–Hochberg controls the false discovery rate, a different criterion (Chapter 4). Searching over metrics, subgroups, seeds, or model variants and reporting the best is the same selection event.

**Problem 61.17 (the inspection paradox).** Buses arrive with independent gaps of 5 or 15 minutes, each with probability $\frac12$. You arrive at a random time. What is the probability that you arrive in a 15-minute gap, and what is the expected length of the gap you arrive in?

*Solution.* A random time falls in a gap with probability proportional to the gap's length times its frequency: $5\times\frac12:15\times\frac12=1:3$, so the probability is $\frac34$ and the expected observed gap is $\frac14\times5+\frac34\times15=12.5$ minutes, against a mean gap of 10. In general, for gap length $T$ with density $f$, the gap containing a random time has density $tf(t)/\mathbb E[T]$ and mean $\mathbb E[T^2]/\mathbb E[T]=\mathbb E[T]+\mathrm{Var}(T)/\mathbb E[T]$, which exceeds $\mathbb E[T]$ whenever the variance is positive. This *length-biased sampling* explains why a random employee's company is larger than the average company and why jobs observed in progress look long. The laboratory measures 0.750 and 12.50.

**Problem 61.18 (the friendship paradox).** In a graph with degrees $d_1,\dots,d_n$, compare the mean degree of a random node with the mean degree of a random edge endpoint.

*Solution.* A random node has mean degree $\bar d=\frac1n\sum_id_i$. A random edge endpoint selects node $i$ with probability $d_i/\sum_jd_j$, so its mean degree is $\sum_id_i^2/\sum_id_i=\bar d+\mathrm{Var}(d)/\bar d\ge\bar d$, with equality only for regular graphs. On average, your friends have more friends than you do, by the same size-biased sampling as Problem 61.17.

**Problem 61.19 (Bertrand's chord).** What is the probability that a random chord of a circle is longer than the side of the inscribed equilateral triangle?

*Solution.* It depends on the protocol. With two uniform endpoints, fix the first; the chord is long when the second lies in the third of the circle opposite it: $\frac13$. With a uniform direction and a midpoint uniform along the radius, the chord is long when the midpoint is within half a radius of the centre: $\frac12$. With a midpoint uniform over the disk, the region of radius $R/2$ has area fraction $\frac14$. The laboratory finds 0.333, 0.500, and 0.250. In machine learning the same issue arises whenever "uniform" is used without a reference measure: uniform in a probability is not uniform in its log-odds, and uniform learning rates are not log-uniform.

**Problem 61.20 (capture–recapture).** You mark 100 fish, release them, and later catch 80, of which 8 are marked. Estimate the population.

*Solution.* Equating the marked fraction in the sample with the marked fraction in the lake, $8/80=100/N$, gives $\hat N=1000$ (the Lincoln–Petersen estimator). It assumes a closed population, thorough mixing, and that marking does not change the probability of capture or survival. Each violation biases the estimate, and the estimate is only as good as these assumptions.

**Problem 61.21 (the winner's curse).** Two algorithms have the same true mean score $\mu$. Each is evaluated with independent noise, $S_i=\mu+\epsilon_i$, and you keep the one with the larger score. Is its score unbiased for its true performance?

*Solution.* No. $\mathbb E[\max(S_1,S_2)]>\mu$ whenever the noise is nondegenerate; for Gaussian noise with standard deviation $\sigma$, $\mathbb E[\max]=\mu+\sigma/\sqrt\pi$. Selection conditions on favourable noise. With many candidates the bias grows like $\sigma\sqrt{2\log m}$. A fresh test set breaks the selection loop, which is why model selection and final evaluation must use different data (Chapter 11).

**Problem 61.22 (Simpson's paradox).** Can a treatment have the higher success rate within each of two groups and the lower rate overall?

*Solution.* Yes. Suppose treatment A succeeds in 9 of 10 easy cases (90%) and 30 of 100 hard cases (30%), and treatment B in 80 of 100 easy cases (80%) and 2 of 10 hard cases (20%). A is better in each group, but overall A succeeds in $39/110$ (35.5%) and B in $82/110$ (74.5%), because A was given mostly hard cases. There is no contradiction: the overall rates weight the groups differently. Whether to report the stratified or the pooled comparison is a causal question. If the group is a confounder (severity affects both treatment choice and outcome), stratify; if it is a mediator or a collider, stratifying can introduce bias (Chapter 4).

**Problem 61.23 (collider bias).** Ability $A$ and connections $C$ are independent in the population, and admission occurs when $A+C$ is large. Are they independent among the admitted?

*Solution.* No. In the graph $A\to S\leftarrow C$, conditioning on the collider $S$ opens a path between its causes: among admitted people, low connections make high ability more likely. With standard normal $A$ and $C$ and admission when $A+C>1$, the laboratory finds a correlation of $-0.003$ in the population and $-0.62$ among the admitted. Datasets filtered on an outcome influenced by several variables carry this bias.

**Problem 61.24 (a filtered benchmark).** A model scores 60% on a benchmark. After removing the examples where a parser reports an error, it scores 75%. Were parsing errors the main cause of the mistakes?

*Solution.* Not necessarily. The filter is a conditioning operation: $P(C\mid F)=0.75$ and $P(C)=0.60$ do not identify the effect of fixing the parser. Parser success may correlate with short, easy, or particular kinds of examples. To support the causal claim, repair the parser and re-evaluate the same examples.

## Expectation, counting, and random structures

**Problem 61.25 (fixed points and other permutation statistics).** In a uniformly random permutation of $n$ objects, find the expected number of (a) fixed points, (b) inversions, (c) descents, (d) records (left-to-right maxima), (e) 2-cycles; and (f) the probability of no fixed point. (g) Given that object 1 is fixed, what is the expected number of fixed points?

*Solution.* (a) $I_i=\mathbb 1[\pi(i)=i]$ has probability $\frac1n$, so the expectation is 1 for every $n$, although the $I_i$ are dependent. (b) Each pair of values is in reverse order with probability $\frac12$, so the expectation is $\binom n2\frac12=n(n-1)/4$. (c) Each of the $n-1$ adjacent pairs is a descent with probability $\frac12$: $(n-1)/2$. (d) Position $k$ is a record if it holds the largest of the first $k$ values, probability $\frac1k$, so the expectation is $H_n=\sum_{k=1}^n\frac1k\approx\ln n+0.577$. (e) A given pair forms a 2-cycle with probability $(n-2)!/n!=1/(n(n-1))$; times $\binom n2$ pairs gives $\frac12$. (f) By inclusion–exclusion, the fraction of derangements is $\sum_{k=0}^n(-1)^k/k!\to e^{-1}\approx0.368$. (g) Object 1 contributes 1, and the other $n-1$ objects form a uniform permutation of themselves with one expected fixed point: 2, for $n>1$. The laboratory confirms (a)–(f) with $n=8$.

**Problem 61.26 (adjacent equal colours).** $r$ red and $b$ blue balls are arranged in random order. What is the expected number of adjacent equal-colour pairs?

*Solution.* By exchangeability, every adjacent pair has the same probability of matching as the first two positions, $\frac{r(r-1)+b(b-1)}{(r+b)(r+b-1)}$. With $r+b-1$ adjacent pairs, the expectation is $\frac{r(r-1)+b(b-1)}{r+b}$. For a random binary string of length $n$ with independent fair bits, each of the $n-1$ adjacent pairs matches with probability $\frac12$, so the expectation is $(n-1)/2$.

**Problem 61.27 (runs).** A fair coin is tossed $n$ times. What is the expected number of runs of heads?

*Solution.* A run starts at position 1 if toss 1 is heads (probability $\frac12$) and at position $i>1$ if toss $i-1$ is tails and toss $i$ heads (probability $\frac14$). The expectation is $\frac12+\frac{n-1}4=\frac{n+1}4$.

**Problem 61.28 (birthdays).** With $n$ people and 365 equally likely birthdays, find the expected number of pairs sharing a birthday, and the smallest $n$ for which a shared birthday has probability above $\frac12$.

*Solution.* Each pair matches with probability $\frac1{365}$, so the expected number of matching pairs is $\binom n2/365$, which first exceeds 1 at $n=28$. The probability of no match is $\prod_{k=0}^{n-1}(1-k/365)$, and the laboratory computes a collision probability of 0.476 at $n=22$ and 0.507 at $n=23$. With $\log(1-x)\approx-x$, $P(\text{no match})\approx\exp(-n(n-1)/730)$, which equals $\frac12$ near $n=\sqrt{730\ln2}\approx22.5$. Collisions become likely at $n\sim\sqrt m$ for $m$ categories, which governs hash collisions and random identifiers. The expectation and the probability answer different questions, and their thresholds differ.

**Problem 61.29 (balls into bins).** Throw $n$ balls uniformly into $m$ bins. Find the expected number of (a) empty bins, (b) occupied bins, (c) colliding pairs of balls.

*Solution.* (a) A bin is empty with probability $(1-1/m)^n$, so the expectation is $m(1-1/m)^n$, about $m/e$ when $n=m$. (b) $m[1-(1-1/m)^n]\approx m(1-e^{-1})$ when $n=m$. (c) Each pair collides with probability $\frac1m$: $\binom n2/m$. The number of colliding pairs differs from the number of bins with more than one ball, so the counted object must be defined first. The same calculation answers the question of how many seats are empty when $n$ people choose among $n$ seats independently: $n(1-1/n)^n\to n/e$.

**Problem 61.30 (random graphs).** In the Erdős–Rényi graph $G(n,p)$, find the expected number of triangles and of isolated vertices.

*Solution.* Each of the $\binom n3$ triples is a triangle with probability $p^3$, giving $\binom n3p^3$. A vertex is isolated if its $n-1$ potential edges are absent: $n(1-p)^{n-1}$.

**Problem 61.31 (random subsets).** Subsets $A$ of size $a$ and $B$ of size $b$ are chosen independently and uniformly from $n$ elements. What is $\mathbb E\vert A\cap B\vert$? If $k$ elements are chosen without replacement from $n$, what is the probability that a given pair is chosen?

*Solution.* Each element is in both with probability $\frac an\cdot\frac bn$, so $\mathbb E\vert A\cap B\vert=ab/n$. A given pair is chosen with probability $\frac kn\cdot\frac{k-1}{n-1}=\binom{n-2}{k-2}/\binom nk$.

**Problem 61.32 (the coupon collector).** How many uniform draws from $m$ types are needed on average to see every type? For a die?

*Solution.* After $k$ types have been seen, a new one appears with probability $(m-k)/m$, so the wait is geometric with mean $m/(m-k)$. Summing, $\mathbb E[T]=m\sum_{j=1}^m\frac1j=mH_m\approx m\ln m+0.577m$. For a die, $6H_6=14.7$. The last few types dominate the logarithmic factor.

**Problem 61.33 (positions in a deck).** Cards are drawn without replacement until the first ace. What is the expected position of the first ace? With $n$ keys of which one opens a lock, tried in random order, what is the expected number of attempts?

*Solution.* The four ace positions are a uniform 4-subset of $\lbrace1,\dots,52\rbrace$; the 48 other cards are equally likely to fall into each of the five gaps around the aces, so the expected number before the first ace is $48/5$ and its expected position is $1+48/5=53/5=10.6$. In general the minimum of $k$ uniform positions out of $N$ has mean $(N+1)/(k+1)$. The correct key's position is uniform on $1,\dots,n$, with mean $(n+1)/2$.

**Problem 61.34 (geometric waiting).** A die is rolled until the first 6. Find the expected number of rolls, of non-6 rolls before stopping, and the expected number of rolls given that it is even.

*Solution.* $E=1+\frac56E$ gives $E=6$, and the number of failures before the first success is $(1-p)/p=5$. For the even case, with $q=\frac56$, $P(T=2k)=q^{2k-1}p$, so given evenness $k$ is geometric with ratio $q^2$: $P(T=2k\mid\text{even})=(1-q^2)q^{2(k-1)}$. Its mean is $\mathbb E[k]=1/(1-q^2)$, and $\mathbb E[T\mid\text{even}]=2/(1-q^2)=72/11\approx6.55$. The conditioning removes the short odd outcome $T=1$, so the conditional mean exceeds 6.

**Problem 61.35 (waiting for a pattern).** A fair coin is tossed until a pattern appears. Find the expected waiting time for HH, HT, HTH, and HHH.

*Solution.* Use states given by the longest suffix that is a prefix of the pattern. For HH: $E_0=1+\frac12E_1+\frac12E_0$ and $E_1=1+\frac12\cdot0+\frac12E_0$, giving $E_0=6$. For HT: $E_0=1+\frac12E_1+\frac12E_0$ and $E_1=1+\frac12E_1+\frac12\cdot0$, since another H keeps the prefix H, giving $E_1=2$ and $E_0=4$. For HTH, with states 0, H, HT: $E_0=1+\frac12E_1+\frac12E_0$, $E_1=1+\frac12E_1+\frac12E_2$, $E_2=1+\frac12\cdot0+\frac12E_0$, giving $E_0=10$. For HHH the same method gives 14, and $k$ consecutive heads take $2^{k+1}-2$ tosses on average, not $2^k$. All four patterns of length two or three have probability $2^{-k}$ per block, but overlapping attempts share tosses. Conway's *correlation* formula gives the answer directly. For a pattern $w$ of length $k$, the expected waiting time with a fair coin is $\sum_{j=1}^k2^j\delta_j$, where $\delta_j=1$ if the length $j$ prefix of $w$ equals its length $j$ suffix and 0 otherwise. For HTH the prefixes and suffixes agree at $j=1$ and $j=3$, giving $2+8=10$; for HHT only at $j=3$, giving 8. The formula follows from a martingale argument in which a gambler arrives before each toss and bets on the pattern; the laboratory checks it against the linear system for seven patterns.

**Problem 61.36 (Penney's game).** A coin is tossed until HHT or THH appears. Which is more likely to appear first?

*Solution.* HHT can win only if the first two tosses are HH: once a T has appeared, any later HH is preceded by a T, so THH appears no later than the HH that would start HHT. If the first two tosses are HH, the next T completes HHT before THH can occur. Hence $P(\text{HHT first})=\frac14$ and THH wins with probability $\frac34$, although both patterns have the same probability and the same expected waiting time, 8. A state recursion over the suffixes (empty, H, HH, T, TH) gives the same answer and handles any pair of patterns.

**Problem 61.37 (gambler's ruin).** A walk starts at $i$ and moves $+1$ with probability $p$ and $-1$ with probability $q=1-p$ until it hits 0 or $N$. Find the probability $u_i$ of reaching $N$, and the expected duration for $p=\frac12$.

*Solution.* $u_i=pu_{i+1}+qu_{i-1}$ with $u_0=0$ and $u_N=1$. For $p=\frac12$, the second difference vanishes, so $u_i=i/N$. Otherwise, the characteristic equation $p\lambda^2-\lambda+q=0$ has roots 1 and $q/p$, and the boundary conditions give $u_i=\frac{1-(q/p)^i}{1-(q/p)^N}$; with $p=0.45$, $i=5$, $N=10$, this is 0.268. For the duration $t_i=1+\frac12t_{i+1}+\frac12t_{i-1}$ with $t_0=t_N=0$, the solution is $t_i=i(N-i)$: linear absorption probability, quadratic expected time, largest in the middle.

**Problem 61.38 (returns of a random walk).** What is the probability that a simple symmetric random walk is at 0 after $2n$ steps?

*Solution.* Exactly $n$ steps must be up: $\binom{2n}n2^{-2n}$. Stirling's formula gives $\binom{2n}n\sim4^n/\sqrt{\pi n}$, so the probability decays like $1/\sqrt{\pi n}$, a power law. At $n=10$ the exact value is 0.176 and the approximation 0.178.

**Problem 61.39 (tail sums).** Find the expected maximum of two dice, the expected number of rolls of a die until some value repeats, and the expected absolute difference of two independent uniform numbers on $[0,1]$.

*Solution.* For a nonnegative integer variable, $\mathbb E[M]=\sum_{k\ge1}P(M\ge k)$. For the maximum, $P(M< k)=((k-1)/6)^2$, so $\mathbb E[M]=\sum_{k=1}^6[1-(k-1)^2/36]=6-55/36=161/36\approx4.472$. For the first repeat, $P(T>k)$ is the probability that the first $k$ rolls are distinct, $6\cdot5\cdots(6-k+1)/6^k$, so $\mathbb E[T]=\sum_{k=0}^6P(T>k)=1+1+5/6+20/36+120/216+360/1296+720/7776=1223/324\approx3.775$. For the uniforms, $\mathbb E\vert X-Y\vert=2\int_0^1\int_0^x(x-y)dy\thinspace dx=2\int_0^1\frac{x^2}2dx=\frac13$.

**Problem 61.40 (retries).** A request succeeds independently with probability $p$ per attempt, and at most $K$ attempts are made. Find the success probability and the expected number of attempts.

*Solution.* Success has probability $1-(1-p)^K$. Attempt $j$ happens if the first $j-1$ failed, so $\mathbb E[N]=\sum_{j=1}^K(1-p)^{j-1}=\frac{1-(1-p)^K}p$. If failures are correlated, because the same fault persists, retries help much less than this model says.

**Problem 61.41 (St. Petersburg).** A coin is tossed until the first head; if it appears on toss $k$, you receive $2^k$. What is the expected payoff? What if the game stops after $m$ tosses with no payment?

*Solution.* $\sum_k2^k2^{-k}=\infty$. With the cap, $\sum_{k=1}^m2^k2^{-k}=m$, linear in the cap although the largest prize grows as $2^m$. The infinite expectation comes from astronomically rare outcomes. Finite wealth of the payer, concave utility, and the impossibility of unbounded prizes explain why nobody pays a large fee, which separates expected monetary value from decision-making.

### Practice with a two-cycle in a random permutation

Choose a permutation of $\lbrace1,2,3,4\rbrace$ uniformly. A pair $\lbrace i,j\rbrace$ is a two-cycle if $i$ maps to $j$ and $j$ maps to $i$. There are $4!=24$ permutations. Fixing those two assignments leaves $2!=2$ ways to map the remaining elements, so one particular pair is a two-cycle with probability $2/24=1/12$. Six unordered pairs are possible. Add the expected value of their indicator variables to get $6/12=1/2$ expected two-cycles. Independence of the indicators is unnecessary. In fact, two pairs sharing an element cannot both form two-cycles. The expected count can be $1/2$ even though a single permutation always has an integer number of cycles.

## Optimal stopping

Before deriving a recurrence, take a game with one decision. Roll a fair six-sided die for a cash payout equal to the face value. After you see it, you can accept it or give it up for one new roll that you must keep. The expected second roll is $(1+2+3+4+5+6)/6=3.5$. Accept 4, 5 or 6 and reroll 1, 2 or 3. The expected payout from the start is $(3\cdot3.5+4+5+6)/6=4.25$. The chance of ending with a roll of at least 4 is $1/2+(1/2)(1/2)=3/4$. The first quantity measures money and the second measures an event. If the objective is a different event, derive its own rule from the payoff before comparing choices.

**Problem 61.42 (one reroll).** You roll a die and may keep the result or reroll once and keep the second result. What policy maximizes the expected result, and what is its value? With two rerolls?

*Solution.* A forced roll is worth 3.5, so keep the first roll if it is at least 4. The value is $\frac16(3\times3.5+4+5+6)=4.25$. With two rerolls, compare the first roll with the value 4.25 of the one-reroll game: keep 5 or 6. The value is $\frac16(4\times4.25+5+6)=\frac{28}6\approx4.667$. With three rerolls, keep 5 or 6 again, and the value is $\frac16(4\times\frac{14}3+11)=4.944$. Backward induction gives the thresholds and values together.

**Problem 61.43 (rerolling at a cost).** You may reroll indefinitely, paying 1 per reroll, and keep the face when you stop. What are the optimal value and policy?

*Solution.* The value $V$ before a roll satisfies $V=\frac16\sum_{x=1}^6\max(x,V-1)$. Guess that 4, 5, and 6 are kept: $V=\frac16(3(V-1)+15)$, so $V=4$. The continuation value is then $V-1=3$, which confirms keeping 4 or more (3 is indifferent). Guessing a threshold, solving, and verifying is a general method for stopping problems; value iteration in the laboratory converges to 4.

**Problem 61.44 (the secretary problem).** $n$ candidates arrive in random order; each must be accepted or rejected immediately, and you want the best. Analyse the rule "reject the first $r$, then accept the first candidate better than all seen".

*Solution.* Condition on the best candidate being at position $k>r$, probability $\frac1n$. The rule picks it if the best of the first $k-1$ lies among the first $r$, probability $r/(k-1)$; otherwise an earlier candidate would have been accepted. So $P_r=\frac rn\sum_{k=r+1}^n\frac1{k-1}\approx\frac rn\ln\frac nr$. With $x=r/n$, maximize $-x\ln x$: the derivative $-\ln x-1$ vanishes at $x=1/e$, and the success probability tends to $1/e\approx0.368$. For $n=100$, the exact optimum is $r=37$ with success 0.371. Records (Problem 61.25) and this problem share the harmonic sum.

**Monotone problems and the one-step look-ahead rule.** Backward induction always works for a finite horizon, but many interview stopping problems have a shortcut. Let $Y_t$ be the reward for stopping at time $t$, and call a state *favourable to stop* when $Y_t\ge\mathbb E[Y_{t+1}\mid\mathcal F_t]$, that is, when stopping now is at least as good as continuing for exactly one more step and then stopping. The *one-step look-ahead* rule stops at the first favourable state. A problem is *monotone* when, once a favourable state is reached, every state reachable from it is also favourable. *Claim:* in a monotone problem with a finite horizon, the one-step look-ahead rule is optimal. *Proof.* Let $V_t$ be the optimal value at time $t$. At the horizon $V_T=Y_T$. Suppose $V_{t+1}=Y_{t+1}$ on favourable states at time $t+1$. If the state at time $t$ is favourable, every state reachable at $t+1$ is favourable, so $\mathbb E[V_{t+1}\mid\mathcal F_t]=\mathbb E[Y_{t+1}\mid\mathcal F_t]\le Y_t$, and stopping is optimal: $V_t=Y_t$. On unfavourable states, continuing one step already beats stopping, so stopping is not optimal there. $\square$ Chow, Robbins and Siegmund (*Great Expectations: The Theory of Optimal Stopping*, 1971) give conditions for infinite horizons. Problem 61.136 (accumulate dice until a 1 wipes the total) is monotone because the total only grows, so the rule gives the optimal threshold of 20 in one line; with the total capped at a large value the horizon is finite and the claim applies directly. Problem 61.43 is not monotone, because a favourable face can be followed by an unfavourable one after a reroll; there the fixed-point equation has to be guessed and verified, as above.

## Combinatorics

**Problem 61.45 (counting).** Count (a) binary strings of length $n$ with exactly $k$ ones; (b) binary strings of length $n$ without two consecutive ones; (c) ways to split $n$ people (even) into unordered pairs; (d) surjections from an $n$-set onto an $m$-set; (e) monotone lattice paths from $(0,0)$ to $(a,b)$; (f) distributions of $n$ identical balls into $m$ labelled bins, without and with the requirement that every bin is non-empty. (g) Write the probability that a five-card hand is not a flush (all one suit).

*Solution.* (a) $\binom nk$. (b) Condition on the first bit: a string starting with 0 is followed by any valid string of length $n-1$, and one starting with 1 must continue with 0 and then any valid string of length $n-2$, so $a_n=a_{n-1}+a_{n-2}$ with $a_1=2$, $a_2=3$, which gives the Fibonacci number $F_{n+2}$. (c) $(n-1)!!=n!/(2^{n/2}(n/2)!)$: the first person has $n-1$ partners, the next unpaired person $n-3$, and so on. (d) By inclusion–exclusion over the targets missed, $\sum_{j=0}^m(-1)^j\binom mj(m-j)^n$. (e) $\binom{a+b}a$. (f) Stars and bars: $\binom{n+m-1}{m-1}$; with no empty bin, give each bin one ball first, leaving $\binom{n-1}{m-1}$ for $n\ge m$. (g) $1-4\binom{13}5/\binom{52}5$.

## Games, invariants, and information

**Problem 61.46 (subtraction games).** A pile has $n$ stones. Players alternate removing 1, 2, or 3; whoever takes the last stone wins. Who wins from 21? With removals of 1 to 4 from 31? With removals of 1, 3, or 4?

*Solution.* With removals 1 to 3, the losing positions are the multiples of 4: from $4k$ every move leaves a non-multiple, and from a non-multiple some move reaches a multiple. From 21, take 1, then answer a removal of $r$ with $4-r$. With removals $1,\dots,k$, losing positions are the multiples of $k+1$, so from 31 with removals 1 to 4, take 1 to leave 30 and complement to 5. For removals $\lbrace1,3,4\rbrace$, computing small positions gives losing positions $0,2,7,9,14,16,\dots$, that is $n\equiv0$ or $2\pmod7$. The pattern must then be proved by induction: from $7k$ or $7k+2$, every move ($-1,-3,-4$) reaches a residue in $\lbrace1,3,4,5,6\rbrace$, and from each of those residues some move reaches 0 or 2.

**Problem 61.47 (Nim).** Several piles; a move removes any positive number from one pile; the last to move wins. Characterize the losing positions. Is $(3,4,5)$ winning?

*Solution.* A position is losing exactly when the XOR of the pile sizes is zero. From XOR zero, changing one pile changes the XOR, so every move leaves a nonzero XOR. From a nonzero XOR $s$, take the highest set bit of $s$; some pile $a_i$ has that bit, and $a_i\oplus s< a_i$, so reducing that pile to $a_i\oplus s$ makes the XOR zero. These two properties define the losing set. $3\oplus4\oplus5=2\ne0$, so $(3,4,5)$ is winning: reduce the 3-pile to $3\oplus2=1$, since $1\oplus4\oplus5=0$.

**The Sprague–Grundy theorem.** Nim is not a special case; it is the universal impartial game. In an *impartial* game both players have the same moves from every position, and under the *normal play* convention the player who cannot move loses. Define the Grundy value of a position recursively as $g(x)=\mathrm{mex}\lbrace g(y):y\text{ reachable from }x\text{ in one move}\rbrace$, where $\mathrm{mex}$ of a set of nonnegative integers is the smallest nonnegative integer not in it. A terminal position has value 0. *Theorem (Sprague 1935, Grundy 1939).* A position is a loss for the player to move if and only if $g(x)=0$, and the value of a sum of games (a move is a move in exactly one component) is the XOR of the components' values, $g(x_1+\dots+x_k)=g(x_1)\oplus\dots\oplus g(x_k)$. *Proof sketch.* The first statement is the definition of losing positions in Problem 61.46: from value 0 every move reaches a nonzero value (by the mex), and from a nonzero value some move reaches 0. For sums, a position $x$ with $g(x)=m$ behaves like a Nim pile of size $m$: it can move to any smaller value (by the mex), and any move to a larger value can be reversed by the opponent back to $m$. The Nim argument of Problem 61.47 then applies to the XOR of the values. $\square$ So a sum of different games, such as a subtraction game with moves $\lbrace1,3,4\rbrace$ played next to an ordinary Nim pile, is solved by computing each component's Grundy sequence and XORing. For the $\lbrace1,3,4\rbrace$ game the Grundy values repeat with period 7 as $0,1,0,1,2,3,2$, consistent with the losing positions $n\equiv0,2\pmod7$ found in Problem 61.46. Berlekamp, Conway and Guy (*Winning Ways*) and Conway (*On Numbers and Games*) develop the theory, including partizan games, where it fails.

```python
# Laboratory: Grundy values and the XOR rule, checked against brute-force game search.
from functools import lru_cache
sg_moves = (1, 3, 4)
@lru_cache(None)
def sg_grundy(n):
    reach = {sg_grundy(n - m) for m in sg_moves if m <= n}
    return next(v for v in range(10) if v not in reach)
@lru_cache(None)
def sg_wins(a, b):                            # subtraction pile a plus an ordinary Nim pile b; True if the mover wins
    nxt = [(a - m, b) for m in sg_moves if m <= a] + [(a, b - k) for k in range(1, b + 1)]
    return any(not sg_wins(*p) for p in nxt)
print("Grundy values of the {1,3,4} game, n = 0..13:", [sg_grundy(n) for n in range(14)])
mismatch = sum(sg_wins(a, b) != ((sg_grundy(a) ^ b) != 0) for a in range(40) for b in range(12))
print(f"sum with a Nim pile: XOR rule vs brute force over 40 x 12 positions, {mismatch} mismatches")
```

The laboratory prints the period-7 pattern and finds no position, among 480, where the XOR rule disagrees with exhaustive game search.

**Problem 61.48 (the mutilated chessboard and Gomory's theorem).** (a) Can the $8\times8$ board with two opposite corners removed be tiled by dominoes? (b) What if one black and one white square are removed?

*Solution.* (a) No. Opposite corners have the same colour, leaving 30 squares of one colour and 32 of the other, while every domino covers one of each. (b) Yes, always, whichever two squares of opposite colours are removed (Gomory's theorem). The proof draws a closed path through all 64 squares that visits them in alternating colours (a Hamiltonian cycle of the board graph). Removing one black and one white square cuts the cycle into two paths, each of which has an even number of squares because its endpoints have opposite colours, and each path is tiled by consecutive dominoes. The original reference stated that colour balance is "necessary but not sufficient" here; for the full $8\times8$ board it is sufficient, and the laboratory confirms by bipartite matching that all $32\times32=1024$ removals are tileable. On other shapes balance alone can fail to be sufficient, so the general lesson stands: an invariant gives necessary conditions, and sufficiency needs a construction.

**Problem 61.49 (monovariants and parity).** (a) How many breaks split an $m\times n$ chocolate bar into unit squares, if each break splits one piece in two? (b) 100 coins show tails; a move flips exactly two. Can exactly one head be reached?

*Solution.* (a) Each break increases the number of pieces by one, from 1 to $mn$, so exactly $mn-1$ breaks are needed regardless of strategy. (b) No. A move changes the number of heads by $-2$, 0, or $+2$, so its parity stays even.

**Problem 61.50 (an erasing game).** The numbers 1 to 100 are on a board. Two players alternately erase one number each until all are gone; player A wins if the numbers A erased have a larger sum. A may choose to move first or second. Can A guarantee a win?

*Solution.* Yes, by moving first and always erasing the largest remaining number. In each of the 50 rounds, A erases the largest number available and B then erases a smaller one, so A's number exceeds B's in every round, by at least 1. A's sum exceeds B's by at least 50, whatever B does. The original reference proposed a pairing strategy, answering B's $x$ with $101-x$, and correctly observed that it guarantees only equal pair sums, not a win; a pairing argument proves only what the response rule controls.

**Problem 61.51 (mirror strategies and strategy stealing).** When does "mirror the opponent's move through the centre" win a placement game on a centrally symmetric board, and what does a strategy-stealing argument prove?

*Solution.* Mirroring works when the first player can occupy the centre (the only self-symmetric placement) on the first move and every later move by the opponent has a legal mirror image that does not overlap the opponent's own piece. Those legality checks are the proof, not decoration. Strategy stealing shows that in some symmetric games without draws in which an extra piece never hurts (such as Hex), the second player cannot have a winning strategy: the first player could make an arbitrary move and then follow that strategy, a contradiction. It proves existence without constructing the strategy, and it fails if extra pieces can hurt or draws are possible.

**Problem 61.52 (100 prisoners).** One hundred prisoners must each find their own number among 100 boxes containing a random permutation of the numbers, opening at most 50 boxes each, without communicating. All survive only if all succeed. Find a good strategy.

*Solution.* Random independent searches succeed with probability $2^{-100}$. Instead, prisoner $i$ opens box $i$, then the box whose number was found inside, and so on. Prisoner $i$ succeeds exactly when the cycle of the permutation containing $i$ has length at most 50, so all succeed exactly when no cycle is longer than 50. A random permutation of $n$ elements has a cycle of length $k>n/2$ with probability $\frac1k$ (at most one such cycle can exist), so the success probability is $1-\sum_{k=51}^{100}\frac1k\approx1-\ln2\approx0.312$. The laboratory computes 0.3118 exactly and 0.311 by simulation. Coordination correlates the prisoners' outcomes, which is what the objective rewards.

**Problem 61.53 (hats in a line).** Prisoners in a line see the hats in front of them (black or white) and, starting from the back, each says one colour. How many can be saved for sure?

*Solution.* All but one. The last prisoner announces the parity of the number of black hats seen. Each subsequent prisoner knows that parity, sees the hats ahead, and has heard the earlier answers (which, after the first, are all correct), so can deduce their own hat. The first answer is used as one bit of communication.

**Problem 61.54 (information bounds).** (a) Find the poisoned bottle among 1000 with 10 single-use test strips and one round of testing. (b) Among 12 coins, one is heavier or lighter. Can three weighings find it and say which? With 14 coins? (c) Among 9 balls one is heavier: how many weighings? (d) Why is binary search optimal for $n$ ordered items?

*Solution.* (a) Number the bottles $0,\dots,999$ in binary and put a drop of bottle $i$ on strip $j$ if bit $j$ of $i$ is 1. The positive strips spell the index, since $2^{10}=1024\ge1000$. (b) There are 24 hypotheses, and three weighings have at most $3^3=27$ outcomes, so the counting bound allows it, and a known decision tree achieves it. With 14 coins there are 28 hypotheses, more than 27, so no strategy can always succeed. The counting bound is necessary, not sufficient. (c) Two: split into three groups of three; one weighing finds the heavy group, and the second the heavy ball. (d) A comparison tree of depth $d$ has at most $2^d$ leaves, so $d\ge\lceil\log_2n\rceil$, which binary search achieves.

**Problem 61.55 (two eggs).** With two eggs and 100 floors, minimize the worst-case number of drops needed to find the highest safe floor.

*Solution.* After the first egg breaks, the second must search the remaining floors one by one. If the first egg is dropped from floor $x$, then $x+(x-1)$, and so on, each scenario uses at most $x$ drops, and the floors covered are $x+(x-1)+\cdots+1=x(x+1)/2$. The smallest $x$ with $x(x+1)/2\ge100$ is 14 (since $13\times14/2=91$ and $14\times15/2=105$). The laboratory's dynamic program confirms 14, and 9 with three eggs.

**Problem 61.56 (the coin-row game).** Coins with known values lie in a row, and players alternately take one from either end. Why can taking the larger end fail, and what is the correct method?

*Solution.* Let $V(i,j)$ be the best achievable margin (mover minus opponent) on coins $i..j$. Then $V(i,j)=\max(a_i-V(i+1,j),\thinspace a_j-V(i,j-1))$, with the subtraction because the opponent moves next. For $[8,15,3,7]$, the optimal first move is 7, after which the first player gets 15 and wins by 11. Greedily taking 8 exposes the 15 to the opponent, and the first player then loses by 3.

**Problem 61.57 (puzzles that are searches).** (a) With 3-litre and 5-litre jugs, measure exactly 4 litres. (b) Starting from 1, with moves "double" or "add 3", can you reach 10? (c) Two players alternately pick unused numbers from 1 to 9; the first with three numbers summing to 15 wins. What game is this?

*Solution.* (a) Fill the 5-litre jug, pour into the 3-litre jug (2 litres remain), empty the 3, pour the 2 litres into it, fill the 5, and top up the 3 (it takes 1 litre), leaving 4. A breadth-first search over states (the laboratory) finds this six-step sequence. (b) Yes: $1\to4\to7\to10$. (c) Tic-tac-toe. The eight triples from 1 to 9 that sum to 15 are exactly the rows, columns, and diagonals of the Lo Shu magic square with rows $(8,1,6)$, $(3,5,7)$, $(4,9,2)$. Recognizing an isomorphism is often the solution.

**Problem 61.58 (Euler circuits).** If every vertex of a graph has even degree, what can be said about each connected component with edges?

*Solution.* It has an Eulerian circuit. Each visit to a vertex uses one edge in and one out, so even degree is necessary, and Hierholzer's construction (splicing cycles) shows it is sufficient for a connected graph.

**Problem 61.59 (matching pennies).** Two players simultaneously choose heads or tails; A wins 1 if they match and loses 1 otherwise. Find the equilibrium.

*Solution.* If A plays heads with probability $p$ and B with $q$, A's expected payoff is $pq+(1-p)(1-q)-p(1-q)-(1-p)q=(2p-1)(2q-1)$. At $p=q=\frac12$ it is 0 and neither player can gain by deviating; any other choice can be exploited. Randomization removes exploitable structure.

**When a puzzle should become an algorithm.** If no invariant appears, define a state that contains everything relevant to the future and nothing else, and solve the game or stopping problem by memoized recursion or dynamic programming. This is the same modelling step as defining a Markov state in reinforcement learning (Chapter 27). The order to try is: parity and conserved quantities, symmetry or pairing, small cases classified as winning or losing, an algebraic label such as the Nim sum, and finally explicit dynamic programming.

## Statistics and experimental reasoning

These problems apply Chapter 4 and Chapter 11; the solutions are short because the derivations are there.

**Problem 61.60 (sample size).** A binary metric has baseline 0.5. How many examples per arm are needed to detect an absolute improvement of 0.01 at two-sided level 0.05 with power 0.8?

*Solution.* With $n$ per arm, the difference has standard error about $\sqrt{2p(1-p)/n}$, and the required sample size is $n\approx2p(1-p)(z_{0.975}+z_{0.8})^2/\delta^2=2\times0.25\times2.80^2/10^{-4}\approx39{,}000$ per arm. Halving the detectable effect quadruples $n$. One-point differences on benchmarks of a few thousand examples are therefore often within noise, unless the comparison is paired.

**Problem 61.61 (paired evaluation).** Why does evaluating two models on the same examples increase power?

*Solution.* For per-example differences $D_i=X_i-Y_i$, $\mathrm{Var}(D)=\mathrm{Var}(X)+\mathrm{Var}(Y)-2\mathrm{Cov}(X,Y)$. Example difficulty affects both models, so the covariance is positive and pairing removes it. A model going from 80.0% to 80.4% on 1,000 examples cannot be judged from the two percentages; McNemar's test or a paired bootstrap uses the discordant examples, and their number decides the precision.

**Problem 61.62 (misreadings).** (a) A test gives $p=0.03$. Is the alternative 97% likely? (b) A 95% interval for a difference is $[-0.1,0.5]$. Is there no effect? (c) Why is a 99% interval wider than a 95% interval? (d) Why can a huge sample make an irrelevant effect significant?

*Solution.* (a) No. A p-value is a tail probability computed under the null, not a posterior probability of a hypothesis. (b) No. The interval fails to exclude zero but allows effects up to 0.5; showing equivalence needs a pre-specified margin and an equivalence test. (c) Higher coverage needs a larger critical value, $z_{0.995}=2.58$ against $z_{0.975}=1.96$. (d) Standard errors shrink like $1/\sqrt n$, so any nonzero effect becomes significant; report effect sizes and practical thresholds.

**Problem 61.63 (stopping and peeking).** You check an A/B test every hour and stop as soon as $p<0.05$. Is the error rate 5%?

*Solution.* No. Each look is another chance for noise to cross the threshold, and with unlimited looks a true null will eventually be rejected with probability one (by the law of the iterated logarithm). Sequential designs, such as group-sequential boundaries with alpha spending or always-valid confidence sequences, have guarantees that match the stopping rule. The analysis protocol is part of the probability model.

**Problem 61.64 (dependence and resampling).** (a) An A/B test logs a billion events from 10,000 users, randomized by user. What is the effective sample size? (b) What goes wrong when individual rows are bootstrapped from data with repeated measurements per user? (c) When should a permutation test be used instead of a bootstrap?

*Solution.* (a) Of the order of 10,000 users, not a billion events: within-user events are correlated, so user-level aggregation or cluster-robust errors are needed. (b) Treating correlated rows as independent understates the uncertainty; resample users (the cluster bootstrap). (c) The permutation test constructs the null distribution by reassigning labels under exchangeability and directly tests a sharp null of no effect in a randomized experiment; the bootstrap estimates the sampling distribution of an estimator, for example to build an interval.

**Problem 61.65 (compliance).** Treatment is randomized, but 30% of those assigned do not use it. What does the treatment–control difference estimate?

*Solution.* The intention-to-treat effect of assignment. The effect among those who comply requires further assumptions; with randomized assignment as an instrument and no defiers, it is the ITT effect divided by the difference in uptake (Chapter 4).

**Problem 61.66 (aggregates and subgroups).** (a) A model improves average accuracy but worsens every region. Possible? (b) A model is perfectly calibrated overall. Is it calibrated within every subgroup?

*Solution.* (a) On the same fixed weighting of regions, no: a weighted average cannot improve while every component worsens. It can happen if the regional composition of the evaluation differs between the two measurements, the Simpson mechanism of Problem 61.22. (b) No. Calibration is relative to the partition evaluated, and errors in different subgroups can cancel (Chapter 59).

**Problem 61.67 (Beta–Bernoulli prediction).** A coin's heads probability has prior $\mathrm{Beta}(\alpha,\beta)$. After $h$ heads and $t$ tails, what is the probability that the next toss is heads?

*Solution.* The posterior is $\mathrm{Beta}(\alpha+h,\beta+t)$, and the predictive probability is $\mathbb E[\theta\mid D]=(\alpha+h)/(\alpha+\beta+h+t)$. For one future Bernoulli trial the integral over the posterior equals the posterior mean; for other functionals, plugging in a point estimate is not the same as integrating.

**Problem 61.68 (data snooping).** You compute the sample correlation between a target and each of 1,000 independent noise features on 200 observations, and keep the largest. Is it near zero?

*Solution.* No. Each null correlation has standard deviation about $1/\sqrt n=0.071$, and the maximum absolute value of $m$ such variables grows like $\sqrt{2\ln(2m)/n}=0.28$ to leading order (the leading term overstates it at this $m$). The laboratory finds a maximum of 0.22. Backtesting the selected feature on the same data reports this selection noise as signal; held-out data or nested selection are required.

**Problem 61.69 (correlated signals).** Two signals have the same expected return, unit variance, and correlation 0.8. How much does averaging them improve the ratio of expected return to standard deviation?

*Solution.* The average has variance $\frac14(1+1+2\rho)=(1+\rho)/2=0.9$, so the ratio improves by $1/\sqrt{0.9}\approx1.054$, far from the $\sqrt2$ that independent signals would give. Diversification depends on covariance, and the same accounting governs ensembles of correlated models.

**Problem 61.70 (correlation and causation).** (a) A correlation of 0.8 is observed. Is the causal effect large? (b) Users who adopt a feature retain more. Does the feature cause retention? (c) A feature predicts churn, but not after controlling for support contacts. Do support contacts confound it? (d) A correlation appears only among users who completed onboarding. What is the concern?

*Solution.* (a) Not necessarily: confounding, reverse causation, and selection all produce correlation. (b) Engaged users both adopt and retain; randomize access to estimate the effect. (c) Support contact may be a mediator (the feature causes problems that cause contacts) or a collider; draw the graph and define the estimand before choosing an adjustment set. (d) Completing onboarding may be a collider or a post-treatment variable, and conditioning on it can create the association.

**Problem 61.71 (adaptive reuse of a test set).** A metric improves after 50 rounds of development against the same test set. Is it an unbiased estimate of future performance?

*Solution.* No. Repeated feedback makes the test set part of model selection, so the selected model has adaptively fit its noise. A fresh held-out set, or a reusable-holdout mechanism with explicit guarantees, is needed. The same applies to reporting the best of 100 seeds on the test set, or the best of 50 architectural modifications. The winning candidate needs confirmation on new seeds, new data, or a pre-registered comparison.

**Problem 61.72 (selecting among creatives).** Five ad creatives with nearly identical true conversion rates are each tested on small samples, and the empirical winner is deployed. Why does its measured lift shrink after deployment?

*Solution.* It won partly because of positive noise; given that it won, its error does not have mean zero, and fresh data remove that noise (regression to the mean, the winner's curse of Problem 61.21). Specify a minimum useful effect, select with uncertainty in mind, and validate on new traffic when the decision is costly.

## Fermi estimation and research reasoning

**The estimation protocol.** Define the target and its units; factor it into quantities that can be estimated independently; use round numbers to get an order of magnitude; and name the factor whose uncertainty dominates and how to measure it. A formula such as throughput $\approx$ GPUs $\times$ FLOP/s per GPU $/$ FLOPs per request is a hypothesis about the binding resource; autoregressive decoding is often limited by memory bandwidth instead (Chapter 44), and saying so is part of the estimate.

**Problem 61.73 (piano tuners).** Estimate the number of full-time piano tuners in a city of one million.

*Solution.* With 2.5 people per household there are 400,000 households; if 5% own a piano, there are 20,000 pianos; tuned every two years, they need 10,000 tunings a year; a tuner doing 4 a day on 220 days does 880. The estimate is about 11 tuners. The decomposition shows which assumptions to replace when data arrive.

**How uncertain is a Fermi estimate?** A Fermi estimate is a product $Q=\prod_iF_i$ of factors, each uncertain by a multiplicative factor rather than an additive error. Model each as log-normal, $\ln F_i\sim\mathcal N(\mu_i,\sigma_i^2)$. If the factors' errors are independent, $\ln Q$ is normal with mean $\sum_i\mu_i$ and variance $\sum_i\sigma_i^2$, so: the median of the product is the product of the medians (the round-number estimate is a median, not a mean); the multiplicative uncertainty of the product is $\exp(\sqrt{\sum_i\sigma_i^2})$, smaller than the product of the factors' uncertainties because independent errors partly cancel; and the mean exceeds the median by the factor $\exp(\frac12\sum_i\sigma_i^2)$. With four factors each uncertain by a factor of 2 at one standard deviation ($\sigma_i=\ln2$), the product is uncertain by a factor of $2^{\sqrt4}=4$, not $2^4=16$, so the piano-tuner answer of 11 means "probably between 3 and 45". The cancellation argument fails when the errors share a cause, for example when every factor is estimated with the same optimism; correlated log-errors add linearly in the worst case. Saying which factor dominates the variance, and how to measure it, is the actionable part of the estimate.

```python
# Laboratory: propagation of multiplicative uncertainty through a Fermi product.
import numpy as np
fe_rng = np.random.default_rng(6105)
medians = np.array([1e6 / 2.5, 0.05, 1 / 2, 1 / 880])          # households, piano share, tunings per year, 1 / tunings per tuner
logs = np.log(medians) + np.log(2.0) * fe_rng.standard_normal((1_000_000, 4))   # each factor uncertain by x2 at one sd
Q = np.exp(logs.sum(1))
lo, med, hi = np.quantile(Q, [0.1587, 0.5, 0.8413])
print(f"piano tuners: median {med:.2f} (product of medians {np.prod(medians):.2f}); one-sd band {lo:.2f} to {hi:.2f} "
      f"(factor {np.sqrt(hi / lo):.2f}, predicted 4); mean {Q.mean():.2f} (median x exp(2 ln^2 2) = {np.prod(medians) * np.exp(2 * np.log(2) ** 2):.2f})")
common = np.log(medians) + np.log(2.0) * fe_rng.standard_normal((1_000_000, 1))   # perfectly correlated errors
lo_c, hi_c = np.quantile(np.exp(common.sum(1)), [0.1587, 0.8413])
print(f"perfectly correlated errors: one-sd factor {np.sqrt(hi_c / lo_c):.1f} (predicted 2^4 = 16)")
```

The simulated median, 11.37, matches the product of the medians (11.36); the one-standard-deviation band, 2.84 to 45.47, spans a factor of 4.00 either way; and the mean, 29.79, exceeds the median by the predicted factor $e^{2(\ln2)^2}\approx2.6$. With perfectly correlated errors the band widens to a factor of 16.0.

**Problem 61.74 (systems estimates).** (a) How long does training on $10^{12}$ tokens take at 5 million tokens per second? (b) What is the KV cache per sequence for 32 layers, 8 KV heads of dimension 128, BF16, and 8,192 tokens? (c) How many GPUs serve $10^6$ requests per hour of 500 generated tokens, if one GPU sustains 2,000 tokens per second within the latency target? (d) What memory do 70 billion BF16 parameters need? (e) How long does moving 10 GB take over 200 Gbit/s? (f) 512 GPUs consume $2\times10^6$ tokens per second at 4 bytes per token: is the input pipeline a concern?

*Solution.* (a) $2\times10^5$ s, about 55.6 hours, before downtime, evaluation, and checkpointing; at 85% effective utilization, divide by 0.85. Check that "tokens per second" was measured on the same sequence-length mix. (b) $2\times32\times8192\times8\times128\times2\approx1.07\times10^9$ bytes, about 1 GB per sequence (the first 2 counts keys and values), which is why grouped-query attention, cache quantization, and paging matter. (c) $10^6\times500/3600\approx1.39\times10^5$ tokens per second, so about 70 GPUs as a lower bound, before headroom for peaks, failures, prefill, long tails, and the batching that the throughput figure assumed. (d) $70\times10^9\times2=140$ GB for the weights alone, more than one 80 GB GPU, before gradients and optimizer state (Chapter 40). (e) $200$ Gbit/s is 25 GB/s, so 0.4 s at the ideal rate, a lower bound. (f) The payload is only about 8 MB/s, but decompression, parsing, shuffling, and small-file metadata can still make the pipeline the bottleneck; raw bandwidth is not the whole cost.

**Problem 61.75 (Amdahl and kernels).** A new attention kernel is 20% faster in isolation, but end-to-end latency gets worse. How?

*Solution.* If attention is 20% of latency, a 20% speedup of it saves at most 4% end to end, by Amdahl's law, so small secondary costs can outweigh it: extra layout copies, a larger workspace that reduces batch size, lost overlap from new synchronization, compilation or dispatch overhead, or a benchmark shape unlike production. Profile the whole request path with production shapes.

**Problem 61.76 (contradictory metrics).** (a) Validation accuracy rises while validation cross-entropy worsens. Possible? (b) A generative model has better likelihood but worse samples. Possible? (c) An auxiliary loss improves validation likelihood but lowers downstream accuracy. What next?

*Solution.* (a) Yes. Accuracy depends on the argmax; cross-entropy on the probability of the true class. A model can fix some decisions while becoming very overconfident on remaining errors, which dominate log loss. Inspect calibration and the examples with the largest losses. (b) Yes. Likelihood rewards covering the data distribution; sample quality rewards the typical samples being good. A mass-covering model can do the first and not the second (Chapter 22). (c) Verify the evaluation and its uncertainty, then test mechanisms: whether the loss redistributes probability in ways that do not change decisions, whether it helps easy examples, whether the representation changed, using per-example paired analysis and an ablation of the loss weight.

**Problem 61.77 (confounded comparisons).** (a) A batch size of 8,192 beats 512 after the same number of steps. Is large batch better? (b) A regularizer helps a 1B model and hurts a 70B model. How do you investigate? (c) A new optimizer reaches the same loss in half the steps, but each step is 2.5 times slower. Is it better? (d) A new optimizer reaches lower loss in half the wall-clock time; is that fewer steps or faster steps?

*Solution.* (a) The larger batch saw 16 times more data. Compare at equal tokens, equal compute, and equal wall-clock, with schedules defined in tokens and hyperparameters retuned. (b) Choose hypotheses with different predictions: relative loss scale (sweep the coefficient by size), capacity (intermediate sizes should show a monotone transition), or noise (seeds and intervals). (c) In wall-clock time it is worse: $0.5\times2.5=1.25$ times the baseline. Compare total compute and final quality too. (d) Measure loss against steps and step duration separately. When two mechanisms explain the same aggregate, measure a variable on which they disagree.

**Problem 61.78 (scaling observations).** (a) Validation loss follows a power law from 10M to 1B tokens. Can you extrapolate to 1T? (b) Doubling GPUs gives 1.3 times speedup. What do you measure? (c) DDP throughput falls from 8 to 16 GPUs although losses match. Why? (d) FSDP halves persistent model-state memory but peak memory barely changes. Why?

*Solution.* (a) Only cautiously: model size, steps, data quality, duplication, and schedules may change regime, and irreducible loss floors appear. A scaling law is an empirical model of the regime that produced it (Chapter 12). (b) Per-step compute against exposed communication, how much work each rank does, and stragglers and collective timelines, with attention to node boundaries. (c) With step time $T_{\mathrm{compute}}/N+T_{\mathrm{comm}}(N)+T_{\mathrm{overhead}}$, the first term shrinks while communication does not, and past some $N$ the sum grows (Chapter 41). (d) The peak may be dominated by activations, temporary all-gathered parameters, or attention workspaces, which sharding persistent state does not reduce.

**Problem 61.79 (puzzling efficiency results).** (a) GPU utilization is 40% while memory is 95% full. (b) A 4-bit model is four times smaller but only 1.1 times faster. (c) 90% of weights are zero but inference is no faster. (d) A model processes 10,000 examples per second at batch 512 but 1,000 at batch 1. (e) Sequence packing raises throughput 20% but lowers validation quality. Explain each.

*Solution.* (a) Memory occupancy and compute use are different resources: large resident weights or KV cache with small compute batches, memory-bound kernels, data or communication stalls. (b) Dequantization overhead, kernels that do not exploit the format, or time dominated by components other than weight loading (Chapter 45). (c) Dense kernels still multiply zeros, and unstructured sparsity adds indexing overhead that hardware does not accelerate. (d) Large batches amortize launch overhead and weight reads; throughput and latency are different objectives, reconciled by dynamic batching. (e) Packing can change example weighting, truncation, or attention masks (letting documents attend to each other), and thus the objective; verify the masks and the loss normalization.

**Problem 61.80 (failure at scale).** Single-GPU training is stable, but a 512-GPU run produces NaNs intermittently. Plan the diagnosis.

*Solution.* Separate the hypotheses: a larger effective batch or an unscaled learning rate; different reduction order and precision; overflow in gradient aggregation or loss scaling; a bad rank, device, or data shard; rare examples reached sooner. Log per-rank gradient norms and non-finite checks, find the first non-finite tensor rather than the downstream NaN, reproduce at intermediate world sizes with the same data order, and hold the schedule fixed. Narrow the causal branch before changing hyperparameters.

**Problem 61.81 (product metrics).** A change raises click-through by 5% and lowers seven-day retention by 1%. Which decides?

*Solution.* Statistics alone cannot decide without the product objective. Clicks may be a proxy that the change games; retention is closer to long-term value but slower and noisier. Check the retention effect's interval and practical size, sample-ratio mismatch, logging, cohort effects, and pre-registered guardrails. Analysing only surviving users introduces post-treatment selection. Optimizing a proxy that the intervention can move is the experimental analogue of reward hacking (Chapter 35).

**Problem 61.82 (research judgment).** (a) A model wins on average but loses badly on 10% of examples. (b) Ablating component C hurts. Does that prove the paper's mechanism for C? (c) Three seeds give a mean improvement of 0.2 with standard deviation 0.3. Enough? (d) A saturated benchmark goes from 99.8% to 99.9%. Important? (e) A method helps benchmark A and hurts B. What should the claim say? (f) pass@64 is 95% but pass@1 is 5%. What does it suggest? (g) A reward model prefers long answers. How do you test whether length drives the score? (h) Five explanations, one experiment: which?

*Solution.* (a) Report the distribution and the subgroup; the 10% may be a coherent, safety-critical slice. (b) No; it shows that C contributes in that configuration. Design interventions that distinguish the proposed mechanism from alternatives. (c) It depends on the effect size, variance, pairing, and acceptable error; with these numbers the standard error of the mean is about 0.17, so the interval includes zero. Compute an interval or a power target rather than citing a seed count. (d) The error falls by half, but it may concern a handful of examples within label noise; check the count and the interval. (e) Report the trade-off and the conditions; do not average contradictory effects without a justified weighting. (f) Correct solutions are in the model's support with low probability; search, reranking, or RL can concentrate them (Chapter 36). (g) Build matched pairs of equal content and different length, or regress the reward on length and quality. (h) The cheapest experiment whose outcomes split the hypotheses most sharply, the one with the highest expected information gain, not more of the aggregate measurement that all five already explain.

**Problem 61.83 (framework behaviour).** (a) JAX recompiles for every sequence length. (b) A TensorFlow function increments a Python counter per batch, but under graph execution it misbehaves. (c) A rank $r$ LoRA update cannot match a full fine-tune of one layer. Why? (d) A covariance matrix has an eigenvalue near zero. Meaning? (e) Why does whitening not guarantee useful features?

*Solution.* (a) Each static shape compiles a new executable; padding to a few length buckets bounds the number of compilations (Chapter 47). (b) Python side effects run at trace time, not at each graph execution; use TensorFlow state or return values. (c) $\Delta W=BA$ has rank at most $r$, so it cannot represent a general full-rank update in one layer, although low-rank updates across many layers can change the function substantially. (d) A direction of almost no variance, usually a near-linear dependence among features, along which inversion amplifies noise; regularize or reduce dimension. (e) Zero mean and identity covariance remove linear redundancy, but white noise is also white; usefulness requires information aligned with the downstream task.

**How to answer open-ended research questions.** State the observation; list two or three mechanisms; derive a prediction unique to each; choose the cheapest controlled experiment that separates them; define the primary metric and expected outcomes; and say what you would conclude under each result. Faced with an unfamiliar puzzle, restate the assumptions, define the random process or game state, work a tiny example, and look for symmetry, invariants, indicators, recursions, or conditional structure. Making the structure explicit is what is being evaluated.

## Market-making games and trading-style reasoning

Quantitative trading and research firms often run interview games in which the candidate quotes a price on an uncertain quantity and the interviewer trades against it. The games test expected-value reasoning, calibrated uncertainty, Bayesian updating from the counterparty's behaviour, and risk management, more than finance knowledge. This section works through the core ideas.

**Quoting a market.** To make a market on the sum of three fair dice, quote a bid and an ask around the expected value $3\times3.5=10.5$. The standard deviation is $\sqrt{3\times35/12}\approx2.96$, so the quantity is uncertain, but with no information asymmetry a tight market such as 10 bid, 11 ask is fair: each trade has expected profit of half the spread. A wider market protects against being wrong but attracts fewer trades. The answer interviewers look for states the expected value, the uncertainty, and the reasoning behind the width.

**Adverse selection.** Suppose a quantity is worth 0 or 100 with equal probability, and a fraction $q$ of counterparties know the true value while the rest trade randomly, buying or selling with equal probability. An informed trader buys only when the value is 100. The probability of a buy is $q+(1-q)/2$ when the value is 100 and $(1-q)/2$ when it is 0, so by Bayes' rule

```math
\mathbb E[V\mid\text{buy}]=100\Big(q+\frac{1-q}2\Big)=50(1+q),
```

and symmetrically $\mathbb E[V\mid\text{sell}]=50(1-q)$. A market maker who must break even sets the ask at $50(1+q)$ and the bid at $50(1-q)$, a spread of $100q$ (the Glosten-Milgrom model). The spread exists to pay for trading against better-informed counterparties, not for risk alone. In an interview game this means updating after every trade: if the interviewer keeps buying, the value is probably higher than the current midpoint, and the quotes should move up.

**Inventory and risk.** A market maker who has sold many units is short and exposed if the value rises. Shading both quotes upward makes buying from others more likely and further selling less likely, which reduces inventory at a small expected cost. Position limits and the size of the worst-case loss matter as much as expected value; the Kelly criterion (Chapter 63) gives the growth-optimal bet size when edge and odds are known and explains why overbetting a positive-expectation game can lead to ruin.

**Games with optional stopping.** Roll a die and receive its face value, with the option to reroll once and take the second roll. The second roll is worth 3.5 in expectation, so keep a first roll of 4 or more. The game's value is $\frac12\times5+\frac12\times3.5=4.25$. With two rerolls allowed, the threshold for the first roll rises to keep only 5 or 6, against a continuation value of 4.25, and the value becomes $\frac13\times5.5+\frac23\times4.25\approx4.67$. Working backward from the last decision is the general method (Chapter 27's dynamic programming in miniature).

```python
# Market-making checks: dice moments, Glosten-Milgrom spread, reroll values.
def market_making_checks():
    import numpy as np
    from itertools import product
    sums = [sum(r) for r in product(range(1, 7), repeat=3)]
    assert np.isclose(np.mean(sums), 10.5) and abs(np.std(sums) - 2.958) < 1e-3
    for q in [0, .2, .5]:
        p_buy_high, p_buy_low = q + (1 - q) / 2, (1 - q) / 2
        ask = 100 * p_buy_high / (p_buy_high + p_buy_low)
        assert np.isclose(ask, 50 * (1 + q))
    one = np.mean([max(f, 3.5) for f in range(1, 7)])
    two = np.mean([max(f, one) for f in range(1, 7)])
    assert np.isclose(one, 4.25) and abs(two - 4.6667) < 1e-3
    print('Market making: dice std', np.std(sums), 'reroll values', one, two)
market_making_checks()
```

## Laboratory: checking every answer

The laboratory recomputes the answers above. Probabilities over small sample spaces are enumerated exactly with fractions; waiting times are solved as linear systems over prefix states and compared with Conway's formula; stopping problems, two eggs, and the coin-row game are solved by backward induction; Gomory's theorem is checked by bipartite matching on all 1,024 removals; and protocol-dependent answers (the two Monty Hall hosts, Bertrand's chords, the inspection paradox, collider bias, Penney's game, 100 prisoners) are simulated.

```python
import numpy as np, itertools, math
from fractions import Fraction as Fr
from functools import lru_cache
rng = np.random.default_rng(0)

# 1. Information protocols, by exact enumeration and simulation.
N = 400_000; prize = rng.integers(0, 3, N); pick = np.zeros(N, int)
# Knowing host: opens a goat door among the unpicked doors, uniformly when two are available.
host = np.where(prize == 0, rng.choice([1, 2], N), 3 - prize)
print(f"Monty Hall, knowing host: P(switch wins) = {(prize != 0).mean():.4f}")
rand_open = rng.choice([1, 2], N); goat = rand_open != prize                     # ignorant host opens a random unpicked door
print(f"Monty Hall, ignorant host, goat revealed ({goat.mean():.3f} of games): P(switch wins) = {(prize[goat] == 3 - rand_open[goat]).mean():.4f}")
kids = list(itertools.product([(s, d) for s in "BG" for d in range(7)], repeat=2))
cond = [k for k in kids if ("B", 2) in k]
print("Tuesday boy:", Fr(sum(k[0][0] == k[1][0] == "B" for k in cond), len(cond)))
dice = list(itertools.product(range(1, 7), repeat=2))
P = lambda ev, given: Fr(sum(ev(d) and given(d) for d in dice), sum(given(d) for d in dice))
print("sum 8 | at least one 6:", P(lambda d: sum(d) == 8, lambda d: 6 in d), "| sum 8 | at least one 3:", P(lambda d: sum(d) == 8, lambda d: 3 in d),
      "| at least one 5 | sum 8:", P(lambda d: 5 in d, lambda d: sum(d) == 8), "| sum 7 | max 4:", P(lambda d: sum(d) == 7, lambda d: max(d) == 4))
bayes = lambda prior, l1, l0: prior * l1 / (prior * l1 + (1 - prior) * l0)
print(f"disease after one positive {bayes(0.001, 0.99, 0.01):.4f}, after two {bayes(0.001, 0.99 ** 2, 0.01 ** 2):.4f}; sensor fusion {bayes(0.02, 0.9 * 0.8, 0.1 * 0.05):.4f}; "
      f"PPV {bayes(0.02, 0.95, 0.10):.4f}; loaded die {bayes(0.1, 0.5, 1 / 6):.4f}; biased coin after HHH {Fr(27, 64) / (Fr(27, 64) + Fr(8, 64))}")
print(f"at least one false positive in 100 null tests: {1 - 0.95 ** 100:.4f}; in 20: {1 - 0.95 ** 20:.4f}; evidence pieces needed: {next(n for n in range(20) if 3 ** n / 99 > 1)}")
# Inspection paradox: buses at 5 or 15 minute intervals.
gaps = rng.choice([5.0, 15.0], 200_000); ends = np.cumsum(gaps); t = rng.uniform(0, ends[-1], 200_000)
L = gaps[np.searchsorted(ends, t)]
print(f"inspection paradox: P(in a 15-min gap) {np.mean(L == 15):.4f}, mean observed gap {L.mean():.3f}, E[T^2]/E[T] = {np.mean([25, 225]) / 10:.3f}")
# Bertrand's chord under three protocols.
n = 400_000; side = math.sqrt(3)
a, b = rng.uniform(0, 2 * np.pi, (2, n)); ch1 = 2 * np.abs(np.sin((a - b) / 2))
ch2 = 2 * np.sqrt(1 - rng.uniform(0, 1, n) ** 2); r3 = np.sqrt(rng.uniform(0, 1, n)); ch3 = 2 * np.sqrt(1 - r3 ** 2)
print(f"Bertrand chord > side: endpoints {np.mean(ch1 > side):.4f}, radial midpoint {np.mean(ch2 > side):.4f}, area midpoint {np.mean(ch3 > side):.4f}")
# Simpson's paradox with the corrected numbers.
print(f"Simpson: A {9/10:.2f}, {30/100:.2f} -> overall {39/110:.3f}; B {80/100:.2f}, {2/10:.2f} -> overall {82/110:.3f}")
# Collider: independent A and C, admitted if A + C > 1.
A_, C_ = rng.normal(size=(2, 200_000)); adm = A_ + C_ > 1
print(f"collider: corr(A, C) overall {np.corrcoef(A_, C_)[0, 1]:+.3f}, among admitted {np.corrcoef(A_[adm], C_[adm])[0, 1]:+.3f}")

# 2. Expectations and waiting times.
def wait_time(pattern):                                       # expected tosses until pattern, by solving the prefix-automaton equations
    k = len(pattern); M = np.zeros((k, k)); rhs = np.ones(k)
    def nxt(s, c):
        w = pattern[:s] + c
        while w and not pattern.startswith(w): w = w[1:]
        return len(w)
    for s in range(k):
        M[s, s] += 1
        for c in "HT":
            j = nxt(s, c)
            if j < k: M[s, j] -= 0.5
    return np.linalg.solve(M, rhs)[0]
def conway(pattern):                                          # sum of 2^j over j such that the length-j prefix equals the length-j suffix
    return sum(2 ** j for j in range(1, len(pattern) + 1) if pattern[:j] == pattern[-j:])
for pat in ("HH", "HT", "HTH", "HHH", "HHT", "THH", "HTHT"):
    print(f"wait for {pat:5s}: linear system {wait_time(pat):.4f}, Conway's correlation formula {conway(pat)}")
def first_of(p1, p2, n=200_000):                              # Penney's game by simulation
    wins = 0
    for _ in range(n // 10):
        s = ""
        while True:
            s += "H" if rng.random() < 0.5 else "T"
            if s.endswith(p1): wins += 1; break
            if s.endswith(p2): break
    return wins / (n // 10)
print(f"P(HHT before THH) ~ {first_of('HHT', 'THH'):.3f} (exact 1/4)")
q = 5 / 6
print(f"E[T | T even] for a die waiting for 6: series {sum(2 * k * q ** (2 * k - 1) / 6 for k in range(1, 2000)) / sum(q ** (2 * k - 1) / 6 for k in range(1, 2000)):.4f}, formula 2/(1-q^2) = {2 / (1 - q * q):.4f}")
H = lambda m: sum(Fr(1, j) for j in range(1, m + 1))
print(f"coupon collector m=6: {float(6 * H(6)):.2f}; first ace position {Fr(53, 5)}; expected max of two dice {sum(1 - Fr((k - 1) ** 2, 36) for k in range(1, 7))}")
ET = sum(Fr(math.perm(6, k), 6 ** k) for k in range(0, 7))
print(f"roll until a repeat: E[T] = {ET} = {float(ET):.4f}")
p_nc = lambda n, m=365: math.prod(1 - k / m for k in range(n))
print(f"birthday: P(collision) at 22, 23 = {1 - p_nc(22):.4f}, {1 - p_nc(23):.4f}; approximation at 23 {1 - math.exp(-23 * 22 / 730):.4f}; expected pairs = 1 at n = {next(n for n in range(100) if math.comb(n, 2) / 365 >= 1)}")
perms = np.array([rng.permutation(8) for _ in range(100_000)])
fixed = (perms == np.arange(8)).sum(1); inv = sum((perms[:, i] > perms[:, j]) for i in range(8) for j in range(i + 1, 8))
rec = sum((perms[:, k] > perms[:, :k].max(1)) for k in range(1, 8)) + 1
two_cycles = sum(((perms[:, i] == j) & (perms[:, j] == i)) for i in range(8) for j in range(i + 1, 8))
print(f"n=8 permutations: fixed points {fixed.mean():.3f} (1), inversions {inv.mean():.3f} ({8 * 7 / 4}), records {rec.mean():.3f} (H_8 = {float(H(8)):.3f}), "
      f"2-cycles {two_cycles.mean():.3f} (0.5), derangement fraction {np.mean(fixed == 0):.4f} (1/e = {1 / math.e:.4f})")
print(f"gambler's ruin p=0.45, i=5, N=10: {(1 - (0.55 / 0.45) ** 5) / (1 - (0.55 / 0.45) ** 10):.4f}; random walk return P(S_20 = 0) {math.comb(20, 10) / 2 ** 20:.4f} vs 1/sqrt(10 pi) {1 / math.sqrt(10 * math.pi):.4f}")

# 3. Optimal stopping by backward induction.
v = 3.5; vals = [v]
for k in range(1, 4): v = np.mean([max(x, v) for x in range(1, 7)]); vals.append(v)
print("die with k rerolls left, value before rolling:", [round(x, 4) for x in vals])
V = 0.0
for _ in range(200): V = np.mean([max(x, V - 1) for x in range(1, 7)])      # value iteration, cost 1 per reroll
print(f"die with cost 1 per reroll, infinite horizon: V = {V:.6f}")
n_c = 100; succ = [sum(Fr(r, k - 1) for k in range(r + 1, n_c + 1)) / n_c if r > 0 else Fr(1, n_c) for r in range(n_c)]
r_best = max(range(n_c), key=lambda r: succ[r])
print(f"secretary n=100: best cutoff r = {r_best}, success {float(succ[r_best]):.4f}; n/e = {n_c / math.e:.1f}, 1/e = {1 / math.e:.4f}")

# 4. Games, invariants, and information.
def losing(moves, n_max):
    win = [False] * (n_max + 1)
    for n in range(1, n_max + 1): win[n] = any(m <= n and not win[n - m] for m in moves)
    return [n for n in range(n_max + 1) if not win[n]]
print("losing positions, moves {1,2,3}:", losing((1, 2, 3), 24), "| moves {1,3,4}:", losing((1, 3, 4), 30))
print("Nim (3,4,5) XOR:", 3 ^ 4 ^ 5, "; after 3 -> 1:", 1 ^ 4 ^ 5)
def coin_row(a):
    @lru_cache(None)
    def V(i, j): return 0 if i > j else max(a[i] - V(i + 1, j), a[j] - V(i, j - 1))
    return V(0, len(a) - 1)
def greedy_vs_opt(a):                                         # first player greedy, second player optimal
    a = list(a); diff, turn = 0, 0
    @lru_cache(None)
    def V(i, j): return 0 if i > j else max(a[i] - V(i + 1, j), a[j] - V(i, j - 1))
    i, j = 0, len(a) - 1
    while i <= j:
        if turn == 0: take_left = a[i] >= a[j]
        else: take_left = a[i] - V(i + 1, j) >= a[j] - V(i, j - 1)
        val = a[i] if take_left else a[j]; i, j = (i + 1, j) if take_left else (i, j - 1)
        diff += val if turn == 0 else -val; turn ^= 1
    return diff
print(f"coin row [8, 15, 3, 7]: optimal first-player margin {coin_row((8, 15, 3, 7))}, greedy-first margin {greedy_vs_opt((8, 15, 3, 7))}")
# 100 prisoners: exact probability that a random permutation has no cycle longer than 50, and simulation.
exact = 1 - sum(Fr(1, k) for k in range(51, 101))
def max_cycle(p):
    seen = np.zeros(len(p), bool); best = 0
    for s in range(len(p)):
        if not seen[s]:
            L_, x = 0, s
            while not seen[x]: seen[x] = True; x = p[x]; L_ += 1
            best = max(best, L_)
    return best
sim = np.mean([max_cycle(rng.permutation(100)) <= 50 for _ in range(20_000)])
print(f"100 prisoners: exact {float(exact):.4f}, simulated {sim:.4f}, independent guessing 2^-100 = {2.0 ** -100:.1e}")
# Two eggs: minimal worst-case drops by DP.
@lru_cache(None)
def drops(e, f):
    if f == 0 or e == 1: return f
    return 1 + min(max(drops(e - 1, k - 1), drops(e, f - k)) for k in range(1, f + 1))
print(f"two eggs, 100 floors: {drops(2, 100)} drops; three eggs: {drops(3, 100)}")
# Gomory: every 8x8 board minus one black and one white square has a domino tiling (bipartite perfect matching).
def tileable(removed):
    cells = [(r, c) for r in range(8) for c in range(8) if (r, c) not in removed]
    black = [x for x in cells if sum(x) % 2 == 0]; white = set(x for x in cells if sum(x) % 2 == 1)
    if len(black) != len(white): return False
    match = {}
    def aug(u, seen):
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            w = (u[0] + dr, u[1] + dc)
            if w in white and w not in seen:
                seen.add(w)
                if w not in match or aug(match[w], seen): match[w] = u; return True
        return False
    return all(aug(u, set()) for u in black)
sq = [(r, c) for r in range(8) for c in range(8)]
blacks = [x for x in sq if sum(x) % 2 == 0]; whites = [x for x in sq if sum(x) % 2 == 1]
print(f"one black + one white removed: {sum(tileable({b, w}) for b in blacks for w in whites)} of {len(blacks) * len(whites)} pairs tileable; "
      f"opposite corners removed: tileable = {tileable({(0, 0), (7, 7)})}")
# Erasing game on 1..100: first player takes the largest remaining, second plays anything (here random): first player's sum always larger.
margins = []
for _ in range(2000):
    left = list(range(1, 101)); a_sum = b_sum = 0
    while left:
        a_sum += left.pop(); 
        if left: b_sum += left.pop(rng.integers(len(left)))
    margins.append(a_sum - b_sum)
print(f"erasing game, greedy first player vs random opponent: minimum margin over 2000 games {min(margins)} (the proof gives at least 50 against any opponent)")
# Jugs: BFS over states.
from collections import deque
def jugs(a, b, goal):
    start = (0, 0); prev = {start: None}; dq = deque([start])
    while dq:
        s = dq.popleft()
        if goal in s:
            path = []
            while s: path.append(s); s = prev[s]
            return path[::-1]
        x, y = s; nxts = [(a, y), (x, b), (0, y), (x, 0), (x - min(x, b - y), y + min(x, b - y)), (x + min(y, a - x), y - min(y, a - x))]
        for t_ in nxts:
            if t_ not in prev: prev[t_] = s; dq.append(t_)
print("jugs (3, 5) -> 4 litres, shortest sequence of (3L, 5L) states:", jugs(3, 5, 4))
magic = [[8, 1, 6], [3, 5, 7], [4, 9, 2]]
lines = [set(r) for r in magic] + [set(c) for c in zip(*magic)] + [{8, 5, 2}, {6, 5, 4}]
triples = [set(t_) for t_ in itertools.combinations(range(1, 10), 3) if sum(t_) == 15]
print(f"number scrabble: {len(triples)} triples sum to 15, all are lines of the Lo Shu square: {all(t_ in lines for t_ in triples)}")

# 5. Statistics: data snooping, correlated signals, power.
from scipy.stats import norm
n_obs, m_feat = 200, 1000; Xs = rng.normal(size=(n_obs, m_feat)); ys = rng.normal(size=n_obs)
corr = ((Xs - Xs.mean(0)) * (ys - ys.mean())[:, None]).sum(0) / (n_obs * Xs.std(0) * ys.std())
print(f"max |corr| of 1000 null features, n=200: {np.abs(corr).max():.3f}; sqrt(2 log(2m)/n) = {math.sqrt(2 * math.log(2 * m_feat) / n_obs):.3f}")
rho = 0.8; print(f"two signals with correlation 0.8: variance of the average {(1 + rho) / 2:.2f}, Sharpe gain {1 / math.sqrt((1 + rho) / 2):.4f} vs sqrt(2) = {math.sqrt(2):.4f}")
z = norm.ppf(0.975) + norm.ppf(0.8)
print(f"A/B power: n per arm to detect 0.5 -> 0.51 at alpha 0.05, power 0.8: {2 * 0.25 * z ** 2 / 0.01 ** 2:,.0f}")
# Fermi numbers
print(f"KV cache {2 * 32 * 8192 * 8 * 128 * 2 / 1e9:.2f} GB; training {1e12 / 5e6 / 3600:.1f} h; serving GPUs {1e6 * 500 / 3600 / 2000:.1f}; piano tuners {400_000 * 0.05 * 0.5 / 880:.1f}; "
      f"70B BF16 {70e9 * 2 / 1e9:.0f} GB; 10 GB at 200 Gbit/s {10 / 25:.1f} s; optimizer 0.5 x 2.5 = {0.5 * 2.5}")
```

**Measured results.** Every printed value agrees with the solution in the text. The simulations gave 0.668 and 0.501 for the two Monty Hall hosts, 0.750 and 12.50 minutes for the inspection paradox, 0.333, 0.500, and 0.250 for the three chord protocols, 0.246 for HHT before THH (exact $\frac14$, simulated on 20,000 games), 0.311 for the 100 prisoners (exact 0.3118), and a correlation of $-0.62$ between independent causes among admitted cases. The exact computations returned $13/27$ for the Tuesday boy, $2/11$, $2/11$, $2/5$, and $2/7$ for the conditional dice, the Bayes posteriors 0.0902, 0.9075, 0.746, 0.162, 0.25, and $27/35$, waiting times 6, 4, 10, 14, 8, 8, and 20 for HH, HT, HTH, HHH, HHT, THH, and HTHT from both the linear system and Conway's formula, $72/11\approx6.545$ for the even-conditioned die, $1223/324$ for the first repeat, $161/36$ for the maximum of two dice, 0.4757 and 0.5073 for the birthday problem at 22 and 23 people, die-stopping values 4.25, 4.667, and 4.944 with one to three rerolls and 4 with a unit cost, the secretary optimum $r=37$ with success 0.371 for $n=100$, 14 drops for two eggs, losing positions $n\equiv0,2\pmod7$ for removals $\lbrace1,3,4\rbrace$, margins 11 (optimal) and $-3$ (greedy) for the coin row, tileability of all 1,024 one-black-one-white removals and of neither opposite-corner removal, and the jug sequence of Problem 61.57. The greedy strategy in the erasing game beat a random opponent by at least 1,184 in 2,000 games, consistent with the guaranteed margin of 50 against any opponent. The maximum null correlation was 0.22, below the leading-order value 0.28. The sample size for detecting a one-point improvement at 50% was 39,244 per arm.

## Trick questions in the style of quantitative and puzzle interviews

Quantitative-research and trading interviews, and the puzzle rounds of some technology companies, favour short probability questions whose first answer is usually wrong. This bank collects 56 such questions, grouped by the trap they set. They are classical puzzles and variants written for this book; no question is attributed to a particular employer, because no source checked for this chapter documents which firm asks which question. Each solution follows the same order, which is also a good order to speak in: the *trap*, the *tempting answer* and why it fails, the *solution* with the equally likely atoms or the Bayes table stated explicitly, and the *check*, a pointer to the laboratory that recomputes the answer by exact enumeration and by simulation of the stated protocol. The theory they use is in the section "Theory behind the trick questions" above.

### Protocol traps: what exactly was observed

**Problem 61.84 (three cards, one removed).** A box holds a red–red card and a red–white card; the white–white card of the classical problem (Problem 61.11, with blue for white) has been removed. You draw a card at random and place it on the table with a random side up, without looking. (a) What is the probability that the up face is red? (b) You now look and see red. What is the probability that the other side is red? (c) Instead of looking, you are told that the card has at least one red face. What is the probability that it is the red–red card? (d) Which answers changed when the white–white card was removed?

*Trap.* Questions (b) and (c) sound alike but report different events with different likelihoods, and removing a card changes the prior without changing the likelihood ratio.

*Tempting answers.* "One half" for (b), because two cards could be on the table. "Two thirds" for (c), by analogy with the classical answer.

*Solution.* The atoms are the four (card, up face) pairs, each with probability $\frac12\times\frac12=\frac14$: (RR, R1), (RR, R2), (RW, R), (RW, W). (a) Three of the four atoms show red: $\frac34$. (b) Given a red up face, three equally likely atoms remain, and in two of them the other side is red: $\frac23$. In Bayes form, prior odds RR:RW are $1:1$ and the likelihood of seeing red is $1$ against $\frac12$, so the posterior odds are $2:1$. (c) Both cards have a red face, so the statement is certain and carries no information: the probability stays at the prior, $\frac12$. (d) In the full three-card deck, (a) is $\frac12$, (b) is $\frac23$ and (c) is $\frac12$, because "has a red face" excludes only the white–white card and leaves RR and RW equally likely. Removing the white–white card therefore changes the unconditional answer (a) from $\frac12$ to $\frac34$ and turns the statement in (c) from informative to empty, but it leaves both conditional answers unchanged: the white–white card has likelihood zero for either observation, so it never entered the posterior.

*Check.* Laboratory A enumerates the atoms with exact fractions for both decks and simulates 400,000 draws of each: 0.5007, 0.6674 for the full deck and 0.7510, 0.6663 for the reduced deck.

**Problem 61.85 (who looks at the card).** In the full three-card game, a dealer looks at both sides of the drawn card and then speaks. Find $P(RR\mid\text{the dealer says "red"})$ under three protocols: (i) the dealer says "red" if the card has a red face and "none" otherwise; (ii) the dealer names the colour of a randomly chosen face; (iii) the dealer says "white" if the card has a white face and "red" otherwise.

*Trap.* The same word "red" is produced by three different likelihoods.

*Tempting answer.* One number for all three.

*Solution.* Write $K(\text{"red"}\mid c)$ for each card. (i) $K=1,1,0$ for RR, RW, WW, constant on the consistent set, so this is coarsening at random and the answer is the naive $\frac12$. (ii) $K=1,\frac12,0$, the same likelihood as looking at a random face, so $\frac23$. (iii) $K=1,0,0$: the dealer says "red" only when no white face exists, so the answer is 1. An interviewer who says "someone tells you there is a red side" has not specified the protocol; asking which one is meant, or answering for each, is the expected response.

*Check.* Laboratory A computes the three posteriors exactly: $\frac12$, $\frac23$ and 1.

**Problem 61.86 (two looks).** With the full deck, a card is drawn, placed with a random side up, and red is seen. The card is then tossed again so that a random side is up, and red is seen again. What is the probability that it is the red–red card? Does the answer change with the white–white card removed?

*Trap.* Treating the second look as giving no new information, or multiplying probabilities of the card rather than likelihoods.

*Tempting answer.* $\frac23$ again.

*Solution.* The two looks are conditionally independent given the card. The likelihood of two reds is 1 for RR, $\frac14$ for RW and 0 for WW, so with the prior $\frac13$ each, the posterior is $1/(1+\frac14)=\frac45$. Without the white–white card the prior is $\frac12$ each and the answer is the same $\frac45$, again because the excluded card has likelihood zero.

*Check.* Laboratory A: exact $\frac45$ for both decks; simulated 0.8008 and 0.8000.

**Problem 61.87 (Bertrand's box with a second mixed box).** Four boxes hold gold–gold, silver–silver, gold–silver and a second gold–silver pair. A box is chosen at random and one of its coins drawn at random; it is gold. (a) What is the probability that the other coin is gold? (b) If instead someone checks the box and tells you that it contains at least one gold coin, what is the probability that both are gold?

*Trap.* Assuming that the answer to Bertrand's box (Problem 61.12) is a constant $\frac23$, and confusing the coin-level and box-level observations.

*Tempting answers.* $\frac23$ for (a) and $\frac12$ for (b).

*Solution.* (a) The atoms are the eight (box, coin) pairs, each with probability $\frac18$. Gold coins are drawn in four atoms: two from the gold–gold box and one from each mixed box. The other coin is gold in the two gold–gold atoms: $\frac24=\frac12$. (b) The statement, made truthfully about any box with a gold coin, is a coarsening at random over the three such boxes, so the answer is $\frac13$. The classical $\frac23$ reflects one gold–gold box against one mixed box, not a law of nature.

*Check.* Laboratory A: $\frac12$ and $\frac13$ by exact enumeration.

**Problem 61.88 (two aces).** Two cards are dealt from a shuffled deck. Find the probability that both are aces given (a) that at least one is an ace, (b) that one of them is the ace of spades, (c) that one of the two cards, chosen at random, is turned over and is an ace.

*Trap.* The specific report (b) seems to carry less information than the general one (a), but it carries more.

*Tempting answer.* (b) is no larger than (a), since knowing the suit "should not matter".

*Solution.* There are $\binom{52}2=1326$ equally likely hands. (a) Hands with at least one ace number $1326-\binom{48}2=198$, of which $\binom42=6$ have two aces: $\frac6{198}=\frac1{33}$. (b) Hands containing the ace of spades number 51, and 3 of them have a second ace: $\frac3{51}=\frac1{17}$. (c) The shown card is a uniformly random one of the two, so this is "this one is an ace"; the other card is a uniform draw from 51 cards containing 3 aces: $\frac1{17}$. Specific reports concentrate on hands where the reported feature is easy to produce, the same mechanism as the Tuesday-boy problem (Problem 61.4).

*Check.* Laboratory A enumerates all 1326 hands: $\frac1{33}$, $\frac1{17}$, $\frac1{17}$.

**Problem 61.89 (a host with a door preference).** In Monty Hall (Problem 61.1), you pick door 1. When the prize is behind door 1, the host opens door 2 with probability $q$ and door 3 with probability $1-q$; otherwise he must open the goat door. Find the probability that switching wins given that door 2 was opened and given that door 3 was opened. What happens when $q=1$?

*Trap.* Assuming that the classical $\frac23$ holds whatever the host's tie-break rule.

*Tempting answer.* $\frac23$ in every case.

*Solution.* Prize locations have prior $\frac13$ each. Door 2 is opened with probability $q$ if the prize is behind door 1, 0 if behind door 2 and 1 if behind door 3. So switching wins with probability $1/(1+q)$ when door 2 is opened and, symmetrically, $1/(2-q)$ when door 3 is opened. With $q=1$ (a host who always opens door 2 when he can), seeing door 3 opened means the prize is behind door 2 for certain, while seeing door 2 opened makes switching a coin toss. Rosenthal (2008) discusses this variant under the name "Monty Crawl". Two facts survive any $q$: switching never wins with probability below $\frac12$, so it is never worse than staying, and averaged over the door opened, it wins with probability $\frac{1+q}3\cdot\frac1{1+q}+\frac{2-q}3\cdot\frac1{2-q}=\frac23$.

*Check.* Laboratory A simulates $q=0.5$, $0.8$ and $1$: for $q=0.8$, 0.5556 and 0.8325 against $\frac59$ and $\frac56$; for $q=1$, 0.5010 and 1.0000.

**Problem 61.90 (many doors).** There are $n$ doors and one prize. You pick one; the host, who knows where the prize is, opens $k$ of the other doors, all hiding goats, chosen at random among the goat doors; you then switch to a random one of the remaining $n-k-1$ closed doors. What is the probability of winning? Evaluate for $n=4,k=1$ and $n=10,k=8$.

*Trap.* Believing that switching is good only in the three-door case, or that it always wins $\frac{n-1}n$.

*Tempting answers.* $\frac1{n-k}$ (all closed doors equal), or $\frac{n-1}n$.

*Solution.* Your first pick is right with probability $\frac1n$, and then switching loses. With probability $\frac{n-1}n$ it is wrong; the host never opens the prize door, so the prize is among the $n-k-1$ other closed doors, uniformly by symmetry, and a random switch finds it with probability $\frac1{n-k-1}$. So the probability of winning is $\frac{n-1}{n(n-k-1)}$. For $n=4$, $k=1$ this is $\frac38$, better than staying ($\frac14$) but well below $\frac34$; for $n=10$, $k=8$ it is $\frac9{10}$. Switching always beats staying, because $\frac{n-1}{n-k-1}>1$ whenever $k\ge1$.

*Check.* Laboratory A simulates four $(n,k)$ settings: 0.3744 against 0.375 and 0.8995 against 0.9, among others.

**Problem 61.91 (a host who chooses whether to offer).** The host does not always offer a switch. If your first pick is the prize, he offers with probability $a$; if it is a goat, with probability $b$ (and when he offers, he opens a goat door as usual). Given that he offers, should you switch?

*Trap.* The offer itself is an observation, produced by a protocol that depends on the hidden state.

*Tempting answer.* Yes, with probability $\frac23$, as in Monty Hall.

*Solution.* given an offer, the first pick is right with probability $\frac{a/3}{a/3+2b/3}$, so switching wins with probability $2b/(a+2b)$. If the host always offers when you are right and offers only a quarter of the time when you are wrong ($a=1$, $b=\frac14$), switching wins with probability $\frac13$ and you should stay. A host who offers only when you are right makes switching always lose; one who offers only when you are wrong makes it always win. The classical answer needs the host to be obliged to offer.

*Check.* Laboratory A simulates three $(a,b)$ pairs; with $a=1$, $b=\frac14$ the measured value is 0.3323 against $\frac13$.

**Problem 61.92 (the three prisoners).** One of three prisoners A, B and C has been pardoned at random. A asks the warden to name one of the other two who will be executed; the warden names B. What is A's probability of being pardoned? What if the warden, when free to choose between B and C, names B with probability $r$?

*Trap.* The same structure as Monty Hall, presented as a question about A's own chances; Gardner popularized it in 1959.

*Tempting answers.* $\frac12$ ("two prisoners remain"), or $\frac13$ in every version.

*Solution.* The warden says "B" with probability $r$ if A is pardoned, 0 if B is pardoned, and 1 if C is pardoned. So, given the answer B, A is pardoned with probability $\frac{r/3}{r/3+1/3}=r/(1+r)$ and C with probability $1/(1+r)$. With an unbiased warden ($r=\frac12$), A stays at $\frac13$ and C rises to $\frac23$. With $r=1$, A rises to $\frac12$; with $r=\frac14$, A falls to $\frac15$. A's probability is unchanged only for the unbiased warden, for whom the answer "B" is equally likely whether or not A is pardoned.

*Check.* Laboratory A computes $\frac13$, $\frac15$ and $\frac12$ for $r=\frac12,\frac14,1$.

**Problem 61.93 (who reports the boy).** All families in a town have two children with independent, equally likely sexes. Find the probability that a family has two boys in each case: (a) you ask a random family "do you have at least one boy?" and they say yes; (b) you meet a random boy of the town and ask about his sibling; (c) a parent tells you the sex of one child chosen at random, and it is a boy; (d) a parent of a boy and a girl mentions the boy with probability $s$ and the girl otherwise, and a parent of two children of the same sex mentions that sex; the parent mentions a boy.

*Trap.* The selection of who reports, or of whom you meet, is part of the protocol.

*Tempting answer.* $\frac13$ in every case, because "at least one is a boy" is true in all four.

*Solution.* (a) The yes-answer has probability 1 under $BB$, $BG$ and $GB$ and is coarsening at random: $\frac13$. (b) A random boy is drawn from the boys, not from the families, so a family with two boys is twice as likely to supply him; the sibling's sex is independent of his: $\frac12$. (c) The report has likelihood 1 under $BB$ and $\frac12$ under $BG$ and $GB$: $\frac{1/4}{1/4+1/4}=\frac12$. (d) The likelihood is 1 under $BB$ and $s$ under the mixed families: $\frac{1/4}{1/4+s/2}=\frac1{1+2s}$, which is $\frac12$ for $s=\frac12$, $\frac13$ for $s=1$ (a parent who always mentions a boy if there is one), and $\frac23$ for $s=\frac14$.

*Check.* Laboratory A simulates 400,000 families: 0.3332, 0.4998, 0.4995, and 0.4996, 0.3332, 0.6660 for the three values of $s$.

**Problem 61.94 (a boy with a rare detail).** Each boy independently has a detail with probability $\varepsilon$ (born on a Tuesday, $\varepsilon=\frac17$; named Florida, $\varepsilon$ tiny). Given that a two-child family has at least one boy with the detail, what is the probability of two boys?

*Trap.* An irrelevant-looking detail moves the answer from $\frac13$ towards $\frac12$.

*Tempting answer.* $\frac13$, because the detail is irrelevant to sex.

*Solution.* $P(\text{at least one boy with the detail}\mid BB)=1-(1-\varepsilon)^2=2\varepsilon-\varepsilon^2$, and for a mixed family it is $\varepsilon$. With priors $\frac14$ and $\frac12$,

```math
P(BB\mid\text{detail})=\frac{\frac14(2\varepsilon-\varepsilon^2)}{\frac14(2\varepsilon-\varepsilon^2)+\frac12\varepsilon}=\frac{2-\varepsilon}{4-\varepsilon}.
```

At $\varepsilon=1$ (every boy has it) this is $\frac13$; at $\varepsilon=\frac17$ it is $\frac{13}{27}$, the Tuesday-boy answer of Problem 61.4; as $\varepsilon\to0$ it tends to $\frac12$. A family with two boys has two chances to show a rare detail, so the report nearly identifies one child. As in Problem 61.4, the formula assumes the report is "at least one boy with the detail"; a randomly chosen child described in detail gives $\frac12$.

*Check.* Laboratory A enumerates the 196 sex–weekday pairs ($\frac{13}{27}$) and simulates $\varepsilon=0.01$: 0.4962 against 0.4987, with a standard error of about 0.0035.

**Problem 61.95 (the taxi witness).** In a city, 85% of taxis are green and 15% blue. A witness to a night-time accident says the taxi was blue; tests show witnesses identify colours correctly 80% of the time in such conditions. What is the probability that the taxi was blue?

*Trap.* Base-rate neglect: the witness's accuracy is a likelihood, not a posterior. The problem is from Tversky and Kahneman's experiments on base rates.

*Tempting answer.* 0.8.

*Solution.* the taxi is blue with probability $\frac{0.15\times0.8}{0.15\times0.8+0.85\times0.2}=0.12/0.29=0.414$. Even a reliable witness is outweighed by a 17:3 prior. The answer assumes the witness's errors are symmetric and independent of the colour base rates in the city, which a careful answer states.

*Check.* Laboratory A: 0.4138.

**Problem 61.96 (all rolls even).** A fair die is rolled until the first 6. Given that every roll was even, what is the expected number of rolls?

*Trap.* The condition looks like it only removes odd faces, so the answer seems to be the waiting time for a 6 among $\lbrace2,4,6\rbrace$.

*Tempting answer.* 3, the mean of a geometric variable with success probability $\frac13$.

*Solution.* The condition is about the whole sequence, and long sequences are much less likely to avoid odd faces. $P(T=k,\text{all even})=(\frac13)^{k-1}\frac16$, which is geometric in $k$ with ratio $\frac13$, so given the condition $T$ is geometric with success probability $\frac23$ and mean $\frac32$. Equivalently, roll until the first face in $\lbrace1,3,5,6\rbrace$ appears; this takes a geometric number of rolls with success probability $\frac46$, independent of which of the four faces stops it, and conditioning on the stopping face being 6 does not change the number of rolls. The second form shows why the tempting answer fails: the odd faces are not removed, they are stopping events that are then excluded.

*Check.* Laboratory A: exact 1.5, simulated 1.5012.

```python
# Trick-question laboratory A: information protocols, by exact enumeration over equally likely atoms
# and by simulation of the stated protocol.
from fractions import Fraction as Fr
import numpy as np, itertools
tqa_rng = np.random.default_rng(6110)

def cond(atoms, event, given):
    """atoms: list of (weight, outcome). Exact P(event | given)."""
    num = sum(w for w, o in atoms if given(o) and event(o)); den = sum(w for w, o in atoms if given(o))
    return num / den

# 61.84 and 61.86: the three-card problem, with and without the white/white card.
for deck in (["RR", "RW", "WW"], ["RR", "RW"]):
    faces = [(Fr(1, 2 * len(deck)), (c, c[f], c[1 - f])) for c in deck for f in (0, 1)]   # (card, up, down)
    up_red = cond(faces, lambda o: o[1] == "R", lambda o: True)
    down_red = cond(faces, lambda o: o[2] == "R", lambda o: o[1] == "R")
    rr_given_has_red = cond(faces, lambda o: o[0] == "RR", lambda o: "R" in o[0])
    rr_given_red_twice = cond([(w * Fr(o[0].count("R"), 2), o) for w, o in faces], lambda o: o[0] == "RR", lambda o: o[1] == "R")
    red_face = np.array([[c[0] == "R", c[1] == "R"] for c in deck])
    card = tqa_rng.integers(0, len(deck), 400_000); side = tqa_rng.integers(0, 2, 400_000)
    up, down = red_face[card, side], red_face[card, 1 - side]
    second_up = red_face[card, tqa_rng.integers(0, 2, 400_000)]
    print(f"deck {deck}: P(up red) {up_red} (sim {up.mean():.4f}); P(down red | up red) {down_red} (sim {down[up].mean():.4f}); "
          f"P(RR | has a red face) {rr_given_has_red}; P(RR | red on two independent looks) {rr_given_red_twice} "
          f"(sim {(card[up & second_up] == 0).mean():.4f})")

# 61.85: three announcers looking at the full three-card deck.
deck = ["RR", "RW", "WW"]
announcers = {"says 'red' iff a red face exists": lambda c: {"red": Fr(int("R" in c)), "none": Fr(int("R" not in c))},
              "names the colour of a random face": lambda c: {"red": Fr(c.count("R"), 2), "white": Fr(c.count("W"), 2)},
              "says 'white' iff a white face exists": lambda c: {"white": Fr(int("W" in c)), "red": Fr(int("W" not in c))}}
for name, kern in announcers.items():
    w = {c: Fr(1, 3) * kern(c).get("red", 0) for c in deck}
    print(f"announcer {name:38s}: P(RR | hears 'red') = {w['RR'] / sum(w.values())}")

# 61.87: Bertrand boxes GG, SS, GS plus a second GS.
boxes = ["GG", "SS", "GS", "GS"]
coins = [(Fr(1, 8), (b, b[i])) for b in boxes for i in (0, 1)]
print("two mixed boxes: P(GG | drew gold) =", cond(coins, lambda o: o[0] == "GG", lambda o: o[1] == "G"),
      "| P(GG | told box holds gold) =", cond([(Fr(1, 4), (b,)) for b in boxes], lambda o: o[0] == "GG", lambda o: "G" in o[0]))

# 61.88: two cards from a deck.
deck52 = [(r, s) for r in range(13) for s in range(4)]
hands = [(Fr(1), h) for h in itertools.combinations(deck52, 2)]
ace = lambda c: c[0] == 0
print("two aces | at least one ace:", cond(hands, lambda h: ace(h[0]) and ace(h[1]), lambda h: ace(h[0]) or ace(h[1])),
      "| holds the ace of spades:", cond(hands, lambda h: ace(h[0]) and ace(h[1]), lambda h: (0, 0) in h),
      "| a random one of the two is shown to be an ace:",
      cond([(w / 2, (h, i)) for w, h in hands for i in (0, 1)], lambda o: ace(o[0][0]) and ace(o[0][1]), lambda o: ace(o[0][o[1]])))

# 61.89-61.91: Monty variants. You hold door 0.
def monty(q=None, n=3, k=1, offer=(1.0, 1.0), N=400_000):
    car = tqa_rng.integers(0, n, N)
    if q is not None:            # host opens door 1 with probability q when both 1 and 2 hide goats
        opened = np.where(car == 0, np.where(tqa_rng.random(N) < q, 1, 2), np.where(car == 1, 2, 1))
        return [((car == 3 - d) & (opened == d)).sum() / (opened == d).sum() for d in (1, 2)]
    # n doors; the host opens k goat doors among doors 1..n-1 at random; you switch to a random closed other door
    keys = tqa_rng.random((N, n)); keys[:, 0] = np.inf; keys[np.arange(N), car] = np.inf   # never open yours or the car
    opened = np.argsort(keys, axis=1)[:, :k]
    mask = np.ones((N, n), bool); mask[:, 0] = False; np.put_along_axis(mask, opened, False, axis=1)
    new = np.where(mask, tqa_rng.random((N, n)), -1.0).argmax(axis=1)
    offered = tqa_rng.random(N) < np.where(car == 0, offer[0], offer[1])
    return (new == car)[offered].mean()
for q in (0.5, 0.8, 1.0):
    s1, s2 = monty(q=q)
    print(f"host preference q = {q}: P(switch wins | first goat door opened) {s1:.4f} (theory {1 / (1 + q):.4f}), "
          f"| other door opened {s2:.4f} (theory {1 / (2 - q):.4f})")
for n, k in [(3, 1), (4, 1), (10, 1), (10, 8)]:
    print(f"n = {n}, host opens k = {k}: P(switch to a random closed door wins) {monty(n=n, k=k, N=200_000):.4f} "
          f"(theory {(n - 1) / (n * (n - k - 1)):.4f})")
for a, b in [(1.0, 0.25), (1.0, 0.0), (0.0, 1.0)]:
    print(f"offer probability {a} if your pick is right, {b} if wrong: P(switch wins | offered) "
          f"{monty(offer=(a, b), N=200_000):.4f} (theory {2 * b / (a + 2 * b):.4f})")

# 61.92: three prisoners; the warden names B with probability r when A is pardoned.
for r in (Fr(1, 2), Fr(1, 4), Fr(1)):
    w = {"A": Fr(1, 3) * r, "B": Fr(0), "C": Fr(1, 3)}
    print(f"warden bias r = {r}: P(A pardoned | 'B is executed') = {w['A'] / sum(w.values())}")

# 61.93: who reports. Two-child families, sexes independent and fair.
N = 400_000; kids = tqa_rng.integers(0, 2, (N, 2))             # 1 = boy
bb = kids.sum(1) == 2; anyb = kids.sum(1) >= 1
shown = kids[np.arange(N), tqa_rng.integers(0, 2, N)]
boys = np.argwhere(kids == 1)                                  # every boy in town, once each
sib_is_boy = kids[boys[:, 0], 1 - boys[:, 1]] == 1
print(f"yes-families: P(BB) {bb[anyb].mean():.4f}; random boy's sibling is a boy {sib_is_boy.mean():.4f}; "
      f"random child shown to be a boy {bb[shown == 1].mean():.4f}")
for s in (0.5, 1.0, 0.25):
    says_boy = np.where(bb, True, np.where(anyb, tqa_rng.random(N) < s, False))
    print(f"mixed-sex parent mentions the boy with probability {s}: P(BB | a boy mentioned) {bb[says_boy].mean():.4f} (theory {1 / (1 + 2 * s):.4f})")

# 61.94: a detail with probability eps per boy.
types = [(s, d) for s in "BG" for d in range(7)]
pairs = [(Fr(1), p) for p in itertools.product(types, repeat=2)]
print("Tuesday boy by enumeration:", cond(pairs, lambda p: p[0][0] == p[1][0] == "B", lambda p: ("B", 2) in p),
      "| formula (2 - eps)/(4 - eps):", (2 - Fr(1, 7)) / (4 - Fr(1, 7)))
eps = 0.01; sexes = tqa_rng.integers(0, 2, (2_000_000, 2)); detail = (tqa_rng.random((2_000_000, 2)) < eps) & (sexes == 1)
sel = detail.any(1)
print(f"rare detail eps = {eps}: simulated P(BB) {(sexes[sel].sum(1) == 2).mean():.4f} over {sel.sum()} families, formula {(2 - eps) / (4 - eps):.4f}")

# 61.95: the taxi witness.
print(f"taxi: P(blue | witness says blue) = {0.15 * 0.8 / (0.15 * 0.8 + 0.85 * 0.2):.4f}")

# 61.96: roll until the first six; condition on every roll being even.
num = sum(Fr(k) * Fr(1, 3) ** (k - 1) * Fr(1, 6) for k in range(1, 200)); den = sum(Fr(1, 3) ** (k - 1) * Fr(1, 6) for k in range(1, 200))
rolls = tqa_rng.integers(1, 7, (100_000, 80)); first6 = (rolls == 6).argmax(1)
odd_before = np.array([(r[:f] % 2 == 1).any() for r, f in zip(rolls, first6)])
print(f"E[rolls | all even] exact {float(num / den):.4f}; simulated {(first6[~odd_before] + 1).mean():.4f}; unconditional 6")
```

### Size-biased and inspection sampling

**Problem 61.97 (the Poisson bus).** Buses arrive as a Poisson process with a mean gap of 10 minutes. You arrive at a random time. What is your expected wait, the expected time since the last bus, and the expected length of the gap you arrived in?

*Trap.* Halving the mean gap, which is right only for perfectly regular buses.

*Tempting answer.* 5 minutes.

*Solution.* By the renewal picture of the theory section, the wait has mean $\mathbb E[T^2]/(2\mathbb E[T])$; for exponential gaps $\mathbb E[T^2]=2\times10^2$, so the wait is 10 minutes. Memorylessness gives the same answer directly: the future of a Poisson process does not depend on how long ago the last bus came. The time since the last bus is also 10 minutes in expectation (by time reversal), so the gap you land in has mean 20, twice the mean gap. Nothing is paradoxical once the gap is recognized as size-biased.

*Check.* Laboratory B simulates 300,000 gaps: wait 9.98, time since the last bus 9.99, gap 19.97.

**Problem 61.98 (regular against irregular buses).** Compare the expected wait when buses arrive exactly every 10 minutes with the wait when gaps are uniform on $[0,20]$ minutes, and explain which schedule a transit authority should prefer if both have the same number of buses.

*Trap.* Same mean gap, same service, the tempting reasoning goes.

*Tempting answer.* Both give 5 minutes.

*Solution.* With constant gaps the wait is 5 minutes. With uniform gaps, $\mathbb E[T^2]=\mathrm{Var}(T)+\mathbb E[T]^2=\frac{400}{12}+100=\frac{400}3$, so the wait is $\frac{400/3}{20}=6.67$ minutes. In general the wait is $\frac{\mathbb E[T]}2(1+c^2)$ with $c$ the coefficient of variation of the gaps, so for a fixed number of buses, regularity minimizes the wait. Bus bunching raises waits even when the timetable's average frequency is met.

*Check.* Laboratory B: 5.006 and 6.669 minutes.

**Problem 61.99 (class sizes and siblings).** A department teaches four classes of 10 students and one of 160. (a) What is the average class size, and what class size does the average student experience? (b) Among families with children, one, two and three children are equally common. What is the expected family size of a randomly chosen child?

*Trap.* An average over units differs from an average over the members of the units.

*Tempting answer.* 40 in (a) and 2 in (b).

*Solution.* (a) The class average is $200/5=40$. A random student is in class $i$ with probability $n_i/200$, so the experienced size is $\sum_in_i^2/\sum_in_i=(4\times100+25600)/200=130$. (b) A random child selects a family with probability proportional to its size: $\mathbb E[N^2]/\mathbb E[N]=\frac{(1+4+9)/3}2=\frac73\approx2.33$, so the child has on average $\frac43$ siblings, not 1. University brochures report the first number in (a); students experience the second.

*Check.* Laboratory B: 40.0 and 130.0; 2.000 and 2.3333.

**Problem 61.100 (pieces of a broken stick).** A unit stick is broken at $n$ independent uniform points. Find the expected length of (a) the piece containing an independent uniform point, (b) the leftmost piece, (c) the longest piece. Evaluate for $n=1$ and $n=4$.

*Trap.* The piece "containing a point" is size-biased, while the leftmost piece is not, although both seem to be "a particular piece".

*Tempting answer.* $\frac1{n+1}$ for all three, or for the first two.

*Solution.* Using the spacings results of the theory section: (a) $(n+1)\mathbb E[L_1^2]=\frac2{n+2}$; (b) the leftmost piece is selected by its position, not its length, and by exchangeability it has mean $\frac1{n+1}$; (c) $H_{n+1}/(n+1)$. For one break these are $\frac23$, $\frac12$ and $\frac34$; for four breaks, $\frac13$, $\frac15$ and $\frac{137}{300}\approx0.457$. The point $0$ is always in the leftmost piece, but it is not a uniformly random point of the stick; that is the whole difference between (a) and (b).

*Check.* Laboratory B: for $n=4$, 0.3337, 0.2000 and 0.4565.

**Problem 61.101 (the longest gap on a circle).** Throw $n$ uniform points on a circle of circumference 1. Find the expected length of the longest arc between neighbours, and the probability that it exceeds $\frac12$.

*Trap.* Expecting the longest arc to be close to the mean arc $\frac1n$, and missing the link to the semicircle problem.

*Tempting answer.* About $\frac1n$, and a probability that vanishes quickly.

*Solution.* The $n$ arcs have the flat Dirichlet law, so the longest has mean $H_n/n$: 0.611 for $n=3$, 0.293 for $n=10$, about $\ln n/n$ for large $n$, a factor $\ln n$ above the mean. For the tail, inclusion–exclusion over which arcs exceed $x$ gives the classical formula $`P(\max_iL_i>x)=\sum_{k\ge1}(-1)^{k+1}\binom nk(1-kx)_+^{n-1}`$. At $x=\frac12$ only $k=1$ contributes, giving $n/2^{n-1}$. An arc longer than $\frac12$ exists exactly when all points lie in some semicircle, so this is also the answer to Problem 61.122, by a different route.

*Check.* Laboratory B: for $n=3,5,10$ the simulated means 0.6115, 0.4561, 0.2931 match $H_n/n$, and the tail probabilities 0.7511, 0.3107, 0.0192 match $n/2^{n-1}$.

**Problem 61.102 (tokens and documents).** A training corpus has 90% short documents of 100 tokens and 10% long documents of 10,000 tokens. What is the mean document length, and what is the expected length of the document that a random training token comes from? What fraction of tokens come from long documents?

*Trap.* Statistics of documents and statistics of tokens are different averages, and training sees tokens.

*Tempting answer.* 1,090 for both, and 10%.

*Solution.* The mean document length is $0.9\times100+0.1\times10^4=1090$. A random token selects its document with probability proportional to length: $\mathbb E[L^2]/\mathbb E[L]=(0.9\times10^4+0.1\times10^8)/1090\approx9183$. Long documents supply $10^3/1090\approx0.917$ of the tokens. The same size bias governs which sequence lengths dominate attention cost, which examples dominate a token-averaged loss, and why "average context length" must say whether it averages over documents or tokens.

*Check.* Laboratory B: 1,090, 9,182.6 and 0.9174.

```python
# Trick-question laboratory B: size-biased and inspection sampling.
from fractions import Fraction as Fr
import numpy as np, math
tqb_rng = np.random.default_rng(6120)

# 61.97-61.98: waiting for a bus under three schedules with mean gap 10 minutes.
for name, gaps in [("Poisson", tqb_rng.exponential(10, 300_000)), ("every 10 min", np.full(300_000, 10.0)),
                   ("uniform(0, 20) gaps", tqb_rng.uniform(0, 20, 300_000))]:
    ends = np.cumsum(gaps); t = tqb_rng.uniform(ends[100], ends[-100], 200_000); k = np.searchsorted(ends, t)
    print(f"{name:20s}: mean wait {np.mean(ends[k] - t):6.3f}, mean time since last bus {np.mean(t - (ends[k] - gaps[k])):6.3f}, "
          f"mean gap you land in {gaps[k].mean():6.3f}")

# 61.99: class sizes and siblings.
sizes = np.array([10, 10, 10, 10, 160])
print(f"class sizes: mean per class {sizes.mean():.1f}, mean seen by a random student {np.sum(sizes ** 2) / sizes.sum():.1f}")
fam = np.array([1, 2, 3]); pf = np.array([1, 1, 1]) / 3
print(f"families of 1, 2, 3 children equally likely: mean family {np.sum(fam * pf):.3f}, family of a random child {np.sum(fam ** 2 * pf) / np.sum(fam * pf):.4f}")

# 61.100: a stick broken at n uniform points.
for n in (1, 4):
    u = np.sort(tqb_rng.random((400_000, n)), axis=1)
    pieces = np.diff(np.concatenate([np.zeros((len(u), 1)), u, np.ones((len(u), 1))], axis=1), axis=1)
    x = tqb_rng.random(len(u)); containing = pieces[np.arange(len(u)), (u < x[:, None]).sum(1)]
    H = sum(Fr(1, j) for j in range(1, n + 2))
    print(f"n = {n} breaks: piece holding a random point {containing.mean():.4f} (2/(n+2) = {2 / (n + 2):.4f}); "
          f"left piece {pieces[:, 0].mean():.4f} (1/(n+1) = {1 / (n + 1):.4f}); longest {pieces.max(1).mean():.4f} (H_(n+1)/(n+1) = {float(H / (n + 1)):.4f})")

# 61.101: the longest of the n arcs cut by n uniform points on a circle of circumference 1.
def p_longest_exceeds(n, x):
    return sum((-1) ** (k + 1) * math.comb(n, k) * max(0.0, 1 - k * x) ** (n - 1) for k in range(1, n + 1))
for n in (3, 5, 10):
    u = np.sort(tqb_rng.random((200_000, n)), axis=1)
    arcs = np.diff(np.concatenate([u, u[:, :1] + 1], axis=1), axis=1); mx = arcs.max(1)
    H = sum(1 / j for j in range(1, n + 1))
    print(f"n = {n:2d} points: E[longest arc] sim {mx.mean():.4f} vs H_n/n {H / n:.4f}; P(longest > 1/2) sim {(mx > .5).mean():.4f} "
          f"vs formula {p_longest_exceeds(n, .5):.4f} vs n/2^(n-1) {n / 2 ** (n - 1):.4f}; arc holding the point 0 {arcs[:, -1].mean():.4f} (2/(n+1) = {2 / (n + 1):.4f})")

# 61.102: document lengths seen by a random token.
L = np.array([100, 10_000]); pL = np.array([0.9, 0.1])
print(f"mean document length {np.sum(L * pL):.0f}; length of the document of a random token {np.sum(L ** 2 * pL) / np.sum(L * pL):.1f}; "
      f"share of tokens from long documents {L[1] * pL[1] / np.sum(L * pL):.4f}")
```

### Symmetry and linearity

**Problem 61.103 (ants on a stick).** Ten ants are placed at independent uniform positions on a stick one metre long, each facing left or right at random, and walk at one metre per minute. When two ants meet, both reverse direction. An ant falls off at an end. What is the longest possible time until all have fallen, what is the expected time, and how many collisions happen on average?

*Trap.* Simulating the collisions mentally. Relabelling removes them.

*Tempting answer.* Something that grows with the number of ants.

*Solution.* Two ants that bounce produce the same set of positions and directions as two ants that pass through each other; only the labels differ. So the set of occupied positions evolves as if every ant walked straight to the end it faces. The time until all have fallen is the longest of these walks, at most one minute. Each ant's walk length is uniform on $[0,1]$, independently, so the expected time is the expected maximum of ten uniforms, $\frac{10}{11}\approx0.909$ minutes. A collision is a crossing in the pass-through picture, which happens for a pair exactly when the left ant faces right and the right ant faces left, with probability $\frac14$; the expected number of collisions is $\binom{10}2/4=11.25$.

*Check.* Laboratory C simulates the real bouncing system event by event, with no use of the pass-through argument: mean time 0.9093, maximum 1.0000, mean collisions 11.28.

**Problem 61.104 (fixed points beyond the mean).** In a random permutation of $n$ letters into $n$ envelopes, the expected number of letters in their own envelopes is 1 (Problem 61.25). What is its variance, what is the probability of exactly $k$ fixed points for large $n$, and what is the probability of exactly $n-1$?

*Trap.* Assuming that dependence among the indicators must change the variance, or that the count is binomial.

*Tempting answers.* Variance $1-\frac1n$ (binomial), and a positive probability for $n-1$ fixed points.

*Solution.* With indicators $I_i$, $\mathrm{Var}(\sum_iI_i)=\sum_i\mathrm{Var}(I_i)+\sum_{i\ne j}\mathrm{Cov}(I_i,I_j)$. Here $\mathrm{Var}(I_i)=\frac1n(1-\frac1n)$ and $P(I_i=I_j=1)=\frac1{n(n-1)}$, so $\mathrm{Cov}=\frac1{n(n-1)}-\frac1{n^2}=\frac1{n^2(n-1)}$. Summing, $n\cdot\frac{n-1}{n^2}+n(n-1)\cdot\frac1{n^2(n-1)}=1$ exactly, for every $n\ge2$. The positive correlation exactly offsets the binomial deficit. The number of fixed points converges to a Poisson variable with mean 1, so $P(k)\to e^{-1}/k!$. Exactly $n-1$ fixed points is impossible: if $n-1$ letters are in place, the last is too.

*Check.* Laboratory C enumerates all $8!$ permutations: mean 1.0000, variance 1.0000, $P(0)=0.3679$, $P(2)=0.1840$ against 0.1839, and $P(7)=0$.

**Problem 61.105 (cycles).** What is the expected number of cycles of a random permutation of $n$ elements, and what is the probability that elements 1 and 2 lie in the same cycle?

*Trap.* Counting cycles through elements, which counts each cycle as many times as its length.

*Tempting answer.* For the second, $\frac2n$ or some other quantity that shrinks with $n$.

*Solution.* Give each element $i$ the weight $1/\ell_i$, where $\ell_i$ is the length of its cycle; the weights in a cycle sum to 1, so the number of cycles is $\sum_i1/\ell_i$. The cycle containing a given element has length uniform on $\lbrace1,\dots,n\rbrace$: following the element, each successive image is a uniform choice among the remaining elements and the original one, and the cycle closes at step $k$ with probability $\frac1n$ for each $k$. So $\mathbb E[\text{cycles}]=n\cdot\frac1n\sum_{k=1}^n\frac1k=H_n$. For the second question, element 2 is a uniform member of the remaining elements as the cycle through 1 is traced; given that the cycle of 1 has length $\ell$, the probability that it contains 2 is $\frac{\ell-1}{n-1}$, and averaging over the uniform $\ell$ gives $\frac{(n+1)/2-1}{n-1}=\frac12$, for every $n\ge2$.

*Check.* Laboratory C, $n=8$: mean 2.7179 against $H_8=2.7179$, and probability 0.5000 exactly.

**Problem 61.106 (local maxima).** In a random permutation of $1,\dots,n$ written in a row, what is the expected number of local maxima (entries larger than their neighbours, with one neighbour at the ends)?

*Trap.* Applying one probability to all positions.

*Tempting answer.* $\frac n3$.

*Solution.* An interior position is a local maximum when it holds the largest of three exchangeable values, probability $\frac13$; an end position when it holds the larger of two, probability $\frac12$. By linearity, $\frac{n-2}3+2\times\frac12=\frac{n+1}3$.

*Check.* Laboratory C, $n=8$: 3.0000.

**Problem 61.107 (waiting to beat the first draw).** Draw independent uniform numbers until one exceeds the first. What is the expected number of additional draws?

*Trap.* Each later draw beats the first with probability $\frac12$ on average, which suggests a geometric wait with mean 2.

*Tempting answer.* 2.

*Solution.* Let $N$ be the number of additional draws. $N>k$ means that the first draw is the largest of the first $k+1$, which by exchangeability has probability $\frac1{k+1}$. So $\mathbb E[N]=\sum_{k\ge0}P(N>k)=\sum_k\frac1{k+1}=\infty$. Given the first value $u$, $N$ is geometric with mean $\frac1{1-u}$, finite for every $u$, but the average of $\frac1{1-u}$ over uniform $u$ diverges. The tempting answer averages the success probability before computing the mean, which Jensen's inequality forbids. Every finite truncation is finite: $\mathbb E[\min(N,m)]=H_m$.

*Check.* Laboratory C: truncated means 2.93, 5.19, 7.50, 9.77 for $m=10,100,1000,10^4$, against $H_m=2.93$, 5.19, 7.49, 9.79.

**Problem 61.108 (the card after the first ace).** A shuffled deck is turned over one card at a time. Is the card immediately after the first ace more likely to be the ace of spades or the two of clubs? What is the expected position of the second ace?

*Trap.* The first ace is already an ace, so the next card seems less likely to be the ace of spades than a non-ace.

*Tempting answer.* The two of clubs.

*Solution.* Both have probability $\frac1{52}$. Remove the two of clubs from a deck and shuffle the other 51 cards; reinserting it immediately after the first ace produces each favourable 52-card order exactly once, so $51!$ of the $52!$ orders are favourable. For the ace of spades, remove it and insert it immediately after the first of the other three aces: again $51!$ favourable orders, because if the ace of spades follows the first ace of the full deck it cannot itself be the first ace. For the second question, the 48 non-aces fall equally likely into the five gaps around the four aces, so each gap has mean $\frac{48}5$, and the second ace is at expected position $2+2\times\frac{48}5=21.2$.

*Check.* Laboratory C simulates 200,000 decks: 0.0195 and 0.0192 against $\frac1{52}=0.0192$ (standard error 0.0003), and mean position 21.19.

**Problem 61.109 (the lost boarding pass).** One hundred passengers board a plane with 100 assigned seats. The first has lost the boarding pass and sits in a uniformly random seat. Each later passenger takes their own seat if it is free and otherwise a uniformly random free seat. What is the probability that the last passenger gets their own seat? What about passenger $k$?

*Trap.* Trying to sum over chains of displacements.

*Tempting answer.* Something close to $\frac1{100}$, or to 1.

*Solution.* Every random choice, whether by the first passenger or by a displaced one, is uniform over the free seats, and as long as both seat 1 (the first passenger's) and seat 100 are free, they are treated identically. The process of displacement ends the moment someone takes seat 1 (everyone else then finds their seat) or seat 100 (the last passenger is displaced). At each random choice these two outcomes are equally likely, so the answer is $\frac12$. For passenger $k\ge2$ among $n$, consider the set $S$ made of seat 1 and the seats of passengers $k,\dots,n$, which has $n-k+2$ seats. Before passenger $k$ boards, some random choice lands in $S$: a displaced passenger $j< k$ can avoid $S$ only by taking the seat of one of the passengers $j+1,\dots,k-1$, who is then displaced in turn, and this can happen at most $k-2$ times. The first such choice is uniform over $S$, since every seat of $S$ is still free, and passenger $k$ is displaced only if it is seat $k$; landing on seat 1 ends the displacement and landing on a later seat postpones it past $k$. So $P=\frac{n-k+1}{n-k+2}$.

*Check.* Laboratory C simulates 20,000 flights: last passenger 0.5003, passenger 99 0.6661 against $\frac23$, passenger 50 0.9795 against $\frac{51}{52}=0.9808$.

**Problem 61.110 (uniforms until the sum exceeds 1).** How many independent uniform numbers must be added, on average, for the sum to exceed 1?

*Trap.* Using the mean $\frac12$ per draw to conclude "about 2 or 3".

*Tempting answer.* 2.

*Solution.* Let $N$ be the number needed. $N>n$ exactly when the first $n$ sum to at most 1, and the volume of $\lbrace x\in[0,1]^n:\sum x_i\le1\rbrace$ is $\frac1{n!}$. So $\mathbb E[N]=\sum_{n\ge0}P(N>n)=\sum_n\frac1{n!}=e\approx2.718$.

*Check.* Laboratory C: 2.7173 with $10^6$ samples; $P(N>3)=0.1664$ against $\frac16$.

**Problem 61.111 (couples at a round table).** Five couples sit in random order around a round table of ten seats. What is the expected number of couples sitting together?

*Trap.* Trying to count arrangements with inclusion–exclusion when only the expectation is asked.

*Tempting answer.* $\frac{5\times2}{10}=1$, by treating seats as on a line or forgetting that a person has two neighbours.

*Solution.* For a given couple, one partner sits somewhere; the other is in one of the remaining 9 seats uniformly, two of which are adjacent: probability $\frac29$. By linearity, the expectation is $5\times\frac29=\frac{10}9\approx1.11$, and for $n$ couples $\frac{2n}{2n-1}$, which tends to 1.

*Check.* Laboratory C: 1.1142 over 100,000 seatings, against 1.1111 (standard error about 0.003).

```python
# Trick-question laboratory C: symmetry and linearity.
from fractions import Fraction as Fr
import numpy as np, itertools, math
tqc_rng = np.random.default_rng(6130)

# 61.103: ants on a unit stick, simulated with real bounces (event by event), not with the pass-through argument.
def ants_bouncing(x, v):
    x = list(x); v = list(v); t = 0.0; bumps = 0
    while x:
        events = [(x[0], "fall", 0)] if v[0] < 0 else []
        if v[-1] > 0: events.append((1 - x[-1], "fall", len(x) - 1))
        events += [((x[i + 1] - x[i]) / 2, "bump", i) for i in range(len(x) - 1) if v[i] > 0 > v[i + 1]]
        dt, kind, i = min(events)
        x = [xi + vi * dt for xi, vi in zip(x, v)]; t += dt
        if kind == "bump": v[i], v[i + 1] = v[i + 1], v[i]; bumps += 1
        else: del x[i]; del v[i]
    return t, bumps
n = 10; res = np.array([ants_bouncing(np.sort(tqc_rng.random(n)), tqc_rng.choice([-1, 1], n)) for _ in range(20_000)])
print(f"{n} ants: mean time until all fall {res[:, 0].mean():.4f} (n/(n+1) = {n / (n + 1):.4f}), max {res[:, 0].max():.4f}; "
      f"mean collisions {res[:, 1].mean():.3f} (C(n,2)/4 = {math.comb(n, 2) / 4})")

# 61.104-61.106: permutation statistics by exhaustive enumeration, n = 8.
n = 8; perms = list(itertools.permutations(range(n)))
fix = np.array([sum(p[i] == i for i in range(n)) for p in perms])
def cycles(p):
    seen = [False] * len(p); out = []
    for i in range(len(p)):
        if not seen[i]:
            c = []
            while not seen[i]: seen[i] = True; c.append(i); i = p[i]
            out.append(c)
    return out
cyc = [cycles(p) for p in perms]
same12 = np.mean([any(0 in c and 1 in c for c in cs) for cs in cyc])
counts = np.bincount(fix, minlength=n + 1) / len(perms)
print(f"n = 8: fixed points mean {fix.mean():.4f}, variance {fix.var():.4f}; P(k fixed) vs e^-1/k!: "
      + ", ".join(f"{k}: {counts[k]:.4f}/{math.exp(-1) / math.factorial(k):.4f}" for k in range(4))
      + f"; P(exactly n-1 fixed) = {counts[n - 1]}")
print(f"cycles: mean {np.mean([len(c) for c in cyc]):.4f} (H_8 = {sum(1 / k for k in range(1, 9)):.4f}); P(1 and 2 in the same cycle) {same12:.4f}")
locmax = np.mean([sum((i == 0 or p[i] > p[i - 1]) and (i == n - 1 or p[i] > p[i + 1]) for i in range(n)) for p in perms])
print(f"local maxima: mean {locmax:.4f} ((n+1)/3 = {(n + 1) / 3:.4f})")

# 61.107: draws until a value exceeds the first one. P(N > k) = 1/(k+1); truncated means grow like log.
u1 = tqc_rng.random(1_000_000); N = tqc_rng.geometric(1 - u1)            # extra draws until one beats u1
for cap in (10, 100, 1000, 10_000):
    print(f"E[min(N, {cap})] simulated {np.minimum(N, cap).mean():.3f}, exact {sum(1 / (k + 1) for k in range(cap)):.3f}")

# 61.108: the card after the first ace. Cards 0..3 are the aces (0 = ace of spades); card 51 is the two of clubs.
hits_as = hits_2c = 0; second_ace = []
for _ in range(200_000):
    d = tqc_rng.permutation(52); pos = np.flatnonzero(d < 4)
    nxt = d[pos[0] + 1]; hits_as += nxt == 0; hits_2c += nxt == 51; second_ace.append(pos[1] + 1)
print(f"card after the first ace: ace of spades {hits_as / 2e5:.4f}, two of clubs {hits_2c / 2e5:.4f} (1/52 = {1 / 52:.4f}); "
      f"mean position of the second ace {np.mean(second_ace):.3f} (2*53/5 = {2 * 53 / 5})")

# 61.109: the lost boarding pass.
def board(n):
    free = np.ones(n, bool); first = tqc_rng.integers(n); free[first] = False; got = np.zeros(n, bool)
    for k in range(1, n):
        if free[k]: free[k] = False; got[k] = True
        else: free[tqc_rng.choice(np.flatnonzero(free))] = False
    return got
sims = np.array([board(100) for _ in range(20_000)])
th = {k: Fr(100 - k + 1, 100 - k + 2) for k in (50, 99, 100)}
print(f"100 seats: P(last gets own seat) sim {sims[:, 99].mean():.4f} vs {float(th[100])}; passenger 99 sim {sims[:, 98].mean():.4f} vs {float(th[99]):.4f}; "
      f"passenger 50 sim {sims[:, 49].mean():.4f} vs {float(th[50]):.4f}")

# 61.110: uniforms until the sum exceeds 1.
u = tqc_rng.random((1_000_000, 20)); N = (np.cumsum(u, axis=1) <= 1).sum(1) + 1
print(f"uniforms until the sum exceeds 1: mean {N.mean():.4f} (e = {math.e:.4f}); P(N > 3) {(N > 3).mean():.4f} (1/3! = {1 / 6:.4f})")

# 61.111: n couples seated at random around a round table.
n = 5; together = []
for _ in range(100_000):
    pos = tqc_rng.permutation(2 * n)                                   # pos[p] = seat of person p; persons 2i, 2i+1 are a couple
    together.append(sum((abs(pos[2 * i] - pos[2 * i + 1]) in (1, 2 * n - 1)) for i in range(n)))
print(f"{n} couples at a round table: mean couples together {np.mean(together):.4f} (2n/(2n-1) = {2 * n / (2 * n - 1):.4f})")
```

### Sequences, martingales and random walks

**Problem 61.112 (HTH against HHT).** A fair coin is tossed until HTH or HHT appears. Which is more likely to come first? Does the pattern with the shorter expected waiting time always win such a race?

*Trap.* Inferring the race from the expected waiting times, 10 for HTH and 8 for HHT.

*Tempting answer.* HHT wins with probability $\frac{10}{18}$, or "the faster pattern wins".

*Solution.* With $A=$ HTH and $B=$ HHT, the correlations of the theory section are $A\circ A=2+8=10$, $A\circ B=2$ (the last H of HTH begins HHT), $B\circ B=8$ and $B\circ A=4$ (the last HT of HHT begins HTH). Conway's odds give $p_A:p_B=(8-4):(10-2)=1:2$, so HHT comes first with probability $\frac23$. Expected waiting times do not determine races: THTH has expected wait 20 and HTHH has 18, yet THTH comes first with probability $\frac9{14}$, because a near miss of HTHH (the prefix HTH) is itself most of THTH. The race depends on how each pattern overlaps the other, not only on how it overlaps itself.

*Check.* Laboratory D: HTH first with exact probability $\frac13$ by the exact chain and 0.3337 by simulation; THTH against HTHH $\frac9{14}$ exactly and 0.6426 simulated.

**Problem 61.113 (Penney's game).** You choose a pattern of three tosses; your opponent then chooses a different one; the pattern that appears first wins. Show that whatever you choose, your opponent can win with probability at least $\frac23$.

*Trap.* Assuming that some pattern is best, as if "beats" were transitive.

*Tempting answer.* Choose a pattern with a short waiting time, such as HHT.

*Solution.* Against a first choice $x_1x_2x_3$, the reply $\bar x_2x_1x_2$ (the complement of your middle toss, followed by your first two tosses) wins with probability $\frac78$ against HHH and TTT, $\frac34$ against HHT and TTH, and $\frac23$ against the other four, computed by Conway's odds. The relation is cyclic: HHT is beaten by THH, which is beaten by TTH, which is beaten by HTT, which is beaten by HHT. Penney (1969) introduced the game; the formula for the odds is due to Conway and is proved by the martingale argument of the theory section (Li 1980).

*Check.* Laboratory D computes the best reply to each of the eight choices with the exact chain; in every case it agrees with the rule and with the probabilities above.

**Problem 61.114 (ABRACADABRA).** A monkey types capital letters independently and uniformly from the 26-letter alphabet. What is the expected number of letters until ABRACADABRA appears?

*Trap.* Using $26^{11}$, the reciprocal of the probability per position.

*Tempting answer.* $26^{11}$.

*Solution.* By the pattern martingale, $\mathbb E[\tau]=w\circ w$. The word's suffixes that are also prefixes are ABRACADABRA (length 11), ABRA (length 4) and A (length 1), so $\mathbb E[\tau]=26^{11}+26^4+26$. The overlaps lengthen the wait: an occurrence that has just ended has used up a prefix of the next possible occurrence, so occurrences cluster, and with the same long-run frequency $26^{-11}$ per position, clustering means longer gaps before the first one. Williams (1991, exercise 10.6) uses the problem to illustrate the optional stopping theorem.

*Check.* Laboratory D compares Conway's correlation with the exact absorbing chain over the word's prefix automaton (with the unused letters lumped into one symbol), both 3,670,344,487,444,778; a simulation of the smaller case ABAB over three letters gives 90.69 against $3^4+3^2=90$.

**Problem 61.115 (three heads with a biased coin).** A coin shows heads with probability $p$. What is the expected number of tosses until three consecutive heads? Evaluate for $p=\frac35$.

*Trap.* Using $1/p^3$.

*Tempting answer.* $1/p^3=4.63$.

*Solution.* HHH overlaps itself at lengths 1, 2 and 3, so $\mathbb E[\tau]=\frac1p+\frac1{p^2}+\frac1{p^3}$, which for $p=\frac35$ is $5/3+25/9+125/27=245/27\approx9.07$ and for $p=\frac12$ is $2+4+8=14$. The state recursion over the current run length gives the same result.

*Check.* Laboratory D: 9.0741 by Conway's formula and by the exact chain, 9.098 by simulation; 14 and 14.003 for a fair coin.

**Problem 61.116 (bold against timid play).** You have 100 dollars and need 200 by the end of the night. A casino offers even-money bets that you win with probability 0.49. Should you bet one dollar at a time or everything at once?

*Trap.* Thinking that small bets reduce risk and so improve the chance of reaching a goal.

*Tempting answer.* Bet small, to stay in the game longer.

*Solution.* With bets of one dollar this is gambler's ruin with $q/p=51/49$: the probability of reaching 200 is $\frac{1-(q/p)^{100}}{1-(q/p)^{200}}=1/(1+(q/p)^{100})\approx0.018$. One bet of 100 dollars reaches the goal with probability 0.49. In an unfavourable game every bet loses a fixed fraction of its stake in expectation, so a strategy that makes the goal require fewer dollars wagered in total loses less; staying in the game longer is exactly the problem. Dubins and Savage (1965) proved that bold play is optimal for this problem with even-money subfair bets. In a favourable game the conclusion reverses.

*Check.* Laboratory D: 0.0180 exactly, 0.0187 in 20,000 simulated nights (standard error 0.001).

**Problem 61.117 (doubling after each loss).** You bet one dollar on a fair coin and double the stake after every loss, stopping at the first win, but you can afford at most 10 bets. What is the probability of finishing ahead, and what is the expected gain?

*Trap.* The strategy wins almost always, so it seems to have positive value.

*Tempting answer.* An expected gain close to one dollar.

*Solution.* You finish one dollar ahead unless all ten bets lose, which has probability $2^{-10}$ and costs $1+2+\dots+2^9=1023$ dollars. The expected gain is $(1-2^{-10})\times1-2^{-10}\times1023=0$ exactly. The stopping time is bounded by 10, so condition (i) of the optional stopping theorem holds and no strategy can change the expectation of a fair game. What the strategy changes is the shape of the outcome: frequent small wins, rare large losses.

*Check.* Laboratory D: $P(\text{win})=0.99902$, expected gain 0 exactly, simulated $+0.030$ (standard error about 0.03).

**Problem 61.118 (stop and call red).** A shuffled deck of 26 red and 26 black cards is turned over one card at a time. At any moment before the last card you may say "the next card is red", once; you win if it is. Can a strategy beat $\frac12$?

*Trap.* Waiting until more red cards than black remain looks like an edge.

*Tempting answer.* Yes, wait for a red-rich remainder.

*Solution.* Let $R_t$ be the fraction of red among the cards not yet seen after $t$ cards. Given the past, the next card is red with probability $R_t$, and $\mathbb E[R_{t+1}\mid\mathcal F_t]=R_t$: a red card lowers the fraction by exactly the amount that a black card raises it, weighted by their probabilities. So $R_t$ is a martingale, and your probability of winning when you call at the stopping time $\tau$ is $\mathbb E[R_\tau]$. The stopping time is bounded by 51, so $\mathbb E[R_\tau]=R_0=\frac12$ for every strategy. The waiting strategy does sometimes reach a red-rich remainder, but on the paths where it never does, it is forced to call at the end when black-rich remainders are common.

*Check.* Laboratory D enumerates all $\binom{12}6=924$ orders of a 6-and-6 deck for four strategies; every one wins with probability exactly $\frac12$.

**Problem 61.119 (the ballot problem).** In an election, A receives $a$ votes and B receives $b< a$, counted in random order. What is the probability that A is strictly ahead throughout the count?

*Trap.* Expecting a complicated expression, or the answer $\frac a{a+b}$.

*Tempting answer.* $\frac a{a+b}$, the chance that the first vote is for A.

*Solution.* Count the bad orders, those in which A is not always ahead. Every order that starts with a B vote is bad; there are $\binom{a+b-1}{a}$ of them. Every bad order that starts with an A vote touches a tie at some first time; reflecting the votes up to that first tie (exchanging A and B) gives an order that starts with B, and the map is a bijection between the bad orders that start with A and all orders that start with B (Bertrand's ballot theorem, with André's reflection). So the bad orders number $2\binom{a+b-1}a$, and A is always ahead with probability $1-2\binom{a+b-1}a/\binom{a+b}a=1-2b/(a+b)=(a-b)/(a+b)$.

*Check.* Laboratory D enumerates all counts for $(a,b)=(5,3)$ and $(7,2)$: $\frac14$ and $\frac59$.

**Problem 61.120 (never back at zero).** A fair $\pm1$ walk starts at 0. What is the probability that it does not return to 0 during the first $2n$ steps? Compare it with the probability of being at 0 at time $2n$.

*Trap.* Expecting "never returning" to be far rarer than "being at 0 at a fixed time".

*Tempting answer.* Something like $2^{-2n}$.

*Solution.* The two probabilities are equal: $P(S_1\ne0,\dots,S_{2n}\ne0)=P(S_{2n}=0)=\binom{2n}n2^{-2n}\approx\frac1{\sqrt{\pi n}}$. The proof uses the ballot theorem: a path that stays positive and ends at $2k>0$ has probability $\frac{2k}{2n}P(S_{2n}=2k)$, and summing over $k$ with the identity $\frac kn\binom{2n}{n+k}=\binom{2n-1}{n+k-1}-\binom{2n-1}{n+k}$ telescopes to $\frac12P(S_{2n}=0)$; doubling for negative paths gives the result (Feller 1968, chapter III). For 20 steps both equal 0.176: a fair walk avoids zero for 20 steps about one time in six.

*Check.* Laboratory D counts paths exactly: 0.24609 for 10 steps and 0.17620 for 20, equal to $\binom{2n}n4^{-n}$.

**Problem 61.121 (Pólya's urn).** An urn holds one red and one black ball. Draw a ball, return it with another of the same colour, and repeat. What is the probability that the fourth draw is red given that the first three were red? What is the distribution of the fraction of red balls after many draws?

*Trap.* Treating draws as independent with an unknown fixed probability, or as having a fraction that converges to $\frac12$.

*Tempting answers.* $\frac12$ (draws "should" balance), or the current fraction $\frac45$ but for a wrong reason.

*Solution.* After three red draws the urn holds 4 red and 1 black, so the next draw is red with probability $\frac45$. The draws are exchangeable: the probability of any sequence with $k$ reds in $n$ draws is $\frac{k!(n-k)!}{(n+1)!}$, which is exactly the probability under a coin whose bias $p$ is uniform on $[0,1]$. By de Finetti's theorem the urn is that mixture, the fraction of red converges to a uniform random limit (not to $\frac12$), and the predictive rule is Laplace's rule of succession, $\frac{k+1}{n+2}$. Exchangeable is not independent: each red draw makes the next red draw more likely.

*Check.* Laboratory D: 0.7980 against 0.8; after 100 draws the red fraction falls in each fifth of $[0,1]$ with frequencies 0.198, 0.196, 0.214, 0.193, 0.198.

```python
# Trick-question laboratory D: sequences, martingales, random walks. Uses pattern_corr() and exact_race()
# from the pattern-martingale laboratory of the theory section.
from fractions import Fraction as Fr
import numpy as np, itertools, math
tqd_rng = np.random.default_rng(6140)
coin = {"H": Fr(1, 2), "T": Fr(1, 2)}

def race_sim(a, b, N=100_000, length=200):
    toss = np.where(tqd_rng.random((N, length)) < 0.5, "H", "T")
    s = ["".join(r) for r in toss]; ia = np.array([x.find(a) for x in s]); ib = np.array([x.find(b) for x in s])
    assert (ia >= 0).all() and (ib >= 0).all()
    return np.mean(ia + len(a) < ib + len(b))

# 61.112: HTH against HHT, and a pair where the pattern with the longer wait wins the race.
w, first = exact_race(["HTH", "HHT"], coin)
print(f"HTH vs HHT: P(HTH first) exact {first['HTH']} (simulated {race_sim('HTH', 'HHT'):.4f}); waits {pattern_corr('HTH', 'HTH', coin)} and {pattern_corr('HHT', 'HHT', coin)}")
a, b = "THTH", "HTHH"; f = exact_race([a, b], coin)[1]
print(f"{a} (wait {pattern_corr(a, a, coin)}) beats {b} (wait {pattern_corr(b, b, coin)}) with probability {f[a]} (simulated {race_sim(a, b):.4f})")

# 61.113: Penney's game; best reply to each first choice.
triples = ["".join(x) for x in itertools.product("HT", repeat=3)]
for a in triples:
    best = max((exact_race([a, b], coin)[1][b], b) for b in triples if b != a)
    rule = ("T" if a[1] == "H" else "H") + a[:2]
    print(f"first player {a}: best reply {best[1]} wins with {best[0]} (rule: {rule})")

# 61.114: ABRACADABRA by Conway's formula and by the exact chain (26 equally likely letters).
letters = {c: Fr(1, 26) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
small = {c: letters[c] for c in "ABRCD"}; small["*"] = Fr(21, 26)     # lump the 21 unused letters into one symbol
print(f"ABRACADABRA: Conway {pattern_corr('ABRACADABRA', 'ABRACADABRA', letters)}, exact chain {exact_race(['ABRACADABRA'], small)[0]}, "
      f"26^11 + 26^4 + 26 = {26 ** 11 + 26 ** 4 + 26}")
tern = {"A": Fr(1, 3), "B": Fr(1, 3), "C": Fr(1, 3)}
sim = []
for _ in range(20_000):
    s = ""
    while not s.endswith("ABAB"): s += "ABC"[tqd_rng.integers(3)]
    sim.append(len(s))
print(f"ABAB over three letters: Conway {pattern_corr('ABAB', 'ABAB', tern)} (3^4 + 3^2), simulated {np.mean(sim):.2f}")

# 61.115: HHH with a biased coin.
for p in (Fr(1, 2), Fr(3, 5)):
    bias = {"H": p, "T": 1 - p}
    heads = tqd_rng.random((200_000, 400)) < float(p)
    trip = heads[:, :-2] & heads[:, 1:-1] & heads[:, 2:]; assert trip.any(1).all()
    sims = trip.argmax(1) + 3
    print(f"HHH with P(H) = {p}: Conway {float(pattern_corr('HHH', 'HHH', bias)):.4f}, exact chain {float(exact_race(['HHH'], bias)[0]):.4f}, simulated {np.mean(sims):.3f}")

# 61.116: bold against timid play, p = 0.49, from 100 to 200.
p, q = 0.49, 0.51
timid = (1 - (q / p) ** 100) / (1 - (q / p) ** 200)
pos = np.full(20_000, 100); alive = np.ones(20_000, bool)
while alive.any():
    pos[alive] += np.where(tqd_rng.random(alive.sum()) < p, 1, -1); alive = (pos > 0) & (pos < 200)
print(f"timid play: P(reach 200) exact {timid:.4f}, simulated {(pos == 200).mean():.4f}; bold play {p}")

# 61.117: doubling after each loss, at most k bets.
k = 10
pw = 1 - Fr(1, 2 ** k); ev = pw * 1 - Fr(1, 2 ** k) * (2 ** k - 1)
all_lost = (tqd_rng.random((1_000_000, k)) < 0.5).all(1); gain = np.where(all_lost, -(2 ** k - 1), 1)
print(f"doubling, k = {k}: P(win 1) = {float(pw):.5f}, expected gain exact {ev}, simulated {gain.mean():+.4f}")

# 61.118: a deck of r red and b black; stop at any time and bet that the next card is red.
def win_prob(r, b, rule):
    total = Fr(0); count = 0
    for reds in itertools.combinations(range(r + b), r):
        d = [1 if i in reds else 0 for i in range(r + b)]; rr, bb = r, b
        for i in range(r + b):
            if i == r + b - 1 or rule(rr, bb, i): total += d[i]; break
            rr -= d[i]; bb -= 1 - d[i]
        count += 1
    return total / count
rules = {"call at once": lambda rr, bb, i: True, "wait until reds lead": lambda rr, bb, i: rr > bb,
         "wait until reds lead by 2": lambda rr, bb, i: rr >= bb + 2, "wait for the last card": lambda rr, bb, i: False}
print("red-card game, 6 red and 6 black:", {k_: str(win_prob(6, 6, f)) for k_, f in rules.items()})

# 61.119: the ballot problem.
for a, b in [(5, 3), (7, 2)]:
    good = total = 0
    for pos_b in itertools.combinations(range(a + b), b):
        s = 0; ok = True
        for i in range(a + b):
            s += -1 if i in pos_b else 1
            if s <= 0: ok = False; break
        good += ok; total += 1
    print(f"ballot a = {a}, b = {b}: P(A always ahead) = {Fr(good, total)} vs (a-b)/(a+b) = {Fr(a - b, a + b)}")

# 61.120: never back at zero during 2n steps, by exact path counting.
def never_zero(two_n):
    counts = {0: 1}
    for step in range(two_n):
        new = {}
        for x, c in counts.items():
            for d in (-1, 1):
                if x + d != 0: new[x + d] = new.get(x + d, 0) + c
        counts = new
    return Fr(sum(counts.values()), 2 ** two_n)
for n in (5, 10):
    print(f"2n = {2 * n}: P(no return to 0) = {float(never_zero(2 * n)):.5f}, P(S_2n = 0) = {math.comb(2 * n, n) / 4 ** n:.5f}")

# 61.121: Polya's urn and Laplace's rule.
draws = np.zeros(20_000); reds_first3 = np.zeros(200_000, bool); next_red = np.zeros(200_000, bool)
for t in range(200_000):
    r, b = 1, 1; seq = []
    for i in range(4):
        red = tqd_rng.random() < r / (r + b); seq.append(red); r += red; b += 1 - red
    reds_first3[t] = all(seq[:3]); next_red[t] = seq[3]
    if t < 20_000:
        for i in range(96): red = tqd_rng.random() < r / (r + b); r += red; b += 1 - red
        draws[t] = r / (r + b)
hist = np.histogram(draws, bins=5, range=(0, 1))[0] / 20_000
print(f"Polya urn: P(4th red | first 3 red) simulated {next_red[reds_first3].mean():.4f}, Laplace (3+1)/(3+2) = 0.8; "
      f"fraction red after 100 draws, histogram over fifths: {np.round(hist, 3)}")
```

### Geometric probability

**Problem 61.122 (points in a semicircle).** Throw $n$ independent uniform points on a circle. What is the probability that they all lie in some semicircle? What is the probability that the triangle formed by three random points contains the centre?

*Trap.* Fixing one semicircle in advance, or counting the events that all points lie in the semicircle starting at point $i$ as if they overlapped.

*Tempting answer.* $2^{-(n-1)}$, the probability for one fixed semicircle starting at a point.

*Solution.* Let $E_i$ be the event that all other points lie in the semicircle that starts at point $i$ and runs clockwise. $P(E_i)=2^{-(n-1)}$. If all points lie in some semicircle, exactly one point is the clockwise-first of them, so the events $E_i$ are disjoint (up to probability zero) and their union is the event asked for: $P=n/2^{n-1}$, which is $\frac34$ for three points and $\frac12$ for four. A triangle on three points contains the centre exactly when the points do not lie in a semicircle: $1-\frac34=\frac14$. The same answer gives the probability that a random triangle inscribed in a circle is acute.

*Check.* Laboratory E: 0.7494, 0.4995, 0.3125 for $n=3,4,5$, and 0.2504 for the triangle.

**Problem 61.123 (more broken sticks).** A unit stick is broken at a uniform point. (a) Then a randomly chosen one of the two pieces (each with probability $\frac12$) is broken at a uniform point. What is the probability that the three pieces form a triangle? (b) If instead the stick is broken at $n-1$ independent uniform points, what is the probability that the $n$ pieces form a polygon?

*Trap.* Chapter 63, Q1, gives $\frac14$ for two independent breaks and $2\ln2-1$ for breaking the longer piece; neither applies to (a).

*Tempting answer.* $\frac14$ in (a).

*Solution.* (a) If the shorter piece is broken, the longer piece exceeds $\frac12$ and no triangle is possible. If the longer piece $L$ is broken at a uniform point, the probability computed in Q1 is $2\ln2-1$. So the answer is $\frac12(2\ln2-1)\approx0.193$. (b) Pieces form a polygon exactly when no piece reaches half the length. The pieces are the spacings of $n-1$ uniform points, and joining the two ends of the stick into a circle turns them into the $n$ arcs cut by $n$ uniform points (the joint is one more uniform point, by rotation invariance), so by Problem 61.122 $P(\text{some piece}\ge\frac12)=n/2^{n-1}$, so $P(\text{polygon})=1-n/2^{n-1}$: $\frac14$ for a triangle, $\frac12$ for a quadrilateral.

*Check.* Laboratory E: 0.1925 against 0.1931 for (a), 0.5003 and 0.6877 for four and five pieces.

**Problem 61.124 (a fourth protocol for Bertrand's chord).** Choose a uniform point in the unit disk and draw the chord through it in a uniformly random direction. What is the probability that the chord is longer than the side of the inscribed equilateral triangle?

*Trap.* Believing that one of the three textbook answers of Problem 61.19 must apply.

*Tempting answer.* $\frac14$, by confusing the random point on the chord with the chord's midpoint.

*Solution.* The chord is long when its distance from the centre is below $\frac12$. A point at distance $r$ with a direction at angle $\phi$ to the radius gives a chord at distance $r\vert\sin\phi\vert$. Points within $\frac12$ of the centre (probability $\frac14$) always give long chords; for $r>\frac12$ the chord is long when $\vert\sin\phi\vert< \frac1{2r}$, probability $\frac2\pi\arcsin\frac1{2r}$. The radius has density $2r$, so

```math
P=\frac14+\int_{1/2}^12r\frac2\pi\arcsin\frac1{2r}dr=\frac14+\frac2\pi\Big[r^2\arcsin\frac1{2r}+\frac14\sqrt{4r^2-1}\Big]_{1/2}^1=\frac13+\frac{\sqrt3}{2\pi}\approx0.609,
```

where the antiderivative comes from integrating by parts. A fourth "natural" protocol gives a fourth answer; the point of Bertrand's paradox is that "random chord" names no distribution.

*Check.* Laboratory E: 0.6090 against 0.6090.

**Problem 61.125 (meeting in an hour).** Two people arrive independently at uniform times within an hour, and each waits 15 minutes for the other. What is the probability that they meet?

*Trap.* Adding the two 15-minute windows to get $\frac12$.

*Tempting answer.* $\frac{30}{60}=\frac12$.

*Solution.* In the square $[0,60]^2$, they meet when $\vert x-y\vert\le15$. The complement is two right triangles with legs 45, of total area $45^2$, so $P=1-(45/60)^2=\frac7{16}\approx0.4375$. The windows near the ends of the hour are cut off, which is what the tempting answer misses.

*Check.* Laboratory E: 0.4384.

**Problem 61.126 (Buffon's needle and noodle).** A floor has parallel lines a distance $d$ apart. A needle of length $\ell\le d$ is dropped at random. What is the probability that it crosses a line? If instead a rigid wire of any shape and total length $L$ is dropped, what is the expected number of crossings?

*Trap.* Solving the needle problem by an integral and then trying the same integral for a curve.

*Tempting answer.* For a curved wire, "it depends on the shape".

*Solution.* For the needle, let $y$ be the distance from its centre to the nearest line, uniform on $[0,d/2]$, and $\theta$ its angle, uniform on $[0,\pi]$; it crosses when $y\le\frac\ell2\sin\theta$, so $P=\frac2{d\pi}\int_0^\pi\frac\ell2\sin\theta d\theta=\frac{2\ell}{\pi d}$. For a wire, cut it into many short straight pieces; by linearity of expectation the expected number of crossings is the sum over pieces, and each piece contributes in proportion to its length, so the expected number of crossings is $cL$ for a constant $c$ independent of the shape. A circle of diameter $d$ always crosses exactly twice and has $L=\pi d$, which fixes $c=\frac2{\pi d}$. So the expected number of crossings is $2L/(\pi d)$ for any shape, the "Buffon's noodle" argument; for a needle the number of crossings is 0 or 1 and its expectation is the needle probability.

*Check.* Laboratory E: needle 0.6365 against $\frac2\pi=0.6366$; a random seven-segment polyline of total length 7 crosses 4.4584 times on average against $\frac{14}\pi=4.4563$.

**Problem 61.127 (random quadratics).** If $B$ and $C$ are independent uniform numbers on $[0,1]$, what is the probability that $x^2+Bx+C=0$ has real roots?

*Trap.* None in the computation; the trap is the speed of the estimate.

*Tempting answer.* A guess near $\frac14$ or $\frac12$.

*Solution.* Real roots need $B^2\ge4C$, so $P=\int_0^1\frac{b^2}4db=\frac1{12}$.

*Check.* Laboratory E: 0.0835.

```python
# Trick-question laboratory E: geometric probability.
import numpy as np, math
tqe_rng = np.random.default_rng(6150)
N = 1_000_000

# 61.122: n points on a circle in a common semicircle; a random triangle containing the centre.
for n in (3, 4, 5):
    u = np.sort(tqe_rng.random((N, n)), axis=1)
    gaps = np.diff(np.concatenate([u, u[:, :1] + 1], axis=1), axis=1)
    print(f"n = {n}: P(all in a semicircle) simulated {(gaps.max(1) >= .5).mean():.4f}, n/2^(n-1) = {n / 2 ** (n - 1):.4f}")
ang = tqe_rng.random((N, 3)) * 2 * np.pi; pts = np.stack([np.cos(ang), np.sin(ang)], -1)
def cross(a, b): return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
s = [cross(pts[:, (i + 1) % 3] - pts[:, i], -pts[:, i]) for i in range(3)]
inside = ((s[0] > 0) & (s[1] > 0) & (s[2] > 0)) | ((s[0] < 0) & (s[1] < 0) & (s[2] < 0))
print(f"triangle on 3 random circle points contains the centre: {inside.mean():.4f} (1/4)")

# 61.123: stick-breaking variants.
u, v = tqe_rng.random(N), tqe_rng.random(N)
def triangle(a, b, c): return (a < .5) & (b < .5) & (c < .5)
long_piece = np.maximum(u, 1 - u); short_piece = 1 - long_piece
print(f"break the longer piece: {triangle(long_piece * v, long_piece * (1 - v), short_piece).mean():.4f} (2 ln 2 - 1 = {2 * math.log(2) - 1:.4f})")
piece = np.where(tqe_rng.random(N) < .5, long_piece, short_piece); rest = 1 - piece
print(f"break a random piece: {triangle(piece * v, piece * (1 - v), rest).mean():.4f} ((2 ln 2 - 1)/2 = {(2 * math.log(2) - 1) / 2:.4f})")
for n in (4, 5):
    cuts = np.sort(tqe_rng.random((N, n - 1)), axis=1)
    pieces = np.diff(np.concatenate([np.zeros((N, 1)), cuts, np.ones((N, 1))], axis=1), axis=1)
    print(f"{n} pieces form a polygon: {(pieces.max(1) < .5).mean():.4f} (1 - n/2^(n-1) = {1 - n / 2 ** (n - 1):.4f})")

# 61.124: a chord through a uniform point of the unit disk in a uniform direction.
r = np.sqrt(tqe_rng.random(N)); phi = tqe_rng.random(N) * np.pi
dist = r * np.abs(np.sin(phi))                                   # distance from the centre to the chord
print(f"Bertrand, fourth protocol: P(chord > sqrt 3) {(dist < .5).mean():.4f} (1/3 + sqrt(3)/(2 pi) = {1 / 3 + math.sqrt(3) / (2 * math.pi):.4f})")

# 61.125: two people arrive uniformly in an hour and wait 15 minutes.
x, y = tqe_rng.random(N) * 60, tqe_rng.random(N) * 60
print(f"meeting: {(np.abs(x - y) <= 15).mean():.4f} (7/16 = {7 / 16:.4f})")

# 61.126: Buffon's needle (length 1, lines 1 apart) and a noodle; crossings per unit length are 2/(pi d).
centre = tqe_rng.random(N); theta = tqe_rng.random(N) * np.pi
crosses = np.floor(centre - .5 * np.sin(theta)) != np.floor(centre + .5 * np.sin(theta))
print(f"needle: P(cross) {crosses.mean():.4f} (2/pi = {2 / math.pi:.4f})")
ys = [tqe_rng.random(200_000)]                                   # random polyline of 7 unit segments, random offset and angles
for _ in range(7): ys.append(ys[-1] + np.sin(tqe_rng.random(200_000) * 2 * np.pi))
noodle = np.abs(np.diff(np.floor(np.stack(ys, 1)), axis=1)).sum(1)
print(f"noodle of total length 7: mean crossings {noodle.mean():.4f} (2*7/pi = {14 / math.pi:.4f})")
yc = tqe_rng.random(N)                                           # circle of diameter 1 centred at height yc
print(f"circle of diameter 1: crossings per throw {np.unique(2 * (np.floor(yc + .5) - np.floor(yc - .5)))} (2L/(pi d) = 2)")

# 61.127: real roots of x^2 + Bx + C with B, C uniform on [0, 1].
B, C = tqe_rng.random(N), tqe_rng.random(N)
print(f"real roots: {(B ** 2 >= 4 * C).mean():.4f} (1/12 = {1 / 12:.4f})")
```

### Paradoxes whose resolution needs care

**Problem 61.128 (two envelopes).** One envelope holds twice as much as the other; you are handed one at random. "If mine holds $x$, the other holds $2x$ or $x/2$ with equal probability, so its expected value is $1.25x$ and I should switch." What is wrong? Does the argument become right if you open your envelope first?

*Trap.* The step "with equal probability, whatever $x$ is" sounds like symmetry but is a claim about a prior that cannot exist.

*Tempting answer.* "Switching is good", or "the argument is fine, so the problem is meaningless".

*Solution.* Let the smaller amount $S$ have a prior distribution. Given that you see $x$, you hold the smaller envelope with probability $\frac{P(S=x)}{P(S=x)+P(S=x/2)}$, which equals $\frac12$ for every $x$ only if $P(S=x)=P(S=x/2)$ for all $x$, impossible for a proper distribution (it would put equal mass on $1,2,4,8,\dots$). Unopened, the two envelopes are exchangeable and switching changes nothing. Opened, the right decision depends on the prior. With $S=2^k$ and $k$ uniform on $0,\dots,9$, you should switch when you see anything below 1024 (gain factor $\frac54$, or 2 at the bottom) and keep 1024 (factor $\frac12$). The deeper version uses a proper but heavy-tailed prior, $P(S=2^k)=\frac13(\frac23)^k$: then the posterior after seeing $x=2^m$, $m\ge1$, gives $\mathbb E[\text{other}\mid x]=\frac{11}{10}x>x$ for every $x$, so you should switch whatever you see. There is no contradiction, because $\mathbb E[S]=\sum_k\frac13(\frac43)^k=\infty$: "the other envelope is better in expectation than mine, conditionally on every value" is possible only when both expectations are infinite (Broome 1995 gives this example; Chalmers 2002 discusses the general point).

*Check.* Laboratory F computes the exact switching factors: 2, 11/10, 11/10, and so on for the heavy-tailed prior, and 2, 5/4, …, 5/4, 1/2 for the bounded one; in simulation, always keeping and always switching give the same mean (153.48 and 153.53), and switching except at 1024 gives 179.10.

**Problem 61.129 (Sleeping Beauty).** Beauty is put to sleep on Sunday; a fair coin is tossed. On heads she is woken on Monday only; on tails, on Monday and Tuesday, with her memory of the Monday waking erased. On each waking she is asked her credence that the coin landed heads. Halfers say $\frac12$; thirders say $\frac13$. Who is right?

*Trap.* Treating the question as having one obviously correct answer, or as a matter of opinion.

*Tempting answer.* Either number, stated with confidence.

*Solution.* The debate began with Elga (2000), who argued for $\frac13$, and Lewis (2001), who argued for $\frac12$, and has continued in the philosophy literature since; it is not settled. What can be settled is which number answers which operational question, by the scoring argument of the theory section. If each waking's answer is scored with a proper scoring rule and the scores are added, the expected Brier loss is $\frac12(1-q)^2+\frac12\cdot2q^2$, minimized at $q=\frac13$; the logarithmic loss gives the same. If only one answer per experiment counts (for example, the Monday answer, or an average of her answers), the loss is $\frac12(1-q)^2+\frac12q^2$, minimized at $q=\frac12$. Equivalently, one third of all wakings happen after heads, and one half of all experiments have heads. A bet offered at each waking at fair odds favours the thirder price; a bet settled once per experiment favours the halfer price. An interview answer should state both, say which scoring or betting protocol each serves, and note that the philosophical question, which credence is *rational* for a self-locating agent, is still disputed.

*Check.* Laboratory F: grid minimization gives 0.3333 per waking and 0.5000 per experiment, and simulation of $10^6$ experiments gives 0.3331 of wakings and 0.4998 of experiments under heads.

**Problem 61.130 (St Petersburg with a real bank).** In the St Petersburg game (Problem 61.41) you are paid $2^k$ if the first head comes on toss $k$. If the casino can pay at most 1,000,000 dollars, what is a fair entry price?

*Trap.* Infinite expectation suggests a large price; the cap removes almost all of it.

*Tempting answer.* Something in the thousands.

*Solution.* With a bank $W$ and $2^m\le W<2^{m+1}$, outcomes $k\le m$ contribute 1 each and the remaining probability $2^{-m}$ pays $W$: the value is $m+W2^{-m}$. For $W=10^6$, $m=19$ and the value is $19+10^6/524288\approx20.91$; for $W=2^{20}$ it is exactly 21; even $W=10^9$ gives only 30.86. Each doubling of the bank adds one dollar. The paradox needs both infinite expectation and an unbounded payer.

*Check.* Laboratory F computes 21.000, 20.907 and 30.863; a simulation of $2\times10^6$ games with the $10^6$ cap gives 20.53, consistent with its standard error of about 1.2, which is large because rare capped wins carry much of the value.

**Problem 61.131 (when Simpson cannot happen).** Treatment A has a higher success rate than B within each of two groups. Is it possible for A to have a lower rate overall if both treatments were given to the same number of patients in each group?

*Trap.* Having learned that Simpson reversals are possible (Problem 61.22), believing they are possible in every design.

*Tempting answer.* Yes.

*Solution.* No. If both arms have $n_1$ patients in group 1 and $n_2$ in group 2, each arm's overall rate is $\frac{n_1r_1+n_2r_2}{n_1+n_2}$ with the same weights, so $r^A_1>r^B_1$ and $r^A_2>r^B_2$ imply that A's weighted average exceeds B's. Reversal needs the arms to weight the groups differently, which is why randomization (equal expected weights) and stratified analysis protect against it, and why reversals are a sign of confounded allocation.

*Check.* Laboratory F draws 100,000 random tables: 2,087 reversals when group sizes differ between arms, 0 when they are equal.

**Problem 61.132 (streaks in short sequences).** Toss a fair coin four times. Among the tosses that immediately follow a head, compute the proportion of heads, and average this proportion over all sequences in which it is defined. Is the average $\frac12$?

*Trap.* Each toss is fair and independent, so any proportion of heads should average $\frac12$.

*Tempting answer.* $\frac12$.

*Solution.* Enumerate the 16 sequences. Fourteen have a head among the first three tosses, so the proportion is defined; averaging the 14 proportions gives $\frac{17}{42}\approx0.405$. The bias arises because the averaging is per sequence: a sequence with a long run of heads contributes many head-after-head instances but counts once, while sequences in which a head is followed by a tail contribute their low proportions with equal weight. Pooling all head-after-head instances across sequences gives exactly $\frac12$; averaging per sequence does not. Miller and Sanjurjo (2018, *Econometrica*) showed that this selection bias affects the classic studies of the "hot hand" in basketball, whose per-player streak statistics were compared with $\frac12$; after correcting the benchmark, those data show evidence of a hot hand. The same bias affects any per-unit average of a ratio whose denominator depends on the data.

*Check.* Laboratory F enumerates $n=3$ ($\frac5{12}$), $n=4$ ($\frac{17}{42}$) and $n=10$ (0.4454), and simulates $n=100$: per-sequence average 0.4950, pooled 0.5001.

```python
# Trick-question laboratory F: paradoxes whose resolution needs care.
from fractions import Fraction as Fr
import numpy as np, itertools
tqf_rng = np.random.default_rng(6160)

# 61.128: two envelopes. Smaller amount 2^k with prior pk.
def switch_gain(m, pk):
    """E[other | you see 2^m] / 2^m, from the posterior over 'you hold the smaller' and 'you hold the larger'."""
    w_small = pk(m) / 2; w_large = pk(m - 1) / 2 if m >= 1 else 0
    return (w_small * 2 + w_large * Fr(1, 2)) / (w_small + w_large)
heavy = lambda k: Fr(1, 3) * Fr(2, 3) ** k
print("heavy-tailed prior, E[other]/seen for seen = 1, 2, 4, 8, 1024:", [str(switch_gain(m, heavy)) for m in (0, 1, 2, 3, 10)])
bounded = lambda k: Fr(1, 10) if 0 <= k < 10 else Fr(0)
print("uniform prior on k = 0..9, seen = 1, 2, 32, 512, 1024:", [str(switch_gain(m, bounded)) for m in (0, 1, 5, 9, 10)])
k = tqf_rng.choice(10, 1_000_000); small = 2.0 ** k; you_small = tqf_rng.random(1_000_000) < .5
seen = np.where(you_small, small, 2 * small); other = np.where(you_small, 2 * small, small)
print(f"bounded prior, simulated: always keep {seen.mean():.2f}, always switch {other.mean():.2f}, "
      f"switch unless you see 1024 {np.where(seen == 1024, seen, other).mean():.2f}")

# 61.129: Sleeping Beauty. Brier loss summed per waking versus counted once per experiment.
q = np.linspace(0, 1, 100_001)
per_waking = .5 * (1 - q) ** 2 + .5 * 2 * q ** 2               # heads: one waking; tails: two
per_experiment = .5 * (1 - q) ** 2 + .5 * q ** 2
log_waking = -(.5 * np.log(q[1:-1]) + .5 * 2 * np.log(1 - q[1:-1]))
heads = tqf_rng.random(1_000_000) < .5
print(f"optimal credence in heads: Brier per waking {q[per_waking.argmin()]:.4f}, log per waking {q[1:-1][log_waking.argmin()]:.4f}, "
      f"Brier per experiment {q[per_experiment.argmin()]:.4f}; simulated share of wakings under heads "
      f"{heads.sum() / np.where(heads, 1, 2).sum():.4f}, share of experiments {heads.mean():.4f}")

# 61.130: St Petersburg with a finite bank.
def capped_value(W):
    total = Fr(0); k = 1
    while 2 ** k <= W: total += 1; k += 1
    return total + Fr(W, 2 ** (k - 1))                            # every later outcome pays W; total probability 2^-(k-1)
for W in (2 ** 20, 10 ** 6, 10 ** 9):
    print(f"bank {W:>13,}: fair price {float(capped_value(W)):.3f}")
pay = np.minimum(2.0 ** tqf_rng.geometric(.5, 2_000_000), 1e6)
print(f"simulated, bank 10^6: {pay.mean():.3f} (standard error {pay.std() / np.sqrt(len(pay)):.3f})")

# 61.131: Simpson reversals with and without equal group sizes in the two arms.
def reversal(nA, nB, sA, sB):
    rA, rB = sA / nA, sB / nB
    within = (rA > rB).all() or (rA < rB).all()
    pooled = np.sign(sA.sum() / nA.sum() - sB.sum() / nB.sum())
    return within and np.sign(rA[0] - rB[0]) == -pooled
found_unequal = found_equal = 0
for _ in range(100_000):
    nA = tqf_rng.integers(1, 100, 2); nB = tqf_rng.integers(1, 100, 2)
    sA = tqf_rng.binomial(nA, tqf_rng.random(2)); sB = tqf_rng.binomial(nB, tqf_rng.random(2))
    found_unequal += reversal(nA, nB, sA, sB)
    found_equal += reversal(nA, nA, sA, tqf_rng.binomial(nA, tqf_rng.random(2)))
print(f"random 2x2 tables: reversals with unequal group sizes {found_unequal} of 100000, with equal group sizes in both arms {found_equal}")

# 61.132: the streak-selection bias. Average over sequences of the share of heads that follow a head.
for n in (3, 4, 10):
    vals = []
    for seq in itertools.product((0, 1), repeat=n):
        after = [seq[i + 1] for i in range(n - 1) if seq[i] == 1]
        if after: vals.append(Fr(sum(after), len(after)))
    avg = sum(vals) / len(vals)
    print(f"n = {n:2d}: expected per-sequence share {avg if n < 10 else ''} = {float(avg):.4f} over {len(vals)} sequences")
x = tqf_rng.random((200_000, 100)) < .5
num = (x[:, :-1] & x[:, 1:]).sum(1); den = x[:, :-1].sum(1)
print(f"n = 100, simulated per-sequence share {np.mean(num[den > 0] / den[den > 0]):.4f}; pooled share {num.sum() / den.sum():.4f}")
```

### Quick estimates, games and fair prices

**Problem 61.133 (de Méré's bets).** Is it favourable to bet even money on at least one six in four rolls of a die? On at least one double six in 24 rolls of two dice?

*Trap.* The "rule of proportion": four rolls for a 1-in-6 event should match 24 rolls for a 1-in-36 event.

*Tempting answer.* Both are favourable, by the same proportion.

*Solution.* $1-(\frac56)^4=0.518$, favourable; $1-(\frac{35}{36})^{24}=0.491$, unfavourable. For an event of probability $p$, the break-even number of trials solves $(1-p)^n=\frac12$, so $n=\ln2/(-\ln(1-p))\approx\ln2/p$ for small $p$, which is $3.80$ for $p=\frac16$ and $24.6$ for $p=\frac1{36}$. The proportion $24/36=4/6$ matches, but the break-even numbers do not scale in proportion when $p$ is not small: $-\ln(1-p)$ exceeds $p$ by more for $p=\frac16$.

*Check.* Laboratory G: 0.5177 and 0.4914; break-even 3.80 and 24.61 rolls exactly.

**Problem 61.134 (the price of a product).** Fair prices: game 1 pays the product of two independent dice; game 2 pays the square of one die. Which is worth more, and by how much?

*Trap.* "Two dice multiplied" and "one die squared" sound like the same game.

*Tempting answer.* Both are worth $3.5^2=12.25$.

*Solution.* By independence, $\mathbb E[XY]=\mathbb E[X]\mathbb E[Y]=12.25$. But $\mathbb E[X^2]=\frac{91}6\approx15.17$. The difference is $\mathrm{Var}(X)=\frac{35}{12}$, the cost of perfect correlation between the two factors.

*Check.* Laboratory G: $\frac{49}4$, $\frac{91}6$ and $\frac{35}{12}$ exactly.

**Problem 61.135 (the best of three dice).** What is a fair price for receiving the largest of three dice?

*Trap.* Averaging the order statistics of a continuous uniform, or guessing "about 5".

*Tempting answer.* $\frac34\times6=4.5$, from the continuous analogue.

*Solution.* $\mathbb E[M]=\sum_jP(M\ge j)=\sum_j(1-((j-1)/6)^3)=6-(1+8+27+64+125)/216=119/24\approx4.958$. The tail-sum formula is the quick route; discreteness matters (the continuous analogue on $[0.5,6.5]$ gives 5.0).

*Check.* Laboratory G: $\frac{161}{36}$, $\frac{119}{24}$ and $\frac{6797}{1296}$ for two, three and four dice, by enumeration and by the tail sum.

**Problem 61.136 (roll until you stop, a 1 wipes you out).** You roll a die repeatedly and add the faces to a running total, and may stop at any time and keep the total; but if you roll a 1, the game ends and you get nothing. What policy maximizes the expected payout, and what is it worth?

*Trap.* Using the expected value of one roll (3.5) without the loss, or never stopping because each roll has positive expected face value.

*Tempting answer.* Keep rolling while the expected face (3.5) is positive.

*Solution.* With total $s$, one more roll changes the expected payout by $\frac56\times4-\frac16s$ (the five non-1 faces average 4, and a 1 loses $s$), which is positive when $s<20$. The *one-step look-ahead* rule, stop as soon as stopping is at least as good as one more roll, therefore stops at the first total of 20 or more. That rule is optimal because the problem is *monotone*: once the one-step gain is negative (total at least 20), it stays negative whatever happens next, since the total only grows. This is the standard sufficient condition for the one-step look-ahead rule (Chow, Robbins and Siegmund 1971). Backward induction over totals gives the same policy and a value of 8.14 from a total of 0.

*Check.* Laboratory G solves the dynamic program over totals up to 200: value 8.1418, continue exactly for totals 1 to 19, indifferent at 20. Simulating the threshold rules 15, 20 and 25 gives 7.84, 8.15 and 8.00 (standard error about 0.015).

**Problem 61.137 (offers with known values).** You will see up to $n$ independent uniform $[0,1]$ offers, one at a time, and must accept or reject each immediately; you keep the accepted one (or the last). What is the optimal policy and its value for $n=3$?

*Trap.* Applying the secretary rule (Problem 61.44), which is for ranks without values.

*Tempting answer.* Reject the first $n/e$ offers, then take the best so far.

*Solution.* Here values are observed, so compare each offer with the value of continuing. With $v_m$ the value when $m$ offers remain, $v_1=\frac12$ and $v_{m+1}=\mathbb E[\max(U,v_m)]=\frac{1+v_m^2}2$. So $v_2=\frac58$, $v_3=\frac{89}{128}\approx0.695$: accept the first offer if it exceeds $\frac58$, the second if it exceeds $\frac12$. The value approaches 1 as $n$ grows (0.861 at $n=10$), unlike the secretary problem's $\frac1e$; full information about values changes the problem.

*Check.* Laboratory G: the recursion gives 0.5, 0.625, 0.6953, 0.7751, 0.8611 for $n=1,2,3,5,10$; simulating the $n=3$ thresholds gives 0.6952.

**Problem 61.138 (the red–black card game).** A deck has $r$ red and $b$ black cards. You turn cards one at a time, gaining one dollar per red card and losing one per black card, and may stop at any time. What is the game worth with 2 red and 2 black? With 26 and 26?

*Trap.* With equal numbers, the final total is zero and each card is fair, so the game seems worthless.

*Tempting answer.* 0.

*Solution.* The option to stop is valuable: stop when ahead, continue when behind, since a deficit is always recovered if you draw to the end. Backward induction, $V(r,b)=\max\big(0,\frac r{r+b}(1+V(r-1,b))+\frac b{r+b}(-1+V(r,b-1))\big)$ with $V(r,0)=r$ and $V(0,b)=0$, gives $V(1,1)=\frac12$, $V(2,2)=\frac23$, $V(3,3)=\frac{17}{20}$ and $V(26,26)\approx2.62$. Here the state is the remaining deck, not the running total, because the future depends only on what is left.

*Check.* Laboratory G computes these values with exact fractions.

**Problem 61.139 (first head wins).** Two players toss a coin in turn; the first to toss heads wins. What is the probability that the first player wins? With a die, where the first six wins?

*Trap.* Saying $\frac12$, as for a fair game.

*Tempting answer.* $\frac12$.

*Solution.* Let $P$ be the first player's probability. Either he wins at once, or both miss and the game restarts: $P=p+(1-p)^2P$, so $P=\frac p{1-(1-p)^2}=\frac1{2-p}$. For a coin, $\frac23$; for a die, $\frac6{11}\approx0.545$. Moving first is an advantage that shrinks as success becomes rarer.

*Check.* Laboratory G: $\frac23$ and $\frac6{11}$ exactly; the first six fell on an odd roll in 0.5459 of $10^6$ simulated games.

```python
# Trick-question laboratory G: quick estimates, dice games, stopping and fair prices.
from fractions import Fraction as Fr
import numpy as np, itertools, math
from functools import lru_cache
tqg_rng = np.random.default_rng(6170)

# 61.133: de Mere's two bets.
print(f"one six in 4 rolls {1 - (5 / 6) ** 4:.4f}; double six in 24 rolls of two dice {1 - (35 / 36) ** 24:.4f}; "
      f"break-even rolls exact {math.log(.5) / math.log(5 / 6):.2f} and {math.log(.5) / math.log(35 / 36):.2f}, ln2/p approximations {6 * math.log(2):.2f} and {36 * math.log(2):.2f}")

# 61.134: the product of two dice and the square of one die.
faces = range(1, 7)
prod = Fr(sum(a * b for a in faces for b in faces), 36); sq = Fr(sum(a * a for a in faces), 6)
print(f"E[XY] = {prod} = {float(prod)}, E[X^2] = {sq} = {float(sq):.4f}, difference {sq - prod} = Var(X)")

# 61.135: the maximum of k dice.
for k in (2, 3, 4):
    exact = sum(Fr(max(r), 6 ** k) for r in itertools.product(faces, repeat=k))
    tails = sum(1 - Fr(j - 1, 6) ** k for j in faces)
    print(f"E[max of {k} dice] = {exact} = {float(exact):.4f} (tail sum {tails})")

# 61.136: roll and accumulate, stop any time; a 1 wipes the total.
@lru_cache(None)
def pig(s):
    if s >= 200: return float(s)
    return max(float(s), sum(pig(s + j) for j in range(2, 7)) / 6)
cont = [s for s in range(1, 60) if pig(s) > s + 1e-12]
print(f"optimal value from 0: {pig(0):.4f}; the optimal rule continues for totals {min(cont)}..{max(cont)}; "
      f"at 20: stop 20 vs roll {sum(pig(20 + j) for j in range(2, 7)) / 6:.4f}")
def play(threshold, M=600_000):
    s = np.zeros(M); alive = np.ones(M, bool)
    while alive.any():
        r = tqg_rng.integers(1, 7, M); roll = alive & (s < threshold)
        s = np.where(roll & (r == 1), 0, np.where(roll, s + r, s)); alive = roll & (r != 1)
    return s.mean()
print(f"simulated value of 'roll while total < t': t = 15 {play(15):.3f}, t = 20 {play(20):.3f}, t = 25 {play(25):.3f}")

# 61.137: up to n uniform offers seen one at a time, values known; maximize the expected accepted value.
v = [Fr(0)]
for n in range(1, 11): v.append((1 + v[-1] ** 2) / 2)
print("value with n offers:", ", ".join(f"{n}: {float(v[n]):.4f}" for n in (1, 2, 3, 5, 10)), f"(n = 3 exactly {v[3]})")
x = tqg_rng.random((500_000, 3)); take1 = x[:, 0] >= float(v[2]); take2 = ~take1 & (x[:, 1] >= float(v[1]))
got = np.where(take1, x[:, 0], np.where(take2, x[:, 1], x[:, 2]))
print(f"simulated n = 3 with thresholds {float(v[2]):.4f}, {float(v[1]):.4f}: {got.mean():.4f}")

# 61.138: draw from r red and b black cards, +1 per red, -1 per black, stop any time.
@lru_cache(None)
def card_game(r, b):
    if r == 0: return Fr(0)
    if b == 0: return Fr(r)
    go = Fr(r, r + b) * (1 + card_game(r - 1, b)) + Fr(b, r + b) * (-1 + card_game(r, b - 1))
    return max(Fr(0), go)
print(f"card game values: 1/1 {card_game(1, 1)}, 2/2 {card_game(2, 2)}, 3/3 {card_game(3, 3)}, 26/26 {float(card_game(26, 26)):.4f}")

# 61.139: alternate tosses; the first head (or first six) wins.
print(f"first head wins: P(first player) = {Fr(1, 2) / (1 - Fr(1, 4))}; first six: {Fr(1, 6) / (1 - Fr(25, 36))}")
t = tqg_rng.geometric(1 / 6, 1_000_000)
print(f"simulated first six on an odd roll: {(t % 2 == 1).mean():.4f}")
```

## When two alarms share a cause

**Question.** Ten percent of packages on a conveyor have a damaged seal. Each of two sensors flags 80% of damaged packages and 20% of intact packages. Both sensors flag the same package. What is the chance its seal is damaged? First assume the sensor outputs are independent among damaged packages and also independent among intact packages. Then suppose both sensors always agree on intact packages because the same harmless seam triggers both.

Call a damaged seal $D$ and a double alarm $F$. We want the damaged share of packages with a double alarm. Imagine 1,000 packages with the stated proportions. The following counts are expected counts, so the argument also works directly with probabilities.

| Package condition | Expected packages | Chance of two flags within the group | Expected double alarms |
| --- | ---: | ---: | ---: |
| Damaged | 100 | $0.8\times0.8=0.64$ | 64 |
| Intact | 900 | $0.2\times0.2=0.04$ | 36 |

Among the $64+36=100$ double alarms, 64 come from damaged seals. Thus $P(D\mid F)=64/100=0.64$. Multiplying the two flag probabilities works because we do it separately within each seal condition. For instance, once we know a package is intact, hearing from the first sensor leaves the second sensor's flag probability at $0.2$ under the independence assumption.

In the second setup, a first flag on an intact package guarantees a second flag. The double-alarm probability in that group is $0.2\times1=0.2$, so 180 intact packages contribute double alarms. The damaged group still contributes 64. Now

```math
P(D\mid F)=\frac{64}{64+180}=\frac{16}{61}\approx0.262.
```

Each sensor has exactly the same individual performance in both setups. To distinguish the setups, test both sensors on the same packages with independently verified seal conditions. Count double alarms separately among known damaged and known intact packages.

The Python check below lays out equally likely outcomes for each setup. A reading from 0 to 9 represents a sensor's random draw. On an intact package in the shared-seam case, both sensors use the first draw.

```python
from fractions import Fraction
from itertools import product

def damage_given_double_alarm(shared_seam):
    damaged_alarms = total_alarms = 0
    for package, first_draw, second_draw in product(range(10), repeat=3):
        damaged = package == 0
        cutoff = 8 if damaged else 2
        if shared_seam and not damaged:
            second_draw = first_draw
        if first_draw < cutoff and second_draw < cutoff:
            total_alarms += 1
            damaged_alarms += damaged
    return Fraction(damaged_alarms, total_alarms)

assert damage_given_double_alarm(False) == Fraction(16, 25)
assert damage_given_double_alarm(True) == Fraction(16, 61)
```

For more short problems where conditioning changes the sample space, see the diamonds suit in the [Jane Street probability practice deck](https://www.janestreet.com/probability-playing-cards/).

## Fundamentals and follow-up

### Conditional counting

**Fundamentals.** Two fair dice are rolled. What is the chance their sum is two?

**Follow-up.** Given that the sum is eight, what is the probability that at least one die shows five?

### Worked solutions

**Fundamentals.** Only the ordered pair $(1,1)$ qualifies among 36 equally likely ordered pairs, so the chance is $1/36$.

**Follow-up.** The ordered outcomes summing to eight are $(2,6),(3,5),(4,4),(5,3),(6,2)$. They are equally likely after conditioning because the original ordered outcomes were equally likely. Two of the five contain a five, so the conditional probability is $2/5$.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Multiagent Learning (Fall 2026)](source:C03). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Blitzstein and Hwang, *Introduction to Probability* (2nd edition, 2019; free online), whose strategic-practice problems train exactly the protocol-first habit of this chapter. Grimmett and Stirzaker, *One Thousand Exercises in Probability* (2nd edition, 2020). Mosteller, *Fifty Challenging Problems in Probability* (1965). Feller, *An Introduction to Probability Theory and Its Applications*, volume 1 (3rd edition, 1968), for random walks, ruin, and recurrent patterns. Graham, Knuth, and Patashnik, *Concrete Mathematics* (2nd edition, 1994), chapter 8, for Conway's pattern-waiting formula and the coin-flipping games. Zhou, *A Practical Guide to Quantitative Finance Interviews* (2008), for the style of brainteasers used in quantitative interviews. Berlekamp, Conway, and Guy, *Winning Ways for Your Mathematical Plays* (2nd edition, 2001–2004), for Nim and combinatorial games. Ferguson, "Who solved the secretary problem?" (Statistical Science 1989). Gál and Miltersen, "The cell probe complexity of succinct data structures" (2003), where the 100-prisoners problem first appeared. Weinstein, *Guesstimation* (2008), for Fermi estimation. For the theory and the trick-question bank: Heitjan and Rubin, "Ignorability and coarse data" (*Annals of Statistics*, 1991), and Grünwald and Halpern, "Updating probabilities" (*Journal of Artificial Intelligence Research* 19, 2003), on when naive conditioning is valid; Birnbaum, "On the foundations of statistical inference" (*JASA*, 1962), and Lindley and Phillips, "Inference for a Bernoulli process (a Bayesian view)" (*The American Statistician*, 1976), on the likelihood principle and stopping rules; Feller, volume 2 (2nd edition, 1971), chapter XI, on renewal theory and the inspection paradox; Williams, *Probability with Martingales* (1991), chapter 10, on optional stopping and the ABRACADABRA problem; Li, "A martingale approach to the study of occurrence of sequence patterns in repeated experiments" (*Annals of Probability* 8, 1980), and Penney, "Problem 95: penney-ante" (*Journal of Recreational Mathematics*, 1969), on pattern races; Rosenthal, "Monty Hall, Monty Fall, Monty Crawl" (*Math Horizons*, September 2008); Gardner's "Mathematical Games" column (*Scientific American*, October 1959) for the three prisoners; Tversky and Kahneman, "Evidential impact of base rates" (1982), for the taxi problem; Dubins and Savage, *How to Gamble If You Must* (1965), on bold play; Chow, Robbins and Siegmund, *Great Expectations: The Theory of Optimal Stopping* (1971); Broome, "The two-envelope paradox" (*Analysis*, 1995), and Chalmers, "The St. Petersburg two-envelope paradox" (*Analysis*, 2002); Elga, "Self-locating belief and the Sleeping Beauty problem" (*Analysis*, 2000), and Lewis, "Sleeping Beauty: reply to Elga" (*Analysis*, 2001); Miller and Sanjurjo, "Surprised by the hot hand fallacy? A truth in the law of small numbers" (*Econometrica* 86, 2018); and Sprague (1935) and Grundy (1939) for impartial games. MIT 18.650 *Statistics for Applications* ([B16](source:B16)) and MIT 6.262 *Discrete Stochastic Processes* ([B19](source:B19)) for the statistics and stochastic-process background, and Chapter 4 of this book for experimental design and causal inference.
