# Probability and information theory

Two people are chosen from the same population. One is chosen uniformly at random. The other is chosen uniformly from people who tested positive for a rare condition. Even before we calculate anything, we know that the test result changes which people are eligible for the second draw. To find the chance that the second person has the condition, count the true positives and divide by everyone who tested positive. The denominator includes people who tested positive without having the condition. That choice of denominator is the idea behind conditional probability.

![Base rates enter the denominator: among positive tests, most cases can still be false positives.](../diagrams/foundation-bayes.pdf)

## Probability spaces and events

Roll a fair six-sided die. The **sample space**, written $\Omega$, is the set $\lbrace1,2,3,4,5,6\rbrace$. An **event** is a collection of outcomes, such as $A=\lbrace2,4,6\rbrace$ for an even roll. Write $P(A)$ for the probability of that event. Whenever the individual outcomes are equally likely, add their probabilities to get $P(A)=3/6$. Uniformity comes from the model of the die. For a biased die we would add the three specified face probabilities instead.

Every event has probability between zero and one, and $P(\Omega)=1$. If events are disjoint, meaning no outcome belongs to more than one, the probability of their union is the sum of their probabilities. The same rule applies to countably many disjoint events. In an infinite sample space we specify which subsets are events. They form a **sigma-algebra**: it contains the whole sample space, and taking complements or countable unions gives events again. For instance, with a continuous measurement one can assign probabilities to intervals and to countable unions of intervals.

The **complement** $A^c$ contains the outcomes outside $A$. Since $A$ and $A^c$ are disjoint and together cover the sample space, $P(A^c)=1-P(A)$. The **intersection** $A\cap B$ contains the outcomes in both events. The **union** $A\cup B$ contains outcomes in either. Adding $P(A)$ and $P(B)$ counts the intersection twice, so $P(A\cup B)=P(A)+P(B)-P(A\cap B)$. In particular, $P(A\cup B)\le P(A)+P(B)$. For many events, the probability of their union is at most the sum of their probabilities: keep the first event, then remove from each later event everything already covered by an earlier one. The resulting pieces are disjoint, cover the same union, and each has probability at most that of its original event. This is the **union bound**. It works even when the events are dependent.


## Conditional probability, Bayes' theorem, and independence

### Conditioning on information

Suppose you know that event $B$ occurred and want the probability of event $A$. Among outcomes in $B$, the ones that also satisfy $A$ belong to $A\cap B$. Provided $P(B)>0$, divide the probability of those outcomes by the probability of all outcomes in $B$:

```math
P(A\mid B)=\frac{P(A\cap B)}{P(B)}.
```

On a fair die, let $A$ mean a roll greater than 3 and $B$ mean an even roll. The three outcomes still possible are 2, 4 and 6. Two of them meet both conditions, so $P(A\mid B)=(2/6)/(3/6)=2/3$. With a biased die, the same fraction uses sums of face probabilities instead of counts.

Rearranging gives the product rule $P(A\cap B)=P(B)P(A\mid B)$. You can also start from $A$ and write $P(A)P(B\mid A)$ when $P(A)>0$. Now divide the sample space into disjoint events $B_1,\ldots,B_k$ that cover every outcome, called a **partition**. The parts $A\cap B_j$ divide up $A$. Add their probabilities and apply the product rule to each part:

```math
P(A)=\sum_{j=1}^k P(A\cap B_j)
    =\sum_{j:P(B_j)>0}P(B_j)P(A\mid B_j).
```

This is the law of total probability. A part of zero probability contributes zero and needs no conditional probability.

**The conditioning event includes the protocol.** The event conditioned on must describe how the information was produced, not just the sentence that was heard. "A family has two children, and at least one is a boy." If a census taker asks "is at least one a boy?" and hears yes, the possible families $\lbrace BB,BG,GB\rbrace$ are equally likely and $P(BB)=1/3$. If instead a parent picks a child at random and reports "this one is a boy", the report is twice as likely from a $BB$ family as from a mixed one, and $P(BB\mid\text{report})=\frac{1/4\cdot1}{1/4\cdot1+1/2\cdot1/2}=1/2$. The English sentence is the same; the posteriors differ because the observation mechanisms differ. Monty Hall, treated below, is the same phenomenon.

### Bayes' theorem as reweighting

Let $H$ be a hypothesis or event you want to learn about and let $E$ be observed evidence. Write $P(H)$ for the **prior** probability, $P(E\mid H)$ for the **likelihood** of this observation under the hypothesis, and $P(H\mid E)$ for the **posterior** after observing it. Bayes' theorem follows by writing $P(H\cap E)$ in two ways. If $P(H)>0$ and $P(E)>0$,

```math
P(H\mid E)
=\frac{P(H\cap E)}{P(E)}
=\frac{P(E\mid H)P(H)}{P(E)}.
```

If alternatives $H_1,\ldots,H_k$ form a partition and all have positive probability, the denominator is $P(E)=\sum_jP(E\mid H_j)P(H_j)$. Each term is the probability that one alternative holds and produces $E$. This is why the posterior for one alternative depends on how easily the other alternatives could also have produced the observation.

For two hypotheses $H_1$ and $H_0$, the **odds** are the ratio of their probabilities. Divide their two Bayes formulas when $P(H_0)>0$ and $P(E\mid H_0)>0$. The common evidence probability cancels:

```math
\underbrace{\frac{P(H_1\mid E)}{P(H_0\mid E)}}_{\text{posterior odds}}
=\underbrace{\frac{P(H_1)}{P(H_0)}}_{\text{prior odds}}
 \times\underbrace{\frac{P(E\mid H_1)}{P(E\mid H_0)}}_{\text{likelihood ratio}}.
```

When the two hypotheses are exhaustive and the updated odds are $o$ to 1, the probability of $H_1$ is $o/(1+o)$. For instance, odds of 1 to 5 mean one share out of six.

For two observations $E_1,E_2$, the product rule writes their joint likelihood under a hypothesis $H$ as $P(E_1\mid H)P(E_2\mid E_1,H)$. If the observations are independent conditional on $H$, the second factor simplifies to $P(E_2\mid H)$. When that condition holds under both hypotheses, the joint likelihood ratio is the product of the two individual ratios. Taking logarithms turns the product into a sum. This is the assumption behind the additive feature evidence in naive Bayes. Two tests that use the same underlying measurement can violate it, even when both tests are accurate on their own.

**Base rates.** A condition has prevalence 1%; a test has sensitivity $P(+\mid D)=0.99$ and false-positive rate $P(+\mid\bar D)=0.05$. Among 10,000 people, about 100 have the condition and 99 of them test positive; of the 9,900 without it, about $0.05\cdot9900=495$ test positive. Hence

```math
P(D\mid+)=\frac{99}{99+495}=\frac{99}{594}\approx0.167.
```

In odds form: prior odds $1:99$, likelihood ratio $0.99/0.05=19.8$, posterior odds $19.8:99=1:5$, so the probability is $1/6$. A 99% sensitive test gives a 17% posterior because the condition is rare. The same arithmetic governs fraud and anomaly detection: a classifier with a low false-positive rate can still produce mostly false alarms when positives are rare.

**Monty Hall.** You pick door 1 of 3; the host, who knows where the car is and always opens a goat door you did not pick, opens door 3. Assume the car was placed uniformly at random and that when both unchosen doors hide goats, the host chooses between them with equal probability. Under this rule, observing door 3 leaves door 1 with probability $1/3$. The remaining $2/3$ of probability, which originally belonged to doors 2 and 3 together, now sits on door 2 alone. Switching wins with probability $2/3$. Formally, with $C$ the car's door, $P(\text{host opens }3\mid C=1)=1/2$, $P(\text{host opens }3\mid C=2)=1$, $P(\text{host opens }3\mid C=3)=0$, so $P(C=2\mid\text{opens }3)=\frac{1/3\cdot1}{1/3\cdot1/2+1/3\cdot1}=2/3$. If the host opened a door at random and happened to reveal a goat, the likelihoods would be $1/2$ for both $C=1$ and $C=2$, and switching would win with probability only $1/2$. The protocol, again, determines the answer.

### Independence and conditional independence

Two events are **independent** if $P(A\cap B)=P(A)P(B)$. When $P(B)>0$, dividing by $P(B)$ gives $P(A\mid B)=P(A)$. For discrete variables, independence means this relationship holds for all events specifying their particular values. If $p(x,y)$ denotes the probability of observing the pair $(x,y)$, this gives $p(x,y)=p(x)p(y)$. For variables with densities, the analogous factorization holds almost everywhere.

**Pairwise versus mutual independence.** Flip two independent fair coins and encode their outcomes as $X,Y\in\lbrace0,1\rbrace$. Set $Z=1$ when the outcomes differ and $Z=0$ otherwise. Given either value of $X$, one value of $Y$ gives $Z=0$ and the other gives $Z=1$, each with probability $1/2$. So $X$ and $Z$ are independent. The same reasoning applies to $Y$ and $Z$, and the original coins are independent by assumption. But $P(X=0,Y=0,Z=1)=0$, whereas the product of those three marginal probabilities is $1/8$. Thus all three pairs are independent while the three variables together are not.

**Conditional independence.** We write $X\perp Y\mid Z$ if, within each relevant value of $Z$, the conditional joint distribution factors into the two conditional marginals. The relevant values are those of positive probability in a discrete model, and the factorization is required almost surely in general. For example, suppose a fair coin $Z$ chooses between two light bulbs, and conditional on that choice we take two independent measurements $X$ and $Y$ of whether a sensor registers the light. The measurement probability is $0.9$ with the first bulb and $0.1$ with the second. Individually, each sensor reading is positive with probability $0.5$. The chance both readings are positive is $(0.9^2+0.1^2)/2=0.41$, which exceeds the product $0.5^2=0.25$. The shared bulb creates dependence even though the readings are independent given the bulb.

Conditioning can also create dependence. Flip two independent fair coins, $A$ and $B$, and let an alarm sound if either is heads. Conditional on the alarm, the three possibilities heads–heads, heads–tails and tails–heads have equal probability. Each coin is heads with probability $2/3$, but both are heads with probability $1/3$, which differs from $(2/3)^2$. The alarm is called a **collider** because it is a common effect of the two coin flips.

**Practice.** Two independent fair coins are tossed. A reporter who sees both tosses chooses one of the heads to show if there is at least one, and says “no heads” otherwise. You see a heads report, with no information about which coin was shown. What is the probability that both coins are heads? How does the answer change if the reporter picks a coin uniformly before seeing either result and shows its outcome?

**Solution.** In the first protocol, exactly three equally likely outcomes produce a heads report: heads–heads, heads–tails, and tails–heads. Hence the answer is $1/3$. In the second protocol a heads report is certain for heads–heads, has probability $1/2$ for either mixed outcome, and is impossible for tails–tails. Its total probability is $1/4+1/8+1/8=1/2$. The probability of heads–heads and a heads report is $1/4$, so the conditional probability is $1/2$. The observation has the same label in both protocols. Its probability under the different underlying outcomes is what changes.

### The chain rule and autoregressive models

For a sequence of values $x_1,\ldots,x_n$, write $x_{< t}$ for the prefix $(x_1,\ldots,x_{t-1})$. For a prefix of positive probability, the conditional probability of the next value is the probability of the extended prefix divided by the probability of the shorter prefix. Multiplying these ratios cancels every prefix probability except the last:

```math
p(x_1,\ldots,x_n)
=p(x_1)\prod_{t=2}^n
\frac{p(x_1,\ldots,x_t)}{p(x_1,\ldots,x_{t-1})}
=p(x_1)\prod_{t=2}^n p(x_t\mid x_{< t}).
```

If a prefix first reaches zero probability, the factor extending the previous positive-probability prefix is zero. Later conditionals may be assigned arbitrarily there, since that branch already contributes zero.

An **autoregressive** model supplies a normalized distribution for each next token given the preceding ones. The product defines a probability distribution over sequences of a fixed length. To see the normalization, sum over all possible last tokens. The last factor sums to one for each prefix, leaving the product for the shorter sequence. Repeating the argument reduces the total to one. To generate a variable-length sequence we can include an end token and specify a stopping rule. The chain rule itself permits each prediction to use the whole prefix. A fixed context window is a separate choice that limits what information reaches the model.

### Marginalization and latent variables

Suppose a sensor can report a high reading in either of two operating modes. The mode $Z$ is low with probability $3/4$ and high with probability $1/4$. The chance of a high reading $X=1$ is $1/5$ in low mode and $4/5$ in high mode. If the mode is hidden, the chance of a high reading is

```math
P(X=1)=\underbrace{\tfrac34\cdot\tfrac15}_{\text{low mode and high reading}}
      +\underbrace{\tfrac14\cdot\tfrac45}_{\text{high mode and high reading}}
      =\tfrac3{20}+\tfrac4{20}=\tfrac7{20}.
```

The hidden mode is a **latent variable**. Adding the joint probabilities over its possible values gives the **marginal** probability of the reading, $p(x)=\sum_z p(x,z)=\sum_z p(x\mid z)p(z)$. If $Z$ instead varies over a continuum and has density $p(z)$, integrate the conditional distribution against that density. For continuous $X$ and $Z$ with a joint density, this gives $p(x)=\int p(x\mid z)p(z)\thinspace dz$. The integral can be expensive when a model uses many hidden variables.

The same terms also answer a different question. Given that the reading was high, what is the probability of high mode? The joint probability of both is $4/20$, and the marginal probability of a high reading is $7/20$. Their ratio is $4/7$. Marginalizing starts with the possible modes and predicts an observation. Conditioning starts with the observation and revises the probabilities of the modes.

## Random variables and their distributions

A **random variable** assigns a number to each outcome. If the experiment is to roll two dice, the outcome records both faces. The variable $X$ could record their sum, the larger face, or the number of sixes. For example, outcomes $(2,5)$ and $(4,3)$ both give 7 when $X$ is the sum. There are six ordered outcomes with sum 7. With independent fair dice all 36 ordered outcomes have the same probability, so those six probabilities add to $P(X=7)=1/6$.

For a discrete random variable, the **probability mass function** is $p_X(x)=P(X=x)$. When a variable has a **probability density** $f_X$, interval probabilities instead come from area:

```math
P(a\le X\le b)=\int_a^b f_X(x)\thinspace dx.
```

A point has no area, so $P(X=x)=0$ for every $x$ for a variable with a density. The density value can still exceed one. The uniform density on $[0,1/2]$ is 2 throughout that interval, because $2(1/2)=1$. If that interval measures seconds and you record the same time in milliseconds, its width becomes 500 and the density becomes $1/500$ per millisecond. Both describe the same event probabilities.

Every real-valued random variable has a **cumulative distribution function** $F_X(x)=P(X\le x)$. Moving $x$ to the right adds possible outcomes, so $F_X$ never decreases. It has limits zero and one as $x$ tends to $-\infty$ and $+\infty$, and is right-continuous. A jump at $x$ has size $P(X=x)$. This description also works when a distribution includes both exact zeroes and continuously distributed positive readings, where no single ordinary density describes the whole law. For maxima, minima and transformed observations, start by writing the event that the new variable is at most $x$. This often gives the CDF without calculating a density first.

### Expectation and linearity

The expectation is the probability-weighted average,

```math
\mathbb E[X]=\sum_xx\thinspace p_X(x)\qquad\text{or}\qquad\mathbb E[X]=\int x\thinspace f_X(x)\thinspace dx,
```

and for a function, $\mathbb E[g(X)]=\sum_xg(x)p_X(x)$ (the "law of the unconscious statistician"). Expectation is linear,

```math
\mathbb E[aX+bY]=a\thinspace \mathbb E[X]+b\thinspace \mathbb E[Y],
```

for any random variables with finite means, independent or not. Linearity is one of the most useful tools for interview problems.

**Indicator variables.** For an event $A$, the indicator $I_A$ equals 1 if $A$ occurs and 0 otherwise, and $\mathbb E[I_A]=P(A)$. If a count can be written as a sum of indicators, its expectation is the sum of their probabilities, however dependent they are. In a uniformly random permutation of $n$ objects, let $I_i$ indicate that object $i$ stays in place. Then $P(I_i=1)=1/n$ and

```math
\mathbb E\Big[\sum_{i=1}^nI_i\Big]=\sum_{i=1}^n\frac1n=1:
```

the expected number of fixed points is 1 for every $n$, with no inclusion-exclusion required.

**Tail-sum formula.** For a nonnegative integer-valued $X$, $\mathbb E[X]=\sum_{k=1}^\infty P(X\ge k)$, because $X=\sum_{k\ge1}\mathbf 1[X\ge k]$. For a nonnegative continuous $X$, $\mathbb E[X]=\int_0^\infty P(X>t)\thinspace dt$. These are often easier than summing $k\thinspace p_k$, especially for waiting times and maxima.

### Variance, covariance, correlation

With $\mu=\mathbb E[X]$, the variance is $\mathrm{Var}(X)=\mathbb E[(X-\mu)^2]$. Expanding the square and using linearity,

```math
\mathbb E[(X-\mu)^2]=\mathbb E[X^2]-2\mu\thinspace \mathbb E[X]+\mu^2=\mathbb E[X^2]-2\mu^2+\mu^2=\mathbb E[X^2]-\mu^2.
```

The standard deviation $\sigma=\sqrt{\mathrm{Var}(X)}$ has the units of $X$. Under an affine map, $\mathbb E[aX+b]=a\mathbb E[X]+b$ and $\mathrm{Var}(aX+b)=a^2\mathrm{Var}(X)$: shifting does not change spread. The covariance

```math
\mathrm{Cov}(X,Y)=\mathbb E[(X-\mathbb E X)(Y-\mathbb E Y)]=\mathbb E[XY]-\mathbb E[X]\mathbb E[Y]
```

measures linear co-movement, and the variance of a sum is

```math
\mathrm{Var}(X+Y)=\mathrm{Var}(X)+\mathrm{Var}(Y)+2\thinspace \mathrm{Cov}(X,Y).
```

For $n$ variables with the same finite positive variance $\sigma^2$, suppose every distinct pair has correlation $\rho$. Its covariance is then $\rho\sigma^2$. Expanding the variance of the sum yields $n$ variance terms and $n(n-1)$ covariance terms. Each unordered pair appears twice. Dividing by $n^2$ to obtain the variance of the average gives

```math
\mathrm{Var}\Big(\frac1n\sum_i X_i\Big)
=\frac{n\sigma^2+n(n-1)\rho\sigma^2}{n^2}
=\frac{\sigma^2}{n}+\frac{n-1}{n}\rho\sigma^2.
```

With $\rho=0$, only the first term remains. If the same positive correlation is maintained as $n$ grows, the second term approaches $\rho\sigma^2$. This gives a limit to the gain from averaging strongly correlated predictions or repeated observations from the same user. For a fixed finite $n>1$, negative correlations can give a smaller variance than independent sampling. A fixed negative $\rho$ cannot hold for arbitrarily large $n$, since it would eventually make the displayed variance negative. In fact nonnegativity requires $\rho\ge -1/(n-1)$.

For two variables $X,Y$ with finite positive standard deviations $\sigma_X,\sigma_Y$, their correlation $\rho_{XY}=\mathrm{Cov}(X,Y)/(\sigma_X\sigma_Y)$ is the expected product of their centered and standardized versions. Its magnitude is at most one by Cauchy–Schwarz: the absolute expected product of two random variables is at most the product of their root mean squares, here both one. Independence implies zero covariance, since the expected product then factors into the two means. Zero covariance alone can occur even for variables that are completely dependent. If $X$ is uniform on $[-1,1]$ and $Y=X^2$, both $\mathbb E[X]$ and $\mathbb E[XY]=\mathbb E[X^3]$ vanish by symmetry. Thus the covariance is zero, although $Y$ is determined by $X$. For jointly Gaussian variables, the joint law is determined by the means and covariance, and zero covariance gives independence.

### Conditional expectation, total expectation, and total variance

$\mathbb E[X\mid Y]$ is a random variable: a function of $Y$, the average of $X$ over outcomes consistent with each value of $Y$. Two laws follow.

The law of total expectation (tower property) is $\mathbb E[X]=\mathbb E\big[\mathbb E[X\mid Y]\big]$. The law of total variance is

```math
\mathrm{Var}(X)=\underbrace{\mathbb E[\mathrm{Var}(X\mid Y)]}_{\text{within groups}}+\underbrace{\mathrm{Var}(\mathbb E[X\mid Y])}_{\text{between groups}}.
```

*Proof.* $\mathbb E[\mathrm{Var}(X\mid Y)]=\mathbb E\big[\mathbb E[X^2\mid Y]-\mathbb E[X\mid Y]^2\big]=\mathbb E[X^2]-\mathbb E[\mathbb E[X\mid Y]^2]$ and $\mathrm{Var}(\mathbb E[X\mid Y])=\mathbb E[\mathbb E[X\mid Y]^2]-\mathbb E[X]^2$. Adding gives $\mathbb E[X^2]-\mathbb E[X]^2$. $\square$

The decomposition reappears in ANOVA, mixture models, hierarchical models, the bias-variance decomposition, and the split between aleatoric uncertainty (expected conditional variance) and epistemic uncertainty (variance of the conditional mean) in Chapter 55.

**Conditional expectation is a projection.** Among all functions $g$, $\mathbb E[(X-g(Y))^2]$ is minimized by $g(Y)=\mathbb E[X\mid Y]$. Proof: write $X-g(Y)=(X-\mathbb E[X\mid Y])+(\mathbb E[X\mid Y]-g(Y))$; the cross term has zero expectation because, conditional on $Y$, the second factor is constant and the first has mean zero. So the squared error splits into $\mathbb E[(X-\mathbb E[X\mid Y])^2]$, which does not depend on $g$, plus $\mathbb E[(\mathbb E[X\mid Y]-g(Y))^2]\ge0$. This is exactly the orthogonality argument of least squares (Chapter 1) in the space of square-integrable random variables: the residual is orthogonal to every function of $Y$. It is why a regression trained with squared error estimates the conditional mean, and why a classifier trained with cross-entropy estimates conditional probabilities.

### Calculating a mean by adding tail probabilities

If $N$ is a nonnegative integer, it equals $\sum_{k=1}^\infty\mathbf1[N\ge k]$. For example, when $N=3$ exactly the first three indicators contribute one. Taking expectations gives $\mathbb E[N]=\sum_{k=1}^\infty P(N\ge k)$. To justify the infinite sum, the first $m$ terms equal $\min(N,m)$, which increases to $N$. The monotone convergence theorem gives the identity even when the expectation is infinite.

For a nonnegative real $X$, the same argument uses an integral. For an outcome with $X=x$, the integral $\int_0^\infty\mathbf1[x>t]dt$ is the length of $[0,x)$, namely $x$. Interchanging expectation and integration for this nonnegative integrand gives $\mathbb E[X]=\int_0^\infty P(X>t)\thinspace dt$. Both forms are useful when the probability of exceeding a threshold is easier to compute than the probability of each individual outcome.

## A catalogue of distributions and their relationships

Knowing how distributions arise and relate is more useful than memorizing densities.

**Bernoulli and categorical.** A Bernoulli variable takes the value 1 with probability $p$, $P(X=x)=p^x(1-p)^{1-x}$ for $x\in\lbrace0,1\rbrace$, with mean $p$ and variance $p(1-p)$ (maximal at $p=1/2$). A categorical variable picks one of $K$ outcomes with probabilities $p_1,\ldots,p_K$ summing to 1; a language model's next-token distribution is categorical over the vocabulary.

**Binomial.** Let $X$ count the successes in $n$ independent trials with the same success probability $p$. Each specified pattern with $k$ successes has probability $p^k(1-p)^{n-k}$, by independence. The binomial coefficient $\binom nk$ counts how many sets of $k$ trial positions could be the successes. The patterns are disjoint, so $P(X=k)=\binom nk p^k(1-p)^{n-k}$. In three fair coin flips the probability of two heads is $3(1/2)^3=3/8$. Writing $X$ as a sum of the $n$ indicators for success gives mean $np$ by linearity. Independence makes the covariances zero, leaving variance $np(1-p)$.

**Multinomial.** Draw $n$ independent items from a categorical distribution with $K$ outcomes of probabilities $p_1,\ldots,p_K$. Let $N_i$ be the count of outcome $i$. To obtain a particular count vector $(n_1,\ldots,n_K)$ with $\sum_i n_i=n$, arrange the categories in the $n$ positions. There are $n!/\prod_i n_i!$ arrangements. Each has probability $\prod_i p_i^{n_i}$, so multiply that probability by the arrangement count. The individual count $N_i$ is binomial because each trial either is or is not in category $i$. The counts taken together are dependent. Once the counts of $K-1$ categories are known, the last count is determined by the total.

**Geometric and negative binomial.** Consider independent trials with the same success probability $0< p<1$. If $X$ counts trials up to and including the first success, then $P(X=k)=(1-p)^{k-1}p$ for integers $k\ge1$. The first $k-1$ trials must fail and the last must succeed. It follows that $P(X>k)=(1-p)^k$ for nonnegative integers $k$. The tail-sum formula gives $\mathbb E[X]=\sum_{k=0}^\infty(1-p)^k=1/p$. The waiting time is memoryless in integer steps: for integers $s,t\ge0$, $P(X>s+t\mid X>s)=(1-p)^{s+t}/(1-p)^s=(1-p)^t$. Once $s$ trials have failed, the remaining independent trials begin a fresh wait.

The negative binomial can count trials $N$ up to and including the $r$-th success, for a positive integer $r$. If $N=k$, trial $k$ is a success and exactly $r-1$ of the preceding $k-1$ trials are successes. Thus

```math
P(N=k)=\binom{k-1}{r-1}p^r(1-p)^{k-r},\qquad k=r,r+1,\ldots.
```

The wait is the sum of $r$ geometric waits, one for each new success, because the trials following a success have the same independent law. Linearity gives $\mathbb E[N]=r/p$. Some libraries count failures, $N-r$, instead. If $p=1$, the waiting times are deterministic: $X=1$ and $N=r$.

**Poisson.** A Poisson random variable $X$ with rate $\lambda>0$ has $P(X=k)=e^{-\lambda}\lambda^k/k!$ for nonnegative integers $k$. The masses add to one by the power series for $e^\lambda$. Multiplying by $k$ cancels one factor in $k!$, so
$\mathbb E[X]=e^{-\lambda}\lambda\sum_{k=1}^\infty\lambda^{k-1}/(k-1)!=\lambda$. Applying the same argument to $k(k-1)$ gives $\mathbb E[X(X-1)]=\lambda^2$. Since $X^2=X(X-1)+X$, the variance is $\lambda^2+\lambda-\lambda^2=\lambda$.

One route to the distribution is to take $n$ independent trials with success probability $p=\lambda/n$. At fixed $k$, the binomial factor $\binom nk(\lambda/n)^k$ equals $\lambda^k/k!$ times $\prod_{j=0}^{k-1}(1-j/n)$, which tends to one. The failure factor $(1-\lambda/n)^{n-k}$ tends to $e^{-\lambda}$. This explains the approximation for many independent, rare opportunities. Bursty or dependent arrivals can behave differently. Independent Poisson counts add their rates. For two such counts with rates $\lambda_1,\lambda_2$, summing over which $j$ of a total $k$ came from the first gives an unnormalized factor $\sum_{j=0}^k\lambda_1^j\lambda_2^{k-j}/[j!(k-j)!]=(\lambda_1+\lambda_2)^k/k!$ by the binomial theorem.

**Exponential and gamma.** For an exponential waiting time with rate $\lambda>0$, the density on $x\ge0$ is $\lambda e^{-\lambda x}$. Its survival probability $P(X>t)=e^{-\lambda t}$ for $t\ge0$ follows by integrating the density from $t$ to infinity. Integrating the survival probability gives mean $1/\lambda$. For nonnegative $s,t$, the ratio $P(X>s+t)/P(X>s)$ equals $e^{-\lambda t}$, proving memorylessness. Conversely, for a nondegenerate nonnegative continuous waiting time with positive survival function $S(t)$, memorylessness gives $S(s+t)=S(s)S(t)$. Then $-\log S(t)$ is a continuous additive function on nonnegative times, so it equals $\lambda t$. That follows first for rational times by repeated addition, then for all real times by continuity.

For independent exponential times with rates $\lambda_i$, the minimum exceeds $t$ only if all the times exceed $t$. Multiplying their survival probabilities gives $e^{-t\sum_i\lambda_i}$, the survival function of an exponential with the summed rate. A sum of $k$ independent exponentials with the same rate has gamma density $\lambda^k t^{k-1}e^{-\lambda t}/(k-1)!$ for $t\ge0$. At $k=1$ this is the exponential density. To go from $k$ to $k+1$, convolve with another exponential: the two exponential factors multiply to $e^{-\lambda t}$ throughout the integral, leaving $\int_0^t x^{k-1}\thinspace dx=t^k/k$. This gives the next gamma density.

**Uniform.** Uniform on $[a,b]$, where $a< b$, assigns the same density $1/(b-a)$ throughout the interval. Its mean is the midpoint by symmetry. For the variance, start with $U$ uniform on $[0,1]$. Integrating its square gives $\mathbb E[U^2]=\int_0^1u^2\thinspace du=1/3$. Subtract the squared mean $(1/2)^2$ to get $\mathrm{Var}(U)=1/12$. The variable $X=a+(b-a)U$ has the required interval and uniform density. The shift leaves the variance unchanged, and the stretch multiplies it by $(b-a)^2$. Thus $\mathrm{Var}(X)=(b-a)^2/12$.

**Gaussian.** $\mathcal N(\mu,\sigma^2)$ has density

```math
p(x)=\frac{1}{\sqrt{2\pi\sigma^2}}\exp\Big(-\frac{(x-\mu)^2}{2\sigma^2}\Big).
```

It arises from sums of many small independent effects (the central limit theorem), is the maximum-entropy distribution for a given mean and variance (shown below), and is closed under affine maps, sums of independent Gaussians, marginalization, and conditioning. About 68%, 95%, and 99.7% of its mass lies within 1, 2, and 3 standard deviations; the 95% two-sided quantile is 1.96.

**Laplace and Student's $t$.** The Laplace density $\frac{1}{2b}e^{-|x-\mu|/b}$ has mean $\mu$ and variance $2b^2$. Its tails decay like $e^{-|x|/b}$, more slowly than the Gaussian's $e^{-x^2/2\sigma^2}$. Its negative log density is $|x-\mu|/b$ plus a constant, which is why it corresponds to absolute-error losses and to $\ell_1$ penalties.

Student's $t$ with $\nu$ degrees of freedom has density proportional to $(1+t^2/\nu)^{-(\nu+1)/2}$. Its tails decay only polynomially, like $|t|^{-(\nu+1)}$, so extreme values are far more likely than under a Gaussian. It has finite variance $\nu/(\nu-2)$ only when $\nu>2$, for example $5/3$ at $\nu=5$. At $\nu=1$ it is the Cauchy distribution, which has no mean. One way to generate it is as a **scale mixture**. Draw a standard Gaussian $Z$ and, independently, a random scale $V$ from a chi-squared distribution with $\nu$ degrees of freedom, then set $T=Z/\sqrt{V/\nu}$. Each draw is Gaussian, but with a randomly chosen variance, and the occasional small $V$ produces the heavy tails. The $t$ distribution gives robust regression and the $t$-test, where $V$ arises from estimating the variance.

**Beta and Dirichlet.** Beta($\alpha,\beta$) on $[0,1]$ has density proportional to $p^{\alpha-1}(1-p)^{\beta-1}$ and mean $\alpha/(\alpha+\beta)$. It is the **conjugate prior** for a Bernoulli probability, which means the posterior belongs to the same family as the prior. To see why, observe $s$ successes and $f$ failures in independent trials. The likelihood is $p^s(1-p)^f$. Multiply it by the prior density and drop the factors that do not involve $p$:

```math
p(p\mid\text{data})\propto p^s(1-p)^f\cdot p^{\alpha-1}(1-p)^{\beta-1}=p^{\alpha+s-1}(1-p)^{\beta+f-1}.
```

That is the Beta($\alpha+s,\beta+f$) density up to its normalizing constant, so $\alpha$ and $\beta$ act as pseudo-counts of earlier successes and failures. Starting from the uniform prior Beta(1, 1), 7 successes in 10 trials give Beta(8, 4). Its mean, $8/12\approx0.667$, is also the posterior probability that the next trial succeeds. It is pulled slightly from the maximum-likelihood estimate 0.7 toward one half. In general the uniform prior gives $(s+1)/(n+2)$ after $n$ trials, Laplace's rule of succession, which never assigns probability exactly 0 or 1 after finitely many trials. The Dirichlet is its generalization to categorical probabilities. Thompson sampling (Chapter 31) uses exactly this update.

### The multivariate Gaussian

For $x\in\mathbb R^d$ with mean $\mu$ and positive-definite covariance $\Sigma$,

```math
p(x)=\frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}}\exp\Big(-\tfrac12(x-\mu)^\top\Sigma^{-1}(x-\mu)\Big).
```

The quadratic form $(x-\mu)^\top\Sigma^{-1}(x-\mu)$ is the squared Mahalanobis distance; level sets are ellipsoids aligned with the eigenvectors of $\Sigma$, with semi-axes proportional to $\sqrt{\lambda_i}$. If $x\sim\mathcal N(\mu,\Sigma)$ then $Ax+b\sim\mathcal N(A\mu+b,A\Sigma A^\top)$. To sample, factor $\Sigma=LL^\top$ (Cholesky) and set $x=\mu+Lz$ with $z\sim\mathcal N(0,I)$.

**Conditioning.** Divide a jointly Gaussian vector into two blocks $X_1$ and $X_2$, with means $\mu_1,\mu_2$. Write $\Sigma_{ij}=\mathrm{Cov}(X_i,X_j)$. Assume the observed block has invertible covariance $\Sigma_{11}$. Put $B=\Sigma_{21}\Sigma_{11}^{-1}$ and define the centered residual $R=X_2-\mu_2-B(X_1-\mu_1)$. Its covariance with $X_1$ is $\Sigma_{21}-B\Sigma_{11}=0$. The pair $(R,X_1)$ is jointly Gaussian by linear transformation, and zero cross-covariance makes its two blocks independent.

Once $X_1=x_1$ is given, $X_2$ is the fixed shift $\mu_2+B(x_1-\mu_1)$ plus the independent residual. That gives the mean. For its covariance, expand the centered outer product of $R$:

```math
\mathrm{Cov}(R)
=\Sigma_{22}-B\Sigma_{12}-\Sigma_{21}B^\top+B\Sigma_{11}B^\top
=\Sigma_{22}-\Sigma_{21}\Sigma_{11}^{-1}\Sigma_{12}.
```

In the second equality use $B\Sigma_{11}=\Sigma_{21}$ to cancel the last two terms. The subtracted matrix is positive semidefinite because for every vector $v$ its quadratic form is $(\Sigma_{12}v)^\top\Sigma_{11}^{-1}(\Sigma_{12}v)\ge0$. Conditioning on this Gaussian block therefore cannot increase the covariance in any direction. The covariance of the conditional law depends on which variables we observe, while the mean also depends on their values.

**Worked example.** Suppose $X_1,X_2$ have zero means and covariance $`\begin{bmatrix}4&2\cr2&3\end{bmatrix}`$. On observing $X_1=6$, the mean of $X_2$ becomes $(2/4)\cdot6=3$. Its variance falls from 3 to $3-2\cdot(1/4)\cdot2=2$. Observing $X_1=0$ would change the conditional mean to zero but leave the variance at 2.

### The exponential family

The Bernoulli and Gaussian distributions look different, but in both cases the log probability can be written as a weighted statistic minus a normalizing term. The exponential-family form makes that structure explicit:

```math
p_\eta(x)=h(x)\exp\bigl(\eta^\top T(x)-A(\eta)\bigr).
```

The observation is $x$. The vector $T(x)$ contains the statistics that interact with the parameter vector $\eta$, called the natural parameter. The nonnegative factor $h(x)$ does not depend on $\eta$. To make the total probability one, define $Z(\eta)=\int h(x)e^{\eta^\top T(x)}\thinspace d\mu(x)$, where $\mu$ is counting measure for discrete data and ordinary volume for a density. Set $A(\eta)=\log Z(\eta)$ and use only values of $\eta$ with $0< Z(\eta)< \infty$. The factor $e^{-A(\eta)}=1/Z(\eta)$ then divides out the total mass.

For a Bernoulli variable $x\in\lbrace0,1\rbrace$ with success probability $p\in(0,1)$, the mass is $p^x(1-p)^{1-x}$. Rewrite it as $(1-p)[p/(1-p)]^x$. This gives $h(x)=1$, $T(x)=x$, and $\eta=\log[p/(1-p)]$. The sum of the two unnormalized masses is $1+e^\eta$, so $A(\eta)=\log(1+e^\eta)$. For a Gaussian with unknown mean $m$ and known variance $s^2$, expanding $-(x-m)^2/(2s^2)$ gives a term $(m/s^2)x$, so $T(x)=x$ and $\eta=m/s^2$. The terms involving only $x$ belong in $h$, and those involving only $m$ go into $A$. For a categorical variable, the statistic is a vector with one at the observed category and zeros elsewhere. Adding the same constant to every category's natural parameter leaves the normalized probabilities unchanged.

To differentiate $A$, assume we are in an open region where each derivative can pass under the integral. The derivative of $e^{\eta^\top T(x)}$ with respect to the $j$-th parameter is $T_j(x)e^{\eta^\top T(x)}$. Dividing the derivative of $Z$ by $Z$, as required to differentiate its logarithm, gives

```math
\partial_j A(\eta)=\frac{\int T_j(x)h(x)e^{\eta^\top T(x)}\thinspace d\mu(x)}{Z(\eta)}
=\mathbb E_\eta[T_j(X)].
```

Now differentiate the ratio once more with respect to $\eta_k$. Differentiating the numerator introduces $T_k(x)$ inside the integral. Differentiating the denominator subtracts the product of the two first derivatives of $\log Z$. Therefore

```math
\partial_k\partial_j A(\eta)
=\mathbb E_\eta[T_j(X)T_k(X)]-\mathbb E_\eta[T_j(X)]\mathbb E_\eta[T_k(X)]
=\mathrm{Cov}_\eta(T_j(X),T_k(X)).
```

A covariance matrix is positive semidefinite because its quadratic form in a direction is the variance of the corresponding linear combination. Hence $A$ is convex on any convex region where this computation applies. For $n$ independent observations, the total log-likelihood is $\eta^\top\sum_iT(x_i)-nA(\eta)+\sum_i\log h(x_i)$. A finite interior maximum has zero derivative, giving the moment-matching equation $\mathbb E_{\hat\eta}[T(X)]=n^{-1}\sum_iT(x_i)$. If all Bernoulli outcomes are successes, the observed mean is 1, but $e^\eta/(1+e^\eta)$ is below 1 at every finite $\eta$. The likelihood then reaches its supremum only as $\eta$ tends to infinity, corresponding to the boundary value $p=1$.

### Transformations of random variables

Suppose $X$ has density $f_X$, and $g$ is strictly increasing with a differentiable inverse on the range we are considering. The event $g(X)\le y$ is the same as $X\le g^{-1}(y)$, so $F_Y(y)=F_X(g^{-1}(y))$. Differentiate this identity using the chain rule. If $g$ is strictly decreasing instead, the event is $X\ge g^{-1}(y)$. Its probability is $1-F_X(g^{-1}(y))$, since a variable with a density puts no mass on an individual point. Differentiating adds a minus sign, which cancels the negative derivative of the decreasing inverse. Both cases give

```math
f_Y(y)=f_X\big(g^{-1}(y)\big)\Big|\frac{d}{dy}g^{-1}(y)\Big|.
```

In $d$ dimensions, assume $g$ is one-to-one on the input support and has a differentiable inverse with an invertible derivative on the regions under consideration. Let $\partial g/\partial x$ be the matrix of first derivatives, with entry $(i,j)$ telling how output coordinate $i$ changes when input coordinate $j$ changes. Near $x$, this matrix approximates the map by a linear one. Its absolute determinant tells how much that linear map stretches a small box. Since the probability inside the box stays the same when it is mapped into output space, divide its density by the volume stretch:

```math
p_Y(y)=p_X(x)\thinspace \Big|\det\frac{\partial x}{\partial y}\Big|=p_X(x)\thinspace \Big|\det\frac{\partial g}{\partial x}\Big|^{-1}.
```

The determinant accounts for local volume expansion or contraction. Normalizing flows (Chapter 23) are built on this formula. A consequence is that densities are not invariant under reparameterization: the mode of a density can move under a nonlinear change of variables, which is why MAP estimates depend on the parameterization while full posteriors do not.

**Example.** If $U\sim\mathrm{Uniform}(0,1)$ and $Y=-\log U/\lambda$, then $U=e^{-\lambda Y}$, $|dU/dY|=\lambda e^{-\lambda Y}$, and $f_Y(y)=1\cdot\lambda e^{-\lambda y}$: an exponential variable. This is the inverse-CDF sampling method below.

**Moment-generating functions.** $M_X(t)=\mathbb E[e^{tX}]$, when finite near 0, determines the distribution, and its derivatives at 0 give moments. Its logarithm $K_X(t)=\log M_X(t)$ is the **cumulant-generating function**. Its derivatives at 0 are the **cumulants**: the first is the mean, the second the variance, and the third measures skewness. For independent $X$ and $Y$, $M_{X+Y}(t)=M_X(t)M_Y(t)$, so the cumulant-generating function adds: means, variances and all cumulants of independent sums add. For a Poisson variable with rate $\lambda$, $M(t)=\sum_ke^{tk}e^{-\lambda}\lambda^k/k!=\exp(\lambda(e^t-1))$, so $K(t)=\lambda(e^t-1)$ and every cumulant equals $\lambda$. Adding the cumulant-generating functions of independent Poisson variables gives $(\lambda_1+\lambda_2)(e^t-1)$, again Poisson. The probability toolkit later in this chapter derives the moment property and the Chernoff bounds built on $M_X$.

### Order statistics

Draw $X_1,\ldots,X_n$ independently from a distribution with cumulative distribution function $F(x)=P(X_i\le x)$. Write $X_{(k)}$ for the $k$-th smallest draw. The parentheses on the index mean that we sort the draws first. For example, if the draws are $4,1,7$, then $X_{(2)}=4$.

The maximum is at most $x$ when every draw is at most $x$, so $P(X_{(n)}\le x)=F(x)^n$. The minimum is greater than $x$ when every draw is greater than $x$, so $P(X_{(1)}>x)=(1-F(x))^n$. For a general $k$, the event $X_{(k)}\le x$ means at least $k$ draws landed at or below $x$. To count exactly $j$ such draws, choose which $j$ of the $n$ landed there. Independence gives each choice probability $F(x)^j(1-F(x))^{n-j}$. Thus

```math
P(X_{(k)}\le x)=\sum_{j=k}^n\binom{n}{j}F(x)^j(1-F(x))^{n-j}.
```

This counting argument also works for discrete distributions, including repeated values. For independent uniform draws on $[0,1]$, take $F(x)=x$ for $0\le x\le1$. When differentiating the sum, the positive derivative from $x^j$ cancels the negative derivative from $(1-x)^{n-(j-1)}$ in the preceding term. Their coefficients are equal because $j\binom nj=(n-j+1)\binom n{j-1}$. The first positive term has no preceding term, and the final negative term is zero. The resulting density on $(0,1)$ is

```math
f_{X_{(k)}}(x)=k\binom nk x^{k-1}(1-x)^{n-k}.
```

For the mean, multiply by $x$ and integrate. Let $I(a,b)=\int_0^1x^a(1-x)^b\thinspace dx$ for nonnegative integers $a,b$. Integration by parts gives $I(a,b)=a I(a-1,b+1)/(b+1)$ for $a\ge1$. The endpoints vanish because $x^a=0$ at zero and the integrated factor $-(1-x)^{b+1}/(b+1)$ vanishes at one. With $I(0,b)=1/(b+1)$, applying this relation $a$ times gives $I(a,b)=a!b!/(a+b+1)!$. It follows that

```math
\mathbb E[X_{(k)}]=k\binom nk I(k,n-k)
=\frac{n!}{(k-1)!(n-k)!}\frac{k!(n-k)!}{(n+1)!}
=\frac{k}{n+1}.
```

**Quick exercise.** Three independent requests each finish within 100 ms with probability $0.9$. A server returns as soon as any two finish. What is the probability that it can return within 100 ms? What if it waits for all three?

**Solution.** Exactly two finish in time with probability $3\cdot0.9^2\cdot0.1=0.243$. All three finish in time with probability $0.9^3=0.729$. Waiting for any two gives probability $0.972$, while waiting for all three gives $0.729$. If a shared network bottleneck makes the times dependent, use the joint law of their completion events. The independent calculation can then misstate either probability.

## Limit theorems and concentration

### Law of large numbers

Suppose $X_1,X_2,\ldots$ are independent draws from the same distribution and $\mathbb E|X_1|< \infty$. The strong law of large numbers says that their sample mean converges to $\mu=\mathbb E[X_1]$ with probability one. With finite variance $\sigma^2$, the weak law has a short proof. Independence makes the variance of the sample mean $\sigma^2/n$, so Chebyshev's inequality gives $P(|\bar X_n-\mu|\ge\epsilon)\le\sigma^2/(n\epsilon^2)$ for every $\epsilon>0$. The right side approaches zero. For a fixed prediction rule and independent test examples drawn from the same population, the losses are observations to which the same reasoning applies if they are integrable. A rule chosen using the examples is data-dependent, so the fixed-rule argument alone cannot justify treating its training error as an estimate of test error.

### Central limit theorem

If the $X_i$ are independent and identically distributed with mean $\mu$ and finite positive variance $\sigma^2$, then

```math
\frac{\sqrt n(\bar X_n-\mu)}{\sigma}\Rightarrow\mathcal N(0,1),
```

meaning the CDF of the left side converges to the standard normal CDF. Informally $\bar X_n\approx\mathcal N(\mu,\sigma^2/n)$. The standard deviation of the mean, $\sigma/\sqrt n$, is the standard error. It comes from $\mathrm{Var}(\frac1n\sum_iX_i)=\frac1{n^2}\sum_i\mathrm{Var}(X_i)=\frac{n\sigma^2}{n^2}=\frac{\sigma^2}{n}$ under independence. Halving the standard error requires four times the data.

The CLT describes the sample mean, not the data; the data do not become Gaussian. The approximation can be poor for small $n$, heavy tails, strong skew, or dependence, and this finite-variance theorem does not apply when the variance is infinite. For example, averaging independent Cauchy variables with the same location and scale gives another Cauchy variable with that location and scale, so the average does not concentrate around a finite population mean. The Berry-Esseen theorem bounds the error in the CDF by $C\rho/(\sigma^3\sqrt n)$, where $\rho=\mathbb E|X-\mu|^3$ and $C<0.5$, quantifying how skewness slows convergence.

### Concentration inequalities

Concentration inequalities bound the probability that an average strays far from its mean, without assuming Gaussianity.

**Markov.** For nonnegative $X$ and $a>0$, $P(X\ge a)\le\mathbb E[X]/a$. Proof: $X\ge a\thinspace \mathbf 1[X\ge a]$; take expectations.

**Chebyshev.** $P(|X-\mu|\ge k\sigma)\le1/k^2$. Proof: apply Markov to $(X-\mu)^2$ with $a=k^2\sigma^2$.

**Chernoff.** For any $t>0$, $P(X\ge a)=P(e^{tX}\ge e^{ta})\le e^{-ta}\mathbb E[e^{tX}]$, by Markov applied to $e^{tX}$; minimize over $t$. For sums of independent variables, the moment-generating function factorizes, and the bound decays exponentially in $n$.

**Hoeffding.** For independent $X_i\in[a_i,b_i]$ and $S=\sum_iX_i$,

```math
P\big(S-\mathbb E S\ge t\big)\le\exp\Big(-\frac{2t^2}{\sum_i(b_i-a_i)^2}\Big).
```

For the mean of $n$ variables in $[0,1]$, $P(\bar X-\mu\ge\epsilon)\le e^{-2n\epsilon^2}$. Setting the right side equal to $\delta$ gives, with probability at least $1-\delta$, $\bar X-\mu< \sqrt{\log(1/\delta)/(2n)}$. With $n=10{,}000$ and $\delta=0.05$, a two-sided version gives a deviation below $\sqrt{\log(2/0.05)/20000}\approx0.0136$ in an accuracy estimate. This is a distribution-free bound of about 1.36 percentage points for independent examples. To guarantee a bound of one percentage point at the same confidence using this inequality, solve $2e^{-2n(0.01)^2}\le0.05$, which gives $n\ge18{,}445$. Correlated observations require a different analysis. Bernstein's inequality improves on Hoeffding when the variance is much smaller than the range allows.

### Where the range in Hoeffding's bound comes from

For one bounded variable $X\in[a,b]$, define $Z=X-\mathbb E X$ and let $K(\lambda)=\log\mathbb E e^{\lambda Z}$. The first derivative is the mean of $Z$ after reweighting each outcome by $e^{\lambda Z}/\mathbb E e^{\lambda Z}$. Differentiating the ratio again gives the variance under those new weights. Boundedness permits differentiation inside the expectation. The reweighting changes probabilities but keeps the same range of width $b-a$. Any distribution on that range has variance at most $(b-a)^2/4$, because its average squared distance from the midpoint is at most that number and the mean minimizes squared distance. Hence $K''(\lambda)\le(b-a)^2/4$. Since $K(0)=K'(0)=0$, integrating twice gives $K(\lambda)\le\lambda^2(b-a)^2/8$ for $\lambda\ge0$.

For independent variables, the exponential moment of the sum is the product of the individual moments. Thus the Chernoff argument above bounds the tail by $\exp(-\lambda t+\lambda^2V/8)$, where $V=\sum_i(b_i-a_i)^2$. For $V>0$, the minimizing value is $\lambda=4t/V$, found by setting the derivative of the exponent to zero. Substitution gives $\exp(-2t^2/V)$. If $V=0$, every summand is constant and a positive deviation is impossible. The lower tail follows by replacing each variable by its negative, and the two-sided bound adds the two tail probabilities. [Hoeffding, Probability Inequalities for Sums of Bounded Random Variables](https://doi.org/10.1080/01621459.1963.10500830).

## Martingales, random walks, and Markov chains

### Martingales and stopping times

A sequence $M_t$ is a martingale with respect to the information $\mathcal F_t$ available at time $t$ when $\mathbb E|M_t|< \infty$ and $\mathbb E[M_{t+1}\mid\mathcal F_t]=M_t$: given everything known so far, the next value is expected to equal the current one, a fair game. A stopping time $\tau$ is a random time whose occurrence can be decided from the information available at that time ("the first time the walk hits 0" is one; "the time of the maximum" is not). The optional stopping theorem gives $\mathbb E[M_\tau]=\mathbb E[M_0]$ under conditions such as a bounded $\tau$, or $\mathbb E[\tau]< \infty$ with bounded increments. Without such conditions it can fail: the "double your bet until you win" strategy stops at a time with $\mathbb E[M_\tau]=M_0+1$, but it requires unbounded capital and has unbounded increments. With a fair coin, the probability of needing at least $k$ bets is $2^{-(k-1)}$. Summing these probabilities over $k\ge1$ gives $\mathbb E[\tau]=2$. The finite mean stopping time alone is therefore insufficient.

**Gambler's ruin.** Start a walk at integer $i$ with $0< i< N$. Each step independently adds $+1$ or $-1$ with equal probability. Stop the first time the walk reaches 0 or $N$, and call that time $\tau$. The walk has zero expected increment, so its current position is a martingale.

First check that the walk eventually stops and has finite mean stopping time. From any position still inside the interval, a block of $N$ consecutive upward steps forces an exit. That block occurs with probability $2^{-N}$ independently of the earlier steps. After $k$ disjoint blocks of length $N$, the probability of still being inside is at most $(1-2^{-N})^k$. This geometric bound guarantees finite mean duration, though it is much larger than the exact mean.

Now stop provisionally after $t$ steps even if the walk has not exited. The random time $\min(t,\tau)$ is bounded, so the expected position there is the starting position $i$. The stopped position stays between 0 and $N$, which lets us take $t\to\infty$ in that expectation. The final position is 0 or $N$, giving $i=N P(\text{hit }N\text{ first})$, so the probability is $i/N$.

To find the duration, observe that from current position $m$ the expected next square is $[(m+1)^2+(m-1)^2]/2=m^2+1$. Thus position squared minus the number of steps is another martingale. Apply the bounded-time argument again. The stopped squares stay bounded by $N^2$, and the stopped durations increase to $\tau$ as $t$ grows. Taking limits gives $i^2=\mathbb E[M_\tau^2]-\mathbb E[\tau]=N^2(i/N)-\mathbb E[\tau]$. Therefore $\mathbb E[\tau]=i(N-i)$. For $N=4$ and $i=1$, the chance of finishing at 4 is $1/4$ and the mean duration is three steps.

### Markov chains

Let $X_t$ denote a state observed at step $t$. The **Markov property** says that once you know $X_t$, the earlier states give no additional information about $X_{t+1}$. In a time-homogeneous finite chain, the one-step probabilities also stay the same from step to step. Put $P_{ij}=P(X_{t+1}=j\mid X_t=i)$ in row $i$, column $j$ of a matrix $P$. The row sums are one because the chain takes exactly one next state.

Write the distribution at step $t$ as the row vector $\pi_t$, with entry $\pi_t(i)=P(X_t=i)$. To find the next probability of state $j$, add the joint probability of coming from each possible current state $i$. This gives $\pi_{t+1}(j)=\sum_i \pi_t(i)P_{ij}$ or $\pi_{t+1}=\pi_tP$. For example, suppose a system starts idle. From idle it becomes busy with probability $1/4$. From busy it returns to idle with probability $1/2$. After one step it is busy with probability $1/4$. After two steps, it is busy with probability $(3/4)(1/4)+(1/4)(1/2)=5/16$.

A distribution $\pi$ is **stationary** when $\pi P=\pi$. Starting the chain with that distribution leaves it unchanged at every later step. For convergence from any initial distribution, a standard sufficient condition for a finite chain is that it is irreducible and aperiodic. **Irreducible** means every state is reachable from every other through transitions of positive probability. The period of a state is the greatest common divisor of the positive numbers of steps in which it can return to itself with positive probability. **Aperiodic** means this divisor is one. When two states alternate deterministically, the chain has the stationary probabilities $(1/2,1/2)$, but starting from the first state produces a distribution that switches back and forth. Stationarity and convergence answer different questions.

**Detailed balance.** If $\pi_iP_{ij}=\pi_jP_{ji}$ for every pair, the probability flow from $i$ to $j$ in stationarity balances the reverse flow. Sum over $i$ for a fixed $j$ to get $\sum_i\pi_iP_{ij}=\pi_j\sum_iP_{ji}=\pi_j$, because the terms on the right form row $j$ of $P$. Hence $\pi$ is stationary. This sufficient condition is particularly useful when designing a sampler.

**First-step analysis.** Let $A$ be a set of target states and let $h_i$ be the expected number of steps to first reach it starting at state $i$. Then $h_i=0$ for $i\in A$. From each other state, take one step, then add the expected remaining time using the next-state probabilities. This gives $h_i=1+\sum_jP_{ij}h_j$. Before using the equations to claim a finite answer, check that the target can be reached with finite mean time from the states of interest.

For two consecutive heads, keep track of whether the current run has length zero or one and stop on length two. A tail resets the run to zero. A head takes the run from zero to one or from one to two. The expected waits $h_0,h_1$ therefore satisfy

```math
h_0=1+\tfrac12h_0+\tfrac12h_1,\qquad
h_1=1+\tfrac12h_0+\tfrac12\cdot0.
```

The mean wait is finite because every disjoint pair of flips has an independent one-in-four chance of being two heads. The second equation gives $h_1=1+h_0/2$. Inserting this into the first gives $h_0=3/2+3h_0/4$, so $h_0=6$ and $h_1=4$.

## Monte Carlo methods and sampling

### Monte Carlo estimation

Suppose you want the expected value of a function $f$ under a distribution $p$, written $\mu=\mathbb E_p[f(X)]$. If you can draw $n$ independent samples $X_i$ from $p$, estimate the expectation by $\hat\mu=n^{-1}\sum_{i=1}^n f(X_i)$. Its expectation is $\mu$, since each summand has expectation $\mu$. If $\sigma_f^2$ is the finite variance of $f(X)$, then

```math
\mathrm{Var}(\hat\mu)
=\frac{1}{n^2}\sum_{i=1}^{n}\mathrm{Var}(f(X_i))
=\frac{\sigma_f^2}{n}.
```

The standard error, $\sigma_f/\sqrt n$, is the standard deviation of this estimate over repeated sets of samples. Reducing the error by a factor of two requires four times as many draws at the same variance. The same formula holds for inputs of any dimension, but the variance of the function and the cost of each draw can increase with dimension.

**Antithetic variables.** Draw $U$ uniformly from zero to one. The reflected draw $1-U$ is also uniform. If $f$ is increasing, a large value of $f(U)$ tends to come with a small value of $f(1-U)$. If $f$ is decreasing, the trade-off is reversed. In either case the covariance is nonpositive when the variances exist. Write $Y=f(U)$ and $Y'=f(1-U)$. Their mean has variance $(\mathrm{Var}(Y)+\mathrm{Var}(Y')+2\mathrm{Cov}(Y,Y'))/4$, so a negative covariance helps. For $f(u)=u$, each pair has the exact mean $[U+(1-U)]/2=1/2$. With a different function, check whether the pairing actually reduces variance.

**Control variates.** Suppose a second quantity $g(X)$ is easy to compute on the same draws and has known mean $m_g$. The adjusted value $f(X)-c(g(X)-m_g)$ has expectation $\mu$ for any fixed coefficient $c$, since the subtracted term has mean zero. If $\mathrm{Var}(g)>0$, differentiating

```math
\mathrm{Var}(f)-2c\thinspace \mathrm{Cov}(f,g)+c^2\mathrm{Var}(g)
```

with respect to $c$ gives the minimum at $c^\ast=\mathrm{Cov}(f,g)/\mathrm{Var}(g)$. Substituting it subtracts $\mathrm{Cov}(f,g)^2/\mathrm{Var}(g)$ from the original variance. If $\mathrm{Var}(f)>0$ as well, the remaining fraction is $1-\rho_{fg}^2$, where $\rho_{fg}$ is the correlation between the two quantities. For example, with $U$ uniform on $[0,1]$, estimate $\mathbb E[U^2]$ using $g(U)=U$ and its known mean $1/2$. Both $\mathrm{Var}(U)=1/12$ and $\mathrm{Cov}(U^2,U)=1/4-(1/3)(1/2)=1/12$. So $c^\ast=1$ and the adjusted draw is $U^2-U+1/2$. It has the same mean $1/3$ and variance $1/180$, down from $4/45$ for $U^2$ alone. The simple unbiasedness argument uses a coefficient fixed before the estimation draws, which can be chosen from separate pilot draws if needed.

**Importance sampling.** Sometimes the events that contribute most to the expectation are rare under $p$. Draw from a **proposal** distribution $q$ that visits those events more often. Multiply by $p(x)/q(x)$ to correct for the change in frequency. With densities relative to the same reference measure and with $q(x)>0$ wherever $p(x)f(x)\ne0$,

```math
\mathbb E_q\left[f(X)\frac{p(X)}{q(X)}\right]
=\int f(x)\frac{p(x)}{q(x)}q(x)\thinspace dx
=\int f(x)p(x)\thinspace dx
=\mathbb E_p[f(X)].
```

The same cancellation holds with sums for discrete outcomes. A proposal that misses a region contributing to the expectation loses that region's contribution. A proposal that visits it too rarely can make the estimate noisy, because a few draws carry large weights. For independent draws the variance formula needs $\mathbb E_q[(fp/q)^2]< \infty$. When the target density is known only up to a constant, dividing the weighted sum of values by the sum of weights cancels that constant. The resulting ratio is generally biased at finite sample size. The weight-concentration diagnostic $(\sum_i w_i)^2/\sum_i w_i^2$, with $w_i=p(X_i)/q(X_i)$, helps flag a few dominating draws. It cannot detect a region the sample never visits. The same weighting idea is used in off-policy evaluation to account for the difference between the policy that generated the data and the policy being evaluated.

### Generating samples

**Inverse CDF.** A cumulative distribution function $F$ gives the probability of landing at or below each threshold. To sample from it, draw $U$ uniformly between zero and one and find the first threshold where $F$ reaches $U$. In symbols the generalized inverse is $F^{-1}(u)=\inf\lbrace x:F(x)\ge u\rbrace$. This definition also works if $F$ has flat stretches or jumps. Because $F$ is nondecreasing and right continuous, the output lies at or below $x$ precisely when $U\le F(x)$. The second event has probability $F(x)$ under a uniform draw, proving the output has the desired cumulative distribution. For discrete values 0, 1, and 2 with masses 0.2, 0.5, and 0.3, the cutoffs are 0.2, 0.7, and 1. A draw of 0.6 maps to 1.

**Gumbel-max.** If $g_i$ are independent standard Gumbel variables ($g=-\log(-\log U)$ with $U$ uniform), then $\arg\max_i(\log p_i+g_i)$ is distributed as Categorical($p$). The proof is short once the expression is rewritten. Since $\log p_i+g_i=-\log\left(-\log U_i/p_i\right)$, and $-\log$ is decreasing, the largest perturbed score belongs to the smallest $E_i=-\log U_i/p_i$. Each $-\log U_i$ is exponential with rate 1, so $E_i$ is exponential with rate $p_i$. The minimum of independent exponentials is a race. Index $k$ wins with probability

```math
\int_0^\infty p_ke^{-p_kt}\prod_{j\ne k}e^{-p_jt}\thinspace dt=\frac{p_k}{\sum_jp_j},
```

the density of $E_k$ at $t$ times the chance that every other time exceeds $t$. That is exactly $p_k$ when the probabilities sum to one, and the trick works equally with unnormalized weights. Sampling becomes an argmax of perturbed logits, which parallelizes well and, with the argmax relaxed to a softmax at temperature $\tau$, gives the Gumbel-softmax estimator for differentiating through discrete choices.

**Rejection sampling.** Suppose a normalized target density $p$ is bounded above by $Mq$ for a proposal density $q$ you can sample from. Here $M\ge1$ is a constant valid across the whole support. Draw $x$ from $q$ and an independent uniform number $U$ on $[0,1]$. Accept $x$ if $U\le p(x)/(Mq(x))$. The joint probability density of drawing $x$ and accepting is $q(x)p(x)/(Mq(x))=p(x)/M$. Integrating over $x$ gives acceptance probability $1/M$. Conditional on acceptance, divide by that probability to get $p(x)$. This is an exact sampler when the envelope is valid. Even a modest envelope factor in each of many independent dimensions can give a large product factor $M$, so checking acceptance matters in high dimension.

**Markov chain Monte Carlo.** If the target density is given up to a constant, write $p(x)=\tilde p(x)/Z$ where $Z=\int\tilde p(x)\thinspace dx$ is finite and positive. Metropolis–Hastings constructs a chain with target $p$ as a stationary distribution. From a current point $x$ of positive target density, propose a point $x'$ with conditional density $q(x'\mid x)$. Accept with probability

```math
\alpha(x,x')=\min\left(1,\frac{\tilde p(x')q(x\mid x')}{\tilde p(x)q(x'\mid x)}\right).
```

On rejection keep $x$. To see why the rule works, multiply the acceptance probability by $p(x)q(x'\mid x)$. For different states the resulting probability flow is

```math
p(x)q(x'\mid x)\alpha(x,x')
=\min\bigl(p(x)q(x'\mid x),p(x')q(x\mid x')\bigr).
```

The flow is the same when $x$ and $x'$ are exchanged. This is detailed balance. Rejected moves stay where they started and already balance themselves. Both terms use the same factor $1/Z$, which cancels when computing the acceptance ratio. Stationarity alone does not ensure the chain can explore all parts of the target distribution, so also check whether the proposal allows movement between regions.

Gibbs sampling proposes a new value for one coordinate by drawing exactly from its conditional target distribution given the other coordinates. Both the forward and reverse moves keep those other coordinates fixed. Writing their shared marginal probability outside the two coordinate-conditionals makes the two flows identical, so the acceptance probability is one. Hamiltonian Monte Carlo instead uses gradients to construct longer moves, as derived later. A related proposal uses a short drift in the gradient direction and a Gaussian perturbation: $x'=x+(\epsilon/2)\nabla\log p(x)+\sqrt{\epsilon}\thinspace z$, where $\epsilon>0$ is the step size and $z$ is a standard Gaussian vector. Applying the acceptance test corrects the error introduced by discretizing the continuous Langevin dynamics. Langevin updates also appear in score-based generative models, where the **score** means the gradient of log density with respect to the input.

In any of these chains, successive samples can resemble each other. A long run in one region can look stable while missing another region entirely. Compare chains from different starting points, estimate the uncertainty of the particular average you need, and check how that uncertainty changes when you run longer. The mixing section below derives how serial dependence changes the variance.

### Sample uniformly from a stream of unknown length

Suppose a stream arrives one record at a time and you can store only $k$ records, where $k$ is a positive integer. The items are identified by their positions. Two records with equal values still count as two items. Keep the first $k$ records. When record $i>k$ arrives, generate an integer uniformly from 1 to $i$. If it is at most $k$, replace that slot with the new record. Otherwise leave the sample, called the **reservoir**, as it is. This uses $k$ stored records and presents $k/i$ probability of admitting record $i$.

An old record was present before this update with probability $k/(i-1)$. If present, exactly one of the $i$ equally likely draws replaces its slot, so the probability it survives is $(i-1)/i$. Multiplying gives $(k/(i-1))((i-1)/i)=k/i$, the same inclusion probability as the new record. This proves equal inclusion probabilities by induction. The stronger guarantee is that every set of $k$ positions among the first $i$ is equally likely. Suppose this was true at $i-1$. A set that excludes $i$ must have been present already and then left unchanged, with probability

```math
\frac1{\binom{i-1}{k}}\thinspace \frac{i-k}{i}=\frac1{\binom{i}{k}}.
```

For a target set containing $i$, exactly $i-k$ old positions could have occupied the slot that $i$ replaces. Each resulting predecessor set had probability $1/\binom{i-1}{k}$. From each one, the chance of replacing the required slot is $1/i$. The sum is again $(i-k)/(i\binom{i-1}{k})=1/\binom{i}{k}$. If the stream ends before $k$ items arrive, the sample consists of every item. The guarantee is for a fixed stream prefix or an end independent of the sampling choices. A rule that stops as soon as the reservoir contains a preferred item changes what you are conditioning on.

### Gradients of expectations: score function and reparameterization

Many objectives have the form $\nabla_\theta\mathbb E_{x\sim p_\theta}[f(x)]$, where the distribution itself depends on $\theta$. Two estimators exist.

**The score-function (likelihood-ratio, REINFORCE) estimator.** Using $\nabla_\theta p_\theta=p_\theta\nabla_\theta\log p_\theta$,

```math
\nabla_\theta\mathbb E_{p_\theta}[f(x)]=\int f(x)\nabla_\theta p_\theta(x)\thinspace dx=\mathbb E_{p_\theta}\big[f(x)\thinspace \nabla_\theta\log p_\theta(x)\big].
```

It needs only samples and the gradient of the log-density, works for discrete $x$ and nondifferentiable $f$, and has high variance. The score has zero mean,

```math
\mathbb E_{p_\theta}[\nabla_\theta\log p_\theta(x)]=\int\nabla_\theta p_\theta(x)\thinspace dx=\nabla_\theta\int p_\theta(x)\thinspace dx=\nabla_\theta1=0,
```

under conditions allowing the exchange of derivative and integral, so subtracting any constant baseline $b$ from $f$ leaves the estimator unbiased while potentially reducing its variance. This is the baseline of policy gradients.

**The reparameterization (pathwise) estimator.** If $x=g_\theta(\epsilon)$ with $\epsilon\sim p(\epsilon)$ not depending on $\theta$, for example $x=\mu+\sigma\epsilon$ with $\epsilon\sim\mathcal N(0,1)$, then

```math
\nabla_\theta\mathbb E_{p_\theta}[f(x)]=\mathbb E_\epsilon\big[\nabla_\theta f(g_\theta(\epsilon))\big],
```

computed by ordinary backpropagation through $g$. It requires a differentiable $f$ and a continuous reparameterizable distribution, and it usually has much lower variance because it uses the gradient of $f$. It is the trick that makes variational autoencoders trainable (Chapter 22). For a one-dimensional illustration, estimate $\frac{d}{d\mu}\mathbb E[x^2]$ with $x\sim\mathcal N(\mu,1)$, whose true value is $2\mu$. The pathwise estimator is $2x$, with variance 4. The score-function estimator is $x^2(x-\mu)$, whose variance at $\mu=0$ is $\mathbb E[x^6]=15$ and grows with $\mu$.

## Fisher information

Suppose a probability model has parameter column $\theta$ and assigns an observed value $x$ probability or density $p_\theta(x)$. The **score** $s_\theta(x)=\nabla_\theta\log p_\theta(x)$ is the gradient of the log likelihood for one observation. Its $i$-th entry describes how the log likelihood changes when only the $i$-th parameter changes.

Assume the support is fixed, the probabilities or densities are positive on that support, and the derivatives can be passed under the integral. The same argument uses sums for discrete outcomes. Since $\int p_\theta(x)\thinspace dx=1$, its derivative is zero. Inside the integral, $\nabla_\theta p_\theta=p_\theta s_\theta$ by the derivative of the logarithm. Hence $\mathbb E_{p_\theta}[s_\theta]=0$. This proof needs the support and differentiation assumptions. If the support moves with $\theta$, differentiating an integral can introduce a boundary term.

The **Fisher information** for one observation is the covariance of the score,

```math
F(\theta)=\mathbb E_{p_\theta}[s_\theta s_\theta^\top].
```

The mean is zero, so the covariance takes this simple form. To get the equivalent Hessian formula when second derivatives can also pass under the integral, differentiate the identity $\mathbb E[s_i]=0$ with respect to parameter $\theta_j$. The derivative of $p_\theta s_i$ has two pieces: $p_\theta s_j s_i$ from changing the density, and $p_\theta\partial s_i/\partial\theta_j$ from changing the score. Their integrated sum is zero. Collecting these identities gives $F(\theta)=-\mathbb E_{p_\theta}[\nabla_\theta^2\log p_\theta(X)]$.

For a coin with heads probability $p\in(0,1)$, the score for heads is the derivative of $\log p$, or $1/p$. The score for tails is $-1/(1-p)$. Their mean is $p/p-(1-p)/(1-p)=0$. Taking the weighted mean of their squares gives $p/p^2+(1-p)/(1-p)^2=1/[p(1-p)]$. This measures sensitivity in the probability coordinate $p$. If the parameter instead is the log-odds $\theta=\log(p/(1-p))$, then $dp/d\theta=p(1-p)$. Squaring this factor in the score variance gives information $p(1-p)$ in the log-odds coordinate. The two quantities describe the same model with different units for a parameter change.

For a small change $\delta$, the KL divergence from $p_\theta$ to $p_{\theta+\delta}$ is the expectation, under the first distribution, of $\log p_\theta(X)-\log p_{\theta+\delta}(X)$. Expanding the second log likelihood in $\delta$ gives a linear term with mean zero and a quadratic term $-\tfrac12\delta^\top\mathbb E[\nabla^2\log p_\theta(X)]\delta$. Under the same interchange conditions and a suitable Taylor remainder bound this is $\tfrac12\delta^\top F(\theta)\delta+o(\lVert\delta\rVert^2)$. This is why using the Fisher as a local measure of step size accounts for how much a parameter update changes the distribution. A covariance estimated using observed labels can differ from this model expectation if the model's label probabilities are inaccurate.


## Information theory

### Surprisal and entropy

The surprisal of an outcome is $I(x)=-\log p(x)$. Certain events carry no information ($-\log1=0$), rare events carry much, and information from independent events adds, because $-\log[p(x)p(y)]=-\log p(x)-\log p(y)$. The logarithm is what turns multiplicative probabilities into additive information. With base-2 logarithms the unit is the bit: a fair coin flip carries 1 bit.

The Shannon entropy is the expected surprisal,

```math
H(p)=-\sum_xp(x)\log p(x)=\mathbb E_{x\sim p}[-\log p(x)].
```

A deterministic distribution has entropy zero because the only outcome with positive probability has surprisal $-\log 1=0$. Terms with probability zero contribute zero to the average: $-t\log t\to0$ as $t\downarrow0$. A uniform distribution on $K$ outcomes has entropy $\log K$, since each outcome has that surprisal. To prove the upper bound for any distribution on the same $K$ possible outcomes, let $S$ contain only the outcomes with positive probability. If $X$ is drawn from $p$, then $1/p(X)$ is defined with probability one. Its mean is $\sum_{x\in S}p(x)/p(x)=|S|$. Concavity of the logarithm gives

```math
H(p)=\mathbb E\log(1/p(X))\le\log\mathbb E[1/p(X)]=\log|S|\le\log K.
```

Equality in the first inequality requires a constant $1/p(X)$, since the logarithm is strictly concave. Equality in the second requires positive mass on all $K$ outcomes. Thus the uniform distribution on all $K$ is the only one that attains the upper bound.

For a coin with heads probability $p$, the two surprisal values give $-p\log p-(1-p)\log(1-p)$ directly. This coincides with zero at $p=0$ and $p=1$, and reaches $\log2$ at $p=1/2$. Here $\log$ denotes the natural logarithm, so the units are nats. Dividing by $\log2$ converts the result to bits.

The source-coding interpretation concerns the average cost of encoding a long sequence. For independent symbols drawn from a fixed distribution, entropy in bits is the limiting optimum expected code length per symbol for lossless block coding. A single binary codeword has an integer length. Coding blocks of symbols spreads that rounding cost over many symbols, which is why the limiting statement can give a fractional number of bits per symbol.

### Jensen's inequality

For a convex $\varphi$, $\varphi(\mathbb E[X])\le\mathbb E[\varphi(X)]$; for a concave $\varphi$ the inequality reverses. Proof: a convex function lies above its tangent line at $\mathbb E[X]$, $\varphi(x)\ge\varphi(\mathbb E X)+c(x-\mathbb E X)$; taking expectations kills the linear term. Since $\log$ is concave, $\mathbb E[\log X]\le\log\mathbb E[X]$, the inequality behind the evidence lower bound of variational inference (Chapter 22) and EM (Chapter 10).

### Cross-entropy and the Kullback-Leibler divergence

If data come from $p$ but we encode or predict them with $q$, the expected surprisal is the cross-entropy

```math
H(p,q)=-\sum_xp(x)\log q(x).
```

The Kullback-Leibler divergence measures the excess,

```math
D_{\mathrm{KL}}(p\Vert q)=\sum_xp(x)\log\frac{p(x)}{q(x)}=H(p,q)-H(p),
```

so

```math
H(p,q)=H(p)+D_{\mathrm{KL}}(p\Vert q).
```

The derivation is one line: $D_{\mathrm{KL}}(p\Vert q)=\sum_xp\log p-\sum_xp\log q=-H(p)+H(p,q)$.

**Nonnegativity (Gibbs' inequality).** $D_{\mathrm{KL}}(p\Vert q)\ge0$, with equality if and only if $p=q$. Proof using $\log z\le z-1$ (the tangent-line bound for the concave log): summing over the support of $p$,

```math
-D_{\mathrm{KL}}(p\Vert q)=\sum_xp(x)\log\frac{q(x)}{p(x)}\le\sum_xp(x)\Big(\frac{q(x)}{p(x)}-1\Big)=\sum_{x:p(x)>0}q(x)-1\le0.
```

Equality requires $q(x)/p(x)=1$ wherever $p(x)>0$ and no $q$-mass outside the support of $p$.

**Why minimizing cross-entropy is maximum likelihood.** For training, $p$ is the data distribution and $q=p_\theta$ is the model. Since $H(p)$ does not depend on $\theta$, minimizing the expected cross-entropy $\mathbb E_p[-\log p_\theta(x)]$ is the same as minimizing $D_{\mathrm{KL}}(p\Vert p_\theta)$. Replacing $p$ by the empirical distribution of a training set turns the expectation into the average negative log-likelihood $-\frac1N\sum_i\log p_\theta(x_i)$. Maximum likelihood, minimizing negative log-likelihood, and minimizing cross-entropy are therefore one principle described three ways. For classification with one-hot labels, $H(p,q)=-\log q_y$, the familiar loss. The decomposition also says that the best achievable cross-entropy is the data entropy $H(p)$ (or the conditional entropy $H(Y\mid X)$ for supervised learning): a perfect model of an inherently noisy process still has positive loss.

**Asymmetry and its consequences.** KL divergence is not symmetric and not a metric. The forward direction $D_{\mathrm{KL}}(p\Vert q)$, used by maximum likelihood, averages over $p$ and penalizes heavily wherever $p>0$ but $q\approx0$; to avoid infinite loss, $q$ must cover all of $p$'s mass ("mass-covering", or "zero-avoiding"). The reverse direction $D_{\mathrm{KL}}(q\Vert p)$, used by standard variational inference, averages over $q$ and penalizes $q$ for placing mass where $p\approx0$, so a restricted $q$ tends to lock onto one mode of a multimodal $p$ ("mode-seeking", or "zero-forcing"). Fitting a single Gaussian to a mixture of two well-separated Gaussians illustrates the difference: forward KL gives a broad Gaussian spanning both modes, including the empty region between them; reverse KL gives a narrow Gaussian on one mode. The exact behaviour depends on the approximating family, so the labels are tendencies. In RLHF (Chapter 35), the penalty $D_{\mathrm{KL}}(\pi\Vert\pi_{\mathrm{ref}})$ is a reverse KL from the policy's point of view, which allows the policy to concentrate on a subset of the reference model's behaviours.

**KL between Gaussians.** For univariate Gaussians,

```math
D_{\mathrm{KL}}\big(\mathcal N(\mu_1,\sigma_1^2)\Vert\mathcal N(\mu_2,\sigma_2^2)\big)=\log\frac{\sigma_2}{\sigma_1}+\frac{\sigma_1^2+(\mu_1-\mu_2)^2}{2\sigma_2^2}-\frac12.
```

*Derivation.* $\log\frac{p_1(x)}{p_2(x)}=\log\frac{\sigma_2}{\sigma_1}-\frac{(x-\mu_1)^2}{2\sigma_1^2}+\frac{(x-\mu_2)^2}{2\sigma_2^2}$. Take expectations under $p_1$: $\mathbb E[(x-\mu_1)^2]=\sigma_1^2$, and $\mathbb E[(x-\mu_2)^2]=\sigma_1^2+(\mu_1-\mu_2)^2$ (variance plus squared bias). Substituting gives the formula. The VAE's KL term is the special case $\mu_2=0$, $\sigma_2=1$, summed over latent dimensions: $\frac12\sum_j(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1)$. In $d$ dimensions,

```math
D_{\mathrm{KL}}(\mathcal N_1\Vert\mathcal N_2)=\frac12\Big[\mathrm{tr}(\Sigma_2^{-1}\Sigma_1)+(\mu_2-\mu_1)^\top\Sigma_2^{-1}(\mu_2-\mu_1)-d+\log\frac{\det\Sigma_2}{\det\Sigma_1}\Big].
```

### Joint and conditional entropy, mutual information

Take two discrete variables $X$ and $Y$ with finite sets of possible values. Write $p(x,y)$ for the probability of a particular pair, and $p(y)$ for the probability of the second value alone. The joint entropy $H(X,Y)$ is the average of $-\log p(x,y)$ over the possible pairs. Once you know $Y=y$, the entropy of $X$ uses the conditional probabilities $p(x\mid y)$. To find the average uncertainty left after learning $Y$, weight each conditional entropy by $p(y)$:

```math
H(X\mid Y)=\sum_{y:p(y)>0}p(y)H(X\mid Y=y)
          =-\sum_{(x,y):p(x,y)>0}p(x,y)\log p(x\mid y).
```

Write $p(x,y)=p(y)p(x\mid y)$ inside the logarithm in $H(X,Y)$. The logarithm splits into two terms. Summing the $-\log p(y)$ term over $x$ gives $H(Y)$. The other term is $H(X\mid Y)$. Thus $H(X,Y)=H(Y)+H(X\mid Y)$.

The **mutual information** compares the actual joint law with the joint law that would result from independently drawing the same two marginals. Expanding this KL divergence shows how it measures uncertainty reduction:

```math
\begin{aligned}
I(X;Y)
&=\sum_{(x,y):p(x,y)>0}p(x,y)\log\frac{p(x,y)}{p(x)p(y)}\cr
&=\sum_{(x,y):p(x,y)>0}p(x,y)\big[\log p(x\mid y)-\log p(x)\big]\cr
&=H(X)-H(X\mid Y).
\end{aligned}
```

The first line is symmetric in $X,Y$, so this is also $H(Y)-H(Y\mid X)$. As a KL divergence it is nonnegative, with equality only if $p(x,y)=p(x)p(y)$ everywhere. Hence conditioning never increases entropy on average. A particular observation can still increase uncertainty. For example, observing that a strongly favored outcome failed may leave several alternatives that are nearly equally likely.

For a concrete nonlinear dependence, take $X$ uniform on $\lbrace-1,0,1\rbrace$ and set $Y=X^2$. The covariance is zero because $\mathbb E X=0$ and $\mathbb E[XY]=\mathbb E[X^3]=0$. But $Y$ is determined once $X$ is known. Thus $H(Y\mid X)=0$ and the mutual information is all of $Y$'s entropy, $-\frac13\log\frac13-\frac23\log\frac23\approx0.636$ nats.

**The data-processing inequality.** Suppose you first observe $Y$ and then produce a summary $Z$ from it. The summary can use additional randomness, provided its distribution conditional on $Y$ does not depend on $X$. Then $H(X\mid Y,Z)=H(X\mid Y)$ because $Z$ provides no additional information about $X$ given $Y$. Apply the entropy-reduction result within each group $Z=z$ and average over those groups. It gives $H(X\mid Z)\ge H(X\mid Y,Z)$. Therefore

```math
I(X;Z)=H(X)-H(X\mid Z)
\le H(X)-H(X\mid Y,Z)
=I(X;Y).
```

A representation built only from its preceding layer obeys this comparison for any target that influences it only through that layer. To measure loss of useful information, choose the target explicitly, such as a label. For continuous deterministic representations the information about the entire input may be infinite, so subtracting successive values need not make sense. A contrastive objective such as InfoNCE estimates a lower bound for information between paired views under its sampling assumptions. Its batch of $N$ candidates also caps the numerical bound at $\log N$, since each summand is the log of $N$ times a predicted probability.

### Differential entropy

A continuous variable assigns probability to intervals. If it has density $p$, define its **differential entropy** by $h(X)=-\int p(x)\log p(x)\thinspace dx$ when the integral is defined. For $X$ uniform on $[0,a]$ with $a>0$, calculate the value directly:

```math
h(X)=-\int_0^a\frac1a\log\frac1a\thinspace dx=\log a.
```

It is negative when the interval has length less than one in the chosen units. In fact, for $Y=cX$ with $c\ne0$, its density is $p_Y(y)=p(y/c)/|c|$. Substitute $y=cx$ into the entropy integral. The factor $|c|$ from the integration measure cancels the density's factor $1/|c|$, while $\log[p(x)/|c|]=\log p(x)-\log|c|$. Thus $h(cX)=h(X)+\log|c|$. Changing units changes differential entropy.

Among densities on $\mathbb R$ with given mean $\mu$ and positive variance $\sigma^2$, the Gaussian density $g$ maximizes differential entropy. For any competing density $q$ with those same moments,

```math
-\mathbb E_q[\log g(X)]
=\tfrac12\log(2\pi\sigma^2)
  +\frac{\mathbb E_q[(X-\mu)^2]}{2\sigma^2}
=\tfrac12\log(2\pi\sigma^2)+\tfrac12.
```

The right side equals $h(g)$ because the same calculation holds when $q=g$. The KL identity $D_{\mathrm{KL}}(q\Vert g)=-h(q)-\mathbb E_q[\log g(X)]$ then gives $h(q)=h(g)-D_{\mathrm{KL}}(q\Vert g)\le h(g)=\tfrac12\log(2\pi e\sigma^2)$ whenever $h(q)$ is finite. If it is $-\infty$, the bound holds directly. KL divergence and mutual information can be infinite, but when the same invertible change of coordinates is applied to the laws being compared, the density factors from that change cancel in their probability ratio.

### Other divergences

The **Jensen–Shannon divergence** $\mathrm{JS}(p,q)=\frac12D_{\mathrm{KL}}(p\Vert m)+\frac12D_{\mathrm{KL}}(q\Vert m)$, with $m=\frac12(p+q)$, compares both distributions with their average. It is symmetric and bounded by $\log2$, and the original GAN objective minimizes it. **Total variation**, $\mathrm{TV}(p,q)=\frac12\sum_x|p(x)-q(x)|$, is the largest difference in probability the two distributions can assign to any event. KL, JS and TV are all **$f$-divergences**, $D_f(p\Vert q)=\mathbb E_q[f(p/q)]$ for a convex $f$ with $f(1)=0$: $f(r)=r\log r$ gives KL and $f(r)=\frac12|r-1|$ gives TV. **Pinsker's inequality**, $\mathrm{TV}(p,q)\le\sqrt{D_{\mathrm{KL}}(p\Vert q)/2}$, links KL to total variation. For a fair coin against one with heads probability 0.6, $\mathrm{TV}=0.1$ and $D_{\mathrm{KL}}=0.5\log\frac{0.5}{0.6}+0.5\log\frac{0.5}{0.4}\approx0.0204$, so Pinsker's bound is $\sqrt{0.0102}\approx0.101$, nearly tight.

The **Wasserstein-1 distance** is the least average distance mass must move to turn $p$ into $q$. On the real line it equals $\int|F_p(x)-F_q(x)|\thinspace dx$, the area between the two cumulative distribution functions. The difference from the $f$-divergences shows up for distributions that do not overlap. Take a point mass at 0 and a point mass at $\theta\ne0$. KL is infinite, JS equals $\log2$, and TV equals 1, whatever $\theta$ is. None of them says whether the two points are close. The Wasserstein-1 distance is $|\theta|$, which shrinks smoothly as the points approach. This is why the JS-based GAN objective gives a generator no useful gradient when the real and generated distributions do not overlap. The Wasserstein distance, used in WGANs and related to the transport view of flow matching, still does.

**Checks for the distribution and divergence examples above.**

```python
import numpy as np
rng = np.random.default_rng(301)
a0, b0, s, f = 1, 1, 7, 3
print("Beta posterior", (a0 + s, b0 + f), "mean", round((a0 + s) / (a0 + s + b0 + f), 3), "versus MLE", s / (s + f))
p = np.array([0.5, 0.3, 0.2]); n = 200_000
gumbel = np.argmax(np.log(p) + -np.log(-np.log(rng.random((n, 3)))), axis=1)
race = np.argmin(-np.log(rng.random((n, 3))) / p, axis=1)
print("Gumbel-max frequencies", np.bincount(gumbel, minlength=3) / n, "| exponential race", np.bincount(race, minlength=3) / n)
nu = 5; T = rng.standard_normal(n) / np.sqrt(rng.chisquare(nu, n) / nu)
print(f"Student t with nu = 5 from the scale mixture: sample variance {T.var():.3f}, formula {nu / (nu - 2):.3f}")
lam1, lam2 = 2.0, 3.0; S = rng.poisson(lam1, n) + rng.poisson(lam2, n)
print(f"sum of Poissons: mean {S.mean():.3f}, variance {S.var():.3f}, third central moment {np.mean((S - S.mean()) ** 3):.3f} (all cumulants 5)")
kl = 0.5 * np.log(0.5 / 0.6) + 0.5 * np.log(0.5 / 0.4)
print(f"fair coin vs 0.6: TV 0.1, KL {kl:.4f}, Pinsker bound {np.sqrt(kl / 2):.4f}")
```

### Perplexity, bits per token, and compression

For a sequence of $T$ tokens, the average negative log-likelihood $L=-\frac1T\sum_t\log p(x_t\mid x_{< t})$ (in nats) defines the perplexity

```math
\mathrm{PPL}=e^L.
```

If the model spreads probability uniformly over $k$ candidates at every step, $L=\log k$ and $\mathrm{PPL}=k$, so perplexity reads as an effective branching factor. Dividing $L$ by $\ln2$ gives bits per token. Perplexities computed with different tokenizers are not comparable, because a tokenizer with longer tokens has fewer, harder predictions per text; bits per byte or per character normalize by the length of the underlying text and allow comparison. The link to compression is exact: arithmetic coding with model $p$ encodes a sequence in about $-\log_2p(x_{1:T})$ bits, so a better language model is a better compressor. Chapter 33 continues with tokenization and evaluation.

### Temperature

A model often produces scores $z_1,\ldots,z_K$ for $K$ outcomes. These scores are called **logits**. To turn them into probabilities at temperature $T>0$, exponentiate the scaled scores and divide by their sum:

```math
p_i(T)=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}.
```

The ratio $p_i(T)/p_j(T)=e^{(z_i-z_j)/T}$ describes the effect directly. Lowering $T$ enlarges the ratio in favor of the larger score. Raising $T$ moves the ratio toward one. For finite logits the limit at large $T$ is uniform over all $K$ outcomes. For the small-temperature limit, subtract the largest score from every score before exponentiating. Every maximal score then contributes 1, and every smaller score contributes a term tending to zero. If $m$ outcomes share the largest score, they each receive limiting probability $1/m$.

You can also see why entropy is nondecreasing. Put $\beta=1/T$, $Z(\beta)=\sum_i e^{\beta z_i}$, and write $\bar z=\sum_i p_i(T)z_i$ for the average score under the resulting distribution. Substituting $\log p_i=\beta z_i-\log Z$ into the discrete entropy gives $H=\log Z-\beta\bar z$. Differentiating $\log Z$ with respect to $\beta$ gives $\bar z$. Differentiating $\bar z$ gives $\sum_i p_i z_i^2-\bar z^2$, the variance of the scores under $p(T)$. Hence $`dH/d\beta=-\beta\thinspace\mathrm{Var}_{p(T)}(z)`$, and $d\beta/dT=-1/T^2$, so $`dH/dT=\mathrm{Var}_{p(T)}(z)/T^3\ge0`$. This adjustment changes the probabilities used for sampling or calibration while leaving the underlying scores fixed.

## A probability toolkit for quantitative interviews

Quantitative researchers and research scientists are often asked short probability questions whose answers depend on a handful of standard tools: moment generating functions and the Chernoff method, Poisson processes, the coupon collector, Brownian motion, copulas, and two counting identities. This section derives each tool once, with a worked example, so that it can be used quickly under time pressure.

### Moment generating functions and the Chernoff method

The moment generating function of a random variable is $M_X(t)=\mathbb E[e^{tX}]$, defined for $t$ in an interval around zero when the expectation is finite. Its derivatives at zero give the moments, $M_X^{(k)}(0)=\mathbb E[X^k]$, and for independent variables the MGF of a sum is the product of the MGFs, $M_{X+Y}(t)=M_X(t)M_Y(t)$. That product rule makes many distributional facts one-line proofs. A Bernoulli($p$) variable has $M(t)=1-p+pe^t$, so a binomial has $(1-p+pe^t)^n$; a Poisson($\lambda$) variable has $M(t)=\exp(\lambda(e^t-1))$, and the product of two Poisson MGFs shows at once that a sum of independent Poissons is Poisson with the summed rate. When the MGF exists near zero it determines the distribution, which is the basis of one proof of the central limit theorem.

The Chernoff method turns the MGF into a tail bound. For any $t>0$, Markov's inequality applied to $e^{tX}$ gives

```math
P(X\ge a)\le e^{-ta}M_X(t),\qquad\text{so}\qquad P(X\ge a)\le\min_{t>0}e^{-ta}M_X(t).
```

Let $S$ count successes in $n$ independent Bernoulli trials, each with success probability $p$. Set a target fraction $q$ with $0< p< q<1$. The moment-generating function of $S$ is $(1-p+pe^t)^n$. Taking the logarithm of the Chernoff bound and dividing by $n$ gives an exponent per trial of

```math
\psi(t)=-tq+\log(1-p+pe^t).
```

Its derivative is $-q+pe^t/(1-p+pe^t)$, an increasing function of $t$. Setting it to zero gives $e^t=q(1-p)/(p(1-q))$, greater than one since $q>p$. At this value, $1-p+pe^t=(1-p)/(1-q)$. Substituting into $\psi$ and collecting the logarithms gives

```math
\psi(t)=-q\log\frac{q}{p}-(1-q)\log\frac{1-q}{1-p}.
```

The negative of this expression is the KL divergence from a Bernoulli law with success probability $q$ to one with parameter $p$. The probability of $S\ge nq$ is therefore at most $\exp(-n\thinspace\mathrm{KL}(q\Vert p))$. For fair coins, $n=100$ and $q=0.75$, the bound is about $2.1\times10^{-6}$. Hoeffding's bound uses only the range of each trial and gives about $3.7\times10^{-6}$. Summing the exact binomial probabilities from 75 to 100 gives about $2.8\times10^{-7}$. The comparison separates the actual probability from two guarantees that are useful when direct summation is difficult.

### Poisson processes, waiting times and the inspection paradox

A Poisson process of rate $\lambda$ has independent increments, with the number of events in an interval of length $s$ distributed as Poisson($\lambda s$). Equivalently, the gaps between events are independent exponential variables with mean $1/\lambda$. Three properties answer most interview questions. Superposition: merging independent Poisson processes with rates $\lambda_1$ and $\lambda_2$ gives a Poisson process with rate $\lambda_1+\lambda_2$, and each event comes from the first process with probability $\lambda_1/(\lambda_1+\lambda_2)$. Thinning: keeping each event independently with probability $q$ gives a Poisson process of rate $q\lambda$, independent of the discarded events. Memorylessness: given that no event has occurred by time $s$, the remaining waiting time is again exponential with mean $1/\lambda$.

The inspection paradox follows. Buses arrive as a Poisson process with one bus every ten minutes on average. A passenger arriving at a random time waits ten minutes on average, not five, by memorylessness. The interval between the previous and the next bus that contains the passenger's arrival has expected length twenty minutes, twice the average gap, because a random time is more likely to fall in a long interval than in a short one: the containing interval is length-biased, with density proportional to $xf(x)$. The same bias appears in surveys of class sizes (students experience larger classes than the average class size), in hospital lengths of stay sampled on a given day, and in measuring request latency by sampling in-flight requests. Recognizing length-biased sampling is often the whole point of such a question.

**A clock with regular arrivals.** Suppose a shuttle departs exactly every ten minutes. If you arrive at a time that is uniformly distributed within a ten-minute cycle, your wait is uniform on $[0,10]$ and has mean five minutes. Conditional on already waiting eight minutes without seeing the shuttle, the remaining wait is uniform on $[0,2]$, with mean one minute. It is not a fresh five-minute wait. The exponential waiting-time argument for a Poisson process relies on its constant rate and independent increments, neither of which describes these scheduled departures.

**Practice.** Shuttle gaps alternate between five and fifteen minutes. A passenger arrives uniformly within a 20-minute cycle. What is the average remaining wait?

**Solution.** The short gap occupies one quarter of the clock time, and the long gap occupies three quarters. Within an interval of length $g$, the remaining wait is uniform from zero to $g$, with mean $g/2$. Weighting by clock time gives $(5/20)(5/2)+(15/20)(15/2)=6.25$ minutes. If you instead pick one of the two departure times with equal probability and then sample uniformly within its next interval, the mean is $\tfrac12(5/2)+\tfrac12(15/2)=5$ minutes. These answers differ because the sampling procedures give the long interval different probabilities.

**A decision can need a quantile.** Suppose a shop orders an integer quantity $q$, demand in the period is the integer-valued random variable $D$, and each unit of shortage costs $c_u>0$ while each unit left over costs $c_o>0$. Consider ordering just one more unit. If $D\le q$, that unit is left over and adds $c_o$. If $D\ge q+1$, it avoids a shortage and saves $c_u$. There are no other cases because demand is integer. Writing $F(q)=P(D\le q)$, the expected cost change is

```math
c_o F(q)-c_u[1-F(q)]=(c_u+c_o)F(q)-c_u.
```

Keep adding units while this change is negative. The first quantity where it is nonnegative is the smallest $q$ with $F(q)\ge c_u/(c_u+c_o)$. At equality the next unit has the same expected cost, so both quantities can be optimal. This rule assumes known per-unit costs, no capacity coupling and a demand law unchanged by the decision. For example, suppose demand is 2 with probability 0.6 and 5 with probability 0.4. The mean is 3.2 and the median is 2. At shortage cost 4 and surplus cost 1, the ratio is $4/(4+1)=0.8$. The cumulative probability at 2 is 0.6, so we add units until 5. The expected cost at 2 is $0.4\cdot3\cdot4=4.8$, while at 5 it is $0.6\cdot3\cdot1=1.8$. The aim of the forecast is to support that cost comparison.

### The coupon collector

Collecting all $n$ equally likely coupons proceeds in stages. When $k$ distinct coupons have been collected, each new draw is new with probability $(n-k)/n$, so the stage length is geometric with mean $n/(n-k)$. Summing over stages,

```math
\mathbb E[T]=\sum_{k=0}^{n-1}\frac{n}{n-k}=nH_n\approx n\log n+0.577n,\qquad
\mathrm{Var}[T]=n^2\sum_{k=1}^n\frac1{k^2}-nH_n< \frac{\pi^2}{6}n^2.
```

For $n=50$, the expected number of draws is about 225, and the standard deviation is about 61. The last few coupons dominate: collecting the final coupon alone takes $n$ draws on average. The calculation answers questions about how many random samples are needed to see every class, how many hash insertions fill every bucket, or how long until every expert in a mixture-of-experts layer has received a token. When the coupons are not equally likely, rare coupons dominate further and the expectation can be much larger; the stage argument then no longer applies directly, and an integral formula or simulation is used.

### Brownian motion in five facts

Standard Brownian motion $W_t$ starts at zero, has independent Gaussian increments with $W_t-W_s\sim\mathcal N(0,t-s)$, and continuous paths. It is the scaling limit of a simple random walk with steps of size $\sqrt{\Delta t}$. Five facts cover most questions.

Scaling: $W_{ct}$ has the same distribution as $\sqrt c\thinspace W_t$, so a quantity that grows with time grows like its square root; doubling a horizon multiplies typical displacement by $\sqrt2$. Reflection principle: for $a>0$, $P(\max_{s\le t}W_s\ge a)=2P(W_t\ge a)$, because every path that reaches $a$ and ends below it can be reflected after its first hitting time into a path that ends above it. With $t=1$ and $a=1$, the probability that the running maximum exceeds one is $2(1-\Phi(1))\approx0.317$. Exit probabilities: started at zero, Brownian motion hits $a>0$ before $-b<0$ with probability $b/(a+b)$, the same answer as gambler's ruin, because $W_t$ is a martingale and optional stopping applies; the expected exit time is $ab$, from the martingale $W_t^2-t$. Quadratic variation: the sum of squared increments over a partition of $[0,t]$ converges to $t$, not to zero, which is why ordinary calculus fails and Itô's lemma contains an extra second-order term, $d(W_t^2)=2W_t\thinspace dW_t+dt$. Geometric Brownian motion: for $S_t=S_0\exp((\mu-\sigma^2/2)t+\sigma W_t)$, the mean is $S_0e^{\mu t}$ while the median is $S_0e^{(\mu-\sigma^2/2)t}$, so volatility drags the median below the mean; the $-\sigma^2/2$ term is the Itô correction.

### Copulas and the difference between correlation and dependence

Sklar's theorem states that any joint distribution of continuous variables can be written as $F(x,y)=C(F_X(x),F_Y(y))$, where $C$ is a copula, a joint distribution on $[0,1]^2$ with uniform marginals. The copula contains all the dependence; the marginals contain everything else. Two consequences are frequently tested. Rank correlations such as Spearman's $\rho$ and Kendall's $\tau$ depend only on the copula, so they are invariant to increasing transformations of each variable, while Pearson correlation is not. For $X\sim\mathcal N(0,1)$ and $Y=e^X$, the dependence is perfect and Spearman's correlation is 1, but the Pearson correlation is $1/\sqrt{e-1}\approx0.76$. Pearson correlation measures linear association and can be small for perfectly dependent variables.

The second consequence concerns extremes. The Gaussian copula has zero tail dependence: for any correlation below one, the probability that one variable is extreme given that the other is extreme vanishes in the limit. A Student $t$ copula with the same correlation has positive tail dependence. Models of joint defaults or joint market crashes built on a Gaussian copula therefore understate the probability of simultaneous extreme events, which was one of the documented weaknesses of credit models before 2008. In machine learning, the same distinction appears when modelling correlated failures of components or sensors, and when constructing multivariate conformal or quantile predictions.

### Two counting identities

Stars and bars counts the ways to write $n$ as an ordered sum of $k$ nonnegative integers: arrange $n$ stars and $k-1$ bars in a row, giving $\binom{n+k-1}{k-1}$ arrangements. The number of ways to distribute 10 identical tasks among 4 workers is $\binom{13}{3}=286$; with at least one task each, substitute $x_i=y_i+1$ to get $\binom{9}{3}=84$.

The Catalan numbers $C_n=\frac{1}{n+1}\binom{2n}{n}$ count balanced bracket sequences, binary trees with $n$ internal nodes, and lattice paths of $n$ up-steps and $n$ down-steps that never go below zero. The reflection argument proves the formula: paths that do go below zero correspond one-to-one, by reflecting the part after the first visit to $-1$, with paths that end at $-2$, of which there are $\binom{2n}{n+1}$, and $\binom{2n}{n}-\binom{2n}{n+1}=C_n$. The related ballot theorem says that if candidate A receives $a$ votes and B receives $b< a$, counted in random order, the probability that A stays strictly ahead throughout the count is $(a-b)/(a+b)$. These reflection arguments are the discrete versions of the Brownian reflection principle above.

### Executable probability-toolkit checks

```python
# Probability toolkit checks: Chernoff vs exact tail, coupon collector, reflection, copulas, counting.
def probability_toolkit_checks():
    import math, numpy as np
    from itertools import permutations
    from scipy.stats import binom, norm, spearmanr
    n, p, q = 100, .5, .75
    kl = q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))
    chernoff, hoeff, exact = math.exp(-n * kl), math.exp(-2 * n * .25**2), binom.sf(74, n, p)
    assert exact < chernoff < hoeff and abs(chernoff - 2.1e-6) < 1e-7 and abs(exact - 2.8e-7) < 1e-8
    H = sum(1 / k for k in range(1, 51))
    mean, var = 50 * H, 50**2 * sum(1 / k**2 for k in range(1, 51)) - 50 * H
    assert abs(mean - 224.96) < .01 and abs(math.sqrt(var) - 61) < 1
    rng = np.random.default_rng(0)
    steps = rng.normal(scale=math.sqrt(1 / 2000), size=(20000, 2000))
    paths = steps.cumsum(1)
    hit = np.mean(paths.max(1) >= 1)
    assert abs(hit - 2 * (1 - norm.cdf(1))) < .015                # discretization slightly lowers hits
    gaps = rng.exponential(10, size=200000); ends = gaps.cumsum()
    arrivals = rng.uniform(0, ends[-1] * .9, size=20000)
    idx = np.searchsorted(ends, arrivals)
    assert abs((ends[idx] - arrivals).mean() - 10) < .5 and abs(gaps[idx].mean() - 20) < 1
    x = rng.normal(size=100000); y = np.exp(x)
    assert abs(np.corrcoef(x, y)[0, 1] - 1 / math.sqrt(math.e - 1)) < .02 and spearmanr(x, y)[0] > .999
    assert math.comb(13, 3) == 286 and math.comb(9, 3) == 84
    def catalan_paths(m):
        count = 0
        for mask in range(1 << (2 * m)):
            if bin(mask).count('1') != m: continue
            h, ok = 0, True
            for i in range(2 * m):
                h += 1 if mask >> i & 1 else -1
                if h < 0: ok = False; break
            count += ok
        return count
    assert all(catalan_paths(m) == math.comb(2 * m, m) // (m + 1) for m in range(1, 7))
    votes = 'AAAABB'; orders = set(permutations(votes)); ahead = 0
    for o in orders:
        a = b = 0; lead = True
        for v in o:
            a += v == 'A'; b += v == 'B'
            if a <= b: lead = False; break
        ahead += lead
    assert math.isclose(ahead / len(orders), (4 - 2) / (4 + 2))
    print('Toolkit: Chernoff/Hoeffding/exact', chernoff, hoeff, exact, 'coupon mean', mean,
          'reflection estimate', hit)
probability_toolkit_checks()
```

The tail bounds, coupon moments and counting identities are exact. The reflection and inspection-paradox checks are seeded simulations; the random-walk discretization misses some crossings between grid points, which is why the tolerance on the reflection check is wider than its sampling error.

## Changing probability laws without changing the question

![Ordinary importance weighting preserves the target mean under support conditions; one-draw self-normalization does not.](../diagrams/publication-importance-laws.pdf)

Several ideas that look unrelated in ML share one operation: integrate the same function against a different measure. Importance sampling changes the sampling law, Bayesian inference changes a prior into a posterior, distribution shift changes the deployment population, and policy evaluation changes which actions are taken. The algebra is short; the support and integrability conditions determine whether it is valid.

For a random variable $X$, expectation is integration: $E_P[g(X)]=\int g(x)\thinspace P_X(dx)$. A probability density is one way to describe this integral relative to a reference measure, often Lebesgue measure on the real line. Discrete masses use counting measure. A mixture can have a point mass and a continuous component; forcing it into one ordinary continuous density can lose the atom. For example, a zero-inflated purchase amount has positive probability of exactly zero plus a distribution over positive values. A continuous density model alone assigns probability zero to the exact-zero event and therefore encodes a different observation model.

If $P$ is absolutely continuous with respect to $Q$, meaning every $Q$-null event is also $P$-null, the likelihood ratio $w=dP/dQ$ satisfies

```math
E_P[g]=E_Q[wg].
```

In a discrete problem this ratio is $p(x)/q(x)$; with common continuous densities it is the same expression almost everywhere on the relevant support. The general derivative notation, called a Radon–Nikodym derivative, is useful because it states the actual requirement: the proposal must cover all target mass relevant to the integral. It is not a derivative with respect to the numerical value of $x$.

If target outcomes have probabilities $(.25,.75)$, proposal probabilities are $(.5,.5)$ and values are $(0,4)$, the target mean is three. Proposal-weighted averaging uses weights $(.5,1.5)$ and also gives three. If the proposal assigns zero probability to the second outcome, no weight assigned to observed first outcomes can reconstruct that missing target contribution without additional information. Weight clipping does not repair absent support.

### Unbiasedness, consistency and effective sample size

With iid proposal draws, ordinary importance sampling averages $w_i g_i$. It is unbiased when the target integral is well-defined and the weights are known, but its variance is finite only when $E_Q[w^2g^2]$ is finite. A rare proposal event with a huge likelihood ratio can dominate the estimate. Knowing $E_Q[w]=1$ does not imply a finite second moment.

If the target is known only up to normalization, self-normalized importance sampling uses $\sum_iw_ig_i/\sum_iw_i$. This ratio is generally biased at finite sample size. Under suitable laws of large numbers and a nonzero finite normalizer, it is consistent. The frequently used diagnostic $(\sum_iw_i)^2/\sum_iw_i^2$ measures weight concentration for a particular set of weights; it is not a universal number of independent observations for every function $g$. A proposal can miss a rare important region while producing apparently uniform weights on the observed sample. Diagnostics cannot certify support coverage from samples that never visit the missing region.

An instructive one-sample counterexample makes finite-sample bias obvious. With one draw, the self-normalized estimate equals that draw's $g$, regardless of its positive weight. Its expectation is $E_Q[g]$, which need not equal $E_P[g]$. In the two-outcome example above it is two, whereas the target mean is three. Increasing sample size may fix this under the stated consistency conditions; calling the finite estimator “unbiased because of importance weights” is wrong.

### Pushforward distributions and Jacobians

Let $Y=g(X)$ for an invertible differentiable map in $d$ dimensions. Probability is conserved over corresponding regions. A small region near $x$ expands by $|\det Dg(x)|$, so its density decreases by that factor:

```math
p_Y(y)=p_X(g^{-1}(y))\left|\det Dg^{-1}(y)\right|.
```

The absolute value handles orientation. For a noninjective one-dimensional map, sum over regular inverse branches. If $Y=X^2$, $y>0$ has roots $\sqrt y$ and $-\sqrt y$, giving $p_Y(y)=[p_X(\sqrt y)+p_X(-\sqrt y)]/(2\sqrt y)$. Forgetting a branch can produce a density integrating to one half. At singular points, derive the distribution through a CDF or another valid transformation argument rather than mechanically dividing by a zero derivative.

The change-of-variables determinant is needed when evaluating a density after a transformation. It is not an extra factor in every pathwise Monte Carlo expectation: $E[g(T(\epsilon))]$ is directly estimated by drawing $\epsilon$ and applying $T$. Normalizing flows need the determinant because they evaluate output densities; a reparameterized sample mean can be computed without separately evaluating that density. Keep the computational goal clear.

## Conditional expectation is a random variable

Conditioning on an observed value is often written as a formula such as $E[Y\mid X=x]$. More fundamentally, $E[Y\mid\mathcal G]$ is a $\mathcal G$-measurable random variable whose integral over every event in $\mathcal G$ agrees with that of $Y$. It is a function of the available information, defined up to events of probability zero. This avoids trying to define conditioning on a zero-probability event by a naive ratio $P(A\cap B)/P(B)$.

When $Y$ has finite second moment, conditional expectation is the least-squares predictor among functions of that information. Let $m=E[Y\mid\mathcal G]$ and let $h$ be any square-integrable $\mathcal G$-measurable predictor. Expand the square:

```math
E[(Y-h)^2]=E[(Y-m)^2]+E[(m-h)^2]
+2E[(Y-m)(m-h)].
```

The final term vanishes because conditioning on $\mathcal G$ makes $m-h$ known and gives $E[Y-m\mid\mathcal G]=0$. Therefore $m$ minimizes mean squared prediction error. Taking $h=E[Y]$ produces the law of total variance. Enlarging the information set cannot increase the optimal average squared error, because the old predictor remains feasible. It does not imply that every conditional variance at every observed value decreases pointwise for arbitrary non-Gaussian models.

This projection identity explains why Rao–Blackwellization improves an unbiased estimator: replace it by its expectation given a suitable statistic, preserving its mean and removing the conditional-variance component. It also explains why conditioning on a model's own prediction can yield aggregate calibration without recovering all predictive information in $X$. A constant base-rate predictor can be calibrated but still leave reducible error.

## Limits and differentiation: check the exchange

A samplewise limit and the limit of expectations need not agree. Let $U$ be uniform on $(0,1)$ and $Z_n=n\mathbf 1\lbrace U<1/n\rbrace$. Then $Z_n\to0$ almost surely, but $E[Z_n]=1$ for every $n$. Rare outcomes become increasingly large. This is a concrete warning against concluding that a vanishing observed training residual or almost-sure pathwise term may be dropped inside an expected objective without a domination or uniform-integrability argument.

Dominated convergence provides one sufficient condition: if $Z_n\to Z$ almost surely and $|Z_n|\le H$ for an integrable common $H$, then expectations converge. Monotone convergence applies to nondecreasing nonnegative sequences. These are different theorems with different assumptions. A Gaussian-looking histogram at one sample size verifies neither.

Likewise, the score-function identity

```math
\nabla_\theta E_{p_\theta}[f_\theta(X)]
=E_{p_\theta}[\nabla_\theta f_\theta(X)+f_\theta(X)\nabla_\theta\log p_\theta(X)]
```

requires conditions allowing differentiation under the integral and an appropriate support treatment. For $X\sim\mathrm{Uniform}(0,\theta)$, $E[X]=\theta/2$ has derivative $1/2$. The interior score is $-1/\theta$, which alone would give $E[X(-1/\theta)]=-1/2$. The missing moving-boundary term is one. Reparameterizing $X=\theta U$ with $U\sim\mathrm{Uniform}(0,1)$ directly gives the correct pathwise derivative $E[U]=1/2$. This counterexample is particularly useful in policy-gradient and likelihood interviews: an identity does not become valid merely because a log density can be differentiated at interior sample points.

For fixed-support regular models, $E[\nabla\log p_\theta]=0$ follows by differentiating the normalizer. That property justifies subtracting a baseline in a score estimator, provided the baseline does not introduce the forbidden action dependence and the expectations exist. The support-changing uniform family is a warning against transporting the regularity result blindly.

## Anytime-valid testing from a nonnegative martingale

Consider iid Bernoulli observations and the simple null $p=p_0\in(0,1)$. Against a fixed alternative $p_1\in(0,1)$, the likelihood ratio after $t$ observations with $S_t$ successes is

```math
E_t=\left(\frac{p_1}{p_0}\right)^{S_t}
\left(\frac{1-p_1}{1-p_0}\right)^{t-S_t},\qquad E_0=1.
```

Under the null, conditional expectation of the next multiplicative factor is $p_0(p_1/p_0)+(1-p_0)[(1-p_1)/(1-p_0)]=1$. Thus $E_t$ is a nonnegative martingale. For a bounded first-crossing time, stopped expectation is at most one; on a crossing of $1/\alpha$, the stopped value is at least $1/\alpha$. Markov's argument gives the crossing bound. Passing to increasing finite horizons yields Ville's inequality,

```math
P_{p_0}\left(\sup_{t\ge0}E_t\ge1/\alpha\right)\le\alpha.
```

Rejecting when the running process crosses $1/\alpha$ therefore controls the probability of ever rejecting this simple null, even when the stopping time depends on the data. This is a construction with a proof, rather than an instruction to “use a sequential test.” A nonnegative supermartingale with initial expectation at most one gives the same inequality.

A mixture over alternatives with weights chosen before seeing the data remains a nonnegative martingale under the simple null. Choosing the best alternative after observing the entire path and reporting its unadjusted likelihood ratio does not preserve this proof. Predictable betting can choose the next alternative based only on past information, with each new factor normalized under the null. Dependence, nonstationarity and composite nulls require a construction that remains valid for their specified model; the iid Bernoulli proof is not a license to monitor every adaptive business metric with the same formula.

Confidence sequences invert a family of such valid tests: retain parameter values not rejected by their corresponding processes. Simultaneous coverage then permits optional stopping. In practice, one must still choose a useful effect scale and account for delayed or selectively observed outcomes. Statistical validity does not remove the need for experimental design.

**Exercise 3.P1 (the missing branch).** A symmetric continuous random variable is squared. Why is $p_X(\sqrt y)/(2\sqrt y)$ incomplete? **Solution.** Both positive and negative square roots map to $y$. The correct density sums both transformed contributions. For a symmetric density the missing formula has half the required mass.

**Exercise 3.P2 (zero support).** A deployed policy never takes action B, but the proposed policy takes it half the time. Can inverse-propensity weighting alone estimate the proposed value? **Solution.** No. The required action outcomes have no logging-policy support. A model-based assumption, new exploration data or a restricted target policy is needed. A finite weight cap cannot create unobserved counterfactual outcomes.

**Exercise 3.P3 (pathwise limits).** For $Z_n$ above, compute $P(Z_n>1/2)$ and $E[Z_n]$. **Solution.** The probability is $1/n$ for positive integer $n$, tending to zero, while the expectation is one. Convergence in probability does not by itself give convergence of expectations. The growing tail prevents an integrable common bound of the required kind.

**Exercise 3.P4 (a valid mixture).** Two null-valid nonnegative martingales start at one. Is their equal-weight mixture also valid for the crossing rule? What about their maximum? **Solution.** The mixture remains a nonnegative martingale starting at one by linearity of conditional expectation. The maximum does not generally have that property; selecting whichever wins creates multiplicity. A union-bound correction or a separately proved process is needed.

### Laboratory: exact probability calculations and path enumeration

```python
import itertools
import math
import numpy as np

p3_target = np.array([.25, .75])
p3_proposal = np.array([.5, .5])
p3_values = np.array([0., 4.])
p3_weights = p3_target/p3_proposal
assert np.isclose(p3_target @ p3_values, 3)
assert np.isclose(p3_proposal @ (p3_weights*p3_values), 3)
# With a single draw, self-normalization cancels the sole positive weight.
assert np.isclose(p3_proposal @ p3_values, 2)

# Enumerate every Bernoulli path, so the crossing probability is exact at this horizon.
def p3_exact_crossing_probability(horizon, null=.5, alternative=.8, alpha=.2):
    total = 0.0
    for path in itertools.product((0, 1), repeat=horizon):
        likelihood_ratio, probability, crossed = 1.0, 1.0, False
        for outcome in path:
            probability *= null if outcome else 1-null
            likelihood_ratio *= (alternative/null if outcome else
                                 (1-alternative)/(1-null))
            crossed |= likelihood_ratio >= 1/alpha
        total += probability*crossed
    return total

p3_crossing = p3_exact_crossing_probability(12)
assert 0 <= p3_crossing <= .2+1e-12
# Check one-step null normalization and the moving-support derivative.
assert math.isclose(.5*(.8/.5)+.5*(.2/.5), 1)
p3_theta = 2.0
p3_interior_score_term = -(.5*p3_theta)/p3_theta
assert math.isclose(p3_interior_score_term, -.5)
assert math.isclose(p3_interior_score_term+1, .5)
print('Importance laws, self-normalization bias and exact anytime crossing bound: pass')
```


## The second layer: sharper concentration, rates, mixing, coding and variational bounds

The earlier sections state the classical results: Chebyshev and Hoeffding, the central limit theorem, detailed balance, entropy and the Kullback–Leibler divergence. An expert interviewer asks what comes next. When is Hoeffding too loose for rare events, and what can improve the bound? How fast does the normal approximation become accurate? How many effectively independent samples does a Markov chain give, and how does simulation error affect the acceptance rate in Hamiltonian Monte Carlo? Why is entropy the limit of compression, and what does Fano's inequality say about the error of any classifier? Why can a contrastive estimator never report more than $\log N$ nats of mutual information? This section gives the statements, with proofs or labelled sketches, and tests each in a laboratory.

### Concentration beyond Hoeffding

**Hoeffding's lemma.** If $X\in[a,b]$ and $\mathbb E X=0$, then $\mathbb E e^{\lambda X}\le e^{\lambda^2(b-a)^2/8}$ for all real $\lambda$. *Proof.* Let $\psi(\lambda)=\log\mathbb E e^{\lambda X}$. Boundedness lets us differentiate the expectation under the integral. Define $Z_\lambda=\mathbb E[e^{\lambda X}]$. The *tilted law* reweights the original probabilities or density by $e^{\lambda X}/Z_\lambda$. Differentiating $\psi=\log Z_\lambda$ gives $Z_\lambda'/Z_\lambda$, the mean of $X$ under that law. Differentiating again gives $Z_\lambda''/Z_\lambda-(Z_\lambda'/Z_\lambda)^2$, its variance. For any law supported on $[a,b]$, $\mathrm{Var}(X)=\min_c\mathbb E[(X-c)^2]$. Taking $c=(a+b)/2$ shows that this variance is at most $(b-a)^2/4$, since every squared deviation from the midpoint is at most that large. With $\psi(0)=0$ and $\psi'(0)=\mathbb E X=0$, Taylor's theorem and the bound on $\psi''$ give $\psi(\lambda)\le\lambda^2(b-a)^2/8$. $\square$ Hoeffding's inequality of the earlier section is this lemma, applied to each summand, combined with the Chernoff method.

A random variable is **sub-Gaussian** with variance proxy $\sigma^2$ if $\mathbb E e^{\lambda(X-\mathbb EX)}\le e^{\lambda^2\sigma^2/2}$ for all $\lambda$, and the Chernoff method then gives $P(X-\mathbb EX\ge t)\le e^{-t^2/(2\sigma^2)}$. Bounded variables are sub-Gaussian with $\sigma^2=(b-a)^2/4$, and sums of independent sub-Gaussians add their proxies. The weakness is that the proxy is a worst case: a Bernoulli variable with $p=0.01$ has variance $0.0099$ but proxy $1/4$. **Bernstein's inequality** uses the variance. Suppose the $X_i$ are independent, their centered values satisfy $|X_i-\mathbb EX_i|\le M$, and their variances sum to $v$. Then

```math
P\Big(\sum_i(X_i-\mathbb EX_i)\ge t\Big)\le\exp\Big(-\frac{t^2}{2(v+Mt/3)}\Big).
```

*Proof sketch.* For a centred $Y$ with $|Y|\le M$, expand $\mathbb Ee^{\lambda Y}=1+\sum_{k\ge2}\lambda^k\mathbb EY^k/k!$ and bound $\mathbb E|Y|^k\le M^{k-2}\mathrm{Var}Y$. Summing the series with $k!\ge2\cdot3^{k-2}$ gives $\log\mathbb Ee^{\lambda Y}\le\mathrm{Var}(Y)\lambda^2/(2(1-\lambda M/3))$ for $\lambda<3/M$; the Chernoff method with $\lambda=t/(v+Mt/3)$ finishes. $\square$ For small $t$ the bound behaves like the Gaussian tail with the true variance, and for large $t$ like an exponential tail: a variable of this kind is called **sub-exponential**. The difference is large exactly where ML needs it, for rare events such as error rates near zero, tail latencies and click-through rates.

**The Gaussian maximum.** If $Z_1,\ldots,Z_n$ are sub-Gaussian with proxy $\sigma^2$, independent or not, then $\mathbb E\max_iZ_i\le\sigma\sqrt{2\log n}$. *Proof.* For $\lambda>0$, Jensen's inequality gives $e^{\lambda\mathbb E\max Z_i}\le\mathbb Ee^{\lambda\max Z_i}\le\sum_i\mathbb Ee^{\lambda Z_i}\le ne^{\lambda^2\sigma^2/2}$, so $\mathbb E\max Z_i\le\log n/\lambda+\lambda\sigma^2/2$, minimised at $\lambda=\sqrt{2\log n}/\sigma$. $\square$ This one line is behind the $\sqrt{\log(\text{number of hypotheses})}$ factor in every union-bound generalisation argument (Chapter 12), the inflation of the best of many A/B comparisons (Chapter 4), and the winner's curse in hyperparameter search: the best of 1,000 configurations with identical true quality looks about $3\sigma$ better than average by chance.

**Median of means.** With only a finite variance, the sample mean's tails are no better than Chebyshev's. Split $n$ independent samples into $k$ disjoint, equally sized blocks, average each block and return the median of those averages. For the calculation below assume $k$ divides $n$. Otherwise, use equal blocks of size $\lfloor n/k\rfloor$ and run the argument with that block size. Each block mean deviates from $\mu$ by more than $2\sigma\sqrt{k/n}$ with probability at most $1/4$ by Chebyshev; the median deviates only if at least half the blocks do, which by Hoeffding's inequality applied to the block indicators has probability at most $e^{-k/8}$. Taking $k=\lceil8\log(1/\delta)\rceil$ gives error $O(\sigma\sqrt{\log(1/\delta)/n})$ with probability $1-\delta$: a sub-Gaussian guarantee from a second moment alone. Robust mean estimation for heavy-tailed gradients and losses builds on this construction (Lugosi and Mendelson 2019).

```python
import numpy as np, math
from scipy import stats

# Concentration: Hoeffding vs Bernstein for a rare event, the Gaussian maximum, median of means.
def pr_concentration(seed=301):
    g = np.random.default_rng(seed)
    n, p, t = 2000, 0.01, 0.01                       # mean of n Bernoulli(p); deviation t
    exact = stats.binom.sf(math.ceil(n * (p + t)) - 1, n, p)
    hoeff = math.exp(-2 * n * t**2)
    bern = math.exp(-n * t**2 / (2 * (p * (1 - p) + t / 3)))
    print(f'P(mean - p >= {t}) with n={n}, p={p}: exact {exact:.2e}, Bernstein {bern:.2e}, Hoeffding {hoeff:.2e}')
    for m in (10, 1000, 100000):
        mx = g.standard_normal((200, m)).max(axis=1)
        print(f'  E max of {m:6d} standard normals: {mx.mean():.3f}; bound sqrt(2 log n) {math.sqrt(2*math.log(m)):.3f}')
    nrep, nsamp, k = 20000, 600, 30
    X = stats.t.rvs(df=2.5, size=(nrep, nsamp), random_state=g)   # finite variance 5, heavy tails
    mean_err = np.abs(X.mean(axis=1))
    mom = np.median(X.reshape(nrep, k, nsamp // k).mean(axis=2), axis=1)
    q = 0.999
    print(f'  t(2.5) samples, n={nsamp}: 99.9% quantile of |error|: empirical mean {np.quantile(mean_err, q):.3f}, '
          f'median of {k} means {np.quantile(np.abs(mom), q):.3f}')
pr_concentration()
```

For the mean of 2,000 Bernoulli(0.01) draws, the exact probability of exceeding $p$ by 0.01 is $4.81\times10^{-5}$; Bernstein's bound gives $5.23\times10^{-4}$, and Hoeffding's gives 0.670, almost vacuous. The average maximum of $n$ independent standard normals is 1.463, 3.192 and 4.401 for $n=10$, $10^3$ and $10^5$, under the bounds 2.146, 3.717 and 4.799: the bound is tight to first order as $n$ grows. For 600 draws of a Student $t$ variable with 2.5 degrees of freedom (finite variance, heavy tails), the 99.9 percent quantile of the absolute error is 0.465 for the sample mean and 0.283 for the median of 30 block means.

### How fast the central limit theorem takes hold

Four modes of convergence are used, with the implications almost surely $\Rightarrow$ in probability $\Rightarrow$ in distribution, and convergence in mean square $\Rightarrow$ in probability; the reverse implications fail (the earlier example $Z_n=n\mathbf 1[U<1/n]$ converges almost surely to 0 but not in mean). The central limit theorem is a statement in distribution, and its standard proof uses characteristic functions $\varphi_X(t)=\mathbb Ee^{itX}$, which exist for every distribution. *Proof sketch.* For centred $X$ with variance $\sigma^2$, $\varphi_X(t)=1-\sigma^2t^2/2+o(t^2)$. The standardised sum $S_n/(\sigma\sqrt n)$ of independent copies has characteristic function $\varphi_X(t/(\sigma\sqrt n))^n=(1-t^2/(2n)+o(1/n))^n\to e^{-t^2/2}$, the characteristic function of $\mathcal N(0,1)$, and Lévy's continuity theorem converts convergence of characteristic functions into convergence in distribution. $\square$

The theorem gives no rate. **Berry–Esseen** does: if $\rho=\mathbb E|X-\mu|^3< \infty$, then for every $n$

```math
\sup_x\big|P\big(S_n\le x\big)-\Phi(x)\big|\le\frac{C\rho}{\sigma^3\sqrt n},
```

where $S_n$ is the standardised sum and $C\le0.4748$ for identically distributed summands (Shevtsova 2011). The rate $n^{-1/2}$ cannot be improved in general, and the constant matters: skewed variables have large $\rho/\sigma^3$. For a Bernoulli($p$), $\rho/\sigma^3=((1-p)^2+p^2)/\sqrt{p(1-p)}$, which is 1 at $p=1/2$ and about 4.1 at $p=0.05$, so the normal approximation to a conversion rate of 5 percent needs about seventeen times as many samples as for a fair coin to reach the same accuracy. This is the quantitative reason why normal-theory confidence intervals for rare-event metrics under-cover (Chapter 4 gives the Wilson interval).

At the other extreme, **Cramér's theorem** describes probabilities of large deviations. If the moment-generating function is finite near zero, then $\tfrac1n\log P(\bar X_n\ge a)\to-I(a)$ for $a>\mu$, where $I(a)=\sup_\lambda(\lambda a-\log\mathbb Ee^{\lambda X})$ is the Legendre transform of the cumulant-generating function. The Chernoff method gives the upper bound for every $n$; the matching lower bound comes from **exponential tilting**: under the law with density proportional to $e^{\lambda^\ast x}$, with $\lambda^\ast$ chosen so that the tilted mean equals $a$, the event $\bar X_n\approx a$ is typical, and the likelihood ratio between the two laws on that event is $e^{-nI(a)+o(n)}$. For Bernoulli variables $I$ is the binary KL divergence already met in the Chernoff section. Tilting is also the optimal importance-sampling proposal for rare-event simulation.

```python
# Berry-Esseen: distance of the standardised sum from the normal, against the bound.
def pr_berry_esseen():
    for p in (0.5, 0.05):
        rho = p * (1 - p) * ((1 - p)**2 + p**2)        # E|X - p|^3 for Bernoulli(p)
        sig = math.sqrt(p * (1 - p))
        for n in (20, 200, 2000):
            k = np.arange(n + 1); F = stats.binom.cdf(k, n, p); Fm = np.concatenate([[0], F[:-1]])
            z = (k - n * p) / (sig * math.sqrt(n))
            dist = max(np.max(np.abs(F - stats.norm.cdf(z))), np.max(np.abs(Fm - stats.norm.cdf(z))))
            print(f'Bernoulli({p}), n={n:4d}: sup|F_n - Phi| {dist:.4f}; Berry-Esseen bound {0.4748*rho/(sig**3*math.sqrt(n)):.4f}')
pr_berry_esseen()
```

For a fair coin the exact maximal distance between the distribution of the standardised binomial and the normal is 0.0881, 0.0282 and 0.0089 at $n=20$, 200 and 2,000, under Berry–Esseen bounds of 0.1062, 0.0336 and 0.0106; for $p=0.05$ the distances are 0.2358, 0.0831 and 0.0266, under bounds of 0.4409, 0.1394 and 0.0441. Both decay as $n^{-1/2}$, and the skewed case is about three times worse at every $n$.

### Why and how fast Markov chain Monte Carlo works

Detailed balance makes $\pi$ stationary; it does not say how long the chain takes to forget its start or how correlated its samples are. For a chain reversible with respect to $\pi$ on a finite state space, the transition matrix is self-adjoint in the inner product $\langle f,g\rangle_\pi=\sum_x\pi(x)f(x)g(x)$ (detailed balance is exactly that statement), so it has real eigenvalues $1=\lambda_1>\lambda_2\ge\cdots\ge\lambda_N>-1$ for an irreducible aperiodic chain, with $\pi$-orthonormal eigenfunctions. Expanding the deviation from stationarity in these eigenfunctions gives

```math
\Vert P^t(x,\cdot)-\pi\Vert_{\mathrm{TV}}\le\frac12\sqrt{\frac{1-\pi(x)}{\pi(x)}}\thinspace\lambda_\ast^t,\qquad\lambda_\ast=\max(\lambda_2,|\lambda_N|),
```

so the mixing time is of order $\log(1/\pi_{\min})/(1-\lambda_\ast)$, governed by the spectral gap $1-\lambda_\ast$ (Levin and Peres, Chapter 12). Cheeger's inequality ties the gap to geometry: $\Phi^2/2\le1-\lambda_2\le2\Phi$, where the conductance $\Phi$ is the smallest probability flow out of any set of stationary mass at most one half, relative to that mass. A distribution with two well-separated modes has a tiny conductance between them, and every local sampler then mixes slowly, which is the fundamental failure of MCMC on multimodal targets.

After mixing, the chain's samples are still correlated. For a stationary chain and a function $f$, the variance of the ergodic average is

```math
\mathrm{Var}\Big(\frac1n\sum_{t=1}^nf(X_t)\Big)\approx\frac{\sigma_f^2}{n}\tau,\qquad\tau=1+2\sum_{k\ge1}\rho_k,
```

where $\rho_k$ is the lag $k$ autocorrelation of $f(X_t)$; the effective sample size is $n/\tau$. For a chain whose output is an AR(1) process with coefficient $a$, $\rho_k=a^k$ and $\tau=(1+a)/(1-a)$. Gibbs sampling a bivariate normal with correlation $\rho$, alternating exact conditional draws of $x$ and $y$, produces exactly such a process for $x$ with $a=\rho^2$, so $\tau=(1+\rho^2)/(1-\rho^2)$: at $\rho=0.99$ about 100 sweeps give one independent sample. Coordinate-wise samplers are slow on correlated targets for the same reason that coordinate descent is slow on ill-conditioned quadratics (Chapter 5). Estimating $\tau$ from the chain requires truncating the noisy sum; Sokal's adaptive window stops at the first lag $k\ge5\tau$. The split $\hat R$ diagnostic compares between-chain and within-chain variances over several chains (Vehtari et al. 2021); a value near 1 is necessary, not sufficient, for convergence, because chains that are all stuck in one mode agree with each other.

**Hamiltonian Monte Carlo.** To sample $\pi(q)\propto e^{-U(q)}$, augment with a momentum $p\sim\mathcal N(0,I)$ and the energy $H(q,p)=U(q)+\tfrac12\Vert p\Vert^2$. Hamiltonian dynamics $\dot q=p$, $\dot p=-\nabla U(q)$ conserve $H$ and volume in $(q,p)$ space (Liouville's theorem), so they leave the joint density $e^{-H}$ invariant while moving far. The leapfrog integrator, a half step in $p$, a full step in $q$, a half step in $p$, inherits two exact properties. It is volume-preserving, because each sub-step is a shear that changes one block of variables by a function of the other, with Jacobian determinant 1. And it is reversible: running it from the end point with the momentum negated returns to the start. With these two properties, a Metropolis–Hastings step that accepts the end of an $L$-step trajectory with probability $\min(1,e^{-\Delta H})$ satisfies detailed balance with respect to $e^{-H}$, with no Jacobian correction (Neal 2011). The energy error $\Delta H$ is $O(\epsilon^2)$ over a trajectory of fixed length, so acceptance stays near one for small steps. On a quadratic $U$ with largest curvature $\lambda_{\max}$ the leapfrog map is linear and is stable only for $\epsilon<2/\sqrt{\lambda_{\max}}$; beyond it the energy error grows exponentially with the trajectory length. As for gradient descent, the stiffest direction limits the step and the flattest direction sets the number of steps, which is why HMC is preconditioned with an estimate of the posterior covariance.

```python
import numpy as np, math

# MCMC: autocorrelation time of a Gibbs sampler, and leapfrog's volume preservation and energy error.
def pr_iat(x, maxlag=2000):
    x = x - x.mean(); n = len(x)
    f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:maxlag] / (np.arange(n, n - maxlag, -1))
    ac /= ac[0]
    tau = 1.0
    for k in range(1, maxlag):                           # Sokal's window: stop when k >= 5 tau
        tau += 2 * ac[k]
        if k >= 5 * tau: break
    return tau
def pr_mcmc(seed=302):
    g = np.random.default_rng(seed)
    for rho in (0.5, 0.9, 0.99):
        n = 200000; x = np.empty(n); y = 0.0; s = math.sqrt(1 - rho**2)
        for t in range(n):                                # Gibbs on a bivariate normal with correlation rho
            xt = rho * y + s * g.standard_normal(); y = rho * xt + s * g.standard_normal(); x[t] = xt
        tau = pr_iat(x); pred = (1 + rho**2) / (1 - rho**2)
        print(f'Gibbs rho={rho}: integrated autocorrelation time {tau:.1f} (AR(1) prediction {pred:.1f}); '
              f'ESS of {n} draws {n/tau:.0f}; spectral gap 1-rho^2 = {1-rho**2:.4f}')
    # leapfrog on H(q,p) = q^T A q / 2 + p^T p / 2 in 2 dimensions
    A = np.array([[1.0, 0.95], [0.95, 1.0]]); A = np.linalg.inv(A)    # target N(0, [[1,.95],[.95,1]])
    def leapfrog(q, p, eps, L):
        p = p - 0.5 * eps * A @ q
        for i in range(L):
            q = q + eps * p
            if i < L - 1: p = p - eps * A @ q
        p = p - 0.5 * eps * A @ q
        return q, p
    q0, p0 = np.array([1.0, -0.5]), np.array([0.3, 0.8])
    h = 1e-6; Jm = np.zeros((4, 4))
    for i in range(4):
        e = np.zeros(4); e[i] = h
        a = np.concatenate(leapfrog(q0 + e[:2], p0 + e[2:], 0.1, 20)); b = np.concatenate(leapfrog(q0 - e[:2], p0 - e[2:], 0.1, 20))
        Jm[:, i] = (a - b) / (2 * h)
    qr, pr = leapfrog(q0, p0, 0.1, 20); qb, pb = leapfrog(qr, -pr, 0.1, 20)
    print(f'leapfrog: det of the 20-step map {np.linalg.det(Jm):.10f}; reversibility error {np.abs(qb-q0).max():.1e}')
    H = lambda q, p: 0.5 * q @ A @ q + 0.5 * p @ p
    for eps in (0.05, 0.2, 0.4, 0.46):
        L = int(round(2.0 / eps)); dH = []
        for t in range(2000):
            q = g.multivariate_normal([0, 0], np.linalg.inv(A)); p = g.standard_normal(2)
            qn, pn = leapfrog(q, p, eps, L); dH.append(H(qn, pn) - H(q, p))
        dH = np.array(dH)
        print(f"  eps={eps}: median |dH| {np.median(np.abs(dH)):.3g}, acceptance {np.minimum(1, np.exp(-np.minimum(dH, 700))).mean():.3f}")
pr_mcmc()
```

The measured integrated autocorrelation times of the Gibbs chain are 1.7, 9.7 and 98.4 at $\rho=0.5$, 0.9 and 0.99, against the predictions 1.7, 9.5 and 99.5, so 200,000 sweeps are worth 120,895, 20,600 and 2,032 independent draws. On the correlated two-dimensional Gaussian with correlation 0.95, whose largest precision eigenvalue is 20 and stability limit therefore $2/\sqrt{20}=0.447$, the 20-step leapfrog map has Jacobian determinant 1.0000000007 (finite-difference error) and returns to its start to $6.7\times10^{-16}$ when the momentum is reversed. With trajectories of length 2, the median energy error is 0.00213 at $\epsilon=0.05$ and 0.0132 at 0.2, with acceptance 0.998 and 0.989; at $\epsilon=0.4$, close to the limit, it is 0.884 with acceptance 0.529, and at 0.46, beyond it, 47.6 with acceptance 0.084.

### Coding, Fano's inequality and the limits of prediction

**Kraft–McMillan.** A prefix code (no codeword a prefix of another) with lengths $\ell_x$ over a binary alphabet exists if and only if $\sum_x2^{-\ell_x}\le1$; McMillan showed the same inequality holds for every uniquely decodable code. *Proof of necessity for prefix codes.* Place codewords as nodes in the infinite binary tree; a codeword of length $\ell$ claims the fraction $2^{-\ell}$ of the leaves at any depth beyond the longest codeword, and the prefix property makes the claims disjoint. $\square$ **Source-coding theorem.** For any uniquely decodable code the expected length satisfies $L\ge H(p)$ in bits, and a prefix code with $L< H(p)+1$ exists. *Proof.* With $q_x=2^{-\ell_x}/\sum_y2^{-\ell_y}$, $L-H(p)=D_{\mathrm{KL}}(p\Vert q)-\log_2\sum_y2^{-\ell_y}\ge0$ by Gibbs' inequality and Kraft. Conversely the Shannon lengths $\ell_x=\lceil-\log_2p(x)\rceil$ satisfy Kraft and give $L< H+1$. $\square$ Coding blocks of $k$ symbols reduces the overhead to $1/k$ bit per symbol, and arithmetic coding achieves it without enumerating blocks. This is the precise sense in which a language model's cross-entropy is its compression rate (Chapter 33): with arithmetic coding driven by the model, a text costs its negative log-likelihood in bits plus at most two bits in total.

**Fano's inequality.** Let $\hat X$ be any estimate of $X\in\mathcal X$ computed from an observation $Y$, and $P_e=P(\hat X\ne X)$. Then

```math
H(X\mid Y)\le h(P_e)+P_e\log(|\mathcal X|-1),
```

with $h$ the binary entropy. *Proof.* Let $E=\mathbf 1[\hat X\ne X]$. Expanding $H(E,X\mid\hat X)$ by the chain rule in two orders gives $H(X\mid\hat X)=H(E\mid\hat X)+H(X\mid E,\hat X)$, because $E$ is determined by $X$ and $\hat X$. The first term is at most $h(P_e)$. In the second, given $E=0$ the value of $X$ is known, and given $E=1$ it is one of $|\mathcal X|-1$ values, so the term is at most $P_e\log(|\mathcal X|-1)$. Finally $H(X\mid Y)\le H(X\mid\hat X)$ by the data-processing inequality. $\square$ Read backwards, Fano is a lower bound on the error of every classifier: if the features leave $H(X\mid Y)$ bits of uncertainty about the label, no model reaches an error rate below the value of $P_e$ that solves the inequality. It is the standard tool for minimax lower bounds in learning theory and for bounding the accuracy achievable from a representation with given mutual information with the label.

```python
import numpy as np, math, heapq
from scipy.optimize import linear_sum_assignment

# Source coding: Huffman lengths satisfy Kraft and H <= L < H + 1; Fano's bound on a symmetric channel.
def pr_coding():
    K = 1000; p = 1.0 / np.arange(1, K + 1) ** 1.1; p /= p.sum()
    heap = [(pi, i, (i,)) for i, pi in enumerate(p)]; heapq.heapify(heap); depth = np.zeros(K, int); cnt = K
    while len(heap) > 1:
        a = heapq.heappop(heap); b = heapq.heappop(heap)
        for s in a[2] + b[2]: depth[s] += 1
        heapq.heappush(heap, (a[0] + b[0], cnt, a[2] + b[2])); cnt += 1
    H = -(p * np.log2(p)).sum(); L = (p * depth).sum(); shannon = (p * np.ceil(-np.log2(p))).sum()
    print(f'Zipf(1.1) over {K} symbols: H = {H:.4f} bits, Huffman L = {L:.4f}, Shannon-code L = {shannon:.4f}, '
          f'Kraft sum {np.sum(2.0 ** -depth):.6f}')
    for Kc, q in ((8, 0.2), (8, 0.05)):
        HXgY = -(1 - q) * math.log2(1 - q) - q * math.log2(q / (Kc - 1))
        fano = -(q * math.log2(q) + (1 - q) * math.log2(1 - q)) + q * math.log2(Kc - 1)
        print(f'  symmetric channel K={Kc}, error {q}: H(X|Y) = {HXgY:.4f} bits, Fano bound h(Pe)+Pe log(K-1) = {fano:.4f}')
pr_coding()
```

For a Zipf distribution with exponent 1.1 over 1,000 symbols, the entropy is 6.8041 bits, a Huffman code averages 6.8491 bits, the Shannon code 7.3205, and the Huffman lengths satisfy Kraft with equality (sum 1.000000). For a symmetric channel on 8 symbols that corrupts the input to a uniformly chosen wrong symbol with probability 0.2 or 0.05, the conditional entropy equals Fano's bound to four digits (1.2834 and 0.4268 bits): Fano's inequality is tight for symmetric errors, because the proof's two inequalities hold with equality when wrong guesses are uniform.

### Variational representations and the limits of estimating divergences

Suppose probability law $P$ has a density relative to law $Q$, and write their density ratio as $r=dP/dQ$. Everywhere the two laws have ordinary densities with $q(x)>0$, this ratio is $p(x)/q(x)$. Take a convex function $f$ with $f(1)=0$. An **$f$-divergence** averages $f(r)$ under $Q$. For example, $f(u)=u\log u$ gives KL from $P$ to $Q$, $f(u)=-\log u$ gives the reverse KL when the laws share support, $f(u)=\tfrac12|u-1|$ gives total variation, and $f(u)=(u-1)^2$ gives the chi-square divergence. Jensen–Shannon also belongs to this family.

The *convex conjugate* $f^\ast(t)$ is the largest value of $ut-f(u)$ over allowed $u\ge0$. This definition gives $f^\ast(t)\ge ut-f(u)$ for any particular $u$. Put $u=r(x)$ and $t=T(x)$ for a scoring function $T$, and average over $Q$. Since $\mathbb E_Q[r(X)T(X)]=\mathbb E_P[T(X)]$, the inequality becomes

```math
D_f(P\Vert Q)\ge\mathbb E_P[T(X)]-\mathbb E_Q[f^\ast(T(X))],
```

When $f$ is differentiable at the observed ratios and the expectations exist, choosing $T(x)=f'(r(x))$ makes the pointwise inequality tight. The reason is that the tangent slope $f'(u)$ supports the graph of a convex function at $u$, so $ut-f(u)$ is maximized at that $u$ when $t=f'(u)$. (Nguyen, Wainwright and Jordan, 2010.) For KL this is the **NWJ bound** $\mathrm{KL}\ge\mathbb E_PT-e^{-1}\mathbb E_Qe^T$. The tighter **Donsker–Varadhan** representation is $\mathrm{KL}(P\Vert Q)=\sup_T\big(\mathbb E_PT-\log\mathbb E_Qe^T\big)$, whose proof is Gibbs' inequality applied to $P$ and the tilted law $Q_T\propto e^TQ$: $\mathrm{KL}(P\Vert Q)-\mathbb E_PT+\log\mathbb E_Qe^T=\mathrm{KL}(P\Vert Q_T)\ge0$. These representations turn divergence estimation into the optimisation of a critic $T$ from samples. The $f$-GAN family and adversarial training (Chapter 23) and mutual-information objectives in representation learning (Chapter 25) are instances, with $P$ the joint law $p(x,y)$ and $Q$ the product of marginals.

**InfoNCE cannot exceed $\log N$.** The contrastive estimator draws a batch of $N$ pairs $(x_i,y_i)$ from the joint and scores $\hat I=\frac1N\sum_i\log\frac{e^{T(x_i,y_i)}}{\frac1N\sum_je^{T(x_i,y_j)}}$. Each term is the log of $N$ times a softmax probability, and a probability is at most one, so $\hat I\le\log N$ for every critic. Oord et al. (2018) and Poole et al. (2019) show that its expectation is a lower bound on $I(X;Y)$. A batch of 1,024 can therefore certify at most $\log1024\approx6.9$ nats, whatever the true mutual information. The NWJ and Donsker–Varadhan objectives have no such ceiling. Their normalization can still be hard to estimate. At the optimal log-density ratio $T=\log r$ up to an additive constant, normalize that constant away and consider averaging $e^T=r$ under $Q$. Its mean is one. Its second moment is $\mathbb E_Q[r^2]=\mathbb E_P[r]$ by changing measure. Taking logs and applying Jensen yields $\log\mathbb E_P[r]\ge\mathbb E_P[\log r]=\mathrm{KL}(P\Vert Q)$. Thus the variance of the exponential term at the optimum is at least $e^{\mathrm{KL}(P\Vert Q)}-1$. For joint $P$ and product-of-marginals $Q$ this lower bound is $e^{I(X;Y)}-1$. This calculation concerns the exponential term, rather than a universal scaling law for the full fitted estimator. McAllester and Stratos (2020, [arXiv:1811.04251](https://arxiv.org/abs/1811.04251)) prove that this is not a defect of particular estimators: any distribution-free high-confidence lower bound on mutual information from $N$ samples is $O(\log N)$. Large mutual information can be estimated, if at all, only with assumptions, for example as a difference of cross-entropies, which gives neither an upper nor a lower bound. When a contrastive estimate sits close to its $\log N$ ceiling, it cannot distinguish a slightly larger true mutual information from a much larger one. State the batch size and the sampling assumptions when reporting the estimate.

```python
# Variational bounds on mutual information with the optimal critic: InfoNCE saturates at log N.
def pr_infonce(seed=303):
    g = np.random.default_rng(seed)
    d, rho = 10, 0.9; mi = -0.5 * d * math.log(1 - rho**2)
    def logratio(x, y):     # log p(y|x) - log p(y) for unit-variance coordinates with correlation rho
        s2 = 1 - rho**2
        return (-0.5 * ((y[None] - rho * x[:, None]) ** 2).sum(-1) / s2 - 0.5 * d * math.log(s2)
                + 0.5 * (y[None] ** 2).sum(-1))
    print(f'true mutual information {mi:.3f} nats')
    for N in (16, 64, 256, 1024):
        est = []
        for rep in range(max(1, 4096 // N)):
            x = g.standard_normal((N, d)); y = rho * x + math.sqrt(1 - rho**2) * g.standard_normal((N, d))
            S = logratio(x, y)                                  # S[i, j] = f(x_i, y_j)
            est.append(np.mean(np.diag(S) - (np.logaddexp.reduce(S, axis=1) - math.log(N))))
        print(f'  InfoNCE, batch N={N:4d}: estimate {np.mean(est):.3f}, log N = {math.log(N):.3f}')
    x = g.standard_normal((20000, d)); y = rho * x + math.sqrt(1 - rho**2) * g.standard_normal((20000, d))
    yq = g.standard_normal((20000, d))
    s2 = 1 - rho**2
    lr = lambda a, b: (-0.5 * ((b - rho * a) ** 2).sum(-1) / s2 - 0.5 * d * math.log(s2) + 0.5 * (b ** 2).sum(-1))
    T_joint = 1 + lr(x, y); T_marg = 1 + lr(x, yq)
    nwj = T_joint.mean() - np.exp(T_marg - 1).mean()
    print(f'  NWJ with the optimal critic, 20000 pairs: estimate {nwj:.3f}; sample sd of the e^(T-1) term {np.exp(T_marg-1).std():.1f}')
pr_infonce()
```

With ten coordinate pairs of correlation 0.9 the true mutual information is 8.304 nats. Using the exact log density ratio as the critic, so that no training error is involved, InfoNCE reports 2.754, 4.098, 5.338 and 6.362 nats at batch sizes 16, 64, 256 and 1,024, each just below $\log N$ (2.773, 4.159, 5.545, 6.931). NWJ with the same optimal critic on 20,000 pairs reports 8.513, consistent with the truth within its standard error of about $59.0/\sqrt{20000}\approx0.42$, but the sample standard deviation of its exponential term is 59.0, so each additional nat of information multiplies the required sample size by about $e^2$.

### Optimal transport in one dimension

The Wasserstein distance $W_p(P,Q)=\big(\inf_\gamma\mathbb E_\gamma|X-Y|^p\big)^{1/p}$ minimises the expected transport cost over couplings $\gamma$ with marginals $P$ and $Q$. Unlike KL and the other $f$-divergences, it is finite and informative between distributions with disjoint supports, which is why it appears in GAN training (Chapter 23), in distribution-shift measurement and in flow matching (Chapter 24). In one dimension it has a closed form: the monotone coupling $X=F^{-1}(U)$, $Y=G^{-1}(U)$ is optimal for every convex cost, so $W_p^p=\int_0^1|F^{-1}(u)-G^{-1}(u)|^pdu$, and for two samples of equal size it is the average distance between sorted samples. *Reason.* If two pairs are matched in crossing order, $x_1< x_2$ with $y_1>y_2$, swapping their partners does not increase a convex cost of the difference, so an optimal coupling can be taken monotone. In higher dimensions no closed form exists; the dual (Kantorovich–Rubinstein) form $W_1=\sup_{\mathrm{Lip}(T)\le1}(\mathbb E_PT-\mathbb E_QT)$ is the variational representation used by the Wasserstein GAN, and entropic regularisation (Sinkhorn iterations) makes the primal problem cheap to approximate (Cuturi 2013).

```python
# One-dimensional optimal transport: sorting is optimal.
def pr_ot(seed=304):
    g = np.random.default_rng(seed)
    x = g.standard_normal(200); y = g.exponential(1.0, 200)
    C = np.abs(x[:, None] - y[None, :])
    r, c = linear_sum_assignment(C)
    print(f'W1 by sorting {np.mean(np.abs(np.sort(x) - np.sort(y))):.6f}; by exact assignment {C[r, c].mean():.6f}; '
          f'random coupling {np.mean(np.abs(x - g.permutation(y))):.6f}')
pr_ot()
```

For 200 normal and 200 exponential draws, the sorted matching gives $W_1=0.910108$, equal to the exact optimum of the $200\times200$ assignment problem, while a random coupling costs 1.280252.

**Exercise 3.C1.** A model's validation error is 0.4 percent on 5,000 examples. Hoeffding's inequality gives a one-sided 95 percent upper confidence bound of about $0.004+\sqrt{\log(20)/10000}\approx0.0213$. Is there a much sharper bound? **Solution.** Yes. Bernstein's inequality uses the variance $p(1-p)\approx0.004$ instead of the worst case $1/4$. Solving $\log20=t^2n/(2(p(1-p)+t/3))$ with $n=5000$ gives $t\approx0.0024$ and a bound near 0.0064, seven times closer to the estimate than Hoeffding's. Plugging the observed rate into the variance is a heuristic; an empirical-Bernstein bound adds a lower-order correction for that. The exact Clopper–Pearson bound for 20 errors in 5,000, which uses the binomial law directly, is 0.0058.

**Exercise 3.C2.** A random-walk sampler and an HMC sampler report the same effective sample size per second on a 2-dimensional target. On the same target in 1,000 dimensions the random walk is far worse. Why, quantitatively? **Solution.** For product targets the optimal random-walk proposal scale shrinks like $d^{-1/2}$, so its autocorrelation time grows like $d$; HMC's leapfrog energy error allows step sizes shrinking only like $d^{-1/4}$, so it needs of order $d^{1/4}$ gradient evaluations per independent sample, against order $d$ target evaluations for the random walk (Roberts, Gelman and Gilks 1997; Beskos et al. 2013; Neal 2011). In 1,000 dimensions that is a factor of roughly $1000^{3/4}\approx180$.

**Exercise 3.C3.** A paper trains a representation by maximising InfoNCE with batch 4,096 and reports that the representation retains "at least 8.3 nats" of information about the input. What is the maximum value the estimator could have reported, and what does that imply? **Solution.** $\log4096\approx8.32$ nats. The estimate is at its ceiling, so it shows only that the critic separates positives from 4,095 negatives almost perfectly; the true mutual information could be far larger, and no distribution-free estimator from that many samples could certify much more.

## Implementation laboratory

```python
import numpy as np
rng = np.random.default_rng(0)

# Monty Hall: always switching wins about 2/3 of the time.
def trial():
    car, choice = rng.integers(3), rng.integers(3)
    host = rng.choice([d for d in range(3) if d != car and d != choice])
    switch = next(d for d in range(3) if d not in (choice, host))
    return switch == car
print(np.mean([trial() for _ in range(100_000)]))            # ~0.667

# Expected fixed points of a random permutation is 1 for every n.
print(np.mean([(rng.permutation(50) == np.arange(50)).sum() for _ in range(50_000)]))  # ~1.0

# Two heads in a row: expected 6 flips.
def flips():
    run = n = 0
    while run < 2:
        n += 1; run = run + 1 if rng.random() < 0.5 else 0
    return n
print(np.mean([flips() for _ in range(100_000)]))            # ~6.0

# Stable log-sum-exp, entropy, cross-entropy, KL; check H(p,q) = H(p) + KL(p||q).
def logsumexp(z):
    m = z.max(); return m + np.log(np.exp(z - m).sum())
p = np.array([0.5, 0.3, 0.2]); q = np.array([0.4, 0.4, 0.2])
H = -(p * np.log(p)).sum(); CE = -(p * np.log(q)).sum(); KL = (p * np.log(p / q)).sum()
print(np.isclose(CE, H + KL), KL >= 0, logsumexp(np.array([1000.0, 1000.0])))  # True True 1000.693...

# Gaussian KL formula against Monte Carlo.
m1, s1, m2, s2 = 0.5, 0.8, -0.2, 1.3
kl = np.log(s2 / s1) + (s1**2 + (m1 - m2)**2) / (2 * s2**2) - 0.5
x = rng.normal(m1, s1, 2_000_000)
logp1 = -0.5 * ((x - m1) / s1)**2 - np.log(s1); logp2 = -0.5 * ((x - m2) / s2)**2 - np.log(s2)
print(kl, (logp1 - logp2).mean())                            # agree to about 3 decimals

# Score-function versus pathwise gradient of E[x^2], x ~ N(mu, 1); true value 2*mu.
mu = 1.0; eps = rng.standard_normal(100_000); xs = mu + eps
score = xs**2 * (xs - mu); pathwise = 2 * xs
print(score.mean(), score.var(), pathwise.mean(), pathwise.var())   # both ~2; variances ~30 vs ~4

# Importance sampling for a tail probability P(X > 4), X ~ N(0,1), with proposal N(4,1).
y = rng.normal(4, 1, 100_000)
w = np.exp(-0.5 * y**2) / np.exp(-0.5 * (y - 4)**2)
print((w * (y > 4)).mean())                                  # ~3.17e-5; naive MC would need ~1e7 samples
```

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Probability questions of this kind are reported most often in quantitative-research loops and in the mathematics rounds of research-scientist loops; the answers show the reasoning expected aloud, not just the result. Chapter 61 contains a longer collection of puzzles.

**Q1 (stats). "How many fair-coin flips do you expect until you see HH? And until HT?"** Use first-step analysis on the state of the last relevant flip. For HH, let $a$ be the expected remaining number of flips from the start (or after a T) and $b$ after an H. Then $a=1+\tfrac12b+\tfrac12a$ and $b=1+\tfrac12\cdot0+\tfrac12a$. The first gives $a=2+b$; substituting, $b=1+1+b/2$, so $b=4$ and $a=6$. For HT, after an H a tail finishes and a head leaves you in the same state, so $b=1+\tfrac12b$, $b=2$, and $a=2+b=4$. The answers differ although both patterns have probability $1/4$ at any position, because of what a failed attempt costs. For HH, an H followed by T sends you back to the start; for HT, an H followed by another H is not a failure at all, because the new H is again the start of the pattern. The general tool is the martingale or "ABRACADABRA" argument: the expected waiting time for a pattern equals the sum of $2^k$ over every $k$ for which the prefix of length $k$ equals the suffix of length $k$, which gives $2+4=6$ for HH and $4$ for HT.

**Q2 (math). "Show that KL divergence is non-negative. Then explain the difference between minimizing $\mathrm{KL}(p\Vert q)$ and $\mathrm{KL}(q\Vert p)$ over $q$."** By Jensen's inequality for the concave logarithm, $-\mathrm{KL}(p\Vert q)=\mathbb E_p[\log(q/p)]\le\log\mathbb E_p[q/p]=\log\sum_xq(x)\le\log1=0$, with equality if and only if $q=p$ wherever $p>0$. The two directions behave very differently when $q$ is less expressive than $p$. Forward KL, $\mathbb E_p[\log p-\log q]$, is infinite if $q$ is zero anywhere $p$ has mass, so its minimizer spreads to cover all modes of $p$ ("mass-covering"); this is what maximum likelihood minimizes, since $\mathbb E_p[\log q]$ is the expected log-likelihood. Reverse KL, $\mathbb E_q[\log q-\log p]$, is only evaluated where $q$ has mass and punishes $q$ for putting mass where $p$ is small, so a unimodal $q$ fitted to a bimodal $p$ locks onto one mode ("mode-seeking"); this is what variational inference minimizes (Chapter 22) and what the KL penalty in RLHF, $\mathrm{KL}(\pi\Vert\pi_{\text{ref}})$, uses (Chapter 35). For a Gaussian fitted to an equal mixture of $\mathcal N(-3,1)$ and $\mathcal N(3,1)$, forward KL gives the moment-matched $\mathcal N(0,10)$, while reverse KL gives approximately $\mathcal N(\pm3,1)$.

**Q3 (math). "Why is training with cross-entropy the same as maximum likelihood, and what is perplexity?"** For a data distribution $p$ and model $q$, $H(p,q)=-\mathbb E_p[\log q]=H(p)+\mathrm{KL}(p\Vert q)$. The entropy $H(p)$ does not depend on the model, so minimizing cross-entropy minimizes the KL divergence from data to model, and replacing $p$ by the empirical distribution gives exactly the average negative log-likelihood. The decomposition also says what the lowest achievable loss is: the entropy of the data, not zero. Perplexity is $\exp(H)$ with $H$ in nats per token; it is the size of a uniform distribution with the same cross-entropy, so a perplexity of 20 means the model is on average as uncertain as a uniform choice among 20 tokens. Perplexities are comparable only with the same tokenizer, because the loss is per token: to compare models with different vocabularies one converts to bits per byte or per character (Chapter 33).

**Q4 (stats). "You add independent Uniform(0,1) variables until the sum exceeds 1. What is the expected number of draws?"** Let $N$ be that number. $N>n$ exactly when $U_1+\dots+U_n\le1$, and the volume of the simplex $\lbrace u\in[0,1]^n:\sum u_i\le1\rbrace$ is $1/n!$. Using $\mathbb E[N]=\sum_{n\ge0}P(N>n)$, one gets $\sum_{n\ge0}1/n!=e\approx2.718$. The simplex volume can be justified by symmetry: the $n!$ orderings of the partial sums of $n$ uniform spacings are equally likely, or by induction with $\int_0^1t^{n-1}/(n-1)!\thinspace dt=1/n!$. The answer, $e$, is a classic check for whether a candidate knows the tail-sum formula for expectations of non-negative integer random variables.

**Q5 (stats). "A test for a disease has 99% sensitivity and 95% specificity. Prevalence is 1%. You test positive. What is the probability you are ill? What changes if you test positive twice?"** By Bayes' rule, $P(D\mid+)=0.99\times0.01/(0.99\times0.01+0.05\times0.99)=0.0099/(0.0099+0.0495)=1/6\approx0.167$. Most positives are false positives because the healthy population is 99 times larger. In odds form the computation is cleaner: prior odds $1:99$, likelihood ratio $0.99/0.05=19.8$, posterior odds $19.8:99=1:5$. A second positive from an independent test multiplies the odds by $19.8$ again, to $3.96:1$, a probability of $0.80$. The word "independent" carries weight: two runs of the same test on the same sample are typically correlated (the same cross-reacting antibody causes both false positives), and then the second result is worth much less. The ML version of the question is precision at low prevalence, such as fraud detection, where a classifier with excellent ROC curves still has low precision (Chapter 11).

**Q6 (math). "Uncorrelated implies independent?"** No. Let $X$ be standard normal and $Y=X^2$. Then $\mathrm{Cov}(X,Y)=\mathbb E[X^3]-\mathbb E[X]\mathbb E[X^2]=0$, yet $Y$ is a function of $X$. Correlation measures only linear dependence. Mutual information, $I(X;Y)=\mathrm{KL}(p_{XY}\Vert p_Xp_Y)$, is zero if and only if the variables are independent. The exception every candidate should mention is the jointly Gaussian case: if $(X,Y)$ is jointly Gaussian, zero covariance does imply independence. Marginally Gaussian is not enough: with $X$ standard normal and $Y=SX$ for an independent random sign $S$, both are standard normal and uncorrelated but $\vert Y\vert=\vert X\vert$, so they are dependent, and $X+Y$ is zero with probability one half, so the pair is not jointly Gaussian.

**Q7 (math). "Give the KL divergence between two univariate Gaussians, and the closed form used in a VAE."** For $q=\mathcal N(\mu_1,\sigma_1^2)$ and $p=\mathcal N(\mu_2,\sigma_2^2)$,

```math
\mathrm{KL}(q\Vert p)=\log\frac{\sigma_2}{\sigma_1}+\frac{\sigma_1^2+(\mu_1-\mu_2)^2}{2\sigma_2^2}-\frac12 .
```

Derive it by writing $\mathbb E_q[\log q-\log p]$, where $\mathbb E_q[(x-\mu_1)^2]=\sigma_1^2$ and $\mathbb E_q[(x-\mu_2)^2]=\sigma_1^2+(\mu_1-\mu_2)^2$. With $p=\mathcal N(0,1)$ and a diagonal Gaussian encoder, summing over dimensions gives the VAE term $\tfrac12\sum_j(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1)$ (Chapter 22). A useful sanity check is that the expression vanishes at $\mu_1=\mu_2$, $\sigma_1=\sigma_2$, and that it is not symmetric: with $\sigma_1\to0$, $\mathrm{KL}(q\Vert p)\to\infty$ only logarithmically, while $\mathrm{KL}(p\Vert q)$ grows like $1/\sigma_1^2$.

**Q8 (stats). "How many samples do you need to estimate a click-through rate to within one percentage point with 95% confidence?"** With the CLT, the half-width of the interval is $1.96\sqrt{p(1-p)/n}$. The worst case is $p=1/2$, which gives $n=(1.96)^2\times0.25/0.01^2\approx9{,}604$. If the rate is around 2%, $n=(1.96)^2\times0.0196/10^{-4}\approx753$ for an absolute precision of one point, but one point is a 50% relative error at that rate, and for a 10% relative error ($\pm0.2$ points) one needs about $18{,}800$. A distribution-free answer uses Hoeffding's inequality, $P(\vert\hat p-p\vert\ge\epsilon)\le2e^{-2n\epsilon^2}$, which requires $n\ge\ln(2/\delta)/(2\epsilon^2)=\ln40/(2\times10^{-4})\approx18{,}445$. Hoeffding is about twice the CLT figure in the worst case because it holds for any bounded variable and any $n$; the CLT figure is an approximation that is accurate here. Interviewers usually want to hear both, plus the point that relative precision, not absolute, is what matters for small rates.

**Q9 (math). "State the law of total variance and use it on a mixture."** $\mathrm{Var}(Y)=\mathbb E[\mathrm{Var}(Y\mid X)]+\mathrm{Var}(\mathbb E[Y\mid X])$: the variance within groups plus the variance between group means. For an equal mixture of $\mathcal N(-3,1)$ and $\mathcal N(3,1)$, the first term is $1$ and the second is the variance of $\pm3$ with equal probability, $9$, so the total is $10$ (the value used in Q2). Applications include the decomposition of predictive uncertainty in ensembles into aleatoric (average within-model variance) and epistemic (variance of model means) parts (Chapter 55), and the variance reduction of Rao–Blackwellization: replacing an estimator by its conditional expectation removes the first term, never increasing the variance.

**Q10 (stats). "You estimate $\mathbb E_p[f]$ with samples from $q$. When is importance sampling a bad idea, and how do you diagnose it?"** The estimator $\frac1n\sum_iw_if(x_i)$ with $w_i=p(x_i)/q(x_i)$ is unbiased when $q>0$ wherever $pf\ne0$. Its variance involves $\mathbb E_q[w^2f^2]=\mathbb E_p[wf^2]$, which is infinite if $q$ has lighter tails than $p$. For example, with $p=\mathcal N(0,1)$ and $q=\mathcal N(0,\sigma^2)$, $\mathbb E_q[w^2]=\infty$ when $\sigma^2\le1/2$. A practical diagnostic is the effective sample size $(\sum w_i)^2/\sum w_i^2$, which is $n$ for equal weights and approaches $1$ when one weight dominates. Self-normalized importance sampling, dividing by $\sum w_i$, works when $p$ is known only up to a constant; it is biased but consistent. In RL, importance weights over a trajectory multiply across time steps, so their variance grows exponentially with the horizon, which is why off-policy methods use per-step ratios with clipping (PPO, Chapter 29) or truncation (V-trace, Retrace).

**Q11 (math). "Show that $\arg\max_i(z_i+g_i)$ with independent Gumbel noise samples from $\mathrm{softmax}(z)$."** A standard Gumbel variable has CDF $F(g)=\exp(-e^{-g})$ and density $e^{-g}\exp(-e^{-g})$. The probability that index $k$ wins is $\int f(g)\prod_{i\ne k}F(z_k+g-z_i)\thinspace dg$, where $f$ is evaluated at $g$ for the noise of index $k$. Substituting the Gumbel forms gives $\int e^{-g}\exp(-e^{-g}\sum_ie^{z_i-z_k})\thinspace dg$, and with $t=e^{-g}$ this is $\int_0^\infty\exp(-tS)\thinspace dt=1/S$ with $S=\sum_ie^{z_i-z_k}$, which equals $e^{z_k}/\sum_ie^{z_i}$. The trick turns sampling into an optimization problem, which is the basis of the Gumbel-softmax relaxation (Chapter 2, Q11), of sampling without replacement through top $k$ of perturbed logits, and of some speculative-decoding implementations that share random numbers between draft and target models.

**Q12 (stats). "A symmetric random walk starts at 0. What is the probability it reaches $+a$ before $-b$, and how long does it take on average?"** The walk $S_t$ is a martingale, and so is $S_t^2-t$. Optional stopping at the exit time $\tau$, which is justified because $\tau$ has finite expectation and the increments are bounded, gives $\mathbb E[S_\tau]=0$, so $a\thinspace P(+a)-b(1-P(+a))=0$ and $P(+a)=b/(a+b)$. From the second martingale, $\mathbb E[\tau]=\mathbb E[S_\tau^2]=a^2\frac{b}{a+b}+b^2\frac{a}{a+b}=ab$. For $a=b=10$ the walk needs 100 steps on average. The gambler's-ruin version, with a fixed bankroll against an infinitely rich opponent, has $P(\text{ruin})=1$ in a fair game: optional stopping fails there because the expected time is infinite. Chapter 63's laboratory checks a related game by simulation.

**Q13 (stats). "How many draws with replacement until every one of $n$ classes has appeared at least once?"** After $k$ classes have been seen, each draw finds a new one with probability $(n-k)/n$, so the waiting time for the next new class is geometric with mean $n/(n-k)$. Summing, $\mathbb E[T]=n\sum_{k=1}^n1/k=nH_n\approx n(\ln n+0.577)$. For $n=100$ this is about $519$. The ML uses are planning: how many random samples to expect before every class of a balanced dataset appears in a buffer, how many random hyperparameter configurations before covering a grid, how many tokens before every vocabulary item appears in a uniform stream. The variance is of order $n^2$, with standard deviation about $1.28n$, so the realized value often exceeds the mean considerably.

**Q14 (math). "Why is the log of an unbiased likelihood estimate biased, and in which direction?"** If $\hat Z$ is an unbiased estimator of $Z$, Jensen's inequality for the concave log gives $\mathbb E[\log\hat Z]\le\log\mathbb E[\hat Z]=\log Z$. So any log-likelihood estimate built from an unbiased importance-sampling estimate of the marginal likelihood underestimates it on average. This is exactly why the ELBO is a lower bound (the one-sample case), why the importance-weighted bound with $K$ samples is tighter and increases monotonically to $\log Z$ as $K\to\infty$ (Chapter 22), and why log-likelihoods of models with latent variables reported from small $K$ are conservative. To second order the bias is $-\mathrm{Var}(\hat Z)/(2Z^2)$ (the laboratory's log-normal example gives $-0.126$ against the approximation $-0.141$), so reducing the variance of $\hat Z$ is what tightens the bound.

**Q15 (stats). "Let $X$ and $Y$ be independent exponentials with rates $\lambda$ and $\mu$. What is the distribution of $\min(X,Y)$, and the probability that $X$ is smaller?"** $P(\min>t)=P(X>t)P(Y>t)=e^{-(\lambda+\mu)t}$, so the minimum is exponential with rate $\lambda+\mu$. $P(X< Y)=\int_0^\infty\lambda e^{-\lambda t}e^{-\mu t}dt=\lambda/(\lambda+\mu)$. Memorylessness, $P(X>s+t\mid X>s)=P(X>t)$, makes these "race" arguments work: at any moment the remaining times are again exponential with the same rates. This is the basis of continuous-time Markov chains, Poisson-process superposition (the minimum of the next arrival times of independent Poisson streams), and the exponential-race view of sampling from a categorical distribution, which is equivalent to the Gumbel-max trick of Q11 after a logarithmic change of variables.

```python
# Checks for the interview answers of this section.
import numpy as np, math
from scipy import stats, integrate
rng = np.random.default_rng(0)

# Q1: waiting times for HH and HT by simulation.
def wait(pattern, trials=200_000):
    flips = rng.integers(0, 2, size=(trials, 60)); target = [1 if c == 'H' else 0 for c in pattern]
    hit = (flips[:, :-1] == target[0]) & (flips[:, 1:] == target[1])
    return (hit.argmax(1) + 2)[hit.any(1)].mean()
print("Q1 E[T_HH], E[T_HT]:", round(wait('HH'), 3), round(wait('HT'), 3))

# Q2: forward-KL (moment matching) and reverse-KL fits of a Gaussian to a bimodal mixture.
xs = np.linspace(-12, 12, 4001); dx = xs[1] - xs[0]
pmix = 0.5 * stats.norm.pdf(xs, -3, 1) + 0.5 * stats.norm.pdf(xs, 3, 1)
def rev_kl(m, s):
    q = stats.norm.pdf(xs, m, s); return np.sum(q * (np.log(q + 1e-300) - np.log(pmix + 1e-300))) * dx
best = min(((rev_kl(m, s), m, s) for m in np.linspace(-4, 4, 81) for s in np.linspace(0.5, 4, 36)))
mean = np.sum(xs * pmix) * dx; var = np.sum(xs ** 2 * pmix) * dx - mean ** 2
print(f"Q2 forward-KL fit N({mean:.2f}, {var:.2f});  reverse-KL fit mean {best[1]:.2f}, sd {best[2]:.2f}")

# Q4: expected number of uniforms until the sum exceeds 1.
u = rng.random((300_000, 20)).cumsum(1); print("Q4 E[N]:", ((u <= 1).sum(1) + 1).mean(), " e =", math.e)

# Q5: posterior after one and two independent positives.
post1 = 0.99 * 0.01 / (0.99 * 0.01 + 0.05 * 0.99); odds2 = (0.01 / 0.99) * 19.8 ** 2
print("Q5 P(D|+):", round(post1, 4), " P(D|++):", round(odds2 / (1 + odds2), 4))

# Q6: X and X^2 uncorrelated; X and S*X uncorrelated but dependent.
x = rng.standard_normal(1_000_000); s = rng.choice([-1, 1], size=x.size)
print("Q6 corr(X, X^2):", round(np.corrcoef(x, x ** 2)[0, 1], 4), " corr(X, SX):", round(np.corrcoef(x, s * x)[0, 1], 4), " P(X + SX = 0):", np.mean(x + s * x == 0))

# Q7: Gaussian KL closed form vs numerical integration.
m1, s1, m2, s2 = 0.5, 0.7, -0.3, 1.4
closed = np.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5
num = integrate.quad(lambda t: stats.norm.pdf(t, m1, s1) * (stats.norm.logpdf(t, m1, s1) - stats.norm.logpdf(t, m2, s2)), -20, 20)[0]
print("Q7 KL closed form vs numerical:", closed, num)

# Q8: sample sizes.
print("Q8 CLT p=0.5:", math.ceil(1.96 ** 2 * 0.25 / 0.01 ** 2), " p=0.02 abs 1pt:", math.ceil(1.96 ** 2 * 0.02 * 0.98 / 0.01 ** 2),
      " p=0.02 rel 10%:", math.ceil(1.96 ** 2 * 0.02 * 0.98 / 0.002 ** 2), " Hoeffding:", math.ceil(math.log(40) / (2 * 0.01 ** 2)))

# Q9: variance of the mixture.
comp = rng.integers(0, 2, 1_000_000); ym = rng.standard_normal(comp.size) + np.where(comp, 3, -3)
print("Q9 mixture variance:", round(ym.var(), 3))

# Q10: importance-sampling ESS collapses when q is too narrow.
for sq in (2.0, 1.0, 0.75, 0.5):
    z = rng.normal(0, sq, 100_000); w = stats.norm.pdf(z) / stats.norm.pdf(z, 0, sq)
    print(f"Q10 q = N(0,{sq}^2): ESS/n = {w.sum() ** 2 / (w ** 2).sum() / z.size:.3f}")

# Q11: Gumbel-max sampling frequencies vs softmax.
zl = np.array([1.0, 0.0, -1.0, 2.0]); g = rng.gumbel(size=(400_000, 4))
print("Q11 Gumbel-max:", np.round(np.bincount((zl + g).argmax(1), minlength=4) / 4e5, 4), " softmax:", np.round(np.exp(zl) / np.exp(zl).sum(), 4))

# Q12: random walk exit probability and time (a = 3, b = 7).
a, b = 3, 7; hits = []; times = []
for _ in range(20000):
    pos, t = 0, 0
    while -b < pos < a:
        pos += 1 if rng.random() < 0.5 else -1; t += 1
    hits.append(pos == a); times.append(t)
print("Q12 P(+a first):", np.mean(hits), "theory", b / (a + b), " E[tau]:", np.mean(times), "theory", a * b)

# Q13: coupon collector for n = 100.
n = 100
sims = []
for _ in range(3000):
    seen = np.zeros(n, bool); k = 0; t = 0
    while k < n:
        c = rng.integers(n); t += 1
        if not seen[c]: seen[c] = True; k += 1
    sims.append(t)
print("Q13 coupon collector mean, sd:", np.mean(sims), np.std(sims), " n H_n =", n * sum(1 / k for k in range(1, n + 1)), " 1.28 n =", 1.28 * n)

# Q14: E[log Zhat] < log Z for an unbiased importance-sampling estimate; bias ~ -Var/(2 Z^2).
Z = 1.0; est = rng.lognormal(mean=-0.125, sigma=0.5, size=(200_000,))   # E[est] = 1
print("Q14 E[log Zhat]:", np.log(est).mean(), " second-order approx:", -est.var() / 2)

# Q15: min of exponentials and the race probability.
lam, mu = 2.0, 3.0; X = rng.exponential(1 / lam, 1_000_000); Y = rng.exponential(1 / mu, 1_000_000)
print("Q15 mean of min:", np.minimum(X, Y).mean(), "theory", 1 / (lam + mu), " P(X<Y):", np.mean(X < Y), "theory", lam / (lam + mu))
```

## Exercises

**Exercise 3.1.** A disease has prevalence 0.1%. A test has sensitivity 99% and specificity 99%. After two independent positive tests, what is the probability of disease?

*Solution.* Prior odds $1:999$. Each positive multiplies the odds by $0.99/0.01=99$. After two, odds are $99^2:999=9801:999\approx9.81:1$, so $P\approx0.907$. One positive gives odds $99:999$, a probability of only about 9%.

**Exercise 3.2.** Show that $\mathbb E[X]=\sum_{k\ge1}P(X\ge k)$ for nonnegative integer $X$, and use it to find the expected number of rolls of a fair die until a 6.

*Solution.* $X=\sum_{k\ge1}\mathbf 1[X\ge k]$; take expectations. For the die, $P(X\ge k)=(5/6)^{k-1}$, so $\mathbb E[X]=\sum_{k\ge1}(5/6)^{k-1}=6$.

**Exercise 3.3.** $X_1,\ldots,X_n$ are independent Uniform(0,1). Find $\mathbb E[\min_iX_i]$.

*Solution.* $P(\min>t)=(1-t)^n$, so $\mathbb E[\min]=\int_0^1(1-t)^n\thinspace dt=\frac{1}{n+1}$.

**Exercise 3.4.** Prove that $I(X;Y)\ge0$ and that it is zero only under independence.

*Solution.* $I(X;Y)=D_{\mathrm{KL}}(p(x,y)\Vert p(x)p(y))$, which is nonnegative by Gibbs' inequality and zero exactly when the joint equals the product of marginals.

**Exercise 3.5.** A model assigns the correct class probabilities 0.51 and 0.99 on two examples. Both are classified correctly. Compute their cross-entropy losses and explain why accuracy and cross-entropy can disagree.

*Solution.* $-\log0.51\approx0.673$ and $-\log0.99\approx0.010$. Accuracy depends only on the argmax; cross-entropy uses the full probability. A confident mistake is punished severely: $-\log0.01\approx4.61$, $-\log10^{-4}\approx9.21$.

**Exercise 3.6.** Fit $q=\mathcal N(m,s^2)$ to $p=\frac12\mathcal N(-3,1)+\frac12\mathcal N(3,1)$ by minimizing forward KL. What are $m$ and $s^2$?

*Solution.* Minimizing $D_{\mathrm{KL}}(p\Vert q)$ over Gaussians matches moments (the Gaussian is an exponential family with sufficient statistics $x,x^2$): $m=\mathbb E_p[x]=0$ and $`s^2=\mathrm{Var}_p(x)=1+9=10`$, by the law of total variance (within-component variance 1, between-component variance 9). The fit covers both modes and puts its peak where $p$ has almost no mass.

**Exercise 3.7.** Derive the stationary distribution of a two-state chain with $P(0\to1)=a$ and $P(1\to0)=b$.

*Solution.* Detailed balance: $\pi_0a=\pi_1b$ with $\pi_0+\pi_1=1$ gives $\pi_0=b/(a+b)$ and $\pi_1=a/(a+b)$. The second eigenvalue is $1-a-b$, which sets the convergence rate.

**Exercise 3.8.** Show that the variance of the mean of $n$ equicorrelated variables tends to $\rho\sigma^2$, and explain the consequence for evaluating a model on 10,000 examples drawn from 100 users.

*Solution.* From $\mathrm{Var}(\bar X)=\sigma^2/n+\frac{n-1}{n}\rho\sigma^2$. If examples from the same user are correlated, the effective sample size is closer to the number of users than to the number of examples. Confidence intervals must be computed at the user level, for example by a cluster bootstrap (Chapter 4).

**Exercise 3.9.** Show that sampling $\arg\max_i(z_i+g_i)$ with Gumbel noise $g_i$ gives $`P(i)=\mathrm{softmax}(z)_i`$.

*Solution.* The Gumbel CDF is $F(g)=e^{-e^{-g}}$ with density $e^{-g}e^{-e^{-g}}$. Then $P(i\text{ wins})=\int f(g)\prod_{j\neq i}F(z_i+g-z_j)\thinspace dg$. Substituting and simplifying, $\prod_{j\neq i}\exp(-e^{-(z_i+g-z_j)})\cdot e^{-g}e^{-e^{-g}}=e^{-g}\exp\big(-e^{-g}\sum_je^{z_j-z_i}\big)$ (the $j=i$ term supplies the last factor). With $c=\sum_je^{z_j-z_i}$, $\int e^{-g}e^{-ce^{-g}}dg=1/c=e^{z_i}/\sum_je^{z_j}$.

## Fundamentals and follow-up

### Base rates and independent evidence

**Fundamentals.** Out of 1,000 people, 10 have a condition. A test flags 8 of those people and 99 of the other people. What fraction of positive results are true positives?

**Follow-up.** A second test has sensitivity $0.8$ and false-positive rate $0.1$, as does the first. Assume the tests are independent within each condition group and the prevalence is $0.01$. Compute the probability of the condition after two positives.

### Worked solutions

**Fundamentals.** There are $8+99=107$ positive results and 8 correspond to the condition. The fraction is $8/107$, about 7.5%. The denominator counts the people whose test is positive because that is the population the question conditions on.

**Follow-up.** The joint probability of having the condition and testing positive twice is $0.01(0.8)^2=0.0064$. The joint probability of the other way to get two positives is $0.99(0.1)^2=0.0099$. Dividing the first probability by their sum gives $0.0064/0.0163\approx0.393$. Independence is conditional on condition status. Shared causes of false positives could invalidate the product for the unaffected group.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

The CS229 probability review ([S15](source:S15)) is a compact summary of definitions. For rigour and many exercises, see Bertsekas and Tsitsiklis, *Introduction to Probability* (the text of MIT 6.041), and the MIT 6.262 notes on stochastic processes ([B19](source:B19)) for Poisson processes, Markov chains, and martingales. The MIT 6.441 notes ([B17](source:B17)) develop information theory rigorously, and Cover and Thomas, *Elements of Information Theory*, remains the standard text. MacKay, *Information Theory, Inference, and Learning Algorithms* (freely readable from the author), connects information theory, Monte Carlo methods, and learning. Murphy's *Probabilistic Machine Learning: Advanced Topics* ([B04](source:B04)) covers Monte Carlo, MCMC, and gradient estimators in depth; Mohamed et al., "Monte Carlo gradient estimation in machine learning" (JMLR, 2020), surveys the score-function and pathwise estimators.

For the sequential constructions, see Howard, Ramdas, McAuliffe and Sekhon, [Time-uniform, nonparametric, nonasymptotic confidence sequences](https://arxiv.org/abs/1810.08240), especially its nonnegative-process approach and explicitly stated sampling assumptions. The measure and change-of-variables arguments above are derived in the text; the probability/statistics source guides provide additional foundational treatments.
