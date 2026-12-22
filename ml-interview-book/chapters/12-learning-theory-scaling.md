# Learning theory, generalization, and scaling laws

Suppose you train two models and choose the one with lower training error. Even if both would make the same number of mistakes on new data, the winner is usually the one that benefited more from the particular examples it saw. The effect grows when you choose among many models. Learning theory asks when performance on the training data still tells us something reliable about new examples.

The chapter has three parts. The first builds the classical answer: count how many different rules the learner could have chosen, and collect enough data to cover all of them. The second explains why that answer is not enough for deep networks, and what has been proposed instead. The third turns from guarantees to measurements: scaling laws, which predict how the loss falls when the model, the data and the compute grow.

We assume expectations, variances and independence (Chapter 3), and least squares (Chapter 7). Each bound is derived here, and each is followed by a calculation with small numbers. Throughout, $\ln$ is the natural logarithm.

**Notation.** One example is $z=(x,y)$, an input and its label. Examples come from an unknown distribution $\mathcal D$. The training set $S=(z_1,\ldots,z_m)$ holds $m$ independent draws from it. A prediction rule is also called a **hypothesis** and is written $h$. The set of rules that the learner may return is the **hypothesis class** $\mathcal H$. The loss of rule $h$ on example $z$ is $\ell(h,z)$.

## Risk decompositions

### Population versus empirical risk

We care about the average loss on fresh data. This is the **population risk**, an expectation over a new draw $z$:

```math
L_{\mathcal D}(h)=\mathbb E_{z\sim\mathcal D}[\ell(h,z)].
```

We cannot compute it, because $\mathcal D$ is unknown. What we can compute is the average over the examples we have, the **empirical risk**:

```math
L_S(h)=\frac1m\sum_{i=1}^m\ell(h,z_i).
```

If the loss is 1 for a mistake and 0 otherwise, called the **zero-one loss**, the two numbers are simply the error rate on new data and the error rate on the sample.

**A rule fixed in advance.** Suppose $h$ was chosen before looking at $S$. Each term $\ell(h,z_i)$ has expectation $L_{\mathcal D}(h)$, so their average does too. The empirical risk is then an unbiased estimate. How far off can it be? If every loss lies between 0 and 1, **Hoeffding's inequality** (Chapter 3) says

```math
\Pr\big(|L_S(h)-L_{\mathcal D}(h)|>t\big)\le2e^{-2mt^2}.
```

Let us read it with numbers. We want to be wrong at most 5% of the time, so we set $2e^{-2mt^2}=0.05$. Dividing by 2 and taking logarithms gives $2mt^2=\ln40$, hence $t=\sqrt{\ln40/(2m)}$. With $m=100$ examples, $t\approx0.136$. With $m=1000$, $t\approx0.043$. Ten times more data shrinks the uncertainty by $\sqrt{10}\approx3.2$, not by 10. This $1/\sqrt m$ rate will appear again and again.

**A rule chosen by looking at the data.** Now let $\hat h$ be the rule with the lowest empirical risk on $S$. The argument above no longer applies, because $\hat h$ depends on $S$. It was selected precisely because it did well on this sample, and part of doing well is luck. So its empirical risk is, on average, too optimistic. The difference

```math
L_{\mathcal D}(\hat h)-L_S(\hat h)
```

is the **generalization gap**. Controlling it is the central task of the theory.

Everything here assumes that new data come from the same distribution as the training data. We return to that assumption at the end of this part.

### Why repeated choices consume a test set

Selection creates optimism even when nobody trains on the test set. Suppose eight candidate classifiers all guess at random, so each has true accuracy $1/2$. Assume that the guesses are independent across classifiers and across examples. We test them on four examples.

One given classifier gets all four right with probability $(1/2)^4=1/16$. It fails to do so with probability $15/16$. All eight fail with probability $(15/16)^8\approx0.60$. So with probability about $0.40$ at least one classifier shows 100% accuracy. If we choose that one and report its score, we report 100% for a coin flip.

Real models make correlated errors, so this example does not predict how large the bias is on a real benchmark. It does show why the roles must be separated. Train on one split. Use a second split, the validation set, to choose models and thresholds. Keep a third split to assess the final procedure once. As soon as a test score has guided a change, that test set has become part of model selection.

### Approximation, estimation, and optimization error

When a model disappoints, there are three possible reasons, and each has a different remedy. In this section we write $L$ for the population risk, and we name four rules.

| Rule | Meaning |
|---|---|
| $h^\star$ | the best rule of all, with no restriction on its form |
| $`h_{\mathcal H}`$ | the best rule in our class, measured on the population |
| $\hat h$ | the rule in the class with the lowest training risk |
| $\tilde h$ | the rule that our optimizer actually returns |

The **approximation error** is $`L(h_{\mathcal H})-L(h^\star)`$. It is the price of restricting ourselves to the class. A straight line fitted to a parabola pays it, no matter how much data we collect.

The **estimation error** is $`L(\hat h)-L(h_{\mathcal H})`$. It is the price of choosing the rule from a finite sample.

The **optimization error** is $`\epsilon_{\text{opt}}=L_S(\tilde h)-L_S(\hat h)`$, which is never negative. It is the price of not minimizing the training risk completely. Notice that it is measured on the *training* risk. A positive optimization error does not have to hurt on new data. Stopping early sometimes helps.

**How they combine.** Suppose that for every rule in the class the training and the population risk differ by at most $\Delta$. To compare $L(\tilde h)$ with $`L(h_{\mathcal H})`$, we insert terms that cancel in pairs:

```math
\begin{aligned}
L(\tilde h)-L(h_{\mathcal H})
={}&\underbrace{[L(\tilde h)-L_S(\tilde h)]}_{\le\Delta}
 +\underbrace{[L_S(\tilde h)-L_S(\hat h)]}_{=\epsilon_{\text{opt}}}\\
 &+\underbrace{[L_S(\hat h)-L_S(h_{\mathcal H})]}_{\le0}
 +\underbrace{[L_S(h_{\mathcal H})-L(h_{\mathcal H})]}_{\le\Delta}.
\end{aligned}
```

The third bracket is not positive because $\hat h$ has the lowest training risk in the class. So the excess over the best rule in the class is at most $2\Delta+\epsilon_{\text{opt}}$.

**Example.** The best rule in the class has 8% population error. Training and population error differ by at most 2 points for every rule in the class. The optimizer stops 1 point above the lowest training error. Then the returned rule has at most $8+2\cdot2+1=13$ percent error.

This gives three ways to improve. A richer class lowers the approximation error but usually raises $\Delta$. More representative data lowers $\Delta$. Better optimization lowers $`\epsilon_{\text{opt}}`$. A lower training loss alone does not tell us which of the three we need.

### The bias-variance decomposition

The previous split compared rules. For squared loss there is another split, which asks what would happen if we repeated the whole experiment with new training sets.

**Setup.** The label is $y=f(x)+\varepsilon$, where $f$ is the true function and $\varepsilon$ is noise with mean 0 and variance $\sigma^2$, independent of the training set. Training on $S$ gives the predictor $\hat f_S$. Fix one input $x$. Since $S$ is random, $\hat f_S(x)$ is a random number. Its average over training sets is $`\bar f(x)=\mathbb E_S[\hat f_S(x)]`$.

**Derivation.** We omit $x$ from the notation. Add and subtract $\bar f$:

```math
y-\hat f_S=\underbrace{(f-\bar f)}_{a}+\underbrace{(\bar f-\hat f_S)}_{b}+\varepsilon.
```

Square it. We get $a^2+b^2+\varepsilon^2+2ab+2a\varepsilon+2b\varepsilon$. Now take the expectation over $S$ and $\varepsilon$, and look at the three cross terms. In the first, $a$ is a fixed number and $\mathbb E[b]=\bar f-\mathbb E_S[\hat f_S]=0$, so $\mathbb E[2ab]=0$. In the second, $\mathbb E[\varepsilon]=0$, so $\mathbb E[2a\varepsilon]=0$. In the third, $b$ depends only on $S$, and $\varepsilon$ is independent of $S$, so $\mathbb E[2b\varepsilon]=2\thinspace\mathbb E[b]\mathbb E[\varepsilon]=0$.

Only the squares remain:

```math
\mathbb E\big[(y-\hat f_S(x))^2\big]=\underbrace{\big(f(x)-\bar f(x)\big)^2}_{\text{bias}^2}+\underbrace{\mathbb E_S\big[(\hat f_S(x)-\bar f(x))^2\big]}_{\text{variance}}+\underbrace{\sigma^2}_{\text{noise}}.
```

**Bias** is the error of the average prediction. It is what remains wrong even after averaging over many training sets, and it is large when the model is too rigid. **Variance** is how much the prediction moves when the training set changes. It is large when the model is flexible enough to follow the noise. The **noise** is in the label itself, so no model can remove it.

**A complete example.** Take $f(x)=\sin(2\pi x)$, 20 equally spaced inputs between 0 and 1, and noise with standard deviation $0.3$, so $\sigma^2=0.09$. Fit polynomials of increasing degree by least squares. A polynomial of degree $k$ has $k+1$ coefficients, and Chapter 7 shows that the variance averaged over the training inputs is $\sigma^2(k+1)/20$. For example, degree 3 gives $0.09\cdot4/20=0.018$. The errors below are averaged over the same 20 inputs. "New labels" means fresh noise at those inputs.

| Degree | Bias² | Variance | Expected training error | Expected error on new labels |
|---:|---:|---:|---:|---:|
| 0 | 0.475 | 0.0045 | 0.561 | 0.570 |
| 1 | 0.231 | 0.009 | 0.312 | 0.330 |
| 3 | 0.006 | 0.018 | 0.078 | **0.114** |
| 5 | 0.000 | 0.027 | 0.063 | 0.117 |
| 9 | 0.000 | 0.045 | 0.045 | 0.135 |

The training error always falls. The error on new labels first falls, while the bias shrinks, and then rises, because after degree 5 there is no bias left to remove and each new coefficient only adds variance. This is the classical **U-shaped curve**.

Two warnings. First, the U shape is a common pattern, not a theorem. For models with many more parameters than examples the curve can come down again, as the section on double descent shows. Second, the clean sum of three terms belongs to squared loss. For zero-one loss there is no equally simple formula. A bias towards the correct side of the threshold does no harm at all, for example.

**Underfitting and overfitting.** A model **underfits** when it misses structure that the data contain: training and validation error are both high. A model **overfits** when it has learned details of the sample that do not hold on new data. The sign is that validation error becomes worse while training error improves. A gap between the two errors is normal and is not by itself a problem. Zero training error is not a proof of harmful overfitting either.

### Learning curves: which remedy to try

A **learning curve** plots training and validation error against the number of training examples. It helps us decide between more data and a different model.

Linear regression gives a case that we can calculate. Suppose $y$ depends on 20 independent standard normal features, and the noise variance is 1. The large model uses all 20 features. The small model uses only 2 of them, and the 18 that it ignores carry signal of variance 1. For the small model, that missing signal acts as extra noise, so its noise variance is 2.

For least squares with $p$ features, noise variance $s^2$ and $n$ examples, the expected training error is $s^2(1-p/n)$. The expected error on new data is $s^2\big(1+p/(n-p-1)\big)$. We derive the second formula later in this chapter.

| Examples | Large model: train / new | Small model: train / new |
|---:|---:|---:|
| 30 | 0.33 / 3.22 | 1.87 / 2.15 |
| 40 | 0.50 / 2.05 | 1.90 / 2.11 |
| 100 | 0.80 / 1.25 | 1.96 / 2.04 |
| 1000 | 0.98 / 1.02 | 2.00 / 2.00 |

The small model has almost converged at 100 examples: its two errors are close, and both are far above the noise level of 1. More data will not help it. It needs more features. The large model has a wide gap at 30 examples, and there the small model is better. More data closes the gap, and at 1000 examples the large model is close to the noise level.

So we can read a learning curve as follows. If the two errors are close and too high, the model is too weak, the features lack information, or the labels are noisy: change the model or the features. If the gap is large and still closing, more data, augmentation or regularization should help. If the training error is itself high, look for an optimization problem before you change anything else.

Compare these errors with a reference, such as human performance or an estimate of the label noise. A training error of 10% means underfitting if people make 1% errors. It may be excellent if people disagree on 10% of the labels.

### When the distribution changes

The guarantees in this chapter assume that training and new examples are independent draws from one distribution. This is abbreviated **i.i.d.**, for independent and identically distributed. Three kinds of change break it.

Under **covariate shift**, the inputs change but the relation between input and label stays the same. An example is a medical model used in a hospital with older patients. Under **label shift**, the frequencies of the classes change while each class looks the same. An example is a disease that becomes more common. Under **concept shift**, the same input now deserves a different label. An example is fraud, where the fraudsters adapt.

A small gap on an i.i.d. test set says nothing about any of these. The i.i.d. assumption also fails when examples are dependent. Ten thousand frames from ten videos are closer to ten independent examples than to ten thousand. Chapter 57 treats detection and remedies.

## PAC learning

### What a guarantee looks like

We want a statement of the following kind: "with enough examples, the rule we return is almost as good as the best rule available, except with small probability". There are two tolerances in this sentence.

The **accuracy** $\epsilon$ says how much worse than the best we accept. The **confidence parameter** $\delta$ is the probability that the training sample is so unlucky that the guarantee fails. A learner whose result is good up to $\epsilon$, with probability at least $1-\delta$, is **probably approximately correct**, or PAC.

**Definition.** A class $\mathcal H$ is **PAC learnable** if there are a learning algorithm and a function $m(\epsilon,\delta)$ with the following property. For every distribution $\mathcal D$, every $\epsilon$ and $\delta$ between 0 and 1, and every sample size of at least $m(\epsilon,\delta)$, the algorithm returns with probability at least $1-\delta$ a rule $\hat h$ with

```math
L_{\mathcal D}(\hat h)\le\min_{h\in\mathcal H}L_{\mathcal D}(h)+\epsilon.
```

(If no rule reaches the minimum, read "greatest lower bound".) The smallest such function $m(\epsilon,\delta)$ is the **sample complexity**. The important words are *for every distribution*: the required sample size may not depend on the unknown $\mathcal D$.

There are two versions. In the **realizable** case we assume that some rule in the class makes no errors at all, so the minimum is 0. In the **agnostic** case we make no such assumption.

### Finite classes

Let $\mathcal H$ contain finitely many rules, $|\mathcal H|$ of them, fixed before we see the data. We use the zero-one loss.

**Realizable case.** Some rule is perfect, so we can always find a **consistent** rule, one with no mistakes on the training sample. Could a consistent rule still be bad? Call a rule bad if its population error is above $\epsilon$.

*Step 1: one bad rule.* On one example it is right with probability below $1-\epsilon$. On all $m$ independent examples it is right with probability at most $(1-\epsilon)^m$. Since $1-u\le e^{-u}$, this is at most $e^{-m\epsilon}$.

*Step 2: all bad rules.* The probability that at least one of several events happens is at most the sum of their probabilities. This is the **union bound**. There are at most $|\mathcal H|$ bad rules, so the probability that any of them looks perfect is at most $|\mathcal H|e^{-m\epsilon}$.

*Step 3: solve for the sample size.* We want $|\mathcal H|e^{-m\epsilon}\le\delta$. Taking logarithms gives

```math
m\ge\frac{\ln|\mathcal H|+\ln(1/\delta)}{\epsilon}.
```

With this many examples, with probability at least $1-\delta$, *every* consistent rule has population error at most $\epsilon$. It does not matter which one the learner picks.

**Example.** We have 100 candidate rules. We want at most 5% error, with 95% confidence. The bound gives $(\ln100+\ln20)/0.05=(4.605+2.996)/0.05\approx152.02$, so 153 examples are enough. With 10,000 candidate rules instead of 100, we need $(9.210+2.996)/0.05\approx244.1$, so 245. A hundred times more rules cost only 92 more examples, because only the logarithm of the size matters.

This number is sufficient, not necessary. If the rules make errors on almost the same inputs, the union bound counts the same event many times, and fewer examples would do.

**Agnostic case.** Now even the best rule may make mistakes. For each fixed rule, Hoeffding's inequality bounds the probability of a deviation above $a$ by $2e^{-2ma^2}$. Sum over the class and set the result equal to $\delta$: $2|\mathcal H|e^{-2ma^2}=\delta$. Solving for $a$ gives

```math
a=\sqrt{\frac{\ln|\mathcal H|+\ln(2/\delta)}{2m}}.
```

With probability at least $1-\delta$, *all* rules at once have training and population errors that differ by at most $a$. This property is called **uniform convergence**. The word uniform means "for all rules at the same time". That is what we need, because we do not know in advance which rule the data will make us choose.

From uniform convergence we get a guarantee for the rule $\hat h$ with the lowest training error. Let $`h_{\mathcal H}`$ be the best rule in the class. Then

```math
L_{\mathcal D}(\hat h)\le L_S(\hat h)+a\le L_S(h_{\mathcal H})+a\le L_{\mathcal D}(h_{\mathcal H})+2a.
```

The first and last steps use uniform convergence, and the middle one uses that $\hat h$ minimizes the training error. The factor 2 appears because the sample may flatter $\hat h$ and at the same time be unfair to $`h_{\mathcal H}`$.

**The two cases have different rates.** The realizable sample size grows like $1/\epsilon$ and the agnostic one like $1/\epsilon^2$. The reason is that a bad rule in the realizable case is exposed by a single mistake. In the agnostic case we must distinguish an error rate of 10% from one of 11%, and that takes many more observations.

**Counting bits.** A model stored as 1,000 numbers of 32 bits can represent at most $2^{32000}$ different rules, so $\ln|\mathcal H|\le32000\ln2\approx22{,}181$. For a gap of at most $a=0.05$ with $\delta=0.05$, the formula asks for $m\approx22{,}184/(2\cdot0.0025)\approx4.4$ million examples. If we want the *returned rule* to be within $0.05$ of the best one, we need $2a=0.05$, so $a=0.025$, and four times as many. The bound is valid for any model stored in a computer. For large models it is usually too pessimistic to be useful.

One condition is easy to miss. The class must be fixed before we see the data. If we look at the data, design ten rules, and then count $|\mathcal H|=10$, we have cheated. We must count every rule that we could have designed.

### Different prices for different rules

The union bound gave every rule the same share $\delta/|\mathcal H|$ of the allowed failure probability. We may divide $\delta$ differently, as long as we decide before seeing the data. Give each rule $h$ a weight $p(h)\ge0$ with total at most 1, and allow it the failure probability $\delta\thinspace p(h)$. The one-sided Hoeffding bound $e^{-2mt^2}=\delta\thinspace p(h)$ gives a deviation $t$ that depends on the rule. With probability at least $1-\delta$, for all rules at once,

```math
L_{\mathcal D}(h)\le L_S(h)+\sqrt{\frac{\ln(1/p(h))+\ln(1/\delta)}{2m}}.
```

This is the **Occam bound**. Rules that we considered likely in advance pay little, and surprising rules pay more. It even works for infinitely many rules, provided that they can be listed.

**Link to description length.** Suppose each rule is written as a string of $b(h)$ bits, using a code in which no codeword is the beginning of another. Then the weights $p(h)=2^{-b(h)}$ have a total of at most 1 (Kraft's inequality, Chapter 3). The price becomes $\ln(1/p(h))=b(h)\ln2$. A rule with a short description generalizes with fewer examples. This is a precise version of "prefer the simpler explanation", and it is the basis of the **minimum description length** principle: choose the model that gives the shortest total description of the model plus the data given the model.

### Structural risk minimization

In practice we rarely have one class. We have a sequence of growing ones: trees of depth 1, 2, 3, or polynomials of degree 1, 2, 3. Which should we use? **Structural risk minimization** (SRM) answers with the same accounting. Give class number $k$ the share $\delta/2^k$. The shares add up to at most $\delta$, because $\frac12+\frac14+\frac18+\cdots=1$. Inside class $k$, divide the share equally among its rules. Then choose the rule that minimizes

```math
\underbrace{L_S(h)}_{\text{fit}}+\underbrace{\sqrt{\frac{\ln|\mathcal H_k|+k\ln2+\ln(1/\delta)}{2m}}}_{\text{price of class }k}.
```

**Example.** With $m=1000$ and $\delta=0.05$, three nested classes give the following.

| Class | Number of rules | Lowest training error | Price | Sum |
|---:|---:|---:|---:|---:|
| 1 | 10 | 0.20 | 0.055 | 0.255 |
| 2 | 1,000 | 0.12 | 0.075 | **0.195** |
| 3 | 1,000,000 | 0.11 | 0.097 | 0.207 |

For class 2 the price is $\sqrt{(6.908+1.386+2.996)/2000}\approx0.075$. The third class has the lowest training error, but the improvement of one point does not pay for the additional $0.022$. SRM chooses class 2. The sum is also a guarantee: with probability at least 95%, the population error of that rule is at most $0.195$.

Penalties of the form "loss plus $\lambda$ times complexity" follow the same idea. In practice, though, $\lambda$ is usually chosen on a validation set, because the theoretical prices are too pessimistic. A validation set of size $m'$ used to compare $K$ trained models is itself a finite class of size $K$. Its price is only about $\sqrt{\ln K/(2m')}$. That is why a held-out set works so well.

### VC dimension

A linear classifier has real-valued weights, so its class is infinite and $\ln|\mathcal H|$ is useless. Yet on a sample of $m$ points, a rule matters only through the labels it assigns to these points. There are at most $2^m$ ways to label them, and often far fewer that the class can produce.

**Growth function.** Let $\tau(m)$ be the largest number of different labelings that the class can produce on any $m$ points. A set of points is **shattered** if the class can produce all $2^m$ labelings of it. The **VC dimension** $d$ (after Vapnik and Chervonenkis) is the size of the largest set that can be shattered. If sets of every size can be shattered, it is infinite.

Watch the quantifiers. To show that the dimension is at least $d$, find *one* set of $d$ points that is shattered. To show that it is below $d+1$, prove that *no* set of $d+1$ points can be shattered.

**Thresholds on a line.** The rule returns 1 if $x>a$ and 0 otherwise. One point can get either label, so the dimension is at least 1. Take two points $x_1< x_2$. Moving $a$ from left to right gives the labels $(1,1)$, then $(0,1)$, then $(0,0)$. The labeling $(1,0)$ is impossible, because the positive side is always on the right. So the dimension is 1. On $m$ points there are $m+1$ labelings, one for each position of the threshold between the points.

**Intervals.** The rule returns 1 inside $[a,b]$. Two points can be labeled in all four ways. For three points, the labeling $(1,0,1)$ is impossible, because an interval that contains the outer two also contains the middle one. The dimension is 2.

**Lines in the plane.** Three points that form a triangle can be labeled in all 8 ways by a line. Four points cannot, and there are two cases. If one point lies inside the triangle of the other three, it cannot be negative while they are positive, because the positive side of a line is convex. If the four points form a convex quadrilateral, the labeling with one diagonal positive and the other negative is impossible: the diagonals cross, so the crossing point would lie on both sides. This is the XOR pattern of Chapter 7. (If three points lie on a line, the middle one cannot differ from the outer two.) So the dimension is 3. In general, linear classifiers with an intercept in $\mathbb R^p$ have dimension $p+1$.

**It is not the number of parameters.** The rules $\mathrm{sign}(\sin(\omega x))$ have one parameter $\omega$ and infinite VC dimension, because a fast enough wave can hit any pattern of signs on suitably placed points. For networks with $W$ weights, $L$ layers and piecewise-linear activations such as ReLU, the dimension is at most of order $WL\ln W$, and there are networks where it is at least of order $WL\ln(W/L)$ ([Bartlett et al., 2019](https://jmlr.org/papers/v20/17-612.html)). For modern models this is far more than the number of training examples.

### Why finite VC dimension is enough

Two facts turn the VC dimension into a guarantee. The first is that the growth function becomes small as soon as $m$ exceeds $d$.

**Sauer–Shelah lemma.** If the VC dimension is $d$, then

```math
\tau(m)\le\sum_{i=0}^d\binom mi\le\Big(\frac{em}d\Big)^d\qquad\text{for }m\ge d.
```

For $d=3$ and $m=10$ the sum is $1+10+45+120=176$, out of $2^{10}=1024$ labelings. For $m=32$ it is 5,489 out of more than four billion. Below the VC dimension the count doubles with each point. Above it, it grows only like a polynomial.

*Proof.* We prove a stronger statement. On any finite set $C$ of points, the number of labelings that the class produces is at most the number of subsets of $C$ that it shatters. (The empty set counts as shattered.) The lemma follows, since a shattered subset has at most $d$ elements, and there are $\binom mi$ subsets of size $i$.

We use induction on the number of points. For one point $c$ there are two cases. If only one label is possible, there is 1 labeling and 1 shattered subset, the empty one. If both are possible, there are 2 labelings and 2 shattered subsets, the empty set and $`\lbrace c\rbrace`$.

Now take a larger set, choose one point $c$, and let $C'$ be the set without it. List all labelings of $C$ and hide the label of $c$. Some of the resulting labelings of $C'$ come from only one labeling of $C$, and others come from two, which differ only at $c$. So

```math
\#\text{labelings of }C=\#\text{labelings of }C'+\#\text{labelings of }C'\text{ that extend both ways}.
```

By induction, the first number is at most the number of shattered subsets of $C'$. These are the shattered subsets of $C$ that do *not* contain $c$. For the second number, consider only the labelings that extend both ways. By induction, their number is at most the number of subsets $B$ of $C'$ that they shatter. For each such $B$, the set $B$ together with $c$ is shattered by the class, because every pattern on $B$ occurs with both labels at $c$. These are shattered subsets of $C$ that *do* contain $c$. The two groups do not overlap, so the total is at most the number of shattered subsets of $C$. $\square$

**A check for the plane.** For half-planes and $m$ points of which no three lie on a line, the exact number of labelings is known: $m^2-m+2$ (Cover, 1965). The program below finds them by trying all relevant directions.

```python
import numpy as np, math
from threadpoolctl import threadpool_limits

# Growth function of half-planes in the plane: enumerate dichotomies and compare with Cover's count and Sauer.
def lt_halfplane_dichotomies(seed=1201):
    g = np.random.default_rng(seed)
    for m in (4, 8, 16, 32):
        P = g.standard_normal((m, 2)); labs = set()
        # every dichotomy by a line is realised by a direction and a threshold between consecutive projections;
        # directions perpendicular to a line through two points are the critical ones, so probe around them
        angles = []
        for i in range(m):
            for j in range(i + 1, m):
                d = P[j] - P[i]; a = math.atan2(d[1], d[0]) + math.pi / 2
                angles += [a - 1e-7, a + 1e-7, a + math.pi - 1e-7, a + math.pi + 1e-7]
        for a in angles:
            proj = P @ np.array([math.cos(a), math.sin(a)]); order = np.argsort(proj)
            lab = np.zeros(m, bool)
            labs.add(lab.tobytes())
            for k in order:
                lab[k] = True; labs.add(lab.tobytes())
        cover = m * m - m + 2
        sauer = sum(math.comb(m, i) for i in range(4))
        print(f'm={m:2d}: dichotomies found {len(labs):5d}; Cover count m^2-m+2 = {cover:5d}; Sauer bound (d=3) {sauer:5d}; 2^m = {2**m}')
lt_halfplane_dichotomies()
```

| Points $m$ | Labelings found | $m^2-m+2$ | Sauer–Shelah bound | All labelings $2^m$ |
|---:|---:|---:|---:|---:|
| 4 | 14 | 14 | 15 | 16 |
| 8 | 58 | 58 | 93 | 256 |
| 16 | 242 | 242 | 697 | 65,536 |
| 32 | 994 | 994 | 5,489 | $4.3\times10^9$ |

**The second fact: a second sample.** We would like to use the union bound over labelings instead of rules. There is an obstacle. The population error depends on all inputs, not only on the $m$ points in the sample. The way around it is an imaginary second sample $S'$ of the same size, called a **ghost sample**.

*Step 1.* Suppose some rule has a gap above $\epsilon$ between its population error and its error on $S$. On the fresh sample $S'$ the same rule will probably have an error close to its population error. So, with probability at least $\frac12$ (if $m$ is not too small), its errors on $S$ and $S'$ differ by more than $\epsilon/2$.

*Step 2.* This second event depends only on the labels that the rule gives to the $2m$ points of $S$ and $S'$. The class can produce at most $\tau(2m)$ labelings of them. So we have a finite problem.

*Step 3.* Apply a Hoeffding-type inequality to each labeling and add up. With the constants worked out, the result is

```math
\Pr\Big(\sup_{h\in\mathcal H}|L_{\mathcal D}(h)-L_S(h)|>\epsilon\Big)\le4\thinspace\tau(2m)\thinspace e^{-m\epsilon^2/8}.
```

Here $\sup$ (supremum) is the largest value, or the limit of larger and larger values if no largest one exists. We gave the idea of the three steps, not a full proof with constants. A complete one is in Shalev-Shwartz and Ben-David, *Understanding Machine Learning*.

Set the right side equal to $\delta$ and solve. The gap is at most

```math
\epsilon=\sqrt{\frac8m\Big(\ln\tau(2m)+\ln\frac4\delta\Big)},\qquad\ln\tau(2m)\le d\ln\frac{2em}d.
```

So $\ln|\mathcal H|$ has been replaced by about $d\ln(m/d)$. **Example.** For half-planes ($d=3$) and $\delta=0.05$, using the Sauer–Shelah sum for $\tau(2m)$, the guaranteed gap is $0.45$ with 1,000 examples and $0.16$ with 10,000. About 28,400 examples are needed for $0.1$. The bound is valid, but in practice the gap of a linear classifier in the plane is much smaller.

### Why infinite VC dimension is fatal

Is the VC dimension only a tool of the proof, or does it really decide what can be learned? It decides.

**Lower bound.** Take $d$ points that the class shatters. Let the inputs be uniform on these points, and choose the labels by $d$ coin flips. Because the set is shattered, every outcome of the coin flips agrees with some rule in the class. Suppose the learner sees $m\le d/2$ examples. Then at least half of the points were not seen. The label of an unseen point is a coin flip that nothing in the data reveals, so any prediction there is wrong with probability $\frac12$. The expected error is at least $\frac12\cdot\frac12=\frac14$. Since this holds on average over the labelings, at least one labeling forces this error.

If the dimension is infinite, such a set exists for every sample size. No number of examples is enough for all distributions.

Together the two directions form the **fundamental theorem of PAC learning**. For binary classification with zero-one loss, a class is PAC learnable if and only if its VC dimension is finite. The sample complexity is of order

```math
\frac{d+\ln(1/\delta)}{\epsilon^2}\ \text{(agnostic)},\qquad\frac{d+\ln(1/\delta)}{\epsilon}\ \text{(realizable, up to a factor }\ln(1/\epsilon)\text{)}.
```

The phrase "for all distributions" explains an apparent contradiction with Chapter 8. A support vector machine with an RBF kernel has infinite VC dimension and still works. The theorem says that no guarantee holds for *every* distribution. On a distribution where the classes are separated by a wide margin, the margin bound below gives a guarantee anyway.

### Covering numbers: replacing a continuum by a grid

The VC dimension counts labelings, so it is made for classification. For real-valued predictions there is a more direct idea. If two parameter vectors are very close, their losses are almost equal, and we need to examine only one of them.

**Definition.** An **$`\epsilon`$-cover** of a set is a finite collection of points such that every element of the set is within distance $\epsilon$ of one of them. The **covering number** $\mathcal N(\epsilon)$ is the size of the smallest cover. The interval $[0,1]$ with $\epsilon=0.1$ has a cover of 5 points: $0.1,0.3,0.5,0.7,0.9$.

**The ball in $`\mathbb R^d`$.** How many points cover a ball of radius $R$? Choose points in the ball one after another, each more than $\epsilon$ away from all earlier ones, until no more fit. The chosen points form a cover, because a point that was not covered could still be added. Now draw a small ball of radius $\epsilon/2$ around each chosen point. These small balls do not overlap, and all of them lie inside a ball of radius $R+\epsilon/2$. Volume in $d$ dimensions grows like the $d$-th power of the radius, so their number is at most

```math
\mathcal N(\epsilon)\le\Big(\frac{R+\epsilon/2}{\epsilon/2}\Big)^d=\Big(1+\frac{2R}\epsilon\Big)^d.
```

**The bound.** Suppose the loss lies in $[0,1]$ and changes by at most $\rho\Vert w-w'\Vert$ when the parameters move from $w$ to $w'$. Such a loss is called **$`\rho`$-Lipschitz** in the parameters. Apply the finite-class bound to the points of the cover. Then move from any $w$ to its nearest cover point. This changes the training risk by at most $\rho\epsilon$ and the population risk by at most $\rho\epsilon$. Hence, with probability at least $1-\delta$, for all $w$ in the ball,

```math
L_{\mathcal D}(w)\le L_S(w)+2\rho\epsilon+\sqrt{\frac{d\ln(1+2R/\epsilon)+\ln(1/\delta)}{2m}}.
```

**Example.** Take $d=10$, $R=\rho=1$, $m=10{,}000$ and $\delta=0.05$. We may choose $\epsilon$ freely, since it appears only in the analysis.

| $\epsilon$ | Rounding cost $2\epsilon$ | Statistical cost | Total |
|---:|---:|---:|---:|
| 0.1 | 0.200 | 0.041 | 0.241 |
| 0.03 | 0.060 | 0.048 | 0.108 |
| 0.01 | 0.020 | 0.053 | 0.073 |
| 0.003 | 0.006 | 0.058 | 0.064 |
| 0.001 | 0.002 | 0.063 | 0.065 |

A coarse grid is cheap to count but rounds too much. A very fine one adds little to the statistical cost, because $\epsilon$ appears inside a logarithm. That is why the bound is, roughly, $\sqrt{d\ln m/m}$: the number of parameters over the number of examples, under a square root.

The parameters matter only through the losses they produce, so one can also cover the set of loss vectors on the sample. Using many grids at once, from coarse to fine, and adding up the small corrections between them is called **chaining**. It removes the logarithm in many cases.

### Rademacher complexity

The bounds so far count the class in the worst case. **Rademacher complexity** measures instead how well the class can fit pure noise on the data that we actually have.

**Definition.** Take the sample $z_1,\ldots,z_m$. Flip a fair coin for each example to get a random sign $\sigma_i\in\lbrace-1,+1\rbrace$. Ask how well the best function in the class $\mathcal F$ correlates with these signs, and average over the coin flips:

```math
\hat{\mathfrak R}_S(\mathcal F)=\mathbb E_\sigma\Big[\sup_{f\in\mathcal F}\frac1m\sum_{i=1}^m\sigma_if(z_i)\Big].
```

A class with a single function $f$ has complexity 0, since the signs average out. A class of functions with values $\pm1$ that can produce every sign pattern has complexity 1: whatever the signs are, some function matches all of them. This is the link to the experiment of training a network on random labels.

**Example.** With $m=2$, let the class contain the constant functions $+1$ and $-1$. The four sign patterns are $(+,+)$, $(+,-)$, $(-,+)$ and $(-,-)$. The best correlations are 1, 0, 0 and 1. The average is $\frac12$.

**The bound.** Let $\mathcal F$ be the class of losses $z\mapsto\ell(h,z)$, one for each rule $h$, with values in $[0,1]$. Let $`\mathfrak R_m(\mathcal F)`$ be the average of $`\hat{\mathfrak R}_S(\mathcal F)`$ over samples. Then with probability at least $1-\delta$, for all $h$,

```math
L_{\mathcal D}(h)\le L_S(h)+2\mathfrak R_m(\mathcal F)+\sqrt{\frac{\ln(1/\delta)}{2m}}.
```

*Proof.* Write $Pf$ for the population mean of $f$ and $P_Sf$ for its mean on the sample. We study the largest gap, $`G(S)=\sup_f(Pf-P_Sf)`$.

*Step 1: introduce a ghost sample.* Let $S'$ be a second independent sample. Then $Pf$ is the expectation of $`P_{S'}f`$. The largest value of an average is at most the average of the largest values, so

```math
\mathbb E_S[G(S)]\le\mathbb E_{S,S'}\Big[\sup_f\frac1m\sum_{i=1}^m\big(f(z_i')-f(z_i)\big)\Big].
```

*Step 2: introduce signs.* Both $z_i$ and $z_i'$ come from the same distribution, so exchanging them does not change the expectation. Exchanging them changes the sign of the $i$-th difference. So we may multiply each difference by a random sign $\sigma_i$ and the expectation stays the same.

*Step 3: split.* The supremum of a sum is at most the sum of the suprema. This gives one term with $\sigma_if(z_i')$ and one with $-\sigma_if(z_i)$. A sign and its negative have the same distribution, so each term equals $`\mathfrak R_m(\mathcal F)`$. Therefore $`\mathbb E[G(S)]\le2\mathfrak R_m(\mathcal F)`$.

*Step 4: from the average to high probability.* Changing one example changes $P_Sf$ by at most $1/m$, so it changes $G$ by at most $1/m$. **McDiarmid's inequality** says that a function of $m$ independent variables, which moves by at most $c$ when one of them changes, exceeds its mean by $t$ with probability at most $e^{-2t^2/(mc^2)}$. With $c=1/m$ this is $e^{-2mt^2}$. Setting it equal to $\delta$ gives the last term. $\square$

**Finite classes again.** If a set of functions with values in $[-1,1]$ takes only $N$ different value vectors on the sample, then $`\hat{\mathfrak R}_S\le\sqrt{2\ln N/m}`$. This is **Massart's lemma**. With $N=10^6$ and $m=10{,}000$ it gives $0.053$. For half-planes on 1,000 points we can insert the exact count $N=m^2-m+2$ and get $0.166$. So Rademacher complexity includes the earlier results.

**Linear functions with bounded weights.** Let $\mathcal F$ contain the functions $w^\top x$ with $\Vert w\Vert\le B$, and let $\Vert x_i\Vert\le R$ for all examples. Then

```math
\sup_{\Vert w\Vert\le B}\frac1m\sum_i\sigma_iw^\top x_i=\sup_{\Vert w\Vert\le B}\frac1mw^\top\Big(\sum_i\sigma_ix_i\Big)=\frac Bm\Big\Vert\sum_i\sigma_ix_i\Big\Vert,
```

because a dot product is largest when $w$ points in the direction of the other vector and has the greatest allowed length. Next we bound the expected length. The mean of a length is at most the root of its mean square (Jensen's inequality). In the mean square,

```math
\mathbb E\Big\Vert\sum_i\sigma_ix_i\Big\Vert^2=\sum_i\Vert x_i\Vert^2+\sum_{i\ne j}\underbrace{\mathbb E[\sigma_i\sigma_j]}_{=0}x_i^\top x_j\le mR^2.
```

So

```math
\hat{\mathfrak R}_S(\mathcal F)\le\frac{BR}{\sqrt m}.
```

The number of features does not appear. What matters is the size of the weights and of the inputs. This is one reason why weight decay can help even with a huge number of parameters, and why kernel methods can work in infinite dimensions.

### Margin bounds

For a classifier with score $f(x)$ and labels $\pm1$, the product $yf(x)$ is the functional margin of Chapter 8. It is positive when the prediction is correct, and large when it is correct with room to spare. We now show that classifying with room to spare is worth something.

Choose a margin $\gamma>0$ in advance, and define the **ramp loss** of a margin $u$. It is 1 for $u\le0$, it falls in a straight line from 1 to 0 between $0$ and $\gamma$, and it is 0 for $u\ge\gamma$. The ramp loss lies between two quantities we care about:

```math
\mathbf 1[u\le0]\ \le\ \text{ramp}(u)\ \le\ \mathbf 1[u<\gamma].
```

Here $\mathbf 1[\cdot]$ is 1 when the condition holds and 0 otherwise. The slope of the ramp is at most $1/\gamma$. Two facts about Rademacher complexity finish the argument. Applying a function of slope at most $1/\gamma$ multiplies the complexity by at most $1/\gamma$ (the **contraction inequality**, which we use without proof). And multiplying $f(x_i)$ by the label $y_i=\pm1$ changes nothing, because $\sigma_iy_i$ is again a fair random sign. Insert the ramp loss in the bound above. With probability at least $1-\delta$, for all $f$ in the class,

```math
\Pr\big(yf(x)\le0\big)\le\underbrace{\frac1m\sum_i\mathbf 1[y_if(x_i)<\gamma]}_{\text{training points with margin below }\gamma}+\frac2\gamma\mathfrak R_m(\mathcal F)+\sqrt{\frac{\ln(1/\delta)}{2m}}.
```

For linear functions the middle term is at most $2BR/(\gamma\sqrt m)$.

**Example.** Let $B=R=1$, $\gamma=0.5$, $m=10{,}000$ and $\delta=0.05$. If 3% of the training points have a margin below $0.5$, the error on new data is at most $0.03+0.04+0.012=0.082$. This holds with 10 features or with 10 million.

This bound makes the intuition behind support vector machines precise. It also gives one explanation of why the test error of AdaBoost can keep falling after its training error has reached zero (Chapter 9): the margins keep growing. For neural networks there are similar bounds, with $B$ replaced by products of the spectral norms of the layers (Bartlett, Foster and Telgarsky, 2017). Their values are normally far above 1, so they are used to compare models, not as guarantees.

**A summary of the tools.** Each bound has the same form, training error plus a price divided by the sample size, usually under a square root. Only the price changes.

| Tool | What is counted | Price inside the root, roughly |
|---|---|---|
| Finite class | rules | $\ln\lvert\mathcal H\rvert$ |
| Occam, description length | bits needed to describe this rule | $b(h)\ln2$ |
| VC dimension | labelings of the sample | $d\ln(m/d)$ |
| Covering number | distinguishable parameter vectors | $d\ln(1/\epsilon)$ |
| Rademacher, norms | ability to fit random signs | $B^2R^2/\gamma^2$ |

## The deep-learning generalization puzzle

### Networks can fit random labels

Zhang et al. (2017) took standard image networks and replaced the labels of CIFAR-10 by random ones. The networks still reached zero training error. Yet the same networks, trained on the true labels, make good predictions on new images.

What does this rule out? On random labels the training error is 0 and the test error is that of guessing, so the generalization gap is as large as it can be. Now take any bound that depends only on the class of functions the network can represent. It has to hold for the random labels too, because the class is the same. So it must allow a large gap, and it cannot explain the small gap on the true labels. The explanation must use something else: the data, the training algorithm, or both.

Nagarajan and Kolter (2019) went a step further. They built examples in which even a bound that holds uniformly only over the rules that the algorithm really returns says nothing useful.

The rest of this part looks at explanations that depend on the algorithm or on the data. Each covers a part of the picture. None of them is a complete explanation of deep learning.

### Algorithmic stability

If one training example is exchanged and the result hardly changes, then no single example had much influence. In that case the algorithm cannot have memorized its examples, and we expect a small gap. This idea can be made exact.

Let $A(S)$ be the rule returned by algorithm $A$ on the sample $S$. Let $z'$ be a fresh example, and let $S^{(i)}$ be $S$ with $z_i$ replaced by $z'$. By definition, the expected population risk is the expected loss of $A(S)$ on the fresh example $z'$.

Now rename. The examples $z_i$ and $z'$ are independent draws from the same distribution, so we may exchange their roles without changing an expectation. After the exchange, the training set is $S^{(i)}$ and the example that was not used is $z_i$. Hence

```math
\mathbb E\big[\ell(A(S),z')\big]=\mathbb E\big[\ell(A(S^{(i)}),z_i)\big].
```

Subtract the expected training risk and average over $i$:

```math
\mathbb E\big[L_{\mathcal D}(A(S))-L_S(A(S))\big]=\frac1m\sum_{i=1}^m\mathbb E\big[\ell(A(S^{(i)}),z_i)-\ell(A(S),z_i)\big].
```

In words, the expected gap *equals* the average increase of the loss on an example when that example is taken out of the training set and another is put in. An algorithm is **uniformly stable** with constant $\beta_m$ if exchanging one example changes the loss at any point by at most $\beta_m$. Then the expected gap is at most $\beta_m$.

**Regularization gives stability.** Let the loss be convex in $w$ and $\rho$-Lipschitz, and let the algorithm minimize $F_S(w)=L_S(w)+\lambda\Vert w\Vert^2$. Call the minimizer $u$ for the sample $S$ and $v$ for the sample $S^{(i)}$.

*Step 1.* The penalty makes $F_S$ curve upwards at least like $\lambda\Vert w\Vert^2$. So, moving away from the minimizer $u$ costs at least $F_S(v)-F_S(u)\ge\lambda\Vert v-u\Vert^2$.

*Step 2.* The functions $`F_S`$ and $`F_{S^{(i)}}`$ differ in one example out of $m$. Write $F_S$ as $`F_{S^{(i)}}`$ plus that difference:

```math
F_S(v)-F_S(u)=\underbrace{F_{S^{(i)}}(v)-F_{S^{(i)}}(u)}_{\le0}+\frac{\ell(v,z_i)-\ell(u,z_i)}m+\frac{\ell(u,z')-\ell(v,z')}m\le\frac{2\rho}m\Vert v-u\Vert.
```

The first difference is not positive because $v$ minimizes $`F_{S^{(i)}}`$. Each of the others is at most $\rho\Vert v-u\Vert/m$ because the loss is $\rho$-Lipschitz.

*Step 3.* Combine the two: $\lambda\Vert v-u\Vert^2\le\frac{2\rho}m\Vert v-u\Vert$, so $\Vert v-u\Vert\le2\rho/(\lambda m)$. The loss changes by at most $\rho$ times this:

```math
\beta_m\le\frac{2\rho^2}{\lambda m}.
```

This is a result of [Bousquet and Elisseeff (2002)](https://www.jmlr.org/papers/v2/bousquet02a.html). With $\rho=1$, $\lambda=0.01$ and $m=10{,}000$, the expected gap is at most $0.02$. More regularization gives a smaller gap, but it may raise the training error. That is the usual trade-off.

### Stability of stochastic gradient descent

Without a penalty, the training procedure itself can be stable. [Hardt, Recht and Singer (2016)](https://arxiv.org/abs/1509.01240) showed this for SGD.

**Theorem (convex case).** Suppose that each loss is convex and $\rho$-Lipschitz, and that its gradient changes by at most $M\Vert w-w'\Vert$ between $w$ and $w'$ (the loss is **$`M`$-smooth**). Run SGD for $T$ steps with one random example per step and step sizes $\eta_t\le2/M$. Then

```math
\beta_m\le\frac{2\rho^2}m\sum_{t=1}^T\eta_t.
```

*Proof.* Run SGD on $S$ and on $S^{(i)}$ from the same start and with the same random order of indices. Let $\delta_t$ be the distance between the two weight vectors after $t$ steps, so $\delta_0=0$.

*Case 1: the step uses an example that both sets share.* Both runs take a gradient step on the same loss. We claim that the distance does not grow. Let $a$ be the difference of the two weight vectors and $g$ the difference of the two gradients. For a convex $M$-smooth function it is known that $g^\top a\ge\Vert g\Vert^2/M$. Then

```math
\Vert a-\eta g\Vert^2=\Vert a\Vert^2-2\eta\thinspace g^\top a+\eta^2\Vert g\Vert^2\le\Vert a\Vert^2-\eta\Big(\frac2M-\eta\Big)\Vert g\Vert^2\le\Vert a\Vert^2.
```

*Case 2: the step uses the replaced example.* This happens with probability $1/m$. The two gradients can be different, but each has length at most $\rho$. So the distance grows by at most $2\eta_t\rho$.

Together, $\mathbb E[\delta_t]\le\mathbb E[\delta_{t-1}]+\frac1m2\eta_t\rho$. Adding over all steps gives $\mathbb E[\delta_T]\le\frac{2\rho}m\sum_t\eta_t$. The loss changes by at most $\rho$ times the distance. $\square$

(The random order makes this a statement about the expected loss, which is what we need for the expected gap.)

The bound contains the total length of the steps and not the number of parameters. Fewer or smaller steps mean a smaller guaranteed gap. The authors summarized it as "train faster, generalize better". It says nothing about how low the training loss becomes.

The program below trains logistic regression on 500 examples of length 1. It then replaces one example and repeats the training with the same random order. Here $\rho=1$ and $M=\frac14$.

```python
# Uniform stability of SGD (Hardt, Recht and Singer): parameter divergence after replacing one example.
def lt_sgd_stability(seed=1202, m=500, d=10, epochs=5, reps=50):
    g = np.random.default_rng(seed)
    X = g.standard_normal((m, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)    # ||x|| = 1, so rho = 1, L = 1/4
    y = np.sign(X @ g.standard_normal(d) + 0.3 * g.standard_normal(m))
    for eta in (0.1, 0.5, 1.0):
        T = epochs * m; dist = []
        for r in range(reps):
            i = int(g.integers(m)); Xp = X.copy(); yp = y.copy()
            z = g.standard_normal(d); Xp[i] = z / np.linalg.norm(z); yp[i] = -y[i]
            order = g.integers(0, m, T)                                   # same sample path for both data sets
            w = np.zeros(d); wp = np.zeros(d)
            for t in order:
                w -= eta * (-y[t] * X[t] / (1 + math.exp(y[t] * (X[t] @ w))))
                wp -= eta * (-yp[t] * Xp[t] / (1 + math.exp(yp[t] * (Xp[t] @ wp))))
            dist.append(np.linalg.norm(w - wp))
        print(f'eta={eta}: mean ||w - w\'|| after {epochs} epochs {np.mean(dist):.4f}; bound 2 rho eta T / m = {2*eta*T/m:.1f}')
with threadpool_limits(1):
    lt_sgd_stability()
```

| Step size | Measured distance $\Vert w-w'\Vert$ | Bound $2\rho\eta T/m$ |
|---:|---:|---:|
| 0.1 | 0.096 | 1.0 |
| 0.5 | 0.343 | 5.0 |
| 1.0 | 0.446 | 10.0 |

The bound holds and is loose by a factor of 10 to 22. It assumes that every visit to the replaced example pushes the two runs apart with the largest possible gradient, always in opposite directions.

**What it does not explain.** Neural-network losses are not convex, and in Case 1 a step can then increase the distance. The bounds for the nonconvex case grow with the number of steps and need decaying step sizes. For the long training runs used in practice they exceed 1. So stability is a good explanation of why *early stopping* helps. It does not explain why networks trained to zero error still generalize.

### PAC-Bayes

The union bound charges for the number of rules. The Occam bound charges for the improbability of the one rule we chose. **PAC-Bayes** generalizes the second idea to rules with continuous parameters, by using a whole distribution of rules in place of one.

Fix a **prior** distribution $P$ over rules before seeing the data. After seeing the data, choose any **posterior** distribution $Q$. To predict, draw a rule $h$ from $Q$. The names come from Bayesian statistics, but $Q$ does not have to be the Bayesian posterior. Any choice is allowed.

**Theorem** (McAllester, 1999, in a common form). For losses in $[0,1]$ and $m>1$, with probability at least $1-\delta$, for all $Q$ at once,

```math
\mathbb E_{h\sim Q}[L_{\mathcal D}(h)]\le\mathbb E_{h\sim Q}[L_S(h)]+\sqrt{\frac{D_{\mathrm{KL}}(Q\Vert P)+\ln(m/\delta)}{2(m-1)}}.
```

The price is the Kullback–Leibler divergence of Chapter 3. It is 0 when the data did not make us move away from the prior, and large when $Q$ is concentrated on rules that the prior considered improbable. If $Q$ puts all its mass on one rule $h$, then $`D_{\mathrm{KL}}(Q\Vert P)=\ln(1/P(h))`$, and we are back at the Occam bound.

**The tool.** For any function $g$ of the rule,

```math
\mathbb E_Q[g]\le D_{\mathrm{KL}}(Q\Vert P)+\ln\mathbb E_P[e^g].
```

This is the **Donsker–Varadhan inequality**. To prove it, let $Q'$ be the distribution $P$ reweighted by $e^g$ and normalized. Then $`D_{\mathrm{KL}}(Q\Vert Q')`$ equals $`D_{\mathrm{KL}}(Q\Vert P)-\mathbb E_Q[g]+\ln\mathbb E_P[e^g]`$. A KL divergence is never negative, and the inequality follows.

**Proof of a PAC-Bayes bound.** Let $\Delta(h)=L_{\mathcal D}(h)-L_S(h)$ be the gap of rule $h$, and fix a number $\lambda>0$ in advance. Use the inequality with $g=\lambda\Delta$:

```math
\lambda\thinspace\mathbb E_Q[\Delta]\le D_{\mathrm{KL}}(Q\Vert P)+\ln\mathbb E_P[e^{\lambda\Delta}].
```

The last term does not contain $Q$. It depends only on the prior and on the sample, so we need to bound it only once. For a fixed rule, Hoeffding's lemma (the inequality behind Hoeffding's bound) gives $\mathbb E_S[e^{\lambda\Delta(h)}]\le e^{\lambda^2/(8m)}$. Average this over $h\sim P$. We may exchange the two averages because $P$ does not depend on $S$. Markov's inequality then says that, with probability at least $1-\delta$, the quantity $\mathbb E_P[e^{\lambda\Delta}]$ is at most $1/\delta$ times its mean. Insert this and divide by $\lambda$:

```math
\mathbb E_Q[L_{\mathcal D}]\le\mathbb E_Q[L_S]+\frac{D_{\mathrm{KL}}(Q\Vert P)+\ln(1/\delta)}\lambda+\frac\lambda{8m}.
```

The best $\lambda$ would be $\sqrt{8m(D_{\mathrm{KL}}+\ln(1/\delta))}$, which turns the last two terms into a square root like that of the theorem. Since $\lambda$ must be fixed before we know $Q$, one uses a grid of values and pays for it with a union bound. This is the origin of extra terms such as $\ln m$. $\square$

**Flat minima.** Let $P$ be Gaussian with mean 0 and variance 1 in each of $d$ coordinates, and let $Q$ be Gaussian around the trained weights $w$ with variance $s^2$. Then (Chapter 3)

```math
D_{\mathrm{KL}}(Q\Vert P)=\tfrac12\Big(ds^2+\Vert w\Vert^2-d+d\ln\frac1{s^2}\Big).
```

With $d=20$, $\Vert w\Vert^2=3$ and $s=0.2$ this is $\frac12(0.8+3-20+64.4)=24.1$. For $m=2000$ and $\delta=0.05$ the price is $\sqrt{(24.1+10.6)/3998}\approx0.093$. A larger $s$ makes the KL term smaller, but the noise in the weights may raise the training error. If the minimum is **flat**, so that the loss hardly changes when the weights are perturbed, we can use a large $s$ and pay little. This is the precise form of the intuition that flat minima generalize.

```python
# A PAC-Bayes bound for a Gaussian posterior around a logistic-regression fit.
def lt_pac_bayes(seed=1203, m=2000, d=20, delta=0.05):
    g = np.random.default_rng(seed)
    wstar = g.standard_normal(d)
    def data(k):
        X = g.standard_normal((k, d)); return X, np.sign(X @ wstar + 2.0 * g.standard_normal(k))
    X, y = data(m); Xt, yt = data(100000)
    w = np.zeros(d)
    for it in range(500):                                                # full-batch GD on logistic loss + small ridge
        w -= 0.5 * ((-(y / (1 + np.exp(y * (X @ w))))[:, None] * X).mean(0) + 1e-3 * w)
    sp = 1.0                                                             # prior N(0, sp^2 I), chosen before the data
    best = None
    for s in (0.05, 0.1, 0.2, 0.4):                                      # posterior N(w, s^2 I); a union bound over the 4 choices
        W = w + s * g.standard_normal((400, d))
        emp = np.mean(np.sign(X @ W.T) != y[:, None]); tst = np.mean(np.sign(Xt @ W[:50].T) != yt[:, None])
        kl = 0.5 * (d * s * s / sp**2 + w @ w / sp**2 - d + d * math.log(sp**2 / s**2))
        bound = emp + math.sqrt((kl + math.log(4 * m / delta)) / (2 * (m - 1)))
        print(f'posterior sd {s}: KL {kl:7.2f}; train error of Q {emp:.4f}; test error of Q {tst:.4f}; PAC-Bayes bound {bound:.4f}')
    print(f'  deterministic fit: test error {np.mean(np.sign(Xt @ w) != yt):.4f}')
with threadpool_limits(1):
    lt_pac_bayes()
```

The program trains a logistic regression with 20 weights on 2,000 noisy examples and evaluates the bound for four widths.

| Width $s$ | KL | Training error of $Q$ | Test error of $Q$ | Bound |
|---:|---:|---:|---:|---:|
| 0.05 | 57.2 | 0.129 | 0.138 | 0.261 |
| 0.1 | 43.4 | 0.133 | 0.141 | 0.251 |
| 0.2 | 29.8 | 0.146 | 0.153 | 0.248 |
| 0.4 | 17.1 | 0.186 | 0.190 | 0.271 |

The best bound, $0.248$, is less than $0.1$ above the true error of the randomized classifier. A bound that is below the error of guessing, here $0.5$, is called **nonvacuous**. Note what is bounded: the average error of rules drawn from $Q$, not the error of the trained weights $w$ themselves.

Dziugaite and Roy (2017) obtained nonvacuous values for neural networks on a binary version of MNIST. They optimized the bound itself over $Q$ and centered the prior at the random initialization. Later work used part of the data to choose the prior (Pérez-Ortiz et al., 2021) or compressed the network (Lotfi et al., 2022).

**Why the prior must be fixed in advance.** Suppose that there are 1,000 equally likely inputs, all with label 0. From 100 training draws we build a rule that predicts 0 on the inputs it has seen and 1 on all others. Its training error is 0. It has seen at most 100 inputs, so its population error is at least $0.9$. Now cheat: choose both $Q$ and $P$ concentrated on this rule. Then the KL divergence is 0, and with $\delta=0.05$ the formula would promise an error of at most $\sqrt{\ln(100/0.05)/198}\approx0.196$. The formula is not wrong. We violated its condition, since the prior depended on the sample. A prior may use other data, but never the sample on which the bound is evaluated.

### Mutual information

The same argument gives a third view: an algorithm generalizes if its output contains little information about its particular training set.

Let $W$ be the weights returned by a possibly random algorithm. The **mutual information** $I(S;W)$ (Chapter 3) measures how much we learn about the sample $S$ by seeing $W$. It is the KL divergence between the joint distribution of $(S,W)$ and the distribution in which $W$ is paired with an independent sample.

Use the Donsker–Varadhan inequality with $Q$ equal to the joint distribution, $P$ equal to the independent one, and $g=\lambda\Delta$. When $W$ and $S$ are independent, $W$ is like a rule fixed in advance, so Hoeffding's lemma bounds the last term by $\lambda^2/(8m)$. Therefore

```math
\mathbb E\big[L_{\mathcal D}(W)-L_S(W)\big]\le\frac{I(S;W)}\lambda+\frac\lambda{8m}.
```

This bound has no probability $\delta$ in it, and $\lambda$ is free. The minimum over $\lambda$ is at $\lambda=\sqrt{8m\thinspace I(S;W)}$, where the two terms are equal:

```math
\mathbb E\big[L_{\mathcal D}(W)-L_S(W)\big]\le\sqrt{\frac{I(S;W)}{2m}}.
```

This is the bound of [Xu and Raginsky (2017)](https://arxiv.org/abs/1705.07809) for losses in $[0,1]$. Using $-\lambda$ instead of $\lambda$ gives the same bound for the negative of the gap.

**Example.** Return to the eight random classifiers tested on four examples. The output is one of 8 names, so $I(S;W)\le\ln8\approx2.08$. The bound on the expected gap is $\sqrt{2.08/8}\approx0.51$. The exact expected accuracy of the best of the eight is $0.838$, so the true gap is $0.338$. With 200 random classifiers and 1,000 examples, the bound is $0.051$ and the exact value $0.043$. For this kind of selection the bound is quite accurate.

**Where it fails.** A deterministic algorithm with real-valued weights can encode the whole sample in the digits of $W$. Then $I(S;W)$ is typically infinite and the bound says nothing. Adding noise to the updates makes the information finite. The view is most useful for algorithms with noise, for repeated use of a test set, and for the connection with privacy: an algorithm that reveals little about each person's data also cannot overfit to it much.

### Compression

If a trained network can be described with $k$ bits, the Occam bound applies with $\ln(1/p(h))=k\ln2$. **Example.** Suppose that 60,000 examples are used and the network is compressed to 1,000 bytes, which is 8,000 bits. The price is $\sqrt{(8000\ln2+3)/120{,}000}\approx0.215$. For 1,000 bytes the bound is informative. For a few megabytes it is far above 1.

Real networks compress well by pruning, quantization and low-rank factorization (Chapter 45). Pruning experiments also show that a sparse subnetwork, trained alone from its original initialization, can sometimes match the full network. This is the **lottery ticket hypothesis** (Frankle and Carbin, 2019). Such results suggest that the solution is simpler than the number of parameters says. Two conditions must be respected. The bound holds for the compressed network, not for the original one. And the coding scheme must be fixed before seeing the data.

**Compressing the sample.** There is a related idea for the support vector machine. Its solution depends only on the support vectors. If $k$ of $m$ examples are enough to rebuild a rule that classifies the other $m-k$ correctly, those others act as a test set. There are $\binom mk$ ways to choose the $k$ examples, so the error is at most

```math
\frac{\ln\binom mk+\ln(1/\delta)}{m-k}
```

with probability at least $1-\delta$, for a $k$ fixed in advance. With $m=1000$ and $k=10$ this is $0.057$. Few support vectors mean good generalization, whatever the dimension of the kernel's feature space.

### Implicit bias of the optimizer

A large model has many settings of the weights with zero training loss. The loss function does not prefer any of them. The optimizer does.

**Least squares.** Suppose there are fewer examples than features, so $Xw=y$ has infinitely many solutions. Gradient descent starts at $w_0=0$ and repeats

```math
w_{t+1}=w_t-\eta X^\top(Xw_t-y).
```

Every update is $X^\top$ times some vector, that is, a combination of the rows of $X$. So every $w_t$ lies in the row space of $X$. For $\eta$ below two divided by the largest eigenvalue of $XX^\top$, the iterates converge to a solution. Any other solution differs from this one by a vector $v$ with $Xv=0$, which is perpendicular to every row. By Pythagoras, adding $v$ makes the solution longer. So gradient descent has found the solution with the *smallest norm*, which is $X^+y$ with the pseudoinverse of Chapter 1.

**Example.** One equation, $w_1+2w_2=5$. From $w_0=(0,0)$ all updates go in the direction $(1,2)$. The limit is $(1,2)$, with squared length 5. If we start at $(2,-1)$ instead, which is perpendicular to $(1,2)$, the limit is $(3,1)$, with squared length 10. Both fit the data perfectly. The algorithm and its start decided which one we get.

**Classification.** For logistic regression on separable data the loss can always be reduced by making $w$ longer. So $\Vert w\Vert$ grows without limit, like $\ln t$. But the *direction* $w/\Vert w\Vert$ converges, and its limit is the direction of the maximum-margin separator, the hard-margin SVM of Chapter 8 (Soudry et al., 2018). The reason is that $\ln(1+e^{-u})\approx e^{-u}$ for large margins $u$. When $w$ is long, the points with the smallest margin dominate the sum, and the gradient comes almost only from them. The convergence is very slow, of order $1/\ln t$.

This also explains a common observation. After all training points are classified correctly, the training cross-entropy keeps falling, because longer weights increase the margins. The predicted probabilities can become overconfident at the same time, so the validation cross-entropy may rise while the accuracy still improves.

**Other models.** Deep linear networks and matrix factorization trained from a small initialization tend towards solutions of low rank. Networks with homogeneous activations such as ReLU converge in direction to a stationary point of a margin problem (Lyu and Li, 2020). A different parameterization, initialization scale or optimizer gives a different bias. So "SGD finds simple solutions" is not a general theorem. For each case we must say which quantity is small.

### Spectral bias and early stopping

Gradient descent does not learn all parts of a function at the same speed. In a linear or kernel model, the error splits into independent components, one for each eigenvector of the kernel matrix. We derive this below for wide networks. After training time $t$, a component with eigenvalue $\lambda$ has been learned up to the fraction

```math
1-e^{-\lambda t}.
```

Components with large $\lambda$ are learned first. For common kernels and networks these are the smooth, low-frequency parts of the target. This is called **spectral bias**, and Rahaman et al. (2019) observed it in ReLU networks. It is the reason why networks that map coordinates to colors need Fourier features to show fine detail (Chapter 51).

**Why early stopping helps.** Label noise is spread over all components about equally, while the signal is mostly in the components with large eigenvalues. Early in training we fit those components, which contain most of the signal and only a part of the noise. Later we fit the others, which contain mostly noise.

Let us calculate. Take three components with eigenvalues $1$, $0.1$ and $0.01$, true coefficients $1$, $0.3$ and $0.01$, and noise variance $0.01$ in each. If a fraction $g$ of a component has been learned, its expected squared error is $(1-g)^2c^2+0.01g^2$ for the true coefficient $c$: a part of the signal is missing, and a part of the noise has been fitted.

| Time $t$ | Learned fractions | Missing signal | Fitted noise | Total |
|---:|---|---:|---:|---:|
| 1 | 0.63, 0.10, 0.01 | 0.209 | 0.004 | 0.213 |
| 10 | 1.00, 0.63, 0.10 | 0.012 | 0.014 | 0.026 |
| 20 | 1.00, 0.86, 0.18 | 0.002 | 0.018 | **0.020** |
| 100 | 1.00, 1.00, 0.63 | 0.000 | 0.024 | 0.024 |
| 1000 | 1.00, 1.00, 1.00 | 0.000 | 0.030 | 0.030 |

Stopping around $t=20$ is best. Ridge regression with penalty $1/t$ learns the fraction $\lambda/(\lambda+1/t)$ of each component. At $t=10$ this is $0.91$, $0.50$ and $0.09$, which is similar to $1.00$, $0.63$ and $0.10$. So early stopping acts approximately like ridge regularization with a strength of $1/t$ (Chapter 7).

The same preference has a harmful side. If a simple but spurious feature predicts the training labels, such as the background of an image, the network may learn it first and stop looking for more (Chapter 26).

### Regularization, explicit and implicit

**Regularization** is any change to the training procedure that is meant to improve performance on new data, even if the training loss becomes worse.

| Method | What it does | Watch out for |
|---|---|---|
| Weight decay | prefers small weights, which bounds norms and margins | for weights followed by normalization it mainly changes the effective learning rate (Chapter 5) |
| Early stopping | leaves slowly learned components unfitted | needs a validation set, which is then used for selection |
| Dropout | trains many thinned networks that share weights; for linear regression it equals a ridge penalty scaled by the feature variances | must be switched off at evaluation |
| Data augmentation | adds transformed copies for which we know the label | a transformation that changes the label adds noise, such as flipping a 6 into a 9 |
| Mixup | trains on averages of pairs of inputs and of their labels | the average of two inputs may be unrealistic |
| Label smoothing | replaces the target 1 by, for example, $0.9$ plus a small share for each class | can hurt a teacher used for distillation (Exercise 12.5) |
| Sharpness-aware minimization | lowers the loss at the worst nearby weights | costs about two gradient computations per step (Chapter 5) |
| Small batches, large steps | add noise to the updates, which can move training away from sharp regions | the effect depends on the schedule and is debated |

In the random-label experiments of Zhang et al., explicit regularization helped a few points of accuracy, but networks also generalized without it. So these methods improve generalization without being its only cause.

## Interpolation, double descent, and benign overfitting

### What double descent is

A model **interpolates** if it fits every training example exactly. The classical U-shaped curve suggests that this is a bad idea: a model that can also fit the noise should predict badly.

Belkin et al. (2019) measured what happens if we keep enlarging the model. The test error first falls and then rises, as expected. It reaches a peak near the **interpolation threshold**, the size at which the model is just able to fit all training examples. Beyond the threshold, the error falls again. This second fall is **double descent**.

The intuition is as follows. At the threshold there is essentially one way to fit all examples, including their noise, and that way can require wild weights. With many more parameters there are many ways to fit the same data. The training algorithm can then choose a mild one, for example the one with the smallest norm.

### The exact calculation for least squares

Linear regression shows the whole effect, and we can calculate it.

**Setup.** There are $n$ examples with $p$ features, and all entries of $X$ are independent standard normal variables. The labels are $y=X\beta+\varepsilon$, with independent noise of variance $\sigma^2$. The estimator is $\hat\beta=X^+y$. For $p< n$ this is ordinary least squares. For $p>n$ it is the interpolating solution of smallest norm, the one gradient descent finds from zero. For a new input $x$ with the same distribution, the error above the noise level is

```math
\mathbb E\big[(x^\top\hat\beta-x^\top\beta)^2\big]=\mathbb E\Vert\hat\beta-\beta\Vert^2,
```

because the features of $x$ are independent with variance 1, so the squares add and the cross terms vanish.

**Fewer features than examples.** Insert $y$ into $\hat\beta=(X^\top X)^{-1}X^\top y$. The part $X\beta$ gives back $\beta$ exactly, so $\hat\beta-\beta=(X^\top X)^{-1}X^\top\varepsilon$. There is no bias, only noise. For independent noise of variance $\sigma^2$ and any fixed matrix $A$, $\mathbb E\Vert A\varepsilon\Vert^2=\sigma^2\thinspace\mathrm{tr}(AA^\top)$. Here $AA^\top=(X^\top X)^{-1}X^\top X(X^\top X)^{-1}=(X^\top X)^{-1}$. So

```math
\mathbb E\Vert\hat\beta-\beta\Vert^2=\sigma^2\thinspace\mathbb E\big[\mathrm{tr}\big((X^\top X)^{-1}\big)\big].
```

**The trace of the inverse.** We need the expected value of one diagonal entry of $(X^\top X)^{-1}$. By symmetry all $p$ of them have the same expectation.

*Step 1: a formula for the entry.* Let $u$ be the first column of $X$. Let $a$ be the first column of $(X^\top X)^{-1}$, so $X^\top Xa=e_1$. This says that the vector $Xa$ is perpendicular to all columns except the first, and that $u^\top Xa=1$. Since $Xa=a_1u+(\text{a combination of the other columns})$, and it is perpendicular to those other columns, it must be $a_1$ times the part of $u$ that is perpendicular to them. Call this part $`u_\perp`$. Then $`1=u^\top Xa=a_1u^\top u_\perp=a_1\Vert u_\perp\Vert^2`$, so

```math
a_1=\frac1{\Vert u_\perp\Vert^2}.
```

*Step 2: its distribution.* The other $p-1$ columns span $p-1$ dimensions of $\mathbb R^n$, which leaves $\nu=n-p+1$ dimensions. A standard normal vector looks the same in every direction, so $`\Vert u_\perp\Vert^2`$ is the sum of $\nu$ squared independent standard normal variables. This is a **chi-square** variable with $\nu$ degrees of freedom.

*Step 3: the mean of its reciprocal.* The chi-square density is proportional to $q^{\nu/2-1}e^{-q/2}$. Use $\int_0^\infty q^{k-1}e^{-q/2}\thinspace dq=2^k\Gamma(k)$, where the Gamma function satisfies $\Gamma(k+1)=k\Gamma(k)$. Dividing by $q$ lowers the power by one, so with $k=\nu/2$

```math
\mathbb E\Big[\frac1q\Big]=\frac{2^{k-1}\Gamma(k-1)}{2^k\Gamma(k)}=\frac1{2(k-1)}=\frac1{\nu-2}\qquad\text{for }\nu>2.
```

For $\nu\le2$ the expectation is infinite. With $\nu=n-p+1$ each diagonal entry has mean $1/(n-p-1)$. There are $p$ of them, so the error is $\sigma^2p/(n-p-1)$.

**More features than examples.** Now $\hat\beta=X^\top(XX^\top)^{-1}y$. Insert $y=X\beta+\varepsilon$. The matrix $\Pi=X^\top(XX^\top)^{-1}X$ projects onto the row space of $X$. So

```math
\hat\beta-\beta=-\underbrace{(I-\Pi)\beta}_{\text{the part of }\beta\text{ that the data cannot see}}+\underbrace{X^\top(XX^\top)^{-1}\varepsilon}_{\text{fitted noise}}.
```

The cross term has mean zero because $\varepsilon$ does. For the first part, the row space is a random $n$-dimensional subspace of $\mathbb R^p$ that has no preferred direction. On average it contains the fraction $n/p$ of the squared length of $\beta$, and the fraction $1-n/p$ is missing. The second part is the calculation above with $X^\top$ in place of $X$, that is, with $n$ and $p$ exchanged. Together:

```math
\mathbb E\Vert\hat\beta-\beta\Vert^2=
\begin{cases}
\sigma^2\dfrac p{n-p-1},&p\le n-2,\\[2mm]
\Vert\beta\Vert^2\Big(1-\dfrac np\Big)+\sigma^2\dfrac n{p-n-1},&p\ge n+2.
\end{cases}
```

**Numbers.** Take $n=100$, $\sigma=0.5$ and $\Vert\beta\Vert=1$. The simulation is in the laboratory at the end of the chapter, with 200 repetitions.

| Features $p$ | 20 | 50 | 80 | 95 | 105 | 120 | 200 | 400 | 1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Formula | 0.063 | 0.255 | 1.053 | 5.938 | 6.298 | 1.482 | 0.753 | 0.834 | 0.928 |
| Simulation | 0.062 | 0.253 | 1.067 | 5.926 | 6.843 | 1.535 | 0.760 | 0.834 | 0.928 |

Near $p=n$ the smallest singular value of $X$ is close to zero. To fit the noise in that direction, the solution divides by this tiny number, and the weights become huge. Without noise, $\sigma=0$, there is no peak.

**The best size beyond the threshold.** For large $n$ and $p$, write $\gamma=p/n$ and $r=\Vert\beta\Vert$. For $\gamma>1$ the error is $r^2(1-1/\gamma)+\sigma^2/(\gamma-1)$. Set the derivative to zero: $r^2/\gamma^2=\sigma^2/(\gamma-1)^2$. Taking roots, $r(\gamma-1)=\sigma\gamma$, so for $r>\sigma$

```math
\gamma^\star=\frac1{1-\sigma/r},\qquad\text{with error }2r\sigma-\sigma^2.
```

In the example, $\gamma^\star=2$ and the error is $0.75$. Beyond this size the error rises again towards $r^2=1$, the error of predicting zero, because the data determine a smaller and smaller part of $\beta$.

### What the calculation does and does not show

Here the smallest models were best: $0.063$ at $p=20$. In this example every value of $p$ is a *different problem*, with all of the signal in the available features. The formula explains the peak and the effect of the smallest-norm solution. It does not say that larger is always better. In practice, a larger model also gets access to more signal, and this lowers the approximation error.

**More data can hurt.** Fix $p=100$ and let the number of examples grow. The same formulas give:

| Examples $n$ | 25 | 50 | 80 | 90 | 110 | 120 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Smallest-norm least squares | 0.834 | 0.755 | 1.253 | 2.600 | 2.778 | 1.316 | 0.253 |

With 90 examples the error is more than three times as large as with 50. The additional examples have moved the problem towards the threshold. This is **sample-wise double descent**. The remedy is not to discard data. It is to regularize. With the best ridge penalty, which for this problem is $p\sigma^2/r^2=25$, a simulation gives $0.65$, $0.43$, $0.36$ and $0.18$ at 50, 90, 110 and 200 examples. The peak is gone, and more data always helps (Nakkiran et al., 2021).

**Training time.** For a fixed model and fixed data, the test error can also fall, rise and fall again during training. This is **epoch-wise double descent**. Suppose that the validation error is 18% after 10 epochs, 22% at epoch 25, when the training error first reaches zero, and 17% after 70 epochs. This is evidence about longer training. It is not evidence that a wider network would be better. To study width, train separate models of different widths, each with its own tuning.

Double descent is easiest to see with label noise and without regularization. It does not mean that we should give up weight decay or early stopping. With a good amount of regularization the curve is often monotone.

### Benign overfitting

Can a model fit noisy labels exactly and still predict well? In high dimensions it can. Suppose that a few directions of the input have large variance and carry the signal, while a very large number of directions have tiny variance. The smallest-norm solution can hide the noise in these many small directions. Each of them receives a little. Since new inputs have almost no component along them, the predictions hardly change. Bartlett et al. (2020) called this **benign overfitting** and gave the exact conditions on the eigenvalues of the covariance for it to happen.

If the eigenvalues do not have this structure, fitting the noise is harmful. There are also cases in between, called **tempered**, in which the error is worse by a constant factor but does not explode. A one-nearest-neighbour classifier is an example: it fits all training labels, and with much data its error is at most about twice the best possible (Chapter 8).

So memorizing and generalizing are not opposites. A network can store the labels of a few odd examples and still learn the general pattern. Deep networks usually fit the clean examples first and the mislabeled ones later. This is one more reason why early stopping helps with noisy labels.

## Wide networks: lazy training and feature learning

### The neural tangent kernel

How does a very wide network behave during training? If the weights $\theta$ stay close to their initial value $\theta_0$, we may replace the network by its first-order approximation (Chapter 2):

```math
f(x;\theta)\approx f(x;\theta_0)+\nabla_\theta f(x;\theta_0)^\top(\theta-\theta_0).
```

This is a *linear* model in $\theta$. Its features are the gradients $\nabla_\theta f(x;\theta_0)$, which are fixed. A linear model with fixed features is a kernel method (Chapter 8), with the kernel

```math
K(x,x')=\nabla_\theta f(x;\theta_0)^\top\nabla_\theta f(x';\theta_0).
```

This is the **neural tangent kernel** (NTK). It says how strongly a gradient step on the example $x'$ changes the output at $x$.

**Example.** The network $f(x)=vwx$ has two weights. Its gradient is $(wx,vx)$, in the order $(v,w)$. At $v=1$, $w=2$ this is $(2x,x)$, so $K(x,x')=4xx'+xx'=5xx'$.

**Training dynamics.** Collect the outputs on the $n$ training inputs in the vector $f_t$. Take the squared loss $\frac12\Vert f_t-y\Vert^2$ and very small steps, so that training follows the differential equation $\dot\theta=-J^\top(f_t-y)$, where the rows of $J$ are the gradients of the outputs. The outputs change by $\dot f_t=J\dot\theta=-JJ^\top(f_t-y)$, and $JJ^\top$ is the kernel matrix $K$. So the residual $r_t=f_t-y$ obeys

```math
\dot r_t=-Kr_t.
```

Along an eigenvector of $K$ with eigenvalue $\lambda$ this is the equation $\dot c=-\lambda c$, whose solution is $c(t)=c(0)e^{-\lambda t}$. That is the fraction $1-e^{-\lambda t}$ that we used for spectral bias. If all eigenvalues are positive, the training loss goes to zero.

Jacot, Gabriel and Hongler (2018) proved that, with a suitable scaling of the weights, this description becomes exact when the width goes to infinity. The kernel is then the same for every random initialization, and it does not change during training.

### Lazy versus feature-learning regimes

In this limit each weight moves by a tiny relative amount, and the hidden representations stay what they were at initialization. The network fits the data without learning new features. This is called **lazy training**. Chizat, Oyallon and Bach (2019) showed that width is not the cause: a network of any width becomes lazy if its output is multiplied by a large constant, because tiny changes of the weights are then enough to fit the data.

Practical networks usually do change their representations. This is **feature learning**. It lets a network discover that only a few directions of a high-dimensional input matter, and it is what makes pretraining useful for other tasks. A fixed kernel cannot do this. Other scalings of the initialization and the learning rate, such as the mean-field scaling and $\mu\mathrm P$ (Chapter 5), keep feature learning alive at any width.

So the NTK explains why very wide networks can be trained to zero loss, and why they learn some components faster than others. It does not explain the advantage of deep networks over kernels, because in this limit they *are* kernels.

### What generalizes in pretrained models

Fine-tuning changes the question. The model starts from features learned on a huge amount of data, and the new task uses few examples. A linear probe trains only a linear classifier on frozen features. A low-rank adapter allows changes only in a small subspace. Full fine-tuning with a small learning rate stays close to the pretrained weights. In all three cases the pretrained model works like a prior: only a small change must be learned from the new data. In PAC-Bayes language, the KL divergence from a prior centered at the pretrained weights can be small.

In-context learning is different again. A frozen model adapts to examples in its prompt without any change of weights. It can be described as learning a learning procedure during pretraining (Chapter 58). The classical bounds for a fixed class and i.i.d. examples do not directly cover this case.

## No free lunch

Could one learning algorithm be the best for all problems? Take inputs from a finite set, and choose the true labels by one fair coin flip per input. This makes all possible labelings equally likely. After training, look at an input that was not in the training set. Its label was decided by its own coin flip, and the training labels say nothing about it. Whatever the algorithm predicts there, it is right with probability $\frac12$.

**Example.** There are three inputs, and we have seen the first two, with labels 0 and 0. Two labelings are compatible with this: $(0,0,0)$ and $(0,0,1)$. An algorithm that predicts "same as before" is right on one of them. One that predicts "the opposite" is right on the other.

This is the **no-free-lunch theorem**: averaged over all possible labelings with equal weight, all algorithms have the same error on unseen inputs. For every problem on which an algorithm beats another, there are problems where it loses.

The conclusion is not that learning is hopeless. Real problems are not random labelings. Nearby inputs tend to have similar labels, objects keep their identity when they move, and long texts are made of reusable words. A learner succeeds because its **inductive bias**, its preference for some rules over others, fits such regularities. A convolution assumes that a pattern means the same at different positions. Message passing on graphs assumes that the order of the neighbours does not matter. The practical lesson is to ask which assumption a method makes, and to test the method on the kind of problem we care about.

## Scaling laws

### What is measured

A training run for a large language model may cost millions, so we cannot try many large runs. Instead we train many small models, look for a regular pattern, and use it to predict the large one. The pattern is called a **scaling law**.

The quantity predicted is the test loss: the average of $-\ln p(\text{next token})$ on held-out text, in natural-log units (**nats**) per token. Its exponential is the **perplexity** (Chapter 3). A loss of $2.0$ is a perplexity of $e^{2.0}\approx7.4$: on average the model is as uncertain as if it had to choose among about 7 equally likely tokens. At a loss of $1.9$ the perplexity is $6.7$.

Three quantities describe a run: the number of parameters $N$, the number of training tokens $D$, and the compute $C$ in floating-point operations (FLOPs).

### Power laws and the loss floor

A **power law** has the form $aN^{-\alpha}$. Its key property is that multiplying $N$ by a constant multiplies the value by a constant: $a(8N)^{-\alpha}=8^{-\alpha}\cdot aN^{-\alpha}$. Taking logarithms gives $\ln a-\alpha\ln N$, a straight line in $\ln N$ with slope $-\alpha$.

Kaplan et al. (2020) found that the test loss of language models follows such laws in $N$, $D$ and $C$ over many orders of magnitude, as long as the other resources are not the bottleneck. Hoffmann et al. (2022) fitted the joint form

```math
L(N,D)=E+\frac A{N^\alpha}+\frac B{D^\beta}.
```

The second term is the price of a model that is too small. The third is the price of too little data. The first, $E$, is the **loss floor**, which remains when both resources are unlimited. Text is not fully predictable, so even a perfect model has a positive loss: the entropy rate of the text (Chapter 3). The fitted $E$ is an estimate of this floor, not a direct measurement.

In the language of the risk decompositions, $E$ plays the role of the Bayes risk, $A/N^\alpha$ of the approximation error and $B/D^\beta$ of the estimation error.

**The floor matters in every calculation.** Suppose that a fit gives $L(N)=L_\infty+aN^{-0.08}$ with floor $L_\infty=1.6$, and that the present model has loss $2.4$. What do we get from a model 8 times as large? Only the excess over the floor, $0.8$, shrinks. Its factor is $8^{-0.08}\approx0.847$. The predicted loss is $1.6+0.847\cdot0.8\approx2.28$. The excess fell by 15%, but the loss by only 5%.

**Fitting by hand.** The loss is $3.2$ at size $N$ and $2.6$ at $8N$, and the floor is 2. The excess falls from $1.2$ to $0.6$, a factor of $\frac12$. So $8^{-\alpha}=\frac12$ and $\alpha=\ln2/\ln8=\frac13$. Without subtracting the floor we would have found $\ln(3.2/2.6)/\ln8\approx0.10$, which is wrong.

**How expensive is progress?** Take $\alpha=0.34$. To halve the model term we need $2^{1/0.34}\approx7.7$ times as many parameters. Small exponents mean that each further improvement costs a large multiple.

These laws are regularities observed in a certain range of sizes, for certain architectures and data. They are not laws of nature. Predictions far outside the fitted range, for other data, or for other quantities than the loss are uncertain.

### Why training costs about 6ND

In a dense Transformer, almost all computation is matrix multiplication. In the forward pass each weight is used once per token: one multiplication and one addition, or 2 FLOPs. The backward pass does two such multiplications, one for the gradient with respect to the activations and one for the gradient with respect to the weights. That is 4 FLOPs more. So

```math
C\approx6ND.
```

This ignores the attention scores, whose cost grows with the context length. It also ignores activation recomputation, which adds up to one more forward pass, that is, about 2 FLOPs per weight and token. In a **mixture-of-experts** model each token uses only some of the experts. There, only the *active* parameters count towards the compute, while all parameters count towards memory.

### Compute-optimal allocation

With a fixed budget $C$, a larger model must be trained on fewer tokens. Which split gives the lowest loss?

*Step 1.* Use the budget to remove one variable: $D=C/(6N)$. Then

```math
L(N)=E+AN^{-\alpha}+B\Big(\frac{6N}C\Big)^\beta.
```

The first price falls with $N$ and the second rises.

*Step 2.* Set the derivative to zero:

```math
-\alpha AN^{-\alpha-1}+\beta B\Big(\frac6C\Big)^\beta N^{\beta-1}=0.
```

*Step 3.* Multiply by $N^{\alpha+1}$ and solve:

```math
N^{\alpha+\beta}=\frac{\alpha A}{\beta B}\Big(\frac C6\Big)^\beta,\qquad\text{so}\qquad N^\star\propto C^{\beta/(\alpha+\beta)},\quad D^\star=\frac C{6N^\star}\propto C^{\alpha/(\alpha+\beta)}.
```

If $\alpha=\beta$, both exponents are $\frac12$: parameters and tokens grow together, and their ratio stays fixed. Multiplying Step 2 by $N$ gives a second useful fact. At the optimum, $\alpha A/N^\alpha=\beta B/D^\beta$. The two prices, weighted by their exponents, are equal. If one is much larger, compute is being spent on the wrong resource.

**The 20-to-1 rule.** Hoffmann et al. concluded that the optimum is near **20 tokens per parameter**, and that earlier large models had too few tokens. Gopher had 280 billion parameters and 300 billion tokens. Their model Chinchilla, with 70 billion parameters and 1.4 trillion tokens, used similar compute and performed better.

**Example.** With $C=10^{24}$ and $D=20N$, we need $120N^2=10^{24}$. So $N\approx9.1\cdot10^{10}$, or 91 billion parameters, and $D\approx1.8\cdot10^{12}$ tokens. If each accelerator sustains $4\cdot10^{14}$ FLOPs per second, the run takes $2.5\cdot10^9$ accelerator-seconds. That is about 29,000 accelerator-days, or 29 days on 1,000 accelerators.

**A check that surprises many people.** The rule and the published formula do not agree exactly. Put the published coefficients $A=406.4$, $B=410.7$, $E=1.69$, $\alpha=0.34$, $\beta=0.28$ into Step 3:

| Compute $C$ | Best $N$ | Best $D$ | Tokens per parameter | Predicted loss |
|---:|---:|---:|---:|---:|
| $10^{22}$ | 5.2 billion | 0.32 trillion | 63 | 2.139 |
| $10^{23}$ | 14.6 billion | 1.14 trillion | 78 | 2.005 |
| $10^{24}$ | 41 billion | 4.0 trillion | 98 | 1.911 |
| $10^{25}$ | 117 billion | 14.3 trillion | 122 | 1.845 |

The formula asks for 60 to 120 tokens per parameter in this range, not 20. The figure of about 20 came from the paper's two other methods, and [Besiroglu et al. (2024)](https://arxiv.org/abs/2404.10102) found that the published coefficients do not fit the reconstructed data well. Their own fit agrees with the other two methods. So remember the *reasoning* and treat 20 as a rough value.

There is a second lesson. The optimum is *flat*. In the row for $10^{24}$, using the 20-to-1 split instead of the formula's own optimum raises the predicted loss by only $0.007$. A model twice too large or twice too small costs $0.005$, and one ten times too large $0.056$. This is why different studies can recommend quite different ratios without a large difference in the loss.

### Training-optimal is not deployment-optimal

The calculation above counts training compute only. A model that serves many users also spends about $2N$ FLOPs per token processed after training. If it will process $T_{\text{inf}}$ tokens in its life, the total cost for a target loss is

```math
6ND+2NT_{\text{inf}}.
```

For a fixed loss, a smaller model trained on more tokens costs more to train and less to use. We take the published formula, fix the loss at $1.911$, and find the cheapest $N$ numerically:

| Tokens served | Cheapest $N$ | Tokens per parameter | Total FLOPs | Total with $N=41$ billion |
|---:|---:|---:|---:|---:|
| 0 | 41 billion | 98 | $1.0\cdot10^{24}$ | $1.0\cdot10^{24}$ |
| $10^{13}$ | 24 billion | 317 | $1.6\cdot10^{24}$ | $1.8\cdot10^{24}$ |
| $10^{14}$ | 13 billion | 1,800 | $4.5\cdot10^{24}$ | $9.3\cdot10^{24}$ |

This argument was developed by [Sardana et al. (2024)](https://arxiv.org/abs/2401.00448). It explains why open models with a few billion parameters are trained on trillions of tokens. The exact numbers extrapolate the formula far beyond the data to which it was fitted. The direction of the effect does not depend on that.

### Data limits and repetition

The term $B/D^\beta$ assumes that every token is new. Muennighoff et al. (2023) found that repeating the data up to about four times is almost as good as new data. After that, the value of further repetitions falls quickly.

Data quality changes the constants. Removing duplicates, filtering and a better mixture of sources give a lower loss for the same compute. So a law fitted on one corpus must not be used for another without a check. When good text becomes scarce, the options are synthetic data, other modalities and better reuse. **Retrieval** (Chapter 34) keeps facts outside the weights. **Distillation** (Chapter 45) trains a small model on the outputs of a large one, which gives more information per example than plain text. For both, the constants measured for ordinary pretraining do not apply.

### Smooth loss, sharp abilities

Some abilities seem to appear suddenly when models grow. These are called **emergent abilities**. Part of this can be an effect of the metric.

Suppose that an answer has $k=20$ tokens, and that each is correct independently with probability $p$. The answer is counted only if all are correct, which has probability $p^{20}$. At $p=0.8$ this is $0.01$, at $0.9$ it is $0.12$ and at $0.95$ it is $0.36$. The per-token accuracy improves steadily, but the score stays near zero for a long time and then rises quickly. A score that gives partial credit would show steady progress (Schaeffer et al., 2023).

This shows that sharp curves *can* come from the metric. It does not prove that all of them do. And the practical problem remains: if the user needs the whole answer to be right, the sharp metric is the relevant one, and the smooth loss does not tell us directly when the ability will arrive.

### Why power laws? A solvable model

Why should the loss follow a power law at all? A simple model shows one possible reason.

Suppose that the target is a sum of many independent components, sorted by importance. Component $i$ contributes $i^{-(1+b)}$ to the loss if the model ignores it. The parameter $b>0$ says how quickly the importance falls. A model of size $N$ with unlimited data learns the first $N$ components. Its excess loss is what remains:

```math
\sum_{i>N}i^{-(1+b)}\approx\int_N^\infty x^{-(1+b)}\thinspace dx=\frac{N^{-b}}b.
```

This is a power law in $N$, with an exponent set by the data. **Example.** For $b=1$ and $N=10$ the exact sum of $1/i^2$ over $i>10$ is $0.095$, and the integral gives $0.1$.

With a finite number $n$ of examples, the ignored components act like noise. By the formula from the section on double descent, least squares with $N$ features multiplies this noise by about $N/(n-N)$. If $N$ is a fixed fraction of $n$, this factor is constant, and the loss is again proportional to $n^{-b}$.

```python
# Power laws from spectra: a linear model whose features have a power-law spectrum.
def lt_spectral_scaling(seed=1204, P=4000, a=1.5, b=1.0):
    g = np.random.default_rng(seed)
    lam = np.arange(1, P + 1) ** -a                                       # feature variances lambda_i = i^-a
    wst = np.arange(1, P + 1) ** (-(b + 1 - a) / 2) * g.choice([-1, 1], P) # lambda_i w_i^2 = i^-(1+b)
    # model-size limit: use the first N features with infinite data; loss = sum_{i>N} lambda_i w_i^2
    Ns = np.array([10, 40, 160, 640]); LN = np.array([np.sum(lam[N:] * wst[N:] ** 2) for N in Ns])
    print('approximation error at N=10,40,160,640: ' + ', '.join(f'{v:.2e}' for v in LN) +
          f'; fitted exponent {np.polyfit(np.log(Ns), np.log(LN), 1)[0]:.3f} (theory -b = {-b})')
    # data limit: n samples, fit the first N = n/4 features by least squares; omitted features act as noise
    ns = np.array([100, 400, 1600, 6400]); Ln = []
    for n in ns:
        N = n // 4; tail = math.sqrt(np.sum(lam[N:] * wst[N:] ** 2)); errs = []
        for r in range(5):
            Z = g.standard_normal((n, N)) * np.sqrt(lam[:N])
            yv = Z @ wst[:N] + tail * g.standard_normal(n) + 0.01 * g.standard_normal(n)
            wh = np.linalg.lstsq(Z, yv, rcond=None)[0]
            errs.append(np.sum(lam[:N] * (wh - wst[:N]) ** 2) + tail ** 2)
        Ln.append(np.mean(errs))
    print('test excess loss at n=100,400,1600,6400 (N=n/4): ' + ', '.join(f'{v:.2e}' for v in Ln) +
          f'; fitted exponent {np.polyfit(np.log(ns), np.log(Ln), 1)[0]:.3f} (theory -b = {-b})')
with threadpool_limits(4):
    lt_spectral_scaling()
```

| Model size $N$ (unlimited data) | 10 | 40 | 160 | 640 | Fitted exponent |
|---|---:|---:|---:|---:|---:|
| Excess loss | 0.0949 | 0.0244 | 0.0060 | 0.0013 | $-1.03$ |

| Examples $n$ (with $N=n/4$) | 100 | 400 | 1600 | 6400 | Fitted exponent |
|---|---:|---:|---:|---:|---:|
| Excess loss | 0.0484 | 0.0129 | 0.0030 | 0.0005 | $-1.08$ |

The theory predicts $-1$ in both cases. The fitted values are a little steeper because the program has only 4,000 components, so the remaining sum is a little smaller than for infinitely many.

Theories of neural scaling laws use richer versions of this model (Bahri et al., 2021; Maloney et al., 2022; Paquette et al., 2024). In words: language contains a few very common patterns and a very long list of rare ones, and a larger model with more data gets further down the list. For real language models this is a plausible picture and not a proven explanation.

### How much to trust a fitted law

The program below creates losses from the published coefficients, with 1% noise, for 30 combinations of $N$ and $D$. It then tries to recover the coefficients. It minimizes a **Huber loss** on the logarithm of the loss, which is quadratic for small errors and linear for large ones, so that a single failed run cannot dominate. The uncertainty comes from the **bootstrap** (Chapter 4): draw 30 runs with replacement, refit, and repeat.

```python
# Fitting a Chinchilla-style law: Huber loss on log-loss residuals, and how uncertain the allocation is.
from scipy.optimize import minimize
def lt_fit_law(N, D, L, inits):
    def obj(th):
        a, b, e, al, be = th
        pred = np.logaddexp.reduce(np.stack([a - al * np.log(N), b - be * np.log(D), np.full_like(N, e)]), axis=0)
        r = pred - np.log(L); dlt = 1e-3
        return np.sum(np.where(np.abs(r) <= dlt, 0.5 * r * r, dlt * (np.abs(r) - 0.5 * dlt)))
    best = min((minimize(obj, x0, method='L-BFGS-B') for x0 in inits), key=lambda r: r.fun)
    return best.x
def lt_scaling_fit(seed=1205, B=40):
    g = np.random.default_rng(seed)
    A, Bc, E, al, be = 406.4, 410.7, 1.69, 0.34, 0.28                       # Hoffmann et al.'s published fit
    N = np.repeat(np.logspace(7.5, 9.5, 6), 5); D = np.tile(np.logspace(9, 11, 5), 6)
    L = (E + A / N**al + Bc / D**be) * np.exp(0.01 * g.standard_normal(len(N)))
    inits = [np.array([a0, b0, e0, al0, be0]) for a0 in (5.0, 7.0) for b0 in (5.0, 7.0) for e0 in (0.0, 0.5)
             for al0 in (0.2, 0.5) for be0 in (0.2, 0.5)]
    th = lt_fit_law(N, D, L, inits); ex = []; few = inits[::4]
    for b in range(B):                                                   # bootstrap with restarts, not only from th
        idx = g.integers(0, len(N), len(N)); t = lt_fit_law(N[idx], D[idx], L[idx], few + [th]); ex.append(t[4] / (t[3] + t[4]))
    ex = np.array(ex)
    print(f'fit: alpha {th[3]:.3f} (true {al}), beta {th[4]:.3f} (true {be}), E {math.exp(th[2]):.3f} (true {E}); '
          f'N* exponent beta/(alpha+beta) {th[4]/(th[3]+th[4]):.3f} (true {be/(al+be):.3f}); '
          f'bootstrap 90% interval [{np.quantile(ex,0.05):.3f}, {np.quantile(ex,0.95):.3f}]')
    print(f'  extrapolating 1000x in compute, that interval changes N* by a factor of '
          f'{1000 ** (np.quantile(ex,0.95) - np.quantile(ex,0.05)):.2f}')
with threadpool_limits(1):
    lt_scaling_fit()
```

| Quantity | True | Recovered |
|---|---:|---:|
| $\alpha$ | 0.34 | 0.278 |
| $\beta$ | 0.28 | 0.227 |
| $E$ | 1.69 | 1.423 |
| $\beta/(\alpha+\beta)$ | 0.452 | 0.450 |

The single coefficients are wrong by 16% to 19%, although the model is exactly right and the noise is small. The reason is that they can compensate for each other. Over a limited range of $N$, a lower floor $E$ with a smaller exponent gives almost the same curve. But the exponent of the best allocation, $\beta/(\alpha+\beta)$, is recovered well. Its 90% bootstrap interval is $[0.447,0.455]$, which changes the recommended size by a factor of only $1.06$ when we extrapolate by a factor of 1,000 in compute.

Three lessons follow. First, ask whether the *decision* is well determined, not only whether each coefficient is. Second, compute the uncertainty with a method that can find other solutions, such as a bootstrap with several starting points. Besiroglu et al. noted that the published intervals were so narrow that they would need hundreds of thousands of runs, while fewer than 500 were made. Third, hold out the largest runs and check that the fit on the smaller ones predicts them.

**Precision matters too.** Kumar et al. (2024, [arXiv:2411.04330](https://arxiv.org/abs/2411.04330)) fitted laws that include the number of bits. In their runs, training at low precision acted like having fewer parameters. Quantizing after training hurt more when the model had been trained on more tokens per parameter.

### The many meanings of scale

"Scaling" has several meanings, so in an interview first make clear which one is intended.

| Meaning | Question | Where |
|---|---|---|
| Pretraining scaling laws | how does the loss depend on $N$, $D$ and $C$? | this section |
| Inference-time scaling | how much does more computation per answer help, by sampling or longer reasoning? | Chapter 36 |
| Attention scaling | why divide $q^\top k$ by $\sqrt{d_k}$? Because its variance is $d_k$ for independent coordinates of variance 1. | Chapter 16 |
| Residual scaling | how do we keep the variance bounded in a deep network? | Chapter 13 |
| Learning-rate scaling | how does the step size change with the batch size? | Chapter 5 |
| Position scaling | how do we extend the context length of RoPE? | Chapter 17 |
| Quantization scale | how do we map real numbers to integers? | Chapters 6 and 45 |

## A framework for answering generalization questions

An interviewer may ask, "Why does this model generalize?" or "Why does it fail on new data?" A good answer separates five sources.

| Source | Question to ask | Experiment that isolates it |
|---|---|---|
| Model class | which rules can it represent, and which does it prefer? | change the architecture at equal training loss |
| Explicit regularization | what do weight decay, augmentation and dropout contribute? | remove them one at a time |
| Optimizer | which of the many solutions does training select? | change learning rate, batch size or training time at equal training loss |
| Data | how much is there, how noisy, how similar to the deployment data? | learning curve, relabeling a sample, a test set from deployment |
| Evaluation | is the measured gap real? | search for duplicates and leakage, repeat with several seeds, compute confidence intervals |

Begin with the last row. An apparent failure or success of generalization is often an error of measurement. Then say which source your explanation is about, and which result would prove it wrong.

## Implementation laboratory

This program checks the main formulas of the chapter. It simulates double descent, compares gradient descent with the smallest-norm solution, estimates a Rademacher complexity, computes the allocation example, and shows the effect of an exact-match metric.

```python
import numpy as np
rng = np.random.default_rng(0)

# Double descent in ridgeless least squares: simulation versus the closed form.
n, sigma, r = 100, 0.5, 1.0
def risk_sim(p, trials=200):
    out = []
    for _ in range(trials):
        beta = rng.standard_normal(p); beta *= r / np.linalg.norm(beta)
        X = rng.standard_normal((n, p)); y = X @ beta + sigma * rng.standard_normal(n)
        out.append(np.sum((np.linalg.pinv(X) @ y - beta) ** 2))
    return np.mean(out)
def risk_formula(p):
    if p <= n - 2: return sigma**2 * p / (n - p - 1)
    if p >= n + 2: return r**2 * (1 - n / p) + sigma**2 * n / (p - n - 1)
    return np.inf
for p in [20, 50, 80, 95, 105, 120, 200, 400, 1000]:
    print(p, round(risk_sim(p), 3), round(risk_formula(p), 3))

# Implicit bias: gradient descent from zero converges to the minimum-norm interpolant.
X = rng.standard_normal((20, 100)); y = rng.standard_normal(20)
w = np.zeros(100); eta = 1 / np.linalg.norm(X, 2) ** 2
for _ in range(20000): w -= eta * X.T @ (X @ w - y)
print("distance to pinv solution:", np.linalg.norm(w - np.linalg.pinv(X) @ y))

# Rademacher complexity of norm-bounded linear functions versus the bound B R / sqrt(m).
m, d, B = 200, 50, 1.0
Xr = rng.standard_normal((m, d)); Xr /= np.linalg.norm(Xr, axis=1, keepdims=True)    # R = 1
sig = rng.choice([-1, 1], (5000, m))
emp = np.mean(B * np.linalg.norm(sig @ Xr, axis=1) / m)
print("Rademacher estimate:", round(emp, 4), " bound:", B * 1 / np.sqrt(m))

# Compute-optimal allocation for C = 1e24 FLOPs at 20 tokens per parameter.
C = 1e24; N = np.sqrt(C / (6 * 20)); D = 20 * N
print(f"N = {N:.3g} parameters, D = {D:.3g} tokens, GPU-days at 4e14 FLOP/s: {C / 4e14 / 86400:.3g}")

# Emergence as a measurement effect: smooth per-token accuracy, sharp exact-match accuracy.
p_tok = np.linspace(0.5, 0.99, 8); k = 20
print(np.round(np.c_[p_tok, p_tok ** k], 4))
```

The double-descent results are in the table of that section. Gradient descent and the pseudoinverse differ by about $6\cdot10^{-16}$, which is rounding error. The estimated Rademacher complexity is $0.070$, just below its bound of $0.071$. The allocation is 91 billion parameters and $1.83$ trillion tokens.

## Failure cases to recognize

| What was written | What goes wrong | What to do |
|---|---|---|
| "The bound says 5%, so the error is about 5%." | A bound is an upper limit and is often far above the true value. | Report a test-set estimate with a confidence interval. |
| "We tested 200 models; the best has 92%, so Hoeffding says it is right within 3 points." | The best was chosen on the same data, so it is not a fixed rule. | Pay for the selection, or use a new test set. |
| "VC dimension equals the number of parameters." | True for linear classifiers with a bias, false in general. | Find a shattered set and prove an upper limit. |
| "The VC dimension is huge, so the network must overfit." | A large upper bound is not a prediction. | Look at the data and at the algorithm. |
| "PAC-Bayes: we set the prior at the trained weights, so the KL is zero." | The prior depends on the sample. | Fix the prior first, or use separate data for it. |
| "Double descent says bigger is always better, so drop regularization." | The curve depends on noise, tuning and regularization. | Tune the regularization at each size, then compare. |
| "Validation error rose for 15 epochs and fell again, so wider is better." | Training time and width are different axes. | Vary one of them at a time. |
| "Loss against size is curved on a log–log plot, so there is no power law." | The loss floor was not subtracted. | Fit the floor together with the other coefficients. |
| "The optimum is 20 tokens per parameter for everyone." | It depends on data, architecture and serving cost. | Fit on your own runs and include inference. |

## Interview questions with model answers

These are answers of the length that suits the first minute. The next section goes deeper.

**"What is VC dimension, and what is it for a linear classifier in $d$ dimensions?"** It is the size of the largest set of points that the class can label in every possible way. If it is finite, a number of examples proportional to it is enough to learn. For linear classifiers with a bias it is $d+1$. It is not always the number of parameters: $\mathrm{sign}(\sin(ax))$ has one parameter and infinite VC dimension.

**"Why do classical bounds fail to explain deep learning?"** The same networks can fit random labels. A bound that depends only on the class of functions must allow for that, so it allows a large gap for the true labels too. A useful explanation must involve the data or the algorithm: margins and norms, stability, implicit bias, compression, or PAC-Bayes.

**"Explain double descent."** As the model grows, the test error can fall, rise to a peak and fall again. The peak is where the model can only just fit the training set. There, fitting the noise needs huge weights. Larger models have many exact fits, and training picks one with a small norm. In linear regression we can calculate all of this. Good regularization can remove the peak.

**"What does the NTK say, and why is it not the whole story?"** With a suitable scaling, an infinitely wide network trained by gradient descent behaves like a kernel method with a fixed kernel. This explains why training converges and why some components are learned first. Real networks change their features during training, and a fixed kernel cannot.

**"How would you divide a compute budget between model size and data?"** I would fit a scaling law on small runs with our own data, use $C\approx6ND$, and minimize the predicted loss. Published work suggests that parameters and tokens grow at a similar rate, with around 20 tokens per parameter as a first guess. If the model will serve many tokens, I would choose a smaller one and train it longer. I would also check how much data we have without heavy repetition.

**"Are emergent abilities real?"** Some sharp curves come from all-or-nothing metrics applied to a smooth improvement. I would plot a metric with partial credit and look at the per-token probability. That does not show that every ability grows smoothly, and for users the all-or-nothing metric may still be the one that matters.

## Hard interview questions with worked answers

These questions need a derivation or a longer argument. Each answer can be read without going back to the text. The program after the last question checks the numbers.

**Q1 (math). "Derive a generalization bound for a finite class of rules."** Let the loss be in $[0,1]$ and take $m$ i.i.d. examples. For one rule fixed in advance, Hoeffding's inequality says that the population risk exceeds the training risk by more than $a$ with probability at most $e^{-2ma^2}$.

The learned rule was chosen by looking at the data, so we cannot use this for it directly. Instead we ask that *no* rule in the class has a large gap. By the union bound, the probability that at least one of the $|\mathcal H|$ rules does is at most $|\mathcal H|e^{-2ma^2}$. Set this equal to $\delta$ and solve for $a$. With probability at least $1-\delta$, every rule satisfies

```math
L_{\mathcal D}(h)\le L_S(h)+\sqrt{\frac{\ln|\mathcal H|+\ln(1/\delta)}{2m}}.
```

For a million rules, $m=10{,}000$ and $\delta=0.05$, the gap is at most $0.029$. The size of the class enters only through its logarithm. A model described by $b$ bits has $\ln|\mathcal H|=b\ln2$, which is the idea of the compression bounds. For infinite classes, the logarithm of the number of labelings of the sample takes its place, which leads to the VC dimension.

*Likely follow-up: "Why do other books have a 2 inside the logarithm?"* We only bounded the harmful direction. If the bound must hold in both directions, each rule uses two events, and $\ln(1/\delta)$ becomes $\ln(2/\delta)$.

**Q2 (math). "What is the Rademacher complexity of linear predictors with bounded norm?"** Consider $x\mapsto w^\top x$ with $\Vert w\Vert\le B$, on points with $\Vert x_i\Vert\le R$. The Rademacher complexity is the average, over random signs $\sigma_i$, of the best correlation that the class achieves with the signs:

```math
\mathbb E_\sigma\sup_{\Vert w\Vert\le B}\frac1m\sum_i\sigma_iw^\top x_i=\frac Bm\thinspace\mathbb E_\sigma\Big\Vert\sum_i\sigma_ix_i\Big\Vert.
```

The equality holds because the best $w$ points in the direction of the vector $\sum_i\sigma_ix_i$ and has length $B$. Next, the mean of a length is at most the square root of the mean squared length. In the squared length, the cross terms $\sigma_i\sigma_jx_i^\top x_j$ have mean zero, so $\mathbb E\Vert\sum_i\sigma_ix_i\Vert^2=\sum_i\Vert x_i\Vert^2\le mR^2$. The complexity is at most $BR/\sqrt m$.

The dimension does not appear. This is why support vector machines can work in feature spaces of very high or infinite dimension. If the points must be separated with margin $\gamma$, the gap is of order $BR/(\gamma\sqrt m)$: what matters is the margin relative to the size of the weights and of the data.

**Q3 (math). "Estimate the compute needed to train a model with 70 billion parameters. Where does $6ND$ come from?"** In the forward pass each weight takes part in one multiplication and one addition per token, which makes $2N$ FLOPs per token. The backward pass needs two products of the same size, one for the gradient of the activations and one for the gradient of the weights. That makes $4N$ more (Chapter 2, Q3). The total is $C\approx6ND$. It leaves out the attention scores, which are a small part unless the context is long.

How many tokens? With the rule of 20 tokens per parameter, $D=1.4\cdot10^{12}$. Then $C\approx6\cdot7\cdot10^{10}\cdot1.4\cdot10^{12}\approx5.9\cdot10^{23}$ FLOPs. If one accelerator sustains $4\cdot10^{14}$ FLOPs per second, this takes $1.5\cdot10^9$ accelerator-seconds. That is about 17,000 accelerator-days, or 17 days on 1,000 accelerators.

A careful candidate adds two remarks. The number 20 is a rough empirical value, and the published fit formula itself gives larger ones. And a model that will be used heavily should be trained on many more tokens (Q5).

**Q4 (statistics). "How do you fit a scaling law, and what are the common mistakes?"** The usual form is $L(N,D)=E+A/N^\alpha+B/D^\beta$. Train many small models over a wide range of both $N$ and $D$, and minimize a robust loss on $\ln L$.

There are five common mistakes. The first is to fit a straight line on a log–log plot without the floor $E$. The curve is then bent, and the exponent comes out too small. The second is to use runs that were stopped in the middle of a longer learning-rate schedule. Their learning rate was still high, so their loss is worse than that of a run planned for that length. The third is to use one learning rate for all sizes, so that some models are badly tuned. The fourth is to extrapolate over many orders of magnitude from a narrow range. The fifth is to report the coefficients without uncertainty.

To check the fit, bootstrap over runs, with several starting points for the optimizer. Then hold out the largest runs and predict them from the smaller ones. Look at the uncertainty of the decision, such as the best $N$ at the target budget. The single coefficients can be poorly determined even when the decision is not. Finally, do not expect a downstream accuracy to follow the same smooth law as the loss.

**Q5 (depth). "Why are recent open models trained on far more than 20 tokens per parameter?"** The rule of 20 minimizes the *training* compute for a given loss. The cost over the life of a model also includes its use, about $2N$ FLOPs per processed token. For $T_{\text{inf}}$ tokens the total is $6ND+2NT_{\text{inf}}$. The larger $T_{\text{inf}}$ is, the more it pays to make $N$ smaller and to recover the loss with more training tokens (Sardana et al., 2024).

An example makes this concrete. With the published Hoffmann formula, a model that will process $10^{14}$ tokens at a fixed target loss is cheapest at about 13 billion parameters. The choice that is optimal for training alone has 41 billion. The smaller model costs almost twice as much to train, and the total is half.

There are further reasons. A small model needs less memory, answers faster and fits on cheaper hardware. The loss keeps falling far beyond 20 tokens per parameter, although each further token helps less. The limit is the amount of good text. Repeating the data about four times works nearly as well as new data, and beyond that the benefit fades (Muennighoff et al., 2023).

**Q6 (math). "In linear regression with $n$ examples and $d$ features, how does the test error of the smallest-norm least-squares solution behave when $d$ passes through $n$?"** Assume independent standard normal features and noise variance $\sigma^2$.

For $d< n-1$ the estimator is unbiased, and its excess risk is $\sigma^2d/(n-d-1)$. This becomes infinite as $d$ approaches $n$. The smallest singular value of the design matrix approaches zero, and the solution divides the noise by it.

For $d>n+1$ there are infinitely many exact fits, and we take the one of smallest norm. Its noise term is $\sigma^2n/(d-n-1)$, which *falls* as $d$ grows, because the noise is spread over more directions. There is now also a bias, $\Vert\beta\Vert^2(1-n/d)$. The solution lies in the $n$-dimensional space spanned by the examples and misses the rest of $\beta$. The result is a peak at $d=n$, called double descent.

In the check below, with $n=40$ and $\sigma=0.5$, the simulated risk is $0.086$, $0.82$ and $9.6$ at $d=10$, $30$ and $38$. The formula gives $0.086$, $0.83$ and $9.5$. At $d=200$ the risk is back to $0.86$.

A well-chosen ridge penalty removes the peak. So the peak belongs to the *unregularized* estimator at the threshold and is not a general law about large models. In neural networks the peak appears near the size at which the network can just fit its training set. Label noise makes it much more visible.

**Q7 (depth). "Gradient descent on logistic regression with separable data: what happens to the weights?"** There is no minimum. If $w$ separates the data, then $2w$ separates it with a smaller loss, so the norm of the weights grows without limit, like $\ln t$. The direction does converge, to the direction of the hard-margin SVM (Soudry et al., 2018).

The reason is that $\ln(1+e^{-u})\approx e^{-u}$ for a large margin $u$. When $w$ is long, the examples with the smallest margin have by far the largest terms. The gradient is then a combination of these examples only, and it pushes $w$ to increase the smallest margin. These examples are the support vectors.

Convergence is slow, of order $1/\ln t$. In the check below, the angle to the maximum-margin direction falls only from $25^\circ$ at step 100 to $18^\circ$ at step 200,000. This is a case of *implicit bias*: the loss does not ask for a large margin, but the algorithm produces one. In practice, early stopping or a small $\ell_2$ penalty is used to keep the probabilities from becoming extreme.

**Q8 (depth). "Do flat minima generalize better? What is the objection?"** The argument in favor: if the loss stays low when we disturb the weights, we do not have to know the weights precisely. So the solution can be described with few bits. PAC-Bayes makes this exact. We can choose a wide posterior around the solution without raising the training loss, and this lowers the KL term. In many experiments, measures of flatness are correlated with the test error. Sharpness-aware minimization, which looks for flat regions, often helps.

The objection comes from Dinh et al. (2017). In a ReLU network, multiply the weights of the first layer by $c$ and divide those of the second by $c$. The function is exactly the same, since $\max(0,cu)=c\max(0,u)$ for $c>0$. But the second derivatives with respect to the first layer are divided by $c^2$. In the check below, $c=10$ reduces the largest Hessian eigenvalue by a factor of 100, and the loss does not change. So this kind of sharpness is not a property of the function, and by itself it cannot determine the test error.

A balanced conclusion is that flatness is a useful indicator when models are trained in a similar way. It should be measured relative to the scale of the weights. It is not a complete explanation.

**Q9 (depth). "Zhang et al. showed that networks can fit random labels. What does that imply?"** Networks with standard architectures reached zero training error on CIFAR-10 with random labels. The test error was that of guessing. Hence these networks have enough capacity to fit pure noise at this sample size, and training is able to find such fits.

It follows that a small training error alone is no evidence of learning. It also follows that a bound which depends only on the class of functions is useless here. It must cover the random labels, where the gap is as large as possible. The good performance on true labels has to come from the data together with the algorithm: which of the many exact fits is found, and how simple the exact fits are when the labels have structure.

Two details show care. Strictly, fitting one or several random labelings does not prove that *every* labeling can be fitted, which is what shattering means. And the paper found that explicit regularization helps, but that networks also generalize without it.

**Q10 (breadth). "What is grokking, and what explains it?"** Power et al. (2022) trained small Transformers on tasks such as addition modulo a prime number. The training accuracy soon reached 100%, while the test accuracy stayed at the level of guessing. After many more steps, the test accuracy rose to nearly 100%. This delayed generalization is called **grokking**.

For modular addition, researchers analyzed the trained network and found a real algorithm. It represents numbers as rotations and adds the angles. A common explanation is that two solutions compete. The memorizing one is found quickly but needs large weights. The general one is found slowly and needs smaller weights. With weight decay, training moves gradually from the first to the second. Internal measures improve steadily during this time, and only the accuracy seems to jump.

Grokking depends on the amount of data and on regularization. With more data, the general solution is found early, and there is no delay. It would be wrong to conclude that every model should be trained far beyond the point where validation error stops improving. The effect has mostly been studied on small algorithmic tasks.

**Q11 (statistics). "Why is the score of the model chosen by cross-validation too optimistic, and what is nested cross-validation?"** Each cross-validation score is the true performance plus noise. If we compare many settings and report the highest score, we prefer settings with lucky noise. So the reported value is too high on average, even when all settings are equally good (Chapter 11, Q11).

**Nested cross-validation** repeats the selection inside an outer loop. For each outer fold, we tune on the other folds with an inner cross-validation, train the winner, and test it once on the outer fold. The average outer score estimates the performance of the *whole procedure*, "tune, then train". It is not the score of one particular setting, since different outer folds may choose different ones.

Five outer folds, five inner folds and 20 settings need $5\cdot5\cdot20=500$ fits, plus five final ones. For large models this is too expensive. One then uses a validation set for the selection and a separate test set, used once.

**Q12 (breadth). "State the no-free-lunch theorem and say why it does not make machine learning hopeless."** Consider all possible labelings of a finite set of inputs, each with equal weight. Then every learning algorithm has the same average error on the inputs it has not seen. The labels of the unseen inputs are independent coin flips, and the training data carry no information about them. No algorithm is better than another on all problems.

It is not hopeless because the problems we meet are not random labelings. They have regularities: similar inputs have similar labels, objects can be moved, sentences are built from parts. An algorithm works when its inductive bias fits these regularities. Convolution assumes that a pattern can appear anywhere. A decision tree assumes that thresholds on single features are useful (Q9 of Chapter 9). The practical consequence is that a claim such as "method A is better" always needs the words "on this kind of problem", with evidence from such problems.

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q1: finite-class bound.
print("Q1 gap bound for |H|=1e6, delta=0.05, n=1e4:", round(np.sqrt((np.log(1e6) + np.log(1 / 0.05)) / (2 * 1e4)), 4))

# Q2: E||sum sigma_i x_i|| <= R sqrt(n) for unit-norm x_i.
n, d = 400, 50; X = rng.standard_normal((n, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
sig = rng.choice([-1, 1], size=(5000, n)); print("Q2 E||sum sigma x||:", round(np.linalg.norm(sig @ X, axis=1).mean(), 2), " R sqrt(n) =", round(np.sqrt(n), 2))

# Q3: Chinchilla arithmetic.
N = 70e9; D = 20 * N; C = 6 * N * D; secs = C / 4e14
print(f"Q3 D = {D:.2e} tokens, C = {C:.2e} FLOPs, accelerator-days = {secs / 86400:.0f}")

# Q6: double descent of minimum-norm least squares, n = 40, isotropic features, sigma = 0.5.
n6, sigma = 40, 0.5
for d6 in (10, 30, 38, 40, 42, 60, 200):
    risks = []
    for _ in range(2000):
        beta = rng.standard_normal(d6) / np.sqrt(d6); Xtr = rng.standard_normal((n6, d6)); y = Xtr @ beta + sigma * rng.standard_normal(n6)
        bh = np.linalg.pinv(Xtr) @ y; risks.append(np.sum((bh - beta) ** 2))   # excess risk for isotropic test features
    theory = sigma ** 2 * d6 / (n6 - d6 - 1) if d6 < n6 - 1 else float('nan')
    print(f"Q6 d={d6:>3}: mean excess risk {np.mean(risks):9.3f}  median {np.median(risks):8.3f}  OLS theory for the mean (d<n-1) {theory:.3f}")

# Q7: GD on separable logistic regression: norm grows, direction approaches max margin.
from scipy.optimize import minimize
Xs = np.vstack([rng.normal([2, 1], 0.4, (30, 2)), rng.normal([-2, -1], 0.4, (30, 2))]); ys = np.r_[np.ones(30), -np.ones(30)]
# Hard-margin SVM through the origin (no intercept, like the logistic model): min |w|^2 s.t. y_i w.x_i >= 1.
qp = minimize(lambda v: v @ v, np.ones(2), constraints=[{'type': 'ineq', 'fun': lambda v: ys * (Xs @ v) - 1}], method='SLSQP')
wsvm = qp.x / np.linalg.norm(qp.x)
w = np.zeros(2)
for t in range(1, 200_001):
    m = ys * (Xs @ w); w += 0.1 * (Xs * (ys / (1 + np.exp(m)))[:, None]).mean(0)
    if t in (100, 10_000, 200_000):
        ang = np.degrees(np.arccos(min(1.0, w @ wsvm / np.linalg.norm(w))))
        print(f"Q7 step {t}: |w| = {np.linalg.norm(w):.2f}, angle to the max-margin direction = {ang:.3f} degrees")

# Q8: rescaling ReLU layers leaves the function unchanged but scales the Hessian w.r.t. the first layer.
import torch
torch.manual_seed(0); x = torch.randn(64, 3); yt = torch.randn(64, 1)
W1 = torch.randn(8, 3); W2 = torch.randn(1, 8)
def loss(W1_, W2_): return ((torch.relu(x @ W1_.T) @ W2_.T - yt) ** 2).mean()
for c in (1.0, 10.0):
    f = lambda w: loss(w.reshape(8, 3), W2 / c)
    H = torch.autograd.functional.hessian(f, (c * W1).reshape(-1))
    print(f"Q8 c={c}: loss {loss(c * W1, W2 / c).item():.5f}, top Hessian eigenvalue wrt W1 {torch.linalg.eigvalsh(H).max().item():.4f}")
```

## Exercises

**Exercise 12.1.** How many examples does the realizable finite-class bound require for $|\mathcal{H}|=10^6$, $\epsilon=0.01$, and $\delta=0.01$? How does the agnostic bound compare for a gap of 0.01?

*Solution.* Realizable: $(\ln10^6+\ln100)/0.01=(13.8+4.6)/0.01\approx1840$. Agnostic: $(13.8+\ln200)/(2\cdot10^{-4})=(13.8+5.3)/0.0002\approx95{,}500$. The agnostic rate is quadratically worse in $\epsilon$.

**Exercise 12.2.** Show that the class of intervals $[a,b]$ on the real line (label 1 inside) has VC dimension 2.

*Solution.* Two points can be labelled in all four ways. For three points $x_1< x_2< x_3$, the labelling $(1,0,1)$ is impossible, since any interval containing $x_1$ and $x_3$ contains $x_2$.

**Exercise 12.3.** In the ridgeless-regression formula with $\sigma=0.5$ and $r=1$, find the optimal overparameterization ratio $\gamma^\ast$ and its risk, and compare with the null risk.

*Solution.* $\gamma^\ast=1/(1-0.5)=2$ and risk $2\cdot1\cdot0.5-0.25=0.75$, below the null risk $r^2=1$. (In the simulation above with $n=100$, $p=200$ gives risk near $1-0.5+0.25\cdot100/99\approx0.75$.)

**Exercise 12.4.** Derive $C\approx6ND$ for a dense Transformer and say when the approximation breaks down.

*Solution.* Each parameter participates in one multiply-add per token in the forward pass (2 FLOPs) and two in the backward pass (gradients with respect to inputs and weights, 4 FLOPs). It neglects attention's $O(S^2d)$ score computations, which matter when the sequence length is large relative to the width, and it changes with activation recomputation (adding roughly one forward pass) and with mixture-of-experts, where only active parameters count.

**Exercise 12.5.** Explain how label smoothing can harm knowledge distillation even when it improves the teacher's accuracy.

*Solution.* In distillation a small student learns from the class probabilities of a large teacher. These probabilities contain more than the winning class. For a photo of a truck, a teacher may give 5% to "car" and almost nothing to "carrot", which tells the student that trucks look like cars. Label smoothing trains the teacher to give the same small share to every wrong class. This removes the differences between "car" and "carrot", so the student learns less from it, although the teacher's own accuracy may have improved (Müller, Kornblith and Hinton, 2019).

## More practice, from easy to hard

Several of these exercises are modelled on questions that interviewers are reported to ask about [double descent](https://prachub.com/interview-questions/what-is-the-double-descent-phenomenon), [bias versus variance](https://prachub.com/interview-questions/bias-vs-variance-tradeoff) and [how to act on it](https://www.analyticsvidhya.com/blog/2025/08/bias-variance-tradeoff/). Others follow problems from the learning-theory courses at [New York University](https://cs.nyu.edu/~mohri/ml24/sol2.pdf), [Princeton](https://www.cs.princeton.edu/courses/archive/spring19/cos511/assignments/hw2.pdf) and the [University of British Columbia](https://www.cs.ubc.ca/~dsuth/532S/22/assignments/a2.pdf). We cannot confirm where or how often they were asked. The wording and the numbers here are our own. Try each one before you read the solution.

### Warm-up

**Exercise 12.6.** People make 1% errors on a task. Model A has 2% training error and 12% validation error. Model B has 11% and 12%. What is the main problem of each, and what would you try first?

*Solution.* Model A fits the training data almost as well as people do, but it loses 10 points on new data. That is a variance problem: more data, augmentation, stronger regularization, or a check whether the validation data come from another distribution. Model B is already 10 points worse than people on its own training data. That is a bias problem: a larger model, better features, longer training, or less regularization. More data of the same kind would help B very little, because its two errors are already close.

**Exercise 12.7.** The true value at a point is $5$, and the label noise has variance 1. Models trained on three equally likely training sets predict $2$, $4$ and $6$. Find the squared bias, the variance and the expected squared error on a new label.

*Solution.* The mean prediction is $4$, so the squared bias is $(4-5)^2=1$. The variance is $\frac{(2-4)^2+(4-4)^2+(6-4)^2}3=\frac83\approx2.67$. With the noise, the total is $1+2.67+1=4.67$. Check it directly: the mean squared distance from 5 is $\frac{9+1+1}3=3.67$, plus 1 for the noise.

**Exercise 12.8.** For each statement say whether it is true, and correct it if not. (a) A more complex model always has higher variance. (b) The bias can be measured as the training error. (c) More training data reduces the bias. (d) An ensemble that averages independent models of the same kind reduces the variance.

*Solution.* (a) False in general. Beyond the interpolation threshold the variance can fall when the model grows. (b) False. The training error can be low because the model has fitted noise. Bias concerns the *average* prediction over many training sets. (c) Mostly false for a fixed simple model: a straight line does not become curved because we have more points. For methods that adapt to the amount of data, such as nearest neighbours, the bias does fall. (d) True. The average of $K$ independent predictions has the same mean and a variance $K$ times smaller. Real ensembles are correlated and gain less (Chapter 9).

**Exercise 12.9.** A colleague says: "The PAC bound holds with probability 95%, so there is a 95% chance that the error of this trained model is below 7%." What is wrong?

*Solution.* The probability refers to the drawing of the training sample, before we see it. If we repeated the whole experiment many times, the statement would be true in at least 95% of the repetitions. After training, the error of this model is a fixed unknown number. To say how probable its values are, we would need a prior and a Bayesian calculation. The same mistake is made with confidence intervals (Chapter 4).

**Exercise 12.10.** An answer has 100 tokens, each correct independently with probability $p$. Which $p$ gives a 50% chance that the whole answer is right?

*Solution.* $p^{100}=0.5$, so $p=0.5^{0.01}\approx0.993$. An error rate of only 0.7% per token spoils half of the answers.

### Capacity

**Exercise 12.11.** The rule returns 1 inside a rectangle with sides parallel to the axes, and 0 outside. Show that the VC dimension in the plane is 4. What is it in $\mathbb R^d$?

*Solution.* *At least 4.* Take the points $(\pm1,0)$ and $(0,\pm1)$. For any subset, the smallest rectangle around it does not contain any of the other points, because each point is the only extreme one in its direction. So all 16 labelings are possible. *Not 5.* From any five points choose a leftmost, a rightmost, a highest and a lowest one. These are at most four. Label them 1 and the remaining ones 0. A rectangle that contains the chosen points covers their full range in both directions, so it contains the remaining points too. This labeling is impossible. In $\mathbb R^d$ there are $2d$ extreme directions, and the same argument gives $2d$.

**Exercise 12.12.** Count the labelings that intervals can produce on $m$ points of a line. Compare with the Sauer–Shelah bound. Then find the VC dimension of a union of two intervals.

*Solution.* A labeling is either all zeros, or a block of ones from position $i$ to position $j\ge i$. There are $m(m+1)/2$ blocks, so the total is $1+m+\binom m2$. For $d=2$ the Sauer–Shelah bound is $\binom m0+\binom m1+\binom m2$, exactly the same. For $m=10$ both are 56. A union of two intervals can produce at most two blocks of ones. On four points, no labeling has more than two blocks, so all 16 are possible. On five points, $1,0,1,0,1$ has three blocks and is impossible. The dimension is 4.

**Exercise 12.13.** Show that a finite class has VC dimension at most $\log_2|\mathcal H|$. Can the dimension be much smaller?

*Solution.* To shatter $d$ points, the class needs at least $2^d$ different rules, so $2^d\le|\mathcal H|$. Yes, it can be much smaller. A million thresholds on a line have VC dimension 1, while $\log_2 10^6\approx20$.

**Exercise 12.14.** Four classes contain $10$, $10^3$, $10^6$ and $10^{12}$ rules. Their lowest training errors are $0.30$, $0.21$, $0.16$ and $0.13$. Use the SRM price of the chapter with $\delta=0.05$. Which class is chosen for $m=500$, and which for $m=5000$, if the training errors stay the same?

*Solution.* For $m=500$ the prices are $0.077$, $0.106$, $0.137$ and $0.183$. The sums are $0.377$, $0.316$, $0.297$ and $0.313$, so class 3 is chosen. For $m=5000$ all prices are divided by $\sqrt{10}\approx3.16$. The sums are $0.324$, $0.244$, $0.203$ and $0.188$, and now class 4 is chosen. With more data we can afford a richer class.

**Exercise 12.15.** What is the Rademacher complexity of a class with only one function? What is it for the class of all functions with values in $\lbrace-1,1\rbrace$, on distinct points?

*Solution.* With one function $f$ there is nothing to choose, so the complexity is the mean of $\frac1m\sum_i\sigma_if(x_i)$, which is 0. No choice means no overfitting. With all functions we can always select $f(x_i)=\sigma_i$, so the average is 1, the largest possible value. A class that can fit every pattern of random signs gives no guarantee.

**Exercise 12.16.** Parameters lie in the cube $[0,1]^d$. We measure distance by the largest difference in any coordinate. How many points are needed to cover the cube within $\epsilon=0.1$? What does this say about the number of examples?

*Solution.* Each coordinate needs $1/(2\epsilon)=5$ values, so a grid with $5^d$ points is enough. For $d=10$ this is about 9.8 million. The number of points grows exponentially with $d$, but a finite-class bound uses the logarithm, $d\ln5\approx1.61d$. So the number of examples needed grows only in proportion to $d$.

### Algorithms and generalization

**Exercise 12.17.** We estimate the mean of a variable in $[0,1]$ by the average of $m$ observations, and measure the loss $(w-z)^2$. How stable is this algorithm?

*Solution.* Replacing one observation changes the average by at most $1/m$. For $w$ and $z$ in $[0,1]$ the derivative of the loss, $2(w-z)$, has absolute value at most 2. So the loss changes by at most $2/m$, and the expected generalization gap is at most $2/m$. For $m=100$ this is $0.02$.

**Exercise 12.18.** We train two models that were fixed in advance and return the one with the lower error on 100 examples. Bound the expected optimism with mutual information. What if we choose by a coin flip that ignores the data?

*Solution.* The output is one of two names, so $I(S;W)\le\ln2$, and the bound is $\sqrt{\ln2/200}\approx0.059$. A choice that ignores the data has $I(S;W)=0$, so there is no optimism at all. The training error of the chosen model is then an unbiased estimate.

**Exercise 12.19.** Gradient descent for one equation $w_1+2w_2=5$ starts at $(1,1)$. Where does it end? Give the general formula for a start $w_0$.

*Solution.* All updates are multiples of $(1,2)$. At the start the left side is 3, so 2 is missing. A step $c(1,2)$ adds $5c$, so $c=0.4$ and the limit is $(1.4,1.8)$. Check: $1.4+3.6=5$. In general the limit is $w_0+X^+(y-Xw_0)$, the exact solution that is *closest to the start*. For $w_0=0$ this is the one with the smallest norm. This is also a simple picture of fine-tuning: training from pretrained weights finds a solution near them.

**Exercise 12.20.** We predict $f(x)=x^2$ at $x=0$ with $k$ nearest neighbours. The training inputs are $\pm0.1,\pm0.2,\pm0.3,\pm0.4,\pm0.5$, and the noise variance is $0.04$. Compute the squared bias, the variance and their sum for $k=2,4,6,10$.

*Solution.* The bias is the mean of $x_i^2$ over the neighbours, since the true value is 0. The variance is $0.04/k$.

| $k$ | Bias | Squared bias | Variance | Sum |
|---:|---:|---:|---:|---:|
| 2 | 0.010 | 0.0001 | 0.0200 | 0.0201 |
| 4 | 0.025 | 0.0006 | 0.0100 | 0.0106 |
| 6 | 0.047 | 0.0022 | 0.0067 | 0.0088 |
| 10 | 0.110 | 0.0121 | 0.0040 | 0.0161 |

A small $k$ has low bias and high variance, and a large $k$ the reverse. The best value here is 6.

### Double descent

**Exercise 12.21.** Design a small experiment that shows double descent. Then answer the usual follow-up: does it mean that we can stop using weight decay and early stopping?

*Solution.* We use random ReLU features. The first layer is random and fixed, and only the output weights are trained. So the model is linear in its trained weights, and its size is the number of features. There are 100 noisy examples in 5 dimensions, and the target is a smooth function. We compare the smallest-norm fit with a small ridge penalty, and take the median over 20 repetitions, since the mean near the peak is dominated by a few extreme runs.

```python
# Double descent with random ReLU features: only the output weights are trained.
def relu_feature_experiment(n=100, dim=5, widths=(10, 50, 80, 100, 120, 200, 500, 2000), repeats=20, noise=0.5):
    import numpy as np
    def run(seed, width, ridge):
        g = np.random.default_rng(seed)
        beta = g.standard_normal(dim); beta /= np.linalg.norm(beta)
        def data(m):
            X = g.standard_normal((m, dim)); return X, np.sin(X @ beta)
        X, clean = data(n); y = clean + noise * g.standard_normal(n)
        Xt, target = data(1000)                                   # noise-free targets: excess risk
        W = g.standard_normal((dim, width)) / np.sqrt(dim); shift = g.uniform(-1, 1, width)
        F, Ft = (np.maximum(A @ W + shift, 0) / np.sqrt(width) for A in (X, Xt))
        U, s, Vt = np.linalg.svd(F, full_matrices=False)
        keep = s > 1e-10 * s[0]                                   # smallest-norm solution when ridge = 0
        coef = Vt[keep].T @ ((s[keep] / (s[keep]**2 + ridge)) * (U[:, keep].T @ y))
        return np.mean((F @ coef - y)**2), np.mean((Ft @ coef - target)**2)
    print("width  train(0)  test(0)  test(ridge)")
    for width in widths:
        plain = np.array([run(s, width, 0.0) for s in range(repeats)])
        ridge = np.array([run(s, width, 0.3) for s in range(repeats)])
        print(f"{width:5d}  {np.median(plain[:, 0]):8.3f}  {np.median(plain[:, 1]):7.3f}  {np.median(ridge[:, 1]):7.3f}")

relu_feature_experiment()
```

| Width | Training error | Test error, no penalty | Test error, ridge |
|---:|---:|---:|---:|
| 10 | 0.314 | 0.143 | 0.133 |
| 50 | 0.131 | 0.424 | 0.091 |
| 80 | 0.043 | 1.300 | 0.084 |
| 100 | 0.000 | 59.8 | 0.085 |
| 120 | 0.000 | 2.306 | 0.089 |
| 200 | 0.000 | 0.833 | 0.085 |
| 500 | 0.000 | 0.458 | 0.086 |
| 2000 | 0.000 | 0.334 | 0.085 |

For comparison, predicting zero has the error $0.43$. The peak is at width 100, where the training error first becomes zero. Beyond it, the test error falls again, but it does not become as low as at width 10. With the penalty there is no peak, and the result is better at every width. So the answer to the follow-up is no. Double descent describes what happens *without* good regularization. The penalty was chosen here by trying three values, so in a real study it must be tuned on validation data.

**Exercise 12.22.** A linear model with 10,000 features is trained without regularization. When the team increases the training set from 5,000 to 9,500 rows, the test error gets much worse. The new rows have been checked and are fine. What is happening, and what do you propose?

*Solution.* The number of rows has approached the number of features, so the problem has moved to the interpolation threshold. The smallest singular values of the data matrix are close to zero, and the noise is amplified. To confirm this, plot the test error, the norm of the weights and the smallest singular value against the number of rows. All three should be extreme near 10,000. Then add a ridge penalty tuned by cross-validation. The error should again improve with more data. Throwing away rows would hide the problem and waste information.

**Exercise 12.23.** In the least-squares formula, let $\gamma=p/n>1$, and assume $r\le\sigma$, so the signal is not stronger than the noise. Which size $\gamma>1$ is best?

*Solution.* The risk is $r^2(1-1/\gamma)+\sigma^2/(\gamma-1)$. Its derivative is $r^2/\gamma^2-\sigma^2/(\gamma-1)^2$. Since $\gamma-1<\gamma$ and $\sigma\ge r$, the second term is always larger. So the risk falls for all $\gamma>1$ and approaches $r^2$, the risk of predicting zero, from above. With so much noise, no interpolating model is better than predicting nothing.

### Scaling laws

**Exercise 12.24.** Suppose that $\alpha=\beta$ in $L=E+A/N^\alpha+B/D^\beta$. Show that the best number of tokens per parameter does not depend on the budget. Which ratio $B/A$ gives 20 tokens per parameter if $\alpha=\beta=\frac13$?

*Solution.* At the optimum $\alpha A/N^\alpha=\beta B/D^\beta$. With equal exponents this is $(D/N)^\alpha=B/A$, so $D/N=(B/A)^{1/\alpha}$, which does not contain $C$. For $\alpha=\frac13$ and a ratio of 20 we need $B/A=20^{1/3}\approx2.71$. If $\alpha>\beta$, as in the published fit, the ratio $D/N$ grows slowly with the budget.

**Exercise 12.25.** You predicted the loss of a large run from ten small ones. The large run ends with a clearly higher loss than predicted. What do you check?

*Solution.* First the run itself: spikes in the loss, wrong learning rate for this size, a schedule that ended too early, low-precision problems, and failures after restarts. Then the comparison: the same validation data, tokenizer and context length as in the small runs. Then the data: does the large run repeat its data, or use additional sources of lower quality? Then the fit: was the floor estimated from a narrow range, and does a bootstrap interval contain the observed loss? A quick test is to train one medium-sized model with exactly the recipe of the large run. If it lies on the curve, the recipe is fine, and the problem is specific to the large scale. If not, the recipe differs from that of the small runs.

**Exercise 12.26.** Model X has 70 billion parameters and was trained on 1.4 trillion tokens. Model Y has 30 billion and was trained on 6 trillion. Assume that they are equally good. After how many served tokens is Y cheaper in total compute?

*Solution.* Training costs $6ND$: $5.88\cdot10^{23}$ for X and $1.08\cdot10^{24}$ for Y, so Y needs $4.92\cdot10^{23}$ more. Each served token costs $2N$, so Y saves $2\cdot40\cdot10^9=8\cdot10^{10}$ FLOPs per token. The break-even point is $4.92\cdot10^{23}/8\cdot10^{10}\approx6.2\cdot10^{12}$ tokens. A service with 100 billion tokens per day reaches it in about two months. This ignores prefill and decoding differences, memory and latency (Chapter 44).

**Exercise 12.27.** You have $10^{24}$ FLOPs for one final model. Describe how you would spend a part of it on finding a good size.

*Solution.* Reserve a few percent, for example $3\cdot10^{22}$. Choose about 30 combinations of $N$ and $D$ that cover at least two orders of magnitude in compute and lie on both sides of the expected ratio. Without variation of the ratio, the two terms cannot be separated. Use the final data mixture, tokenizer and architecture, tune the learning rate as a function of size, and give each run its own full schedule. Fit the law with a robust loss and bootstrap the recommended $N$. Hold out the largest two or three runs as a test. Include the expected serving cost and the amount of unique data in the decision. Since the optimum is flat, choose within the good range by practical criteria, such as memory per device. Finally, write down the predicted loss with an interval *before* the large run, so that a deviation is noticed early.

### Harder questions

**Exercise 12.28.** Prove that no learner that always returns a rule with zero training error can be uniformly stable with a small constant $\beta_m$ under the zero-one loss, if the labels are arbitrary.

*Solution.* Take a sample in which the input $x$ appears once, with label 0. The learner fits it, so its rule gives $x$ the label 0. Now replace this example by $(x,1)$. The learner fits the new sample and gives $x$ the label 1. The zero-one loss at the point $(x,0)$ has changed from 0 to 1, so $\beta_m=1$. Interpolating learners cannot be explained by uniform stability in the worst case. One needs weaker notions, such as stability on average over the data distribution.

**Exercise 12.29.** Show that sample-wise double descent cannot occur for a Bayesian who knows the true prior and noise level and predicts with the posterior mean. What does this say about regularization?

*Solution.* Let the Bayesian have $n+1$ examples. One option is to ignore the last one and predict as with $n$. The posterior mean has the smallest expected squared error among *all* predictions that use the available data. So its error with $n+1$ examples is at most the error of this option, which is its own error with $n$. More data never hurts on average. For a linear model with independent normal weights of variance $r^2/p$, the posterior mean is ridge regression with penalty $p\sigma^2/r^2$ (Chapter 7). This is the penalty used in the chapter, and it explains why the peak disappeared there. A peak is a sign that the estimator uses its data badly.

**Exercise 12.T1.** A network fits 1,000 random labelings of a fixed set of 1,000 inputs perfectly. What can a bound of VC type say about its generalization, and what remains open?

*Solution.* The experiment shows that the class produces at least 1,000 different labelings of these inputs. Shattering would require all $2^{1000}$, so it is not proved. The experiment is still strong evidence that the class can fit noise at this sample size, and then a bound that depends only on the class will not be useful. If shattering is proved by other means, the lower bound of the chapter shows that *some* distribution on these inputs is hard to learn from this many examples. It does not say that the real task is one of them. Why the network does well on real labels remains open. For this we need arguments about the data and the algorithm.

**Exercise 12.T2.** Why does the stability bound for SGD not explain the generalization of a large network trained for 100 epochs?

*Solution.* The proof uses convexity to show that a step on a shared example does not push the two runs apart. For a nonconvex loss such a step can increase their distance, and the bound then grows quickly with the number of steps. Even in the convex case the bound contains the sum of the step sizes, which is large after 100 epochs. The bound supports short training and small steps. It does not explain why long training to zero error works.

**Exercise 12.T3.** A team fits $L(N,D)$ on runs up to $10^9$ parameters and reports $\alpha=0.31\pm0.01$. What do you ask before the fit is used for a model with $10^{11}$ parameters?

*Solution.* How was the interval computed: from the curvature at one solution, or by a bootstrap with restarts? Are $E$, $A$ and $\alpha$ separately determined by these runs? Usually they are not, as the experiment in the chapter showed. Are the recommended size and the predicted loss stable across refits? Do the fits on small runs predict the largest ones? And are data, tokenizer, architecture and training recipe the same at the target size? An extrapolation by a factor of 100 in size must also be tested by at least one run in between.

## Check the hand calculations

The small examples in this chapter are meant to be done on paper. This script recomputes them, so that a printed number can be trusted.

```python
import numpy as np
from math import comb, exp, log, sqrt
from itertools import product

def same(a, b, tol=6e-3):
    assert np.allclose(a, b, rtol=0, atol=tol), (a, b)

def check_hand_examples():
    # Finite classes, Occam, SRM.
    same([(log(100) + log(20)) / .05, (log(1e4) + log(20)) / .05], [152.02, 244.1], .06)
    same((32000 * log(2) + log(2 / .05)) / (2 * .05**2) / 1e6, 4.4, .05)
    price = lambda size, k, m: sqrt((log(size) + k * log(2) + log(20)) / (2 * m))
    same([e + price(H, k, 1000) for k, (H, e) in enumerate([(10, .2), (1e3, .12), (1e6, .11)], 1)], [.255, .195, .207], 6e-4)
    rows = list(enumerate([(10, .30), (1e3, .21), (1e6, .16), (1e12, .13)], 1))
    same([e + price(H, k, 500) for k, (H, e) in rows], [.377, .316, .297, .313], 6e-4)
    same([e + price(H, k, 5000) for k, (H, e) in rows], [.324, .244, .203, .188], 6e-4)

    # Capacity: brute force over labelings.
    def labelings(points, rules): return len({tuple(r(p) for p in points) for r in rules})
    cuts = np.arange(-.5, 10.6)
    interval = [lambda x, a=a, b=b: a < x < b for a in cuts for b in cuts]
    assert labelings(range(10), interval) == 56 == sum(comb(10, i) for i in range(3))
    two = lambda m: {tuple(a < x < b or c < x < d for x in range(m)) for a, b, c, d in product(np.arange(-.5, m), repeat=4)}
    assert len(two(4)) == 16 and len(two(5)) == 31
    diamond, g = [(1, 0), (-1, 0), (0, 1), (0, -1)], (-1.5, -.5, .5, 1.5)
    boxes = lambda pts: len({tuple(a < x < b and c < y < d for x, y in pts) for a, b, c, d in product(g, repeat=4)})
    assert boxes(diamond) == 16 and boxes(diamond + [(0, 0)]) < 32
    same([2 * e + sqrt((10 * log(1 + 2 / e) + log(20)) / 2e4) for e in (.1, .03, .01, .003, .001)],
         [.241, .108, .073, .064, .065], 6e-4)
    same([5**10 / 1e6, 10 * log(5)], [9.77, 16.1], .02)

    # Stability, PAC-Bayes, information, compression.
    same([2 / (.01 * 1e4), 2 * .1 * 2500 / 500], [.02, 1])
    kl = .5 * (20 * .04 + 3 - 20 + 20 * log(1 / .04)); same(kl, 24.1, .02)
    same(sqrt((24.1 + log(2000 / .05)) / 3998), .093, 6e-4); same(sqrt(log(100 / .05) / 198), .196, 6e-4)
    def best_mean(models, m, p):                                      # exact mean of the best of several accuracies
        cdf = np.cumsum([comb(m, k) * p**k * (1 - p)**(m - k) for k in range(m + 1)])
        return (1 - cdf[:-1]**models).sum() / m
    same([best_mean(8, 4, .5), sqrt(log(8) / 8)], [.838, .51])
    same([best_mean(200, 1000, .5) - .5, sqrt(log(200) / 2000)], [.043, .051], 7e-4)
    same([sqrt((8000 * log(2) + log(20)) / 1.2e5), (log(comb(1000, 10)) + log(20)) / 990], [.215, .057], 7e-4)
    same(sqrt(log(2) / 200), .059, 6e-4)

    # Implicit bias and early stopping.
    X, pinv = np.array([[1., 2]]), np.linalg.pinv([[1., 2]])
    for start, end in (([0, 0], [1, 2]), ([2, -1], [3, 1]), ([1, 1], [1.4, 1.8])):
        w = np.array(start, float)
        for _ in range(200): w -= .1 * X.T @ (X @ w - 5)
        same(w, end); same(w, start + pinv @ (5 - X @ start))
    lam, c = np.array([1, .1, .01]), np.array([1, .3, .01])
    for t, total in ((1, .213), (10, .026), (20, .020), (100, .024), (1000, .030)):
        f = 1 - np.exp(-lam * t); same(((1 - f)**2 * c**2 + .01 * f**2).sum(), total, 6e-4)
    same(1 - np.exp(-lam * 10), [1, .63, .10]); same(lam / (lam + .1), [.91, .50, .09])

    # Double descent: the formula and the tuned ridge penalty.
    risk = lambda n, p: .25 * p / (n - p - 1) if p < n else 1 - n / p + .25 * n / (p - n - 1)
    same([risk(100, p) for p in (20, 50, 80, 95, 105, 120, 200, 400, 1000)],
         [.063, .255, 1.053, 5.938, 6.298, 1.482, .753, .834, .928], 6e-4)
    same([risk(n, 100) for n in (25, 50, 80, 90, 110, 120, 200)], [.834, .755, 1.253, 2.6, 2.778, 1.316, .253], 6e-4)
    gen = np.random.default_rng(1)
    for n, want in ((50, .65), (90, .43), (110, .36), (200, .18)):
        out = []
        for _ in range(200):
            b = gen.standard_normal(100) / 10; A = gen.standard_normal((n, 100)); y = A @ b + .5 * gen.standard_normal(n)
            out.append(((np.linalg.solve(A.T @ A + 25 * np.eye(100), A.T @ y) - b)**2).sum())
        same(np.mean(out), want, .02)

    # Scaling laws.
    same([8**-.08, 1.6 + 8**-.08 * .8, log(2) / log(8), log(3.2 / 2.6) / log(8), 2**(1 / .34)], [.847, 2.278, 1 / 3, .1, 7.7], .02)
    A, B, E, al, be = 406.4, 410.7, 1.69, .34, .28
    loss = lambda N, D: E + A / N**al + B / D**be
    def best(C): N = (al * A / (be * B) * (C / 6)**be)**(1 / (al + be)); return N, C / (6 * N)
    for C, N0, ratio, L0 in ((1e22, 5.2, 63, 2.139), (1e23, 14.6, 78, 2.005), (1e24, 41.3, 98, 1.911), (1e25, 117, 122, 1.845)):
        N, D = best(C); same([N / 1e9, D / N], [N0, ratio], .6); same(loss(N, D), L0, 6e-4)
    N, D = best(1e24); target = loss(N, D)
    same([loss(9.13e10, 1.826e12) - target, loss(2 * N, D / 2) - target, loss(N / 2, 2 * D) - target, loss(10 * N, D / 10) - target],
         [.007, .005, .005, .056], 6e-4)
    sizes = np.geomspace(1.05 * (A / (target - E))**(1 / al), 1e11, 200_000)
    tokens = (B / (target - E - A / sizes**al))**(1 / be)
    for served, N0, ratio, total, fixed in ((1e13, 24, 317, 1.6, 1.8), (1e14, 13, 1800, 4.5, 9.3)):
        cost = 6 * sizes * tokens + 2 * sizes * served; i = cost.argmin()
        same(sizes[i] / 1e9, N0, .5); same(tokens[i] / sizes[i] / ratio, 1, .02); same([cost[i] / 1e24, (1e24 + 2 * N * served) / 1e24], [total, fixed], .06)
    same([.8**20, .9**20, .95**20, .5**.01], [.01, .12, .36, .993]); same(sum(1 / i**2 for i in range(11, 200_000)), .095, 6e-4)
    same([20**(1 / 3), (1.08e24 - 5.88e23) / 8e10 / 1e12], [2.71, 6.15])
    for k, want in ((2, .0201), (4, .0106), (6, .0088), (10, .0161)):
        same(np.mean((np.arange(1, k // 2 + 1) / 10)**2)**2 + .04 / k, want, 6e-5)
    print("small examples: all hand calculations confirmed")

check_hand_examples()
```

## Fundamentals and follow-up

### Validation and model selection

**Fundamentals.** A learner fits training data perfectly and gets 70% on validation. Which quantity estimates performance on a fresh draw from the validation distribution?

**Follow-up.** You tune 200 models on one validation split and report the highest accuracy. Explain why this can overstate performance, then design a better measurement.

### Worked solutions

**Fundamentals.** The validation score is the estimate, assuming the validation set is independent of fitting and representative of the target distribution. The training score measures fit to data the learner already saw.

**Follow-up.** Each validation score combines model quality and sampling noise. Selection favors models with positive noise on this split. Fix the tuning procedure on training and validation data, lock the selected model, then evaluate once on an independent test set. In a nested cross-validation design, selection stays inside each outer training fold and the outer held-out fold measures the selected procedure.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

The CS229 learning-theory notes ([S04](source:S04)) and MIT 6.867 lectures 2, 13, and 14 on generalization and margins ([M02](source:M02), [M13](source:M13), [M14](source:M14)) give the classical results. Shalev-Shwartz and Ben-David, *Understanding Machine Learning: From Theory to Algorithms* (freely available from the authors), is the standard modern text; Mohri, Rostamizadeh, and Talwalkar, *Foundations of Machine Learning*, covers Rademacher complexity and margins. The MIT 18.S997 high-dimensional statistics notes ([B21](source:B21)) and 18.S096 lectures ([B22](source:B22)) treat concentration and random matrices. The MIT 6.7960 lectures on approximation theory and generalization ([B03](source:B03)) and *Understanding Deep Learning*, chapter 20 ([B01](source:B01)), discuss the deep-learning puzzle. Primary sources: Zhang et al. (2017); Belkin et al. (2019); Hastie et al. (2022); Bartlett et al. (2020); Jacot et al. (2018); Chizat et al. (2019); Hardt et al. (2016); Dziugaite and Roy (2017); Kaplan et al. (2020); Hoffmann et al. (2022); Muennighoff et al. (2023); Schaeffer et al. (2023). On stability and information: [Bousquet and Elisseeff (2002)](https://www.jmlr.org/papers/v2/bousquet02a.html); [Xu and Raginsky (2017)](https://arxiv.org/abs/1705.07809). On scaling with serving cost, and on the published coefficients: [Sardana et al. (2024)](https://arxiv.org/abs/2401.00448); [Besiroglu et al. (2024)](https://arxiv.org/abs/2404.10102).
