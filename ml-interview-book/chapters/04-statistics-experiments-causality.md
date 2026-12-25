# Statistics: estimation, testing, experiments, and causality

Two classifiers answer the same 100 questions. Model A gets 80 right and Model B gets 84 right. The difference on this test is four percentage points. Before using it to decide which model to deploy, find out where the answers differ. If B fixed four mistakes and introduced none, the evidence is different from a case where B fixed 14 mistakes and introduced 10. The average difference is the same. The disagreements tell us how much the result varies across questions.

The way we collected the questions matters too. If they came in groups of near-duplicates, a set of 100 may contain much less independent evidence than 100 separately drawn questions. And if we picked the model using this same set, the result can exaggerate its advantage. To interpret a number, we need to say what we wanted to learn and how the observations were obtained.

![The experimental unit follows randomization and dependence, not the number of rows in a data frame.](../diagrams/foundation-cluster-units.svg)

## Estimands, estimators, and their properties

Start by naming the number you want to learn. Suppose you want a classifier's accuracy on tomorrow's user traffic. The **estimand** is the probability of a correct prediction on a randomly selected request from that traffic. You could estimate it by drawing a sample of $n$ representative requests. Let $X_i=1$ if the classifier gets request $i$ right and $X_i=0$ otherwise. Your **estimator** is the rule $\hat\mu=\sum_{i=1}^n X_i/n$. Before sampling, its value is unknown and depends on which requests you draw. Once you evaluate the requests and get 81 correct out of 100, the **estimate** is 0.81. The target probability stays the same if you draw another sample, but your estimate can change. Any function of the observed data is a **statistic**. An estimator is a statistic chosen to answer a particular question about the population.

The bias of $\hat\theta$ is $\mathrm{Bias}(\hat\theta)=\mathbb{E}[\hat\theta]-\theta$, and its mean squared error decomposes as

```math
\mathbb{E}[(\hat\theta-\theta)^2]=\mathrm{Var}(\hat\theta)+\mathrm{Bias}(\hat\theta)^2.
```

To see this, add and subtract $\mathbb{E}\hat\theta$: $\mathbb{E}[(\hat\theta-\mathbb{E}\hat\theta+\mathbb{E}\hat\theta-\theta)^2]$ expands into the variance, the squared bias, and a cross term $2(\mathbb{E}\hat\theta-\theta)\mathbb{E}[\hat\theta-\mathbb{E}\hat\theta]=0$. An unbiased estimator is not automatically good; accepting some bias to reduce variance can lower the MSE, which is the logic of shrinkage, ridge regression, and regularization in general.

### Why sample variance divides by one less than the sample size

Let $X_1,\ldots,X_n$ be independent observations from the same distribution, with mean $\mu$ and finite variance $\sigma^2$. Assume $n\ge2$. The sample mean is $\bar X=(X_1+\cdots+X_n)/n$. If we knew $\mu$, the average of $(X_i-\mu)^2$ would have expectation $\sigma^2$. Usually we estimate the center using the same sample. That brings it closer to the observations, as the following calculation shows.

Write $X_i-\mu=(X_i-\bar X)+(\bar X-\mu)$. Square this and sum over $i$. The cross term is $2(\bar X-\mu)\sum_i(X_i-\bar X)=0$, since the deviations from the sample mean sum to zero. This gives

```math
\sum_{i=1}^{n}(X_i-\mu)^2=\sum_{i=1}^{n}(X_i-\bar X)^2+n(\bar X-\mu)^2.
```

The left side has expectation $n\sigma^2$. The variance of $\bar X$ is $\sigma^2/n$: independence removes the covariances, the variances of the $n$ observations add, and division by $n$ scales that sum of variances by $1/n^2$. Since $\bar X$ has mean $\mu$, the last term has expectation $n\cdot\sigma^2/n=\sigma^2$. So the middle sum has expectation $(n-1)\sigma^2$. Dividing it by $n-1$ gives an unbiased estimate of the population variance. For example, with observations 2 and 4, the sample mean is 3, the squared deviations sum to 2, and the sample variance is $2/(2-1)=2$.

An estimator is consistent if $\hat\theta_n\to\theta$ in probability as $n\to\infty$. Consistency and unbiasedness are different properties: the variance estimator with divisor $n$ is biased but consistent, and an estimator that ignores all but the first observation is unbiased but inconsistent. Efficiency compares an estimator's variance with the Cramér-Rao bound below.

## Maximum likelihood

### Definition and examples

Suppose a model uses an unknown parameter $\theta$ to describe an observation. Write $p(x\mid\theta)$ for the probability of $x$ if the observations are discrete, or its density if they are continuous. After observing the values $x_1,\ldots,x_n$, treat them as fixed and ask which candidate $\theta$ gives the observations the largest joint probability or density. The function of $\theta$ used for that comparison is the **likelihood**. If the observations are independent under the model, it is the product $L(\theta)=\prod_{i=1}^{n}p(x_i\mid\theta)$. With dependent data, use the relevant joint model. A likelihood assigns relative support to parameter values. A probability distribution over the parameters requires an additional construction, such as a prior and Bayes' rule.

For positive likelihood, taking the natural logarithm preserves the ordering of parameter values and changes the product to the sum $\ell(\theta)=\sum_i\log p(x_i\mid\theta)$. Adding these terms also avoids storing an extremely small product. For an impossible observation under a candidate parameter, the log likelihood is $-\infty$.

**A coin with an unknown probability of heads.** Let $p$ be the chance of heads. Write each result as $x_i=1$ for heads or $x_i=0$ for tails, and let $S=\sum_i x_i$. Each heads observation contributes $p$ to the product, and each tails contributes $1-p$. For $0< p<1$ the log likelihood is

```math
\ell(p)=S\log p+(n-S)\log(1-p).
```

If both outcomes occurred, setting its derivative to zero gives $S/p-(n-S)/(1-p)=0$. Multiplying by $p(1-p)$ gives $S(1-p)=(n-S)p$, and collecting the terms in $p$ gives $S=np$. The second derivative is $-S/p^2-(n-S)/(1-p)^2<0$, so $S/n$ is the unique maximum. If every result is tails the likelihood is $(1-p)^n$, maximized at zero. If every result is heads it is $p^n$, maximized at one. Those cases are handled directly at the boundary.

**A Gaussian model with unknown mean and variance.** Let the mean be $\mu$ and put $v=\sigma^2>0$ for the variance. For one observation, the log of the normal density is $-\tfrac12\log(2\pi v)-(x-\mu)^2/(2v)$. Summing gives

```math
\ell(\mu,v)=-\frac n2\log(2\pi v)-\frac{1}{2v}\sum_{i=1}^{n}(x_i-\mu)^2.
```

At any fixed $v>0$, maximizing over $\mu$ is the same as minimizing the sum of squared deviations. Its derivative is $2\sum_i(\mu-x_i)=2n(\mu-\bar x)$, with positive second derivative $2n$. Hence the maximizing mean is $\bar x$ for every $v$. Define $Q=\sum_i(x_i-\bar x)^2$. The derivative of the remaining function of $v$ is $-n/(2v)+Q/(2v^2)=(Q-nv)/(2v^2)$. When $Q>0$, it is positive below $Q/n$ and negative above it, so the maximum occurs at $v=Q/n$. When all observations coincide, $Q=0$ and the likelihood grows without bound as $v$ decreases to zero. There is then no maximizing variance within the model $v>0$.
### Check a Bernoulli likelihood at both endpoints

If seven of ten recorded outcomes are heads, the fitted heads probability is $7/10$. For the observed ordered sequence, the likelihood at $p=0.7$ is $0.7^7(1-0.7)^3$. If the data are reported only as the count seven, multiply by $\binom{10}{7}$ to account for all orders. That factor is constant in $p$, so it leaves the maximum unchanged.

A direct expression such as $S\log p+(n-S)\log(1-p)$ needs care at zero and one. For no heads, the first term represents an empty sum and contributes zero, even at $p=0$. A parameter that makes any observed outcome impossible instead has log likelihood $-\infty$. The lab tests those two facts. With no observations at all, every $p$ has likelihood one and there is no unique fit.

```python
from math import inf, log, log1p

def bernoulli_log_likelihood(heads, trials, probability):
    if not 0 <= heads <= trials or not 0 <= probability <= 1:
        raise ValueError("invalid count or probability")
    tails = trials - heads
    if (heads and probability == 0) or (tails and probability == 1):
        return -inf
    return ((heads * log(probability) if heads else 0.0)
            + (tails * log1p(-probability) if tails else 0.0))

grid = [i / 100 for i in range(101)]
assert max(grid, key=lambda p: bernoulli_log_likelihood(7, 10, p)) == 0.7
assert bernoulli_log_likelihood(0, 10, 0) == 0.0
assert bernoulli_log_likelihood(10, 10, 1) == 0.0
assert bernoulli_log_likelihood(7, 10, 0) == -inf
assert bernoulli_log_likelihood(7, 10, 1) == -inf
assert bernoulli_log_likelihood(0, 0, 0) == bernoulli_log_likelihood(0, 0, 1) == 0.0
```

### Loss functions are noise models

Suppose a model predicts $f_\theta(x)$ for an input $x$, and the observed target is $y=f_\theta(x)+\epsilon$, where $\epsilon$ is random noise. If we pick a distribution for the noise, each observation has a likelihood, and the negative log-likelihood of the data is a loss function. Training by minimizing that loss is maximum likelihood. Different noise distributions therefore give different losses. The reverse also holds: choosing a loss quietly chooses a noise model and, as we will see, a summary of the conditional distribution of $y$ that the model learns.

**Gaussian noise gives squared error.** With $\epsilon\sim\mathcal{N}(0,\sigma^2)$, the density of $y$ given $x$ is the normal density centered at $f_\theta(x)$. Its negative logarithm is

```math
-\log p(y\mid x,\theta)=\frac{(y-f_\theta(x))^2}{2\sigma^2}+\frac12\log(2\pi\sigma^2).
```

With $\sigma$ fixed, the second term does not depend on $\theta$, and the first is the squared error divided by a constant. Maximum likelihood is therefore least squares.

**Laplace noise gives absolute error.** The Laplace density with scale $b>0$ is $p(\epsilon)=e^{-|\epsilon|/b}/(2b)$. Its negative logarithm is $|y-f_\theta(x)|/b+\log(2b)$, so maximum likelihood minimizes the sum of absolute errors.

**Which summary each loss estimates.** Forget the input for a moment and ask which single number $c$ minimizes the expected loss for a random target $Y$. For squared error, $\mathbb E[(Y-c)^2]=\mathrm{Var}(Y)+(\mathbb E Y-c)^2$, by the same add-and-subtract step used for the mean squared error above. It is smallest at $c=\mathbb E Y$, the mean. For absolute error, consider how $\mathbb E|Y-c|$ changes when $c$ increases by a small amount $h>0$, for a continuous $Y$. Each value below $c$ gets $h$ farther away and each value above $c$ gets $h$ closer. The expected change is about $h[P(Y< c)-P(Y>c)]$. The loss decreases while more than half of the probability lies above $c$ and increases once more than half lies below. It is smallest where the two halves balance, at a median. A model trained with squared error therefore learns the conditional mean of $y$ given $x$, and one trained with absolute error learns a conditional median.

A four-point example shows the difference. The targets $1,2,3,100$ have mean $26.5$ and median $2.5$. One large value moves the mean by about 24, and it moves the median not at all, because the median depends only on which side of $c$ each point lies. This is why absolute error is called robust to outliers. It is not automatically better: if the business cares about total revenue, the mean is the quantity of interest, and a median prediction systematically understates a right-skewed total.

**Quantiles.** The pinball loss for a level $\tau$ between 0 and 1 is $\rho_\tau(r)=\tau r$ for a residual $r=y-c\ge0$ and $(\tau-1)r$ for $r< 0$. It charges under-predictions at rate $\tau$ and over-predictions at rate $1-\tau$. Repeating the argument above, increasing $c$ by $h$ changes the expected loss by about $h[(1-\tau)P(Y< c)-\tau P(Y>c)]=h[P(Y< c)-\tau]$ for a continuous $Y$. It is zero where $P(Y< c)=\tau$, the $\tau$-quantile. At $\tau=0.5$ the pinball loss is half the absolute error. It corresponds to an asymmetric Laplace likelihood, and it is the loss used to predict, for example, a 90th-percentile delivery time.

**Classification and learned noise.** With a binary output modelled as $p(y=1\mid x)=\sigma(f_\theta(x))$, where $\sigma$ is the logistic function, each observation has Bernoulli likelihood $p^{y}(1-p)^{1-y}$. Its negative logarithm, $-y\log p-(1-y)\log(1-p)$, is binary cross-entropy. A categorical output with softmax probabilities gives softmax cross-entropy in the same way. If the model also predicts the noise scale $\sigma(x)$, the Gaussian negative log-likelihood becomes $\frac{(y-\mu(x))^2}{2\sigma(x)^2}+\log\sigma(x)$, up to a constant. The first term rewards a large predicted scale where errors are large. The second term penalizes claiming large uncertainty everywhere. Together they learn noise that varies with the input, called heteroscedastic noise.

Choosing between mean squared and mean absolute error is therefore choosing between assumptions about the noise, and between estimating a mean and a median.

**Practice.** (a) A delivery-time model is trained with absolute error. Its predictions are compared with the average observed delivery time in each region and found to be too low everywhere. Is this a bug? (b) Which loss should a model use to predict the time by which 95 percent of orders arrive?

**Solution.** (a) Not necessarily. Absolute error targets the conditional median, and delivery times are right-skewed, so the median lies below the mean. If the business needs the average, train with squared error or predict the full distribution. (b) The pinball loss at $\tau=0.95$. Its minimizer is the 0.95 quantile of the conditional distribution.

The check minimizes each loss over a fine grid of constants. It recovers the mean and the median of the four targets, and the 0.9 quantile of a skewed sample.

```python
import numpy as np

def p4_best_constant(values, loss, grid):
    risks = [np.mean(loss(values - c)) for c in grid]
    return grid[int(np.argmin(risks))]

p4_targets = np.array([1., 2., 3., 100.])
p4_grid = np.linspace(0, 110, 110001)
assert np.isclose(p4_best_constant(p4_targets, np.square, p4_grid), 26.5)
p4_abs_best = p4_best_constant(p4_targets, np.abs, p4_grid)
assert 2 <= p4_abs_best <= 3        # every point between the middle two values is a median

def p4_pinball(tau):
    return lambda r: np.where(r >= 0, tau * r, (tau - 1) * r)

p4_skewed = np.random.default_rng(41).exponential(1.0, 20001)
p4_q90 = p4_best_constant(p4_skewed, p4_pinball(0.9), np.linspace(0, 6, 6001))
assert abs(p4_q90 - np.quantile(p4_skewed, 0.9)) < 2e-3
print("squared error -> mean 26.5; absolute error -> a median in [2, 3]; pinball 0.9 -> quantile", round(p4_q90, 3))
```

### Asymptotics and the delta method

Suppose $X_1,\ldots,X_n$ are independent draws from a model $`p_{\theta^*}`$, and write $\ell_n(\theta)=\sum_i\log p_\theta(X_i)$ for their log-likelihood. The score for observation $i$ is $u_i(\theta)=\nabla_\theta\log p_\theta(X_i)$. For a regular model, $`u_i(\theta^*)`$ has mean zero and covariance $`F(\theta^*)`$, the per-observation Fisher information. The mean is zero because $\mathbb E_\theta[u_i(\theta)]=\int\nabla_\theta p_\theta(x)\thinspace dx=\nabla_\theta 1=0$. This requires a fixed support and enough regularity to exchange differentiation and integration.

Here is the local argument for the asymptotic distribution. Assume the maximum-likelihood estimate $\hat\theta_n$ is consistent and eventually lies in the interior, that the average log-likelihood Hessian near $`\theta^*`$ converges to $`-F(\theta^*)`$, and that $`F(\theta^*)`$ is invertible. These are assumptions about the model and the data. A stationary point alone does not establish them. Expanding the total score along the segment from $`\theta^*`$ to the estimate gives

```math
0=\nabla\ell_n(\hat\theta_n)=\sum_i u_i(\theta^*)+H_n(\hat\theta_n-\theta^*),
\qquad H_n=\int_0^1\nabla^2\ell_n\big(\theta^*+t(\hat\theta_n-\theta^*)\big)\,dt.
```

Solving this equation for the scaled error gives

```math
\sqrt n(\hat\theta_n-\theta^*)
=\left(-H_n/n\right)^{-1}\frac{1}{\sqrt n}\sum_i u_i(\theta^*).
```

The central limit theorem makes the scaled score sum converge in distribution to a mean-zero normal with covariance $F$. The factor before it converges to $F^{-1}$. Multiplying a mean-zero vector of covariance $F$ by $F^{-1}$ gives covariance $F^{-1}F(F^{-1})^\top=F^{-1}$, since $F$ is symmetric. The asymptotic distribution of the unscaled estimator therefore has covariance approximately $F^{-1}/n$. In practice, one estimate of that covariance is the inverse of the negative total Hessian evaluated at the estimate.

If the data law is outside the model class and a regular interior maximizer $\theta^\dagger$ of the expected log-likelihood exists, use that parameter in the expansion. Write $A=-\mathbb E[\nabla^2\log p_{\theta^\dagger}(X)]$ for the curvature and $J=\mathop{\mathrm{Cov}}\nolimits (\nabla_\theta\log p_{\theta^\dagger}(X))$ for the variability of the score under the actual data law. The expectation and covariance now use the same actual data law. The curvature and score covariance can differ. The scaled error then has covariance $A^{-1}J(A^{-1})^\top$, called the sandwich covariance because $J$ appears between the two inverse curvature factors.

The delta method transfers asymptotic normality through a smooth function: if $\sqrt n(\hat\theta-\theta)\Rightarrow\mathcal{N}(0,\sigma^2)$ and $g$ is differentiable with $g'(\theta)\neq0$, then $\sqrt n(g(\hat\theta)-g(\theta))\Rightarrow\mathcal{N}(0,g'(\theta)^2\sigma^2)$. It follows from the linearization $g(\hat\theta)\approx g(\theta)+g'(\theta)(\hat\theta-\theta)$. For example, the standard error of a log-odds estimate $\log\frac{\hat p}{1-\hat p}$ is approximately $\frac{1}{\sqrt{np(1-p)}}$, because $g'(p)=\frac{1}{p(1-p)}$ and $\mathrm{Var}(\hat p)=p(1-p)/n$.

**A worked delta-method calculation.** Of 400 independent users, 80 convert, so $\hat p=0.2$. The standard error of $\hat p$ is $\sqrt{0.2\cdot0.8/400}=0.02$. A logistic model reports effects on the log-odds scale, so we want the uncertainty of $g(\hat p)=\log(\hat p/(1-\hat p))=\log 0.25\approx-1.386$. The derivative is $g'(p)=1/p+1/(1-p)=1/(p(1-p))$, which equals $6.25$ at $p=0.2$. Near $p$, the log-odds change by about $6.25$ times any small change in the proportion, so its standard error is about $6.25\cdot0.02=0.125$, the same as $1/\sqrt{400\cdot0.16}$. An approximate 95 percent interval for the log-odds is $-1.386\pm1.96\cdot0.125$, or $[-1.631,-1.141]$. Applying the inverse function $e^{u}/(1+e^{u})$ to both ends gives $[0.164,0.242]$ for the proportion. That interval is not symmetric about $0.2$, which is often an advantage near zero or one. The linearization is poor when $g'$ changes quickly over the range of plausible values, for example when $\hat p$ is within a few standard errors of zero.

### The method of moments

Maximum likelihood is not the only general recipe. The **method of moments** matches population moments with sample moments. If the model says $\mathbb E[X]=m(\theta)$, solve $m(\hat\theta)=\bar x$; with more parameters, add equations for $\mathbb E[X^2]$ and higher moments. The answer is usually easy to compute and consistent, because sample moments converge to population moments.

For independent draws from the uniform distribution on $[0,\theta]$, the mean is $\theta/2$, so the moment estimator is $\hat\theta_{\mathrm{MM}}=2\bar x$. It is unbiased, with variance $4\cdot\frac{\theta^2}{12}\cdot\frac1n=\frac{\theta^2}{3n}$. It can also be impossible. For the observations $1,2,9$ it gives $2\cdot4=8$, although an observation of 9 proves $\theta\ge9$. The likelihood is $\theta^{-n}$ for $\theta$ at least the largest observation and zero below it. Maximum likelihood therefore picks the largest observation, 9, and never contradicts the data. Its mean squared error is $2\theta^2/((n+1)(n+2))$, which for $n=10$ is $0.0152\theta^2$ against $0.0333\theta^2$ for the moment estimator. The moment estimator ignores the information carried by the largest observation. Moment estimators remain useful as starting points for numerical likelihood maximization, and for models whose likelihood is hard to write down.

**Practice.** Taxis in a city are numbered $1,\ldots,N$. You see taxis numbered 14, 61 and 37. Give the moment estimate of $N$ and the maximum-likelihood estimate, and say which one you would report.

**Solution.** Treat each observed number as uniform on $1,\ldots,N$, ignoring repeats. The mean is $(N+1)/2$. The sample mean is $112/3\approx37.3$, so the moment estimate is $2\cdot37.3-1\approx73.7$. The likelihood is $N^{-3}$ for $N\ge61$ and zero below, so the maximum-likelihood estimate is 61. It is biased low, because the largest observed number is usually below $N$. The standard unbiased correction for this problem is $m(1+1/k)-1$ for largest number $m$ and $k$ observations, here $61\cdot4/3-1\approx80.3$. With only three observations, report a range rather than a single number.

The check reproduces the delta-method interval, compares the two uniform estimators by simulation, and computes the taxi estimates.

```python
import math
import numpy as np

p4_logit = math.log(0.2 / 0.8)
p4_logit_se = (1 / (0.2 * 0.8)) * math.sqrt(0.2 * 0.8 / 400)
assert math.isclose(p4_logit_se, 0.125)
p4_expit = lambda u: math.exp(u) / (1 + math.exp(u))
p4_interval = [round(p4_expit(p4_logit + s * 1.96 * p4_logit_se), 3) for s in (-1, 1)]
assert p4_interval == [0.164, 0.242]

p4_draws = np.random.default_rng(42).uniform(0, 1, (200000, 10))     # theta = 1, n = 10
p4_mse_mm = np.mean((2 * p4_draws.mean(1) - 1) ** 2)
p4_mse_ml = np.mean((p4_draws.max(1) - 1) ** 2)
assert abs(p4_mse_mm - 1 / 30) < 1e-3 and abs(p4_mse_ml - 2 / 132) < 5e-4
assert 2 * np.mean([1, 2, 9]) == 8 < 9                               # the moment estimate contradicts the data

p4_taxis = [14, 61, 37]
print("taxi estimates: moments", round(2 * np.mean(p4_taxis) - 1, 1),
      "maximum likelihood", max(p4_taxis), "unbiased", round(max(p4_taxis) * (1 + 1 / 3) - 1, 1))
```

### The Cramér-Rao bound

Let $X=(X_1,\ldots,X_n)$ be independent identically distributed observations, and let $T(X)$ be a finite-variance unbiased estimator of a scalar parameter $\theta$. Its mean is $\theta$ for every parameter in an open interval. Write $p_\theta(X)$ for the joint density or mass function and $S(X)=\partial_\theta\log p_\theta(X)$ for the joint score. Assume a fixed support, finite positive Fisher information, and sufficient integrability to differentiate expectations. Then

```math
1=\frac{d}{d\theta}\mathbb E_\theta[T(X)]
  =\int T(x)\frac{\partial}{\partial\theta}p_\theta(x)\,dx
  =\mathbb E_\theta[T(X)S(X)].
```

The score has mean zero, so this is $\mathop{\mathrm{Cov}}\nolimits _\theta(T,S)$. Independence means the individual scores add without covariance terms, giving $\mathop{\mathrm{Var}}\nolimits _\theta(S)=nF(\theta)$, where $F(\theta)$ is the variance of one score. Cauchy–Schwarz bounds the square of a covariance by the product of the variances. It gives

```math
1=\mathop{\mathrm{Cov}}\nolimits _\theta(T,S)^2\le
\mathop{\mathrm{Var}}\nolimits _\theta(T)\,nF(\theta),
\qquad
\mathop{\mathrm{Var}}\nolimits _\theta(T)\ge\frac{1}{nF(\theta)}.
```

For a vector parameter and an unbiased vector estimator, differentiating each component's expected value with respect to each parameter gives $\mathop{\mathrm{Cov}}\nolimits (T,S)=I$. Put $B=\mathop{\mathrm{Cov}}\nolimits (S)=nF$ and assume $B$ is invertible. Expanding the covariance of $T-B^{-1}S$ gives $\mathop{\mathrm{Cov}}\nolimits (T)-B^{-1}$. Every covariance matrix is positive semidefinite because its quadratic form in a direction is the variance of the projection in that direction. This proves $\mathop{\mathrm{Cov}}\nolimits (T)\succeq(nF)^{-1}$, meaning that the covariance on the left has at least as large a quadratic form in every direction.

**Worked example.** For one Bernoulli outcome $X\in\lbrace0,1\rbrace$ with success probability $0< p<1$, the log-likelihood is $X\log p+(1-X)\log(1-p)$. Its derivative is $X/p-(1-X)/(1-p)=(X-p)/(p(1-p))$. Since $\mathop{\mathrm{Var}}\nolimits (X)=p(1-p)$, the score variance is $1/(p(1-p))$. The sample proportion is unbiased and has variance $p(1-p)/n$, exactly the bound. The proof uses unbiasedness and fixed support. If the mean of an estimator has derivative other than one, the left-hand side of the covariance argument changes. If the support moves with the parameter, as with a uniform distribution on $[0,\theta]$, even exchanging the derivative and integral requires accounting for that moving boundary.

### Sufficiency

A statistic $T(X)$ is sufficient for $\theta$ when, given $T$, the rest of the sample carries no information about $\theta$. The factorization theorem gives a test: $T$ is sufficient if and only if $p(x\mid\theta)=g(T(x),\theta)h(x)$. For Bernoulli data, $p(x\mid p)=p^{S}(1-p)^{n-S}$ depends on the data only through $S$, so the number of successes is sufficient and the order of outcomes is irrelevant to inference about $p$. In an exponential family, the sum of the sufficient statistics $\sum_iT(x_i)$ is sufficient, which is why moment matching recovers the maximum-likelihood estimate.

## Bayesian estimation

### Posterior, MAP, and posterior predictive

Let $D$ be the observed data and $\theta$ the unknown parameter. The prior $p(\theta)$ describes which values were plausible before we collected $D$. The likelihood $p(D\mid\theta)$ says how well each such value predicts the observed data. Multiplying them and dividing by $\int p(D\mid t)p(t)\thinspace dt$ gives the posterior density $p(\theta\mid D)$ for a continuous parameter. For a discrete parameter use a sum over possible values instead. The denominator is the same for every candidate $\theta$, so the value with the largest posterior density also maximizes the numerator. The negative logarithm turns that maximization into a minimization. The maximum a posteriori (MAP) estimate is therefore

```math
\hat\theta_{\mathrm{MAP}}=\arg\min_\theta\big[-\log p(D\mid\theta)-\log p(\theta)\big],
```

so the prior acts as a regularizer. A Gaussian prior $\theta\sim\mathcal{N}(0,\tau^2I)$ contributes $\frac{1}{2\tau^2}\Vert\theta\Vert^2$, an $\ell_2$ penalty with strength $\lambda=1/(2\tau^2)$ relative to the log-likelihood. A Laplace prior $p(\theta_i)\propto e^{-|\theta_i|/b}$ contributes $\frac1b\Vert\theta\Vert_1$. The Gaussian prior corresponds to an L2 penalty in this summed-log-likelihood objective, and the independent Laplace prior corresponds to the L1 penalty used by the lasso. The numerical penalty coefficient changes if the training objective averages rather than sums the log likelihood. A decoupled optimizer update such as AdamW also needs its own interpretation.

Full Bayesian inference keeps the entire posterior and predicts by averaging over it:

```math
p(y^\ast\mid x^\ast,D)=\int p(y^\ast\mid x^\ast,\theta)\thinspace p(\theta\mid D)\thinspace d\theta.
```

The posterior predictive accounts for parameter uncertainty that a point estimate ignores, which matters most with little data or far from the training distribution. For neural networks the integral is intractable, and Chapter 55 covers approximations such as Laplace's method, variational inference, MC dropout, and deep ensembles.

MAP is not invariant to reparameterization, while the posterior mean and posterior predictive are coherent probability statements given the model. The reason is that a density, unlike a probability, changes when the variable is transformed. Take a posterior for a probability $p$ proportional to $p^2(1-p)$, the Beta(3,2) shape. Setting the derivative of $2\log p+\log(1-p)$ to zero gives the mode $p=2/3$. Now describe the same belief by the log-odds $u=\log(p/(1-p))$. Since $dp/du=p(1-p)$, the density of $u$ is the density of $p$ multiplied by $p(1-p)$, which is proportional to $p^3(1-p)^2$. Its maximum is at $p=3/5$. The "most probable value" is $2/3$ on one scale and $3/5$ on the other, although both describe one posterior. Probabilities of intervals, means of the predicted outcome and posterior predictive probabilities do not change with the scale chosen.

### Conjugate updates

A prior is conjugate to a likelihood when the posterior is in the same family. With a Beta($\alpha,\beta$) prior on a Bernoulli probability and $s$ successes and $f$ failures,

```math
p(p\mid D)\propto p^{s}(1-p)^{f}\cdot p^{\alpha-1}(1-p)^{\beta-1}=p^{\alpha+s-1}(1-p)^{\beta+f-1},
```

a Beta($\alpha+s,\beta+f$). The posterior mean $\frac{\alpha+s}{\alpha+\beta+s+f}$ is a weighted average of the prior mean and the observed frequency, with the prior acting as $\alpha+\beta$ pseudo-observations. Laplace's rule of succession, $\frac{s+1}{n+2}$, is the uniform prior $\alpha=\beta=1$. For a Gaussian example, suppose $n$ independent observations have an unknown mean $\mu$ and known variance $\sigma^2$. The prior for $\mu$ is normal with mean $\mu_0$ and variance $\tau_0^2$. Call an inverse variance a **precision**. Write $a=1/\tau_0^2$ for the prior precision and $b=n/\sigma^2$ for the precision of the sample mean $\bar x$. Terms of the negative log posterior that depend on $\mu$ are

```math
\frac a2(\mu-\mu_0)^2+\frac b2(\mu-\bar x)^2.
```

The second term comes from writing $\sum_i(x_i-\mu)^2$ as the sum of squared deviations about $\bar x$ plus $n(\bar x-\mu)^2$. Expand the displayed quadratic. Its coefficient of $\mu^2$ is $(a+b)/2$, and the coefficient of $\mu$ is $-(a\mu_0+b\bar x)$. Thus it is $(a+b)(\mu-m)^2/2$ plus a constant, where $m=(a\mu_0+b\bar x)/(a+b)$. This is a Gaussian posterior with mean $m$ and variance $1/(a+b)$. The likelihood's weight grows with $n/\sigma^2$, so both sample size and observation noise determine how far the posterior moves from the prior. For example, a prior mean of 10 with variance 4 and four observations with mean 12 and variance parameter 4 give $a=1/4$, $b=1$, posterior mean 11.6, and posterior variance 0.8.

### Credible intervals and posterior predictive checks

A 95% credible interval contains 95% of the posterior probability. Given the model and prior, it supports the statement "the parameter lies in this interval with probability 0.95", which a frequentist confidence interval does not. It does not by itself guarantee frequentist coverage. A posterior predictive check simulates replicated data from the fitted model, $y^{\mathrm{rep}}\sim p(y\mid\theta)$ with $\theta\sim p(\theta\mid D)$, and compares statistics of the replicates with those of the observed data. A model that cannot reproduce basic features of the data, such as its variance, tail behaviour, or proportion of zeros, can yield a precise posterior that is precisely wrong.

**Practice.** A model treats eight consecutive outcomes as independent Bernoulli draws with a shared probability $p$. The observations are $1,1,1,1,0,0,0,0$. The posterior for $p$ describes the overall success rate. How could you check whether the model explains the ordering?

**Solution.** Compare replicated sequences with four successes, so the overall rate cannot account for differences in order. Given $p$, every such sequence has probability $p^4(1-p)^4$. Conditioning on four successes thus makes all $\binom84=70$ arrangements equally likely. The same applies after averaging over any posterior for $p$ that assigns positive probability to a four-success replicate. The observed sequence changes state only once. Of the 70 arrangements, only the one with all successes first and the one with all failures first have one change. The conditional predictive probability for at most one change is $2/70\approx0.029$. That gives a reason to check for drift or serial dependence. A comfortable fit to the total count can coexist with a poor fit to the order.

## Confidence intervals and the bootstrap

### Normal and $t$ intervals

If $\hat\mu$ is approximately $\mathcal{N}(\mu,\mathrm{SE}^2)$, then $\hat\mu\pm z_{1-\alpha/2}\thinspace \mathrm{SE}$ is an approximate $1-\alpha$ confidence interval, with $z_{0.975}\approx1.96$. For a mean, $\mathrm{SE}=s/\sqrt n$ with $s$ the sample standard deviation. For an accuracy $\hat p$ on $n$ independent examples, $\mathrm{SE}=\sqrt{\hat p(1-\hat p)/n}$; at $\hat p=0.8$ and $n=1000$ this is $\sqrt{0.16/1000}\approx0.0126$, so the 95% interval is about $\pm2.5$ percentage points. Distinguishing two models that differ by one point on such a test set requires either far more data or a paired analysis.

For independent Gaussian observations with unknown positive variance $\sigma^2$, estimate the variance using $s^2=\sum_i(X_i-\bar X)^2/(n-1)$, with $n\ge2$. The centered sample mean divided by its true standard deviation, $Z=(\bar X-\mu)/(\sigma/\sqrt n)$, is standard normal. To see where the estimated denominator comes from, take the normalized observation vector with entries $(X_i-\mu)/\sigma$. Choose an orthonormal basis whose first direction is the all-ones vector divided by $\sqrt n$. The coordinate along that direction is $Z$. The remaining $n-1$ coordinates describe deviations from the sample mean. An orthogonal change of basis preserves the standard Gaussian density, which is proportional to the exponential of minus half the squared length. The new coordinates are therefore again independent standard normals. The sum of squares of the last $n-1$ coordinates is $V=(n-1)s^2/\sigma^2$. A sum of squares of $n-1$ independent standard normals is called a chi-square variable with $n-1$ degrees of freedom.

Since $Z$ is independent of those residual coordinates, it is independent of $V$. Substituting these two quantities gives $(\bar X-\mu)/(s/\sqrt n)=Z/\sqrt{V/(n-1)}$. This ratio defines Student's $t$ distribution with $n-1$ degrees of freedom. Its two-sided 95% critical value is about 4.30 at two degrees of freedom, 2.78 at four, and approaches 1.96 as the degrees of freedom increase. An interval from three independent approximately Gaussian training runs can therefore be much wider than one calculated with 1.96. For a binary proportion near zero or one, the normal interval can extend past the possible range or falsely report zero uncertainty when every outcome agrees. The Wilson interval instead inverts a proportion test and keeps the bounds inside $[0,1]$.

**Interpretation.** A 95% confidence procedure produces intervals that contain the fixed true parameter in 95% of repeated samples. After a specific interval is computed, the frequentist framework assigns it no probability of containing the parameter; it either does or does not. The width scales like $\sigma/\sqrt n$, so precision can be bought with more data, but also with lower measurement variance, pairing, and stratification.

A confidence interval estimates a parameter such as a mean. A prediction interval covers a future observation and must include the observation's own variability: for an independent future draw from the same Gaussian population, the exact 95 percent interval is $\bar x\pm t_{0.975,n-1}s\sqrt{1+1/n}$, which does not shrink to zero width as $n$ grows. Mean latency can be known very precisely while individual requests remain highly variable.

### Deriving and using the Wilson interval

Suppose $n$ independent trials share an unknown success probability $p$. Their observed fraction is $\hat p$. To test a candidate value $p_0$ in $(0,1)$, use the standard error under that value, $\sqrt{p_0(1-p_0)/n}$. An approximate two-sided score test accepts $p_0$ when

```math
|\hat p-p_0|\le z\sqrt{p_0(1-p_0)/n},
```

where $z$ is the usual standard-normal critical value. Treating the unknown candidate as a variable $p$ and squaring both sides gives

```math
(1+z^2/n)p^2-(2\hat p+z^2/n)p+\hat p^2\le0.
```

The coefficient on $p^2$ is positive, so the accepted values lie between the roots. In terms of the observed fraction, the center of the interval and its half-width are

```math
\frac{\hat p+z^2/(2n)}{1+z^2/n}
\quad\text{and}\quad
\frac{z}{1+z^2/n}\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}} .
```

The interval uses the score test's normal approximation. Its coverage is not exactly the nominal value for every $n$ and $p$. [Wilson, Probable Inference, the Law of Succession, and Statistical Inference](https://doi.org/10.1080/01621459.1927.10502953).

For zero successes in ten trials, $\hat p=0$. The quadratic becomes $p[(1+z^2/n)p-z^2/n]\le0$, so the interval starts at zero and ends at $z^2/(n+z^2)$. At 95% confidence this is about 0.278. The plug-in normal interval would have zero width because it estimates the variance as zero. Ten failures provide evidence for a low success rate, but ten trials cannot distinguish zero from every small positive rate. If the trials repeatedly measure one user or one task, independence must be justified before applying either formula.

### The bootstrap

The bootstrap approximates the sampling distribution of a statistic by resampling the observed data with replacement. Given data $z_1,\ldots,z_n$ and a statistic $T$, draw $B$ bootstrap samples of size $n$ with replacement, compute $T_b$ on each, and use the spread of $T_1,\ldots,T_B$: their standard deviation estimates the standard error, and their 2.5% and 97.5% quantiles give a percentile interval. More refined versions, such as BCa intervals, correct for bias and skewness. The bootstrap needs no closed-form variance and works for F1, BLEU, AUC, win rates, and ratios of means. It treats the empirical distribution as a stand-in for the population, and it can fail for statistics that depend on extremes (the maximum), for very small samples, and for heavy-tailed data.

**Resample the independent unit.** The naive bootstrap assumes that observations are independent and identically distributed. If 100 users contribute 50 interactions each, the 5,000 interactions are not independent; resampling them individually understates uncertainty, potentially by a large factor. The cluster bootstrap resamples users with replacement and keeps all of each selected user's interactions. Time series need block bootstraps; paired comparisons need paired bootstraps that resample examples and recompute both models' metrics on the same resampled set. If one source problem generates ten paraphrases in an LLM benchmark, resample source problems. The effective sample size is determined by the unit of independence, not the number of rows.

### Work out what is being resampled

Two independent groups give values $A=(0,2)$ and $B=(1,5)$. The estimate of the mean difference $B-A$ is $3-1=2$. An independent-sample bootstrap draws two values **with replacement from each group separately**. For example, drawing $(2,2)$ for A and $(1,1)$ for B produces a difference of $1-2=-1$. That draw still respects the fact that the source observations came from two different groups. It estimates how the difference can vary under repeated sampling from the fitted empirical distributions.

For an exact permutation test under a null of exchangeable group labels, keep all four observations and assign two different ones to B. There are six possible choices. The possible differences are $-3,-2,-1,1,2,3$, so four of the six have absolute difference at least as large as the observed 2. That gives a two-sided p-value of $4/6$. The groups need exchangeable labels under the intended null, for example when both groups are sampled independently from the same distribution. Equal population means with unequal spreads do not establish that assumption. Neither calculation provides a precise estimate from only four observations. The small sample lets us see exactly why the procedures answer different questions.

```python
from fractions import Fraction
from itertools import combinations, product

def difference(a, b):
    return Fraction(sum(b), len(b)) - Fraction(sum(a), len(a))

a, b = (0, 2), (1, 5)
boot = [difference(x, y) for x in product(a, repeat=2) for y in product(b, repeat=2)]
assert len(boot) == 16 and (min(boot), max(boot)) == (-1, 5)
assert sum(boot) / len(boot) == difference(a, b) == 2

pooled = a + b
assignments = list(combinations(range(len(pooled)), len(b)))
perm = []
for labels_b in assignments:
    sample_b = [v for i, v in enumerate(pooled) if i in labels_b]
    sample_a = [v for i, v in enumerate(pooled) if i not in labels_b]
    perm.append(difference(sample_a, sample_b))
assert sorted(perm) == [-3, -2, -1, 1, 2, 3]
assert Fraction(sum(abs(d) >= abs(difference(a, b)) for d in perm), len(perm)) == Fraction(2, 3)
```

## Hypothesis testing

### The logic of a test

A test specifies a null hypothesis $H_0$, a test statistic $T$, and the distribution of $T$ under $H_0$. The p-value is the probability, computed assuming $H_0$ and the test's assumptions, of a statistic at least as extreme as the one observed. It is not $P(H_0\mid\text{data})$, which would require a prior over hypotheses; a p-value of 0.03 does not mean a 3% chance that the null is true.

**A complete test from start to finish.** A coin lands heads 60 times in 100 independent tosses. Is it fair? The null hypothesis is $p=0.5$. Take the number of heads $S$ as the statistic. Under the null, $S$ is binomial with mean $50$ and standard deviation $\sqrt{100\cdot0.5\cdot0.5}=5$. The observation is $(60-50)/5=2$ standard deviations above the mean. "At least as extreme" in a two-sided test means at least 10 heads away from 50 in either direction. The normal approximation gives $P(|Z|\ge2)\approx0.0455$. The exact binomial calculation adds the probabilities of 60 or more heads and of 40 or fewer, giving $0.0569$. One method says "significant at 5 percent" and the other does not. The difference comes from treating a discrete count as continuous. Adding half a count to the tail boundary, the continuity correction, gives $P(|Z|\ge9.5/5)\approx0.0574$, close to the exact value. With a computer, use the exact test. The deeper point is that 60 heads in 100 is weak evidence either way: a 95 percent interval for $p$ is roughly $0.50$ to $0.69$.

**Why a p-value is uniform when the null is true.** Suppose the statistic $T$ has a continuous distribution under the null, and large values count as extreme. Write $G(t)=P_0(T\ge t)$ for the upper-tail probability under the null. The p-value is the random number $P=G(T)$. The function $G$ decreases continuously from one to zero. The event $P\le u$ is therefore the event that $T$ is at least the point $t_u$ where $G(t_u)=u$, and its probability under the null is $G(t_u)=u$. So $P(P\le u)=u$ for every $u$ between zero and one, which is the uniform distribution. Three practical consequences follow. A test at level 0.05 rejects a true null 5 percent of the time, by construction. A histogram of p-values from many true nulls should be flat; a bump near zero suggests some real effects, and a bump near one or a spike at one value suggests a broken test or a discrete statistic. Finally, for a discrete statistic such as a count, $P(P\le u)\le u$, so exact tests on counts are conservative.

**The base-rate question.** A team runs many experiments. Suppose 10 percent of the ideas tested really work, tests use level 0.05, and the power against real effects is 0.8. Out of 1,000 experiments, 100 have real effects and 80 of those are significant. Of the 900 with no effect, 45 are significant by chance. Among the 125 significant results, 45 are false, so

```math
P(\text{no effect}\mid\text{significant})=\frac{0.9\cdot0.05}{0.9\cdot0.05+0.1\cdot0.8}=\frac{0.045}{0.125}=0.36.
```

More than a third of the "wins" are false positives, although every test had a 5 percent error rate. The p-value controls the error rate among true nulls, not among significant results. The fraction of false wins grows when good ideas are rarer or power is lower. This is the main reason a surprising significant result should be replicated before it is trusted.

```python
import numpy as np
from scipy import stats

p4_coin_normal = 2 * stats.norm.sf(2)
p4_coin_exact = stats.binomtest(60, 100, 0.5).pvalue
p4_coin_corrected = 2 * stats.norm.sf(9.5 / 5)
assert [round(v, 4) for v in (p4_coin_normal, p4_coin_exact, p4_coin_corrected)] == [0.0455, 0.0569, 0.0574]

# Under a true null, a continuous test statistic gives uniform p-values.
p4_null_z = np.random.default_rng(43).standard_normal(100000)
p4_null_p = 2 * stats.norm.sf(np.abs(p4_null_z))
for u in (0.01, 0.05, 0.5):
    assert abs(np.mean(p4_null_p <= u) - u) < 0.005
# A discrete statistic gives P(p <= u) <= u: the exact binomial test is conservative.
p4_counts = np.arange(101)
p4_binom_p = np.array([stats.binomtest(int(s), 100, 0.5).pvalue for s in p4_counts])
assert stats.binom.pmf(p4_counts, 100, 0.5) @ (p4_binom_p <= 0.05) < 0.05

assert np.isclose(0.9 * 0.05 / (0.9 * 0.05 + 0.1 * 0.8), 0.36)
print("coin p-values", round(p4_coin_normal, 4), round(p4_coin_exact, 4), "; P(null | significant) = 0.36")
```

A Type I error rejects a true null, with probability controlled at the significance level $\alpha$. A Type II error fails to reject a false null, with probability $\beta$; the power is $1-\beta$, defined for a specific alternative effect size. Power increases with the effect size and the sample size, and decreases with noise and with stricter $\alpha$.

A test of zero difference can leave both practically important gains and losses compatible with the observations. To support a different conclusion, decide in advance what difference would matter. Suppose the effect $\Delta$ is the new score minus the original score, with larger scores preferred. Choose a tolerance $m>0$ in the same units as the score. **Noninferiority** asks whether the new method loses less than $m$. Its null hypothesis is $\Delta\le-m$, so use a one-sided lower confidence bound and ask whether it lies above $-m$.

**Equivalence** requires $-m< \Delta< m$. The null is the union of two claims, $\Delta\le-m$ or $\Delta\ge m$. Reject both with a one-sided test at level $\alpha$. If the null is true, at least one of its claims is true, so the probability of rejecting both cannot exceed the level of that true test. With the usual symmetric normal or $t$ intervals, two one-sided tests at $\alpha=0.05$ correspond to checking whether the two-sided $`90\%`$ interval lies strictly inside $(-m,m)$.

**Worked example.** A cheaper model improves accuracy by an estimated 0.20 percentage points, with standard error 0.25 points. Use a normal approximation and tolerance $m=0.50$ points. The two one-sided $`95\%`$ bounds are $0.20\pm1.645\cdot0.25$, or about $[-0.21,0.61]$ when written together as a $`90\%`$ interval. The lower bound is above $-0.50$, which supports noninferiority. The upper bound exceeds $0.50$, so these data do not establish equivalence under the same margin. They still allow a gain larger than the equivalence tolerance.

Statistical significance is not practical significance. With a million test examples, a 0.01-point accuracy difference can be significant and operationally irrelevant; with 200 examples, a five-point improvement can be non-significant. Report the effect size with its confidence interval, and decide in advance what size of effect matters.

### Common tests

**One-sample and two-sample $t$-tests.** $t=(\bar X-\mu_0)/(s/\sqrt n)$ for a one-sample test. For two independent groups, Welch's statistic $(\bar X_A-\bar X_B)/\sqrt{s_A^2/n_A+s_B^2/n_B}$ does not assume equal variances.

**Two proportions.** Suppose group A contains $n_A$ independent users and group B contains $n_B$ independent users, with one binary conversion outcome per user. Write $c_A$ and $c_B$ for the numbers who convert. Their observed rates are $\hat p_A=c_A/n_A$ and $\hat p_B=c_B/n_B$. If the null hypothesis says both groups share one conversion probability $p$, its natural estimate under the null is $\hat p=(c_A+c_B)/(n_A+n_B)$.

A binary outcome has variance $p(1-p)$, so an average of $n$ independent outcomes has variance $p(1-p)/n$. Under independent groups the covariance between their averages is zero. Adding their variances gives $p(1-p)(1/n_A+1/n_B)$ for the difference. Estimate $p$ with the pooled rate and divide the observed difference by that estimated standard deviation:

```math
z=\frac{\hat p_B-\hat p_A}
{\sqrt{\hat p(1-\hat p)(1/n_A+1/n_B)}}.
```

This is a normal approximation to the null distribution. It needs enough successes and failures for that approximation to be useful. When every observation agrees, the estimated denominator is zero. When users contribute repeated outcomes, the variance calculation must reflect dependence within users. And when the same users or examples appear in both groups, use the pairing rather than treating the two rates as independent.

**Chi-squared tests for tables of counts.** Arrange the same data as a table, with one row per group and one column per outcome. Suppose A converts 120 of 1,000 users and B converts 140 of 1,000. Under the null that the conversion rate does not depend on the group, the best estimate of the common rate is $260/2000=0.13$. Each group would then be expected to have $1000\cdot0.13=130$ conversions and 870 non-conversions. Pearson's statistic adds, over the four cells, the squared gap between the observed count $O$ and the expected count $E$, divided by the expected count:

```math
X^2=\sum_{\text{cells}}\frac{(O-E)^2}{E}
=\frac{10^2}{130}+\frac{10^2}{870}+\frac{10^2}{130}+\frac{10^2}{870}\approx1.768.
```

Dividing by $E$ puts the cells on a common scale. A count's natural variability grows with its expected size, so a gap of 10 is more surprising for an expected 130 than for an expected 870. Under the null, and with expected counts that are not too small (a common rule of thumb is at least five per cell), $X^2$ approximately follows a chi-squared distribution. Its degrees of freedom are $(\text{rows}-1)(\text{columns}-1)$, here one, because once the row and column totals are fixed, a single cell determines the whole two-by-two table. The p-value is $P(\chi^2_1\ge1.768)\approx0.184$. For a two-by-two table this is the same test as the pooled two-proportion $z$ test: there $z=0.02/\sqrt{0.13\cdot0.87\cdot(2/1000)}\approx1.330$, and $z^2\approx1.768$. The chi-squared version extends to more groups or more outcome categories, such as comparing the distribution of five ratings across three app versions. With small expected counts, use Fisher's exact test, described later in this chapter. The same statistic, computed against a designed split instead of estimated rates, is the goodness-of-fit test used to detect a sample-ratio mismatch.

**Overlapping confidence intervals do not settle a comparison.** Two independent estimates are 10 and 13, each with standard error 1. Their 95 percent intervals are $[8.04,11.96]$ and $[11.04,14.96]$, which overlap. Yet the difference has standard error $\sqrt{1^2+1^2}\approx1.414$, so $z=3/1.414\approx2.12$ and the two-sided p-value is about $0.034$. The intervals overlap because each has half-width $1.96$, and they separate only when the estimates differ by $2\cdot1.96=3.92$. The test of the difference needs only $1.96\sqrt2\approx2.77$, because independent errors partly cancel. Non-overlapping intervals do imply a significant difference, but overlapping ones do not imply the opposite. Compare groups with an interval for the difference itself, and with a paired interval when the observations are paired.

```python
import math
import numpy as np
from scipy import stats

p4_table = np.array([[120, 880], [140, 860]])
p4_chi = stats.chi2_contingency(p4_table, correction=False)
assert np.allclose(p4_chi.expected_freq, [[130, 870], [130, 870]])
p4_z = 0.02 / math.sqrt(0.13 * 0.87 * 2 / 1000)
assert math.isclose(p4_chi.statistic, p4_z ** 2) and round(p4_chi.statistic, 3) == 1.768
assert round(p4_chi.pvalue, 3) == 0.184

p4_overlap_p = 2 * stats.norm.sf(3 / math.sqrt(2))
assert 10 + 1.96 > 13 - 1.96 and round(p4_overlap_p, 3) == 0.034
print("chi-squared", round(p4_chi.statistic, 3), "= z^2; overlapping intervals yet p =", round(p4_overlap_p, 3))
```

**Paired tests.** When two models are evaluated on the same examples, analyze per-example differences $D_i=X_{A,i}-X_{B,i}$. Pairing helps because

```math
\mathrm{Var}(X_A-X_B)=\mathrm{Var}(X_A)+\mathrm{Var}(X_B)-2\thinspace \mathrm{Cov}(X_A,X_B),
```

and two models tend to find the same examples easy or hard, which makes the covariance positive and the variance of the difference much smaller than the sum. Ignoring the pairing wastes most of the information in a typical model comparison.

**McNemar's test.** For paired binary outcomes (correct or wrong), only the discordant examples carry information about which model is better: $n_{01}$ examples where A is wrong and B right, and $n_{10}$ where A is right and B wrong. Under the null of equal accuracy, each discordant example is equally likely to go either way, so $n_{01}\sim\mathrm{Binomial}(n_{01}+n_{10},1/2)$, with the statistic $(n_{01}-n_{10})^2/(n_{01}+n_{10})\approx\chi^2_1$ for large counts. Examples both models get right, or both get wrong, say nothing about their difference.

**Permutation tests.** First ask which rearrangements the null hypothesis permits. In an independent two-group comparison with the same outcome distribution in both groups, group labels are exchangeable under the null. Conditional on the pooled outcomes, valid assignments of the observed group sizes have equal probability. Compare the observed statistic with the statistic calculated for each permitted assignment. Counting assignments at least as extreme as the observed one and dividing by the total gives a valid p-value. Ties can make it conservative. With $B$ uniformly sampled null rearrangements, if $k$ are at least as extreme, use the corresponding Monte Carlo p-value $(k+1)/(B+1)$ under the exchangeable randomization scheme.

Equal means alone do not imply an exchangeable joint distribution. For example, two groups can both have mean zero and have different variances. Pooling raw observations and swapping labels then changes which mixtures the statistic sees. Use a test whose assumptions match the intended null. In a paired design, the rearrangement normally swaps the two labels *within* each pair. The exact test needs joint invariance under the swaps used, as in independent pairs with exchangeable outcomes under the null. If several pairs share a subject, decide which blocks can be swapped together.

**Worked randomization test.** Six units have measured outcomes $0,1,2,3,4,5$. Three were assigned uniformly at random to treatment, which happened to receive $3,4,5$. Under the sharp null that treatment changes none of the six outcomes, the outcomes would stay fixed under every assignment. There are $\binom63=20$ equally likely treated triples. The observed difference in means, treatment minus control, is $4-1=3$. The only assignments whose differences have magnitude at least 3 are the top three and bottom three as treatment. The two-sided exact p-value is $2/20=0.1$. No simulation or normal approximation is needed.

```python
from itertools import combinations

outcomes = (0, 1, 2, 3, 4, 5)
all_indices = tuple(range(len(outcomes)))
total = sum(outcomes)
observed_treatment = (3, 4, 5)

# The two arms have equal sizes. Comparing absolute differences of
# sums is therefore equivalent to comparing absolute mean differences.
def absolute_difference(indices):
    treated_sum = sum(outcomes[i] for i in indices)
    return abs(2 * treated_sum - total)

observed = absolute_difference(observed_treatment)
assignments = list(combinations(all_indices, len(observed_treatment)))
as_extreme = sum(absolute_difference(indices) >= observed for indices in assignments)
assert (as_extreme, len(assignments)) == (2, 20)
```

**Likelihood-ratio, Wald, and score tests.** For nested models, $2(\ell(\hat\theta_1)-\ell(\hat\theta_0))$ is asymptotically $\chi^2$ with degrees of freedom equal to the difference in parameter count (Wilks' theorem). The Wald test measures how many standard errors the estimate lies from the null value; the score test measures the slope of the log-likelihood at the null. They agree asymptotically and can differ in finite samples or irregular problems; Wilks' theorem fails when the null lies on the boundary of the parameter space, for example when testing whether a variance component is zero.

**Bootstrap or permutation?** The bootstrap estimates the sampling variability of an estimator, giving standard errors and confidence intervals. The permutation test constructs a null distribution under exchangeability, giving a p-value. They answer different questions even though both resample data.

### Sample size and power

Suppose we will compare two means using $n$ independent observations in each arm. Assume the arms are independent and every observation has known variance $\sigma^2$. Write $D=\bar X_B-\bar X_A$ for the observed difference, and $\Delta$ for the true difference. Each sample mean has variance $\sigma^2/n$, so the standard error of $D$ is $s=\sigma\sqrt{2/n}$. If the observations are Gaussian, $D$ is Gaussian with mean $\Delta$ and variance $s^2$. Otherwise we are using a normal approximation that requires sufficiently large samples.

Write $\Phi$ for the cumulative distribution function of a standard normal variable and $z_q$ for its $q$-quantile, so $\Phi(z_q)=q$. Under the null $\Delta=0$, a two-sided test at level $\alpha$ rejects when $|D|/s>c$, where $c=z_{1-\alpha/2}$. The cutoff leaves probability $\alpha/2$ in each tail of the null distribution. Under a positive alternative, $D/s=Z+\Delta/s$ with $Z$ standard normal. The two rejection events are $Z>c-\Delta/s$ and $Z<-c-\Delta/s$. Their probabilities add to give the power,

```math
1-\Phi(c-\Delta/s)+\Phi(-c-\Delta/s).
```

To get a simple planning formula, require power $1-\beta$ from the upper tail alone. The discarded lower tail adds a little power, so this gives a conservative sample size under the assumed normal model. Since $1-\Phi(-z_{1-\beta})=1-\beta$, set $c-\Delta/s=-z_{1-\beta}$ and solve for $n$,

```math
n\approx\frac{2\sigma^2\big(z_{1-\alpha/2}+z_{1-\beta}\big)^2}{\Delta^2}
\qquad\text{observations per arm.}
```

Round up. With $\alpha=0.05$, target power $0.8$, and a standardized effect $\Delta/\sigma=0.5$, the calculation is $2(1.96+0.842)^2/0.5^2\approx62.8$, so plan for $63$ per arm. To detect an effect half as large with the same error rates, multiply the sample size by four.

**Worked example.** Baseline conversion is $`5\%`$ and the smallest lift worth detecting is $`2\%`$ relative. The alternative rate is $0.05\times1.02=0.051$, which differs from baseline by $0.001$, or $0.1$ percentage point. A Bernoulli outcome at baseline has variance $0.05(1-0.05)=0.0475$. Using this common variance as a planning approximation gives $2(1.96+0.842)^2\cdot0.0475/0.001^2\approx746{,}000$ users per arm. A more precise calculation can use the two distinct Bernoulli variances under the alternative. If people contribute repeated observations, use a variance and a sample size defined at the randomization unit. Counting each observation as independent can make the experiment look much stronger on paper than it is.

**From sample size to duration, and back to the detectable effect.** Interviews usually continue: "We have 10,000 eligible users per day. How long should the test run?" Take the planning numbers of hard question Q1 at the end of this chapter: baseline 5 percent, a target of 5.5 percent, level 0.05 and power 0.8, which require about 31,200 users per arm, or 62,400 in total. With a 50/50 split of 10,000 new users per day, that takes about 6.2 days. Round up to whole weeks, here seven days, because behavior differs between weekdays and weekends, and a test that covers Monday to Thursday only estimates a weekday effect. If many users return, count unique users rather than daily visits. Returning users do not add new randomized units.

Often the traffic is fixed and the question is reversed: what is the smallest effect this test can detect? Solving the sample-size formula for the difference gives the **minimum detectable effect**,

```math
\mathrm{MDE}=(z_{1-\alpha/2}+z_{1-\beta})\sqrt{\frac{2\sigma^2}{n}}.
```

With $n=35{,}000$ users per arm after one week and $\sigma^2=0.05\cdot0.95$, the MDE is $2.80\cdot\sqrt{2\cdot0.0475/35000}\approx0.0046$, or 0.46 percentage points. An effect smaller than that can still be real, but a test of this size will usually miss it. Since the MDE shrinks only like $1/\sqrt n$, running four times as long halves it, and running a few extra days changes it little.

### Multiple comparisons

Suppose a benchmark compares two models on $m$ tasks and we run a separate test for each task. The **family** is the set of tests whose conclusions we want to interpret together. If every null hypothesis is true, the tests are independent, and each rejects with probability exactly $\alpha$, the chance of no rejection is $(1-\alpha)^m$. The chance of at least one is its complement. At $\alpha=0.05$, that probability is about $0.64$ for 20 tests. For dependent tests this exact calculation does not apply.

The **family-wise error rate** (FWER) is the probability of rejecting at least one true null, including when some of the other nulls are false. A valid null p-value has $P(p\le t)\le t$ for every $0\le t\le1$. Bonferroni uses the cutoff $\alpha/m$ for every test. Although the tests may be dependent, the union bound gives at most $m_0\alpha/m\le\alpha$ for the chance of a false rejection, where $m_0$ is the number of true nulls.

Holm's procedure can reject more hypotheses while preserving the same guarantee. Sort the p-values from smallest to largest, as $p_{(1)},\ldots,p_{(m)}$. Test the smallest against $\alpha/m$, the next against $\alpha/(m-1)$, and so on. Stop at the first p-value that exceeds its cutoff, and keep only the rejections before it. If the procedure ever rejects a true null, it must reach the smallest true-null p-value. At that step at least the $m_0$ true nulls are still in the list, so its cutoff is at most $\alpha/m_0$. The probability that any of those $m_0$ valid p-values is at most $\alpha/m_0$ is at most $\alpha$ by the union bound. This proves control even when tests are dependent.

**Worked example.** Three metric comparisons give p-values $0.008$, $0.023$, and $0.040$. Use family level $0.05$. Bonferroni uses $0.05/3\approx0.0167$, so it rejects only the first null. Holm compares the first to $0.0167$, the second to $0.025$, and the third to $0.05$. All three pass their cutoffs. If the second p-value had been $0.030$, Holm would stop there even though $0.040$ is below the final cutoff.

If a procedure rejects $R$ hypotheses and $V$ of them are true nulls, the realized false discovery proportion is $V/\max(R,1)$. The false discovery rate (FDR) is its expectation. Benjamini–Hochberg chooses the largest rank $k$ with $p_{(k)}\le kq/m$, and rejects all ranks through $k$. If no rank passes, it rejects none. It controls the FDR at level $q$ under independence and under certain forms of positive dependence. FDR is useful for a screening study where some false leads are tolerable. FWER addresses the chance of making any false claim within the family.

The family can be larger than the one in the final table. Choosing which metrics, checkpoints, data slices, or seeds to report after examining their results creates additional opportunities to find an apparent gain. Define the primary analysis before looking at outcomes. Report exploratory findings as such, and use fresh data for a confirmatory test when the selection was made on the original data.

### Sequential testing and peeking

A fixed-horizon test promises a 5 percent false-positive rate for one look at the data, at a sample size chosen in advance. **Peeking** means computing that same test repeatedly as data arrive and stopping the first time it is significant. The decision rule has changed: it now rejects if *any* of the looks crosses the threshold. Under the null each look has a 5 percent chance of crossing, and the chances accumulate.

They do not accumulate as fast as for independent tests, because successive looks share most of their data. A simple model makes this concrete. Let the experiment add one batch of independent, mean-zero, unit-variance observations per day, and let $S_k$ be the running sum after $k$ batches. The day-$`k`$ test statistic is $Z_k=S_k/\sqrt k$, standard normal under the null. Consecutive statistics are strongly correlated, since $\mathrm{Cov}(Z_j,Z_k)=j/\sqrt{jk}=\sqrt{j/k}$ for $j\le k$. With ten looks and the usual cutoff $|Z_k|>1.96$, a simulation of this model rejects a true null about 19 percent of the time. That is less than the $1-0.95^{10}\approx40$ percent of ten independent tests, and almost four times the nominal 5 percent. With unlimited looks the rejection probability tends to one, because the running statistic keeps wandering and eventually crosses any fixed cutoff.

There are three standard ways to look early and keep the error rate.

**Group-sequential designs.** Decide in advance how many looks to take and use a stricter cutoff at each. In the model above with five equally spaced looks, a constant cutoff of about $2.41$ at every look keeps the overall false-positive rate at 5 percent; this is Pocock's design. O'Brien and Fleming's design instead uses cutoffs that start very strict and relax, about $4.56$, $3.22$, $2.63$, $2.28$ and $2.04$ for the five looks. It rarely stops early on a modest effect, but its final cutoff is close to the fixed-horizon $1.96$, so it loses little power if the experiment runs to the end. An **alpha-spending function** generalizes both: it specifies how much of the 5 percent error budget may be used by each fraction of the planned sample, which also allows looks at unplanned times.

**The sequential probability ratio test.** For a simple null $p=p_0$ against a simple alternative $p=p_1$, keep a running log-likelihood ratio and stop when it leaves an interval. Wald's thresholds are $\log\frac{1-\beta}{\alpha}$ for deciding in favor of the alternative and $\log\frac{\beta}{1-\alpha}$ for deciding in favor of the null, where $\alpha$ and $\beta$ are the target error rates. For a conversion rate with $p_0=0.5$, $p_1=0.6$, $\alpha=0.05$ and $\beta=0.2$, the thresholds are $\log16\approx2.77$ and $\log(0.2/0.95)\approx-1.56$. Each conversion adds $\log(0.6/0.5)\approx0.182$ and each non-conversion adds $\log(0.4/0.5)\approx-0.223$. In simulation this test makes a false decision for the alternative 4.7 percent of the time, has power 0.82, and stops after about 70 observations under the null and 100 under the alternative. A fixed-sample one-sided test with the same error rates needs about 153. The thresholds come from a bound on the likelihood ratio that holds at any stopping time, so the error rates are approximately $\alpha$ and $\beta$, usually a little smaller.

**Confidence sequences and always-valid p-values.** A confidence sequence is a sequence of intervals $C_t$ with simultaneous coverage, $P(\theta\in C_t\text{ for all }t)\ge1-\alpha$. Because coverage holds at every time at once, it also holds at whatever time an analyst decides to stop, even a time chosen by looking at the data. The intervals are wider than fixed-horizon intervals at any single time, which is the price of unlimited looks. Many online experimentation platforms use this approach.

Bayesian posteriors obey the likelihood principle and are not invalidated by optional stopping in the same way, but their frequentist error rates still depend on the stopping rule and prior.

**Practice.** A product manager says: "We planned two weeks, but the test was significant at $p=0.01$ on day three. Can we ship now?" How do you answer?

**Solution.** The p-value on day three is not a valid fixed-horizon p-value, because the decision to stop depends on it. The planned two-week analysis was also meant to cover weekly cycles and novelty effects, which three days cannot show. If early stopping is valuable, it should be planned with a group-sequential or always-valid design. Under such a design, $p=0.01$ on day three might or might not cross that design's early boundary; Pocock's five-look cutoff of 2.41 corresponds to a nominal two-sided p-value of about 0.016. Without such a design, the defensible answer is to keep the experiment running to the planned horizon and to treat day three as a reason for optimism, not a decision.

The check simulates the running-sum model for the peeking rate and the two group-sequential designs, and runs the SPRT on simulated conversions.

```python
import math
import numpy as np
from scipy import optimize, stats

p4_seq_rng = np.random.default_rng(44)
p4_paths = p4_seq_rng.standard_normal((200000, 10)).cumsum(1) / np.sqrt(np.arange(1, 11))
p4_peek = np.mean((np.abs(p4_paths) > 1.96).any(1))
assert 0.185 < p4_peek < 0.200                           # about 19 percent with ten looks

p4_looks = p4_paths[:, 1::2]                             # five equally spaced looks
p4_info = np.arange(1, 6) / 5
p4_pocock = optimize.brentq(lambda c: np.mean((np.abs(p4_looks) > c).any(1)) - 0.05, 2, 3)
p4_obf = optimize.brentq(lambda c: np.mean((np.abs(p4_looks) > c / np.sqrt(p4_info)).any(1)) - 0.05, 1.5, 3)
assert abs(p4_pocock - 2.41) < 0.02 and abs(p4_obf - 2.04) < 0.02
assert round(2 * stats.norm.sf(2.41), 3) == 0.016

p4_upper, p4_lower = math.log(0.8 / 0.05), math.log(0.2 / 0.95)
p4_step_success, p4_step_failure = math.log(0.6 / 0.5), math.log(0.4 / 0.5)

def p4_sprt(p, reps=10000):
    decisions, sizes = 0, []
    for _ in range(reps):
        llr, count = 0.0, 0
        while p4_lower < llr < p4_upper:
            count += 1
            llr += p4_step_success if p4_seq_rng.random() < p else p4_step_failure
        decisions += llr >= p4_upper
        sizes.append(count)
    return decisions / reps, np.mean(sizes)

p4_alpha_hat, p4_n_null = p4_sprt(0.5)
p4_power_hat, p4_n_alt = p4_sprt(0.6)
p4_fixed_n = ((stats.norm.ppf(0.95) * 0.5 + stats.norm.ppf(0.8) * math.sqrt(0.24)) / 0.1) ** 2
assert p4_alpha_hat < 0.055 and 0.78 < p4_power_hat < 0.86
assert 65 < p4_n_null < 77 and 95 < p4_n_alt < 108 and math.ceil(p4_fixed_n) == 153
print(f"peeking {p4_peek:.3f}; Pocock {p4_pocock:.2f}; O'Brien-Fleming final {p4_obf:.2f}; "
      f"SPRT alpha {p4_alpha_hat:.3f}, power {p4_power_hat:.3f}, mean n {p4_n_null:.0f}/{p4_n_alt:.0f} vs fixed {math.ceil(p4_fixed_n)}")
```

## Designing and analysing A/B tests

An online controlled experiment randomly assigns units (users, sessions, requests) to control or treatment and compares outcomes. Random assignment makes treatment independent of all pre-treatment characteristics in expectation, observed or not, which is why a randomized difference in means estimates a causal effect.

**Before the experiment**, define the primary metric and the minimum detectable effect, the randomization unit, the analysis unit, the duration (covering weekly cycles), the guardrail metrics that must not degrade (latency, errors, revenue), and the stopping rule, and compute the required sample size.

**Randomization unit.** If the treatment acts on a user's whole experience, randomize users, not page views; analysing page views as independent understates the variance, because a user's page views are correlated (the clustering problem of the bootstrap section). If users interact with each other, as in a marketplace, a social network, or a shared cache, one user's treatment can affect another's outcome, violating the no-interference assumption; cluster randomization (by region, team, or graph cluster) or switchback designs (alternating treatment over time) address this at a cost in power.

**Sample ratio mismatch.** If a nominal 50/50 split yields 50.8%/49.2% of a million users, a chi-squared test gives a p-value around $10^{-57}$, far too small for chance: something is broken in bucketing, logging, eligibility, or bot filtering. Investigate before interpreting any metric.

**Variance reduction with a pre-experiment measurement.** Let $Y$ be a user's outcome in the experiment and $X$ a measurement from before assignment, such as that user's prior activity. If $X$ predicts $Y$, compare treatment and control using the adjusted outcome $Y'=Y-\theta(X-\mu_X)$, where $\mu_X$ is a common centering constant. This is the basic CUPED adjustment. The difference of adjusted means equals the difference of the original means minus $\theta(\bar X_T-\bar X_C)$. With valid random assignment, the expected pre-experiment difference is zero. A fixed coefficient $\theta$ therefore leaves the expected treatment effect unchanged. Using a variable measured after assignment can remove part of the treatment effect itself.

For a population of outcomes with $\mathop{\mathrm{Var}}\nolimits (X)>0$, expand the adjusted variance:

```math
\mathop{\mathrm{Var}}\nolimits (Y')=\mathop{\mathrm{Var}}\nolimits (Y)+\theta^2\mathop{\mathrm{Var}}\nolimits (X)-2\theta\mathop{\mathrm{Cov}}\nolimits (X,Y).
```

The derivative is $2\theta\mathop{\mathrm{Var}}\nolimits (X)-2\mathop{\mathrm{Cov}}\nolimits (X,Y)$. Its root minimizes the quadratic at $\theta=\mathop{\mathrm{Cov}}\nolimits (X,Y)/\mathop{\mathrm{Var}}\nolimits (X)$. Substituting leaves variance $\mathop{\mathrm{Var}}\nolimits (Y)(1-\rho^2)$, where $\rho$ is the correlation between $X$ and $Y$. At correlation 0.7, the adjusted outcome has about $`51\%`$ of the original variance under this model. If the same relationship holds in both arms, the standard error of their difference falls by roughly $\sqrt{0.51}\approx0.71$ at the same sample size. In an experiment, plan how to estimate the coefficient and account for that choice in the inference. The algebra above describes a fixed population coefficient.

**Time effects.** Novelty effects (users explore a new feature, then lose interest) and primacy effects (users initially resist change) make early results unrepresentative; look at treatment effects over time and by user tenure. Carryover arises when users who switch arms retain the previous experience.

**Noncompliance.** If some assigned users never receive the treatment (the feature fails to load, or users opt out), comparing users by received treatment reintroduces confounding. The intention-to-treat effect $\mathbb{E}[Y\mid Z=1]-\mathbb{E}[Y\mid Z=0]$, comparing by assignment $Z$, preserves randomization and estimates the effect of offering the treatment. Under additional assumptions, dividing it by the difference in uptake rates estimates the effect on compliers (the local average treatment effect), an instrumental-variable estimator with assignment as the instrument.

A worked example shows why the division makes sense. Each arm has 10,000 users. Control users cannot see the new feature. In treatment only 60 percent ever open it; the rest never notice it. Conversion is 10.0 percent in control and 11.2 percent in treatment, so the intention-to-treat effect is 1.2 percentage points. Assume that being offered the feature changes nothing for those who never open it. This is the **exclusion** assumption. The whole 1.2-point difference must then come from the 60 percent who used it, and the effect among them is $1.2/0.6=2.0$ points. The naive alternative, comparing users who opened the feature with control, is biased: people who find and open a new feature are usually more engaged, and would convert more often anyway. The intention-to-treat effect answers "what happens if we launch?", and the complier effect answers "what does the feature do for people who use it?" Both are useful. They should not be confused, and the second rests on the extra assumptions.

**Heavy-tailed metrics such as revenue.** Revenue per user is often zero for most users and very large for a few. Its standard deviation can be many times its mean, and the sample-size formula scales with the variance. Suppose revenue per user has mean 2 dollars and standard deviation 50 dollars, and the goal is to detect a lift of 10 cents. The formula gives $n=2\cdot50^2\cdot7.85/0.1^2\approx3.9$ million users per arm. One purchase of several thousand dollars can move an arm's mean more than the effect being studied. Three remedies are common. **Capping** (winsorizing) replaces values above a threshold, such as the 99.9th percentile computed before the experiment, by the threshold. If capping cut the standard deviation to 8 dollars, the required sample would fall to about 100,000 per arm. The capped mean is a different estimand, so state it, and check that the treatment does not act mainly through the capped tail. **Variance reduction** with pre-experiment spending, described above, removes predictable variation without changing the estimand. **Transformations** such as $\log(1+\text{revenue})$ compare a different summary, close to a geometric mean, and do not answer "did total revenue increase?"

**Practice.** An A/A test, in which both arms receive the identical product, is run 200 times on a platform, and 16 of the runs are significant at level 0.05. Is that a problem, and what would you check?

**Solution.** With 200 valid tests, about 10 significant results are expected, with standard deviation $\sqrt{200\cdot0.05\cdot0.95}\approx3.1$. Sixteen is about 1.9 standard deviations high. The exact binomial probability of 16 or more is about 0.044, so chance alone would rarely produce it, but one batch is not conclusive. Repeated across more runs, an excess like this usually means the variance is underestimated. The common causes are analyzing page views or sessions as independent when users were randomized, a ratio metric computed without the delta method, peeking, or a sample-ratio mismatch. Check the analysis unit first, and then the histogram of A/A p-values, which should be flat.

The check reproduces the duration, MDE, complier-effect and revenue calculations, and the A/A count.

```python
import math
from scipy import stats

p4_z_total = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
p4_n_q1 = p4_z_total ** 2 * (0.05 * 0.95 + 0.055 * 0.945) / 0.005 ** 2
assert round(p4_n_q1, -2) == 31200 and round(2 * p4_n_q1 / 10000, 1) == 6.2
p4_mde = p4_z_total * math.sqrt(2 * 0.05 * 0.95 / 35000)
assert round(p4_mde, 4) == 0.0046
assert math.isclose((0.112 - 0.100) / 0.6, 0.02)                    # complier effect: 2 points
assert round(2 * 50 ** 2 * 7.85 / 0.1 ** 2, -5) == 3.9e6 and round(2 * 8 ** 2 * 7.85 / 0.1 ** 2, -3) == 100000
p4_aa_tail = stats.binom.sf(15, 200, 0.05)
assert round(p4_aa_tail, 3) == 0.044
print(f"n per arm {p4_n_q1:.0f}; MDE {p4_mde:.4f}; P(at least 16 of 200 A/A tests significant) = {p4_aa_tail:.3f}")
```

**Bayesian A/B testing.** Placing Beta priors on two conversion rates gives Beta posteriors, from which $P(p_B>p_A\mid D)$ and the expected loss of shipping each variant can be computed by sampling. This answers the decision question directly, but the result remains conditional on the prior and the model, and repeated looks still affect frequentist error rates.

### When the treatment determines which users enter the analysis

Suppose an experiment assigns 100 users to each of two variants of a shopping page. In the control arm, 50 users click through and 20 eventually buy. In treatment, 20 click through and 10 buy. Here, all purchases occur after a click. Among the clickers, the purchase rate rises from $`20/50=40\%`$ to $`10/20=50\%`$. Across all assigned users, it falls from $`20/100=20\%`$ to $`10/100=10\%`$. Each answer divides by a different group.

The page variant can change who clicks. Comparing clickers therefore compares groups selected after randomization. To measure what happens when you deploy the page, analyze purchases among everyone assigned to each version. A separate triggered analysis can be appropriate if a rule fixed before randomization identifies who is eligible, such as a prior visit to the shop. Check that the trigger is measured in both arms and that assignment cannot affect it.

Suppose purchase rate is the primary outcome and you will accept at most a 20 ms increase in mean latency. Define the latency outcome, its units, and the margin before opening the data. A latency estimate of an 8 ms increase with a 10 ms standard error has a one-sided 95% upper bound of about $8+1.645(10)=24.45$ ms under a normal approximation. The estimate alone is below the margin. The bound still allows unacceptable harm, so the latency guardrail has yet to clear.

## Comparing machine-learning models

Benchmark comparisons fail at the statistical level more often than at the modelling level. The following points are the ones interviewers probe.

**Two sources of variance.** A reported score varies because the test set is a finite sample from the deployment distribution, and because training is random (initialization, data order, dropout, nondeterministic kernels). They are different sources and must not be conflated. If $M_{s,i}$ is the metric for training seed $s$ and test item $i$, a complete analysis accounts for both, for example by resampling runs and examples according to how they were collected. When every seed is evaluated on the same test set, seed and item are crossed factors. Draw one resampled item set and use it across every selected run and both models. If two methods use paired training runs, keep each run pair together when resampling seeds. Resampling a separate item set inside each seed would treat the shared evaluation variation as though it changed independently between runs.

**Standard deviation versus standard error.** "$`85.2\pm0.3`$" is ambiguous: it may be a standard deviation across seeds, a standard error of the mean, or a confidence interval, and it may refer to seeds or test examples. Label it. With $k$ seeds, the standard error of the mean is $s/\sqrt k$, and with $k=3$ the sample standard deviation itself is very noisy; a 95% interval for $\sigma$ from three samples spans roughly a factor of 12 (from about $0.52s$ to $6.3s$).

**Selection effects.** Reporting the best of 20 seeds for a new method against one seed of the baseline inflates the comparison by the expected maximum of 20 draws, about $1.87\sigma$ for Gaussian scores. Tuning the new method extensively while using the baseline's published hyperparameters is the same error. Compare methods with matched tuning budgets. Choosing the best checkpoint or configuration on the test set turns it into a validation set; its score is then optimistically biased, the winner's curse. Extreme results also regress toward the mean on replication: a configuration that won by chance will look worse when re-run.

**Paired comparisons.** Evaluate both models on the same examples and use paired tests: a paired $t$-test or paired bootstrap on per-example scores, McNemar for accuracy, a paired permutation test for complex metrics. For seeds, pairing each seed of A with the same seed and data order of B removes shared variance.

**Practice.** On the same 100 test examples, a new classifier fixes 14 mistakes made by the old one and introduces 10 new mistakes. Its accuracy goes up by four percentage points. Can you assess the evidence for an improvement using only the two accuracies? For this example, compute the exact two-sided paired p-value if the examples are independent and the null makes either classifier equally likely to win on a disagreement.

**Solution.** The two accuracy totals give the net improvement, but they do not give the total number of disagreements. Here there are $14+10=24$ disagreements. Define a win as a correct answer by the new model when the old model is wrong. Under the null, after conditioning on which examples disagree, the number of wins has a binomial distribution with 24 trials and win probability $1/2$. We observe 14 wins. Equally or more extreme outcomes in this symmetric two-sided test are at least 14 wins or at most 10. Thus

```math
p=2\sum_{j=14}^{24}\binom{24}{j}2^{-24}\approx0.541.
```

The estimated improvement is still four points. This test asks how unusual the observed imbalance in the 24 disagreements would be under the null. The independence assumption matters: if multiple examples are paraphrases of one underlying question, the 24 outcomes may share information and this binomial calculation need not apply.

Here is the calculation in Python. Use the smaller of the two disagreement counts for the lower tail by symmetry. Multiplying that tail by two would exceed one when the two tails overlap at the middle value. Cap the result at one. With no disagreements, the paired comparison gives no evidence that one model wins more often.

```python
from fractions import Fraction
from math import comb

def exact_paired_pvalue(wins: int, losses: int) -> Fraction:
    if wins < 0 or losses < 0:
        raise ValueError("Disagreement counts must be nonnegative")
    disagreements = wins + losses
    tail = sum(comb(disagreements, j) for j in range(min(wins, losses) + 1))
    return min(Fraction(1), Fraction(2 * tail, 2 ** disagreements))

assert exact_paired_pvalue(14, 10) == Fraction(2270193, 4194304)
assert exact_paired_pvalue(10, 14) == exact_paired_pvalue(14, 10)
assert exact_paired_pvalue(0, 0) == 1
assert exact_paired_pvalue(5, 5) == 1
assert exact_paired_pvalue(4, 0) == Fraction(1, 8)
```

**Matched comparisons.** An architecture claim requires matching what is not being studied: training compute (a model trained with twice the FLOPs may win for that reason alone), data, tuning effort, and evaluation protocol. Chapter 62 develops ablation design.

**Cross-validation.** $K$-fold cross-validation trains on $K-1$ folds and validates on the held-out fold, rotating so every example is validated once. It uses data efficiently for model selection on small datasets. The $K$ fold scores are not independent, because the training sets overlap heavily, so the naive standard error $s/\sqrt K$ underestimates uncertainty; no unbiased estimator of the variance of $K$-fold cross-validation exists in general (Bengio and Grandvalet, 2004). When cross-validation is used both to tune hyperparameters and to report performance, nested cross-validation (an inner loop for tuning inside each outer fold) is needed to avoid optimistic bias.

**Leakage.** Leakage occurs when the training procedure uses information that would not be available at prediction time, producing unrealistically good evaluations. Common forms are fitting preprocessing (normalization statistics, imputation, feature selection, vocabularies) on the full dataset before splitting; random splits of time series that let the model train on the future; the same user, patient, or document appearing in both train and test (use group splits); target-derived features; duplicates and near-duplicates across splits; and, for foundation models, benchmark contamination, test items present in web-scale pretraining data. Fit every preprocessing step on the training split only, and treat any surprisingly strong result as a leakage suspect first.

**Means, tails, and heavy-tailed data.** Two systems with the same mean latency can have different p99 latencies. The p99 is the latency threshold below which roughly 99 percent of observations fall. With 100 independent requests, the number above the true p99 is one on average if exactly one percent of the population lies above that threshold. If there is a probability mass at the threshold, the expected count strictly above it can be smaller. With only a few observations in that range, a change of a few requests near the top can shift the estimate considerably. Precision depends both on this variation in ranks and on how tightly latency values are packed near the threshold. In particular, widely spaced values near p99 make small rank changes translate to large latency changes. Heavy-tailed measurements (training times, financial returns, some per-example losses) make sample means unstable; the median, trimmed means, or median-of-means estimators (split the data into groups, average within groups, take the median of the group means) give robust estimates with exponential concentration under only a finite-variance assumption. Worst-group accuracy and distributionally robust objectives (Chapter 57) target tails across subpopulations rather than across examples.

**Measurement error.** If labels or judges are noisy, metrics are biased toward chance and differences between models shrink. Estimate annotator agreement with Cohen's kappa, $\kappa=(p_o-p_e)/(1-p_e)$, which corrects the observed agreement $p_o$ for the agreement $p_e$ expected by chance. Two annotators labelling 90% "positive" agree by chance 82% of the time ($0.9^2+0.1^2$), so 90% raw agreement corresponds to $\kappa=(0.9-0.82)/0.18\approx0.44$, only moderate. Consensus is not truth when annotators share a misconception.

### Preserve shared examples when resampling model comparisons

Suppose two repeated training runs give these paired accuracy differences on the same three test items. Each entry is 1 if only the new model is right, $-1$ if only the baseline is right, and 0 if they agree.

| Run | Item A | Item B | Item C |
|---|---:|---:|---:|
| 1 | 1 | 0 | -1 |
| 2 | 1 | -1 | 0 |

All six entries average to 0. In one bootstrap draw, select runs $(1,2)$ and item IDs $(A,A,B)$. The induced rows are $(1,1,0)$ and $(1,1,-1)$. Their mean is $(2+1)/6=0.5$. The two copies of A appear in **both** rows because both runs originally evaluated the same A. Independent draws of item IDs within each run could give one run two copies of A and the other no copies. That would simulate different test sets, unlike the experiment we are analyzing. With paraphrases or repeated measurements, resample their independent source groups as blocks and keep those same groups across models.

If the goal conditions on the fitted models and only estimates uncertainty from the test set, keep the fitted runs fixed. If it conditions on the test set and asks how the training procedure varies, resample the runs only. Both dimensions can contribute uncertainty when the target generalizes across new training runs and new test data. A sample with very few runs provides little information about training variability, regardless of how many bootstrap replicates you generate.

## Linear regression as statistical inference

Let $X$ have one row for each of $n$ observations and one column for each of $d$ features. Let $y$ collect the observed responses and let $\beta$ be the column of unknown coefficients. Assume $y=X\beta+\varepsilon$, where $\varepsilon$ is the vector of errors. If the columns of $X$ are independent, $X^\top X$ is invertible: for every nonzero $v$, $v^\top X^\top Xv=\lVert Xv\rVert_2^2>0$. The ordinary least-squares estimator can then be written $\hat\beta=Ky$, with $K=(X^\top X)^{-1}X^\top$. The formula is convenient for proofs. To compute the estimate one can solve the least-squares problem by QR, which works with $X$ directly.

Because $KX=I_d$, substitution gives $\hat\beta=\beta+K\varepsilon$. If $\mathbb E[\varepsilon\mid X]=0$, then $\mathbb E[\hat\beta\mid X]=\beta$. This condition says the fitted covariates leave no systematic mean error. For uncertainty, let $\Omega=\mathrm{Cov}(\varepsilon\mid X)$. Multiplying a random column by a fixed matrix multiplies its covariance on the left by that matrix and on the right by its transpose, so $\mathrm{Cov}(\hat\beta\mid X)=K\Omega K^\top$. For uncorrelated errors with equal variance $\sigma^2$, $\Omega=\sigma^2I_n$. Substituting $K$ and canceling the middle $X^\top X$ gives $\sigma^2(X^\top X)^{-1}$.

This case also gives the Gauss–Markov comparison. Take any other estimator $Cy$ that is linear in $y$ and conditionally unbiased for every $\beta$. Then $CX=I_d$. Write $C=K+D$. Subtracting $KX=I_d$ gives $DX=0$, so $DK^\top=DX(X^\top X)^{-1}=0$. Its conditional covariance is therefore $\sigma^2CC^\top=\sigma^2KK^\top+\sigma^2DD^\top$. The extra term can only add variance to any linear combination of coefficients: for a direction $u$ it contributes $\sigma^2\lVert D^\top u\rVert_2^2$. The conclusion applies to this class of linear unbiased estimators under the stated covariance model.

If the errors are conditionally uncorrelated but have different variances, $\Omega$ is diagonal with different entries, and the equal-variance formula no longer applies. A common large-sample estimate substitutes the squared fitted residuals $\hat\varepsilon_i^2$ for the unknown diagonal entries and uses the resulting $K\widehat\Omega K^\top$. This is the HC0 sandwich estimate. It needs enough independent information for the sample approximation to work. Clustered errors need a covariance estimate that allows correlations within clusters.

Finally, if one column is almost a linear combination of the others, a coefficient change can make very little difference to the prediction. With an intercept or a centered design, under the equal-variance model the variance of coefficient $j$ is inflated by a factor $1/(1-R_j^2)$ relative to the same centered feature orthogonal to the others. Here $R_j^2$ is the proportion of that column's squared centered length explained by regressing it on the other columns. The denominator comes from the squared length of the unexplained part: only that part distinguishes a change in coefficient $j$ from changes in the other coefficients. If the unexplained part vanishes, the individual coefficient is not identified by the data.

In logistic regression, $\log\frac{p}{1-p}=x^\top\beta$, so increasing $x_j$ by one unit multiplies the odds, not the probability, by $e^{\beta_j}$. An odds ratio of 2 moves a probability of 0.5 to 0.67 but a probability of 0.01 only to about 0.02.

## Causal inference

### Prediction versus intervention

A predictive model estimates $P(Y\mid X=x)$: what we expect to see in units that happen to have $X=x$. A causal question asks about $P(Y\mid\mathrm{do}(X=x))$: what would happen if we set $X$ to $x$. The two differ whenever something influences both $X$ and $Y$. Hospital admission predicts mortality, but admitting more people does not increase deaths. A predictive association can be useful for prediction even when it is not causal: a confounder-driven feature predicts well as long as the confounding structure is stable, and fails when deployment or an intervention changes that structure.

### Potential outcomes

Imagine testing a new search ranking. For user $i$, write $Y_i(1)$ for the outcome under the new ranking and $Y_i(0)$ for the outcome under the old one. These are **potential outcomes**: the two outcomes refer to the same user under two different choices. We observe one of them. Write $T_i=1$ for assignment to the new ranking, and $T_i=0$ for the old ranking. We assume each user's outcome depends on their own assignment under the experiment and that the observed outcome equals $Y_i(T_i)$. A shared inventory, a social network, or a seller response affecting other users can invalidate the first assumption.

The **average treatment effect**, or ATE, is $\mathbb E[Y(1)-Y(0)]$ for the target population. Random assignment makes $T$ independent of both potential outcomes in the population model. In the treated group the observed $Y$ equals $Y(1)$, so $\mathbb E[Y\mid T=1]=\mathbb E[Y(1)\mid T=1]=\mathbb E[Y(1)]$. The first equality uses the link between received treatment and observed outcome. The second uses independence. The same reasoning gives $\mathbb E[Y\mid T=0]=\mathbb E[Y(0)]$. Subtracting identifies the ATE. In a completely randomized experiment on a fixed set of users with fixed nonzero group sizes, each arm mean is unbiased for the corresponding average potential outcome over those users, because each user has the same chance of appearing in that arm.

For an observational comparison, start with the actual group difference and add and subtract $\mathbb E[Y(0)\mid T=1]$:

```math
\begin{aligned}
\mathbb E[Y\mid T=1]-\mathbb E[Y\mid T=0]
={}&\mathbb E[Y(1)-Y(0)\mid T=1]\\
 &+\mathbb E[Y(0)\mid T=1]-\mathbb E[Y(0)\mid T=0].
\end{aligned}
```

The first line is the average effect on the treated. The second is a difference that would have existed even under control. If users who opt into the new design tend to shop more already, the second line can be positive even if the design helps nobody. The observed group difference alone cannot separate the two terms.

### Causal graphs: confounders, mediators, colliders

A causal directed acyclic graph (DAG) encodes assumptions about which variables cause which. Three local structures determine whether to adjust for a variable $Z$ when estimating the effect of $X$ on $Y$.

A confounder is a common cause, $X\leftarrow Z\rightarrow Y$. It opens a non-causal "backdoor" path; adjusting for $Z$ blocks it. Exercise and health are both influenced by diet; comparing exercisers with non-exercisers without adjusting for diet confounds the effect of exercise.

A mediator lies on the causal path, $X\rightarrow M\rightarrow Y$. Adjusting for $M$ removes part of the effect being estimated; whether to adjust depends on whether the estimand is the total effect or the direct effect.

A collider is a common effect, $X\rightarrow C\leftarrow Y$. The path is blocked unless one conditions on $C$ or its descendants, which opens it and creates a spurious association. If either academic strength or industry experience gets a candidate hired, then among hired employees the two traits appear negatively correlated even if they are independent among applicants. Selection into a dataset is often a hidden collider: training data collected only from approved loans, or papers that passed peer review.

The backdoor criterion formalizes adjustment: a set $Z$ suffices if it blocks every backdoor path from $X$ to $Y$ and contains no descendant of $X$. Then

```math
P(Y\mid\mathrm{do}(X=x))=\sum_zP(Y\mid X=x,Z=z)\thinspace P(Z=z),
```

the adjustment formula: compute the effect within each stratum of $Z$ and average with the population weights of $Z$, not the weights among the treated. "Control for everything" is wrong: adjusting for mediators, colliders, or post-treatment variables introduces bias.

**Survivorship bias** is a collider in disguise. Suppose the data contain only funds that still exist, and a fund survives if its skill plus its luck was high enough. Survival is caused by both, so among survivors the two are negatively correlated even if they were independent at the start, and the average past return is inflated by the funds that were removed. The repair is to define the population at the start of the period and follow every member, including those that later disappear. Chapter 72 covers the same problem in logged production data.

### Simpson's paradox

An association can reverse when data are stratified. Suppose model A is evaluated on 100 easy examples (90 correct) and 20 hard ones (6 correct), and model B on 20 easy (19 correct) and 100 hard (40 correct). Overall, A scores $`96/120=80\%`$ and B scores $`59/120\approx49\%`$. Yet B is better within each stratum: $`95\%`$ versus $`90\%`$ on easy examples, and $`40\%`$ versus $`30\%`$ on hard ones. The aggregate reverses because the two models were evaluated on different mixtures of difficulty. Nothing is paradoxical; aggregation changes the weights. The causal question decides which comparison is right: here difficulty is a confounder of the "which model" comparison, so the stratified comparison (weighted by a common difficulty mix) answers the question "which model is better". This is the adjustment formula above, with difficulty as $Z$. Fix a common mix, say half easy and half hard examples. Model A then scores $0.5\cdot0.90+0.5\cdot0.30=0.600$, and model B scores $0.5\cdot0.95+0.5\cdot0.40=0.675$. B wins under any common mix, because it wins in every stratum. The size of its advantage depends on the mix, so the mix should match the population that matters, such as the deployment traffic. Always ask whether metrics differ by segment, such as context length, class, language, device, or user group.

### Estimating effects from observational data

**Propensity scores and inverse probability weighting.** Let $X$ be measured pre-treatment features and let $e(x)=P(T=1\mid X=x)$, the chance of treatment among users with features $x$. To identify the mean outcomes, assume the potential outcomes are independent of treatment conditional on $X$. Also require $0< e(X)<1$ almost surely in the target population. This is called **overlap**. It allows both treatments to be represented at relevant feature values.

Within a feature group $X=x$, the product $TY$ is zero for controls and equals the observed outcome for treated users. Therefore

```math
\mathbb E\left[\frac{TY}{e(X)}\,\middle|\,X=x\right]
=\frac{P(T=1\mid X=x)\mathbb E[Y\mid T=1,X=x]}{e(x)}
=\mathbb E[Y(1)\mid X=x].
```

The last step uses consistency and conditional independence. Replacing $T$ by $1-T$ and $e$ by $1-e$ gives the control counterpart. Averaging over the feature distribution in the target population and subtracting gives

```math
\mathrm{ATE}=\mathbb E\left[\frac{TY}{e(X)}-\frac{(1-T)Y}{1-e(X)}\right].
```

For example, if only one in ten users in a group is treated, each treated outcome in that group receives weight ten. The weight undoes the group's underrepresentation in the treated sample in expectation. It can also make individual observations influential, increasing variance. At zero probability, the corresponding arm has no observations there and this derivation cannot recover its mean. Trimming such groups or using overlap weights can stabilize an analysis by changing the population whose effect is being estimated. State that population explicitly.

**Doubly robust estimation.** Combine an outcome model $\hat\mu_t(x)\approx\mathbb{E}[Y\mid X=x,T=t]$ with the propensity model:

```math
\hat\tau_{\mathrm{DR}}=\frac1n\sum_i\Big[\hat\mu_1(x_i)-\hat\mu_0(x_i)+\frac{T_i(Y_i-\hat\mu_1(x_i))}{\hat e(x_i)}-\frac{(1-T_i)(Y_i-\hat\mu_0(x_i))}{1-\hat e(x_i)}\Big].
```

The expected score equals the treatment effect if either the propensity function equals the true probability or both outcome regressions equal the true conditional means. This is a population identity under overlap and integrability, for fixed functions. Consistency of a sample estimator additionally requires the relevant fitted functions to converge and the empirical score average to approach its population counterpart. One way to help justify the latter step is to fit the functions on one group of observations and evaluate the score on held-out observations. Cross-fitting repeats this idea across folds so that every observation contributes a held-out score.

**Instrumental variables.** When unobserved confounding cannot be adjusted for, an instrument $Z$ can identify an effect if $Z$ affects the treatment $X$ (relevance), affects $Y$ only through $X$ (exclusion), and is independent of the unobserved confounders. With a binary instrument and treatment, and under monotonicity (no defiers), the Wald estimator $\frac{\mathbb{E}[Y\mid Z=1]-\mathbb{E}[Y\mid Z=0]}{\mathbb{E}[X\mid Z=1]-\mathbb{E}[X\mid Z=0]}$ estimates the effect for compliers, rather than necessarily the population ATE. Random assignment in an experiment with noncompliance is the cleanest instrument. Exclusion cannot be tested from data and must be argued from the domain; weak instruments (small denominators) give unstable, biased estimates.

**Heterogeneous effects and uplift.** The average effect can hide subgroups that benefit and subgroups that are harmed. The conditional average treatment effect $\tau(x)=\mathbb{E}[Y(1)-Y(0)\mid X=x]$ is the target of uplift modelling, which predicts who will respond to an intervention rather than who will have a good outcome. Targeting a promotion at customers predicted to buy anyway wastes it on people whose behaviour it does not change.

**Off-policy evaluation.** Evaluating a new recommendation policy $\pi$ from logs collected under a behaviour policy $\mu$ is a causal question. The importance-sampling estimator $\frac1n\sum_i\frac{\pi(a_i\mid x_i)}{\mu(a_i\mid x_i)}r_i$ is unbiased when $\mu$ covers $\pi$'s actions, its self-normalized version divides by the sum of the weights, and doubly robust versions add a reward model. These estimators reappear in Chapter 31 (bandits) and Chapter 30 (offline RL).

The weight is the same idea as inverse propensity weighting. A logged reward $r_i$ tells us what happened under the action the old policy chose. Dividing by $\mu(a_i\mid x_i)$ undoes how often the old policy chose that action, and multiplying by $\pi(a_i\mid x_i)$ counts it as often as the new policy would. Taking the expectation over the logged action $a$ shows the estimator is unbiased:

```math
\mathbb E_{a\sim\mu}\Big[\frac{\pi(a\mid x)}{\mu(a\mid x)}r(x,a)\Big]=\sum_a\mu(a\mid x)\frac{\pi(a\mid x)}{\mu(a\mid x)}r(x,a)=\sum_a\pi(a\mid x)r(x,a),
```

provided $\mu(a\mid x)>0$ wherever $\pi(a\mid x)>0$.

A small example. The old policy shows article A with probability 0.8 and article B with probability 0.2. The new policy would show A with probability 0.3 and B with 0.7. Four logged impressions are (A, click), (A, no click), (A, no click) and (B, click), with reward one for a click. Their weights are $0.3/0.8=0.375$ for each A and $0.7/0.2=3.5$ for B. The importance-sampling estimate is $(0.375+0+0+3.5)/4\approx0.969$. The self-normalized version divides by the sum of the weights instead, $3.875/4.625\approx0.838$. The single B impression carries most of the estimate, because it represents a choice the old policy rarely made. This is the variance problem of off-policy evaluation: when the new policy favors actions the old one seldom took, a few logs dominate. The estimate is unusable when the old policy never took an action the new one needs, and an estimate near one also shows that four logs are far too few.

```python
import math

p4_logs = [("A", 1), ("A", 0), ("A", 0), ("B", 1)]
p4_old, p4_new = {"A": 0.8, "B": 0.2}, {"A": 0.3, "B": 0.7}
p4_weights = [p4_new[a] / p4_old[a] for a, _ in p4_logs]
p4_ips = sum(w * r for w, (_, r) in zip(p4_weights, p4_logs)) / len(p4_logs)
p4_snips = sum(w * r for w, (_, r) in zip(p4_weights, p4_logs)) / sum(p4_weights)
assert math.isclose(p4_ips, 0.96875) and round(p4_snips, 3) == 0.838
# Unbiasedness: averaging the weighted reward over the old policy's actions gives the new policy's value.
p4_reward = {"A": 0.10, "B": 0.30}
assert math.isclose(sum(p4_old[a] * p4_new[a] / p4_old[a] * p4_reward[a] for a in "AB"),
                    sum(p4_new[a] * p4_reward[a] for a in "AB"))
print("importance sampling", p4_ips, "self-normalized", round(p4_snips, 3))
```

### Missing data

Data are missing completely at random (MCAR) when missingness is independent of all data, missing at random (MAR) when it depends only on observed values, and missing not at random (MNAR) when it depends on the missing values themselves, as when people with high incomes decline to report income. Complete-case analysis is unbiased under MCAR but wasteful; it can be biased under MAR, where multiple imputation or likelihood methods using the observed covariates are valid. Under MNAR, no method is valid without assumptions about the missingness mechanism. For prediction, a missingness indicator can itself be a useful feature (a missing lab test may signal a healthy patient), but that pattern can shift when data-collection practices change.

**A worked example of the bias.** Suppose income $Y$ is missing more often for people who are older ($X$), and income rises with age. Under MAR given age, the complete cases over-represent the young, so the complete-case mean of $Y$ is too low; but within each age the observed incomes are representative, so a regression of $Y$ on $X$ fitted on complete cases is still unbiased, and predicting the missing incomes from it (or reweighting complete cases by the inverse probability of being observed given age) recovers the population mean. If instead high earners themselves decline to answer (MNAR), no method using only age and the observed incomes can recover the mean; one must model the missingness (a selection model), collect a follow-up sample of non-responders, or report bounds under stated assumptions.

**Imputation methods.** *Mean or median imputation* preserves the mean under MCAR but shrinks the variance and weakens correlations, so standard errors are too small; it is acceptable for a predictive model when combined with a missingness indicator, not for inference. *Regression imputation* predicts the missing value from other variables; it preserves relationships with the predictors but understates variability unless noise is added (stochastic regression imputation). *Multiple imputation* draws $M$ completed datasets from a model of the missing values given the observed ones (for example by chained equations, MICE, which cycles through variables imputing each from the others), analyses each, and combines estimates with Rubin's rules: the point estimate is the average $\bar\theta$ of the $M$ estimates, and the total variance is $\bar W+(1+1/M)B$, the average within-imputation variance plus the between-imputation variance inflated for finite $M$, which propagates the uncertainty about the missing values into the standard errors. *Likelihood methods* (EM, full-information maximum likelihood) integrate over the missing values directly and are valid under MAR when the model is correct.

**For machine-learning pipelines,** fit imputers on the training split only, keep missingness indicators when missingness may carry signal, prefer models that handle missing values natively (gradient-boosted trees learn a default branch direction), and monitor missingness rates in production, because a change in how often a field is missing is a common cause of silent model degradation (Chapter 77).

## Statistical inference beyond a formula sheet

The preceding methods become much easier to reconstruct when their common structure is visible. A statistic compresses data; a likelihood describes what that compression preserves; a test compares distributions of a statistic; and a decision attaches a cost to the possible errors. The following derivations supply the steps that are often hidden behind an interview answer such as "use a t-test".

### Sufficiency, Rao–Blackwellization, and completeness

Let $X_1,\dots,X_n$ be independent Bernoulli variables with unknown probability $p$. Estimating $p$ by $X_1$ is unbiased, but discards almost all the observations. Condition this estimator on the total $S=\sum_iX_i$. Given $S=s$, every binary sequence with $s$ successes has the same probability $p^s(1-p)^{n-s}$, so symmetry gives

```math
\mathbb{E}[X_1\mid S=s]=\frac{s}{n}.
```

This conditional expectation is a statistic whose definition does not require the unknown $p$: sufficiency makes the conditional distribution parameter-free. It remains unbiased by the tower property. Its variance falls from $p(1-p)$ to $p(1-p)/n$. More generally, for an unbiased finite-variance estimator $U$ and sufficient statistic $T$,

```math
U^\ast=\mathbb{E}[U\mid T],\qquad
\mathrm{Var}(U)=\mathrm{Var}(U^\ast)
+\mathbb{E}[\mathrm{Var}(U\mid T)].
```

The second term is nonnegative. This is the Rao–Blackwell theorem: remove variation that remains after all the parameter-relevant information has been retained. The improvement is strict unless $U$ was already a function of $T$, up to events of probability zero. A sufficient statistic need not have low dimension, and sufficiency alone does not make an arbitrary function of it optimal.

To make the last step precise, a statistic is **complete** if $`\mathbb{E}_\theta[g(T)]=0`$ for every $\theta$ implies $g(T)=0$ almost surely. For the binomial total, multiply $\sum_{s=0}^ng(s)\binom ns p^s(1-p)^{n-s}=0$ by $(1-p)^{-n}$. The result is a polynomial in $p/(1-p)$ that vanishes on an interval. Every coefficient must be zero, so $g(s)=0$ for each possible $s$. Hence $S$ is complete. The Lehmann–Scheffé theorem says that an unbiased function of a complete sufficient statistic is the unique uniformly minimum-variance unbiased estimator. "Unbiased" is a restriction on the competitors: a biased shrinkage estimate can still have lower mean squared error.

**A less immediate example.** Estimate $p^2$ from $n\ge2$ Bernoulli observations. The unbiased but wasteful estimator $X_1X_2$ becomes

```math
\mathbb{E}[X_1X_2\mid S]
=\frac{S}{n}\frac{S-1}{n-1}
=\frac{S(S-1)}{n(n-1)}.
```

It is the fraction of ordered distinct pairs that are both successes. Squaring the sample mean is not unbiased: $\mathbb{E}[(S/n)^2]=p^2+p(1-p)/n$. The correction comes from removing the self-pairs, rather than from memorizing a bias formula. This is also an introduction to U-statistics: average an unbiased kernel over distinct subsets to use the available observations efficiently.

### Constructing a most powerful test

For simple hypotheses $H_0:p=p_0$ and $H_1:p=p_1>p_0$ in the Bernoulli model, the likelihood ratio is

```math
\Lambda(S)=\left(\frac{p_1}{p_0}\right)^S
\left(\frac{1-p_1}{1-p_0}\right)^{n-S}.
```

Its logarithm is an increasing affine function of $S$. The Neyman–Pearson lemma therefore gives a most powerful level-$`\alpha`$ test that rejects for large $S$. Choose the cutoff from $P_{p_0}(S\ge c)\le\alpha$, with randomization at the boundary if exact size is required. Why does the likelihood-ratio rule win? Think of the null probability $\alpha$ as a budget. Every possible outcome $x$ costs its null probability $p_0(x)$ if we put it in the rejection region, and earns its alternative probability $p_1(x)$ as power. To earn the most power for a fixed budget, buy the outcomes with the best earnings per unit cost, the largest ratios $p_1(x)/p_0(x)$, until the budget is spent. That is exactly a rule rejecting when the likelihood ratio exceeds a cutoff $k$.

The formal proof turns this into one inequality. Describe any test by a function $\phi(x)$ between zero and one, the probability of rejecting after seeing $x$. Its size is $\mathbb E_0\phi=\sum_x\phi(x)p_0(x)$ and its power is $\mathbb E_1\phi$. The likelihood-ratio test $\phi^\ast$ rejects when $p_1(x)>kp_0(x)$ and accepts when $p_1(x)< kp_0(x)$, with $k$ chosen so that its size is exactly $\alpha$. Let $\phi$ be any other test with size at most $\alpha$. For every outcome,

```math
(\phi^\ast(x)-\phi(x))\,(p_1(x)-kp_0(x))\ge0.
```

Where $p_1>kp_0$, the test $\phi^\ast$ equals one, so the first factor is nonnegative and the second positive. Where $p_1< kp_0$, the test $\phi^\ast$ equals zero, so both factors are nonpositive. Sum the inequality over $x$ and rearrange:

```math
\mathbb E_1\phi^\ast-\mathbb E_1\phi\;\ge\;k\left(\mathbb E_0\phi^\ast-\mathbb E_0\phi\right)\;\ge\;0,
```

because $\mathbb E_0\phi^\ast=\alpha\ge\mathbb E_0\phi$ and $k\ge0$. The likelihood-ratio test therefore has at least the power of every test with the same or smaller size. Randomizing at the boundary $p_1=kp_0$ is needed only to spend the budget exactly when the statistic is discrete.

For a small example take $n=10$ Bernoulli trials, $p_0=0.5$ and $p_1=0.7$. The rule "reject when $S\ge9$" has size $11/1024\approx0.011$. Rejecting when $S\ge8$ has size $56/1024\approx0.055$, above 0.05. A nonrandomized test at level 0.05 must therefore use $S\ge9$, with power $P_{0.7}(S\ge9)\approx0.149$. Ten trials are too few to distinguish these two rates reliably, and the Neyman–Pearson lemma says no other test of the same size can do better.

For a Gaussian sample with known variance, the same calculation makes the likelihood ratio monotone in the sample mean. With a two-sided alternative there is no single direction that is best against every possible mean: a claim of "most powerful" must state the alternative and the class of tests. Likelihood-ratio tests for composite models maximize likelihood separately under the restricted and unrestricted models; their chi-squared calibration is asymptotic and needs the regularity conditions stated earlier. Neyman–Pearson is an exact optimality statement for a particular simple-versus-simple comparison, not a blanket justification for every asymptotic test.

### Why a t statistic has a t distribution

Suppose $X_i\sim\mathcal{N}(\mu,\sigma^2)$ independently. In vector form, the sample mean is the projection of $X$ onto the constant-vector direction, and the residuals lie in its orthogonal complement. An isotropic Gaussian has independent orthogonal projections. Consequently,

```math
Z=\frac{\sqrt n(\bar X-\mu)}{\sigma}\sim\mathcal{N}(0,1),\qquad
V=\frac{(n-1)s^2}{\sigma^2}\sim\chi^2_{n-1},\qquad Z\perp V.
```

Dividing $Z$ by $\sqrt{V/(n-1)}$ gives Student's $t_{n-1}$. The heavier tails come from estimating the scale with a noisy denominator. For arbitrary non-Gaussian data, the sample mean and sample variance need not be independent; a t-test may be approximately valid by asymptotics, but the exact small-sample argument no longer applies. With severe skew, heavy tails, dependence, or a tiny sample, saying "the variance is unknown, so use t" is insufficient.

In linear regression with a full-rank design containing $d$ columns, the residual projection has rank $n-d$. Conditional on the design and under independent Gaussian homoscedastic errors, $\mathrm{RSS}/\sigma^2\sim\chi^2_{n-d}$, independently of the fitted coefficient vector. This gives coefficient t-tests and explains the residual degrees of freedom. A statistically valid standard error still depends on the error model; replacing Gaussianity by large-sample arguments does not fix clustering or heteroscedasticity automatically.

### ANOVA and nested-model F-tests

One-way ANOVA compares $k$ group means. The null fits one common mean and the alternative fits one mean per group. If $`\mathrm{RSS}_0`$ and $`\mathrm{RSS}_1`$ are their residual sums of squares, the improvement uses $k-1$ extra parameters. Under the null, Gaussian independent errors with common variance give independent chi-squared components, so

```math
F=\frac{(\mathrm{RSS}_0-\mathrm{RSS}_1)/(k-1)}
{\mathrm{RSS}_1/(n-k)}\sim F_{k-1,n-k}.
```

This is the ratio of explained variation per added degree of freedom to unexplained variation per residual degree of freedom. The same formula holds for nested full-rank linear models with $q$ added parameters and unrestricted dimension $d$: replace $k-1$ by $q$ and $n-k$ by $n-d$. With one additional coefficient, $F=t^2$. An omnibus rejection says that at least one group mean differs; it does not identify which pairs differ, nor control an unadjusted collection of follow-up t-tests. Unequal variances and highly unequal group sizes motivate Welch's ANOVA or suitable robust inference, rather than applying this exact reference distribution by habit.

### Small counts and rank-based alternatives

For a two-by-two table with fixed row totals and a fixed total of successes, the null of equal success probabilities makes the number of successes in the first row hypergeometric. If row sizes are $n_1,n_2$ and there are $m$ successes overall,

```math
P(A=a\mid m)=\frac{\binom{n_1}{a}\binom{n_2}{m-a}}
{\binom{n_1+n_2}{m}}.
```

Fisher's exact test sums the appropriate tail, or, for a common two-sided convention, the probabilities of tables no more likely than the observed one. The convention should be stated because different two-sided definitions need not agree. Unlike a Pearson chi-squared approximation, it does not require large expected cell counts. Conditioning trades away information and can make a test conservative; "exact" means its reference calculation is finite-sample valid under its model, not that it is uniformly best.

The Mann–Whitney statistic counts cross-sample wins, assigning half a win to ties, so it also estimates the probability that a random member of one group exceeds a random member of the other. It is a test of equal distributions under its usual exchangeability null; interpreting it solely as a test of equal medians needs extra shape assumptions. A sign test discards magnitudes and counts positive paired differences, giving a binomial null under independent continuous differences with median zero. Wilcoxon's signed-rank test uses magnitudes through ranks and requires symmetry for its usual location interpretation. Spearman correlation is Pearson correlation of ranks; it detects monotone association and does not establish independence when it is zero. Kendall's tau counts concordant minus discordant pairs. These methods change the question or the assumptions; they are not universal repairs for data that failed a normality check.

### The two-sample Kolmogorov–Smirnov test

The Mann–Whitney test looks for one sample tending to be larger than the other. Two samples can have the same center and still differ in spread or shape. The **Kolmogorov–Smirnov (KS) test** compares the whole distributions. For each value $x$, let $\hat F_A(x)$ be the fraction of sample $A$ that is at most $x$, and define $\hat F_B(x)$ in the same way. The statistic is the largest vertical gap between these two step functions:

```math
D=\max_x|\hat F_A(x)-\hat F_B(x)|.
```

**By hand.** Take $A=1,2,3,5$ and $B=4,6,7,8$. The gap can change only at an observed value, so check those. At $x=3$, three of four values in $A$ are at most 3 and none in $B$ are, a gap of 0.75. At $x=4$ it is $0.75-0.25=0.5$, at 5 it is $1-0.25=0.75$, and then it shrinks to zero. So $D=0.75$.

**Is 0.75 surprising?** If both samples come from the same continuous distribution, every way of choosing which four of the eight ordered values belong to $A$ is equally likely. There are $\binom84=70$ choices, and 16 of them give a gap of at least 0.75. The exact p-value is $16/70\approx0.229$. A gap that looks large is unremarkable with four points per group. Only the order of the values was used, so the null distribution is the same for every continuous distribution.

For large samples of sizes $n$ and $m$, the 5% critical value is approximately

```math
D_{0.05}\approx1.358\sqrt{\frac{n+m}{nm}}.
```

With 1,000 values per sample it is 0.0607. With a million it is 0.0019. This matters in drift monitoring, where the KS test is often run on each feature every day. At a million rows, a shift in the distribution function of a fifth of one percentage point raises an alarm, although it rarely changes a model's accuracy. With 200 features tested at 5%, about ten alarms a day are expected when nothing has changed. Set the alarm on the size of $D$, judged by its effect on the model, and use the p-value only to rule out noise.

Three limits come up in interviews. The test is least sensitive in the tails, where both functions are near 0 or 1. The usual p-value assumes independent values, and repeated rows from the same user break that. With many ties or discrete data the standard p-value is conservative, and a permutation test is the simple alternative.

```python
import numpy as np
from itertools import combinations
def ks_statistic(a, b):
    a, b = np.sort(a), np.sort(b); points = np.concatenate([a, b])
    return np.abs(np.searchsorted(a, points, side="right") / len(a) - np.searchsorted(b, points, side="right") / len(b)).max()
s4_ks = ks_statistic([1, 2, 3, 5], [4, 6, 7, 8]); assert s4_ks == 0.75
s4_all = [ks_statistic([v for v in range(8) if v in pick], [v for v in range(8) if v not in pick]) for pick in combinations(range(8), 4)]
s4_hits = sum(d >= 0.75 for d in s4_all); assert (s4_hits, len(s4_all)) == (16, 70)
print(f"KS: D = {s4_ks}, exact p = {s4_hits / 70:.4f}")
for s4_n in (1000, 10**6): print(f"critical value with {s4_n} per sample: {1.358 * np.sqrt(2 / s4_n):.4f}")
s4_rng = np.random.default_rng(41)
s4_rate = np.mean([ks_statistic(s4_rng.normal(size=1000), s4_rng.normal(size=1000)) > 0.0607 for _ in range(4000)])
print(f"false alarms with equal distributions: {s4_rate:.3f}"); assert 0.03 < s4_rate < 0.06
s4_skill, s4_luck = s4_rng.normal(size=(2, 200000)); s4_kept = s4_skill + s4_luck > 1        # survivorship
print(f"correlation of skill and luck: all {np.corrcoef(s4_skill, s4_luck)[0, 1]:.2f}, survivors {np.corrcoef(s4_skill[s4_kept], s4_luck[s4_kept])[0, 1]:.2f}")
```

### Partial pooling and uncertainty in many groups

Suppose a product has many regions, each with a noisy estimated effect $\hat\theta_j\mid\theta_j\sim\mathcal{N}(\theta_j,s_j^2)$. Independent estimates are noisy in small regions, while one pooled estimate assumes away all heterogeneity. A hierarchical model $\theta_j\sim\mathcal{N}(\mu,\tau^2)$ gives

```math
\mathbb{E}[\theta_j\mid\hat\theta_j]
=w_j\hat\theta_j+(1-w_j)\mu,\qquad
w_j=\frac{\tau^2}{\tau^2+s_j^2},\qquad
v_j=\frac{\tau^2s_j^2}{\tau^2+s_j^2}.
```

Complete the square in $(\hat\theta_j-\theta_j)^2/s_j^2+(\theta_j-\mu)^2/\tau^2$ to obtain the posterior precision $1/s_j^2+1/\tau^2$ and its precision-weighted mean. Noisy regions shrink more; precise regions retain their own evidence. The parameter $\tau$ determines how much heterogeneity is allowed. Estimating $\mu,\tau$ from the same groups is empirical Bayes; treating them as fixed afterwards can understate uncertainty, particularly with few groups. A full hierarchical analysis propagates their posterior uncertainty. If groups are not exchangeable, include relevant covariates or separate hierarchies rather than shrinking unrelated populations together.

**Worked example.** With prior mean 0 and prior standard deviation 1, an observed effect of 2 with standard error 2 shrinks to $2/5=0.4$, while the same observed effect with standard error $1/2$ shrinks to $8/5=1.6$. Selecting the largest raw effects disproportionately selects high-noise regions. Partial pooling reduces that selection instability, but it does not create information or automatically correct a bad sampling protocol.

### Missing data as a model of observation

Let $R=1$ mean that a value is observed. MAR is a statement about $P(R\mid X_{\mathrm{obs}},X_{\mathrm{mis}})$, not a claim that the observed rows look like a random sample. If a laboratory test is more likely to be measured for older patients and age is observed, missingness can be MAR even though the complete cases have a very different age distribution. Under suitable distinctness and ignorability assumptions, likelihood inference integrates out the missing variables using the observed-data likelihood. Under MNAR, the observation process itself depends on unseen values; observed data generally cannot identify that dependence without further restrictions or external information.

For prediction, compare a training-fitted median or mode imputer plus missingness indicators with model-appropriate alternatives. KNN imputation needs scaled, meaningful distances and can be expensive. Iterative imputation models each incomplete variable from the others, but misspecified conditional models can yield implausible completions. Tree implementations may learn a missing-value branch directly. An imputed constant is not a measured value: include an indicator where useful and check whether missingness patterns are stable at deployment. Fit and tune every imputer inside the training folds, including an imputer that never reads labels, because validation covariates also contain information about the validation distribution.

For inference, single imputation treats guessed values as certain and generally makes uncertainty too small. Multiple imputation generates $M$ plausible completed datasets, fits the same estimand in each, and combines within-imputation variance $\bar U$ with between-imputation variance $B$:

```math
\bar Q=\frac1M\sum_mQ_m,\quad
B=\frac1{M-1}\sum_m(Q_m-\bar Q)^2,\quad
T=\bar U+(1+1/M)B.
```

These are Rubin's combining rules, with appropriate degrees-of-freedom adjustments for interval construction. They need proper imputations and an imputation model compatible with the analysis; repeating a deterministic fill does not supply between-imputation uncertainty. For MNAR, vary an explicit sensitivity parameter, such as an offset between missing and observed outcomes, and show when the substantive conclusion changes. No observed-data goodness-of-fit check can certify an untestable missingness assumption.

### Instrumental variables: why the complier qualification matters

For binary assignment $Z$ and treatment uptake $D$, define potential uptakes $D(0),D(1)$. Under instrument independence, exclusion, consistency, and a nonzero first stage,

```math
\frac{\mathbb{E}[Y\mid Z=1]-\mathbb{E}[Y\mid Z=0]}
{\mathbb{E}[D\mid Z=1]-\mathbb{E}[D\mid Z=0]}
=\frac{P(C)\tau_C-P(F)\tau_F}{P(C)-P(F)},
```

where $C$ denotes compliers with $D(1)>D(0)$ and $F$ denotes defiers with $D(1)< D(0)$. Always-takers and never-takers contribute zero uptake difference. **Monotonicity**, $D(1)\ge D(0)$ for every unit, removes defiers and turns the ratio into $\tau_C$. It does not turn it into the population ATE. Without monotonicity, the ratio can be a signed contrast outside the range of either subgroup effect. A valid-looking first stage and a plausible exclusion argument do not supply the missing assumption. The short instrumental-variables paragraph in the causal-inference section states this result in brief. For the full treatment see Angrist and Krueger, [Treatment Effects](https://economics.mit.edu/sites/default/files/publications/Treatment%20Effects.pdf).

### Laboratory: reconstructing the inference calculations

The assertions check exact identities and reference distributions used in the derivations. A simulation is used only to illustrate the variance reduction; the mathematical claims above do not depend on one random run.

```python
def inference_depth_checks():
    import numpy as np
    from scipy import stats
    from math import comb
    n, p = 8, 0.3
    s = np.arange(n + 1)
    pmf = stats.binom.pmf(s, n, p)
    pair_estimate = s * (s - 1) / (n * (n - 1))
    assert np.isclose(pmf @ pair_estimate, p ** 2)
    assert np.isclose(pmf @ ((s / n) ** 2), p ** 2 + p * (1 - p) / n)
    assert np.isclose(np.var([1., 2., 4.], ddof=1) * 2, 14 / 3)
    assert np.isclose(stats.f.sf(4, 1, 12), 2 * stats.t.sf(2, 12))
    masses = [comb(4, a) * comb(4, 4-a) / comb(8, 4) for a in range(5)]
    assert np.isclose(sum(masses), 1)
    assert np.isclose(masses[0] + masses[-1], 1 / 35)
    assert np.isclose(stats.fisher_exact([[0, 4], [4, 0]]).pvalue, 1 / 35)
    assert np.isclose(2 / (1 + 2 ** 2), 0.4)
    assert np.isclose(2 / (1 + 0.5 ** 2), 1.6)
    estimates = np.array([1., 2., 3.])
    total_variance = 0.5 + (1 + 1/3) * estimates.var(ddof=1)
    assert np.isclose(total_variance, 11 / 6)
    gen = np.random.default_rng(404)
    samples = gen.binomial(1, p, (50000, n))
    assert samples.mean(1).var() < samples[:, 0].var() / 7
    print("inference depth: Rao-Blackwell, F=t^2, exact test, pooling, imputation passed")
inference_depth_checks()
```

### Weak instruments: inference must survive a small denominator

A Wald ratio $\widehat\beta=\widehat\Delta_Y/\widehat\Delta_D$ becomes unstable when the first-stage difference $\Delta_D$ is small. The derivative of division contains $1/\Delta_D$ and $1/\Delta_D^2$, so a normal approximation obtained by linearizing around a well-separated denominator can be unreliable when plausible denominators cross zero. A large sample by itself does not guarantee a strong first stage. Report its scale and uncertainty, not only the second-stage coefficient. Instrument exogeneity, exclusion and the interpretation of the effect remain separate assumptions; a robust interval cannot repair an invalid instrument.

One way to avoid dividing by an uncertain first stage is to test a proposed coefficient $\beta_0$ through the reduced-form restriction $\Delta_Y-\beta_0\Delta_D=0$. In an illustrative experiment, assume the estimated pair is jointly Gaussian with known covariance, variances $s_Y^2,s_D^2$ and covariance $s_{YD}$. Under the linear-effect null and valid identifying restrictions,

```math
T(\beta_0)=\frac{(\widehat\Delta_Y-\beta_0\widehat\Delta_D)^2}
{s_Y^2+\beta_0^2s_D^2-2\beta_0s_{YD}}
```

has a one-degree-of-freedom chi-squared null distribution when the denominator is positive. Invert the test to keep every $\beta_0$ not rejected. This is the reduced-form logic behind Anderson–Rubin inference. The idealized known-Gaussian calculation here is exact for its stated model; applied IV implementations estimate a covariance matrix and require their own finite-sample or asymptotic justification, including clustering where relevant. It is not automatically an inference method for arbitrary heterogeneous-effect summaries.

Take $\widehat\Delta_Y=.3$, $\widehat\Delta_D=.02$, $s_Y=.1$, $s_D=.05$ and covariance zero. The ratio is fifteen, but the first-stage signal-to-standard-error ratio is only .4. The two-sided 95% inverted test accepts $\beta$ values satisfying a quadratic inequality. Its leading coefficient is $.02^2-z_{.975}^2(.05^2)<0$, so the confidence set has unbounded tails rather than a conventional bounded interval. Zero is rejected because the reduced form for the outcome is distinguishable from zero; sufficiently large positive or negative coefficients are not ruled out because the instrument barely identifies treatment movement. A disconnected set is a meaningful statement about weak information, not a numerical optimizer failure.

For comparison, delta-method propagation gives a finite standard error for the ratio in this example. Reporting that finite symmetric interval as though the denominator were well identified suppresses the nonregular geometry. Strong-instrument approximations can be useful under their conditions, but a universal first-stage threshold is not a substitute for checking the actual model and inference procedure.

```python
from statistics import NormalDist
import numpy as np

p4_iv_dy, p4_iv_dd = .3, .02
p4_iv_sy, p4_iv_sd, p4_iv_cov = .1, .05, 0.
p4_iv_z = NormalDist().inv_cdf(.975)
p4_iv_coefficients = [p4_iv_dd**2-p4_iv_z**2*p4_iv_sd**2,
                      -2*p4_iv_dy*p4_iv_dd+2*p4_iv_z**2*p4_iv_cov,
                      p4_iv_dy**2-p4_iv_z**2*p4_iv_sy**2]
p4_iv_roots = np.sort(np.roots(p4_iv_coefficients))
def p4_iv_accept(beta):
    variance = p4_iv_sy**2 + beta**2*p4_iv_sd**2 - 2*beta*p4_iv_cov
    return (p4_iv_dy-beta*p4_iv_dd)**2 <= p4_iv_z**2*variance
assert p4_iv_coefficients[0] < 0 and np.all(np.isreal(p4_iv_roots))
assert not p4_iv_accept(0) and p4_iv_accept(-100) and p4_iv_accept(100)
p4_iv_ratio = p4_iv_dy/p4_iv_dd
p4_iv_delta_se = np.sqrt(p4_iv_sy**2/p4_iv_dd**2 +
                         p4_iv_dy**2*p4_iv_sd**2/p4_iv_dd**4)
print('Wald ratio', p4_iv_ratio, 'linearized SE', p4_iv_delta_se)
print('Gaussian reduced-form 95% acceptance tails: beta <=', p4_iv_roots[0],
      'or beta >=', p4_iv_roots[1])
```

**Exercise 4.IV1.** Can an unbounded confidence set coexist with a rejection of a zero effect? **Solution.** Yes. A clear reduced-form outcome association can reject the zero structural coefficient, while an imprecise first stage leaves arbitrarily large magnitudes compatible with the data. The example's disconnected acceptance set does exactly this. Validity of the instrument remains necessary for a causal interpretation.


## Experimentation and causal methods used in industry

Product data-science and applied-science interviews at large technology companies probe a set of methods beyond the classical tests: Bayesian decision rules for experiments, shrinkage of many noisy estimates, quasi-experimental designs when randomization is impossible, models of individual treatment effects, and the variance of ratio metrics. This section derives each with a worked example and states what the method assumes.

### Bayesian A/B decisions with expected loss

Variant A converts 120 of 1,000 users and variant B 140 of 1,000. With uniform Beta(1,1) priors, the posteriors are $p_A\sim\mathrm{Beta}(121,881)$ and $p_B\sim\mathrm{Beta}(141,861)$. The posterior probability that B is better is

```math
P(p_B>p_A\mid D)=\int_0^1f_B(x)F_A(x)\thinspace dx\approx0.908.
```

A probability of 0.908 does not by itself say whether to ship. The expected loss of a decision measures how much conversion is given up, on average over the posterior, if the decision is wrong: shipping B loses $\mathbb E[\max(p_A-p_B,0)]\approx0.00065$, about 0.07 percentage points, while shipping A loses about 2.1 points. A common decision rule ships a variant once its expected loss falls below a threshold of practical indifference, such as 0.1 point. Here B would be shipped. The rule answers the business question directly and degrades gracefully: when two variants are nearly identical, both losses are small and either choice is acceptable, whereas a significance test would keep the experiment running.

Two cautions belong in the answer. The posterior is conditional on the prior and the likelihood; with very little data, an informative prior from past experiments changes the decision, and it should be stated. And continuous monitoring with a Bayesian stopping rule does not control the frequentist false-positive rate; it controls a different quantity, the expected loss under the model. Teams that need a guaranteed error rate use sequential frequentist methods, such as always-valid confidence sequences or group-sequential boundaries.

### Shrinkage: why the sample means are inadmissible

For $d\ge3$ independent normal means observed with unit variance, $x_i\sim\mathcal N(\theta_i,1)$, the James-Stein estimator

```math
\hat\theta^{\mathrm{JS}}=\Big(1-\frac{d-2}{\Vert x\Vert^2}\Big)x
```

has strictly lower total squared error than the vector of sample means $x$ for every value of $\theta$ (James and Stein, 1961). The sample mean is therefore inadmissible in three or more dimensions, even though each coordinate's mean is the best unbiased estimate of that coordinate. The gain is largest when the true means are close to the shrinkage target: with $d=10$ and $\theta=0$, the total risk falls from 10 to exactly 2, since $\mathbb E[1/\chi^2_d]=1/(d-2)$.

The proof uses one identity. **Stein's lemma** says that for $Z\sim\mathcal N(\mu,1)$ and a differentiable function $g$ with $\mathbb E|g'(Z)|$ finite, $\mathbb E[(Z-\mu)g(Z)]=\mathbb E[g'(Z)]$. It follows from integrating by parts, because the derivative of the normal density $\varphi(z-\mu)$ is $-(z-\mu)\varphi(z-\mu)$. Write the estimator as $x-(d-2)x/\Vert x\Vert^2$. Its error is $(x-\theta)-(d-2)x/\Vert x\Vert^2$. Expanding the squared length and taking expectations gives three terms:

```math
\mathbb E\Vert\hat\theta^{\mathrm{JS}}-\theta\Vert^2
=d-2(d-2)\,\mathbb E\Big[\frac{(x-\theta)^\top x}{\Vert x\Vert^2}\Big]+(d-2)^2\,\mathbb E\Big[\frac{1}{\Vert x\Vert^2}\Big].
```

The first term is the risk of $x$ itself. For the middle term, apply Stein's lemma to each coordinate with $g(x)=x_i/\Vert x\Vert^2$. Its partial derivative in $x_i$ is $(\Vert x\Vert^2-2x_i^2)/\Vert x\Vert^4$. Summing over the $d$ coordinates gives $(d-2)/\Vert x\Vert^2$. The middle term becomes $-2(d-2)^2\thinspace\mathbb E[1/\Vert x\Vert^2]$, and the total is

```math
\mathbb E\Vert\hat\theta^{\mathrm{JS}}-\theta\Vert^2=d-(d-2)^2\,\mathbb E\big[1/\Vert x\Vert^2\big]< d .
```

The expectation is finite and positive when $d\ge3$, so the risk is strictly below $d$ for every $\theta$. In one or two dimensions the factor $d-2$ is not positive, and no such gain exists. When $\theta=0$, $\Vert x\Vert^2$ is chi-squared with $d$ degrees of freedom, and the risk equals $d-(d-2)=2$. Shrinkage toward the grand mean rather than zero uses $d-3$ in place of $d-2$. The empirical-Bayes interpretation is the partial-pooling formula of the previous section with the prior variance estimated from the data. In practice this explains why ranking many products, regions or advertisers by raw estimated effects overstates the winners, and why shrinking toward a group mean before ranking improves decisions.

The check computes the Bayesian A/B quantities by numerical integration and simulates the James–Stein risk.

```python
import numpy as np
from scipy import integrate, stats

p4_post_a, p4_post_b = stats.beta(121, 881), stats.beta(141, 861)
p4_prob_b = integrate.quad(lambda x: p4_post_b.pdf(x) * p4_post_a.cdf(x), 0, 1)[0]
p4_loss = lambda sign: integrate.dblquad(
    lambda y, x: max(sign * (x - y), 0) * p4_post_a.pdf(x) * p4_post_b.pdf(y), 0.05, 0.25, 0.05, 0.25)[0]
p4_loss_ship_b, p4_loss_ship_a = p4_loss(1), p4_loss(-1)
assert round(p4_prob_b, 3) == 0.908 and round(p4_loss_ship_b, 5) == 0.00065 and round(p4_loss_ship_a, 3) == 0.021

p4_js_x = np.random.default_rng(45).standard_normal((200000, 10))    # theta = 0, d = 10
p4_js = (1 - 8 / (p4_js_x ** 2).sum(1))[:, None] * p4_js_x
assert abs((p4_js ** 2).sum(1).mean() - 2) < 0.03
print(f"P(B > A) {p4_prob_b:.3f}; expected loss of shipping B {p4_loss_ship_b:.5f}, of shipping A {p4_loss_ship_a:.4f}; "
      f"James-Stein risk {(p4_js ** 2).sum(1).mean():.3f} versus 10")
```

### Difference-in-differences

When a policy is introduced in some units and not others, and randomization was not possible, difference-in-differences compares the change over time in treated units with the change in untreated units:

```math
\hat\tau_{\mathrm{DiD}}=(\bar Y_{T,\text{post}}-\bar Y_{T,\text{pre}})-(\bar Y_{C,\text{post}}-\bar Y_{C,\text{pre}}).
```

If treated cities' weekly orders go from 100 to 130 and control cities' from 80 to 95, the estimate is $30-15=15$ orders per week. The identifying assumption is *parallel trends*: without treatment, the treated group's outcome would have changed by the same amount as the control group's. It is untestable for the post-period, but trends before treatment can be compared, and an event-study plot of the estimated effect at each period relative to adoption shows whether pre-period "effects" are near zero. With staggered adoption, where units adopt at different times, the conventional two-way fixed-effects regression can use already-treated units as controls for later adopters, producing estimates that are weighted averages with possibly negative weights when effects change over time (Goodman-Bacon, 2021); estimators that compare each cohort only with not-yet-treated or never-treated units avoid this.

The same estimate comes out of a regression, which is how it is usually computed with many units and periods. Write $G=1$ for treated units, $P=1$ for the post period, and fit $Y=\alpha+\beta G+\gamma P+\tau\thinspace GP+\varepsilon$. The four group means are $\alpha$ for control before, $\alpha+\gamma$ for control after, $\alpha+\beta$ for treated before and $\alpha+\beta+\gamma+\tau$ for treated after. The treated change is $\gamma+\tau$ and the control change is $\gamma$, so the coefficient on the interaction is the difference in differences. In the city example, $\alpha=80$, $\beta=20$, $\gamma=15$ and $\tau=15$. The regression form makes it easy to add covariates and to compute standard errors. Those must be clustered by unit, because each city contributes many correlated weekly observations, and the number of independent units is the number of cities, not of city-weeks.

```python
import numpy as np

p4_did_rows = [(0, 0, 80.0), (0, 1, 95.0), (1, 0, 100.0), (1, 1, 130.0)]   # (treated, post, mean orders)
p4_did_design = np.array([[1, g, p, g * p] for g, p, _ in p4_did_rows], dtype=float)
p4_did_coef = np.linalg.solve(p4_did_design, np.array([y for _, _, y in p4_did_rows]))
assert np.allclose(p4_did_coef, [80, 20, 15, 15])
# Simpson's paradox: a common half-easy, half-hard mix.
assert np.isclose(0.5 * 0.90 + 0.5 * 0.30, 0.600) and np.isclose(0.5 * 0.95 + 0.5 * 0.40, 0.675)
print("difference-in-differences coefficients (alpha, beta, gamma, tau):", p4_did_coef)
```

### Regression discontinuity and synthetic control

![The cutoff jump is two, but fitting linear projections at a fixed bandwidth retains curvature bias in this constructed example.](../diagrams/publication-rd-bandwidth.svg)

### A cutoff identifies a local limit, not a randomized population

In a sharp regression-discontinuity design, treatment is $D=\mathbf1\lbrace X\ge c\rbrace$ for a running variable $X$. Under consistency and continuity of the conditional potential-outcome means at the cutoff, the jump

```math
\tau(c)=\lim_{x\downarrow c}E[Y\mid X=x]-\lim_{x\uparrow c}E[Y\mid X=x]
```

identifies the average treatment effect at that boundary. The right limit uses treated observations, and the left limit uses controls. Deterministic assignment has no within-$`X`$ propensity overlap; continuity supplies the identifying connection across nearby values. This is a different argument from inverse-propensity weighting. The result does not identify an effect for all credit applicants, all ranked documents, or units far from the threshold without further transport assumptions.

Ask whether people can precisely manipulate the running variable, whether another policy changes at the same cutoff, whether outcome measurement changes there, and whether outcomes or covariates were selected after treatment. A density discontinuity can flag sorting, and predetermined-covariate jumps can challenge comparability. Passing those diagnostics does not prove continuity of the unobserved potential outcomes. Rounded scores can leave no observations arbitrarily near the threshold; the resulting extrapolation needs to be stated.

A local linear estimator fits separate intercepts and slopes on the two sides within bandwidth $h$. With $c=0$, the right fit uses rows $[1,x]$ for $0\le x\le h$, and the left fit uses $-h\le x<0$. Their intercept difference estimates the jump. A kernel changes the weights, not the identification assumption. A narrow bandwidth reduces approximation bias but uses fewer observations and can make the intercept noisy; a wide one estimates the boundary using observations less representative of its limiting behavior.

Consider a data-generating mean

```math
m(x)=2+3x+2\mathbf1\lbrace x\ge0\rbrace+a(x)x^2,
\qquad a(x)=\begin{cases}2,&x<0,\\8,&x\ge0.\end{cases}
```

The true jump is two. Under a continuous uniform design on each half-window, projecting $a x^2$ onto an intercept and a slope gives intercept $-a h^2/6$. Therefore the expected local linear jump is $2-(8-2)h^2/6=2-h^2$: approximately 1 at $h=1$, 1.75 at $h=.5$, and 1.9375 at $h=.25$. More data at fixed bandwidth can make an estimate very precise around the wrong boundary approximation. A conventional standard error for the fitted intercept contrast does not include this approximation bias.

The laboratory fixes the design and uses independent Gaussian noise with known standard deviation. Its conditional standard error follows directly from the linear intercept weights. The printed interval concerns the local linear projection contrast under that working model. Valid inference for the causal limit needs a justified bandwidth/bias procedure, such as robust bias correction under its regularity conditions or an explicit smoothness-bound approach. A high-order global polynomial and a small regression p-value do not supply that justification. In a fuzzy design, the outcome jump is divided by a treatment-probability jump; a weak denominator recreates the weak-instrument problem developed below.

### Build a synthetic control using only the pre-period

![The equal donor mixture fits all three pre-period values and predicts nine after treatment. The gap is causal only under the stated counterfactual assumptions.](../diagrams/publication-synthetic-control.svg)

Suppose the treated unit's three pre-period outcomes are $(3,5,7)$. Donor A has $(2,4,6)$ and donor B has $(4,6,8)$. Nonnegative weights summing to one reproduce the treated trajectory exactly with weights $(.5,.5)$. If post-period donor outcomes are 8 and 10, the synthetic counterfactual is nine. An observed treated outcome of twelve gives a gap of three.

The arithmetic is not the causal argument. The donors must remain untreated and unaffected by spillovers, and the pre-period relationship must remain a defensible model for the treated unit's untreated post-period outcome. If donor B receives a spillover of two, its observed post-outcome becomes twelve. Reusing the correct pre-period weights now predicts ten and understates the original effect by one. If the treated unit instead experiences an unrelated post-period shock of three, exactly the same observed gap can arise with no treatment effect. Perfect pre-fit cannot rule out a new unit-specific shock.

The weight constraints matter. A treated pre-trajectory above both donors is outside their pointwise convex hull. A convex combination cannot fit it. Negative weights or an unconstrained regression may extrapolate, but that changes the statistical model and its sensitivity; a numerical optimizer returning weights does not establish donor comparability. Many weakly identified weight vectors can also fit a short pre-period, leading to different post-period predictions. Inspect fit stability, donor dependence and leave-one-donor sensitivity.

Placebo exercises refit the *whole procedure* after assigning a donor or a false treatment date to be the pseudo-treated unit. Compare post-gaps with pre-fit quality; a placebo with a much worse pre-fit is not automatically comparable. Ratios of post/pre RMS prediction error can help, but a zero pre-error makes the ratio undefined and a tiny denominator unstable. Choose comparability rules before examining the favorable post-period rank.

A rank such as $`(1+\#\lbrace\text{placebo statistics at least as extreme}\rbrace)/(J+1)`$ is a randomization p-value only under an assignment/exchangeability argument that makes these relabelings valid and applies the same fitting/statistic rule to each. In an observational case study, it may be a descriptive reference distribution instead. With two donors there are only three possible unit labels, so even the best single upper-tail rank is $1/3$; many time points do not create more randomized units. A placebo date also requires a defensible time-assignment or stationarity argument. Do not describe either rank as automatically causal inference.

### Laboratory: boundary bias and donor contamination

```python
import numpy as np

from statistics import NormalDist

p4_rd_x = np.linspace(-1, 1, 4000, endpoint=False) + 1/4000
p4_rd_mean = (2+3*p4_rd_x+2*(p4_rd_x >= 0) +
              np.where(p4_rd_x < 0, 2., 8.)*p4_rd_x**2)
p4_rd_sigma = .15
p4_rd_rng = np.random.default_rng(4701)
p4_rd_y = p4_rd_mean + p4_rd_rng.normal(0, p4_rd_sigma, len(p4_rd_x))

def p4_rd_intercept_weights(x):
    design = np.column_stack((np.ones(len(x)), x))
    return np.linalg.solve(design.T@design, design.T)[0]

for p4_rd_h in [1., .5, .25]:
    left = (p4_rd_x >= -p4_rd_h) & (p4_rd_x < 0)
    right = (p4_rd_x >= 0) & (p4_rd_x <= p4_rd_h)
    wl, wr = p4_rd_intercept_weights(p4_rd_x[left]), p4_rd_intercept_weights(p4_rd_x[right])
    expected = wr@p4_rd_mean[right]-wl@p4_rd_mean[left]
    estimate = wr@p4_rd_y[right]-wl@p4_rd_y[left]
    standard_error = p4_rd_sigma*np.sqrt(wr@wr+wl@wl)
    assert abs(expected-(2-p4_rd_h**2)) < 1e-5
    p4_rd_z = NormalDist().inv_cdf(.975)
    projection_interval = (estimate-p4_rd_z*standard_error, estimate+p4_rd_z*standard_error)
    print('RD bandwidth', p4_rd_h, 'mean contrast', expected,
          'one noisy contrast', estimate, 'working-model SE', standard_error,
          '95% known-noise projection interval (not causal-jump interval)', projection_interval)

p4_donor_a = np.array([2., 4., 6.])
p4_donor_b = np.array([4., 6., 8.])
p4_treated_pre = np.array([3., 5., 7.])
p4_difference = p4_donor_a-p4_donor_b
p4_weight_a = float(np.clip(p4_difference@(p4_treated_pre-p4_donor_b) /
                             (p4_difference@p4_difference), 0, 1))
assert p4_weight_a == .5
assert np.allclose(p4_weight_a*p4_donor_a+(1-p4_weight_a)*p4_donor_b, p4_treated_pre)
p4_counterfactual = p4_weight_a*8+(1-p4_weight_a)*10
assert p4_counterfactual == 9 and 12-p4_counterfactual == 3
p4_contaminated_counterfactual = p4_weight_a*8+(1-p4_weight_a)*12
assert 12-p4_contaminated_counterfactual == 2
```

**Exercise 4.RD1.** A sharp-cutoff study finds an outcome jump and a simultaneous change in outcome logging. Is continuity of treatment assignment enough? **Solution.** No. The observed jump may include a measurement discontinuity. The potential outcomes and observation process relevant to the estimand need a defensible connection across the cutoff. Audit or redesign measurement before interpreting the jump as a treatment effect.

**Exercise 4.SC1.** Four placebo units and the treated unit all have comparable pre-fit, and the treated statistic is most extreme. Is a descriptive upper-tail rank below .05 possible? **Solution.** No: its finest rank is $1/5=.2$. Calling hundreds of post-period observations independent placebos does not change the number of eligible unit assignments. Whether the rank is a valid p-value also needs the assignment/exchangeability assumptions.


## Delayed outcomes: censoring is part of the likelihood

A conversion, failure or recovery is not merely a binary label waiting to be filled in. There is a time-to-event variable $T\ge0$. At extraction time, an example may have been observed only until time $C$. We see $U=\min(T,C)$ and $\delta=\mathbf{1}\lbrace T\le C\rbrace$, together with covariates $X$. An event at day three is an observed failure at three; a person still event-free when observation ends at three is right-censored. Calling both examples “no event within seven days” invents information for the censored person.

The survival function is $S(t)=P(T>t)$, the density is $f(t)=-S'(t)$ where differentiable, and the hazard is the instantaneous conditional event rate

```math
h(t)=\lim_{\Delta\downarrow0}\frac{P(t< T\le t+\Delta\mid T>t)}{\Delta}
=\frac{f(t)}{S(t)}.
```

Since $S'(t)/S(t)=-h(t)$, integration gives $S(t)=\exp(-H(t))$, where $H(t)=\int_0^th(u)\thinspace du$ is cumulative hazard. A hazard has units of inverse time; it is not an event probability. A constant hazard $\lambda$ gives an exponential event time and a seven-day event probability $1-e^{-7\lambda}$. Doubling the hazard does not double that probability except approximately when events are rare over the horizon.

Under independent censoring conditional on the modeled covariates, the part of the observed-data likelihood involving the event distribution is

```math
\prod_i f(U_i\mid X_i)^{\delta_i}S(U_i\mid X_i)^{1-\delta_i}.
```

An event contributes density at its observed time; a censored observation contributes the probability of surviving until its last observation. The censoring factors can be separated under the stated independence model. If high-risk users are selectively lost to follow-up for unobserved reasons, this factorization does not justify ignoring that selection. Administrative censoring at a fixed extraction date is easier to defend, but calendar trends and covariate-dependent inclusion still matter.

### Derive the Kaplan–Meier estimator from risk sets

![Observed events reduce the estimated survival curve. Censoring changes subsequent risk sets without creating an event.](../diagrams/publication-survival.svg)

Let distinct observed event times be $t_1< \cdots< t_J$. Immediately before $t_j$, let $n_j$ be the number still under observation and event-free, and let $d_j$ experience the event at that time. The conditional survival proportion at that step is $1-d_j/n_j$. Multiplying conditional survival probabilities yields

```math
\widehat S(t)=\prod_{j:t_j\le t}\left(1-\frac{d_j}{n_j}\right).
```

A censored person leaves later risk sets but creates no artificial event. For four observations with times $(1,2,3,4)$ and event indicators $(1,0,1,0)$, the first event has risk set four, giving survival $3/4$. Censoring at time two leaves two at risk just before time three. The next event multiplies survival by $1-1/2$, giving $3/8$. The naive event fraction $2/4$ would imply survival $1/2$, which answers neither the same time-specific question nor the same censored-data estimation problem.

At tied times, specify the observation convention. In the code below, individuals censored at a time remain in that instant's risk set; events are counted before those censoring removals. When time is rounded into coarse bins, discrete-time modeling may describe the observations more faithfully than an imagined continuous ordering. Past the last informative event time, a flat Kaplan–Meier curve does not establish that the population has no future risk. Tail estimates become unstable as the risk set shrinks.

### Proportional hazards and discrete-time event models

The Cox model writes $h(t\mid x)=h_0(t)e^{x^\top\beta}$. At an event time with one event and a specified risk set $R_j$, conditioning on who fails removes the common baseline hazard, giving a partial-likelihood contribution

```math
\frac{e^{x_j^\top\beta}}{\sum_{i\in R_j}e^{x_i^\top\beta}}.
```

This is a softmax over the current risk set. Its gradient is the event covariate minus the risk-set weighted mean covariate. Different events have different candidate sets. Ties require a specified approximation or exact treatment. A hazard ratio $e^{\beta_k}$ assumes proportional hazards for the corresponding covariate contrast; it is not an unconditional risk ratio and does not automatically have a causal interpretation. Baseline hazard estimation is needed to turn relative hazards into survival probabilities.

For logged daily behavior, model the discrete hazard $q_t(x)=P(T=t\mid T\ge t,X=x)$. An example observed event-free through day $u-1$ and failing on day $u$ contributes $\prod_{t< u}(1-q_t)q_u$. A censored observation contributes only the survived intervals. Under a proportional-hazards model $h(t\mid x)=h_0(t)e^{x^\top\beta}$ with fixed covariates over each interval, integrating the baseline hazard over that interval gives the complementary-log-log link $\log[-\log(1-q_t)]=\alpha_t+x^\top\beta$. Logistic discrete hazards are also useful, but are a different model. Construct person-period training rows only for intervals genuinely observed; adding rows after censoring leaks a fabricated outcome process.

For ML evaluation, the concordance index asks about ordering among comparable event times and can fail to assess probability calibration. A time-specific Brier score assesses predicted survival probabilities, but censoring requires an eligible observation rule or weighting by a modeled censoring survival function. Weight clipping stabilizes variance while changing the estimator. Report the horizon, censoring assumptions and effective support instead of giving one apparently universal “survival accuracy.”

### Competing risks: an event can prevent another event

Let $J$ identify the cause of an event. A cause-specific hazard $h_j(t)$ conditions on still being free of *all* events. With two constant hazards $\lambda_1=.1$ and $\lambda_2=.2$ per day, overall survival is $S(t)=e^{-.3t}$. The observed cumulative incidence of cause one is

```math
F_1(t)=\int_0^t S(u)\lambda_1\thinspace du
=\frac{.1}{.3}(1-e^{-.3t}),
```

and cause two has the analogous fraction $.2/.3$. At seven days, $F_1\approx.2925$, $F_2\approx.5850$ and $S\approx.1225$; the three sum to one. Treating cause two as if it were ordinary independent censoring and reporting $1-e^{-.1t}$ gives about .5034 instead. That is not the observed probability of cause one. It is a different model quantity in a hypothetical world where cause two is removed while cause one's hazard is held fixed. A causal claim about such removal needs additional assumptions.

The nonparametric cumulative-incidence calculation uses the same risk sets as product-limit survival. At a distinct event time with $n$ at risk, $d_1,d_2$ events and previous survival $S_-$, increment cause $j$'s cumulative incidence by $S_-d_j/n$, then multiply survival by $1-(d_1+d_2)/n$. Censorings remove later risk-set members without directly incrementing a cause. This is the Aalen–Johansen calculation in this simple competing-risk setting.

For four people, suppose cause one occurs at time one, cause two at time two, one person is censored at time three, and the last has cause one at time four. At time one, $F_1$ increases by $1/4$ and survival becomes $3/4$. At time two, $F_2$ increases by $(3/4)/3=1/4$ and survival becomes $1/2$. The censoring creates no event. The last event then contributes $(1/2)/1$ to $F_1$, so the estimates end at $F_1=.75$, $F_2=.25$, $S=0$. The last increment is based on one remaining subject and is highly uncertain. Correct risk-set arithmetic does not create a precise tail estimate.

### A censoring-weighted Brier score with every contribution visible

For a single event time, a fixed survival prediction $\widehat S(\tau\mid X)$ targets the binary label $\mathbf1\lbrace T>\tau\rbrace$. Let $G(t\mid X)=P(C>t\mid X)$ be censoring survival. Under conditional independent censoring and adequate support, an inverse-censoring-weighted score is

```math
\frac1n\sum_i\left[
\frac{\mathbf1\lbrace U_i\le\tau,\delta_i=1\rbrace\widehat S_i(\tau)^2}{G(U_i-\mid X_i)}
+\frac{\mathbf1\lbrace U_i>\tau\rbrace(1-\widehat S_i(\tau))^2}{G(\tau\mid X_i)}
\right].
```

A known event by the horizon supplies label zero. A person observed beyond it supplies label one. Someone censored before it supplies neither outcome; their contribution is zero, and the weights make the observed eligible people represent the missing cases under the stated model. The average still divides by the original $n$, not by the number of nonzero terms. Ties require compatible event/censoring conventions. The displayed formula uses the usual continuous-time interpretation and left-limit event weights.

For $n=4$, horizon three, and prediction .6 for every person, take one observed event at one, one censoring at two, and two people observed beyond three. If the specified censoring model gives $G(1-)=.8$ and $G(3)=.5$, the contributions are $.36/.8=.45$, zero, and $.16/.5=.32$ twice. The score is $.2725$. An available-case average divides a different sum by three and generally targets a selected population. This four-person calculation illustrates the estimator; it is not a claim that its realized value equals the unknown population Brier risk.

Estimating $G$ adds uncertainty and model assumptions. Prediction selection and fitting must also respect evaluation splits. Near-zero $G$ creates unstable weights, and no weighting method identifies a horizon beyond observation support. Clipping changes the estimator. Although the population unweighted Brier risk is bounded, an individual weighted contribution and a finite-sample weighted estimate can exceed one; silently clipping the final score would change its interpretation. For a cause-specific cumulative-incidence prediction, construct the corresponding cause indicator and observation weights rather than treating all other causes as missing labels.

```python
import math
import numpy as np

p4_cr_survival = math.exp(-.3*7)
p4_cr_f1 = (.1/.3)*(1-p4_cr_survival)
p4_cr_f2 = (.2/.3)*(1-p4_cr_survival)
assert math.isclose(p4_cr_survival+p4_cr_f1+p4_cr_f2, 1)
assert p4_cr_f1 < 1-math.exp(-.1*7)
p4_cr_s, p4_cr_incidence = 1., np.zeros(2)
for p4_cr_risk, p4_cr_events in [(4, np.array([1, 0])),
                                (3, np.array([0, 1])),
                                (1, np.array([1, 0]))]:
    p4_cr_incidence += p4_cr_s*p4_cr_events/p4_cr_risk
    p4_cr_s *= 1-p4_cr_events.sum()/p4_cr_risk
assert np.allclose(p4_cr_incidence, [.75, .25]) and p4_cr_s == 0
p4_ipcw_terms = [.6**2/.8, 0., (1-.6)**2/.5, (1-.6)**2/.5]
assert math.isclose(sum(p4_ipcw_terms)/4, .2725)
print('Competing incidence and censoring-weighted Brier contributions: pass')
```

**Exercise 4.CR1.** Does a cause-one hazard ratio of two imply twice the observed probability of cause one by a fixed horizon? **Solution.** No. Cumulative incidence integrates that hazard against survival from all causes. Both nonlinearity over time and competing hazards affect the probability. State the horizon and competing-risk estimand before interpreting a relative hazard.


### Interview simulation: the conversion model that improves by waiting

**Prompt.** A seven-day conversion model trained on yesterday's impressions has excellent offline accuracy and poor calibration a week later. Design a corrected dataset and explain whether survival modeling is necessary.

**Worked answer.** Yesterday's impressions have not completed the seven-day window, so marking unobserved conversions as negatives creates false negatives concentrated among slower converters. First define exposure identity, label horizon, availability time and extraction cutoff. A straightforward binary solution trains only on impressions whose full seven-day window and ingestion allowance have completed. This may lag current behavior but makes the label definition coherent. Compare cohorts and monitor the delay distribution.

A survival model can use incomplete follow-up, but now event times and censorship become part of the likelihood. It does not make arbitrary missing outcomes harmless. Model calendar/context effects, consider competing events and evaluate seven-day probabilities on mature cohorts. If a purchase cancels exposure eligibility or account deletion removes later observation, decide whether it is a competing event, a change in the estimand or censoring with defensible assumptions. A survival method is justified by the observation model, not by a desire to use every row.

**Follow-up.** Does an increase in daily hazard always imply an increase in eventual conversion? Not under arbitrary competing events or changes in the population. Specify which event, which conditioning population and which competing-risk model. Treating a competing event as independent censoring estimates a different hypothetical quantity from the observed cumulative incidence.

## Orthogonal causal estimation: derive the robustness claim

Let $A\in\lbrace0,1\rbrace$ be treatment, $Y$ outcome and $X$ pretreatment covariates. Under consistency, conditional exchangeability and positivity, the average treatment effect is $\theta=E[m_1(X)-m_0(X)]$, where $m_a(x)=E[Y\mid A=a,X=x]$ and $e(x)=P(A=1\mid X=x)$. These assumptions identify an observational causal effect; a flexible regression algorithm does not supply them.

Write $W=(X,A,Y)$ for a single observed record. The propensity and the two conditional outcome means are called **nuisance functions** because they help estimate the treatment effect but are not the target themselves. For candidate functions $\widehat m_a$ and $\widehat e$, define the augmented inverse-propensity score

```math
\psi(W)=\widehat m_1(X)-\widehat m_0(X)
+\frac{A[Y-\widehat m_1(X)]}{\widehat e(X)}
-\frac{(1-A)[Y-\widehat m_0(X)]}{1-\widehat e(X)}.
```

Condition on $X=x$, treating fitted nuisance functions as fixed for this calculation. The expectation of its treatment-one terms is $\widehat m_1+e(m_1-\widehat m_1)/\widehat e$. The control terms have the analogous expression. Subtract the true conditional effect and simplify:

```math
E[\psi\mid X]-[m_1-m_0]
=(\widehat e-e)
\left(\frac{\widehat m_1-m_1}{\widehat e}
+\frac{\widehat m_0-m_0}{1-\widehat e}\right).
```

Thus the population bias vanishes if the propensity is correct or if both outcome regressions are correct, subject to nonzero denominators and integrability. This is the double-robustness statement. At the truth, the first-order derivative in either nuisance direction is zero, often called Neyman orthogonality. It does not mean arbitrary nuisance estimates give an unbiased finite-sample estimator. Large errors in both components, poor overlap, overfitting or an unidentified causal estimand still cause failure.

### Why sample splitting is more than validation hygiene

If a model learns a training observation's noise and then uses that same observation in the residual correction, a simple fixed-nuisance conditional-expectation argument no longer applies. In cross-fitting, split observations into folds, fit nuisance models on other folds, evaluate the score on each held-out fold and average those scores. Every observation contributes an evaluation score while its nuisance fit excludes it. Group and temporal restrictions must also hold: holding out a row while retaining the same user's near-duplicate future record does not create independent evaluation.

Under appropriate regularity, overlap and moment conditions, a product of nuisance estimation errors that is $o_p(n^{-1/2})$ makes the bias remainder negligible for root-$`n`$ inference. A common sufficient rate illustration is that each nuisance converges faster than $n^{-1/4}$ in the relevant norm. This is not a universal guarantee for every ML model or loss. Some special cases need weaker conditions; weak overlap needs stronger care. State the result being invoked rather than quoting “machine learning plus cross-fitting gives valid confidence intervals.”

A conventional estimated standard error is the sample standard deviation of cross-fitted scores divided by $\sqrt n$, under the applicable iid asymptotic conditions. Clustered or serially dependent data need a variance calculation and sample split matching their dependence. Estimated propensities near zero or one create large correction terms. Clipping makes the estimator numerically manageable but changes the double-robustness expression unless the clipping is asymptotically inactive or the resulting bias is analyzed. A positivity violation is an identification problem, not a tuning inconvenience.

### A worked confounding example

Suppose half the population is in each of two strata. In stratum zero, $e=.2$, $m_0=0$ and $m_1=2$. In stratum one, $e=.8$, $m_0=10$ and $m_1=12$. The causal effect is two in both strata. However, treated observations are mostly high-baseline individuals: $E[Y\mid A=1]=.2\cdot2+.8\cdot12=10$. Controls are mostly low-baseline individuals: $E[Y\mid A=0]=.8\cdot0+.2\cdot10=2$. The naive difference is eight.

Use outcome guesses $\widehat m_0=\widehat m_1=0$ and the correct propensities. The score correction restores the ATE to two in population, although residual variance may be high. Use the correct outcome functions and guessed propensity .5: conditional residual means are zero, so the result again equals two. Guess both outcome functions as zero and propensity .5: the result becomes eight, exposing the need for at least one correct nuisance component. The exact finite-support laboratory below checks all three statements without simulation noise.

**Exercise 4.P1 (changing the estimand).** If observations with propensity below .1 or above .9 are removed, is the resulting effect necessarily the original population ATE? **Solution.** No. It is an effect for the retained population under the revised sampling and identification assumptions. If treatment effects vary by covariates, removing poor-overlap strata changes their weights and the target. Report the overlap population or define a transport/reweighting argument; do not silently preserve the old label.

**Exercise 4.P2 (risk-set arithmetic).** Five subjects remain just before an event time; one event and two censorings occur at that recorded time. Under the stated event-before-censoring convention, what is the survival multiplier? **Solution.** $1-1/5=4/5$. Remove the event and the two censorings for later risk sets. If the observation process implies a different within-bin ordering, the time-resolution model must be reconsidered.

**Exercise 4.P3 (two wrong models).** Is double robustness a claim that the better of two wrong nuisance models is automatically used? **Solution.** No. The bias is the displayed product involving both errors. A smaller error can reduce the product, but no selector switches to a correct estimator if both are wrong. Dependence, identification and support assumptions are separate from this algebra.

**Exercise 4.P4 (event probability).** A constant event hazard is .1/day. Compute seven-day survival and event probability. **Solution.** Survival is $e^{-.7}\approx.4966$ and event probability is about .5034. The quantity $.1\cdot7=.7$ is cumulative hazard, not probability. Replacing the exponential relation by this linear approximation is poor at this horizon.

### Laboratory: censoring and causal-score algebra

```python
import math
import numpy as np


def p4_kaplan_meier(times, events):
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=float)
    if t.ndim != 1 or t.shape != e.shape or len(t) == 0:
        raise ValueError('nonempty paired one-dimensional observations required')
    if np.any(~np.isfinite(t)) or np.any(t < 0) or np.any((e != 0) & (e != 1)):
        raise ValueError('invalid time or event indicator')
    survival = 1.0
    result = []
    for time in np.unique(t[e == 1]):
        at_risk = int(np.sum(t >= time))
        failures = int(np.sum((t == time) & (e == 1)))
        survival *= 1.0-failures/at_risk
        result.append((float(time), survival, at_risk, failures))
    return result

p4_km = p4_kaplan_meier([1, 2, 3, 4], [1, 0, 1, 0])
assert p4_km == [(1.0, .75, 4, 1), (3.0, .375, 2, 1)]
try:
    p4_kaplan_meier([1], [1.5])
except ValueError:
    pass
else:
    raise AssertionError('fractional event indicators must not be truncated')
assert math.isclose(1-math.exp(-.7), .5034146962085905)

# Exact expectation over X and treatment; Y equals its conditional mean here.
def p4_score_mean(guess_e, guess_m0, guess_m1):
    result = 0.0
    for x, true_e in [(0, .2), (1, .8)]:
        for treatment, prob_a in [(0, 1-true_e), (1, true_e)]:
            y = 10*x + 2*treatment
            ehat = guess_e(x)
            m0hat, m1hat = guess_m0(x), guess_m1(x)
            score = (m1hat-m0hat + treatment*(y-m1hat)/ehat
                     -(1-treatment)*(y-m0hat)/(1-ehat))
            result += .5*prob_a*score
    return result

assert math.isclose(p4_score_mean(lambda x: .2+.6*x, lambda x: 0, lambda x: 0), 2)
assert math.isclose(p4_score_mean(lambda x: .5, lambda x: 10*x, lambda x: 10*x+2), 2)
assert math.isclose(p4_score_mean(lambda x: .5, lambda x: 0, lambda x: 0), 8)
print('Kaplan-Meier risk sets and exact double-robustness counterexamples: pass')
```


## Large-sample theory and where it breaks

The maximum-likelihood section states that the estimator is consistent and asymptotically normal, and names the sandwich covariance; the testing sections state Bonferroni, Holm and Benjamini–Hochberg; the bootstrap section says the method "can fail". An expert interview asks for the arguments behind these statements, because the arguments say when they hold. This section derives the asymptotics of maximum likelihood and their misspecified form, the three classical likelihood tests and Wilks's theorem with its boundary failure, the high-dimensional regime in which classical asymptotics are wrong, the proof that Benjamini–Hochberg controls the false discovery rate, the logic and failure of the bootstrap, influence functions, and the sensitivity analysis that every observational claim needs.

### Consistency, asymptotic normality and misspecification

Let $x_1,\ldots,x_n$ be independent draws from a distribution $P$ that need not belong to the model $\lbrace p_\theta\rbrace$, and let $\hat\theta$ maximise $\ell_n(\theta)=\frac1n\sum_i\log p_\theta(x_i)$. By the law of large numbers $\ell_n(\theta)\to\ell(\theta)=\mathbb E_P\log p_\theta(X)$, and $\ell(\theta)=-D_{\mathrm{KL}}(P\Vert p_\theta)+\mathrm{const}$. The maximiser of the limit is the **KL projection** $\theta^\ast$ of $P$ onto the model, which equals the true parameter when the model is correct. *Consistency (Wald's argument, sketched).* If the convergence of $\ell_n$ to $\ell$ is uniform over a compact parameter set, $\ell$ is upper semicontinuous, and $\theta^\ast$ is the unique maximiser of $\ell$, then for every $\epsilon>0$ the gap $\ell(\theta^\ast)-\sup_{\Vert\theta-\theta^\ast\Vert\ge\epsilon}\ell(\theta)$ is positive, and once the uniform error is below half of it the maximiser of $\ell_n$ must lie within $\epsilon$ of $\theta^\ast$. $\square$ Both hypotheses matter: without identifiability (a mixture's label symmetry, an over-parameterised network) there is no single limit, and without uniformity a sequence of increasingly spiky densities can make $\ell_n$ unbounded, which is the degeneracy of Gaussian mixtures in Chapter 10.

*Asymptotic normality.* Write $S_n(\theta)=\nabla\ell_n(\theta)$ for the gradient of the average log likelihood. Suppose the maximizer $\hat\theta$ is interior so that $S_n(\hat\theta)=0$. Integrate the derivative of the score along the segment from $\theta^\ast$ to $\hat\theta$. This gives
$0=S_n(\theta^\ast)+H_n(\hat\theta-\theta^\ast)$, with $H_n=\int_0^1\nabla^2\ell_n(\theta^\ast+t(\hat\theta-\theta^\ast))\thinspace dt$. Using the integrated Hessian avoids assuming that all components of the score share one intermediate point. If $\hat\theta$ is consistent, the Hessians converge uniformly near $\theta^\ast$, and the limiting expected Hessian is continuous there, then $-H_n$ converges to $A=-\mathbb E_P\nabla^2\log p_{\theta^\ast}(X)$. Assume $A$ is invertible. If differentiating inside the expectation is valid, the score has mean zero at the interior population maximizer. With independent identically distributed data and finite score covariance $`B=\mathrm{Cov}_P(\nabla\log p_{\theta^\ast}(X))`$, the central limit theorem gives $\sqrt n S_n(\theta^\ast)\Rightarrow\mathcal N(0,B)$. Solving the score equation multiplies this random limit by $A^{-1}$, so

```math
\sqrt n(\hat\theta-\theta^\ast)\Rightarrow\mathcal N\big(0,A^{-1}BA^{-1}\big).
```

When the model is correct, the information identity of Chapter 3 gives $A=B=F$ and the covariance collapses to $F^{-1}$. When it is wrong, $A\ne B$ in general and the model-based standard errors, computed from $A^{-1}$ alone, are wrong, while the **sandwich** $A^{-1}BA^{-1}$ (Huber 1967, White 1982) remains valid for the projection parameter. The same expansion covers smooth M-estimators when the minimiser is interior and the consistency, curvature and score conditions hold. In that case $A$ is the Hessian of the expected loss and $B$ the covariance of the per-example gradient. For least squares, $A^{-1}BA^{-1}$ becomes $(X^\top X)^{-1}X^\top\mathrm{diag}(e_i^2)X(X^\top X)^{-1}$, the heteroscedasticity-consistent (HC0) covariance; its small-sample variants HC1–HC3 inflate the residuals to reduce downward bias. Two cautions accompany it. A valid standard error for $\theta^\ast$ does not make $\theta^\ast$ the quantity of interest; under misspecification it is the best approximation in KL, not a causal or structural parameter. And clustered data need the score covariance $B$ computed over clusters, which is the cluster-robust variance behind the "resample the independent unit" rule of the bootstrap section.

```python
import numpy as np, math
from scipy import stats
from threadpoolctl import threadpool_limits   # small matrices: one BLAS thread avoids oversubscription

# Misspecification: model-based versus sandwich standard errors under heteroscedastic noise.
def st_sandwich(seed=401, n=200, reps=4000):
    g = np.random.default_rng(seed)
    cover_model = cover_sand = 0
    for r in range(reps):
        x = g.uniform(-1, 1, n); X = np.column_stack([np.ones(n), x])
        y = 1.0 + 2.0 * x + np.abs(x) * 3 * g.standard_normal(n) * (x > 0) + 0.3 * g.standard_normal(n)
        XtX_inv = np.linalg.inv(X.T @ X); b = XtX_inv @ X.T @ y; e = y - X @ b
        se_model = math.sqrt((e @ e / (n - 2)) * XtX_inv[1, 1])
        meat = (X * e[:, None] ** 2).T @ X
        se_sand = math.sqrt((XtX_inv @ meat @ XtX_inv)[1, 1])
        cover_model += abs(b[1] - 2.0) <= 1.96 * se_model
        cover_sand += abs(b[1] - 2.0) <= 1.96 * se_sand
    print(f'slope 95% intervals, n={n}, {reps} reps: model-based coverage {cover_model/reps:.3f}, sandwich (HC0) {cover_sand/reps:.3f}')
with threadpool_limits(1):
    st_sandwich()
```

With noise whose spread grows with $x$ on one side, 4,000 replications of a 200-point regression give model-based 95 percent intervals for the slope that cover the true value only 85.2 percent of the time, while sandwich intervals cover 94.1 percent.

### The likelihood trinity and Wilks's theorem

To test $H_0:\theta=\theta_0$ for a $k$-dimensional parameter of a correct model, three statistics use the same quadratic approximation of the log-likelihood $L_n=n\ell_n$ at different points. The **Wald** statistic measures the distance of the estimate from the null in the metric of the information, $W=n(\hat\theta-\theta_0)^\top F(\hat\theta)(\hat\theta-\theta_0)$. The **score** (Rao, Lagrange-multiplier) statistic measures the slope at the null, $R=\frac1n\nabla L_n(\theta_0)^\top F(\theta_0)^{-1}\nabla L_n(\theta_0)$, and needs no fit of the full model. The **likelihood ratio** is $\Lambda=2(L_n(\hat\theta)-L_n(\theta_0))$.

**Theorem (Wilks).** Under the regularity conditions of the previous subsection, with $\theta_0$ in the interior of the parameter space, all three converge in distribution to $\chi^2_k$ under $H_0$, and they differ by $o_p(1)$. *Proof.* Expand $L_n$ around $\hat\theta$, where its gradient vanishes: $L_n(\theta_0)=L_n(\hat\theta)-\frac n2(\hat\theta-\theta_0)^\top\hat A(\hat\theta-\theta_0)+o_p(1)$, with $\hat A\to F$. Hence $\Lambda=n(\hat\theta-\theta_0)^\top F(\hat\theta-\theta_0)+o_p(1)=W+o_p(1)$. By asymptotic normality, $\sqrt nF^{1/2}(\hat\theta-\theta_0)\Rightarrow\mathcal N(0,I_k)$, whose squared norm is $\chi^2_k$. The score statistic agrees because $\nabla L_n(\theta_0)/\sqrt n\approx\sqrt nF(\hat\theta-\theta_0)$ by the same expansion. For a composite null with $r$ restrictions the limit is $\chi^2_r$. $\square$

The three differ in finite samples and in invariance: the likelihood ratio is invariant to reparameterisation, the Wald statistic is not (testing $\theta=1$ and $\log\theta=0$ can give different Wald p-values), and Wald intervals can be absurd near a boundary, which is why profile-likelihood intervals are preferred for variance components and odds ratios near zero or one. Nested-model comparisons in the ANOVA section above and in Chapter 7's logistic regression deviance are likelihood-ratio tests.

**Boundary failure.** The proof needs $\theta_0$ in the interior, because the expansion assumes $\hat\theta$ can fall on either side of $\theta_0$. Testing whether a variance component is zero, whether a mixture weight is zero, or whether a constrained mean $\mu\ge0$ equals zero violates this. In the last case, with Gaussian data of unit variance, $\hat\mu=\max(\bar x,0)$, so $\Lambda=n\max(\bar x,0)^2$: half the time it is exactly zero and half the time it is the square of a standard normal. Its null law is the mixture $\tfrac12\chi^2_0+\tfrac12\chi^2_1$ (Self and Liang 1987), and using the $\chi^2_1$ critical value halves the test's size. The correct 5 percent critical value is the 90 percent quantile of $\chi^2_1$.

```python
# Wilks's theorem holds in the interior and fails on the boundary.
def st_wilks(seed=402, reps=20000):
    g = np.random.default_rng(seed)
    n = 50
    xbar = g.standard_normal((reps, n)).mean(axis=1)                 # data from the null mu = 0
    lr_two = n * xbar**2                                             # unconstrained mu
    lr_bdry = n * np.maximum(xbar, 0)**2                             # constraint mu >= 0
    c = stats.chi2.ppf(0.95, 1)
    print(f'LR test at nominal 5%: interior null {np.mean(lr_two > c):.4f}; boundary null with chi2(1) '
          f'{np.mean(lr_bdry > c):.4f}; with the mixture 0.5 chi2(0) + 0.5 chi2(1) critical value '
          f'{np.mean(lr_bdry > stats.chi2.ppf(0.90, 1)):.4f}')
st_wilks()
```

Over 20,000 null data sets of size 50, the interior likelihood-ratio test rejects at rate 0.0497. On the boundary the $\chi^2_1$ critical value rejects at only 0.0238, and the mixture critical value restores 0.0483.

### When the dimension grows with the sample: classical asymptotics fail

The expansions above hold with the dimension $p$ fixed as $n\to\infty$. Modern problems have $p$ comparable to $n$, and then the remainder terms are not negligible. Sur and Candès (2019, [arXiv:1803.06964](https://arxiv.org/abs/1803.06964)) analyse logistic regression with independent Gaussian features when $p/n\to\kappa$. Their results, stated here from the paper's abstract and not derived, are that the maximum-likelihood estimate exists only below a phase-transition curve in $\kappa$ and the signal strength; that where it exists it is biased away from zero by a factor $\alpha>1$ that their theory predicts; that its variance is larger than the inverse Fisher information; and that the likelihood-ratio statistic for a null coefficient is a rescaled $\chi^2_1$, so tests calibrated by Wilks's theorem are anti-conservative. The mechanism is the same as the Marčenko–Pastur spreading of Chapter 10: with $p/n$ fixed, the empirical curvature is not close to its expectation, and the fitted model separates the training data more than the true one does. Regularisation and debiasing, not classical standard errors, are the tools in this regime; they recur in Chapter 7's lasso theory and Chapter 12's high-dimensional regression.

```python
# High-dimensional logistic regression: the MLE is inflated and the LR test is anti-conservative.
def st_logistic_mle(X, y, iters=50):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p)
        step = np.linalg.solve((X * W[:, None]).T @ X, X.T @ (y - p)); b += step
        if np.abs(step).max() < 1e-10: break
    p = 1 / (1 + np.exp(-X @ b))
    return b, np.sum(y * np.log(p) + (1 - y) * np.log1p(-p))
def st_sur_candes(seed=403, n=1000, p=200, reps=100):
    g = np.random.default_rng(seed)
    beta = np.zeros(p); beta[: p // 2] = 1.0; beta *= math.sqrt(5.0 / (beta @ beta))   # Var(x^T beta) = 5
    slopes, rej = [], 0
    for r in range(reps):
        X = g.standard_normal((n, p)); y = (g.uniform(size=n) < 1 / (1 + np.exp(-X @ beta))).astype(float)
        b, ll = st_logistic_mle(X, y)
        slopes.append((b[: p // 2] @ beta[: p // 2]) / (beta[: p // 2] @ beta[: p // 2]))
        _, ll0 = st_logistic_mle(X[:, :-1], y)                         # last coefficient is truly zero
        rej += 2 * (ll - ll0) > stats.chi2.ppf(0.95, 1)
    print(f'logistic MLE, n={n}, p={p}: mean ratio of fitted to true nonzero coefficients {np.mean(slopes):.3f} '
          f'(sd {np.std(slopes):.3f}); LR test of a null coefficient rejects {rej/reps:.2f} at nominal 0.05')
with threadpool_limits(1):
    st_sur_candes()
```

With $n=1000$, $p=200$ ($\kappa=0.2$) and a linear predictor of variance 5, the fitted nonzero coefficients are on average 1.489 times the true ones over 100 replications (standard deviation 0.163 across replications), and the likelihood-ratio test of a truly null coefficient rejects in 10 of 100 replications at nominal level 0.05 (standard error about 0.03). Classical theory predicts a ratio of 1 and a rejection rate of 0.05.

### Why Benjamini–Hochberg controls the false discovery rate

**Theorem (Benjamini and Hochberg 1995).** If the $m_0$ null p-values are independent and uniform, and independent of the non-null p-values, then the BH procedure at level $q$ has $\mathrm{FDR}=\frac{m_0}mq$.

*Proof.* Let $R$ be the number of rejections and $V$ the number of false ones, so $\mathrm{FDR}=\mathbb E[V/\max(R,1)]$. Write $V=\sum_{i\in H_0}\mathbf 1[i\text{ rejected}]$. BH rejects $i$ with exactly $R=k$ rejections if and only if $p_i\le kq/m$ and the procedure, run on the other $m-1$ p-values with $p_i$ set to zero, would also produce $k$ rejections; call the latter event $C_k^{(i)}$. It depends only on the other p-values, so it is independent of $p_i$. Hence

```math
\mathbb E\Big[\frac{\mathbf 1[i\text{ rejected}]}{\max(R,1)}\Big]=\sum_{k=1}^m\frac1kP\Big(p_i\le\frac{kq}m\Big)P\big(C_k^{(i)}\big)=\sum_{k=1}^m\frac1k\cdot\frac{kq}m\thinspace P\big(C_k^{(i)}\big)=\frac qm,
```

because the events $C_k^{(i)}$ for $k=1,\ldots,m$ partition the sample space. Summing over the $m_0$ true nulls gives $m_0q/m$. $\square$

The equality is exact, not a bound, under independence. Benjamini and Yekutieli (2001) showed that the same procedure still controls the FDR at $q$ under positive regression dependence, which covers one-sided tests of positively correlated Gaussian statistics, and that replacing $q$ by $q/\sum_{j=1}^m1/j$ controls it under arbitrary dependence, at a cost of a factor of about $\ln m+0.58$ in the threshold. Since the FDR is $\frac{m_0}mq$, knowing or estimating the fraction of true nulls (Storey's procedure) allows a less conservative threshold. The FDR is an expectation: the realised false discovery proportion of a single study can be much larger, especially when few hypotheses are rejected.

```python
# Benjamini-Hochberg controls the FDR at (m0/m) q; the bootstrap fails for the sample maximum.
def st_bh(seed=404, m=1000, m0=900, q=0.1, reps=2000):
    g = np.random.default_rng(seed)
    fdp = []; power = []
    for r in range(reps):
        z = g.standard_normal(m); z[m0:] += 3.0                     # last m - m0 hypotheses are false nulls
        pv = stats.norm.sf(z)
        order = np.argsort(pv); ok = pv[order] <= q * np.arange(1, m + 1) / m
        k = (np.nonzero(ok)[0].max() + 1) if ok.any() else 0
        rej = np.zeros(m, bool); rej[order[:k]] = True
        fdp.append(rej[:m0].sum() / max(rej.sum(), 1)); power.append(rej[m0:].mean())
    print(f'BH at q={q}: mean FDP {np.mean(fdp):.4f} (theory m0 q/m = {m0*q/m:.4f}); mean power {np.mean(power):.3f}')
st_bh()
```

With 1,000 tests of which 900 are null and 100 have a shift of 3 standard deviations, BH at $q=0.1$ has a mean false discovery proportion of 0.0907 over 2,000 replications, matching $m_0q/m=0.09$, with mean power 0.722.

### Why the bootstrap works, and when it does not

The bootstrap is the **plug-in principle** applied to a sampling distribution. A statistic is a functional $T(F)$ of the distribution; its estimate is $T(\hat F_n)$; its sampling distribution under $F$ is unknown, so the bootstrap uses the sampling distribution of $T(\hat F_n^\ast)$ under $\hat F_n$, where $\hat F_n^\ast$ is the empirical distribution of a resample. The approximation is justified when $\sqrt n(T(\hat F_n)-T(F))$ has a limit that depends continuously on $F$, which holds for smooth (Hadamard-differentiable) functionals such as means, quantiles at points where the density is positive, correlations and most metrics (van der Vaart 1998, Chapter 23). For an asymptotically pivotal statistic such as a studentised mean, the bootstrap is more accurate than the normal approximation: an Edgeworth-expansion argument shows its error is $O(n^{-1})$ against $O(n^{-1/2})$ for the normal (Hall 1992), which is the theoretical reason to prefer bootstrap-$`t`$ and BCa intervals over percentile intervals for skewed statistics.

The justification fails when the limit is not continuous in $F$. The standard counterexample is the maximum of a sample from the uniform distribution on $(0,\theta)$: $n(\theta-\max_ix_i)/\theta$ converges to a continuous Exp(1) law, but a bootstrap resample contains the sample maximum with probability $1-(1-1/n)^n\to1-1/e\approx0.632$, so the bootstrap distribution puts an atom of mass 0.632 at zero. The same failure occurs for extremes and boundary parameters in general, for means of heavy-tailed variables with infinite variance, and for non-smooth functionals at their kinks (a median when the density vanishes there). The usual repair is the **$m$-out-of-$`n`$ bootstrap**, which resamples $m\ll n$ points so that the resample's maximum rarely repeats the sample's; it is consistent when $m\to\infty$ and $m/n\to0$, at the price of choosing $m$.

```python
def st_bootstrap_max(seed=405, n=100, B=20000):
    g = np.random.default_rng(seed)
    x = g.uniform(0, 1, n); mx = x.max()
    boot = x[g.integers(0, n, size=(B, n))].max(axis=1)
    print(f'bootstrap of the maximum, n={n}: P*(max* = max) = {np.mean(boot == mx):.4f}; '
          f'1-(1-1/n)^n = {1-(1-1/n)**n:.4f}; the true law of n(1 - max) is continuous (Exp(1))')
    # m-out-of-n bootstrap with m = sqrt(n) recovers a continuous limit
    m = int(n ** 0.5); bm = x[g.integers(0, n, size=(B, m))].max(axis=1)
    print(f'  m-out-of-n (m={m}): P*(max* = max) = {np.mean(bm == mx):.4f}')
st_bootstrap_max()
```

For 100 uniform draws, 63.60 percent of 20,000 bootstrap maxima equal the sample maximum, against $1-(1-1/n)^n=0.6340$; with resamples of size $m=10$ the atom shrinks to 9.14 percent.

### Influence functions and asymptotically linear estimators

How much does one observation move an estimate? Start with a mean. The values 2, 4 and 6 have mean 4. Add a fourth value, 10, and the mean becomes 5.5. It moved by 1.5, which is the distance of the new value from the old mean, $10-4=6$, divided by the new sample size, 4. In general, adding a value $x$ to $n$ values with mean $\bar x$ gives

```math
\frac{n\bar x+x}{n+1}-\bar x=\frac{x-\bar x}{n+1}.
```

The new point has a share $1/(n+1)$ of the sample. Its effect is that share times $x-\bar x$. The second factor, the effect per unit of share, is the influence of the point. A value at the mean has no influence, and a value twice as far away has twice the influence, without limit. That is why one wild value can ruin a mean. The median behaves differently. In the sample 2, 4, 6, adding 10 or adding 1,000 moves the median from 4 to 5 in both cases.

Influences also give the standard error. The error of a sample mean is exactly the average of the influences measured from the true mean, $\bar x-\mu=\frac1n\sum_i(x_i-\mu)$. An average of $n$ independent terms has variance equal to the variance of one term divided by $n$. The general theory says that many other estimators behave in the same way, up to a small remainder. In the formula below, $F$ is the distribution of the data, $T(F)$ is the quantity being estimated, $\delta_x$ is a distribution with all its mass at $x$, and $\epsilon$ is the share given to that point. In the example, $\epsilon=1/(n+1)$.

Almost every estimator used in practice is **asymptotically linear**: $\hat\theta-\theta=\frac1n\sum_i\varphi(x_i)+o_p(n^{-1/2})$, where the last term is a remainder that becomes negligible compared with $1/\sqrt n$, for a mean-zero function $\varphi$, its **influence function**. It is the derivative of the functional $T$ at $F$ in the direction of a point mass, $\varphi(x)=\frac{d}{d\epsilon}T((1-\epsilon)F+\epsilon\delta_x)$ at $\epsilon=0$, and it immediately gives the asymptotic variance, $\mathrm{Var}\varphi(X)/n$, estimated by the sample variance of the estimated $\varphi$. Three examples cover most interview questions. The mean has $\varphi(x)=x-\mu$. A ratio of means $T=\mathbb E[C]/\mathbb E[V]$, such as clicks per view pooled over users, has $\varphi=(C-TV)/\mathbb E[V]$, which is the delta method written per unit and shows why the variance must be computed over the randomised unit (the user) and not over views. And the maximum-likelihood estimator has $\varphi=F^{-1}\nabla\log p_\theta(x)$, or $A^{-1}\nabla\log p_{\theta^\ast}(x)$ under misspecification, so the sandwich is the variance of this influence function.

Influence functions also explain the augmented inverse-propensity estimator of the orthogonal-estimation section above. Among all regular estimators of a functional in a nonparametric model, the smallest asymptotic variance is the variance of the **efficient influence function** (the semiparametric Cramér–Rao bound). For the average treatment effect under ignorability the efficient influence function is exactly the AIPW score minus the effect, $\psi(W)-\theta$ in that section's notation (Hahn 1998). Solving the empirical version of "mean influence equals zero" therefore gives an efficient estimator, and the first-order insensitivity to nuisance errors (Neyman orthogonality) is the property that the efficient influence function has a zero derivative in the nuisance directions. Debiased (one-step) estimation generalises the construction: start from any plug-in estimate and add the sample mean of its estimated influence function to remove the first-order bias.

```python
assert np.isclose(np.mean([2, 4, 6, 10]) - 4, (10 - 4) / 4)     # one added value moves the mean by its share times its distance
assert np.median([2, 4, 6, 10]) == np.median([2, 4, 6, 1000]) == 5
# Influence functions: the standard error of a ratio metric (clicks per view, pooled over users).
def st_influence(seed=407, n=2000, B=4000):
    g = np.random.default_rng(seed)
    views = g.poisson(20, n) + 1; clicks = g.binomial(views, g.beta(2, 30, n))
    r = clicks.sum() / views.sum()
    phi = (clicks - r * views) / views.mean()                    # influence function of sum(c)/sum(v)
    se_if = phi.std(ddof=1) / math.sqrt(n)
    idx = g.integers(0, n, size=(B, n))
    boot = clicks[idx].sum(1) / views[idx].sum(1)
    naive = math.sqrt(r * (1 - r) / views.sum())                 # treats every view as independent
    print(f'ratio metric {r:.4f}: influence-function SE {se_if:.5f}, user-level bootstrap SE {boot.std():.5f}, '
          f'naive binomial SE over views {naive:.5f}')
st_influence()
```

For 2,000 users with Poisson numbers of views and heterogeneous click rates, the pooled click rate is 0.0648. Its influence-function standard error, 0.00151, agrees with a user-level bootstrap's 0.00150, while the binomial formula that treats each of the views as independent gives 0.00120, about 20 percent too small because it ignores that rates vary by user.

### Sensitivity analysis for unmeasured confounding

Covariate adjustment identifies a causal effect when the measured covariates block all confounding paths and the other identification conditions hold, including overlap. The absence of unmeasured confounding generally cannot be verified from the observed outcomes and covariates alone. Difference-in-differences, regression discontinuity and instrumental variables use their own identifying assumptions. Here we ask how much hidden confounding a covariate-adjusted estimate can tolerate. In the linear model $Y=\tau D+\gamma U+\epsilon$, assume $\mathrm{Cov}(D,\epsilon)=0$ and omit the confounder $U$. The short-regression slope is $\mathrm{Cov}(Y,D)/\mathrm{Var}(D)=\tau+\gamma\delta$, with $\delta=\mathrm{Cov}(U,D)/\mathrm{Var}(D)$. The bias is the product of the confounder's outcome coefficient and its imbalance across treatment. Tabulating pairs $(\gamma,\delta)$ shows which confounders could cancel the estimate. Cinelli and Hazlett (2020) express the bias using partial $R^2$ values that can be benchmarked against observed covariates.

For risk ratios, VanderWeele and Ding (2017) define the **E-value** of an observed ratio $RR>1$ as $RR+\sqrt{RR(RR-1)}$: the minimum strength of association, on the risk-ratio scale, that an unmeasured confounder would need with both treatment and outcome to explain away the estimate. It follows from the Ding–VanderWeele bounding factor: a confounder with associations $RR_{UD}$ and $RR_{UY}$ can change the risk ratio by at most $RR_{UD}RR_{UY}/(RR_{UD}+RR_{UY}-1)$, and setting the two equal and solving for the value that makes this factor reach the observed ratio gives the E-value. An observed risk ratio of 2 has E-value 3.41; a confounder associated with both treatment and outcome by a factor of 3.41 each could fully explain it, but weaker ones could not. Rosenbaum's sensitivity parameter $\Gamma$ plays the same role for matched designs, bounding how much the odds of treatment may differ between matched units. None of these makes an observational estimate causal; they quantify how fragile the causal reading is.

```python
# Omitted-variable bias is exactly gamma * delta in a linear model; E-values.
def st_sensitivity(seed=406, n=200000):
    g = np.random.default_rng(seed)
    u = g.standard_normal(n); d = 0.6 * u + g.standard_normal(n)       # treatment depends on U
    y = 1.0 * d + 0.8 * u + g.standard_normal(n)                        # true effect 1.0, gamma = 0.8
    short = np.polyfit(d, y, 1)[0]; delta = np.polyfit(d, u, 1)[0]
    print(f'omitted variable: short-regression slope {short:.4f}; true effect + gamma*delta = {1.0 + 0.8*delta:.4f}')
    for rr in (1.5, 2.0, 4.0):
        print(f'  E-value for observed risk ratio {rr}: {rr + math.sqrt(rr*(rr-1)):.3f}')
st_sensitivity()
```

With a true effect of 1.0, a confounder effect $\gamma=0.8$ and treatment partly driven by the confounder, the short regression's slope is 1.3560 on 200,000 draws, against $\tau+\gamma\delta=1.3555$ computed from the estimated imbalance. The E-values for observed risk ratios of 1.5, 2 and 4 are 2.366, 3.414 and 7.464.

**Exercise 4.LS1.** A logistic regression with 300 features fitted to 1,500 examples reports a coefficient of 0.9 with a Wald standard error of 0.25, and the team concludes that the true effect is at least 0.4. What is wrong? **Solution.** With $p/n=0.2$ the fixed-$`p`$ asymptotics behind the Wald interval do not apply: the maximum-likelihood coefficients are inflated (by about 1.5 in this section's laboratory at the same ratio), the true sampling variance exceeds the inverse Fisher information, and likelihood-based tests are anti-conservative. Use regularisation with a resampling-based or debiased interval, or reduce the dimension before inference.

**Exercise 4.LS2.** A test of whether a new mixture component is needed (weight $\pi=0$) uses the likelihood-ratio statistic with a $\chi^2_1$ reference. Is the test valid? **Solution.** No. The null value is on the boundary of the parameter space, and for mixtures the component's location is also not identified under the null, so even the $\tfrac12\chi^2_0+\tfrac12\chi^2_1$ correction is not correct in general. Use a parametric bootstrap of the likelihood-ratio statistic under the fitted null model, or a test designed for mixtures.

**Exercise 4.LS3.** An A/B test reports 200 metrics and the team applies BH at $q=0.05$, rejecting 12. How many of the 12 should they expect to be false? **Solution.** The procedure controls the expected proportion at $\frac{m_0}m0.05\le0.05$, so in expectation at most about 0.6 of the 12 are false discoveries if the tests are independent or positively dependent. This is an average over repetitions; the realised proportion in this experiment can be larger, and metrics that are algebraically related (ratios sharing a denominator) can have the negative dependence under which only the Benjamini–Yekutieli correction is guaranteed.

## Implementation laboratory

```python
import numpy as np
rng = np.random.default_rng(3)

# Paired comparison: the two models share per-example difficulty.
n = 2000
difficulty = rng.normal(0, 1, n)
p_a = 1 / (1 + np.exp(-(1.0 - difficulty)))
p_b = 1 / (1 + np.exp(-(1.1 - difficulty)))
u = rng.random(n)                       # shared noise makes outcomes positively correlated
v = np.where(rng.random(n) < 0.8, u, rng.random(n))
a, b = (u < p_a).astype(float), (v < p_b).astype(float)
obs = b.mean() - a.mean()

# Unpaired standard error versus paired standard error.
se_unpaired = np.sqrt(a.var(ddof=1) / n + b.var(ddof=1) / n)
d = b - a
se_paired = d.std(ddof=1) / np.sqrt(n)
print(f"diff={obs:.4f}  SE unpaired={se_unpaired:.4f}  SE paired={se_paired:.4f}")

# McNemar: only discordant pairs matter.
n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
print("discordant:", n01, n10, "chi2:", (n01 - n10) ** 2 / (n01 + n10))

# Paired bootstrap interval and paired permutation p-value.
B = 5000
idx = rng.integers(0, n, (B, n))
boot = (b[idx] - a[idx]).mean(axis=1)
print("95% paired bootstrap CI:", np.quantile(boot, [0.025, 0.975]))
signs = rng.choice([-1.0, 1.0], (B, n))
perm = (signs * d).mean(axis=1)
print("paired permutation p:", ((np.abs(perm) >= abs(obs)).sum() + 1) / (B + 1))

# Cluster bootstrap: 100 users with 50 correlated interactions each.
users, per = 100, 50
user_effect = rng.normal(0, 1, users)
y = user_effect[:, None] + rng.normal(0, 1, (users, per))
naive = y.std(ddof=1) / np.sqrt(users * per)
cl = [y[rng.integers(0, users, users)].mean() for _ in range(2000)]
print(f"naive SE={naive:.4f}  cluster-bootstrap SE={np.std(cl):.4f}")   # cluster SE is ~5x larger

# Benjamini-Hochberg at q = 0.1 on 20 p-values (5 true effects).
pvals = np.concatenate([rng.uniform(0, 0.01, 5), rng.uniform(0, 1, 15)])
order = np.argsort(pvals); m = len(pvals)
passed = pvals[order] <= (np.arange(1, m + 1) / m) * 0.1
k = passed.nonzero()[0].max() + 1 if passed.any() else 0
print("BH rejects:", sorted(order[:k]))

# Simpson's paradox from the text.
print(96 / 120, 59 / 120, 90 / 100, 19 / 20, 6 / 20, 40 / 100)

# Sample size for a 2% relative lift on a 5% conversion rate.
p0, delta = 0.05, 0.001
print("n per arm:", int(2 * p0 * (1 - p0) * (1.96 + 0.84) ** 2 / delta ** 2))
```

## Interview questions with model answers

**"What is a p-value?"** The probability, assuming the null hypothesis and the test's assumptions, of a statistic at least as extreme as the one observed. It is not the probability that the null is true, and a small p-value says nothing about the size of the effect.

**"The result is not significant, so the two models are equivalent?"** No. Absence of evidence from an underpowered test is uninformative. To claim equivalence, specify a practically irrelevant margin and run an equivalence test, or report the confidence interval and show that it lies inside the margin.

**"Why use a paired test to compare two models?"** Both models see the same examples, and their per-example scores are positively correlated because examples vary in difficulty. The variance of the difference subtracts twice that covariance, so a paired analysis can be several times more sensitive.

**"How would you compare two LLMs on a benchmark?"** Fix the estimand (expected score on the deployment distribution, or on this fixed benchmark), evaluate both on identical prompts with identical decoding, compute per-prompt scores, report the paired difference with a paired bootstrap interval clustered at the source-problem level, account for training or sampling seeds separately, check for contamination, and report results by segment.

**"How many seeds do you need?"** Enough that the standard error of the mean difference is small relative to the effect of interest; estimate the seed-to-seed standard deviation from a pilot and use the power formula. Three seeds give a very noisy estimate of that standard deviation itself; pair the seeds across methods and report intervals from a $t$ distribution.

**"Why does randomization establish causality?"** It makes treatment assignment independent of all pre-treatment variables, observed or not, so the treated and control groups have the same distribution of potential outcomes in expectation, and the difference in means estimates the average effect.

**"Why not control for every available variable?"** Adjusting for a mediator removes part of the effect; adjusting for a collider or a descendant of the treatment opens non-causal paths and creates bias. The adjustment set must be chosen from a causal model.

**"Why is a million-example benchmark not automatically trustworthy?"** Its sampling error is tiny, but it can be biased: unrepresentative of deployment, contaminated by pretraining data, mislabelled, or correlated through shared sources. Precision is not accuracy.

**"What is data leakage, and how do you find it?"** Information unavailable at prediction time entering training or evaluation. Look for suspiciously high scores, features with implausible importance, overlap between splits by user, document, or time, and preprocessing fitted before the split.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Experiment design and statistical reasoning are tested in applied-scientist loops (often as an "analytics" or "science application" round), in quantitative-research loops, and in research interviews whenever a candidate claims an improvement. The short questions above cover definitions; these probe whether the definitions can be used.

**Q1 (stats). "Design an A/B test: the baseline conversion rate is 5% and you want to detect an absolute lift of 0.5 percentage points. How many users per arm?"** For a two-sided test at level $\alpha$ with power $1-\beta$, the per-arm sample size for two proportions is approximately

```math
n=\frac{(z_{1-\alpha/2}+z_{1-\beta})^2\thinspace(p_1(1-p_1)+p_2(1-p_2))}{(p_2-p_1)^2}.
```

With $\alpha=0.05$ and power $0.8$, $(1.960+0.842)^2=7.85$; with $p_1=0.05$ and $p_2=0.055$, the variance term is $0.0475+0.0520=0.0995$; dividing by $0.005^2$ gives about $31{,}200$ users per arm. Interviewers then probe the inputs. The minimum detectable effect should come from the business, not from what is convenient: halving it quadruples $n$. Users must be the randomization unit, and if the metric is per session the variance must account for correlation within users (Q6). Duration should cover whole weekly cycles even if the sample size is reached earlier. And the test should be stopped at the planned size, not when it first looks significant (Q2).

**Q2 (stats). "A colleague checks the p-value every day and stops as soon as it is below 0.05. What is wrong, quantitatively?"** A valid fixed-time p-value guarantees at most a 5 percent false-positive rate for a test at a prespecified time. The new decision rejects when *any* of the daily tests crosses 0.05. If each day's p-value were an independent continuous null p-value, the probability of no rejection in $k$ looks would be $0.95^k$, so the probability of at least one rejection would be $1-0.95^k$. For ten independent looks that is about 40 percent. This is a calculation for independent tests, not for daily tests of cumulative data.

In a cumulative test, today's statistic shares earlier observations with yesterday's, so the boundaries are crossed with a probability that depends on the test and the look schedule. Without assuming independence we can use the union bound: if each of $k$ prespecified looks uses a valid p-value and has rejection threshold $0.05/k$, the total probability of any false rejection is at most the sum of those $k$ probabilities, which is 0.05. This conservative rule shows one way to account for the decision procedure. A fixed horizon uses one test. Group-sequential designs can use boundaries chosen for the dependence structure to trade early decisions against the ability to detect an effect later. Always-valid procedures use a different guarantee: control over the chance of crossing at any allowed time.

**Q3 (stats). "You test 20 metrics at $\alpha=0.05$ and one is significant. Is it real?"** If all 20 null hypotheses were true and the tests independent, the probability of at least one false positive would be $1-0.95^{20}\approx0.64$, so one significant result out of 20 is what chance alone produces most of the time. Control the family-wise error rate with Bonferroni ($\alpha/20=0.0025$ per test) or Holm's step-down procedure, which is uniformly more powerful; or control the false discovery rate with Benjamini–Hochberg, which sorts the $p$-values and rejects the largest $k$ with $p_{(k)}\le k\alpha/m$. FDR control is the usual choice when many metrics are exploratory and some false discoveries are tolerable. The better answer adds design: declare one primary metric and a few guardrails in advance, treat the rest as exploratory, and replicate a surprising secondary result in a new experiment.

**Q4 (stats). "What is CUPED, and how much variance does it remove?"** CUPED (controlled experiments using pre-experiment data) replaces the outcome $Y$ by $Y-\theta(X-\bar X)$, where $X$ is a pre-experiment covariate such as the same metric in the weeks before the test. Because $X$ is measured before randomization, it is independent of the treatment, so the adjusted difference in means is still unbiased. Its variance is $\mathrm{Var}(Y)-2\theta\thinspace\mathrm{Cov}(X,Y)+\theta^2\mathrm{Var}(X)$, minimized at $\theta=\mathrm{Cov}(X,Y)/\mathrm{Var}(X)$, where it equals $\mathrm{Var}(Y)(1-\rho^2)$. A pre-period correlation of $\rho=0.7$ removes 49% of the variance, which is equivalent to almost doubling the sample size. This is regression adjustment (ANCOVA) under another name. The trap: the covariate must not be affected by the treatment, so post-randomization variables are excluded.

**Q5 (stats). "The treatment group has 50.8% of the users instead of 50%. Does it matter?"** It may indicate a sample-ratio mismatch, which usually invalidates the test. Check with a chi-square goodness-of-fit test against the designed split: with one million users, 508,000 against 492,000 gives $\chi^2=(8000^2/500000)\times2=256$, an astronomically small $p$-value, whereas with 10,000 users the same percentages give $\chi^2=2.56$ and $p\approx0.11$. Causes include bot filtering applied after assignment, crashes or slow loading in one arm that prevent logging, redirects, and assignment that depends on something the treatment changes. Because the missing users differ systematically, the comparison is no longer between randomized groups; the right response is to find the cause rather than to adjust the numbers.

**Q6 (stats). "You randomize by user but compute a click-through rate over page views and use a standard two-proportion test. What goes wrong?"** Page views from the same user are correlated, so the effective sample size is smaller than the number of page views and the naive standard error is too small, inflating false positives. The ratio metric $`\sum_u\text{clicks}_u/\sum_u\text{views}_u`$ is a ratio of two user-level means, and its variance follows from the delta method: with $\bar C$ and $\bar V$ the per-user means, $\mathrm{Var}(\bar C/\bar V)\approx\frac{1}{n\bar V^2}(\sigma_C^2-2R\sigma_{CV}+R^2\sigma_V^2)$, with $R=\bar C/\bar V$. Equivalent alternatives are cluster-robust standard errors, or a bootstrap that resamples users, not page views. In the laboratory's simulated A/A tests, with users whose click propensities vary, the naive page-view test declares significance 15.5% of the time instead of 5%, while the delta-method test gives 5.0%. The underlying rule is that the unit of analysis must match the unit of randomization, or the dependence must be modelled.

**Q7 (stats). "A treatment helps in each of two hospitals but looks harmful when the data are pooled. How is that possible, and which answer is right?"** This is Simpson's paradox. Suppose the treatment is given mostly to severe cases, who recover less often whatever the treatment. Within each severity level the treated recover more, but pooling compares a mostly severe treated group with a mostly mild untreated group. Which answer is right depends on the causal structure, not on the numbers alone. If severity causes both treatment choice and outcome (a confounder), stratify, and the within-stratum answer is the causal effect. If the stratifying variable is caused by the treatment (a mediator), or is a common effect of treatment and outcome (a collider), stratifying introduces bias and the pooled comparison is the right one. The ML version is a model that is better on every data slice but worse overall because the slice mix differs between the two evaluation sets.

**Q8 (stats). "Explain collider bias with an example relevant to ML data."** If $A$ and $C$ are independent and both increase the chance of being selected, then among selected units they become negatively associated, because a unit with low $A$ needed high $C$ to be selected. Classic examples are talent and looks among actors, or among published papers, novelty and rigour. In ML datasets, selection is everywhere: a dataset of hired candidates, of approved loans, or of clicked recommendations is conditioned on a decision that depended on several features, so associations learned from it can be artefacts of selection. The practical rules are not to adjust for variables that are consequences of both treatment and outcome, and to model the selection process (or use data collected before selection) when the deployment population is unselected. Chapter 61's laboratory checks the effect numerically for independent uniforms selected by $A+C>1$.

**Q9 (stats). "The bottom 10% of stores by last quarter's sales receive an intervention, and their sales improve next quarter. Did it work?"** Not necessarily: this is regression to the mean. Sales are signal plus noise, and selecting the worst units selects those with unusually negative noise, which will on average be less negative next quarter even without any intervention. For a stable process with correlation $\rho$ between consecutive quarters, the expected standardized value next quarter is $\rho$ times this quarter's. With $\rho=0.5$ and a selected group averaging $-1.75$ standard deviations, the expected value next quarter is about $-0.88$, an apparent improvement of almost one standard deviation from nothing. The fix is a control group drawn from the same selected population (randomize the intervention among the bottom 10%), or a regression-discontinuity design around the threshold. The same effect makes "hard examples" from one evaluation look easier on the next, and makes the worst seed of a model look better on rerun.

**Q10 (math). "Derive omitted-variable bias for linear regression."** Suppose $y=\beta_0+\beta_1x_1+\beta_2x_2+\varepsilon$ with $\mathbb{E}[\varepsilon\mid x_1,x_2]=0$, but you regress $y$ on $x_1$ alone. The population slope of that regression is $\mathrm{Cov}(x_1,y)/\mathrm{Var}(x_1)=\beta_1+\beta_2\thinspace\mathrm{Cov}(x_1,x_2)/\mathrm{Var}(x_1)$. The bias is the effect of the omitted variable times the slope of the omitted variable on the included one. Its sign is predictable when the signs of $\beta_2$ and the correlation are known. With $\beta_1=1$, $\beta_2=2$, and $x_2=0.5x_1+$ noise, the short regression estimates $2$, twice the true effect. Two follow-ups are common: adding a variable that is a consequence of $x_1$ (a mediator) removes part of the effect one may want to measure, and adding a highly collinear variable leaves the estimate unbiased but inflates its variance by the variance inflation factor $1/(1-R_1^2)$, where $R_1^2$ is from regressing $x_1$ on the other predictors.

**Q11 (math). "Give the maximum-likelihood estimator of $\theta$ for $X_i\sim\mathrm{Uniform}(0,\theta)$. Is it unbiased? Is it a good estimator?"** The likelihood is $\theta^{-n}$ for $\theta\ge\max_iX_i$ and zero otherwise, so it is maximized at $\hat\theta=\max_iX_i$. Since $P(\max\le t)=(t/\theta)^n$, the maximum has mean $n\theta/(n+1)$, so the MLE is biased low; $\frac{n+1}{n}\max_iX_i$ is unbiased. The mean squared error of the MLE is $2\theta^2/((n+1)(n+2))$, of order $1/n^2$, not the usual $1/n$, because the model is not regular: its support depends on $\theta$, so the Cramér–Rao bound does not apply. Among estimators of the form $c\max_iX_i$, the one with smallest mean squared error is $c=(n+2)/(n+1)$, illustrating that unbiasedness and minimal error are different goals. This is also the "German tank problem," whose discrete version estimates a maximum serial number from observed ones.

**Q12 (stats). "When does the bootstrap fail?"** The nonparametric bootstrap approximates the sampling distribution of a statistic by resampling the data with replacement. It works for smooth functionals of the distribution, such as means, quantiles in the interior, and regression coefficients. It fails, or needs modification, in several cases. For extremes such as the sample maximum, the bootstrap distribution puts probability about $1-(1-1/n)^n\approx0.63$ on the observed maximum itself, so it cannot represent the true continuous distribution. With heavy tails of infinite variance, the bootstrap of the mean is inconsistent. With dependent data such as time series, resampling individual points destroys the dependence; one resamples blocks. With very small samples it underestimates variability. And it cannot correct for a biased sampling design, since it reproduces whatever is in the sample. For comparing two models on a test set, the paired bootstrap that resamples test examples and recomputes the difference is the standard choice.

**Q13 (stats). "Your marketplace experiment shows a 3% increase in bookings for treated buyers. Why might the true effect of launching be smaller, or even zero?"** Because of interference: the stable unit treatment value assumption (SUTVA), which says that one unit's outcome does not depend on others' treatment, fails. Treated buyers may take inventory that control buyers would otherwise have booked, so the treatment-control difference overstates the effect of launching for everyone, which could be close to zero if supply is fixed. Similar problems arise in social networks (spillovers through friends), ads auctions (shared budgets), and ride-hailing (shared drivers). Designs that reduce the bias are cluster randomization (by city or graph cluster, with fewer units and therefore less power), switchback experiments (alternating treatment over time windows within a market), and two-sided randomization of buyers and sellers. Interviewers like candidates who notice interference before being prompted.

**Q14 (stats). "What does a 95% confidence interval mean, and how does it differ from a 95% credible interval?"** A confidence interval is a procedure: over repeated samples, 95% of the intervals it produces contain the fixed true parameter. After the data are seen, the realized interval either contains the parameter or not; the 95% is a property of the method. A credible interval is a statement about the posterior: given the model, the prior, and the data, the parameter lies in it with probability 0.95. They often coincide numerically (for a Gaussian mean with a flat prior they are identical), which is why the distinction is usually tested with an example where they differ: a confidence procedure that sometimes returns an empty or absurd interval still has correct coverage, and a posterior with a strong prior can be far from the confidence interval when the data are few. In practice one should state which is reported and, for small or bounded quantities such as accuracy near 100%, use an interval with good coverage, such as Wilson's, rather than the normal approximation.

**Q15 (stats). "What does difference-in-differences assume, and how do you check it?"** Difference-in-differences estimates a treatment effect as the change over time in the treated group minus the change in an untreated group. It assumes parallel trends: in the absence of treatment the two groups would have changed by the same amount. It does not require the groups to have equal levels. The assumption is untestable after treatment, but it can be made plausible by showing that pre-treatment trends were parallel across several periods (an "event-study" plot of effects by period relative to treatment, which should be near zero before treatment). It fails when treatment timing is chosen because of anticipated changes, or when there are concurrent shocks that affect only one group. With staggered adoption across units, the standard two-way fixed-effects regression can be badly biased when effects vary over time, and estimators designed for staggered timing should be used.

```python
# Checks for the interview answers of this section.
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)

# Q1: sample size per arm.
za, zb = stats.norm.ppf(0.975), stats.norm.ppf(0.8); p1, p2 = 0.05, 0.055
print("Q1 n per arm:", round((za + zb) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2), " (z sum)^2 =", round((za + zb) ** 2, 3))

# Q2: false-positive rate of peeking at k equally spaced looks (A/A test, Brownian approximation).
def peek_fpr(looks, sims=40_000):
    incr = rng.standard_normal((sims, looks)); s = incr.cumsum(1); z = s / np.sqrt(np.arange(1, looks + 1))
    return np.mean((np.abs(z) > 1.96).any(1))
print("Q2 FPR with 1, 10, 100 looks:", [round(peek_fpr(k), 3) for k in (1, 10, 100)])

# Q3: chance of at least one false positive in 20 tests; BH procedure.
print("Q3 1 - 0.95^20 =", round(1 - 0.95 ** 20, 3))
pv = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]); m = len(pv)
ok = np.sort(pv) <= np.arange(1, m + 1) * 0.05 / m; k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0
print("Q3 BH rejections:", k, " Bonferroni rejections:", int((pv <= 0.05 / m).sum()))

# Q4: CUPED variance reduction equals 1 - rho^2 and keeps the estimate unbiased.
n = 200_000; x = rng.standard_normal(n); y = 0.7 * x + np.sqrt(1 - 0.49) * rng.standard_normal(n); t = rng.integers(0, 2, n); y = y + 0.05 * t
theta = np.cov(x, y)[0, 1] / x.var(); ya = y - theta * (x - x.mean())
print("Q4 Var ratio:", round(ya.var() / y.var(), 3), " 1-rho^2 =", 0.51, " effect raw/adjusted:", round(y[t == 1].mean() - y[t == 0].mean(), 4), round(ya[t == 1].mean() - ya[t == 0].mean(), 4))

# Q5: sample-ratio mismatch.
for N in (1_000_000, 10_000):
    obs = [0.508 * N, 0.492 * N]; chi = stats.chisquare(obs)
    print(f"Q5 N={N}: chi2 = {chi.statistic:.2f}, p = {chi.pvalue:.3g}")

# Q6: naive page-view test vs user-level delta method when users differ in click propensity.
def one_aa():
    users = 2000; views = rng.poisson(20, users) + 1; prop = rng.beta(2, 18, users)
    clicks = rng.binomial(views, prop); arm = rng.integers(0, 2, users)
    def ratio(mask): return clicks[mask].sum() / views[mask].sum()
    r1, r0 = ratio(arm == 1), ratio(arm == 0)
    se_naive = np.sqrt(r1 * (1 - r1) / views[arm == 1].sum() + r0 * (1 - r0) / views[arm == 0].sum())
    def dvar(mask):
        C, V = clicks[mask], views[mask]; R = C.mean() / V.mean(); k = mask.sum()
        return (C.var() - 2 * R * np.cov(C, V)[0, 1] + R ** 2 * V.var()) / (k * V.mean() ** 2)
    se_delta = np.sqrt(dvar(arm == 1) + dvar(arm == 0))
    return abs(r1 - r0) / se_naive > 1.96, abs(r1 - r0) / se_delta > 1.96
res = np.array([one_aa() for _ in range(2000)])
print("Q6 A/A false-positive rate, naive vs delta method:", res.mean(0))

# Q9: regression to the mean.
a = rng.standard_normal(1_000_000); b = 0.5 * a + np.sqrt(0.75) * rng.standard_normal(a.size)
sel = a < np.quantile(a, 0.1)
print("Q9 selected group now / next:", round(a[sel].mean(), 3), round(b[sel].mean(), 3))

# Q10: omitted-variable bias.
x1 = rng.standard_normal(500_000); x2 = 0.5 * x1 + rng.standard_normal(x1.size); yy = x1 + 2 * x2 + rng.standard_normal(x1.size)
print("Q10 short-regression slope:", round(np.polyfit(x1, yy, 1)[0], 3))

# Q11: uniform MLE bias and MSE of c * max.
theta0, nn = 1.0, 10; mx = rng.random((400_000, nn)).max(1)
for c, name in ((1, "MLE"), ((nn + 1) / nn, "unbiased"), ((nn + 2) / (nn + 1), "min-MSE")):
    est = c * mx; print(f"Q11 {name}: mean {est.mean():.4f}, MSE {((est - theta0) ** 2).mean():.5f}")
print("Q11 theory MSE of MLE:", 2 / ((nn + 1) * (nn + 2)))

# Q12: bootstrap of the maximum puts ~63% mass on the observed maximum.
data = rng.random(200); boots = rng.choice(data, size=(20000, 200)).max(1)
print("Q12 P(bootstrap max = sample max):", np.mean(boots == data.max()), " 1-(1-1/n)^n =", round(1 - (1 - 1 / 200) ** 200, 3))
```

## Exercises

**Exercise 4.1.** A classifier is correct on 870 of 1,000 test examples. Give a 95% interval for its accuracy and the number of examples needed to halve its width.

*Solution.* $\hat p=0.87$, $\mathrm{SE}=\sqrt{0.87\cdot0.13/1000}\approx0.0106$, interval $0.87\pm0.021$. Halving the width requires four times the data, 4,000 examples.

**Exercise 4.2.** Models A and B are evaluated on the same 500 questions. A is right and B wrong on 30; B is right and A wrong on 48. Is B better?

*Solution.* McNemar: $(48-30)^2/(48+30)=324/78\approx4.15$, above the $\chi^2_1$ critical value 3.84 at $\alpha=0.05$, so $p\approx0.042$. The exact binomial test on the 78 discordant pairs gives $p\approx0.054$, just above 0.05; with so few discordant pairs the exact test is preferable. The accuracy difference is $18/500=3.6$ points. The conclusion is weak evidence at the 5% level; it should be checked on more data before deployment.

**Exercise 4.3.** Derive the variance reduction of CUPED.

*Solution.* $\mathrm{Var}(Y-\theta X)=\mathrm{Var}(Y)-2\theta\mathrm{Cov}(X,Y)+\theta^2\mathrm{Var}(X)$. Minimizing over $\theta$ gives $\theta^\ast=\mathrm{Cov}(X,Y)/\mathrm{Var}(X)$ and minimum $\mathrm{Var}(Y)(1-\rho^2)$. The treatment-control difference is unchanged in expectation because $X$ is measured before treatment and has the same distribution in both arms.

**Exercise 4.4.** You run 50 hyperparameter configurations and the best beats the baseline by 1.2 points on the validation set, with a per-configuration standard error of 0.5. Is the improvement real?

*Solution.* Not established. The expected maximum of 50 independent Gaussian draws is about $2.25$ standard deviations, so pure noise would produce a best-of-50 gap of about $1.1$ points. Evaluate the chosen configuration once on an untouched test set, or re-run it with fresh seeds.

**Exercise 4.5.** A treatment was given mainly to sicker patients, and the treated group has higher mortality. Explain how to estimate the treatment effect, and what could still go wrong.

*Solution.* Severity confounds treatment and outcome. Adjust for pre-treatment severity measures, by stratification, regression, propensity weighting, or doubly robust estimation, assuming that they capture all confounding (unconfoundedness) and that every severity level has both treated and untreated patients (overlap). Unmeasured confounding, adjusting for post-treatment variables, and lack of overlap among the sickest patients can still bias the estimate; a sensitivity analysis quantifies how strong an unmeasured confounder would need to be to explain the result away.

**Exercise 4.6.** Prove that $\frac{1}{n-1}\sum_i(X_i-\bar X)^2$ is unbiased for $\sigma^2$.

*Solution.* Shown in the text: $\mathbb{E}\sum_i(X_i-\bar X)^2=n\sigma^2-n\thinspace \mathrm{Var}(\bar X)=n\sigma^2-\sigma^2=(n-1)\sigma^2$.

**Exercise 4.7.** In an experiment randomized by user, you analyse 2 million page views as independent. What goes wrong, and how do you fix it?

*Solution.* Page views from the same user are correlated, so the effective sample size is closer to the number of users, and the naive standard error is too small, producing false positives. Analyse at the user level (per-user metrics), use a cluster-robust standard error, or bootstrap users. For ratio metrics such as clicks per page view, use the delta method on per-user sums.

### Graded practice in interview form

The exercises below are grouped by difficulty. The warm-up questions check definitions and one-step calculations. The standard questions are typical of a statistics or experimentation round for data-science and applied-scientist roles. The hard questions ask for a derivation or for a design defended under follow-up questions. Try each before reading the solution. A Python check at the end reproduces every number.

#### Warm-up

**Exercise 4.8.** Explain a p-value of 0.03 and a 95 percent confidence interval of $[0.2,1.8]$ percentage points to a product manager, in two sentences each. Then correct this statement: "there is a 95 percent chance that the true lift is between 0.2 and 1.8 points."

*Solution.* The p-value: "If the change had no effect at all, a difference this large or larger would show up in only about 3 percent of experiments like this one. So the result is hard to explain by chance alone, but it does not tell us how large the effect is." The interval: "Our best estimate of the lift is 1.0 point. The method we used captures the true lift in 95 percent of experiments, and this time it gives 0.2 to 1.8 points." The quoted statement assigns a probability to a fixed unknown number, which a frequentist interval does not do. It becomes correct as a Bayesian credible-interval statement under a prior, and with a flat prior and a normal likelihood the numbers would be similar.

**Exercise 4.9.** A die shows six on 30 of 120 rolls. Is it fair?

*Solution.* Under fairness the count is binomial with mean $120/6=20$ and standard deviation $\sqrt{120\cdot\frac16\cdot\frac56}\approx4.08$. The observation is $10/4.08\approx2.45$ standard deviations high. The normal approximation gives a two-sided p-value of about 0.014, and the exact binomial test gives about 0.019. Both reject fairness of the six at level 0.05. If we had looked at all six faces and reported the most extreme one, we should test all faces together, with a chi-squared goodness-of-fit test on the six counts, or adjust for the six comparisons.

**Exercise 4.10.** When is a one-sided test legitimate?

*Solution.* When an effect in the other direction would lead to the same action as no effect, and the direction was fixed before seeing the data. A noninferiority test is the standard example: we ask only whether the new method is worse by more than a margin. Choosing the side after seeing which way the estimate went doubles the real false-positive rate, because the one-sided p-value is half the two-sided one.

**Exercise 4.11.** You double the sample size of a planned test and keep everything else. What happens to the false-positive rate, the power and the minimum detectable effect?

*Solution.* The false-positive rate stays at the chosen level, because the cutoff is set under the null. The power against a fixed effect increases. The minimum detectable effect shrinks by a factor $\sqrt2$, to about 71 percent of its previous value, since it scales like $1/\sqrt n$.

#### Standard

**Exercise 4.12.** You test three new variants against one control on one metric. How do you control false positives, and what does it cost in sample size?

*Solution.* There are three comparisons in the family, so a Bonferroni correction uses level $0.05/3$ for each, a two-sided critical value of $z_{1-0.05/6}\approx2.394$ instead of 1.96. To keep power 0.8 against the same effect, the sample size per arm grows by the factor $((2.394+0.842)/(1.960+0.842))^2\approx1.33$. Dunnett's procedure, which uses the correlation created by the shared control, is slightly less conservative. Holm's procedure also applies. If only the best variant will ship, plan that final decision explicitly; picking the best of three noisy estimates overstates its effect.

**Exercise 4.13.** Nine load-time measurements have mean 12 ms and sample standard deviation 3 ms. Give a 95 percent interval for the mean, and say what would change if you needed an interval for the next single request.

*Solution.* The standard error is $3/\sqrt9=1$. With $9-1=8$ degrees of freedom, the $t$ critical value is about 2.306, so the interval is $12\pm2.31$, or $[9.69,14.31]$ ms. Using 1.96 would understate the width by about 15 percent at this sample size. A prediction interval for one new request must include that request's own variability: under a normal model it is $12\pm2.306\cdot3\sqrt{1+1/9}$, about $[4.7,19.3]$ ms. Latency is usually right-skewed, so for single requests a quantile of the observed distribution is a better description than a normal interval.

**Exercise 4.14.** Two users see a recommendation widget. User 1 has 1 click in 1 impression; user 2 has 10 clicks in 100 impressions. What is "the click-through rate"?

*Solution.* There are two different numbers. The average of the users' rates is $(1+0.1)/2=0.55$, which gives each user equal weight. The ratio of totals is $11/101\approx0.109$, which gives each impression equal weight. Neither is wrong; they answer different questions. The ratio of totals is the usual product metric, and its variance must be computed at the user level with the delta method, because impressions from one user are dependent. Choose the metric before the experiment, and never switch to whichever one is significant.

**Exercise 4.15.** A feature shows a lift of 8 percent in week 1, 3 percent in week 2 and 1 percent in week 3. What do you report?

*Solution.* A declining lift suggests a novelty effect: users try the new feature and then return to old habits. First check whether the population changed over the weeks, for example because the first week contained more heavy users, who arrive earliest. Then compare the effect by how long each user has been exposed, and separately for new users, who never saw the old experience and therefore cannot have a novelty effect. Report the most recent, stable estimate as the expected long-run effect, not the three-week average. If the decision matters, keep a small long-term holdout group that never receives the feature.

**Exercise 4.16.** A new fraud check is tested on 20 transactions and blocks none of them wrongly. The team reports "0 percent false-block rate." What can you say?

*Solution.* Zero errors in 20 trials does not show the rate is zero. A one-sided 95 percent upper bound is the rate $p$ at which observing no errors has probability 0.05: $(1-p)^{20}=0.05$, so $p=1-0.05^{1/20}\approx0.139$. The rule of three approximates it by $3/n=0.15$, because $(1-p)^n\approx e^{-np}$ and $e^{-3}\approx0.05$. A uniform prior gives a posterior mean of $1/22\approx0.045$. The honest report is "no wrong blocks in 20 transactions; the rate could still be as high as about 14 percent."

**Exercise 4.17.** Conversion dropped from 5.0 to 4.5 percent on the day a new checkout launched to everyone, with no experiment. How do you investigate?

*Solution.* Work from the cheapest explanations to the most expensive. (1) Data: did logging, the definition of a conversion, or the denominator change with the release? Compare raw event counts and a metric computed by an independent pipeline. (2) Timing and seasonality: is the drop larger than the usual day-to-day variation, and is the same weekday last week or last year similar? (3) Mix: did traffic sources, devices, countries or new-versus-returning shares change? A shift in mix can lower the overall rate even if no segment changed, as in Simpson's paradox. (4) Segments: is the drop confined to one browser, app version or payment method, which points to a bug? (5) Causal test: if the checkout is the suspect, roll it back for a random half of users, or use the old version as a holdout, and measure the difference properly. Observational before-and-after comparisons cannot separate the launch from everything else that changed that day.

#### Hard

**Exercise 4.18.** For a two-by-two table with equal group sizes $n$, show that Pearson's chi-squared statistic equals the square of the pooled two-proportion $z$ statistic.

*Solution.* Let the observed rates be $\hat p_A,\hat p_B$, the pooled rate $\hat p=(\hat p_A+\hat p_B)/2$ and $\Delta=\hat p_B-\hat p_A$. The expected conversions are $n\hat p$ in each group. Group B has $n\hat p_B-n\hat p=n\Delta/2$ more conversions than expected, and group A has $n\Delta/2$ fewer. Because the row and column totals are fixed, every cell is off by the same amount, $d=n\Delta/2$, in absolute value. The four expected counts are $n\hat p$ twice and $n(1-\hat p)$ twice, so

```math
X^2=d^2\Big(\frac{2}{n\hat p}+\frac{2}{n(1-\hat p)}\Big)=\frac{2d^2}{n\hat p(1-\hat p)}=\frac{n\Delta^2}{2\hat p(1-\hat p)}.
```

The pooled $z$ statistic is $\Delta/\sqrt{\hat p(1-\hat p)(2/n)}$, whose square is the same expression. The same identity holds for unequal group sizes, with more algebra.

**Exercise 4.19.** The same experiment gives an effect of 2.0 with standard error 0.8 as a plain difference in means, and 1.4 with standard error 0.5 after CUPED adjustment with pre-period activity. Which do you report, and why do the point estimates differ?

*Solution.* Both are unbiased under randomization. They differ because, by chance, the treatment arm had higher pre-period activity than control. The plain difference includes that imbalance, and the adjustment removes the part of it that predicts the outcome. The adjusted estimate is more precise, since its standard error is smaller, and it should be reported, provided the adjustment was specified before the results were seen. Choosing whichever analysis gives the more favorable number would be a form of the multiple-comparison problem.

**Exercise 4.20.** Five variants have exactly equal true effects. Each estimate has standard error 1. You ship the variant with the largest estimate. By how much does its estimate overstate its true effect on average?

*Solution.* The selected estimate is the maximum of five independent standard normal errors added to the common true effect. The expected maximum of five standard normals is about 1.163, so the winner looks better than it is by about 1.16 standard errors. This is the winner's curse. Remedies are to re-test the winner on fresh traffic, to shrink the estimates toward their common mean before choosing, or to plan a selection-adjusted analysis.

**Exercise 4.21.** Users are randomized, but the metric is computed per session. Each user has $m$ sessions, and the correlation between two sessions of the same user is $\rho$. Derive how much the variance of the arm mean exceeds the independent-sessions formula.

*Solution.* Let one user's sessions have variance $\sigma^2$ each and pairwise correlation $\rho$. The variance of their sum is $m\sigma^2+m(m-1)\rho\sigma^2$: $m$ variance terms plus $m(m-1)$ covariance terms. With $k$ independent users, the mean of all $km$ sessions has variance

```math
\frac{k\,m\sigma^2[1+(m-1)\rho]}{(km)^2}=\frac{\sigma^2}{km}\,[1+(m-1)\rho].
```

The bracket is the **design effect**: it multiplies the naive variance $\sigma^2/(km)$. With 50 sessions per user and $\rho=0.1$, the design effect is $1+49\cdot0.1=5.9$, so the naive standard error is too small by a factor of about $\sqrt{5.9}\approx2.4$, and naive tests produce far too many false positives. The effective number of independent observations is $km/5.9$, much closer to the number of users than to the number of sessions.

**Exercise 4.22.** An analyst slices an experiment into 20 subgroups after seeing the results, finds that users on one tablet model have a lift with $p=0.01$, and proposes launching only to them. What do you say?

*Solution.* With 20 post-hoc subgroups and no true differences, the chance that at least one has $p\le0.01$ is $1-0.99^{20}\approx0.18$, so this finding is weak. The estimate for a small selected subgroup is also inflated by the winner's curse. Treat it as a hypothesis: check whether there is a mechanism, such as a layout that only works on that screen size, and test it in a new experiment designed for that subgroup. A method designed for heterogeneous effects, with honest sample splitting, is the systematic version of this search.

**Exercise 4.23 (design round).** "We have a new search-ranking model. Design the experiment."

*Solution.* A strong answer covers the following decisions in order. *Estimand and metrics:* the primary metric, such as successful sessions per user (a search followed by a click that is not quickly abandoned), with guardrails for latency, zero-result rate and revenue, all defined in advance. *Unit:* users, not queries, because one user's queries are dependent and a user should see a consistent ranking. *Sensitivity:* ranking changes often move metrics by tenths of a percent. Compute the sample size from the metric's user-level variance, and consider CUPED with pre-period activity. For faster screening of many candidate rankers, consider **interleaving**: one user's results mix the two rankers' lists, and clicks show which ranker's results were preferred. It needs far fewer users to detect which ranker is preferred, but it measures preference rather than the business metric, so the final decision is usually confirmed with an A/B test. *Validity checks:* an A/A period or a pre-period comparison, a sample-ratio check, and logging parity between arms. *Duration:* whole weeks, longer if novelty is plausible. *Decision rule:* fixed in advance, including what happens if the primary metric improves while a guardrail worsens. *Threats:* caching or shared infrastructure that leaks the new ranking into control, and an offline evaluation set built from logs of the old ranker, which is biased toward results the old ranker chose to show.

```python
import math
import numpy as np
from scipy import stats

assert round(10 / math.sqrt(120 * 5 / 36), 2) == 2.45
assert round(2 * stats.norm.sf(10 / math.sqrt(120 * 5 / 36)), 3) == 0.014
assert round(stats.binomtest(30, 120, 1 / 6).pvalue, 3) == 0.019                          # 4.9
p4_bonf = stats.norm.ppf(1 - 0.05 / 6)
assert round(p4_bonf, 3) == 2.394
assert round(((p4_bonf + stats.norm.ppf(0.8)) / (stats.norm.ppf(0.975) + stats.norm.ppf(0.8))) ** 2, 2) == 1.33   # 4.12
p4_t8 = stats.t.ppf(0.975, 8)
assert round(p4_t8, 3) == 2.306 and [round(12 + s * p4_t8, 2) for s in (-1, 1)] == [9.69, 14.31]
assert [round(12 + s * p4_t8 * 3 * math.sqrt(1 + 1 / 9), 1) for s in (-1, 1)] == [4.7, 19.3]                  # 4.13
assert (1 + 0.1) / 2 == 0.55 and round(11 / 101, 3) == 0.109                                                 # 4.14
assert round(1 - 0.05 ** (1 / 20), 3) == 0.139 and round(1 / 22, 3) == 0.045                                 # 4.16

# 4.18: Pearson chi-squared equals the squared pooled z for an equal-size table.
for p4_ca, p4_cb, p4_n in [(120, 140, 1000), (7, 19, 60)]:
    p4_chi2 = stats.chi2_contingency([[p4_ca, p4_n - p4_ca], [p4_cb, p4_n - p4_cb]], correction=False).statistic
    p4_pool = (p4_ca + p4_cb) / (2 * p4_n)
    p4_zz = ((p4_cb - p4_ca) / p4_n) / math.sqrt(p4_pool * (1 - p4_pool) * 2 / p4_n)
    assert math.isclose(p4_chi2, p4_zz ** 2)

p4_ex_rng = np.random.default_rng(46)
assert abs(p4_ex_rng.standard_normal((400000, 5)).max(1).mean() - 1.163) < 0.01                             # 4.20

# 4.21: design effect 1 + (m - 1) rho, checked by simulation with m = 50 and rho = 0.1.
p4_k, p4_m, p4_rho = 100, 50, 0.1
p4_user = p4_ex_rng.standard_normal((4000, p4_k, 1)) * math.sqrt(p4_rho)
p4_sessions = p4_user + p4_ex_rng.standard_normal((4000, p4_k, p4_m)) * math.sqrt(1 - p4_rho)
p4_design_effect = p4_sessions.mean((1, 2)).var() / (1 / (p4_k * p4_m))
assert abs(p4_design_effect - 5.9) < 0.4
assert round(1 - 0.99 ** 20, 2) == 0.18                                                                      # 4.22
print(f"graded practice checks pass; simulated design effect {p4_design_effect:.2f} (theory 5.9)")
```

**Exercise 4.24 (monitoring, common).** A drift monitor runs a KS test on each of 300 features every day, comparing yesterday's 2 million rows with the training data, also 2 million rows. It raises an alarm when $p<0.01$, and nearly every feature alarms daily. The model's accuracy is stable. What is happening, and what do you change?

*Solution.* The 1% large-sample critical value is about $1.628\sqrt{(n+m)/(nm)}$. With $n=m=2\times10^6$ this is $1.628\times0.001=0.0016$. Real data change by more than 0.16 percentage points from day to day through weekday effects and changes in the mix of users, so the null of identical distributions is false and the test correctly detects it. It answers a question nobody asked. The multiple-testing correction is not the main fix either: a Bonferroni threshold of $0.01/300$ raises the critical value only to about 0.0023.

Instead, compare each day with a baseline of ordinary variation: compute $D$ between pairs of normal days, matched by weekday, and alarm above a high quantile of those values. Weight features by their importance to the model, and monitor the distribution of the model's score and, when labels arrive, its accuracy. Investigate when an input alarm and a score or accuracy alarm coincide.

```python
import numpy as np
s4_scale = np.sqrt(2 / 2e6)                                          # from p = 2 exp(-2 c^2), c = sqrt(ln(2 / p) / 2)
s4_crit = {p: np.sqrt(np.log(2 / p) / 2) * s4_scale for p in (0.01, 0.01 / 300)}
print("critical values", {f"{p:.1e}": round(v, 4) for p, v in s4_crit.items()})
assert np.allclose(list(s4_crit.values()), [0.0016, 0.0023], atol=5e-5)
```

## Fundamentals and follow-up

### Paired effects and experimental units

**Fundamentals.** Two systems are evaluated on each of three tasks. The new system's scores are 5, 9 and 4, and the baseline scores on the same tasks are 4, 6 and 5. What is the average paired difference?

**Follow-up.** A test assigns one variant to each user. Some users contribute one session and others contribute dozens. Explain how to estimate a user-weighted effect and how to resample for uncertainty.

### Worked solutions

**Fundamentals.** The paired differences are 1, 3 and $-1$. Their average is 1 score point. Pairing removes the task-specific baseline from each comparison.

**Follow-up.** Summarize each user's outcome over the same observation horizon. Average those summaries in each randomized group and subtract the two group means. Each user contributes one summary regardless of how many sessions they generate. In a bootstrap, resample users with their entire histories within each group. Resampling sessions independently would break the dependence between sessions of one randomized user.

## Further reading

The [NIST Engineering Statistics Handbook](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm) gives the confidence interval for a mean with estimated variance.

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

The MIT 18.650 lecture slides ([B16](source:B16)) cover maximum likelihood, the method of moments, parametric tests, goodness of fit, Bayesian statistics, and regression at the level of this chapter. Wasserman, *All of Statistics*, is the most efficient single text for the mathematical background. For bootstrap methods see Efron and Tibshirani, *An Introduction to the Bootstrap*. Kohavi, Tang, and Xu, *Trustworthy Online Controlled Experiments* (2020), is the standard practical reference for A/B testing, including sample ratio mismatch and CUPED (Deng et al., 2013). Hernán and Robins, *Causal Inference: What If* (freely available from the authors), and Pearl, Glymour, and Jewell, *Causal Inference in Statistics: A Primer*, develop the potential-outcome and graphical frameworks. Hardt and Recht, *Patterns, Predictions, and Actions* ([B05](source:B05)), connects prediction, causality, and experiments for an ML audience. Dror et al., "The hitchhiker's guide to testing statistical significance in natural language processing" (ACL 2018), and Bouthillier et al., "Accounting for variance in machine learning benchmarks" (MLSys 2021), address model comparison.

For incomplete follow-up, see Kaplan and Meier, [Nonparametric Estimation from Incomplete Observations](https://doi.org/10.1080/01621459.1958.10501452), and its independent-censoring assumption. For orthogonal scores and cross-fitting, see Chernozhukov et al., [Double/Debiased Machine Learning for Treatment and Causal Parameters](https://arxiv.org/abs/1608.00060). The finite-support and risk-set examples above are original worked derivations.

For boundary inference see the primary [rdrobust research and software references](https://github.com/rdpackages/rdrobust). For synthetic-control identification and placebo interpretation see [Abadie (2021)](https://doi.org/10.1257/jel.20191450). The reduced-form test follows [Anderson and Rubin (1949)](https://doi.org/10.1214/aoms/1177730090).
