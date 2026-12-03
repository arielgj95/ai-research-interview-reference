# Statistics: estimation, testing, experiments, and causality

Statistics asks what can be learned about an unknown data-generating process from finite, noisy observations. In machine-learning practice it answers questions such as these. Is model B really better than model A, or did it win by chance on this test set? How many examples do we need to detect a one-point improvement? Did the new ranking model increase engagement, or did engagement rise for another reason? Why did a feature that predicts the outcome fail when we intervened on it? The hard part is rarely the arithmetic. It is deciding what quantity is being estimated, under which assumptions it is estimable, and what uncertainty statement a procedure actually supports.

This chapter develops estimation (maximum likelihood, Bayesian inference, Fisher information), interval estimation and the bootstrap, hypothesis testing and power, multiple comparisons, the design and analysis of A/B tests, the statistics of comparing ML models, and causal inference from potential outcomes and causal graphs. Evaluation metrics and calibration, which build on this material, have their own chapter (Chapter 11); the design of research experiments and ablations continues in Chapter 62.

A recurring discipline runs through every section: state the estimand first, then the sampling unit and independence structure, then the estimator and its uncertainty, then the assumptions under which the conclusion holds.


![The experimental unit follows randomization and dependence, not the number of rows in a data frame.](../diagrams/foundation-cluster-units.pdf)

## Estimands, estimators, and their properties

A parameter, or estimand, is a property of the data-generating distribution: a mean $\mu$, a regression coefficient $\beta$, a model's expected accuracy on a deployment distribution, or the average effect of a treatment. A statistic is any function of the observed data. An estimator is a statistic chosen to estimate a parameter, and an estimate is its realized value. Before the data are seen, an estimator such as $\hat\mu=\frac1n\sum_iX_i$ is a random variable; an observed accuracy of $0.81$ does not mean the true accuracy is $0.81$.

The bias of $\hat\theta$ is $\mathrm{Bias}(\hat\theta)=\mathbb{E}[\hat\theta]-\theta$, and its mean squared error decomposes as

$$
\mathbb{E}[(\hat\theta-\theta)^2]=\mathrm{Var}(\hat\theta)+\mathrm{Bias}(\hat\theta)^2.
$$

To see this, add and subtract $\mathbb{E}\hat\theta$: $\mathbb{E}[(\hat\theta-\mathbb{E}\hat\theta+\mathbb{E}\hat\theta-\theta)^2]$ expands into the variance, the squared bias, and a cross term $2(\mathbb{E}\hat\theta-\theta)\mathbb{E}[\hat\theta-\mathbb{E}\hat\theta]=0$. An unbiased estimator is not automatically good; accepting some bias to reduce variance can lower the MSE, which is the logic of shrinkage, ridge regression, and regularization in general.

**Bessel's correction.** For independent $X_i$ with variance $\sigma^2$, the estimator $\frac1n\sum_i(X_i-\bar X)^2$ has expectation $\frac{n-1}{n}\sigma^2$. The reason: $\sum_i(X_i-\bar X)^2=\sum_i(X_i-\mu)^2-n(\bar X-\mu)^2$, whose expectation is $n\sigma^2-n\cdot\sigma^2/n=(n-1)\sigma^2$. Measuring deviations from the sample mean, which is itself fitted to the data, makes them systematically too small. Dividing by $n-1$ removes the bias. The difference is negligible for large $n$ but matters for the small samples typical of seed-level comparisons.

An estimator is consistent if $\hat\theta_n\to\theta$ in probability as $n\to\infty$. Consistency and unbiasedness are different properties: the variance estimator with divisor $n$ is biased but consistent, and an estimator that ignores all but the first observation is unbiased but inconsistent. Efficiency compares an estimator's variance with the Cramér-Rao bound below.

## Maximum likelihood

### Definition and examples

For independent observations $x_1,\ldots,x_n$ from a model $p(x\mid\theta)$, the likelihood is $L(\theta)=\prod_ip(x_i\mid\theta)$, viewed as a function of $\theta$ with the data fixed. It is not a probability distribution over $\theta$ and need not integrate to 1 over $\theta$. The same expression $p(x\mid\theta)$ is a probability (or density) of data when $\theta$ is fixed and a likelihood of parameters when the data are fixed. Products of many probabilities underflow, and the logarithm is monotone, so one maximizes the log-likelihood $\ell(\theta)=\sum_i\log p(x_i\mid\theta)$, or equivalently minimizes the negative log-likelihood.

**Bernoulli.** With $S=\sum_ix_i$ successes in $n$ trials, $\ell(p)=S\log p+(n-S)\log(1-p)$. Setting $\ell'(p)=S/p-(n-S)/(1-p)=0$ gives $S(1-p)=(n-S)p$, so $\hat p=S/n$, the observed frequency. The second derivative $-S/p^2-(n-S)/(1-p)^2<0$ confirms a maximum.

**Gaussian.** For $x_i\sim\mathcal{N}(\mu,\sigma^2)$, $\ell(\mu,\sigma^2)=-\frac n2\log(2\pi\sigma^2)-\frac{1}{2\sigma^2}\sum_i(x_i-\mu)^2$. The derivative in $\mu$, $\frac1{\sigma^2}\sum_i(x_i-\mu)$, vanishes at $\hat\mu=\bar x$. The derivative in $\sigma^2$, $-\frac{n}{2\sigma^2}+\frac{1}{2\sigma^4}\sum_i(x_i-\mu)^2$, vanishes at $\hat\sigma^2=\frac1n\sum_i(x_i-\bar x)^2$, the biased variance estimator: maximum likelihood estimators are often biased in finite samples.

### Loss functions are noise models

Suppose $y=f_\theta(x)+\epsilon$. The negative log-likelihood of the observations is a loss function, and different noise distributions give different losses.

With Gaussian noise $\epsilon\sim\mathcal{N}(0,\sigma^2)$, $-\log p(y\mid x,\theta)=\frac{(y-f_\theta(x))^2}{2\sigma^2}+\frac12\log(2\pi\sigma^2)$, so with fixed $\sigma$ maximum likelihood is least squares, and the fitted $f$ estimates the conditional mean. With Laplace noise $p(\epsilon)\propto e^{-|\epsilon|/b}$, the negative log-likelihood is proportional to $|y-f_\theta(x)|$, so maximum likelihood is least absolute deviations, and the fitted $f$ estimates the conditional median, which is robust to outliers. With a Bernoulli output $p(y=1\mid x)=\sigma(f_\theta(x))$, the negative log-likelihood is binary cross-entropy. With a categorical output, it is softmax cross-entropy. The pinball (quantile) loss $\max(\tau r,(\tau-1)r)$ for residual $r$ corresponds to an asymmetric Laplace likelihood and estimates the $\tau$-quantile. If the noise variance depends on $x$ and is predicted by the model, the Gaussian negative log-likelihood $\frac{(y-\mu(x))^2}{2\sigma(x)^2}+\log\sigma(x)$ learns heteroscedastic uncertainty (Chapter 55).

Choosing between MSE and MAE is therefore choosing between assumptions about the noise, and between estimating a mean and a median.

### Asymptotics and the delta method

Under regularity conditions (identifiability, smoothness, the true parameter in the interior of the parameter space), the maximum-likelihood estimator is consistent and asymptotically normal:

$$
\sqrt n\thinspace (\hat\theta_n-\theta^\ast)\Rightarrow\mathcal{N}\big(0,\thinspace F(\theta^\ast)^{-1}\big),
$$

where $F$ is the per-observation Fisher information of Chapter 3. The intuition: the log-likelihood is a sum of $n$ terms, its gradient at $\theta^\ast$ is a sum of zero-mean scores with covariance $nF$, and a Newton step from $\theta^\ast$ divides that gradient by the curvature $nF$. Standard errors of maximum-likelihood estimates come from the inverse of the observed information, $-\nabla^2\ell(\hat\theta)$. When the model is misspecified, the estimator converges to the KL-closest member of the model family, and the correct asymptotic covariance becomes the "sandwich" $F^{-1}JF^{-1}$, with $J$ the covariance of the score, which is the basis of robust standard errors.

The delta method transfers asymptotic normality through a smooth function: if $\sqrt n(\hat\theta-\theta)\Rightarrow\mathcal{N}(0,\sigma^2)$ and $g$ is differentiable with $g'(\theta)\neq0$, then $\sqrt n(g(\hat\theta)-g(\theta))\Rightarrow\mathcal{N}(0,g'(\theta)^2\sigma^2)$. It follows from the linearization $g(\hat\theta)\approx g(\theta)+g'(\theta)(\hat\theta-\theta)$. For example, the standard error of a log-odds estimate $\log\frac{\hat p}{1-\hat p}$ is approximately $\frac{1}{\sqrt{np(1-p)}}$, because $g'(p)=\frac{1}{p(1-p)}$ and $\mathrm{Var}(\hat p)=p(1-p)/n$.

### The Cramér-Rao bound

For an unbiased estimator from $n$ independent observations, under regularity conditions,

$$
\mathrm{Var}(\hat\theta)\ge\frac{1}{nF(\theta)}
$$

(in several dimensions, $\mathrm{Cov}(\hat\theta)\succeq(nF)^{-1}$). *Proof sketch in one dimension.* Let $s=\sum_i\partial_\theta\log p(x_i\mid\theta)$ be the total score, with mean 0 and variance $nF$. Differentiating $\mathbb{E}_\theta[\hat\theta]=\theta$ with respect to $\theta$ gives $\mathrm{Cov}(\hat\theta,s)=1$. By Cauchy-Schwarz, $1=\mathrm{Cov}(\hat\theta,s)^2\le\mathrm{Var}(\hat\theta)\thinspace nF$. $\square$ For a Bernoulli parameter, $F=1/(p(1-p))$, and $\hat p=S/n$ has variance $p(1-p)/n$, attaining the bound. The bound does not apply to biased estimators, which can have lower variance, or to irregular models such as the uniform on $[0,\theta]$, where the maximum of the sample converges at rate $1/n$ rather than $1/\sqrt n$.

### Sufficiency

A statistic $T(X)$ is sufficient for $\theta$ when, given $T$, the rest of the sample carries no information about $\theta$. The factorization theorem gives a test: $T$ is sufficient if and only if $p(x\mid\theta)=g(T(x),\theta)h(x)$. For Bernoulli data, $p(x\mid p)=p^{S}(1-p)^{n-S}$ depends on the data only through $S$, so the number of successes is sufficient and the order of outcomes is irrelevant to inference about $p$. In an exponential family, the sum of the sufficient statistics $\sum_iT(x_i)$ is sufficient, which is why moment matching recovers the maximum-likelihood estimate.

## Bayesian estimation

### Posterior, MAP, and posterior predictive

Bayes' theorem gives $p(\theta\mid D)\propto p(D\mid\theta)p(\theta)$. The maximum a posteriori (MAP) estimate is the posterior mode,

$$
\hat\theta_{\mathrm{MAP}}=\arg\min_\theta\big[-\log p(D\mid\theta)-\log p(\theta)\big],
$$

so the prior acts as a regularizer. A Gaussian prior $\theta\sim\mathcal{N}(0,\tau^2I)$ contributes $\frac{1}{2\tau^2}\Vert\theta\Vert^2$, an $\ell_2$ penalty with strength $\lambda=1/(2\tau^2)$ relative to the log-likelihood. A Laplace prior $p(\theta_i)\propto e^{-|\theta_i|/b}$ contributes $\frac1b\Vert\theta\Vert_1$. Weight decay is a Gaussian prior; the lasso is a Laplace prior.

Full Bayesian inference keeps the entire posterior and predicts by averaging over it:

$$
p(y^\ast\mid x^\ast,D)=\int p(y^\ast\mid x^\ast,\theta)\thinspace p(\theta\mid D)\thinspace d\theta.
$$

The posterior predictive accounts for parameter uncertainty that a point estimate ignores, which matters most with little data or far from the training distribution. For neural networks the integral is intractable, and Chapter 55 covers approximations such as Laplace's method, variational inference, MC dropout, and deep ensembles.

MAP is not invariant to reparameterization (the mode of a density moves under nonlinear changes of variables, as shown in Chapter 3), while the posterior mean and posterior predictive are coherent probability statements given the model.

### Conjugate updates

A prior is conjugate to a likelihood when the posterior is in the same family. With a Beta($\alpha,\beta$) prior on a Bernoulli probability and $s$ successes and $f$ failures,

$$
p(p\mid D)\propto p^{s}(1-p)^{f}\cdot p^{\alpha-1}(1-p)^{\beta-1}=p^{\alpha+s-1}(1-p)^{\beta+f-1},
$$

a Beta($\alpha+s,\beta+f$). The posterior mean $\frac{\alpha+s}{\alpha+\beta+s+f}$ is a weighted average of the prior mean and the observed frequency, with the prior acting as $\alpha+\beta$ pseudo-observations. Laplace's rule of succession, $\frac{s+1}{n+2}$, is the uniform prior $\alpha=\beta=1$. For a Gaussian mean with known noise variance $\sigma^2$ and a prior $\mathcal{N}(\mu_0,\tau_0^2)$, the posterior is Gaussian with precision $1/\tau_0^2+n/\sigma^2$ (precisions add) and mean equal to the precision-weighted average of $\mu_0$ and $\bar x$. With little data the prior dominates; with much data the likelihood does. A Bayesian analysis should therefore report how sensitive its conclusions are to the prior, especially in low-data regimes.

### Credible intervals and posterior predictive checks

A 95% credible interval contains 95% of the posterior probability. Given the model and prior, it supports the statement "the parameter lies in this interval with probability 0.95", which a frequentist confidence interval does not. It does not by itself guarantee frequentist coverage. A posterior predictive check simulates replicated data from the fitted model, $y^{\mathrm{rep}}\sim p(y\mid\theta)$ with $\theta\sim p(\theta\mid D)$, and compares statistics of the replicates with those of the observed data. A model that cannot reproduce basic features of the data, such as its variance, tail behaviour, or proportion of zeros, can yield a precise posterior that is precisely wrong.

## Confidence intervals and the bootstrap

### Normal and $t$ intervals

If $\hat\mu$ is approximately $\mathcal{N}(\mu,\mathrm{SE}^2)$, then $\hat\mu\pm z_{1-\alpha/2}\thinspace \mathrm{SE}$ is an approximate $1-\alpha$ confidence interval, with $z_{0.975}\approx1.96$. For a mean, $\mathrm{SE}=s/\sqrt n$ with $s$ the sample standard deviation. For an accuracy $\hat p$ on $n$ independent examples, $\mathrm{SE}=\sqrt{\hat p(1-\hat p)/n}$; at $\hat p=0.8$ and $n=1000$ this is $\sqrt{0.16/1000}\approx0.0126$, so the 95% interval is about $\pm2.5$ percentage points. Distinguishing two models that differ by one point on such a test set requires either far more data or a paired analysis.

For Gaussian data with unknown variance, $(\bar X-\mu)/(s/\sqrt n)$ follows Student's $t$ distribution with $n-1$ degrees of freedom, whose heavier tails widen the interval for small $n$: $t_{0.975,2}=4.30$ and $t_{0.975,4}=2.78$, against 1.96. With three training seeds, an interval for the mean score is more than twice as wide as the normal approximation suggests. For proportions near 0 or 1, or small $n$, the Wilson interval is more reliable than the normal approximation.

**Interpretation.** A 95% confidence procedure produces intervals that contain the fixed true parameter in 95% of repeated samples. After a specific interval is computed, the frequentist framework assigns it no probability of containing the parameter; it either does or does not. The width scales like $\sigma/\sqrt n$, so precision can be bought with more data, but also with lower measurement variance, pairing, and stratification.

A confidence interval estimates a parameter such as a mean. A prediction interval covers a future observation and must include the observation's own variability: for Gaussian data it is roughly $\bar x\pm1.96\thinspace s\sqrt{1+1/n}$, which does not shrink to zero width as $n$ grows. Mean latency can be known very precisely while individual requests remain highly variable.

### The bootstrap

The bootstrap approximates the sampling distribution of a statistic by resampling the observed data with replacement. Given data $z_1,\ldots,z_n$ and a statistic $T$, draw $B$ bootstrap samples of size $n$ with replacement, compute $T_b$ on each, and use the spread of $T_1,\ldots,T_B$: their standard deviation estimates the standard error, and their 2.5% and 97.5% quantiles give a percentile interval. More refined versions, such as BCa intervals, correct for bias and skewness. The bootstrap needs no closed-form variance and works for F1, BLEU, AUC, win rates, and ratios of means. It treats the empirical distribution as a stand-in for the population, and it can fail for statistics that depend on extremes (the maximum), for very small samples, and for heavy-tailed data.

**Resample the independent unit.** The naive bootstrap assumes that observations are independent and identically distributed. If 100 users contribute 50 interactions each, the 5,000 interactions are not independent; resampling them individually understates uncertainty, potentially by a large factor. The cluster bootstrap resamples users with replacement and keeps all of each selected user's interactions. Time series need block bootstraps; paired comparisons need paired bootstraps that resample examples and recompute both models' metrics on the same resampled set. If one source problem generates ten paraphrases in an LLM benchmark, resample source problems. The effective sample size is determined by the unit of independence, not the number of rows.

## Hypothesis testing

### The logic of a test

A test specifies a null hypothesis $H_0$, a test statistic $T$, and the distribution of $T$ under $H_0$. The p-value is the probability, computed assuming $H_0$ and the test's assumptions, of a statistic at least as extreme as the one observed. It is not $P(H_0\mid\text{data})$, which would require a prior over hypotheses; a p-value of 0.03 does not mean a 3% chance that the null is true.

A Type I error rejects a true null, with probability controlled at the significance level $\alpha$. A Type II error fails to reject a false null, with probability $\beta$; the power is $1-\beta$, defined for a specific alternative effect size. Power increases with the effect size and the sample size, and decreases with noise and with stricter $\alpha$.

"Fail to reject" does not mean "the null is true". A non-significant result from an underpowered experiment is uninformative. To claim equivalence, define a margin $\delta$ of practically irrelevant differences and test whether the effect lies in $[-\delta,\delta]$ (two one-sided tests, TOST). A noninferiority test, used when replacing a model with a cheaper one, asks whether the new model's metric exceeds the old one's minus an acceptable margin.

Statistical significance is not practical significance. With a million test examples, a 0.01-point accuracy difference can be significant and operationally irrelevant; with 200 examples, a five-point improvement can be non-significant. Report the effect size with its confidence interval, and decide in advance what size of effect matters.

### Common tests

**One-sample and two-sample $t$-tests.** $t=(\bar X-\mu_0)/(s/\sqrt n)$ for a one-sample test. For two independent groups, Welch's statistic $(\bar X_A-\bar X_B)/\sqrt{s_A^2/n_A+s_B^2/n_B}$ does not assume equal variances.

**Two proportions.** For conversion rates $\hat p_A$ and $\hat p_B$, $z=(\hat p_B-\hat p_A)/\sqrt{\hat p(1-\hat p)(1/n_A+1/n_B)}$ with the pooled rate $\hat p$ under the null.

**Paired tests.** When two models are evaluated on the same examples, analyze per-example differences $D_i=X_{A,i}-X_{B,i}$. Pairing helps because

$$
\mathrm{Var}(X_A-X_B)=\mathrm{Var}(X_A)+\mathrm{Var}(X_B)-2\thinspace \mathrm{Cov}(X_A,X_B),
$$

and two models tend to find the same examples easy or hard, which makes the covariance positive and the variance of the difference much smaller than the sum. Ignoring the pairing wastes most of the information in a typical model comparison.

**McNemar's test.** For paired binary outcomes (correct or wrong), only the discordant examples carry information about which model is better: $n_{01}$ examples where A is wrong and B right, and $n_{10}$ where A is right and B wrong. Under the null of equal accuracy, each discordant example is equally likely to go either way, so $n_{01}\sim\mathrm{Binomial}(n_{01}+n_{10},1/2)$, with the statistic $(n_{01}-n_{10})^2/(n_{01}+n_{10})\approx\chi^2_1$ for large counts. Examples both models get right, or both get wrong, say nothing about their difference.

**Permutation tests.** Under the null that group labels are exchangeable, permuting them leaves the distribution of the statistic unchanged. Compute the statistic on many random permutations and report the fraction at least as extreme as the observed value, as $(k+1)/(B+1)$ to avoid a p-value of zero. For paired model comparisons, randomly swap the A and B outputs within each example. Permutation tests make no distributional assumption beyond exchangeability, and they are exact for any statistic.

**Likelihood-ratio, Wald, and score tests.** For nested models, $2(\ell(\hat\theta_1)-\ell(\hat\theta_0))$ is asymptotically $\chi^2$ with degrees of freedom equal to the difference in parameter count (Wilks' theorem). The Wald test measures how many standard errors the estimate lies from the null value; the score test measures the slope of the log-likelihood at the null. They agree asymptotically and can differ in finite samples or irregular problems; Wilks' theorem fails when the null lies on the boundary of the parameter space, for example when testing whether a variance component is zero.

**Bootstrap or permutation?** The bootstrap estimates the sampling variability of an estimator, giving standard errors and confidence intervals. The permutation test constructs a null distribution under exchangeability, giving a p-value. They answer different questions even though both resample data.

### Sample size and power

For a two-sample comparison of means with equal group sizes $n$, known standard deviation $\sigma$, and true difference $\Delta$, the difference of means has standard error $\sigma\sqrt{2/n}$. A two-sided test at level $\alpha$ rejects when the observed difference exceeds $z_{1-\alpha/2}\sigma\sqrt{2/n}$. For power $1-\beta$ under the alternative, the true difference must sit $z_{1-\beta}$ standard errors beyond that threshold:

$$
\Delta=(z_{1-\alpha/2}+z_{1-\beta})\thinspace \sigma\sqrt{2/n}\quad\Longrightarrow\quad n=\frac{2\sigma^2(z_{1-\alpha/2}+z_{1-\beta})^2}{\Delta^2}.
$$

With $\alpha=0.05$ and 80% power, $(1.96+0.84)^2=7.84$, so $n\approx15.7\thinspace \sigma^2/\Delta^2$ per group. For a standardized effect $d=\Delta/\sigma=0.5$, $n\approx63$ per group. Two facts follow. The required sample size scales as $1/\Delta^2$: detecting an effect half as large needs four times the data. And power analysis belongs before the experiment, fixing the minimum effect worth detecting. For a conversion rate near 5%, $\sigma^2=0.05\cdot0.95=0.0475$, and detecting a relative lift of 2% ($\Delta=0.001$) needs $n\approx15.7\cdot0.0475/10^{-6}\approx745{,}000$ users per arm. This is why small product effects need large experiments or variance reduction.

### Multiple comparisons

If $m$ independent null hypotheses are each tested at $\alpha=0.05$, the probability of at least one false rejection when all nulls are true is $1-(1-\alpha)^m$: 0.64 for $m=20$ and 0.994 for $m=100$. Trying 100 hyperparameter configurations and reporting the best against a baseline is a multiple-comparison problem, as is evaluating on 20 benchmarks and highlighting the ones that improved.

The family-wise error rate (FWER) is the probability of any false rejection. Bonferroni controls it by testing each hypothesis at $\alpha/m$, which is valid under arbitrary dependence (by the union bound) but conservative. Holm's step-down procedure sorts p-values $p_{(1)}\le\cdots\le p_{(m)}$ and rejects $p_{(i)}$ while $p_{(i)}\le\alpha/(m-i+1)$, stopping at the first failure; it also controls FWER and is uniformly more powerful.

The false discovery rate (FDR) is the expected fraction of false rejections among all rejections. The Benjamini-Hochberg procedure finds the largest $k$ with $p_{(k)}\le\frac kmq$ and rejects hypotheses $1,\ldots,k$; it controls the FDR at level $q$ for independent or positively dependent tests. FDR control is more appropriate when many discoveries are expected and a few false ones are acceptable, such as screening features or genes. The choice between FWER and FDR depends on the cost of a single false positive.

Multiplicity also arises without formal tests. Choosing among metrics, subsets, checkpoints, seeds, and preprocessing variants after seeing the results ("researcher degrees of freedom") inflates the effective number of hypotheses, and reporting only the favourable outcome is p-hacking even when unintentional. Pre-specifying the primary analysis, separating exploratory from confirmatory work, and holding out a final test set are the remedies.

### Sequential testing and peeking

Checking a fixed-horizon p-value repeatedly and stopping as soon as it falls below 0.05 inflates the false-positive rate well above 5%, because repeated opportunities for rejection change the distribution of the selected statistic. Under standard iid nondegenerate finite-variance null models, continuing forever with fixed nominal standardized cutoffs can eventually reject with probability one; finite-horizon inflation depends on the model, look schedule and stopping rule. Monitoring daily for a month can push the error rate several times above nominal. Valid continuous monitoring requires sequential procedures: group-sequential designs with alpha-spending functions that allocate the error budget across planned looks, the sequential probability ratio test (SPRT), which stops when the likelihood ratio between two simple hypotheses crosses thresholds near $(1-\beta)/\alpha$ or $\beta/(1-\alpha)$, and confidence sequences, intervals $C_t$ with simultaneous coverage $P(\forall t:\theta\in C_t)\ge1-\alpha$, which permit stopping at any time. Bayesian posteriors obey the likelihood principle and are not invalidated by optional stopping in the same way, but their frequentist error rates still depend on the stopping rule and prior.

## Designing and analysing A/B tests

An online controlled experiment randomly assigns units (users, sessions, requests) to control or treatment and compares outcomes. Random assignment makes treatment independent of all pre-treatment characteristics in expectation, observed or not, which is why a randomized difference in means estimates a causal effect.

**Before the experiment**, define the primary metric and the minimum detectable effect, the randomization unit, the analysis unit, the duration (covering weekly cycles), the guardrail metrics that must not degrade (latency, errors, revenue), and the stopping rule, and compute the required sample size.

**Randomization unit.** If the treatment acts on a user's whole experience, randomize users, not page views; analysing page views as independent understates the variance, because a user's page views are correlated (the clustering problem of the bootstrap section). If users interact with each other, as in a marketplace, a social network, or a shared cache, one user's treatment can affect another's outcome, violating the no-interference assumption; cluster randomization (by region, team, or graph cluster) or switchback designs (alternating treatment over time) address this at a cost in power.

**Sample ratio mismatch.** If a nominal 50/50 split yields 50.8%/49.2% of a million users, a chi-squared test gives a p-value around $10^{-57}$, far too small for chance: something is broken in bucketing, logging, eligibility, or bot filtering. Investigate before interpreting any metric.

**Variance reduction (CUPED).** If a pre-experiment covariate $X$ (such as each user's metric in the previous month) is correlated with the outcome $Y$, the adjusted outcome $Y-\theta(X-\bar X)$, with $\theta=\mathrm{Cov}(X,Y)/\mathrm{Var}(X)$, has the same expected treatment difference (because $X$ is unaffected by treatment and balanced by randomization) and variance reduced by the factor $1-\rho^2$. With $\rho=0.7$, the variance roughly halves, which is equivalent to doubling the sample. It is the control-variate idea of Chapter 3 applied to experiments. Stratified randomization achieves similar gains by design.

**Time effects.** Novelty effects (users explore a new feature, then lose interest) and primacy effects (users initially resist change) make early results unrepresentative; look at treatment effects over time and by user tenure. Carryover arises when users who switch arms retain the previous experience.

**Noncompliance.** If some assigned users never receive the treatment (the feature fails to load, or users opt out), comparing users by received treatment reintroduces confounding. The intention-to-treat effect $\mathbb{E}[Y\mid Z=1]-\mathbb{E}[Y\mid Z=0]$, comparing by assignment $Z$, preserves randomization and estimates the effect of offering the treatment. Under additional assumptions, dividing it by the difference in uptake rates estimates the effect on compliers (the local average treatment effect), an instrumental-variable estimator with assignment as the instrument.

**Bayesian A/B testing.** Placing Beta priors on two conversion rates gives Beta posteriors, from which $P(p_B>p_A\mid D)$ and the expected loss of shipping each variant can be computed by sampling. This answers the decision question directly, but the result remains conditional on the prior and the model, and repeated looks still affect frequentist error rates.

## Comparing machine-learning models

Benchmark comparisons fail at the statistical level more often than at the modelling level. The following points are the ones interviewers probe.

**Two sources of variance.** A reported score varies because the test set is a finite sample from the deployment distribution, and because training is random (initialization, data order, dropout, nondeterministic kernels). They are different sources and must not be conflated. If $M_{s,i}$ is the metric for training seed $s$ and test item $i$, a complete analysis accounts for both, for example by a hierarchical bootstrap that resamples seeds and items. Two seeds trained on the same data and evaluated on the same test set are not independent samples of the deployment metric.

**Standard deviation versus standard error.** "$85.2\pm0.3$" is ambiguous: it may be a standard deviation across seeds, a standard error of the mean, or a confidence interval, and it may refer to seeds or test examples. Label it. With $k$ seeds, the standard error of the mean is $s/\sqrt k$, and with $k=3$ the sample standard deviation itself is very noisy; a 95% interval for $\sigma$ from three samples spans roughly a factor of 12 (from about $0.52s$ to $6.3s$).

**Selection effects.** Reporting the best of 20 seeds for a new method against one seed of the baseline inflates the comparison by the expected maximum of 20 draws, about $1.87\sigma$ for Gaussian scores. Tuning the new method extensively while using the baseline's published hyperparameters is the same error. Compare methods with matched tuning budgets. Choosing the best checkpoint or configuration on the test set turns it into a validation set; its score is then optimistically biased, the winner's curse. Extreme results also regress toward the mean on replication: a configuration that won by chance will look worse when re-run.

**Paired comparisons.** Evaluate both models on the same examples and use paired tests: a paired $t$-test or paired bootstrap on per-example scores, McNemar for accuracy, a paired permutation test for complex metrics. For seeds, pairing each seed of A with the same seed and data order of B removes shared variance.

**Matched comparisons.** An architecture claim requires matching what is not being studied: training compute (a model trained with twice the FLOPs may win for that reason alone), data, tuning effort, and evaluation protocol. Chapter 62 develops ablation design.

**Cross-validation.** $K$-fold cross-validation trains on $K-1$ folds and validates on the held-out fold, rotating so every example is validated once. It uses data efficiently for model selection on small datasets. The $K$ fold scores are not independent, because the training sets overlap heavily, so the naive standard error $s/\sqrt K$ underestimates uncertainty; no unbiased estimator of the variance of $K$-fold cross-validation exists in general (Bengio and Grandvalet, 2004). When cross-validation is used both to tune hyperparameters and to report performance, nested cross-validation (an inner loop for tuning inside each outer fold) is needed to avoid optimistic bias.

**Leakage.** Leakage occurs when the training procedure uses information that would not be available at prediction time, producing unrealistically good evaluations. Common forms are fitting preprocessing (normalization statistics, imputation, feature selection, vocabularies) on the full dataset before splitting; random splits of time series that let the model train on the future; the same user, patient, or document appearing in both train and test (use group splits); target-derived features; duplicates and near-duplicates across splits; and, for foundation models, benchmark contamination, test items present in web-scale pretraining data. Fit every preprocessing step on the training split only, and treat any surprisingly strong result as a leakage suspect first.

**Means, tails, and heavy-tailed data.** Two systems with the same mean latency can have very different p99 latency, and estimating a 99th percentile reliably needs many more samples than estimating a mean, since only 1% of observations inform it. Heavy-tailed measurements (training times, financial returns, some per-example losses) make sample means unstable; the median, trimmed means, or median-of-means estimators (split the data into groups, average within groups, take the median of the group means) give robust estimates with exponential concentration under only a finite-variance assumption. Worst-group accuracy and distributionally robust objectives (Chapter 57) target tails across subpopulations rather than across examples.

**Measurement error.** If labels or judges are noisy, metrics are biased toward chance and differences between models shrink. Estimate annotator agreement with Cohen's kappa, $\kappa=(p_o-p_e)/(1-p_e)$, which corrects the observed agreement $p_o$ for the agreement $p_e$ expected by chance. Two annotators labelling 90% "positive" agree by chance 82% of the time ($0.9^2+0.1^2$), so 90% raw agreement corresponds to $\kappa=(0.9-0.82)/0.18\approx0.44$, only moderate. Consensus is not truth when annotators share a misconception.

## Linear regression as statistical inference

In the model $y=X\beta+\varepsilon$, the ordinary least squares estimator $\hat\beta=(X^\top X)^{-1}X^\top y$ (computed by QR, Chapter 1) is unbiased when $\mathbb{E}[\varepsilon\mid X]=0$ (exogeneity): substituting, $\hat\beta=\beta+(X^\top X)^{-1}X^\top\varepsilon$, whose conditional mean is $\beta$. If additionally the errors are uncorrelated with constant variance $\sigma^2$ (homoscedasticity), $\mathrm{Cov}(\hat\beta\mid X)=\sigma^2(X^\top X)^{-1}$, and the Gauss-Markov theorem states that OLS has the smallest variance among linear unbiased estimators. Homoscedasticity is not needed for unbiasedness, only for this variance formula; with heteroscedastic errors, the sandwich estimator $(X^\top X)^{-1}X^\top\mathrm{diag}(\hat\varepsilon_i^2)X(X^\top X)^{-1}$ gives valid ("robust") standard errors without changing the point estimate. Multicollinearity makes $X^\top X$ ill-conditioned and inflates coefficient variances, the variance inflation factor for coefficient $j$ being $1/(1-R_j^2)$ where $R_j^2$ is the fit of feature $j$ on the others; predictions can remain accurate while individual coefficients are unstable and uninterpretable.

In logistic regression, $\log\frac{p}{1-p}=x^\top\beta$, so increasing $x_j$ by one unit multiplies the odds, not the probability, by $e^{\beta_j}$. An odds ratio of 2 moves a probability of 0.5 to 0.67 but a probability of 0.01 only to about 0.02.

## Causal inference

### Prediction versus intervention

A predictive model estimates $P(Y\mid X=x)$: what we expect to see in units that happen to have $X=x$. A causal question asks about $P(Y\mid\mathrm{do}(X=x))$: what would happen if we set $X$ to $x$. The two differ whenever something influences both $X$ and $Y$. Hospital admission predicts mortality, but admitting more people does not increase deaths. A predictive association can be useful for prediction even when it is not causal: a confounder-driven feature predicts well as long as the confounding structure is stable, and fails when deployment or an intervention changes that structure.

### Potential outcomes

For each unit $i$ and binary treatment, define potential outcomes $Y_i(1)$ and $Y_i(0)$, the outcomes under treatment and under control. The individual effect is $Y_i(1)-Y_i(0)$, and the average treatment effect is $\mathrm{ATE}=\mathbb{E}[Y(1)-Y(0)]$. The fundamental problem of causal inference is that only one potential outcome is observed per unit, so individual effects are never observed directly. Under random assignment, treatment $T$ is independent of the potential outcomes, so $\mathbb{E}[Y\mid T=1]=\mathbb{E}[Y(1)\mid T=1]=\mathbb{E}[Y(1)]$, and similarly for control; the difference in observed group means is an unbiased estimate of the ATE. In observational data, treated and untreated units differ systematically, and

$$
\mathbb{E}[Y\mid T=1]-\mathbb{E}[Y\mid T=0]=\mathrm{ATT}+\underbrace{\mathbb{E}[Y(0)\mid T=1]-\mathbb{E}[Y(0)\mid T=0]}_{\text{selection bias}},
$$

where ATT is the average effect on the treated. The naive difference mixes the effect with the baseline difference between groups. The framework also assumes consistency (the observed outcome equals the potential outcome of the received treatment) and no interference between units (SUTVA).

### Causal graphs: confounders, mediators, colliders

A causal directed acyclic graph (DAG) encodes assumptions about which variables cause which. Three local structures determine whether to adjust for a variable $Z$ when estimating the effect of $X$ on $Y$.

A confounder is a common cause, $X\leftarrow Z\rightarrow Y$. It opens a non-causal "backdoor" path; adjusting for $Z$ blocks it. Exercise and health are both influenced by diet; comparing exercisers with non-exercisers without adjusting for diet confounds the effect of exercise.

A mediator lies on the causal path, $X\rightarrow M\rightarrow Y$. Adjusting for $M$ removes part of the effect being estimated; whether to adjust depends on whether the estimand is the total effect or the direct effect.

A collider is a common effect, $X\rightarrow C\leftarrow Y$. The path is blocked unless one conditions on $C$ or its descendants, which opens it and creates a spurious association. If either academic strength or industry experience gets a candidate hired, then among hired employees the two traits appear negatively correlated even if they are independent among applicants. Selection into a dataset is often a hidden collider: training data collected only from approved loans, or papers that passed peer review.

The backdoor criterion formalizes adjustment: a set $Z$ suffices if it blocks every backdoor path from $X$ to $Y$ and contains no descendant of $X$. Then

$$
P(Y\mid\mathrm{do}(X=x))=\sum_zP(Y\mid X=x,Z=z)\thinspace P(Z=z),
$$

the adjustment formula: compute the effect within each stratum of $Z$ and average with the population weights of $Z$, not the weights among the treated. "Control for everything" is wrong: adjusting for mediators, colliders, or post-treatment variables introduces bias.

### Simpson's paradox

An association can reverse when data are stratified. Suppose model A is evaluated on 100 easy examples (90 correct) and 20 hard ones (6 correct), and model B on 20 easy (19 correct) and 100 hard (40 correct). Overall, A scores $96/120=80\%$ and B scores $59/120\approx49\%$. Yet B is better within each stratum: $95\%$ versus $90\%$ on easy examples, and $40\%$ versus $30\%$ on hard ones. The aggregate reverses because the two models were evaluated on different mixtures of difficulty. Nothing is paradoxical; aggregation changes the weights. The causal question decides which comparison is right: here difficulty is a confounder of the "which model" comparison, so the stratified comparison (weighted by a common difficulty mix) answers the question "which model is better". Always ask whether metrics differ by segment, such as context length, class, language, device, or user group.

### Estimating effects from observational data

**Propensity scores and inverse probability weighting.** Let $e(x)=P(T=1\mid X=x)$ be the propensity score. If $X$ contains all confounders (unconfoundedness) and $0<e(x)<1$ for all $x$ (overlap, or positivity), then

$$
\mathrm{ATE}=\mathbb{E}\Big[\frac{TY}{e(X)}-\frac{(1-T)Y}{1-e(X)}\Big].
$$

Each treated unit is weighted by the inverse probability of being treated, recreating a population in which treatment is independent of $X$. When propensities approach 0 or 1, the weights explode and the variance can become arbitrarily large. Where $e(x)$ equals exactly 0 or 1 for a region of $x$, no data exist for the counterfactual arm there, and the effect is not identified nonparametrically in that region by any method. Trimming or overlap weighting changes the estimand to the population with overlap, which must be stated.

**Doubly robust estimation.** Combine an outcome model $\hat\mu_t(x)\approx\mathbb{E}[Y\mid X=x,T=t]$ with the propensity model:

$$
\hat\tau_{\mathrm{DR}}=\frac1n\sum_i\Big[\hat\mu_1(x_i)-\hat\mu_0(x_i)+\frac{T_i(Y_i-\hat\mu_1(x_i))}{\hat e(x_i)}-\frac{(1-T_i)(Y_i-\hat\mu_0(x_i))}{1-\hat e(x_i)}\Big].
$$

It is consistent if either the outcome model or the propensity model is correct, and it underlies modern double machine learning, which fits both nuisance models with flexible ML and uses cross-fitting to avoid overfitting bias.

**Instrumental variables.** When unobserved confounding cannot be adjusted for, an instrument $Z$ can identify an effect if $Z$ affects the treatment $X$ (relevance), affects $Y$ only through $X$ (exclusion), and is independent of the unobserved confounders. With a binary instrument and treatment, and under monotonicity (no defiers), the Wald estimator $\frac{\mathbb{E}[Y\mid Z=1]-\mathbb{E}[Y\mid Z=0]}{\mathbb{E}[X\mid Z=1]-\mathbb{E}[X\mid Z=0]}$ estimates the effect for compliers, rather than necessarily the population ATE. Random assignment in an experiment with noncompliance is the cleanest instrument. Exclusion cannot be tested from data and must be argued from the domain; weak instruments (small denominators) give unstable, biased estimates.

**Heterogeneous effects and uplift.** The average effect can hide subgroups that benefit and subgroups that are harmed. The conditional average treatment effect $\tau(x)=\mathbb{E}[Y(1)-Y(0)\mid X=x]$ is the target of uplift modelling, which predicts who will respond to an intervention rather than who will have a good outcome. Targeting a promotion at customers predicted to buy anyway wastes it on people whose behaviour it does not change.

**Off-policy evaluation.** Evaluating a new recommendation policy $\pi$ from logs collected under a behaviour policy $\mu$ is a causal question. The importance-sampling estimator $\frac1n\sum_i\frac{\pi(a_i\mid x_i)}{\mu(a_i\mid x_i)}r_i$ is unbiased when $\mu$ covers $\pi$'s actions, its self-normalized version divides by the sum of the weights, and doubly robust versions add a reward model. These estimators reappear in Chapter 31 (bandits) and Chapter 30 (offline RL).

### Missing data

Data are missing completely at random (MCAR) when missingness is independent of all data, missing at random (MAR) when it depends only on observed values, and missing not at random (MNAR) when it depends on the missing values themselves, as when people with high incomes decline to report income. Complete-case analysis is unbiased under MCAR but wasteful; it can be biased under MAR, where multiple imputation or likelihood methods using the observed covariates are valid. Under MNAR, no method is valid without assumptions about the missingness mechanism. For prediction, a missingness indicator can itself be a useful feature (a missing lab test may signal a healthy patient), but that pattern can shift when data-collection practices change.

**A worked example of the bias.** Suppose income $Y$ is missing more often for people who are older ($X$), and income rises with age. Under MAR given age, the complete cases over-represent the young, so the complete-case mean of $Y$ is too low; but within each age the observed incomes are representative, so a regression of $Y$ on $X$ fitted on complete cases is still unbiased, and predicting the missing incomes from it (or reweighting complete cases by the inverse probability of being observed given age) recovers the population mean. If instead high earners themselves decline to answer (MNAR), no method using only age and the observed incomes can recover the mean; one must model the missingness (a selection model), collect a follow-up sample of non-responders, or report bounds under stated assumptions.

**Imputation methods.** *Mean or median imputation* preserves the mean under MCAR but shrinks the variance and weakens correlations, so standard errors are too small; it is acceptable for a predictive model when combined with a missingness indicator, not for inference. *Regression imputation* predicts the missing value from other variables; it preserves relationships with the predictors but understates variability unless noise is added (stochastic regression imputation). *Multiple imputation* draws $M$ completed datasets from a model of the missing values given the observed ones (for example by chained equations, MICE, which cycles through variables imputing each from the others), analyses each, and combines estimates with Rubin's rules: the point estimate is the average $\bar\theta$ of the $M$ estimates, and the total variance is $\bar W+(1+1/M)B$, the average within-imputation variance plus the between-imputation variance inflated for finite $M$, which propagates the uncertainty about the missing values into the standard errors. *Likelihood methods* (EM, full-information maximum likelihood) integrate over the missing values directly and are valid under MAR when the model is correct.

**For machine-learning pipelines,** fit imputers on the training split only, keep missingness indicators when missingness may carry signal, prefer models that handle missing values natively (gradient-boosted trees learn a default branch direction), and monitor missingness rates in production, because a change in how often a field is missing is a common cause of silent model degradation (Chapter 77).

## Statistical inference beyond a formula sheet

The preceding methods become much easier to reconstruct when their common structure is visible. A statistic compresses data; a likelihood describes what that compression preserves; a test compares distributions of a statistic; and a decision attaches a cost to the possible errors. The following derivations supply the steps that are often hidden behind an interview answer such as "use a t-test".

### Sufficiency, Rao–Blackwellization, and completeness

Let $X_1,\dots,X_n$ be independent Bernoulli variables with unknown probability $p$. Estimating $p$ by $X_1$ is unbiased, but discards almost all the observations. Condition this estimator on the total $S=\sum_iX_i$. Given $S=s$, every binary sequence with $s$ successes has the same probability $p^s(1-p)^{n-s}$, so symmetry gives

$$
\mathbb{E}[X_1\mid S=s]=\frac{s}{n}.
$$

This conditional expectation is a statistic whose definition does not require the unknown $p$: sufficiency makes the conditional distribution parameter-free. It remains unbiased by the tower property. Its variance falls from $p(1-p)$ to $p(1-p)/n$. More generally, for an unbiased finite-variance estimator $U$ and sufficient statistic $T$,

$$
U^\ast=\mathbb{E}[U\mid T],\qquad
\mathrm{Var}(U)=\mathrm{Var}(U^\ast)
+\mathbb{E}[\mathrm{Var}(U\mid T)].
$$

The second term is nonnegative. This is the Rao–Blackwell theorem: remove variation that remains after all the parameter-relevant information has been retained. The improvement is strict unless $U$ was already a function of $T$, up to events of probability zero. A sufficient statistic need not have low dimension, and sufficiency alone does not make an arbitrary function of it optimal.

To make the last step precise, a statistic is **complete** if $\mathbb{E}_\theta[g(T)]=0$ for every $\theta$ implies $g(T)=0$ almost surely. For the binomial total, multiply $\sum_{s=0}^ng(s)\binom ns p^s(1-p)^{n-s}=0$ by $(1-p)^{-n}$. The result is a polynomial in $p/(1-p)$ that vanishes on an interval. Every coefficient must be zero, so $g(s)=0$ for each possible $s$. Hence $S$ is complete. The Lehmann–Scheffé theorem says that an unbiased function of a complete sufficient statistic is the unique uniformly minimum-variance unbiased estimator. "Unbiased" is a restriction on the competitors: a biased shrinkage estimate can still have lower mean squared error.

**A less immediate example.** Estimate $p^2$ from $n\ge2$ Bernoulli observations. The unbiased but wasteful estimator $X_1X_2$ becomes

$$
\mathbb{E}[X_1X_2\mid S]
=\frac{S}{n}\frac{S-1}{n-1}
=\frac{S(S-1)}{n(n-1)}.
$$

It is the fraction of ordered distinct pairs that are both successes. Squaring the sample mean is not unbiased: $\mathbb{E}[(S/n)^2]=p^2+p(1-p)/n$. The correction comes from removing the self-pairs, rather than from memorizing a bias formula. This is also an introduction to U-statistics: average an unbiased kernel over distinct subsets to use the available observations efficiently.

### Constructing a most powerful test

For simple hypotheses $H_0:p=p_0$ and $H_1:p=p_1>p_0$ in the Bernoulli model, the likelihood ratio is

$$
\Lambda(S)=\left(\frac{p_1}{p_0}\right)^S
\left(\frac{1-p_1}{1-p_0}\right)^{n-S}.
$$

Its logarithm is an increasing affine function of $S$. The Neyman–Pearson lemma therefore gives a most powerful level-$\alpha$ test that rejects for large $S$. Choose the cutoff from $P_{p_0}(S\ge c)\le\alpha$, with randomization at the boundary if exact size is required. Why does the likelihood-ratio rule win? If another rejection rule spends null probability on outcomes with a smaller likelihood ratio while retaining outcomes with a larger one, exchange those outcomes. Its size stays fixed and its power increases. Formally, integrating $(\phi^\ast-\phi)(p_1-kp_0)\ge0$, together with the size constraint, gives $\mathbb{E}_1\phi^\ast\ge\mathbb{E}_1\phi$.

For a Gaussian sample with known variance, the same calculation makes the likelihood ratio monotone in the sample mean. With a two-sided alternative there is no single direction that is best against every possible mean: a claim of "most powerful" must state the alternative and the class of tests. Likelihood-ratio tests for composite models maximize likelihood separately under the restricted and unrestricted models; their chi-squared calibration is asymptotic and needs the regularity conditions stated earlier. Neyman–Pearson is an exact optimality statement for a particular simple-versus-simple comparison, not a blanket justification for every asymptotic test.

### Why a t statistic has a t distribution

Suppose $X_i\sim\mathcal{N}(\mu,\sigma^2)$ independently. In vector form, the sample mean is the projection of $X$ onto the constant-vector direction, and the residuals lie in its orthogonal complement. An isotropic Gaussian has independent orthogonal projections. Consequently,

$$
Z=\frac{\sqrt n(\bar X-\mu)}{\sigma}\sim\mathcal{N}(0,1),\qquad
V=\frac{(n-1)s^2}{\sigma^2}\sim\chi^2_{n-1},\qquad Z\perp V.
$$

Dividing $Z$ by $\sqrt{V/(n-1)}$ gives Student's $t_{n-1}$. The heavier tails come from estimating the scale with a noisy denominator. For arbitrary non-Gaussian data, the sample mean and sample variance need not be independent; a t-test may be approximately valid by asymptotics, but the exact small-sample argument no longer applies. With severe skew, heavy tails, dependence, or a tiny sample, saying "the variance is unknown, so use t" is insufficient.

In linear regression with a full-rank design containing $d$ columns, the residual projection has rank $n-d$. Conditional on the design and under independent Gaussian homoscedastic errors, $\mathrm{RSS}/\sigma^2\sim\chi^2_{n-d}$, independently of the fitted coefficient vector. This gives coefficient t-tests and explains the residual degrees of freedom. A statistically valid standard error still depends on the error model; replacing Gaussianity by large-sample arguments does not fix clustering or heteroscedasticity automatically.

### ANOVA and nested-model F-tests

One-way ANOVA compares $k$ group means. The null fits one common mean and the alternative fits one mean per group. If $\mathrm{RSS}_0$ and $\mathrm{RSS}_1$ are their residual sums of squares, the improvement uses $k-1$ extra parameters. Under the null, Gaussian independent errors with common variance give independent chi-squared components, so

$$
F=\frac{(\mathrm{RSS}_0-\mathrm{RSS}_1)/(k-1)}
{\mathrm{RSS}_1/(n-k)}\sim F_{k-1,n-k}.
$$

This is the ratio of explained variation per added degree of freedom to unexplained variation per residual degree of freedom. The same formula holds for nested full-rank linear models with $q$ added parameters and unrestricted dimension $d$: replace $k-1$ by $q$ and $n-k$ by $n-d$. With one additional coefficient, $F=t^2$. An omnibus rejection says that at least one group mean differs; it does not identify which pairs differ, nor control an unadjusted collection of follow-up t-tests. Unequal variances and highly unequal group sizes motivate Welch's ANOVA or suitable robust inference, rather than applying this exact reference distribution by habit.

### Small counts and rank-based alternatives

For a two-by-two table with fixed row totals and a fixed total of successes, the null of equal success probabilities makes the number of successes in the first row hypergeometric. If row sizes are $n_1,n_2$ and there are $m$ successes overall,

$$
P(A=a\mid m)=\frac{\binom{n_1}{a}\binom{n_2}{m-a}}
{\binom{n_1+n_2}{m}}.
$$

Fisher's exact test sums the appropriate tail, or, for a common two-sided convention, the probabilities of tables no more likely than the observed one. The convention should be stated because different two-sided definitions need not agree. Unlike a Pearson chi-squared approximation, it does not require large expected cell counts. Conditioning trades away information and can make a test conservative; "exact" means its reference calculation is finite-sample valid under its model, not that it is uniformly best.

The Mann–Whitney statistic counts cross-sample wins, assigning half a win to ties, so it also estimates the probability that a random member of one group exceeds a random member of the other. It is a test of equal distributions under its usual exchangeability null; interpreting it solely as a test of equal medians needs extra shape assumptions. A sign test discards magnitudes and counts positive paired differences, giving a binomial null under independent continuous differences with median zero. Wilcoxon's signed-rank test uses magnitudes through ranks and requires symmetry for its usual location interpretation. Spearman correlation is Pearson correlation of ranks; it detects monotone association and does not establish independence when it is zero. Kendall's tau counts concordant minus discordant pairs. These methods change the question or the assumptions; they are not universal repairs for data that failed a normality check.

### Partial pooling and uncertainty in many groups

Suppose a product has many regions, each with a noisy estimated effect $\hat\theta_j\mid\theta_j\sim\mathcal{N}(\theta_j,s_j^2)$. Independent estimates are noisy in small regions, while one pooled estimate assumes away all heterogeneity. A hierarchical model $\theta_j\sim\mathcal{N}(\mu,\tau^2)$ gives

$$
\mathbb{E}[\theta_j\mid\hat\theta_j]
=w_j\hat\theta_j+(1-w_j)\mu,\qquad
w_j=\frac{\tau^2}{\tau^2+s_j^2},\qquad
v_j=\frac{\tau^2s_j^2}{\tau^2+s_j^2}.
$$

Complete the square in $(\hat\theta_j-\theta_j)^2/s_j^2+(\theta_j-\mu)^2/\tau^2$ to obtain the posterior precision $1/s_j^2+1/\tau^2$ and its precision-weighted mean. Noisy regions shrink more; precise regions retain their own evidence. The parameter $\tau$ determines how much heterogeneity is allowed. Estimating $\mu,\tau$ from the same groups is empirical Bayes; treating them as fixed afterwards can understate uncertainty, particularly with few groups. A full hierarchical analysis propagates their posterior uncertainty. If groups are not exchangeable, include relevant covariates or separate hierarchies rather than shrinking unrelated populations together.

**Worked example.** With prior mean 0 and prior standard deviation 1, an observed effect of 2 with standard error 2 shrinks to $2/5=0.4$, while the same observed effect with standard error $1/2$ shrinks to $8/5=1.6$. Selecting the largest raw effects disproportionately selects high-noise regions. Partial pooling reduces that selection instability, but it does not create information or automatically correct a bad sampling protocol.

### Missing data as a model of observation

Let $R=1$ mean that a value is observed. MAR is a statement about $P(R\mid X_{\mathrm{obs}},X_{\mathrm{mis}})$, not a claim that the observed rows look like a random sample. If a laboratory test is more likely to be measured for older patients and age is observed, missingness can be MAR even though the complete cases have a very different age distribution. Under suitable distinctness and ignorability assumptions, likelihood inference integrates out the missing variables using the observed-data likelihood. Under MNAR, the observation process itself depends on unseen values; observed data generally cannot identify that dependence without further restrictions or external information.

For prediction, compare a training-fitted median or mode imputer plus missingness indicators with model-appropriate alternatives. KNN imputation needs scaled, meaningful distances and can be expensive. Iterative imputation models each incomplete variable from the others, but misspecified conditional models can yield implausible completions. Tree implementations may learn a missing-value branch directly. An imputed constant is not a measured value: include an indicator where useful and check whether missingness patterns are stable at deployment. Fit and tune every imputer inside the training folds, including an imputer that never reads labels, because validation covariates also contain information about the validation distribution.

For inference, single imputation treats guessed values as certain and generally makes uncertainty too small. Multiple imputation generates $M$ plausible completed datasets, fits the same estimand in each, and combines within-imputation variance $\bar U$ with between-imputation variance $B$:

$$
\bar Q=\frac1M\sum_mQ_m,\quad
B=\frac1{M-1}\sum_m(Q_m-\bar Q)^2,\quad
T=\bar U+(1+1/M)B.
$$

These are Rubin's combining rules, with appropriate degrees-of-freedom adjustments for interval construction. They need proper imputations and an imputation model compatible with the analysis; repeating a deterministic fill does not supply between-imputation uncertainty. For MNAR, vary an explicit sensitivity parameter, such as an offset between missing and observed outcomes, and show when the substantive conclusion changes. No observed-data goodness-of-fit check can certify an untestable missingness assumption.

### Instrumental variables: why the complier qualification matters

For binary assignment $Z$ and treatment uptake $D$, define potential uptakes $D(0),D(1)$. Under instrument independence, exclusion, consistency, and a nonzero first stage,

$$
\frac{\mathbb{E}[Y\mid Z=1]-\mathbb{E}[Y\mid Z=0]}
{\mathbb{E}[D\mid Z=1]-\mathbb{E}[D\mid Z=0]}
=\frac{P(C)\tau_C-P(F)\tau_F}{P(C)-P(F)},
$$

where $C$ denotes compliers with $D(1)>D(0)$ and $F$ denotes defiers with $D(1)<D(0)$. Always-takers and never-takers contribute zero uptake difference. **Monotonicity**, $D(1)\ge D(0)$ for every unit, removes defiers and turns the ratio into $\tau_C$. It does not turn it into the population ATE. Without monotonicity, the ratio can be a signed contrast outside the range of either subgroup effect. A valid-looking first stage and a plausible exclusion argument do not supply the missing assumption. The earlier compact explanation should be read with these qualifications; see Angrist and Krueger, [Treatment Effects](https://economics.mit.edu/sites/default/files/publications/Treatment%20Effects.pdf).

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

$$
T(\beta_0)=\frac{(\widehat\Delta_Y-\beta_0\widehat\Delta_D)^2}
{s_Y^2+\beta_0^2s_D^2-2\beta_0s_{YD}}
$$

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

$$
P(p_B>p_A\mid D)=\int_0^1f_B(x)F_A(x)\thinspace dx\approx0.908.
$$

A probability of 0.908 does not by itself say whether to ship. The expected loss of a decision measures how much conversion is given up, on average over the posterior, if the decision is wrong: shipping B loses $\mathbb E[\max(p_A-p_B,0)]\approx0.00065$, about 0.07 percentage points, while shipping A loses about 2.1 points. A common decision rule ships a variant once its expected loss falls below a threshold of practical indifference, such as 0.1 point. Here B would be shipped. The rule answers the business question directly and degrades gracefully: when two variants are nearly identical, both losses are small and either choice is acceptable, whereas a significance test would keep the experiment running.

Two cautions belong in the answer. The posterior is conditional on the prior and the likelihood; with very little data, an informative prior from past experiments changes the decision, and it should be stated. And continuous monitoring with a Bayesian stopping rule does not control the frequentist false-positive rate; it controls a different quantity, the expected loss under the model. Teams that need a guaranteed error rate use sequential frequentist methods, such as always-valid confidence sequences or group-sequential boundaries.

### Shrinkage: why the sample means are inadmissible

For $d\ge3$ independent normal means observed with unit variance, $x_i\sim\mathcal N(\theta_i,1)$, the James-Stein estimator

$$
\hat\theta^{\mathrm{JS}}=\Big(1-\frac{d-2}{\Vert x\Vert^2}\Big)x
$$

has strictly lower total squared error than the vector of sample means $x$ for every value of $\theta$ (James and Stein, 1961). The sample mean is therefore inadmissible in three or more dimensions, even though each coordinate's mean is the best unbiased estimate of that coordinate. The gain is largest when the true means are close to the shrinkage target: with $d=10$ and $\theta=0$, the total risk falls from 10 to exactly 2, since $\mathbb E[1/\chi^2_d]=1/(d-2)$. Shrinkage toward the grand mean rather than zero uses $d-3$ in place of $d-2$. The empirical-Bayes interpretation is the partial-pooling formula of the previous section with the prior variance estimated from the data. In practice this explains why ranking many products, regions or advertisers by raw estimated effects overstates the winners, and why shrinking toward a group mean before ranking improves decisions.

### Difference-in-differences

When a policy is introduced in some units and not others, and randomization was not possible, difference-in-differences compares the change over time in treated units with the change in untreated units:

$$
\hat\tau_{\mathrm{DiD}}=(\bar Y_{T,\text{post}}-\bar Y_{T,\text{pre}})-(\bar Y_{C,\text{post}}-\bar Y_{C,\text{pre}}).
$$

If treated cities' weekly orders go from 100 to 130 and control cities' from 80 to 95, the estimate is $30-15=15$ orders per week. The identifying assumption is *parallel trends*: without treatment, the treated group's outcome would have changed by the same amount as the control group's. It is untestable for the post-period, but trends before treatment can be compared, and an event-study plot of the estimated effect at each period relative to adoption shows whether pre-period "effects" are near zero. With staggered adoption, where units adopt at different times, the conventional two-way fixed-effects regression can use already-treated units as controls for later adopters, producing estimates that are weighted averages with possibly negative weights when effects change over time (Goodman-Bacon, 2021); estimators that compare each cohort only with not-yet-treated or never-treated units avoid this.

### Regression discontinuity and synthetic control

![The cutoff jump is two, but fitting linear projections at a fixed bandwidth retains curvature bias in this constructed example.](../diagrams/publication-rd-bandwidth.pdf)

### A cutoff identifies a local limit, not a randomized population

In a sharp regression-discontinuity design, treatment is $D=\mathbf1\lbrace X\ge c\rbrace$ for a running variable $X$. Under consistency and continuity of the conditional potential-outcome means at the cutoff, the jump

$$
\tau(c)=\lim_{x\downarrow c}E[Y\mid X=x]-\lim_{x\uparrow c}E[Y\mid X=x]
$$

identifies the average treatment effect at that boundary. The right limit uses treated observations, and the left limit uses controls. Deterministic assignment has no within-$X$ propensity overlap; continuity supplies the identifying connection across nearby values. This is a different argument from inverse-propensity weighting. The result does not identify an effect for all credit applicants, all ranked documents, or units far from the threshold without further transport assumptions.

Ask whether people can precisely manipulate the running variable, whether another policy changes at the same cutoff, whether outcome measurement changes there, and whether outcomes or covariates were selected after treatment. A density discontinuity can flag sorting, and predetermined-covariate jumps can challenge comparability. Passing those diagnostics does not prove continuity of the unobserved potential outcomes. Rounded scores can leave no observations arbitrarily near the threshold; the resulting extrapolation needs to be stated.

A local linear estimator fits separate intercepts and slopes on the two sides within bandwidth $h$. With $c=0$, the right fit uses rows $[1,x]$ for $0\le x\le h$, and the left fit uses $-h\le x<0$. Their intercept difference estimates the jump. A kernel changes the weights, not the identification assumption. A narrow bandwidth reduces approximation bias but uses fewer observations and can make the intercept noisy; a wide one estimates the boundary using observations less representative of its limiting behavior.

Consider a data-generating mean

$$
m(x)=2+3x+2\mathbf1\lbrace x\ge0\rbrace+a(x)x^2,
\qquad a(x)=\begin{cases}2,&x<0,\\8,&x\ge0.\end{cases}
$$

The true jump is two. Under a continuous uniform design on each half-window, projecting $a x^2$ onto an intercept and a slope gives intercept $-a h^2/6$. Therefore the expected local linear jump is $2-(8-2)h^2/6=2-h^2$: approximately 1 at $h=1$, 1.75 at $h=.5$, and 1.9375 at $h=.25$. More data at fixed bandwidth can make an estimate very precise around the wrong boundary approximation. A conventional standard error for the fitted intercept contrast does not include this approximation bias.

The laboratory fixes the design and uses independent Gaussian noise with known standard deviation. Its conditional standard error follows directly from the linear intercept weights. The printed interval concerns the local linear projection contrast under that working model. Valid inference for the causal limit needs a justified bandwidth/bias procedure, such as robust bias correction under its regularity conditions or an explicit smoothness-bound approach. A high-order global polynomial and a small regression p-value do not supply that justification. In a fuzzy design, the outcome jump is divided by a treatment-probability jump; a weak denominator recreates the weak-instrument problem developed below.

### Build a synthetic control using only the pre-period

![The equal donor mixture fits all three pre-period values and predicts nine after treatment. The gap is causal only under the stated counterfactual assumptions.](../diagrams/publication-synthetic-control.pdf)

Suppose the treated unit's three pre-period outcomes are $(3,5,7)$. Donor A has $(2,4,6)$ and donor B has $(4,6,8)$. Nonnegative weights summing to one reproduce the treated trajectory exactly with weights $(.5,.5)$. If post-period donor outcomes are 8 and 10, the synthetic counterfactual is nine. An observed treated outcome of twelve gives a gap of three.

The arithmetic is not the causal argument. The donors must remain untreated and unaffected by spillovers, and the pre-period relationship must remain a defensible model for the treated unit's untreated post-period outcome. If donor B receives a spillover of two, its observed post-outcome becomes twelve. Reusing the correct pre-period weights now predicts ten and understates the original effect by one. If the treated unit instead experiences an unrelated post-period shock of three, exactly the same observed gap can arise with no treatment effect. Perfect pre-fit cannot rule out a new unit-specific shock.

The weight constraints matter. A treated pre-trajectory above both donors is outside their pointwise convex hull. A convex combination cannot fit it. Negative weights or an unconstrained regression may extrapolate, but that changes the statistical model and its sensitivity; a numerical optimizer returning weights does not establish donor comparability. Many weakly identified weight vectors can also fit a short pre-period, leading to different post-period predictions. Inspect fit stability, donor dependence and leave-one-donor sensitivity.

Placebo exercises refit the *whole procedure* after assigning a donor or a false treatment date to be the pseudo-treated unit. Compare post-gaps with pre-fit quality; a placebo with a much worse pre-fit is not automatically comparable. Ratios of post/pre RMS prediction error can help, but a zero pre-error makes the ratio undefined and a tiny denominator unstable. Choose comparability rules before examining the favorable post-period rank.

A rank such as $(1+\#\{\text{placebo statistics at least as extreme}\rbrace)/(J+1)$ is a randomization p-value only under an assignment/exchangeability argument that makes these relabelings valid and applies the same fitting/statistic rule to each. In an observational case study, it may be a descriptive reference distribution instead. With two donors there are only three possible unit labels, so even the best single upper-tail rank is $1/3$; many time points do not create more randomized units. A placebo date also requires a defensible time-assignment or stationarity argument. Do not describe either rank as automatically causal inference.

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

A conversion, failure or recovery is not merely a binary label waiting to be filled in. There is a time-to-event variable $T\ge0$. At extraction time, an example may have been observed only until time $C$. We see $U=\min(T,C)$ and $\delta=\mathbf{1}\{T\le C\rbrace$, together with covariates $X$. An event at day three is an observed failure at three; a person still event-free when observation ends at three is right-censored. Calling both examples “no event within seven days” invents information for the censored person.

The survival function is $S(t)=P(T>t)$, the density is $f(t)=-S'(t)$ where differentiable, and the hazard is the instantaneous conditional event rate

$$
h(t)=\lim_{\Delta\downarrow0}\frac{P(t<T\le t+\Delta\mid T>t)}{\Delta}
=\frac{f(t)}{S(t)}.
$$

Since $S'(t)/S(t)=-h(t)$, integration gives $S(t)=\exp(-H(t))$, where $H(t)=\int_0^th(u)\thinspace du$ is cumulative hazard. A hazard has units of inverse time; it is not an event probability. A constant hazard $\lambda$ gives an exponential event time and a seven-day event probability $1-e^{-7\lambda}$. Doubling the hazard does not double that probability except approximately when events are rare over the horizon.

Under independent censoring conditional on the modeled covariates, the part of the observed-data likelihood involving the event distribution is

$$
\prod_i f(U_i\mid X_i)^{\delta_i}S(U_i\mid X_i)^{1-\delta_i}.
$$

An event contributes density at its observed time; a censored observation contributes the probability of surviving until its last observation. The censoring factors can be separated under the stated independence model. If high-risk users are selectively lost to follow-up for unobserved reasons, this factorization does not justify ignoring that selection. Administrative censoring at a fixed extraction date is easier to defend, but calendar trends and covariate-dependent inclusion still matter.

### Derive the Kaplan–Meier estimator from risk sets

![Observed events reduce the estimated survival curve. Censoring changes subsequent risk sets without creating an event.](../diagrams/publication-survival.pdf)

Let distinct observed event times be $t_1<\cdots<t_J$. Immediately before $t_j$, let $n_j$ be the number still under observation and event-free, and let $d_j$ experience the event at that time. The conditional survival proportion at that step is $1-d_j/n_j$. Multiplying conditional survival probabilities yields

$$
\widehat S(t)=\prod_{j:t_j\le t}\left(1-\frac{d_j}{n_j}\right).
$$

A censored person leaves later risk sets but creates no artificial event. For four observations with times $(1,2,3,4)$ and event indicators $(1,0,1,0)$, the first event has risk set four, giving survival $3/4$. Censoring at time two leaves two at risk just before time three. The next event multiplies survival by $1-1/2$, giving $3/8$. The naive event fraction $2/4$ would imply survival $1/2$, which answers neither the same time-specific question nor the same censored-data estimation problem.

At tied times, specify the observation convention. In the code below, individuals censored at a time remain in that instant's risk set; events are counted before those censoring removals. When time is rounded into coarse bins, discrete-time modeling may describe the observations more faithfully than an imagined continuous ordering. Past the last informative event time, a flat Kaplan–Meier curve does not establish that the population has no future risk. Tail estimates become unstable as the risk set shrinks.

### Proportional hazards and discrete-time event models

The Cox model writes $h(t\mid x)=h_0(t)e^{x^\top\beta}$. At an event time with one event and a specified risk set $R_j$, conditioning on who fails removes the common baseline hazard, giving a partial-likelihood contribution

$$
\frac{e^{x_j^\top\beta}}{\sum_{i\in R_j}e^{x_i^\top\beta}}.
$$

This is a softmax over the current risk set. Its gradient is the event covariate minus the risk-set weighted mean covariate. Different events have different candidate sets. Ties require a specified approximation or exact treatment. A hazard ratio $e^{\beta_k}$ assumes proportional hazards for the corresponding covariate contrast; it is not an unconditional risk ratio and does not automatically have a causal interpretation. Baseline hazard estimation is needed to turn relative hazards into survival probabilities.

For logged daily behavior, model the discrete hazard $q_t(x)=P(T=t\mid T\ge t,X=x)$. An example observed event-free through day $u-1$ and failing on day $u$ contributes $\prod_{t<u}(1-q_t)q_u$. A censored observation contributes only the survived intervals. Under a proportional-hazards model $h(t\mid x)=h_0(t)e^{x^\top\beta}$ with fixed covariates over each interval, integrating the baseline hazard over that interval gives the complementary-log-log link $\log[-\log(1-q_t)]=\alpha_t+x^\top\beta$. Logistic discrete hazards are also useful, but are a different model. Construct person-period training rows only for intervals genuinely observed; adding rows after censoring leaks a fabricated outcome process.

For ML evaluation, the concordance index asks about ordering among comparable event times and can fail to assess probability calibration. A time-specific Brier score assesses predicted survival probabilities, but censoring requires an eligible observation rule or weighting by a modeled censoring survival function. Weight clipping stabilizes variance while changing the estimator. Report the horizon, censoring assumptions and effective support instead of giving one apparently universal “survival accuracy.”

### Competing risks: an event can prevent another event

Let $J$ identify the cause of an event. A cause-specific hazard $h_j(t)$ conditions on still being free of *all* events. With two constant hazards $\lambda_1=.1$ and $\lambda_2=.2$ per day, overall survival is $S(t)=e^{-.3t}$. The observed cumulative incidence of cause one is

$$
F_1(t)=\int_0^t S(u)\lambda_1\thinspace du
=\frac{.1}{.3}(1-e^{-.3t}),
$$

and cause two has the analogous fraction $.2/.3$. At seven days, $F_1\approx.2925$, $F_2\approx.5850$ and $S\approx.1225$; the three sum to one. Treating cause two as if it were ordinary independent censoring and reporting $1-e^{-.1t}$ gives about .5034 instead. That is not the observed probability of cause one. It is a different model quantity in a hypothetical world where cause two is removed while cause one's hazard is held fixed. A causal claim about such removal needs additional assumptions.

The nonparametric cumulative-incidence calculation uses the same risk sets as product-limit survival. At a distinct event time with $n$ at risk, $d_1,d_2$ events and previous survival $S_-$, increment cause $j$'s cumulative incidence by $S_-d_j/n$, then multiply survival by $1-(d_1+d_2)/n$. Censorings remove later risk-set members without directly incrementing a cause. This is the Aalen–Johansen calculation in this simple competing-risk setting.

For four people, suppose cause one occurs at time one, cause two at time two, one person is censored at time three, and the last has cause one at time four. At time one, $F_1$ increases by $1/4$ and survival becomes $3/4$. At time two, $F_2$ increases by $(3/4)/3=1/4$ and survival becomes $1/2$. The censoring creates no event. The last event then contributes $(1/2)/1$ to $F_1$, so the estimates end at $F_1=.75$, $F_2=.25$, $S=0$. The last increment is based on one remaining subject and is highly uncertain. Correct risk-set arithmetic does not create a precise tail estimate.

### A censoring-weighted Brier score with every contribution visible

For a single event time, a fixed survival prediction $\widehat S(\tau\mid X)$ targets the binary label $\mathbf1\lbrace T>\tau\rbrace$. Let $G(t\mid X)=P(C>t\mid X)$ be censoring survival. Under conditional independent censoring and adequate support, an inverse-censoring-weighted score is

$$
\frac1n\sum_i\left[
\frac{\mathbf1\lbrace U_i\le\tau,\delta_i=1\rbrace\widehat S_i(\tau)^2}{G(U_i-\mid X_i)}
+\frac{\mathbf1\lbrace U_i>\tau\rbrace(1-\widehat S_i(\tau))^2}{G(\tau\mid X_i)}
\right].
$$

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

Let $A\in\{0,1\rbrace$ be treatment, $Y$ outcome and $X$ pretreatment covariates. Under consistency, conditional exchangeability and positivity, the average treatment effect is $\theta=E[m_1(X)-m_0(X)]$, where $m_a(x)=E[Y\mid A=a,X=x]$ and $e(x)=P(A=1\mid X=x)$. These assumptions identify an observational causal effect; a flexible regression algorithm does not supply them.

For candidate nuisance functions $\widehat m_a$ and $\widehat e$, define the augmented inverse-propensity score

$$
\psi(W)=\widehat m_1(X)-\widehat m_0(X)
+\frac{A[Y-\widehat m_1(X)]}{\widehat e(X)}
-\frac{(1-A)[Y-\widehat m_0(X)]}{1-\widehat e(X)}.
$$

Condition on $X=x$, treating fitted nuisance functions as fixed for this calculation. The expectation of its treatment-one terms is $\widehat m_1+e(m_1-\widehat m_1)/\widehat e$. The control terms have the analogous expression. Subtract the true conditional effect and simplify:

$$
E[\psi\mid X]-[m_1-m_0]
=(\widehat e-e)
\left(\frac{\widehat m_1-m_1}{\widehat e}
+\frac{\widehat m_0-m_0}{1-\widehat e}\right).
$$

Thus the population bias vanishes if the propensity is correct or if both outcome regressions are correct, subject to nonzero denominators and integrability. This is the double-robustness statement. At the truth, the first-order derivative in either nuisance direction is zero, often called Neyman orthogonality. It does not mean arbitrary nuisance estimates give an unbiased finite-sample estimator. Large errors in both components, poor overlap, overfitting or an unidentified causal estimand still cause failure.

### Why sample splitting is more than validation hygiene

If a model learns a training observation's noise and then uses that same observation in the residual correction, a simple fixed-nuisance conditional-expectation argument no longer applies. In cross-fitting, split observations into folds, fit nuisance models on other folds, evaluate the score on each held-out fold and average those scores. Every observation contributes an evaluation score while its nuisance fit excludes it. Group and temporal restrictions must also hold: holding out a row while retaining the same user's near-duplicate future record does not create independent evaluation.

Under appropriate regularity, overlap and moment conditions, a product of nuisance estimation errors that is $o_p(n^{-1/2})$ makes the bias remainder negligible for root-$n$ inference. A common sufficient rate illustration is that each nuisance converges faster than $n^{-1/4}$ in the relevant norm. This is not a universal guarantee for every ML model or loss. Some special cases need weaker conditions; weak overlap needs stronger care. State the result being invoked rather than quoting “machine learning plus cross-fitting gives valid confidence intervals.”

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

Let $x_1,\ldots,x_n$ be independent draws from a distribution $P$ that need not belong to the model $\lbrace p_\theta\rbrace$, and let $\hat\theta$ maximise $\ell_n(\theta)=\frac1n\sum_i\log p_\theta(x_i)$. By the law of large numbers $\ell_n(\theta)\to\ell(\theta)=\mathbb E_P\log p_\theta(X)$, and $\ell(\theta)=-D_{\mathrm{KL}}(P\Vert p_\theta)+\mathrm{const}$. The maximiser of the limit is the **KL projection** $\theta^\ast$ of $P$ onto the model, which equals the true parameter when the model is correct. *Consistency (Wald's argument, sketched).* If the convergence of $\ell_n$ to $\ell$ is uniform over a compact parameter set and $\theta^\ast$ is the unique maximiser of $\ell$ (identifiability), then for every $\epsilon>0$ the gap $\ell(\theta^\ast)-\sup_{\Vert\theta-\theta^\ast\Vert\ge\epsilon}\ell(\theta)$ is positive, and once the uniform error is below half of it the maximiser of $\ell_n$ must lie within $\epsilon$ of $\theta^\ast$. $\square$ Both hypotheses matter: without identifiability (a mixture's label symmetry, an over-parameterised network) there is no single limit, and without uniformity a sequence of increasingly spiky densities can make $\ell_n$ unbounded, which is the degeneracy of Gaussian mixtures in Chapter 10.

*Asymptotic normality.* Expand the score $S_n(\theta)=\nabla\ell_n(\theta)$ around $\theta^\ast$: $0=S_n(\hat\theta)=S_n(\theta^\ast)+\nabla^2\ell_n(\tilde\theta)(\hat\theta-\theta^\ast)$ for some $\tilde\theta$ between the two. The central limit theorem gives $\sqrt nS_n(\theta^\ast)\Rightarrow\mathcal N(0,B)$ with $B=\mathrm{Cov}_P\nabla\log p_{\theta^\ast}(X)$, and the law of large numbers gives $-\nabla^2\ell_n(\tilde\theta)\to A=-\mathbb E_P\nabla^2\log p_{\theta^\ast}(X)$. Therefore

$$
\sqrt n(\hat\theta-\theta^\ast)\Rightarrow\mathcal N\big(0,A^{-1}BA^{-1}\big).
$$

When the model is correct, the information identity of Chapter 3 gives $A=B=F$ and the covariance collapses to $F^{-1}$. When it is wrong, $A\ne B$ in general and the model-based standard errors, computed from $A^{-1}$ alone, are wrong, while the **sandwich** $A^{-1}BA^{-1}$ (Huber 1967, White 1982, cited from knowledge) remains valid for the projection parameter. The same expansion covers every M-estimator, including the minimiser of any training loss: $A$ is the Hessian of the expected loss and $B$ the covariance of the per-example gradient. For least squares, $A^{-1}BA^{-1}$ becomes $(X^\top X)^{-1}X^\top\mathrm{diag}(e_i^2)X(X^\top X)^{-1}$, the heteroscedasticity-consistent (HC0) covariance; its small-sample variants HC1–HC3 inflate the residuals to reduce downward bias. Two cautions accompany it. A valid standard error for $\theta^\ast$ does not make $\theta^\ast$ the quantity of interest; under misspecification it is the best approximation in KL, not a causal or structural parameter. And clustered data need the score covariance $B$ computed over clusters, which is the cluster-robust variance behind the "resample the independent unit" rule of the bootstrap section.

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

**Boundary failure.** The proof needs $\theta_0$ in the interior, because the expansion assumes $\hat\theta$ can fall on either side of $\theta_0$. Testing whether a variance component is zero, whether a mixture weight is zero, or whether a constrained mean $\mu\ge0$ equals zero violates this. In the last case, with Gaussian data of unit variance, $\hat\mu=\max(\bar x,0)$, so $\Lambda=n\max(\bar x,0)^2$: half the time it is exactly zero and half the time it is the square of a standard normal. Its null law is the mixture $\tfrac12\chi^2_0+\tfrac12\chi^2_1$ (Self and Liang 1987, cited from knowledge), and using the $\chi^2_1$ critical value halves the test's size. The correct 5 percent critical value is the 90 percent quantile of $\chi^2_1$.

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

$$
\mathbb E\Big[\frac{\mathbf 1[i\text{ rejected}]}{\max(R,1)}\Big]=\sum_{k=1}^m\frac1kP\Big(p_i\le\frac{kq}m\Big)P\big(C_k^{(i)}\big)=\sum_{k=1}^m\frac1k\cdot\frac{kq}m\thinspace P\big(C_k^{(i)}\big)=\frac qm,
$$

because the events $C_k^{(i)}$ for $k=1,\ldots,m$ partition the sample space. Summing over the $m_0$ true nulls gives $m_0q/m$. $\square$

The equality is exact, not a bound, under independence. Benjamini and Yekutieli (2001, cited from knowledge) showed that the same procedure still controls the FDR at $q$ under positive regression dependence, which covers one-sided tests of positively correlated Gaussian statistics, and that replacing $q$ by $q/\sum_{j=1}^m1/j$ controls it under arbitrary dependence, at a cost of a factor of about $\ln m+0.58$ in the threshold. Since the FDR is $\frac{m_0}mq$, knowing or estimating the fraction of true nulls (Storey's procedure) allows a less conservative threshold. The FDR is an expectation: the realised false discovery proportion of a single study can be much larger, especially when few hypotheses are rejected.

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

The bootstrap is the **plug-in principle** applied to a sampling distribution. A statistic is a functional $T(F)$ of the distribution; its estimate is $T(\hat F_n)$; its sampling distribution under $F$ is unknown, so the bootstrap uses the sampling distribution of $T(\hat F_n^\ast)$ under $\hat F_n$, where $\hat F_n^\ast$ is the empirical distribution of a resample. The approximation is justified when $\sqrt n(T(\hat F_n)-T(F))$ has a limit that depends continuously on $F$, which holds for smooth (Hadamard-differentiable) functionals such as means, quantiles at points where the density is positive, correlations and most metrics (van der Vaart 1998, Chapter 23, cited from knowledge). For an asymptotically pivotal statistic such as a studentised mean, the bootstrap is more accurate than the normal approximation: an Edgeworth-expansion argument shows its error is $O(n^{-1})$ against $O(n^{-1/2})$ for the normal (Hall 1992, cited from knowledge), which is the theoretical reason to prefer bootstrap-$t$ and BCa intervals over percentile intervals for skewed statistics.

The justification fails when the limit is not continuous in $F$. The standard counterexample is the maximum of a sample from the uniform distribution on $(0,\theta)$: $n(\theta-\max_ix_i)/\theta$ converges to a continuous Exp(1) law, but a bootstrap resample contains the sample maximum with probability $1-(1-1/n)^n\to1-1/e\approx0.632$, so the bootstrap distribution puts an atom of mass 0.632 at zero. The same failure occurs for extremes and boundary parameters in general, for means of heavy-tailed variables with infinite variance, and for non-smooth functionals at their kinks (a median when the density vanishes there). The usual repair is the **$m$-out-of-$n$ bootstrap**, which resamples $m\ll n$ points so that the resample's maximum rarely repeats the sample's; it is consistent when $m\to\infty$ and $m/n\to0$, at the price of choosing $m$.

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

Almost every estimator used in practice is **asymptotically linear**: $\hat\theta-\theta=\frac1n\sum_i\varphi(x_i)+o_p(n^{-1/2})$ for a mean-zero function $\varphi$, its **influence function**. It is the derivative of the functional $T$ at $F$ in the direction of a point mass, $\varphi(x)=\frac{d}{d\epsilon}T((1-\epsilon)F+\epsilon\delta_x)$ at $\epsilon=0$, and it immediately gives the asymptotic variance, $\mathrm{Var}\varphi(X)/n$, estimated by the sample variance of the estimated $\varphi$. Three examples cover most interview questions. The mean has $\varphi(x)=x-\mu$. A ratio of means $T=\mathbb E[C]/\mathbb E[V]$, such as clicks per view pooled over users, has $\varphi=(C-TV)/\mathbb E[V]$, which is the delta method written per unit and shows why the variance must be computed over the randomised unit (the user) and not over views. And the maximum-likelihood estimator has $\varphi=F^{-1}\nabla\log p_\theta(x)$, or $A^{-1}\nabla\log p_{\theta^\ast}(x)$ under misspecification, so the sandwich is the variance of this influence function.

Influence functions also explain the augmented inverse-propensity estimator of the orthogonal-estimation section above. Among all regular estimators of a functional in a nonparametric model, the smallest asymptotic variance is the variance of the **efficient influence function** (the semiparametric Cramér–Rao bound). For the average treatment effect under ignorability the efficient influence function is exactly the AIPW score minus the effect, $\psi(W)-\theta$ in that section's notation (Hahn 1998, cited from knowledge). Solving the empirical version of "mean influence equals zero" therefore gives an efficient estimator, and the first-order insensitivity to nuisance errors (Neyman orthogonality) is the property that the efficient influence function has a zero derivative in the nuisance directions. Debiased (one-step) estimation generalises the construction: start from any plug-in estimate and add the sample mean of its estimated influence function to remove the first-order bias.

```python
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

For risk ratios, VanderWeele and Ding (2017, cited from knowledge) define the **E-value** of an observed ratio $RR>1$ as $RR+\sqrt{RR(RR-1)}$: the minimum strength of association, on the risk-ratio scale, that an unmeasured confounder would need with both treatment and outcome to explain away the estimate. It follows from the Ding–VanderWeele bounding factor: a confounder with associations $RR_{UD}$ and $RR_{UY}$ can change the risk ratio by at most $RR_{UD}RR_{UY}/(RR_{UD}+RR_{UY}-1)$, and setting the two equal and solving for the value that makes this factor reach the observed ratio gives the E-value. An observed risk ratio of 2 has E-value 3.41; a confounder associated with both treatment and outcome by a factor of 3.41 each could fully explain it, but weaker ones could not. Rosenbaum's sensitivity parameter $\Gamma$ plays the same role for matched designs, bounding how much the odds of treatment may differ between matched units. None of these makes an observational estimate causal; they quantify how fragile the causal reading is.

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

**Exercise 4.LS1.** A logistic regression with 300 features fitted to 1,500 examples reports a coefficient of 0.9 with a Wald standard error of 0.25, and the team concludes that the true effect is at least 0.4. What is wrong? **Solution.** With $p/n=0.2$ the fixed-$p$ asymptotics behind the Wald interval do not apply: the maximum-likelihood coefficients are inflated (by about 1.5 in this section's laboratory at the same ratio), the true sampling variance exceeds the inverse Fisher information, and likelihood-based tests are anti-conservative. Use regularisation with a resampling-based or debiased interval, or reduce the dimension before inference.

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

$$
n=\frac{(z_{1-\alpha/2}+z_{1-\beta})^2\thinspace(p_1(1-p_1)+p_2(1-p_2))}{(p_2-p_1)^2}.
$$

With $\alpha=0.05$ and power $0.8$, $(1.960+0.842)^2=7.85$; with $p_1=0.05$ and $p_2=0.055$, the variance term is $0.0475+0.0520=0.0995$; dividing by $0.005^2$ gives about $31{,}200$ users per arm. Interviewers then probe the inputs. The minimum detectable effect should come from the business, not from what is convenient: halving it quadruples $n$. Users must be the randomization unit, and if the metric is per session the variance must account for correlation within users (Q6). Duration should cover whole weekly cycles even if the sample size is reached earlier. And the test should be stopped at the planned size, not when it first looks significant (Q2).

**Q2 (stats). "A colleague checks the p-value every day and stops as soon as it is below 0.05. What is wrong, quantitatively?"** Under the null hypothesis the p-value is uniform at any fixed time, but the sequence of daily p-values is a random walk-like process that will eventually cross any fixed threshold. With continuous monitoring the probability of ever declaring significance approaches one; with a finite number of looks it is still far above $0.05$. With 10 equally spaced looks the false-positive rate is about $0.20$, and with 100 looks about $0.37$ (computed by simulation in the code below). Valid alternatives are a fixed horizon, group-sequential designs with alpha-spending boundaries (O'Brien–Fleming boundaries spend almost nothing at early looks, so the final test is close to the nominal $1.96$), and always-valid inference such as mixture sequential probability ratio tests, which give confidence sequences that hold at every time simultaneously. Chapter 63's laboratory reproduces the inflation for an A/A test checked 96 times.

**Q3 (stats). "You test 20 metrics at $\alpha=0.05$ and one is significant. Is it real?"** If all 20 null hypotheses were true and the tests independent, the probability of at least one false positive would be $1-0.95^{20}\approx0.64$, so one significant result out of 20 is what chance alone produces most of the time. Control the family-wise error rate with Bonferroni ($\alpha/20=0.0025$ per test) or Holm's step-down procedure, which is uniformly more powerful; or control the false discovery rate with Benjamini–Hochberg, which sorts the $p$-values and rejects the largest $k$ with $p_{(k)}\le k\alpha/m$. FDR control is the usual choice when many metrics are exploratory and some false discoveries are tolerable. The better answer adds design: declare one primary metric and a few guardrails in advance, treat the rest as exploratory, and replicate a surprising secondary result in a new experiment.

**Q4 (stats). "What is CUPED, and how much variance does it remove?"** CUPED (controlled experiments using pre-experiment data) replaces the outcome $Y$ by $Y-\theta(X-\bar X)$, where $X$ is a pre-experiment covariate such as the same metric in the weeks before the test. Because $X$ is measured before randomization, it is independent of the treatment, so the adjusted difference in means is still unbiased. Its variance is $\mathrm{Var}(Y)-2\theta\thinspace\mathrm{Cov}(X,Y)+\theta^2\mathrm{Var}(X)$, minimized at $\theta=\mathrm{Cov}(X,Y)/\mathrm{Var}(X)$, where it equals $\mathrm{Var}(Y)(1-\rho^2)$. A pre-period correlation of $\rho=0.7$ removes 49% of the variance, which is equivalent to almost doubling the sample size. This is regression adjustment (ANCOVA) under another name. The trap: the covariate must not be affected by the treatment, so post-randomization variables are excluded.

**Q5 (stats). "The treatment group has 50.8% of the users instead of 50%. Does it matter?"** It may indicate a sample-ratio mismatch, which usually invalidates the test. Check with a chi-square goodness-of-fit test against the designed split: with one million users, 508,000 against 492,000 gives $\chi^2=(8000^2/500000)\times2=256$, an astronomically small $p$-value, whereas with 10,000 users the same percentages give $\chi^2=2.56$ and $p\approx0.11$. Causes include bot filtering applied after assignment, crashes or slow loading in one arm that prevent logging, redirects, and assignment that depends on something the treatment changes. Because the missing users differ systematically, the comparison is no longer between randomized groups; the right response is to find the cause rather than to adjust the numbers.

**Q6 (stats). "You randomize by user but compute a click-through rate over page views and use a standard two-proportion test. What goes wrong?"** Page views from the same user are correlated, so the effective sample size is smaller than the number of page views and the naive standard error is too small, inflating false positives. The ratio metric $\sum_u\text{clicks}_u/\sum_u\text{views}_u$ is a ratio of two user-level means, and its variance follows from the delta method: with $\bar C$ and $\bar V$ the per-user means, $\mathrm{Var}(\bar C/\bar V)\approx\frac{1}{n\bar V^2}(\sigma_C^2-2R\sigma_{CV}+R^2\sigma_V^2)$, with $R=\bar C/\bar V$. Equivalent alternatives are cluster-robust standard errors, or a bootstrap that resamples users, not page views. In the laboratory's simulated A/A tests, with users whose click propensities vary, the naive page-view test declares significance 15.5% of the time instead of 5%, while the delta-method test gives 5.0%. The underlying rule is that the unit of analysis must match the unit of randomization, or the dependence must be modelled.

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

## Fundamentals and follow-up

### Paired effects and experimental units

**Fundamentals.** Two systems are evaluated on each of three tasks. The new system's scores are 5, 9 and 4, and the baseline scores on the same tasks are 4, 6 and 5. What is the average paired difference?

**Follow-up.** A test assigns one variant to each user. Some users contribute one session and others contribute dozens. Explain how to estimate a user-weighted effect and how to resample for uncertainty.

### Worked solutions

**Fundamentals.** The paired differences are 1, 3 and $-1$. Their average is 1 score point. Pairing removes the task-specific baseline from each comparison.

**Follow-up.** Summarize each user's outcome over the same observation horizon. Average those summaries in each randomized group and subtract the two group means. Each user contributes one summary regardless of how many sessions they generate. In a bootstrap, resample users with their entire histories within each group. Resampling sessions independently would break the dependence between sessions of one randomized user.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

The MIT 18.650 lecture slides ([B16](source:B16)) cover maximum likelihood, the method of moments, parametric tests, goodness of fit, Bayesian statistics, and regression at the level of this chapter. Wasserman, *All of Statistics*, is the most efficient single text for the mathematical background. For bootstrap methods see Efron and Tibshirani, *An Introduction to the Bootstrap*. Kohavi, Tang, and Xu, *Trustworthy Online Controlled Experiments* (2020), is the standard practical reference for A/B testing, including sample ratio mismatch and CUPED (Deng et al., 2013). Hernán and Robins, *Causal Inference: What If* (freely available from the authors), and Pearl, Glymour, and Jewell, *Causal Inference in Statistics: A Primer*, develop the potential-outcome and graphical frameworks. Hardt and Recht, *Patterns, Predictions, and Actions* ([B05](source:B05)), connects prediction, causality, and experiments for an ML audience. Dror et al., "The hitchhiker's guide to testing statistical significance in natural language processing" (ACL 2018), and Bouthillier et al., "Accounting for variance in machine learning benchmarks" (MLSys 2021), address model comparison.

For incomplete follow-up, see Kaplan and Meier, [Nonparametric Estimation from Incomplete Observations](https://doi.org/10.1080/01621459.1958.10501452), and its independent-censoring assumption. For orthogonal scores and cross-fitting, see Chernozhukov et al., [Double/Debiased Machine Learning for Treatment and Causal Parameters](https://arxiv.org/abs/1608.00060). The finite-support and risk-set examples above are original worked derivations.

For boundary inference see the primary [rdrobust research and software references](https://github.com/rdpackages/rdrobust). For synthetic-control identification and placebo interpretation see [Abadie (2021)](https://doi.org/10.1257/jel.20191450). The reduced-form test follows [Anderson and Rubin (1949)](https://doi.org/10.1214/aoms/1177730090).
