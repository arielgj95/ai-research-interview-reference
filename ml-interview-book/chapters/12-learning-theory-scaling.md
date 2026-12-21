# Learning theory, generalization, and scaling laws

Suppose you train two models and choose the one with lower training error. Even if both models would make the same number of mistakes on average on new data, the winner is usually the one that benefited more from the particular examples it saw. That effect grows when you choose among many models. Learning theory asks when training performance still tells us something reliable about performance on new examples.

Write $z=(x,y)$ for one example, drawn from a distribution $\mathcal D$, and $S=(z_1,\ldots,z_m)$ for $m$ independent draws from that distribution. A prediction rule $h$ incurs loss $\ell(h,z)$ on example $z$. Its population risk is $L_{\mathcal D}(h)=\mathbb E_{z\sim\mathcal D}[\ell(h,z)]$. Its empirical risk $L_S(h)=\frac1m\sum_i\ell(h,z_i)$ uses the examples in $S$. We will distinguish guarantees about this sampling model from empirical observations about particular training runs.

## Risk decompositions

### Population versus empirical risk

Take $m$ independent observations drawn from the same distribution $\mathcal D$. For a fixed predictor $h$, $L_S(h)$ is the average loss on those observations and $L_{\mathcal D}(h)$ is its expected loss on a fresh draw. Every term in the average has the same expectation, so the average is unbiased. If the individual losses lie in $[0,1]$, Hoeffding’s inequality gives $\Pr(|L_S(h)-L_{\mathcal D}(h)|>t)\le 2e^{-2mt^2}$. At a fixed confidence level, the deviation threshold therefore scales as $1/\sqrt m$. For the hypothesis $\hat h$ selected by minimizing $L_S$, the training error is optimistically biased, because $\hat h$ was chosen precisely for fitting this sample's noise. The generalization gap $L_{\mathcal{D}}(\hat h)-L_S(\hat h)$ is what theory must control. All of this assumes the test data come from the same distribution as the training data; distribution shift (Chapters 57 and 58) breaks the premise.

### Why repeated choices consume a test set

A held-out test estimates the performance of a procedure chosen without looking at it. Suppose eight candidate classifiers have true accuracy $1/2$. For this example, assume their predictions are independent fair guesses, independently across both classifiers and examples. On four test examples, any one classifier receives a perfect score with probability $(1/2)^4=1/16$. The probability at least one of the eight appears perfect is $1-(15/16)^8\approx0.40$. Choosing that candidate after seeing the four labels can make the reported test score 100 percent, even though its performance on a fresh independent example is still 50 percent.

Real models tend to make correlated errors, so this example does not predict the size of the bias for a real benchmark. The selection effect still motivates separate roles. Train on one split, use another to select models or thresholds, and reserve a fresh split for assessing the full procedure. Once a test has guided repeated changes, treat its scores as part of model selection.

### Approximation, estimation, and optimization error

Use $L$ for population risk in this paragraph. Let $h^\ast$ minimize it over all candidate prediction rules under consideration, and let $h_{\mathcal H}$ minimize it within the model class $\mathcal H$. The best model you can express may still have excess risk $L(h_{\mathcal H})-L(h^\ast)$, called approximation error. A second question is how much worse a model selected from finite data can be than the best model in that class.

Let $\tilde h\in\mathcal H$ be what training returns and let $\hat h$ minimize the training risk $L_S$ over $\mathcal H$. Define $\epsilon_{\mathrm{opt}}=L_S(\tilde h)-L_S(\hat h)\ge0$. This optimization error is measured on the objective the optimizer actually sees. It does not follow that $L(\tilde h)-L(\hat h)$ is nonnegative. Sometimes stopping early improves performance on new data.

Suppose the difference between training and population risk is at most $\Delta(S)$ for every rule in $\mathcal H$. Add and subtract empirical risks to bound the population cost of the fitted rule:

```math
\begin{aligned}
L(\tilde h)-L(h_{\mathcal H})
={}&[L(\tilde h)-L_S(\tilde h)]
 +[L_S(\tilde h)-L_S(\hat h)]\\
 &+[L_S(\hat h)-L_S(h_{\mathcal H})]
 +[L_S(h_{\mathcal H})-L(h_{\mathcal H})]\\
\le{}& 2\Delta(S)+\epsilon_{\mathrm{opt}}.
\end{aligned}
```

The third term is nonpositive because $\hat h$ minimizes training risk. The first and fourth use the uniform bound. Adding the approximation error gives a bound on total excess risk. This separates three ways to improve a result: enrich the model class to reduce approximation error, collect enough representative data to control the sampling gap, or optimize the training objective more accurately. Each change can trade off against the others, so a lower training objective alone cannot tell you which will help deployment.

### The bias-variance decomposition

For squared loss, $y=f(x)+\epsilon$, with fresh test noise independent of $S$ conditional on $x$, conditional mean $\mathbb{E}[\epsilon\mid x]=0$, and conditional variance $\mathrm{Var}(\epsilon\mid x)=\sigma^2(x)$, and a predictor $\hat f_S$ trained on a random sample $S$, the expected error at a point $x$ decomposes as

```math
\mathbb{E}_{S,\epsilon}\big[(y-\hat f_S(x))^2\big]=\underbrace{\big(f(x)-\mathbb{E}_S\hat f_S(x)\big)^2}_{\text{bias}^2}+\underbrace{\mathrm{Var}_S\big(\hat f_S(x)\big)}_{\text{variance}}+\underbrace{\sigma^2(x)}_{\text{noise}}.
```

*Derivation.* Write $y-\hat f=(f-\bar f)+(\bar f-\hat f)+\epsilon$ with $`\bar f=\mathbb{E}_S\hat f_S(x)`$. The three terms are pairwise uncorrelated: $\epsilon$ is independent of $S$ with mean zero, and $\bar f-\hat f$ has mean zero over $S$ while $f-\bar f$ is constant. The expectation of the square is the sum of the expected squares. $\square$

Bias measures systematic error from an overly restricted model; variance measures sensitivity to the particular training sample; noise is irreducible. The classical U-shaped test-error curve, with bias falling and variance rising as complexity grows, is the picture this decomposition suggests. It is incomplete for heavily overparameterized models, as the double-descent section shows. For classification with 0-1 loss, no additive decomposition of this form exists, although analogous notions are defined.

## PAC learning

### Finite classes

Here we use binary classification with zero-one loss, so a rule's loss on an example is 1 when it makes a mistake and 0 otherwise. Let $\mathcal H$ be a finite set of rules fixed before drawing the $m$ independent training examples. Choose an allowed population error $\epsilon\in(0,1)$ and a failure probability $\delta\in(0,1)$.

First assume that one rule in $\mathcal H$ has zero population error. A learner can then choose a **consistent** rule, meaning one with no training mistakes. For any fixed rule with population error greater than $\epsilon$, the probability of getting all $m$ independent labels right is at most $(1-\epsilon)^m$. The inequality $1-u\le e^{-u}$ gives a bound of $e^{-m\epsilon}$. There may be many bad rules, and we will choose the rule after seeing the sample. The probability that *any* bad rule is consistent is at most the sum of those probabilities, $|\mathcal H|e^{-m\epsilon}$. To make it at most $\delta$, take logarithms and rearrange,

```math
m\ge\frac{\log|\mathcal H|+\log(1/\delta)}{\epsilon}.
```

With this sample size, with probability at least $1-\delta$ over the training sample, every consistent rule has population error at most $\epsilon$.

**Worked example.** Suppose there are 100 candidate rules and you want every zero-training-error rule to have at most 5 percent population error, with at least 95 percent confidence over the training sample. The bound gives $[\log 100+\log 20]/0.05\approx152.02$, so use at least 153 examples. This is a sufficient size from the bound. The actual probability can be better, for example if the candidate rules make errors on almost the same inputs.

Now allow the best rule in the class to make some mistakes. For each fixed rule, Hoeffding's inequality for the average of $m$ independent zero-one losses gives $P(|L_S(h)-L_{\mathcal D}(h)|>a)\le2e^{-2ma^2}$. The factor 2 counts both tails. Sum this bound over $\mathcal H$ and solve for the value of $a$ that makes the total at most $\delta$:

```math
a=\sqrt{\frac{\log|\mathcal H|+\log(2/\delta)}{2m}}.
```

On this event every training risk differs from its population risk by at most $a$. Let $\hat h$ minimize training risk and $`h^*`$ minimize population risk within the same class. Then $`L_{\mathcal D}(\hat h)\le L_S(\hat h)+a\le L_S(h^*)+a\le L_{\mathcal D}(h^*)+2a`$. The two uses of the bound cover underestimation for the selected rule and overestimation for the population-best rule. If the set of candidate rules was also selected using the data, the union bound requires a larger fixed class that covers every possible selection, or a fresh independent assessment.

A hypothesis represented by 1,000 32-bit numbers belongs to a class of at most $2^{32000}$ distinct encodings. Substituting that upper bound for the class size gives a sufficient sample size of about 4.4 million for a uniform training-to-population gap of $0.05$ at $\delta=0.05$. If you want the *excess population risk* of the empirical minimizer to be at most $0.05$, use $a=0.025$ in this argument. Those are different guarantees.

### VC dimension

For infinite classes, what matters is how many distinct labellings the class can produce on $m$ points, the growth function $\tau_{\mathcal{H}}(m)$. The VC dimension $d$ is the largest $m$ for which some set of $m$ points is shattered, $\tau_{\mathcal{H}}(m)=2^m$. The Sauer-Shelah lemma bounds $\tau_{\mathcal{H}}(m)\le\sum_{i=0}^d\binom mi\le(em/d)^d$ for $m>d$, so the growth is polynomial rather than exponential beyond the VC dimension, and $\ln|\mathcal{H}|$ in the finite-class bound is effectively replaced by $O(d\ln m)$. The fundamental theorem of PAC learning states that, for binary classification with 0-1 loss, a class is agnostically PAC learnable if and only if its VC dimension is finite, with sample complexity $\Theta\big((d+\ln(1/\delta))/\epsilon^2\big)$.

**Example.** A threshold classifier on the real line returns 1 when $x>a$ and 0 otherwise. One point can receive either label by moving $a$ across it. Take two points $x_1< x_2$. With $a< x_1$ the labels are $(1,1)$. With $x_1\le a< x_2$ they are $(0,1)$, and with $a\ge x_2$ they are $(0,0)$. The label pair $(1,0)$ is impossible because the positive side always points right. The class therefore has VC dimension 1. If the model can also flip which side is positive, it can realize the fourth labeling on two points, but it still cannot assign alternating labels to three sorted points. An affine threshold in one dimension allows that flip.

Half-spaces in $\mathbb{R}^p$ (linear classifiers with bias) have VC dimension $p+1$. Three points in general position in the plane can be shattered by lines (all 8 labellings), but no four points can: either one lies inside the triangle of the others, and labelling it differently from the vertices is impossible, or they form a convex quadrilateral, and the "diagonal" labelling (XOR pattern) is impossible. VC dimension is not simply the parameter count: the class $\lbrace\mathrm{sign}(\sin(\omega x))\rbrace$ has one parameter and infinite VC dimension. Neural networks with $W$ weights and piecewise-linear activations have VC dimension between order $W$ and $O(WL\log W)$ for depth $L$ (Bartlett et al., 2019), far larger than typical sample sizes for modern models.

### Rademacher complexity

The empirical Rademacher complexity of a function class on a sample measures how well the class can correlate with random signs:

```math
\hat{\mathfrak{R}}_S(\mathcal{F})=\mathbb{E}_\sigma\sup_{f\in\mathcal{F}}\frac1m\sum_{i=1}^m\sigma_if(z_i),\qquad\sigma_i\in\lbrace\pm1\rbrace\text{ uniform}.
```

For losses in $[0,1]$, with probability at least $1-\delta$, for all $h$,

```math
L_{\mathcal{D}}(h)\le L_S(h)+2\mathfrak{R}_m(\ell\circ\mathcal{H})+\sqrt{\frac{\ln(1/\delta)}{2m}}.
```

Here $\mathcal{D}$ is the distribution of one example, $S=(Z_1,\ldots,Z_m)$ consists of independent draws from it, and $\ell\circ\mathcal H$ is the class of loss functions $z\mapsto\ell(h,z)$. The population complexity $\mathfrak R_m$ is the expectation of the empirical complexity over $S$. To prove the bound, first work with a class $\mathcal F$ of losses between zero and one and assume its suprema are measurable. Write $Pf=\mathbb E[f(Z)]$ and $P_Sf=m^{-1}\sum_i f(Z_i)$. The quantity we want to bound is $G(S)=\sup_{f\in\mathcal F}(Pf-P_Sf)$.

Draw an independent sample $`S'=(Z'_1,\ldots,Z'_m)`$ of the same size. This auxiliary sample is sometimes called a ghost sample. For each fixed $f$, $\mathbb E_{S'} P_{S'}f=Pf$. Moving the supremum outside the expectation can only increase the result, giving

```math
\mathbb E_S G(S)\le \mathbb E_{S,S'}\sup_f \frac1m\sum_i(f(Z'_i)-f(Z_i)).
```

Each pair $`(Z_i,Z'_i)`$ is unchanged in distribution by swapping its entries. Independent signs $\sigma_i$ therefore leave the right hand side unchanged when they multiply the pair differences. Split the signed difference into its two sums and bound the supremum of their sum by the sum of their suprema. The two samples have the same distribution and the signs have the same law as their negatives. Each supremum has expectation $\mathfrak R_m(\mathcal F)$. This proves $\mathbb E G(S)\le2\mathfrak R_m(\mathcal F)$.

To turn this mean bound into a probability bound, notice that replacing one observation changes each $P_Sf$ by at most $1/m$. It changes the supremum $G(S)$ by at most $1/m$ as well. McDiarmid's inequality bounds the probability that a function of independent observations exceeds its mean by $t$ by $\exp(-2t^2/\sum_i c_i^2)$ when changing observation $i$ changes the function by at most $c_i$. With $c_i=1/m$ the denominator is $1/m$. Setting the probability bound to $\delta$ gives the square-root term above. The supremum over all $f$ is why the result applies simultaneously to every classifier, including the one chosen after seeing the sample. [Bartlett and Mendelson, Rademacher and Gaussian Complexities](https://www.jmlr.org/papers/v3/bartlett02a.html).

**Norm-bounded linear functions.** Let $\mathcal{F}=\lbrace x\mapsto w^\top x:\Vert w\Vert_2\le B\rbrace$ with $\Vert x_i\Vert_2\le R$. By Cauchy-Schwarz, $\sup_w\frac1m\sum_i\sigma_iw^\top x_i=\frac Bm\Vert\sum_i\sigma_ix_i\Vert_2$. By Jensen's inequality and the independence of the signs, $\mathbb{E}\Vert\sum_i\sigma_ix_i\Vert_2\le\sqrt{\mathbb{E}\Vert\sum_i\sigma_ix_i\Vert_2^2}=\sqrt{\sum_i\Vert x_i\Vert^2}\le R\sqrt m$, since the cross terms $\mathbb{E}[\sigma_i\sigma_j]x_i^\top x_j$ vanish. Hence

```math
\hat{\mathfrak{R}}_S(\mathcal{F})\le\frac{BR}{\sqrt m},
```

with no dependence on the dimension. Generalization can be controlled by norms rather than parameter counts, which is one reason regularization, weight decay, and margins matter.

### Margin bounds

For labels $y\in\lbrace-1,1\rbrace$, the signed margin is $u=yf(x)$. A nonpositive margin counts as an error under this bound. For a chosen margin $\gamma>0$, use a ramp loss equal to one for $u\le0$, to $1-u/\gamma$ for $0< u< \gamma$, and to zero for $u\ge\gamma$. It is above the classification error indicator and below the indicator of margin less than $\gamma$. Its Lipschitz constant is $1/\gamma$, the maximum change in loss per unit change in the margin. The contraction inequality says applying this Lipschitz function to the margin class increases its Rademacher complexity by at most that factor. On a fixed labeled sample, multiplying the random sign $\sigma_i$ by $y_i$ preserves the independent uniform sign law, so the margin class has the same sample complexity term as the score class. Applying the bounded-loss result to the ramp gives, with probability at least $1-\delta$,

```math
P\big(yf(x)\le0\big)\le\frac1m\sum_i\mathbf 1[y_if(x_i)< \gamma]+\frac{2}{\gamma}\mathfrak{R}_m(\mathcal{F})+\sqrt{\frac{\ln(1/\delta)}{2m}}.
```

For norm-bounded linear classifiers this gives a complexity term of order $BR/(\gamma\sqrt m)$: large margins relative to the weight norm and data radius imply good generalization, independently of dimension. This formalizes the perceptron and SVM intuitions of Chapters 7 and 8 and explains why AdaBoost's test error can keep improving after zero training error (Chapter 9). Spectrally normalized margin bounds for neural networks (Bartlett, Foster, and Telgarsky, 2017) replace $B$ with products of layer spectral norms and correlate with generalization in some experiments, though they remain numerically loose.

Binary cross-entropy for a margin $u$ is $\log(1+\exp(-u))$. This function decreases with $u$, even for already positive margins. A change that increases all margins can therefore lower training cross-entropy without changing the predicted labels. The section on implicit bias below asks when optimization follows such a path and which margin it selects.

## The deep-learning generalization puzzle

Zhang et al. (2017) trained standard architectures to zero training error on CIFAR-10 with labels replaced by random ones, and even with random pixel inputs. The same networks generalize well on the true labels. Any bound depending only on the architecture's hypothesis class must therefore allow large generalization gaps, because the class can fit random labels perfectly, and so cannot explain why it generalizes on real data. The explanation must depend on the data, the algorithm, or both. Nagarajan and Kolter (2019) went further, constructing settings where even uniform convergence over the set of hypotheses the algorithm actually outputs gives vacuous bounds. Several partial explanations follow. None is settled.

### Algorithmic stability

Let $S^{(i)}$ be $S$ with example $z_i$ replaced by an independent $z'$. The training points are independent draws from the same distribution as $z'$. Exchanging $z'$ and $z_i$ thus leaves the joint distribution unchanged, so $\mathbb{E}\thinspace \ell(A(S),z')=\mathbb{E}\thinspace \ell(A(S^{(i)}),z_i)$, and averaging over $i$ gives

```math
\mathbb{E}_S\big[L_{\mathcal{D}}(A(S))-L_S(A(S))\big]=\mathbb{E}_{S,z',i}\big[\ell(A(S^{(i)}),z_i)-\ell(A(S),z_i)\big].
```

The expected generalization gap is exactly the expected change in the loss on an example when that example is replaced. If replacing one example changes the loss at any point by at most $\beta_m$ (uniform stability), the expected gap is at most $\beta_m$. Regularized empirical risk minimization with penalty $\lambda\Vert w\Vert^2$ and a convex $\rho$-Lipschitz loss has $\beta_m\le2\rho^2/(\lambda m)$ (Bousquet and Elisseeff, 2002). Hardt, Recht, and Singer (2016) showed that SGD on convex, $L$-Lipschitz, $\beta$-smooth losses with step sizes $\alpha_t\le2/\beta$ is uniformly stable with $\beta_m\le\frac{2L^2}{m}\sum_t\alpha_t$: the bound grows with the sum of step sizes and says nothing on its own about how small the training loss becomes. Two runs that reach the same training loss can still have different stability bounds. Their nonconvex result is weaker and requires decaying step sizes. Stability makes generalization a property of the algorithm, which is the right object for deep learning.

### PAC-Bayes

Fix a prior distribution $P$ over hypotheses before seeing the data. For $m>1$, losses in $[0,1]$, and any posterior $Q$ chosen after seeing $S$, with probability at least $1-\delta$, simultaneously for all $Q$,

```math
\mathbb{E}_{h\sim Q}L_{\mathcal{D}}(h)\le\mathbb{E}_{h\sim Q}L_S(h)+\sqrt{\frac{D_{\mathrm{KL}}(Q\Vert P)+\ln(m/\delta)}{2(m-1)}}
```

(McAllester, 1999). The bound concerns a randomized predictor drawn from $Q$, and its complexity term is a KL divergence, not a count of hypotheses: a posterior that is broad (robust to perturbations of the weights) and close to the prior is cheap. This formalizes the intuition that flat minima generalize, since a broad posterior around a flat minimum keeps low training loss. Dziugaite and Roy (2017) optimized such a bound for stochastic neural networks and obtained nonvacuous values on a binary MNIST task; later work obtained nonvacuous bounds for larger models using compression. This shows that the form can be informative in specific settings, not that PAC-Bayes explains generalization in general. PAC-Bayes is related to, but distinct from, Bayesian inference: it holds for any posterior $Q$, and the Gibbs posterior $Q\propto Pe^{-\lambda mL_S}$ minimizes a linearized version of it.

**Why the prior must be fixed in advance.** Consider 1,000 equally likely inputs whose labels are all zero. From 100 training draws, form a rule that predicts zero exactly at the input values it saw and one at all other values. Its training error is zero. At most 100 distinct values were seen, so its population error is at least $900/1000=0.9$. Take $Q$ to be concentrated on this memorizing rule. If you also choose $P=Q$ after seeing the sample, then $D_{\mathrm{KL}}(Q\Vert P)=0$. Plugging that zero into the bound above with $\delta=0.05$ would claim a population error at most $\sqrt{\log(100/0.05)/198}\approx0.196$. The contradiction shows where the argument fails. The usual probability statement covers one fixed prior. It does not cover a prior chosen to match whichever rule the sample produced.

### Compression

If a trained network can be compressed to a description of $k$ bits while keeping its training error, Occam-style counting gives a bound with $\ln|\mathcal{H}|$ replaced by $k\ln2$ (Arora et al., 2018). Real networks compress well through pruning, quantization, and low rank (Chapter 45), consistent with having far fewer effective degrees of freedom than parameters. The bound applies to the compressed network, which must then be related to the original.

### Implicit bias of the optimizer

When many parameter settings fit the training data, the optimizer's dynamics choose which one is returned.

On underdetermined least squares, gradient descent $w_{t+1}=w_t-\eta X^\top(Xw_t-y)$ from $w_0=0$ keeps every iterate in the row space of $X$, because every update is $X^\top$ times a vector. If it converges to an interpolating solution (it does for $`0< \eta<2/\lambda_{\max}(XX^\top)`$), that solution is the unique interpolant in the row space, the minimum-norm solution $X^+y$ (Chapter 1). No penalty was imposed; the algorithm selected it.

For logistic regression on linearly separable data, the iterates diverge in norm, but their direction converges to the $\ell_2$ maximum-margin separator, at rate $O(1/\log t)$ (Soudry et al., 2018). Exponentially tailed losses therefore give margin maximization for free. For deep linear networks and matrix factorization, gradient descent from small initialization is biased toward low-rank solutions; for homogeneous networks, gradient flow converges in direction to a KKT point of a margin-maximization problem (Lyu and Li, 2020). These biases depend on the parameterization, the initialization scale, and the optimizer: adaptive methods, large learning rates, and label noise select different solutions.

**Spectral bias.** Neural networks trained by gradient descent fit low-frequency components of the target function before high-frequency ones (Rahaman et al., 2019). In the kernel regime below, the eigenfunctions of the neural tangent kernel with large eigenvalues are smooth and are learned first. This explains why early stopping removes noise (noise is mostly high-frequency), why coordinate-based networks need Fourier feature encodings to represent fine detail (Chapter 51), and part of the observed simplicity bias: networks prefer simple, sometimes spurious, features that suffice to fit the data (Chapter 57).

### Regularization, explicit and implicit

Weight decay is an $\ell_2$ prior on weights, though for parameters followed by normalization it acts mainly as a learning-rate controller (Chapter 5). Early stopping is approximately ridge regularization with strength inversely proportional to training time (Chapter 7). Dropout trains an ensemble of thinned networks and, for linear models, is equivalent to a data-dependent $\ell_2$ penalty. Data augmentation encodes invariances, enlarging the effective training set with transformations under which the label is known to be unchanged. Label smoothing replaces one-hot targets with a mixture of the target and the uniform distribution, penalizing overconfident logits; it often improves calibration and accuracy but can hurt knowledge distillation by erasing information in non-target logits. Sharpness-aware minimization (Chapter 5) seeks flat regions explicitly.

## Interpolation, double descent, and benign overfitting

### Double descent in ridgeless least squares

Classical theory predicts a U-shaped test-error curve. Belkin et al. (2019) documented a second descent across model families: test error peaks near the interpolation threshold, where the model has just enough capacity to fit the training data exactly, and then decreases again as capacity grows further. The simplest model in which this can be computed exactly is linear regression.

**Setup.** Rows of $X\in\mathbb{R}^{n\times p}$ are i.i.d. $\mathcal{N}(0,I_p)$, $y=X\beta+\varepsilon$ with $\varepsilon\sim\mathcal{N}(0,\sigma^2I_n)$, and the estimator is $\hat\beta=X^+y$: ordinary least squares when $p< n$, the minimum-norm interpolator when $p>n$. For a fresh isotropic input $x$, the excess risk is $\mathbb{E}(x^\top(\hat\beta-\beta))^2=\mathbb{E}\Vert\hat\beta-\beta\Vert^2$.

**The inverse matrix moment used below.** Take a matrix $Z$ with $m$ rows and $d$ columns of independent standard normal entries. Let $u$ be its first column and let $P$ project onto the span of the other $d-1$ columns. A block solve of $(Z^\top Z)a=e_1$ eliminates the other components of $a$ and leaves

```math
a_1\,[u^\top u-u^\top Pu]=1.
```

The bracket is $\lVert (I-P)u\rVert^2$. Condition on the other columns. Their span has dimension $d-1$ with probability one when $m\ge d$, so the perpendicular space has $\nu=m-d+1$ dimensions. Gaussian rotation symmetry makes this squared length the sum of $\nu$ independent squared standard normals, a chi-square variable. The expected reciprocal of this variable is $1/(\nu-2)$ if $\nu>2$. To see why, its density is proportional to $x^{\nu/2-1}e^{-x/2}$. Multiplying by $1/x$ lowers the power by one. The ratio of the two normalization integrals is $\Gamma(\nu/2-1)/(2\Gamma(\nu/2))=1/(\nu-2)$. The reciprocal integral diverges at zero if $\nu\le2$. Every diagonal of the inverse has the same expectation by column symmetry. Applying this calculation to $Z=X$ gives the denominator $n-p-1$, while applying it to $Z=X^\top$ gives $p-n-1$.

**Underparameterized, $p\le n-2$.** Here $\hat\beta-\beta=(X^\top X)^{-1}X^\top\varepsilon$, so $\mathbb{E}\Vert\hat\beta-\beta\Vert^2=\sigma^2\thinspace \mathbb{E}\thinspace \mathrm{tr}\big((X^\top X)^{-1}\big)=\sigma^2\frac{p}{n-p-1}$, using the mean of the inverse Wishart distribution, $\mathbb{E}(X^\top X)^{-1}=I_p/(n-p-1)$.

**Overparameterized, $p\ge n+2$.** Here $\hat\beta=X^\top(XX^\top)^{-1}(X\beta+\varepsilon)=\Pi\beta+X^\top(XX^\top)^{-1}\varepsilon$, where $\Pi$ is the orthogonal projection onto the row space of $X$. The error is $-(I-\Pi)\beta+X^\top(XX^\top)^{-1}\varepsilon$, and the cross term has zero mean. By rotational invariance of the Gaussian design, $\Pi$ is a uniformly random rank-$`n`$ projection, so $\mathbb{E}\Vert(I-\Pi)\beta\Vert^2=\Vert\beta\Vert^2(1-n/p)$. The noise term is $\sigma^2\thinspace \mathbb{E}\thinspace \mathrm{tr}\big((XX^\top)^{-1}\big)=\sigma^2\frac{n}{p-n-1}$. Therefore

```math
\mathbb{E}\Vert\hat\beta-\beta\Vert^2=\begin{cases}\sigma^2\dfrac{p}{n-p-1},&p\le n-2,\\[2mm]\Vert\beta\Vert^2\Big(1-\dfrac np\Big)+\sigma^2\dfrac{n}{p-n-1},&p\ge n+2.\end{cases}
```

For positive noise, the expected noise contribution diverges at the interpolation threshold; the finite expressions exclude $p\in\lbrace n-1,n,n+1\rbrace$. The divergence arises because near $p=n$ the smallest singular value of $X$ approaches zero, and the minimum-norm interpolant must use huge coefficients to fit the noise. In the noiseless case, $\sigma=0$, this divergence is absent. As $n,p\to\infty$ with $p/n\to\gamma$ and $\Vert\beta\Vert^2=r^2$, the risk becomes $\sigma^2\gamma/(1-\gamma)$ for $\gamma<1$ and $r^2(1-1/\gamma)+\sigma^2/(\gamma-1)$ for $\gamma>1$, matching the isotropic case of Hastie et al. (2022).

**What the toy result does and does not say.** For $r>\sigma>0$, the overparameterized risk falls from infinity, reaches a finite minimum at $\gamma^\ast=1/(1-\sigma/r)$ with risk $2r\sigma-\sigma^2< r^2$, and then rises toward the null risk $r^2$: an interpolating estimator beats the trivial predictor. For $0< r\le\sigma$, it decreases monotonically toward $r^2$, and no interior minimum exists. In this model the number of true features grows with $p$, so different $p$ are different problems, and small $\gamma$ remains best. The result is a precise statement about variance at the interpolation threshold and about implicit minimum-norm regularization, not a general claim that bigger models are always better. Optimally tuned ridge regularization removes the peak entirely (Nakkiran et al., 2021). Double descent also appears as a function of training epochs (epoch-wise double descent) and of sample size (more data can temporarily hurt near the threshold), and it is not universal: with good regularization or easy data, test error can be monotone.

**Width and training time can trace different curves.** The calculation above varies the number of columns while fitting each model all the way to its stated optimum. In an **epoch-wise double descent** experiment, keep the architecture and data fixed and measure risk along one training run. For example, suppose validation error is 18 percent after 10 epochs, 22 percent when the model first reaches zero training error at epoch 25, and 17 percent after 70 epochs. Here the last number follows from training longer with the same width. An apparent second decline is evidence about this training trajectory. It does not establish that adding parameters would improve the result. To separate the effects, compare frozen checkpoints for time and separately trained, consistently tuned runs for width.

### Benign overfitting

Interpolating noisy labels is not always harmful. In high-dimensional linear regression, the minimum-norm interpolator can be consistent if the covariance spectrum has a few large eigenvalues carrying the signal and many small eigenvalues that absorb the noise in directions that barely affect predictions (Bartlett et al., 2020). The noise is spread thinly across many unimportant directions. When the spectrum lacks this structure, interpolation is harmful ("catastrophic"), and in between it is "tempered", with test error inflated by a constant factor. Deep networks that memorize mislabelled examples tend to fit the clean examples first and the noisy ones later, which is why early stopping and noise-robust losses help under label noise.

## Wide networks: lazy training and feature learning

### The neural tangent kernel

Linearize a network around its initialization $\theta_0$: $f(x;\theta)\approx f(x;\theta_0)+\nabla_\theta f(x;\theta_0)^\top(\theta-\theta_0)$. Gradient descent on squared loss with this linear model is kernel regression with the neural tangent kernel

```math
K(x,x')=\nabla_\theta f(x;\theta_0)^\top\nabla_\theta f(x';\theta_0).
```

Jacot, Gabriel, and Hongler (2018) showed that under the NTK parameterization, as width tends to infinity, the kernel becomes deterministic at initialization and stays constant during training, so the linearization becomes exact. Training then provably converges to zero training loss (if the kernel matrix is positive definite), and the trained network is a kernel machine (Chapter 8). The function-space dynamics are $\dot f_t=-K(f_t-y)$ on the training points, so the residual along the kernel's eigenvector with eigenvalue $\lambda_i$ decays like $e^{-\lambda_it}$, which is the mechanism of spectral bias.

### Lazy versus feature-learning regimes

In the NTK limit, the weights barely move from initialization (relative change of order $1/\sqrt{\text{width}}$), and intermediate representations do not change: the network does not learn features. Chizat, Oyallon, and Bach (2019) called this lazy training and showed it can occur at any width when the output is scaled up. Practical networks are generally not lazy: their representations change substantially during training, and that feature learning is believed to be central to their advantage over kernel methods, for example in learning low-dimensional structure and in transfer. The mean-field parameterization of two-layer networks, and $\mu\mathrm{P}$ in general (Chapter 5), scale initializations and learning rates so that features keep evolving at infinite width. Which regime a network is in depends on the parameterization, the initialization scale, and the learning rate, not on width alone. Width helps optimization in either regime: wider networks have more benign loss landscapes and are easier to train to low loss.

### What generalizes in pretrained models

Pretraining changes the question. A fine-tuned model starts from features learned on vast data, so its effective complexity on the downstream task is small: linear probing trains only a linear head on frozen features and generalizes from few examples; low-rank adapters restrict the update to a small subspace; and fine-tuning stays close to the pretrained weights, so the pretrained model acts as a prior. In-context learning complicates the picture further, since a frozen model "learns" from examples in its prompt with no parameter update; it can be read as implicit Bayesian inference or meta-learning over tasks seen during pretraining (Chapter 58). Classical sample-complexity bounds do not address either setting directly.

## No free lunch

Let the input domain be finite and assign labels by drawing uniformly from all binary functions on that domain. This chooses a fair coin independently for each input's label. Even after observing the training labels, the label of an unseen input is still independent of everything observed. Whatever label an algorithm predicts there, its expected error is one half under this experiment. This is the sense in which there is no average advantage without restricting the task family or changing its weighting. Natural tasks typically give the learner a reason to expect one input to say something about another. For any learner, there are distributions on which it fails while another learner succeeds. Generalization therefore always rests on assumptions, inductive biases matched to the data: smoothness, locality, compositionality, symmetry, sparsity, or simplicity. Architectures (convolution's translation equivariance, attention's permutation equivariance plus position, message passing's graph structure) are encodings of such assumptions.

## Scaling laws

### Empirical power laws

For large language models, test loss falls smoothly and predictably as a power law in model size $N$ (non-embedding parameters), data $D$ (tokens), and compute $C$, over many orders of magnitude, when the other factors are not bottlenecks (Kaplan et al., 2020). Hoffmann et al. (2022) fitted the joint form

```math
L(N,D)=E+\frac{A}{N^\alpha}+\frac{B}{D^\beta},
```

with an irreducible term $E$ (the entropy of the data under the model family's limit) and exponents $\alpha$ and $\beta$ of roughly 0.3 in their fit. These are empirical regularities fitted within a range of scales, architectures, and data distributions, not laws of nature; extrapolation beyond the fitted range, to other data, or to downstream metrics carries risk.

### Predict the change above a loss floor

Suppose a fitted test-loss law is $L(N)=L_\infty+aN^{-0.08}$, where $N$ is parameter count and $L_\infty$ is the fitted floor. At $8N$, the excess loss is $a(8N)^{-0.08}=8^{-0.08}aN^{-0.08}$, so it is about 0.847 times the old excess. The reduction of about 15.3 percent applies to $L-L_\infty$. If earlier loss was 2.4 and the floor was 1.6, the new predicted loss is $1.6+0.847(2.4-1.6)\approx2.277$, a decrease of only about 5.1 percent of the original total. This uses the fitted relationship at fixed conditions and assumes the eightfold jump remains in its useful range.

### Compute-optimal allocation

The training compute of a dense Transformer is approximately $C\approx6ND$ floating-point operations: 2 per parameter per token for the forward pass (a multiply and an add) and about 4 for the backward pass (gradients with respect to both activations and weights). Minimizing $L(N,D)$ subject to $6ND=C$ by a Lagrange multiplier gives

```math
N^\ast\propto C^{\beta/(\alpha+\beta)},\qquad D^\ast\propto C^{\alpha/(\alpha+\beta)}.
```

*Derivation.* Substitute $D=C/(6N)$: $L(N)=E+AN^{-\alpha}+B(6N/C)^\beta$. Setting $dL/dN=-\alpha AN^{-\alpha-1}+\beta B6^\beta C^{-\beta}N^{\beta-1}=0$ gives $N^{\alpha+\beta}=\frac{\alpha A}{\beta B6^\beta}C^\beta$, so $N^\ast\propto C^{\beta/(\alpha+\beta)}$, and $D^\ast=C/(6N^\ast)\propto C^{\alpha/(\alpha+\beta)}$. With $\alpha\approx\beta$, both exponents are near $\frac12$: parameters and tokens should grow together. The Chinchilla analysis found about 20 tokens per parameter compute-optimal, and showed that earlier large models such as Gopher (280B parameters, 300B tokens) were substantially undertrained; Chinchilla, with 70B parameters and 1.4T tokens at similar compute, performed better.

**Worked example.** With $C=10^{24}$ FLOPs and 20 tokens per parameter, $6N\cdot20N=10^{24}$, so $N=\sqrt{10^{24}/120}\approx9.1\times10^{10}$ (91B parameters) and $D\approx1.8\times10^{12}$ tokens. At a sustained 40% utilization of an accelerator delivering $10^{15}$ bf16 FLOP/s, the run takes $10^{24}/(4\times10^{14})=2.5\times10^9$ GPU-seconds, about 29,000 GPU-days, or roughly 29 days on 1,000 GPUs.

**Compute-optimal is not deployment-optimal.** The 20-tokens-per-parameter ratio minimizes training compute for a target loss. Inference cost scales with $N$, so a model served billions of times is cheaper overall if it is smaller and trained on many more tokens than the compute-optimal ratio suggests; recent open models are trained at hundreds or thousands of tokens per parameter. The ratio also depends on data quality, architecture, and tokenizer, so it is not a fundamental constant.

### Data limits and repetition

Scaling laws assume fresh data. Repeating data yields diminishing returns: Muennighoff et al. (2023) found that up to about 4 epochs of repetition is nearly as good as unique data, after which the value of additional repetition decays quickly. Data quality shifts the curves: deduplication, filtering, and better mixtures improve loss at fixed compute, so laws fitted on one corpus do not transfer to another. As high-quality text becomes scarce relative to compute, synthetic data, multimodal data, and better reuse become the levers.

### Smooth loss, sharp abilities

Downstream capabilities sometimes appear abruptly with scale ("emergent abilities"). Part of this is a measurement effect: consider a task with $k$ answer tokens where each position is correct independently with probability $p$. Exact match requires every position to be correct, so its probability is $p^k$. For $k=20$, improving $p$ from $0.90$ to $0.95$ raises exact match from about $0.12$ to $0.36$. Real errors can be correlated and positions can have different accuracies. The toy calculation illustrates how exact-match scoring can accentuate a smooth improvement (Schaeffer et al., 2023). Continuous metrics often reveal smooth improvement. Not every capability trend has been shown to be smooth, and the relation between pretraining loss and downstream performance is itself an empirical regularity with exceptions.

### The many meanings of scale

"Scaling" is overloaded, and interview questions often hinge on which meaning is intended. The scaling of model size, data, and compute is the subject above. Inference-time scaling spends more computation per query through sampling and selection (best-of-$`n`$), longer chains of thought, or search, with its own empirical trade-off curves (Chapter 36). Other uses are mechanical rules for keeping quantities in range. In attention, $q$ and $k$ are a query and key with $d_k$ coordinates. If the two vectors have independent, centered, unit-variance coordinates, each product $q_i k_i$ has variance one and the products are independent across coordinates. The raw dot product $q^\top k$ then has variance $d_k$. Dividing it by $\sqrt{d_k}$ gives a scaled logit with variance one under those assumptions. Residual-branch scaling at initialization keeps the variance of the residual stream bounded with depth (Chapter 13). Learning-rate scaling with batch size has its linear and square-root rules (Chapter 5). RoPE frequency scaling extends context length (Chapter 17). Quantization scales map tensors into low-precision ranges (Chapters 6 and 45). Each has a different justification, and conflating them is a common source of confusion.

## A framework for answering generalization questions

When asked why a model generalizes or fails to, separate the contributions: the hypothesis class and its inductive biases (architecture), explicit regularization (weight decay, augmentation, dropout), implicit regularization (optimizer, learning rate, batch size, early stopping), the data (quantity, quality, label noise, and distribution shift between training and deployment), and the evaluation (leakage, contamination, variance). State which of these a proposed explanation covers and what experiment would distinguish it from the alternatives, for example retraining with random labels, varying the learning rate at fixed loss, or measuring the effect of data deduplication.

## Proofs and models behind generalisation and scaling

The chapter states the Sauer–Shelah lemma, the stability argument, McAllester's PAC-Bayes bound and the Chinchilla allocation. An expert interview asks for the proofs that make them usable: why the growth function is polynomial, how the VC bound and its matching lower bound are derived, why SGD that runs for a bounded number of steps generalises, where the PAC-Bayes bound comes from and whether it can be made non-vacuous, why power laws arise at all, and how much to trust a fitted scaling law. This section supplies them with laboratories.

### Sauer–Shelah, the VC bound and its matching lower bound

**Lemma (Sauer–Shelah).** If $\mathcal H$ has VC dimension $d$, its growth function satisfies $\tau_{\mathcal H}(m)\le\sum_{i=0}^d\binom mi$.

*Proof (by induction on $`m`$, via shattered subsets).* A stronger statement is easier to prove: for any finite set $C$, the number of distinct labellings $\mathcal H$ induces on $C$ is at most the number of subsets of $C$ that $\mathcal H$ shatters. Since a shattered subset has at most $d$ elements, the lemma follows. For the stronger statement, remove one point $c$ from $C$ and split the labellings of $C$ into those whose restriction to $C\setminus\lbrace c\rbrace$ extends in only one way and those that extend in both ways. The first group has as many members as the labellings of $C\setminus\lbrace c\rbrace$, which by induction is at most the number of shattered subsets of $C\setminus\lbrace c\rbrace$. The second group, restricted to $C\setminus\lbrace c\rbrace$, is itself a class whose shattered sets $S$ are such that $S\cup\lbrace c\rbrace$ is shattered by $\mathcal H$; by induction its size is at most the number of such sets. The two counts are disjoint families of shattered subsets of $C$. $\square$

The bound turns into a generalisation guarantee by **symmetrisation**. Draw a ghost sample $S'$ of the same size. If some $h$ has a large gap between its true and empirical error on $S$, then with probability at least $\tfrac12$ it also has a large gap between its errors on $S'$ and $S$; and that second event depends only on the labellings $\mathcal H$ induces on the $2m$ points, of which there are at most $\tau_{\mathcal H}(2m)$. A union bound over those labellings and Hoeffding's inequality for each give $P(\sup_h|L_{\mathcal D}(h)-L_S(h)|>\epsilon)\le4\tau_{\mathcal H}(2m)e^{-m\epsilon^2/8}$, so the gap is $O\big(\sqrt{(d\log(m/d)+\log(1/\delta))/m}\big)$ (Vapnik and Chervonenkis 1971; Shalev-Shwartz and Ben-David, Chapter 28). The dependence on $d$ cannot be removed. **Lower bound.** Let $x_1,\ldots,x_d$ be shattered and put the distribution uniformly on them, with labels given by a target chosen uniformly among the $2^d$ labellings. A learner that has seen $m< d/2$ examples has not seen at least half the points, and on each unseen point its prediction is correct with probability exactly $\tfrac12$ over the random target; so some target forces expected error at least $\tfrac14$. Refining the construction gives sample complexity $\Omega((d+\log(1/\delta))/\epsilon)$ in the realisable case and $\Omega((d+\log(1/\delta))/\epsilon^2)$ in the agnostic case, matching the upper bounds up to the logarithm. This pair of bounds is the **fundamental theorem of PAC learning**: a binary class is learnable if and only if its VC dimension is finite, and $d$ determines the sample complexity.

For half-planes in $\mathbb R^2$ ($d=3$), the exact growth function on $m$ points in general position is known: Cover's function-counting theorem (1965) gives $C(m,p)=2\sum_{i=0}^{p-1}\binom{m-1}i$ linearly separable dichotomies in $p$ dimensions without bias, which with $p=3$ (two coordinates plus the bias) is $m^2-m+2$.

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

Enumerating the dichotomies of $m$ random points by half-planes finds 14, 58, 242 and 994 for $m=4$, 8, 16 and 32, exactly Cover's $m^2-m+2$, against the Sauer–Shelah bound of 15, 93, 697 and 5,489 and the $2^m$ labellings that would be possible without the VC restriction (over $4\times10^9$ at $m=32$).

### Stability of stochastic gradient descent

The stability section shows that the expected generalisation gap is at most the uniform stability $\beta_m$. Hardt, Recht and Singer (ICML 2016, [arXiv:1509.01240](https://arxiv.org/abs/1509.01240)) bound $\beta_m$ for SGD itself, not for an exact minimiser. **Theorem (convex case).** Let each loss $\ell(\cdot,z)$ be convex, $L$-smooth and $\rho$-Lipschitz, and run SGD for $T$ steps with step sizes $\eta_t\le2/L$, sampling one example per step. Then SGD is uniformly stable with $\beta_m\le\frac{2\rho^2}m\sum_{t=1}^T\eta_t$.

*Proof sketch.* Run SGD on two data sets $S$ and $S'$ that differ in example $i$, with the same sequence of sampled indices, and track $\delta_t=\Vert w_t-w_t'\Vert$. At a step that samples an example the two sets share, both runs apply the same map $w\mapsto w-\eta\nabla\ell(w,z)$, which for a convex $L$-smooth loss with $\eta\le2/L$ is non-expansive (a consequence of the co-coercivity of the gradient), so $\delta_{t+1}\le\delta_t$. At a step that samples example $i$, which happens with probability $1/m$, the runs apply different maps, and $\delta_{t+1}\le\delta_t+2\eta_t\rho$ because each gradient has norm at most $\rho$. Taking expectations, $\mathbb E\delta_T\le\frac{2\rho}m\sum_t\eta_t$, and the loss is $\rho$-Lipschitz, which multiplies by $\rho$. $\square$ The bound depends on the total step length, not on the number of parameters: training for fewer steps, or with smaller steps, generalises in this sense regardless of model size, which is the formal content of "train faster, generalise better". For strongly convex losses the expansion factor at shared steps is strictly below one and the bound stays bounded as $T\to\infty$; for nonconvex losses the authors obtain weaker bounds that grow with $T$, and such bounds become vacuous for the long training runs of deep learning, which is why stability explains early stopping better than it explains overparameterised generalisation.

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

For logistic regression on 500 unit-norm examples ($\rho=1$, $L=\tfrac14$), replacing one example and rerunning five epochs of SGD with the same sample path moves the final parameters by 0.0963, 0.3427 and 0.4464 on average for step sizes 0.1, 0.5 and 1.0, under the bounds $2\rho\eta T/m$ of 1.0, 5.0 and 10.0. The bound is valid and loose by an order of magnitude, because it charges every visit to the replaced example a full gradient norm in the worst direction.

### PAC-Bayes from the Donsker–Varadhan inequality

*Proof of a PAC-Bayes bound.* Fix a prior $P$ before seeing $S$ and let $\Delta(h)=L_{\mathcal D}(h)-L_S(h)$. The Donsker–Varadhan representation of Chapter 3 gives, for every posterior $Q$ and $\lambda>0$, $\lambda\mathbb E_Q\Delta\le D_{\mathrm{KL}}(Q\Vert P)+\log\mathbb E_Pe^{\lambda\Delta}$. The last term does not depend on $Q$. For each fixed $h$, Hoeffding's lemma gives $\mathbb E_Se^{\lambda\Delta(h)}\le e^{\lambda^2/(8m)}$ for losses in $[0,1]$, so $\mathbb E_S\mathbb E_Pe^{\lambda\Delta}\le e^{\lambda^2/(8m)}$ (exchanging the order of expectations is allowed because $P$ does not depend on $S$), and by Markov's inequality $\mathbb E_Pe^{\lambda\Delta}\le e^{\lambda^2/(8m)}/\delta$ with probability at least $1-\delta$. Hence, simultaneously for all $Q$,

```math
\mathbb E_QL_{\mathcal D}\le\mathbb E_QL_S+\frac{D_{\mathrm{KL}}(Q\Vert P)+\log(1/\delta)}\lambda+\frac\lambda{8m}.
```

Optimising $\lambda$ for a fixed KL gives a square-root bound of McAllester's form; the uniformity over $Q$ is free because the only step with probability is about the prior. Choosing $\lambda$ from a finite grid with a union bound, or using the sharper $\mathrm{kl}$-inverse form of Seeger and Maurer, tightens it. $\square$

Two things make the bound informative in practice. The posterior must be **stochastic**: the bound controls the error of a classifier drawn from $Q$, not of the deterministic mean, so $Q$ is typically a Gaussian around the trained weights, and its width trades training error (wider posteriors make mistakes) against KL (narrower ones are far from a broad prior). And the prior may depend on anything except the training sample, including a separate portion of data, which is how non-vacuous bounds for large networks are obtained (Dziugaite and Roy 2017; Pérez-Ortiz et al. 2021; Lotfi et al. 2022).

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

For a 20-dimensional logistic regression trained on 2,000 noisy examples, Gaussian posteriors with standard deviations 0.05, 0.1, 0.2 and 0.4 around the fitted weights have KL divergences 57.15, 43.36, 29.80 and 17.13 from an $\mathcal N(0,I)$ prior, stochastic training errors 0.1292 to 0.1858, test errors 0.1377 to 0.1904, and PAC-Bayes bounds (including a union bound over the four widths) of 0.2607, 0.2506, 0.2479 and 0.2712. The best bound, 0.2479, is non-vacuous and about 0.09 above the corresponding test error of 0.1531; the deterministic fit's test error is 0.1366.

### Why scaling laws are power laws: a solvable model

Power-law learning curves follow from power-law structure in the data. Consider a linear model on features with variances $\lambda_i=i^{-a}$ and a target whose components satisfy $\lambda_iw_i^{\ast2}=i^{-(1+b)}$, so that the target's energy is spread over the spectrum with a power-law tail. A model that can use only the first $N$ features (model size $N$) and is trained on unlimited data has excess loss equal to the energy it cannot represent,

```math
\mathcal L(N)=\sum_{i>N}\lambda_iw_i^{\ast2}=\sum_{i>N}i^{-(1+b)}\approx\frac{N^{-b}}b.
```

With finite data, the omitted features act as noise of variance $\mathcal L(N)$ for the features that are fitted, and least squares on $N$ features from $n$ samples adds an estimation error of about $\mathcal L(N)\thinspace N/(n-N)$. If the model size grows in proportion to the data, $N=n/c$, both terms scale as $n^{-b}$, so the data-limited loss follows the same power law. The exponent is set by the tail of the target's spectrum, not by the learning algorithm. This is the mechanism in the theoretical models of neural scaling laws (Bahri et al. 2021; Maloney, Roberts and Sully 2022; Paquette et al. 2024), which distinguish a variance-limited regime (one resource is effectively infinite and the loss approaches its limit like $1/n$ or $1/N$) from a resolution-limited regime (the loss is set by how much of a power-law spectrum the model or data can resolve). Real language models are not linear, but their measured exponents of 0.07 to 0.34 are consistent with a heavy-tailed spectrum of structure in text.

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

With $b=1$, the infinite-data approximation error at $N=10$, 40, 160 and 640 is $9.49\times10^{-2}$, $2.44\times10^{-2}$, $5.98\times10^{-3}$ and $1.31\times10^{-3}$, a fitted exponent of $-1.028$; with $n=100$ to 6,400 samples and $N=n/4$, the test excess loss is $4.84\times10^{-2}$, $1.29\times10^{-2}$, $2.96\times10^{-3}$ and $5.38\times10^{-4}$, a fitted exponent of $-1.080$, both close to $-b=-1$.

### How much to trust a fitted scaling law

Hoffmann et al. (2022) estimated the compute-optimal allocation by three methods; the third fits $L(N,D)=E+AN^{-\alpha}+BD^{-\beta}$ by minimising a Huber loss on the residuals of $\log L$ over a grid of training runs. Besiroglu, Erdil, Barnett and You (2024, [arXiv:2404.10102](https://arxiv.org/abs/2404.10102)) reconstructed the data from the published figure and refitted it. They report that the original confidence intervals were implausibly narrow, of a width that would require hundreds of thousands of experiments where fewer than 500 were run, and that their refit gives an allocation compatible with the paper's other two methods. (A later correction to their data extraction changed one fitted coefficient; we have not checked whether the paper was revised.) The methodological points generalise. First, the parameters of the law are poorly identified individually: $E$, $A$ and $\alpha$ trade off against each other over a limited range of $N$, so the fitted exponents can be far from the truth while the predictions on the grid, and quantities such as the allocation exponent $\beta/(\alpha+\beta)$, are well determined. Second, confidence intervals must come from a procedure that can find other optima (bootstrap with restarts, or profile likelihood), not from the curvature at one optimum. Third, extrapolation multiplies exponent uncertainty: an error $\Delta a$ in the allocation exponent changes the recommended model size at $1000\times$ the fitted compute by a factor $1000^{\Delta a}$.

Two 2024 extensions show how the allocation depends on what is held fixed. **Inference-aware allocation** (Sardana and Frankle 2024) adds the cost of serving the model: when the number of inference tokens is large, the optimum moves to smaller models trained on far more tokens than 20 per parameter, which is what recent open models do. **Precision-aware laws** (Kumar et al. 2024, [arXiv:2411.04330](https://arxiv.org/abs/2411.04330), ICLR 2025) fit laws over training and inference precision on more than 465 pretraining runs; they find that lower training precision acts like a reduction in effective parameter count, and that post-training quantisation degrades a model more the more data it was trained on, to the point that additional pretraining data can hurt the quantised model. Both are fitted laws over a range of scales, with the extrapolation caveats above.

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

Fitting synthetic losses generated from Hoffmann et al.'s published coefficients ($\alpha=0.34$, $\beta=0.28$, $E=1.69$) with 1 percent multiplicative noise on a $6\times5$ grid, the Huber fit returns $\alpha=0.278$, $\beta=0.227$ and $E=1.423$, each about 20 percent off, yet the allocation exponent $\beta/(\alpha+\beta)$ is 0.450 against the true 0.452, and a bootstrap with restarts gives a 90 percent interval of $[0.447,0.455]$. That interval translates into a factor of only 1.06 in the recommended model size at $1000\times$ the compute; the individual exponents, by contrast, should not be quoted to two digits from such a fit.

**Exercise 12.T1.** A class of classifiers can fit 1,000 random labellings of a fixed set of 1,000 inputs perfectly. What can a VC-type bound say about its generalisation on that input distribution, and what does it leave open? **Solution.** The fits show that the class realizes at least as many distinct labelings of those points as the experiment included. This alone does not establish shattering, which would require all $2^{1000}$ assignments. It does indicate that capacity to fit noisy labels is insufficient evidence of learning a useful pattern. If a separate argument proves shattering, then the worst-case lower-bound construction can use that set to show that some distributions are hard at that sample size. It leaves open why the same class generalises on real labels, which requires data- or algorithm-dependent arguments: margins, stability of the training procedure, PAC-Bayes with a data-informed posterior, or compression.

**Exercise 12.T2.** Why does the SGD stability bound not explain generalisation of a large network trained for 100 epochs? **Solution.** The convex bound requires convexity; the nonconvex version grows with the number of steps and becomes vacuous for long training, because nonconvex gradient steps can expand distances between two runs. It explains why early stopping and small step sums help, not why long training of overparameterised networks generalises.

**Exercise 12.T3.** A team fits $L(N,D)$ on runs up to $10^{9}$ parameters and reports $\alpha=0.31\pm0.01$. What would you ask before using the fit to choose a $10^{11}$-parameter run? **Solution.** How the interval was computed (curvature at one optimum, or a bootstrap with restarts or profile likelihood), whether $E$, $A$ and $\alpha$ are separately identified on that range (they usually are not), whether the allocation exponent and the predicted loss at the target scale are stable across refits, and whether the data distribution, tokeniser, architecture and training recipe at the target scale match those of the fitted runs.

## Implementation laboratory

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

## Interview questions with model answers

**"What is VC dimension, and what is it for a linear classifier in $d$ dimensions?"** The largest number of points the class can label in every possible way; it governs sample complexity through the Sauer-Shelah lemma and the fundamental theorem of PAC learning. Half-spaces with a bias in $\mathbb{R}^d$ have VC dimension $d+1$.

**"Why do classical bounds fail to explain deep-learning generalization?"** The same architectures can fit random labels, so any bound depending only on the hypothesis class must allow a large gap. Explanations must depend on the data and algorithm: norms and margins, stability of SGD, implicit bias, compression, and PAC-Bayes with data-dependent priors.

**"Explain double descent."** Test error can peak at the interpolation threshold, where the model has just enough capacity to fit the training data, because the fitted solution there must use enormous coefficients to fit noise; beyond the threshold, the minimum-norm interpolant spreads the fit across more directions and variance falls. In ridgeless linear regression this is exact, the peak is caused by noise, and tuned regularization removes it.

**"What does the NTK say, and why is it not the whole story?"** In a particular infinite-width limit, a network trained by gradient descent behaves like kernel regression with a fixed kernel, which explains convergence and spectral bias. Real networks learn features, changing their representations substantially, which the fixed-kernel limit cannot capture.

**"How would you allocate a compute budget between model size and data?"** Use a fitted scaling law: compute-optimal training grows parameters and tokens roughly in proportion, about 20 tokens per parameter in the Chinchilla fit with $C\approx6ND$. If the model will be served heavily, train a smaller model on more tokens; check data availability and repetition limits.

**"Are emergent abilities real?"** Some apparent discontinuities are artifacts of discontinuous metrics: exact match over many tokens turns smooth per-token improvement into a sharp curve. Continuous metrics often show smooth trends; whether all abilities do is not established.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Learning-theory questions are typical of research-scientist interviews at research labs; scaling-law questions are now asked of almost every candidate working on large models, often as a back-of-the-envelope computation.

**Q1 (math). "Derive a generalization bound for a finite hypothesis class."** For a fixed hypothesis $h$ with loss in $[0,1]$, Hoeffding's inequality gives $P(R(h)-\hat R(h)>\epsilon)\le e^{-2n\epsilon^2}$, where $R$ is the true risk and $\hat R$ the empirical risk on $n$ i.i.d. examples. The learned hypothesis depends on the data, so a bound for a fixed $h$ does not apply to it directly; the union bound over all $\vert\mathcal{H}\vert$ hypotheses gives $P(\exists h:R(h)-\hat R(h)>\epsilon)\le\vert\mathcal{H}\vert e^{-2n\epsilon^2}$. Setting this to $\delta$ and solving, with probability at least $1-\delta$, every $h\in\mathcal{H}$ satisfies

```math
R(h)\le\hat R(h)+\sqrt{\frac{\ln\vert\mathcal{H}\vert+\ln(1/\delta)}{2n}} .
```

For $\vert\mathcal{H}\vert=10^6$, $\delta=0.05$, and $n=10{,}000$, the gap is at most about $0.029$. The logarithm of the class size acts as a capacity measure: a model described by $b$ bits has $\ln\vert\mathcal{H}\vert=b\ln2$, which is the idea behind compression-based and minimum-description-length bounds. For infinite classes, $\ln\vert\mathcal{H}\vert$ is replaced by the VC dimension times a logarithm, or by Rademacher complexity (Q2).

**Q2 (math). "What is the Rademacher complexity of norm-bounded linear predictors?"** For $\mathcal{F}=\lbrace x\mapsto w^\top x:\Vert w\Vert_2\le B\rbrace$ and data with $\Vert x_i\Vert_2\le R$, the empirical Rademacher complexity is $`\hat{\mathfrak{R}}=\mathbb{E}_\sigma\sup_{\Vert w\Vert\le B}\frac1n\sum_i\sigma_iw^\top x_i=\frac Bn\mathbb{E}_\sigma\Vert\sum_i\sigma_ix_i\Vert`$, by Cauchy–Schwarz with equality for the aligned $w$. Jensen's inequality and independence of the signs give $\mathbb{E}\Vert\sum_i\sigma_ix_i\Vert\le(\sum_i\Vert x_i\Vert^2)^{1/2}\le R\sqrt n$, so $\hat{\mathfrak{R}}\le BR/\sqrt n$. The bound does not depend on the dimension, only on the norms, which is why margin-based bounds for SVMs and norm-based bounds for networks can be meaningful in very high or infinite dimensions. With a $1/\gamma$-Lipschitz margin loss, the generalization gap scales like $BR/(\gamma\sqrt n)$: a larger margin relative to the weight norm means better generalization, the formal content of "maximize the margin."

**Q3 (math). "Estimate the compute needed to train a 70-billion-parameter model compute-optimally. Where does $6ND$ come from?"** For a dense Transformer with $N$ parameters, the forward pass costs about $2N$ FLOPs per token (one multiply and one add per weight) and the backward pass about $4N$ (gradients with respect to both activations and weights, Chapter 2, Q3), so training costs $C\approx6ND$ FLOPs for $D$ tokens, ignoring the attention term, which is small unless the context is long. The Chinchilla analysis (Hoffmann et al., 2022) found that loss-optimal training scales $N$ and $D$ in roughly equal proportion with compute, with about 20 tokens per parameter. For $N=70\times10^9$ this gives $D\approx1.4\times10^{12}$ tokens and $C\approx6\times7\times10^{10}\times1.4\times10^{12}\approx5.9\times10^{23}$ FLOPs. On accelerators sustaining $4\times10^{14}$ FLOP/s each (about 40% utilization of a peak near $10^{15}$), this is about $1.5\times10^9$ accelerator-seconds, roughly $17{,}000$ accelerator-days, for instance 1,000 accelerators for 17 days. The follow-up is that "compute-optimal" minimizes training compute for a target loss and ignores inference: when a model will serve many tokens, it pays to train a smaller model on far more tokens than 20 per parameter (Q5).

**Q4 (stats). "How do you fit a scaling law, and what are the common mistakes?"** A common functional form is $L(N,D)=E+A/N^\alpha+B/D^\beta$, where $E$ is the irreducible loss (the entropy of the data under the tokenizer). Mistakes to avoid: fitting a straight line on a log–log plot of $L$ without subtracting $E$, which bends the curve and biases the exponent; fitting only small models whose loss is dominated by an unconverged learning-rate schedule (each run should be trained with a schedule appropriate to its own length, since a run cut from a longer cosine schedule is not equivalent to a shorter one); using too narrow a range of scales, so that the extrapolation spans orders of magnitude beyond the data; fitting with least squares on raw loss rather than a robust loss on log-loss (the Chinchilla paper used a Huber loss on the logarithm); and reporting the fit without uncertainty. Bootstrap over runs to get confidence intervals on the exponents and on the extrapolated loss, and validate by holding out the largest runs: if the fit made on smaller runs predicts them, the extrapolation is more credible. Downstream task accuracy usually does not follow a smooth power law, because it is a thresholded function of the loss.

**Q5 (depth). "Why are recent open models trained on far more than 20 tokens per parameter?"** The Chinchilla optimum minimizes training compute for a given loss. Total cost over a model's life is training compute $6ND$ plus inference compute of about $2N$ per generated or processed token. If the model will process $T_{\text{inf}}$ tokens in deployment, the best choice minimizes $6ND+2NT_{\text{inf}}$ subject to reaching the target loss, which shifts the optimum towards smaller $N$ and larger $D$ as $T_{\text{inf}}$ grows (Sardana and Frankle, 2023). A smaller model also has lower latency and memory requirements, which matter independently of FLOPs. Loss continues to decrease when training far beyond 20 tokens per parameter, just with diminishing returns per FLOP, which is why models with a few billion parameters are trained on trillions of tokens. The limit is data: when unique high-quality text runs out, repeated data is nearly as valuable as fresh data for up to about four epochs and then decays (Muennighoff et al., 2023).

**Q6 (math). "In linear regression with $n$ examples and $d$ features, how does the test error of the minimum-norm least-squares solution behave as $d$ passes through $n$?"** For isotropic Gaussian features and noise variance $\sigma^2$, with $d< n-1$, the OLS estimator is unbiased and its excess risk is $\sigma^2d/(n-d-1)$, which diverges as $d\to n$: with as many features as examples, the solution interpolates noise using directions that are poorly determined (the smallest singular value of the design matrix approaches zero). For $d>n$ the minimum-norm interpolant has variance that decreases again as $d$ grows, because the noise is spread over more dimensions, while bias appears because the solution is confined to the $n$-dimensional row space. In the laboratory, with $n=40$ and $\sigma=0.5$, the simulated excess risk is $0.086$, $0.82$ and $9.6$ at $d=10$, $30$ and $38$, against the formula's $0.086$, $0.83$ and $9.5$; at $d=40$ the mean is in the thousands, and at $d=200$ it is back to $0.86$. The resulting curve has a peak at $d=n$, the "double descent" (Belkin et al.; Hastie et al., 2022). Optimal ridge regularization removes the peak entirely, which shows that the phenomenon is about an unregularized estimator at the interpolation threshold and not a mysterious property of large models. For neural networks, the analogous peak appears at the size at which the network can first fit the training set, and is most visible with label noise.

**Q7 (depth). "Gradient descent on logistic regression with linearly separable data: what happens to the weights?"** There is no finite minimizer, since scaling any separating $w$ by $c\to\infty$ drives the loss to zero. The weights' norm grows like $\log t$, but their direction converges to the maximum-margin (hard-margin SVM) separator (Soudry et al., 2018). The intuition is that as the norm grows, the loss is dominated by the examples with the smallest margins, since $\log(1+e^{-m})\approx e^{-m}$, and the gradient increasingly points in directions that increase the minimum margin. Convergence of the direction is slow, at rate $1/\log t$ (in the laboratory the angle to the max-margin direction falls only from $25^\circ$ to $18^\circ$ between steps 100 and 200,000), which explains why validation loss can keep improving long after training accuracy reaches 100%. This "implicit bias" of the optimizer is one reason overparameterized models trained without explicit regularization still generalize: among the many interpolating solutions, gradient methods select particular ones (minimum norm for least squares from zero initialization, maximum margin for exponential-tailed losses).

**Q8 (depth). "Do flat minima generalize better? What is the objection?"** The heuristic is that a minimum around which the loss stays low under perturbations of the parameters is described by fewer bits, and PAC-Bayes bounds formalize this: if a posterior distribution of width $s$ around the solution has low training loss, the bound involves $\mathrm{KL}(Q\Vert P)$, which is small when $s$ can be large. Sharpness measures, such as the largest Hessian eigenvalue or the loss increase in a ball of radius $\rho$, correlate with generalization in many experiments, and sharpness-aware minimization (SAM), which minimizes the worst-case loss in a small ball, often improves test accuracy. The objection (Dinh et al., 2017) is that for ReLU networks one can rescale layers, $W_1\to cW_1$, $W_2\to W_2/c$, without changing the function but changing the Hessian arbitrarily, so a sharpness measure that is not invariant to such reparametrizations cannot be a property of the function. Adaptive and normalized sharpness measures address this partly. The evidence is that flatness is a useful but imperfect correlate of generalization, not an explanation.

**Q9 (depth). "Zhang et al. showed that networks can fit random labels. What does that imply?"** A standard network trained on CIFAR-10 with labels replaced by random ones reaches zero training error, taking only somewhat longer than with true labels, and of course has chance-level test accuracy. So the hypothesis class is rich enough to shatter the training set, and any generalization bound that depends only on the class (VC dimension, uniform Rademacher complexity over the whole class) must be vacuous for this model and dataset size. Generalization on real labels must therefore depend on the data and on the algorithm: which of the many interpolating solutions SGD finds, and how the structure of real data makes simple solutions available. Explicit regularization (weight decay, dropout, augmentation) was found to help but not to be necessary for good generalization. This result motivated data-dependent and algorithm-dependent analyses: norm-based and margin-based bounds, stability of SGD, PAC-Bayes with data-dependent priors, and compression bounds.

**Q10 (breadth). "What is grokking, and what explains it?"** In grokking (Power et al., 2022), a small Transformer trained on an algorithmic task such as modular addition fits the training set quickly, with test accuracy at chance, and then, after many more steps with weight decay, test accuracy suddenly rises to near 100%. Mechanistic analyses of the modular-addition case found that the network eventually implements a Fourier-based algorithm: it embeds numbers as rotations and composes them, a compact circuit that generalizes, while the initial solution is a memorizing one with larger weight norm. Weight decay slowly favours the lower-norm generalizing solution, and the transition looks sudden because test accuracy is a thresholded function of a gradual change in the internal mechanism. Grokking depends on dataset size (with more data it disappears, because the generalizing solution is found first) and on regularization. It is an example of why training loss alone is a poor guide to when to stop for small algorithmic datasets.

**Q11 (stats). "Why is the score of the model chosen by cross-validation optimistic, and what is nested cross-validation?"** If one evaluates many hyperparameter settings by cross-validation and reports the best cross-validated score, the selection step overfits the validation folds in the same way as repeated test-set use (Chapter 11, Q11): the best of many noisy estimates is biased upward. Nested cross-validation puts the entire selection procedure inside an outer loop: for each outer fold, hyperparameters are tuned by an inner cross-validation on the outer training portion, and the selected model is evaluated on the outer test fold. The average outer score estimates the performance of the whole procedure, "tune by inner CV, then train," which is what will be deployed. It is expensive, so for large models one uses a single validation set for selection and a separate test set used once, which serves the same purpose.

**Q12 (breadth). "State the no-free-lunch theorem and say why it does not make ML hopeless."** Averaged uniformly over all possible target functions on a finite domain, every learning algorithm has the same expected off-training-set error: for each function on which an algorithm does well, there is one on which it does correspondingly badly. So no algorithm is universally better than another, including random guessing. The theorem does not make learning hopeless because real problems are not drawn uniformly from all functions: they have structure, such as smoothness, compositionality, symmetry, and low intrinsic dimension, and algorithms succeed by having inductive biases that match that structure. Convolution encodes translation equivariance, attention encodes content-based interaction, and trees encode axis-aligned thresholds (Q9 of Chapter 9). The practical reading is that a method's advantages must be demonstrated on the distribution of problems of interest, not claimed in general.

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

*Solution.* Label smoothing pushes the teacher's non-target logits toward equal values, erasing the similarity structure among wrong classes ("dark knowledge") that a student learns from soft targets (Müller, Kornblith, and Hinton, 2019).

## Fundamentals and follow-up

### Validation and model selection

**Fundamentals.** A learner fits training data perfectly and gets 70% on validation. Which quantity estimates performance on a fresh draw from the validation distribution?

**Follow-up.** You tune 200 models on one validation split and report the highest accuracy. Explain why this can overstate performance, then design a better measurement.

### Worked solutions

**Fundamentals.** The validation score is the estimate, assuming the validation set is independent of fitting and representative of the target distribution. The training score measures fit to data the learner already saw.

**Follow-up.** Each validation score combines model quality and sampling noise. Selection favors models with positive noise on this split. Fix the tuning procedure on training and validation data, lock the selected model, then evaluate once on an independent test set. In a nested cross-validation design, selection stays inside each outer training fold and the outer held-out fold measures the selected procedure.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

The CS229 learning-theory notes ([S04](source:S04)) and MIT 6.867 lectures 2, 13, and 14 on generalization and margins ([M02](source:M02), [M13](source:M13), [M14](source:M14)) give the classical results. Shalev-Shwartz and Ben-David, *Understanding Machine Learning: From Theory to Algorithms* (freely available from the authors), is the standard modern text; Mohri, Rostamizadeh, and Talwalkar, *Foundations of Machine Learning*, covers Rademacher complexity and margins. The MIT 18.S997 high-dimensional statistics notes ([B21](source:B21)) and 18.S096 lectures ([B22](source:B22)) treat concentration and random matrices. The MIT 6.7960 lectures on approximation theory and generalization ([B03](source:B03)) and *Understanding Deep Learning*, chapter 20 ([B01](source:B01)), discuss the deep-learning puzzle. Primary sources: Zhang et al. (2017); Belkin et al. (2019); Hastie et al. (2022); Bartlett et al. (2020); Jacot et al. (2018); Chizat et al. (2019); Hardt et al. (2016); Dziugaite and Roy (2017); Kaplan et al. (2020); Hoffmann et al. (2022); Muennighoff et al. (2023); Schaeffer et al. (2023).
