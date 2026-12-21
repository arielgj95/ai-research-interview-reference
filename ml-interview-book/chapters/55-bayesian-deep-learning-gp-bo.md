# Bayesian deep learning, Gaussian processes, and Bayesian optimization

An experiment gives you a noisy measurement at one setting, and you want to decide where to measure next. A prediction at a nearby setting can use what you already observed. At a distant setting you may have much less evidence about the answer. We will build a model in which that uncertainty can be calculated, then use it to choose another experiment.

## The Bayesian view

Given data $\mathcal{D}$, a likelihood $p(\mathcal{D}\mid\theta)$, and a prior $p(\theta)$, Bayes' rule gives the posterior $p(\theta\mid\mathcal{D})\propto p(\mathcal{D}\mid\theta)p(\theta)$. Predictions average over it:

```math
p(y\mid x,\mathcal{D})=\int p(y\mid x,\theta)\thinspace p(\theta\mid\mathcal{D})\thinspace d\theta .
```

The posterior predictive integrates out parameter uncertainty rather than plugging in one estimate. Where the data constrain $\theta$ well, the posterior is concentrated and this differs little from the maximum a posteriori (MAP) prediction. Where the observations constrain the prediction less, plausible parameters can disagree. The size of that disagreement depends on the model and its prior assumptions. The marginal likelihood (evidence) $p(\mathcal{D})=\int p(\mathcal{D}\mid\theta)p(\theta)\thinspace d\theta$ scores models and hyperparameters, with an automatic Occam's razor: a model flexible enough to fit many datasets spreads its probability over them and assigns less to the observed one (MacKay, 1992).

**Aleatoric and epistemic uncertainty.** Aleatoric uncertainty is irreducible noise in the data-generating process: label noise, sensor noise, or genuinely ambiguous inputs. More data of the same kind does not reduce it. Epistemic uncertainty describes what the model leaves uncertain about its predictions. Additional observations can reduce it when they constrain the part of the model that matters for that prediction. For classification with a posterior over parameters, the total predictive entropy decomposes as

```math
\underbrace{\mathcal{H}\big[\mathbb{E}_\theta p(y\mid x,\theta)\big]}_{\text{total}}=\underbrace{\mathbb{E}_\theta\mathcal{H}\big[p(y\mid x,\theta)\big]}_{\text{aleatoric (expected)}}+\underbrace{\mathcal{I}(y;\theta\mid x,\mathcal{D})}_{\text{epistemic}},
```

where the mutual information between the label and the parameters is large when individually confident models disagree (Chapter 3). Active learning with BALD queries points that maximize it. For regression with a Gaussian likelihood whose variance is predicted, $`\mathrm{Var}(y)=\mathbb{E}_\theta[\sigma_\theta^2(x)]+\mathrm{Var}_\theta[\mu_\theta(x)]`$, the law of total variance, where the first term is aleatoric and the second epistemic.

**Bayesian linear regression** is the exactly solvable case (Chapter 7). With prior $w\sim\mathcal{N}(0,\alpha^{-1}I)$ and noise precision $\beta$, the posterior is $\mathcal{N}(m_N,S_N)$ with $S_N=(\alpha I+\beta\Phi^\top\Phi)^{-1}$ and $m_N=\beta S_N\Phi^\top y$. The predictive variance at $x$ is $\beta^{-1}+\phi(x)^\top S_N\phi(x)$, aleatoric plus epistemic. The epistemic term grows as $\phi(x)$ moves into directions the data did not cover. For a fixed feature map, it can only grow in the directions that $\phi$ represents.

## Specify a model before choosing how to infer it

In probabilistic programming, distinguish the random quantities you infer from the observations you hold fixed. For a factory inspecting units from one batch, let $p$ be its unknown defect probability. Put a $\mathrm{Beta}(2,2)$ prior on $p$. Given $p$, let $Y_i$ be independent Bernoulli observations, with $Y_i=1$ for a defect. The joint density, up to a constant independent of $p$, is

```math
p^{2-1}(1-p)^{2-1}\prod_i p^{y_i}(1-p)^{1-y_i}.
```

A generative program samples $p$, then samples the inspection outcomes conditional on it. For inference, the inspection outcomes are supplied as observations. The program adds their log likelihood to the log prior and applies an inference algorithm to the remaining random choice. Posterior predictive simulation then draws a new outcome with the inferred uncertainty in $p$.

**Worked example.** Three of ten inspected units were defective. Multiply the prior by $p^3(1-p)^7$ to get the kernel of $\mathrm{Beta}(5,9)$. The probability that the next unit is defective is the posterior mean $5/14$. Sampling $p$ from its prior on every prediction would give $1/2$ and ignore the inspections. Using $3/10$ would plug in the empirical rate. For several future units, it would also miss their shared uncertainty about $p$. With two future outcomes $Y_1,Y_2$, their posterior predictive covariance is $\mathrm{Var}(p\mid\mathcal D)$, because they are independent only conditional on $p$.

Use exact conjugate examples like this as test cases for a probabilistic program. In more complex models, a differentiable log density can support HMC over continuous variables. Discrete latent states may instead be summed out or handled with another sampler. An inference engine generally reports an approximation or an estimate with its own error. Check whether a failure comes from the model, how observations are attached, or the algorithm used to fit it.

## Gaussian processes

### Priors over functions

A **Gaussian process** is a distribution over functions such that the values at any finite set of inputs are jointly Gaussian: $f\sim\mathcal{GP}(m,k)$ means $\big(f(x_1),\dots,f(x_n)\big)\sim\mathcal{N}(\mathbf{m},K)$ with $`\mathbf{m}_i=m(x_i)`$ and $K_{ij}=k(x_i,x_j)$. The covariance function $k$ must be positive semidefinite (a valid kernel, Chapter 8), and it encodes assumptions about smoothness, length scale, periodicity, and amplitude. The squared-exponential (RBF) kernel $k(x,x')=s^2\exp(-\Vert x-x'\Vert^2/(2\ell^2))$ gives infinitely differentiable functions that vary on length scale $\ell$. A Matérn process with smoothness parameter $\nu$ has mean-square derivatives of integer order strictly less than $\nu$ (Matérn-5/2 is a common default for physical processes). Periodic kernels, linear kernels, and sums and products of kernels compose structure. Bayesian linear regression with features $\phi$ is the GP with $k(x,x')=\alpha^{-1}\phi(x)^\top\phi(x')$, and an infinitely wide neural network at initialization is a GP with the NNGP kernel (Neal, 1996; Chapter 12).

### Exact regression

Let $X=(x_1,\ldots,x_n)$ be the training inputs. Observe $y_i=f(x_i)+\epsilon_i$, where the $\epsilon_i$ are independent mean-zero Gaussian noises of variance $\sigma_n^2>0$, independent of the function $f$. Assume a zero-mean Gaussian process prior for $f$. Write $K$ for the matrix $K_{ij}=k(x_i,x_j)$, $`k_*`$ for the column with entries $`k(x_i,x_*)`$, and $`k_{**}=k(x_*,x_*)`$ for the prior variance at the new input $`x_*`$. Noise changes the covariance of the observed vector $y$ to $K_y=K+\sigma_n^2 I$. It does not change $`\mathop{\mathrm{Cov}}\nolimits (y,f(x_*))=k_*`$ because it is independent of the function.

To find the conditional distribution, let $`f_*=f(x_*)`$ and subtract the linear prediction $`k_*^\top K_y^{-1}y`$. The residual is $`e=f_*-k_*^\top K_y^{-1}y`$. Its covariance with $y$ is

```math
\mathop{\mathrm{Cov}}\nolimits (y,e)=k_*-K_yK_y^{-1}k_*=0.
```

The residual and observations are jointly Gaussian, since both come from a linear transformation of jointly Gaussian variables. Zero covariance then implies independence. Given $y$, the test value is the fixed shift $`k_*^\top K_y^{-1}y`$ plus the unchanged residual. Its conditional variance follows by expanding the variance of that residual:

```math
\mathop{\mathrm{Var}}\nolimits (e)=k_{**}-2k_*^\top K_y^{-1}k_*+
 k_*^\top K_y^{-1}K_yK_y^{-1}k_*
 =k_{**}-k_*^\top K_y^{-1}k_*.
```

Thus the conditional mean of the latent function is $`k_*^\top K_y^{-1}y`$ and its conditional variance is $`k_{**}-k_*^\top K_y^{-1}k_*`$. If the goal is to predict a new noisy measurement, add the new noise variance to this conditional variance. With fixed kernel and noise parameters, the observed numerical values affect the mean but not the variance. A covariance that decays to zero with distance, such as the squared-exponential kernel, makes $`k_*`$ small far from all training points and takes the test variance back toward the prior. A periodic or linear kernel can couple distant inputs, so distance alone is insufficient to draw that conclusion.

**Worked example.** Suppose there is one observation $y=3$ with prior latent variance 1 and observation noise variance $1/2$. At the same input, $`k_*=k_{**}=1`$ and $K_y=3/2$. The mean is $3/(3/2)=2$, and the latent variance is $1-1/(3/2)=1/3$. A new noisy reading at that input has variance $1/3+1/2=5/6$. The model still expects more spread in new observations than in the underlying function.

To compute these quantities, factor $K_y=LL^\top$ by Cholesky once, and solve the two triangular systems for $\alpha=K_y^{-1}y$. Each test mean is $`k_*^\top\alpha`$. For the variance, solve $`Lv=k_*`$ and subtract $v^\top v$ from $`k_{**}`$, since $`k_*^\top K_y^{-1}k_*=\Vert L^{-1}k_*\Vert^2`$. The dense factorization takes $O(n^3)$ arithmetic. Given the kernel evaluations and that factorization, each test mean takes $O(n)$ arithmetic and each test variance takes $O(n^2)$ for its triangular solve. If numerical problems lead you to add a small diagonal term, report it because it changes the model's covariance.

**Practice.** Two training rows have the same input $x$ and the prior has $k(x,x)=1$. What fails if the model treats both rows as noiseless? What changes if their measurement noise has variance $0.1$?

**Solution.** The latent covariance is $`\begin{bmatrix}1&1\cr 1&1\end{bmatrix}`$. The difference of the two latent values is identically zero, so the vector $(1,-1)^\top$ has eigenvalue zero and a positive-definite Cholesky factorization is unavailable. Two identical noiseless readings contain one constraint. Two conflicting noiseless readings are impossible under the model. Adding observation noise gives covariance eigenvalues $2.1$ and $0.1$ and treats the rows as separate noisy readings. A numerical jitter term also changes the factored matrix. If it is introduced solely for stabilization, record its magnitude and check that conclusions are insensitive to the chosen value before interpreting the result as the intended noise model.

### Combine repeated measurements and different noise levels

For known independent measurement variances $r_i$, use $C=K+\mathop{\mathrm{diag}}\nolimits (r_1,\ldots,r_n)$. A repeat can be useful because it supplies another likelihood factor, even though its latent value is shared with the first reading. At a single input, let the prior for the common value be $f\sim\mathcal N(0,v_0)$ and let each reading be $y_i=f+\epsilon_i$, with $\epsilon_i\sim\mathcal N(0,r_i)$. The negative log posterior, up to a constant, is

```math
\tfrac12 v_0^{-1}f^2+\tfrac12\sum_i r_i^{-1}(y_i-f)^2.
```

Collect the $f^2$ and $f$ terms. The posterior precision is $v_0^{-1}+\sum_i r_i^{-1}$ and the mean is $\sum_i y_i/r_i$ divided by that same precision. The data enter through an inverse-variance weighted sum.

**Worked example.** With $v_0=1$, suppose one reading is 2 with noise variance $1/4$ and another is 4 with noise variance 1. The posterior precision is $1+4+1=6$ and the mean is $(4\cdot2+1\cdot4)/6=2$. The latent variance is $1/6$. For a fresh reading from the first instrument the variance is $1/6+1/4=5/12$; for the second it is $7/6$. If the two measurements share a calibration error, adding their precisions as if the errors were independent overstates the evidence. Use the full covariance of the observation errors when it is known. [Rasmussen and Williams, Algorithm 2.1](https://gaussianprocess.org/gpml/chapters/RW2.pdf).

### Work out what a new observation would teach

Suppose current data give a posterior covariance function $k_D$, and a proposed measurement at $x$ will have independent noise variance $r(x)$. Before seeing its value, the covariance between this reading and the latent function at target $t$ is $k_D(t,x)$. The variance of the reading is $k_D(x,x)+r(x)$. Apply the scalar Gaussian conditioning calculation again. Provided this denominator is positive, the decrease in latent variance at $t$ is

```math
\frac{k_D(t,x)^2}{k_D(x,x)+r(x)}.
```

The decrease depends on how closely the measurement is related to the target, as well as how noisy it is. If $k_D(t,x)=0.4$, $k_D(x,x)=0.5$ and $r(x)=0.3$, the decrease is $0.16/0.8=0.2$. Another measurement can have greater marginal variance at its own location and still tell us less about $t$ if the covariance is small. This is the variance change for a fixed fitted GP. The value eventually read determines the mean shift, while a decision to refit kernel hyperparameters can also change the covariance.

### Learning hyperparameters

Kernel hyperparameters $\psi$ (length scales, amplitude, and noise variance) are chosen by maximizing the log marginal likelihood,

```math
\log p(y\mid X,\psi)=-\tfrac12y^\top K_y^{-1}y-\tfrac12\log\det K_y-\tfrac n2\log2\pi,\qquad K_y=K_\psi+\sigma_n^2I .
```

The quadratic term measures the size of the observed vector after whitening by the model covariance. If $K_y=LL^\top$, it equals $\Vert L^{-1}y\Vert_2^2$. The log-determinant term is the Gaussian normalization. Because the determinant of triangular $L$ is the product of its positive diagonal entries, $\log\det K_y=2\sum_i\log L_{ii}$. A larger variance can make an observation less surprising in the quadratic term, while reducing the density near the center through the normalizer.

To differentiate, write $K_y$ as $C$ in this calculation and let $dC$ be a small change from one hyperparameter. Differentiating $CC^{-1}=I$ gives $d(C^{-1})=-C^{-1}(dC)C^{-1}$. If $\alpha=C^{-1}y$, the change in the negative half-quadratic term is $\tfrac12\alpha^\top(dC)\alpha$. For the determinant, factor $C+dC=C(I+C^{-1}dC)$. The determinant of $I+E$ is $1+\mathop{\mathrm{tr}}\nolimits E$ to first order, since the linear terms in the determinant expansion use one diagonal entry of $E$. Hence $d\log\det C=\mathop{\mathrm{tr}}\nolimits (C^{-1}dC)$. Putting the two contributions together gives

```math
\frac{\partial\log p}{\partial\psi_j}
=\tfrac12\mathop{\mathrm{tr}}\nolimits \left[(\alpha\alpha^\top-C^{-1})
           \frac{\partial C}{\partial\psi_j}\right].
```

The formula is a derivative for a differentiable covariance on its positive-definite domain. Its dependence on scale and length parameters can be nonconvex. Different initial scales may lead to different fitted covariances, so evaluate several and compare their predictive calibration.

**Practice.** With one centered observation $y=3$ and covariance $C=c>0$, the marginal log-likelihood up to a constant is $-9/(2c)-(\log c)/2$. Its derivative is $(9-c)/(2c^2)$ and changes sign from positive to negative at $c=9$. Both Gaussian terms are needed to select that optimum. If $c$ combines latent variance and noise variance, this one likelihood cannot identify their separate contributions.

**Classification and non-Gaussian likelihoods** make the posterior non-Gaussian. They are handled by the Laplace approximation, expectation propagation, or variational inference.

### Scaling

A dense Cholesky implementation of exact GP regression costs $O(n^3)$ time and $O(n^2)$ memory. The feasible sample size depends on precision, hardware and how often the factorization must be repeated. Conjugate gradients can replace direct solves when matrix–vector products are fast and the system is adequately conditioned. **Sparse variational GPs** (Titsias, 2009; Hensman et al., 2013) summarize the function with $m\ll n$ inducing points and optimize a variational lower bound on the marginal likelihood in $O(nm^2)$, with minibatches. **Random Fourier features** (Chapter 8) turn a stationary kernel into Bayesian linear regression on $D$ features. **Structured kernel interpolation** exploits grid structure. GPs remain the method of choice for small, expensive datasets with a need for calibrated uncertainty, as in Bayesian optimization, geostatistics (kriging), and scientific surrogates (Chapter 56).

## Bayesian optimization

Bayesian optimization (BO) minimizes an expensive black-box function $f$: a training run's validation loss as a function of its hyperparameters, a chemical yield, or a simulator's output. It needs few evaluations and no gradients. It alternates two steps. First, fit a probabilistic surrogate, usually a GP, to the evaluations so far. Second, choose the next point by maximizing an **acquisition function** that trades exploitation (low predicted mean) against exploration (high uncertainty).

**Expected improvement.** First suppose that evaluations are noiseless, and let $f^\ast$ be the smallest observed value. With posterior $f(x)\sim\mathcal{N}(\mu,\sigma^2)$, the improvement is $I=\max(0,f^\ast-f(x))$, and

```math
\mathrm{EI}(x)=\mathbb{E}[I]=\int_{-\infty}^{f^\ast}(f^\ast-f)\thinspace \mathcal{N}(f;\mu,\sigma^2)\thinspace df=(f^\ast-\mu)\Phi(z)+\sigma\varphi(z),\qquad z=\frac{f^\ast-\mu}{\sigma}.
```

*Derivation.* Substitute $f=\mu+\sigma u$, so that the integral becomes $\int_{-\infty}^z(f^\ast-\mu-\sigma u)\varphi(u)\thinspace du=(f^\ast-\mu)\Phi(z)-\sigma\int_{-\infty}^zu\varphi(u)\thinspace du$. Since $u\varphi(u)=-\varphi'(u)$, the last integral equals $-\varphi(z)$, which gives the result. Both terms depend on $z$, so read their sum as the weighted gain from the part of the predictive distribution below the incumbent. For finite $`f^*`$ and $\mu$, EI is positive when $\sigma>0$ because the Gaussian assigns positive probability below $`f^*`$. At $\sigma=0$, the prediction is the constant $\mu$ and EI is $`\max(0,f^*-\mu)`$. For minimization one alternative is to choose the smallest lower confidence bound $\mu-\kappa\sigma$, which has regret guarantees for suitable $\kappa$ schedules (GP-UCB; Srinivas et al., 2010), probability of improvement (too exploitative), Thompson sampling (minimize a posterior sample), and entropy-search methods that maximize information about the location of the optimum. The acquisition is cheap to evaluate and is optimized with multi-start gradient methods.

**In practice.** Surrogates are easier to fit when the dimension is modest relative to the evaluation budget and the objective has structure the kernel can represent. Input normalization and output standardization are useful when setting priors and optimizer step sizes. It can run in parallel with batch acquisitions (q-EI and "fantasized" observations), incorporate noisy evaluations, constraints, and multiple objectives, and exploit cheap low-fidelity evaluations (multi-fidelity BO, related to Hyperband's successive halving). For neural-network hyperparameter tuning, random search is a strong baseline in high dimensions because few hyperparameters matter (Bergstra and Bengio, 2012). Tree-structured Parzen estimators (Optuna's default) and BOHB combine model-based search with early stopping. The laboratory compares EI with random search on a 1D function.

## Approximate Bayesian inference for neural networks

Exact posteriors over millions of network weights are intractable. Each practical method approximates them differently, and they differ in cost and quality.

**Laplace approximation.** Expand the negative log posterior to second order around the MAP estimate $\hat\theta$, where the gradient vanishes: $-\log p(\theta\mid\mathcal{D})\approx\text{const}+\frac12(\theta-\hat\theta)^\top H(\theta-\hat\theta)$, with $H$ the Hessian at $\hat\theta$. Then $p(\theta\mid\mathcal{D})\approx\mathcal{N}(\hat\theta,H^{-1})$. For networks, $H$ is approximated by the generalized Gauss–Newton or Fisher matrix (positive semidefinite), with diagonal, Kronecker-factored (KFAC), or last-layer structure. Predictions use sampling or a linearization of the network around $\hat\theta$, which works markedly better than sampling the nonlinear network (Immer et al., 2021). The Laplace approximation is post hoc, cheap, and applicable to any trained model, and its marginal-likelihood estimate can select hyperparameters. It is local: it captures the curvature of one mode.

**Variational inference** (Bayes by backprop; Blundell et al., 2015) fits $q_\phi(\theta)=\prod_i\mathcal{N}(\mu_i,\sigma_i^2)$ by maximizing the ELBO $`\mathbb{E}_q[\log p(\mathcal{D}\mid\theta)]-\mathrm{KL}(q\Vert p)`$ with the reparameterization trick (Chapters 3 and 22). It doubles the parameters, and mean-field families underestimate uncertainty and struggle to fit large networks well, often underfitting because of the KL term. The "cold posterior" observation, that tempering the posterior to sharpen it improves accuracy, points to misspecified priors or likelihoods, including the effect of data augmentation on the likelihood (Wenzel et al., 2020).

**Monte Carlo dropout** (Gal and Ghahramani, 2016) keeps dropout active at test time and averages $T$ stochastic forward passes. It can be interpreted as variational inference with a particular Bernoulli family. It is cheap if the network already uses dropout, but its uncertainty is controlled by the dropout rate, a hyperparameter not learned from data, and it often underestimates epistemic uncertainty.

**Deep ensembles** (Lakshminarayanan et al., 2017) train $M$ networks (typically 5) from different random initializations and data orders and average their predictive distributions, optionally with each predicting a variance for aleatoric noise. They are not a Bayesian posterior in the formal sense, but they sample several distinct modes of the loss landscape, which local methods cannot do. They consistently give among the best accuracy, calibration, and out-of-distribution uncertainty in benchmarks (Ovadia et al., 2019), at $M$ times the cost. Cheaper variants include snapshot ensembles along one training run, BatchEnsemble (rank-1 weight perturbations), multi-head networks, and ensembles of LoRA adapters. **SWAG** (Maddox et al., 2019) fits a Gaussian to the SGD iterates collected with a constant or cyclic learning rate (low-rank plus diagonal covariance) and samples from it. Combining SWAG with ensembles (MultiSWAG) captures both within-mode and between-mode uncertainty.

**Hamiltonian Monte Carlo** (Chapter 3) samples the actual posterior. Full-batch HMC on ResNets (Izmailov et al., 2021) required hundreds of TPU-days, and it served as a reference showing that ensembles approximate the Bayesian predictive well in function space. Stochastic-gradient MCMC (SGLD and SGHMC) adds noise to SGD to sample approximately, with bias from minibatch noise and finite step sizes.

**What uncertainty can and cannot do.** Epistemic uncertainty estimates from these methods can detect some out-of-distribution inputs, but not reliably. A network can be confidently wrong far from the data, because ReLU networks become linear far from the training data and their logits grow without bound (Hein et al., 2019). Distance-aware methods (spectral-normalized networks with a GP output layer, SNGP; DUQ) address this by making uncertainty grow with distance in feature space. No method fixes a model that has learned shortcuts that also hold on the shifted inputs.

## Calibration, decisions, and selective prediction

**Calibration versus uncertainty.** Calibration (Chapter 11) asks whether predicted probabilities match observed frequencies on average. A model can be calibrated in aggregate without distinguishing which inputs are uncertain (for example, predicting the base rate everywhere), and it can rank inputs well by uncertainty while being miscalibrated. Temperature scaling fixes average calibration on in-distribution data and does nothing for distribution shift. Both properties should be evaluated, the latter under shift.

**Decision theory.** Uncertainty matters because actions have consequences. Given a utility $U(a,y)$, the Bayes-optimal action maximizes the expected utility under the predictive distribution, $a^\ast(x)=\arg\max_a\sum_yU(a,y)\thinspace p(y\mid x,\mathcal{D})$. With asymmetric costs (a missed tumour costs far more than a false alarm), the optimal threshold on $p(\text{positive})$ is $c_{\text{FP}}/(c_{\text{FP}}+c_{\text{FN}})$, not 0.5. Calibrated probabilities make such thresholds meaningful (Chapter 11).

**Selective prediction.** A model may abstain when uncertain and hand the case to a human or a fallback. Ranking inputs by an uncertainty score and abstaining on the most uncertain ones traces a **risk–coverage curve**: the error rate on accepted inputs against the fraction accepted. A good score gives low risk at high coverage, and the area under the curve summarizes it. Conformal prediction sets (Chapter 11) give distribution-free coverage guarantees, and a set larger than one class is a natural abstention signal. For AV and robotics, uncertainty feeds downstream planners: inflated obstacle extents, more conservative speed, or a request for teleoperation.

**Probabilistic programming.** Languages such as Stan, PyMC, NumPyro, and Pyro let one write a generative model as a program, with random variables, observations, and priors, and run generic inference (NUTS, an adaptive HMC, or stochastic VI) on it. They are the tools of choice for hierarchical models with interpretable parameters, such as partial pooling across groups (Chapter 4), and for checking posteriors with convergence diagnostics ($\hat R$, effective sample size, and divergences) and posterior predictive checks.

## Derive the uncertainty before interpreting it

A posterior variance is a consequence of a model and a conditioning operation. It is not a universal measure of how wrong the prediction could be. The following calculations distinguish exactly represented uncertainty, approximation error, and model misspecification.

### Gaussian conditioning from an independent residual

Let $(U,V)$ be jointly Gaussian with means $(\mu_U,\mu_V)$ and covariance blocks $A,C,C^\top,B$, where $B$ is invertible. Define the residual

```math
R=U-\mu_U-CB^{-1}(V-\mu_V).
```

Its covariance with $V$ is $C-CB^{-1}B=0$. Joint Gaussianity turns zero covariance into independence, so conditioning on $V=v$ leaves $R$ unchanged. Expanding its covariance gives $A-CB^{-1}C^\top$. Therefore

```math
U\mid V=v\sim\mathcal{N}\left(
\mu_U+CB^{-1}(v-\mu_V),\ A-CB^{-1}C^\top\right).
```

The GP predictive equations are this identity with $U=f_\ast$ and $V=y$. The Schur complement subtracts a positive semidefinite matrix: conditioning cannot increase the covariance in this Gaussian model. For non-Gaussian distributions, conditional variance can be larger for a particular observation even though average conditional variance is no larger than unconditional variance. Do not extend the pointwise Gaussian statement to every probability model.

The predictive variance of the latent function is different from that of a new noisy observation. For independent observation noise, add $\sigma_n^2$ to the latent variance. If the kernel hyperparameters were fitted and then held fixed, the displayed GP variance does not integrate their estimation uncertainty. Integrating them adds a between-hyperparameter component by the law of total variance. Far-from-data behavior also depends on the kernel: a stationary zero-mean GP returns to its chosen prior mean and variance, which can be inappropriate for extrapolating a trend.

### The uncertainty decomposition is conditional on a model

For regression with model parameters $\Theta$, predicted mean $m_\Theta(x)$, and conditional noise variance $v_\Theta(x)$,

```math
\mathrm{Var}(Y\mid x,D)
=\mathbb{E}_{\Theta\mid D}[v_\Theta(x)]
+\mathrm{Var}_{\Theta\mid D}[m_\Theta(x)].
```

The first term is often called aleatoric and the second epistemic. The labels depend on what is included in $\Theta$ and in the observation model. Missing an important covariate can appear as noise even if a richer measurement process would explain it. An ensemble's disagreement estimates a between-model term for its ensemble distribution; it is not automatically a posterior variance.

**Compute predictive variance for two possible models.** Suppose the posterior puts probability $1/2$ on each model. Their predictive means are 1 and 3, and their observation variances are 1 and 4. The overall mean is 2. First average the variances, $(1+4)/2=2.5$. Then average the squared distances of the two means from 2, $[(1-2)^2+(3-2)^2]/2=1$. The variance is $2.5+1=3.5$. To see why the two terms add, write each prediction error from the overall mean as $(Y-m_\Theta)+(m_\Theta-2)$. Conditional on the model, $Y-m_\Theta$ has mean zero, so the cross-term averages to zero. A check using second moments gives the same answer: the two conditional second moments are $1+1^2=2$ and $4+3^2=13$. Their average is 7.5. Subtract the squared overall mean, 4, to obtain 3.5.

```python
import numpy as np

weights = np.array([0.5, 0.5])
means = np.array([1.0, 3.0])
noise_variances = np.array([1.0, 4.0])
mixture_mean = weights @ means
variance_by_decomposition = weights @ (noise_variances + (means - mixture_mean) ** 2)
variance_by_second_moment = weights @ (noise_variances + means ** 2) - mixture_mean ** 2
np.testing.assert_allclose([variance_by_decomposition, variance_by_second_moment],
                           [3.5, 3.5])
```

For categorical classification, use the law of total entropy instead:

```math
H(Y\mid x,D)=\mathbb{E}_{\Theta\mid D}[H(Y\mid x,\Theta)]
+I(Y;\Theta\mid x,D).
```

Two binary ensemble members predicting 0.01 and 0.99 have mixture probability 0.5, high predictive entropy, and strong disagreement. Two members both predicting 0.5 have the same predictive entropy but zero disagreement. Thus entropy of the averaged prediction cannot by itself distinguish uncertainty shared by all models from uncertainty caused by competing models. An ensemble can also agree confidently on the same shortcut and be wrong under shift.

![The same averaged prediction can hide different uncertainty. Two confident disagreeing models and two equally uncertain models both average to probability one half, but their between-model information differs.](../diagrams/uncertainty-decomposition.pdf)

### Why a mean-field approximation can be too certain

Take a bivariate standard Gaussian posterior with correlation $\rho$. Its precision matrix is

```math
\Lambda=\frac1{1-\rho^2}
\begin{pmatrix}1&-\rho\\-\rho&1\end{pmatrix}.
```

Fit a diagonal Gaussian $q$ by minimizing $\mathrm{KL}(q\Vert p)$. Ignoring mean terms that are minimized at zero, the objective contains $\frac12[\mathrm{tr}(\Lambda\mathrm{diag}(v_1,v_2))-\log(v_1v_2)]$. Differentiating in $v_i$ gives $\Lambda_{ii}-1/v_i=0$, so $v_i=1-\rho^2$. At $\rho=0.9$, each approximate marginal variance is 0.19 although each true marginal variance is 1. The independent approximation must avoid placing mass off the correlated ridge, which squeezes its coordinate variances. Minimizing the opposite divergence $\mathrm{KL}(p\Vert q)$ instead matches the marginal variances at 1 and ignores the covariance. Divergence direction matters.

This is an exact example of underdispersion, not a theorem that every variational family underestimates every predictive uncertainty. A richer correlated family, mixtures, flows, or function-space approximations can behave differently. Inspect the approximation's restrictions and the predictions they induce; counting Bayesian parameters is not a calibration guarantee.

### Predictive likelihood is a mixture, not an average loss

For posterior or ensemble draws $\theta_1,\dots,\theta_M$, approximate a predictive density by $\hat p(y\mid x)=M^{-1}\sum_mp(y\mid x,\theta_m)$. Its log is a log-sum-exp of member log-densities minus $\log M$. It is not $M^{-1}\sum_m\log p(y\mid x,\theta_m)$. Jensen's inequality makes the latter no larger than the former. Averaging member negative log-likelihoods therefore measures a different, usually worse quantity than scoring the ensemble prediction. For Gaussian regression members, average their densities, not merely means and variances, unless deliberately approximating the mixture by a Gaussian. The mixture can be multimodal even when all members are unimodal.

Evaluate uncertainty with proper scoring rules, calibration curves, interval coverage together with width, and risk–coverage behavior under relevant shifts. Using the same validation set to choose the uncertainty method, calibrate it, select the abstention threshold, and report the final result leaks evaluation information. Confidence intervals around aggregate calibration estimates should reflect the sampling unit and the scarcity of examples in extreme-confidence bins.

### Bayesian optimization when observations are noisy

A noisy run can appear best because it received an unusually favorable draw of the measurement error. Treat the incumbent as uncertain. For one baseline point $b$ and candidate $x$, let the joint posterior of $(f(b),f(x))$ have means $(\mu_b,\mu_x)$, variances $v_b,v_x$ and cross covariance $c$. The improvement in the latent objective is the positive part of $D=f(b)-f(x)$. Since $D$ is a linear combination of jointly Gaussian values,

```math
\mu_D=\mu_b-\mu_x,\qquad v_D=v_b+v_x-2c.
```

The cross term follows by expanding the variance of a difference. Compute $\mathbb E[D_+]$ by applying the same Gaussian integral as for expected improvement with threshold zero. Positive posterior correlation reduces the uncertainty in a comparison. It is not appropriate to draw the two values independently unless the posterior gives zero covariance.

**Worked example.** Suppose $(\mu_b,\mu_x)=(1,1.2)$, $(v_b,v_x)=(0.25,0.36)$ and $c=0.24$. Then the candidate is worse in mean by 0.2, but the improvement is uncertain. Its variance is $0.25+0.36-0.48=0.13$, compared with $0.61$ if covariance were ignored. The resulting expected improvements are about 0.0654 and 0.2217, respectively. If the candidate is the same input as the only baseline point, their latent difference is exactly zero. A second measurement still reduces uncertainty and might change the final recommendation. An acquisition that values the information in measurements, such as knowledge gradient, can assign it value.

With several baseline points the baseline is the smallest latent function value among them on a posterior draw. Its distribution is generally not Gaussian. Draw the baseline and candidate values jointly, compute the improvement on each draw, and average. For candidates evaluated in parallel, this joint calculation accounts for correlation among proposed points. Pending measurements can be handled by averaging over their possible results before choosing another candidate. [Letham et al., 2019](https://arxiv.org/abs/1706.07094).

The surrogate's uncertainty is itself conditional on its kernel and likelihood. A confidently misspecified GP can stop exploring useful regions. Transform constrained positive hyperparameters, normalize inputs, compare against random search, and evaluate the whole tuning procedure on independent final runs. A hyperparameter optimizer is an adaptive experiment; the best validation score after many evaluations is a selected statistic, not an unbiased estimate of final performance.

### Laboratory: conditioning, variational variance, and mixture scoring

```python
def bayesian_depth_checks():
    import numpy as np
    from scipy.special import logsumexp
    rho = 0.9
    covariance = np.array([[1., rho], [rho, 1.]])
    precision = np.linalg.inv(covariance)
    mean_field_var = 1/np.diag(precision)
    assert np.allclose(mean_field_var, 0.19)
    assert np.allclose(1-rho**2, 0.19)
    member_log_density = np.log(np.array([0.1, 0.9]))
    mixture_log_density = logsumexp(member_log_density)-np.log(2)
    assert np.isclose(mixture_log_density, np.log(0.5))
    assert mixture_log_density > member_log_density.mean()
    def entropy(p):
        return -p*np.log(p)-(1-p)*np.log(1-p)
    disagreement = entropy(0.5)-entropy(0.01)
    assert disagreement > 0
    assert np.isclose(entropy(0.5)-entropy(0.5), 0)
    aleatoric = np.mean([1., 3.])
    epistemic = np.var([-2., 2.])
    assert np.isclose(aleatoric+epistemic, 6)
    from scipy.integrate import quad
    from scipy.stats import norm

    observations = np.array([2., 4.])
    noise = np.array([.25, 1.])
    marginal_cov = np.ones((2, 2)) + np.diag(noise)
    covariance_with_target = np.ones(2)
    latent_mean = covariance_with_target @ np.linalg.solve(marginal_cov, observations)
    latent_var = 1 - covariance_with_target @ np.linalg.solve(marginal_cov, covariance_with_target)
    np.testing.assert_allclose([latent_mean, latent_var], [2., 1/6])
    np.testing.assert_allclose(latent_var + noise, [5/12, 7/6])

    # The variance lost by conditioning on a noisy reading at the second point.
    prior_two = np.array([[.9, .4], [.4, .5]])
    loss_of_variance = prior_two[0, 1]**2 / (prior_two[1, 1] + .3)
    np.testing.assert_allclose(loss_of_variance, .2)

    mean_diff = -.2
    for variance in (.13, .61):
        sd = np.sqrt(variance)
        z = mean_diff / sd
        improvement = mean_diff * norm.cdf(z) + sd * norm.pdf(z)
        integrated, _ = quad(lambda x: x * norm.pdf(x, loc=mean_diff, scale=sd), 0, np.inf)
        np.testing.assert_allclose(improvement, integrated, rtol=1e-10)
    # Small conjugate model: integrate the unnormalized joint independently.
    def joint(p):
        return p**(2 - 1 + 3) * (1 - p)**(2 - 1 + 7)

    evidence, _ = quad(joint, 0, 1)
    first, _ = quad(lambda p: p * joint(p), 0, 1)
    second, _ = quad(lambda p: p * p * joint(p), 0, 1)
    np.testing.assert_allclose(first / evidence, 5/14)
    np.testing.assert_allclose(second / evidence - (first / evidence)**2, 5*9/(14**2*15))
    print("Conjugate prediction, unequal-noise conditioning and joint improvement passed.")
    print("Bayesian depth: Schur variance, mean field, mixture scoring, entropy passed")
bayesian_depth_checks()
```

## Sampling a posterior: invariance is not mixing

A Markov-chain method has at least three separate questions. Does its ideal transition leave the target distribution invariant? Does the chain converge to that target from the stated starts? Does this finite run explore enough to estimate the function of interest accurately? A correct Metropolis acceptance formula addresses the first question under its assumptions; it does not settle the other two.

For a target density $\pi(q)$ known up to a constant and a proposal density $r(q'\mid q)$, Metropolis–Hastings accepts with probability

```math
a(q,q')=\min\left(1,\frac{\pi(q')r(q\mid q')}{\pi(q)r(q'\mid q)}\right).
```

The off-diagonal stationary probability flow is symmetric: $\pi(q)r(q'\mid q)a(q,q')$ equals the minimum of forward and reverse unaccepted flows. This detailed-balance identity establishes invariance after including rejection as a self-transition. It also shows why the proposal ratio disappears only for a symmetric proposal. A clipped random-walk proposal near a boundary is generally not the same symmetric proposal as an unconstrained Gaussian step.

Work in log densities to compare $\log U$ with the log acceptance ratio. This avoids underflow in tiny density products. A target with disjoint or poorly connected modes can have a mathematically invariant transition and a practically useless finite chain. Repeatedly taking tiny accepted steps can produce an acceptance fraction near one while barely changing the sample; acceptance rate is not an accuracy metric.

### Hamiltonian Monte Carlo from an extended distribution

Introduce momentum $p\sim\mathcal N(0,M)$ and potential $U(q)=-\log\pi(q)$ up to a constant. The joint energy is $H(q,p)=U(q)+p^\top M^{-1}p/2$. The extended target proportional to $e^{-H}$ has the desired $q$ marginal. Exact Hamiltonian evolution obeys

```math
\frac{dq}{dt}=M^{-1}p,\qquad \frac{dp}{dt}=-\nabla U(q).
```

It conserves energy and phase-space volume. Numerical integration introduces error, so a practical method uses a reversible, volume-preserving proposal and an acceptance correction. Leapfrog performs a half momentum update, full position update and half momentum update, repeating the steps with the appropriate shared half updates. Momentum reversal completes the conventional reversible proposal. Accept with $\min(1,e^{-H_{\mathrm{new}}+H_{\mathrm{old}}})$ and otherwise retain the old position. Refreshing momentum permits new directions on later transitions.

Step size and integration length trade work against movement. A tiny step reduces energy error but can waste gradient evaluations. A large step can produce low acceptance or divergent trajectories. A poor mass matrix creates very different characteristic scales across directions, forcing step size to accommodate the stiffest one. Whitened coordinates or an adapted metric can help, but adaptation belongs to a specified warmup procedure; unrestricted continuing adaptation changes the Markov-chain argument.

No-U-Turn sampling chooses trajectory lengths through a carefully designed dynamic construction. It is not simply “integrate until a path turns, then return the last point”: stopping and proposal selection must preserve the required target law. Use a validated implementation for real inference. A teaching implementation of fixed-length HMC is valuable for understanding invariants and testing gradients, not a replacement for all the adaptation and diagnostics of a mature sampler.

### Constraints and Jacobians

Suppose a positive parameter is represented by $\sigma=e^z$. If the model specifies a density on $\sigma$, then the density on $z$ is $p_\sigma(e^z)e^z$, so the log target includes $+z$. Leaving out that term samples a different posterior. The sign follows the direction of the density transformation, not a memorized rule that “log transforms add a Jacobian.” If the prior was instead defined directly on $z$, it is already a different model and should not receive the same correction again.

For a simplex or covariance matrix, unconstraining transformations can be more complex. State the model's reference measure, parameterization and prior before interpreting a transformed density. A numerically stable Cholesky parameterization does not by itself make a covariance prior invariant to reparameterization. Check both the mathematical model and the software transformation.

### Monte Carlo uncertainty depends on the estimand

For a stationary scalar chain with finite variance and suitable summable autocorrelations $\rho_k$, the asymptotic variance of its sample mean is approximately

```math
\frac{\mathrm{Var}_\pi[g(Q)]}{N}
\left(1+2\sum_{k\ge1}\rho_k\right).
```

The effective sample size for that function is $N/[1+2\sum_k\rho_k]$, when the asymptotic model and estimation are justified. Mean, tail probability and a nonlinear decision statistic can have different autocorrelation and therefore different effective information. Negative autocorrelation can give an effective sample size above the number of draws; this does not mean the chain created more raw observations, but that its mean estimator is more efficient than iid averaging for that function.

Multiple dispersed chains, rank-based convergence summaries, bulk/tail effective sample sizes, energy diagnostics and divergence reports provide complementary evidence. They do not prove that no mode was missed. All chains can start and remain in one region and agree perfectly with each other. A posterior predictive check asks whether simulated observations resemble data under the fitted model; it cannot by itself prove that posterior sampling mixed. Distinguish model criticism from sampler criticism.

### Laboratory: reversibility and an independent Gaussian reference

```python
import math
import numpy as np

p55_precision = np.array([[2., .6], [.6, 1.]], dtype=float)
p55_covariance = np.linalg.inv(p55_precision)
p55_rng = np.random.default_rng(5503)

def p55_energy(q, p):
    return .5*q@p55_precision@q + .5*p@p

def p55_leapfrog(q, p, step, count):
    q, p = np.array(q, copy=True), np.array(p, copy=True)
    p -= .5*step*(p55_precision@q)
    for i in range(count):
        q += step*p
        if i != count-1:
            p -= step*(p55_precision@q)
    p -= .5*step*(p55_precision@q)
    return q, -p

# Momentum reversal makes the deterministic proposal an involution up to roundoff.
p55_q0 = np.array([.4, -.7]); p55_p0 = np.array([.2, .8])
p55_q1, p55_p1 = p55_leapfrog(p55_q0, p55_p0, .12, 11)
p55_q2, p55_p2 = p55_leapfrog(p55_q1, p55_p1, .12, 11)
assert np.allclose(p55_q2, p55_q0, atol=1e-12)
assert np.allclose(p55_p2, p55_p0, atol=1e-12)

# Exact target starts isolate invariant-kernel sampling from warmup in this toy check.
p55_q = p55_rng.multivariate_normal(np.zeros(2), p55_covariance)
p55_draws = []
p55_accept = 0
for p55_i in range(8000):
    p55_p = p55_rng.normal(size=2)
    p55_proposed_q, p55_proposed_p = p55_leapfrog(p55_q, p55_p, .12, 11)
    p55_logratio = p55_energy(p55_q, p55_p)-p55_energy(p55_proposed_q, p55_proposed_p)
    if math.log(p55_rng.uniform()) < min(0., p55_logratio):
        p55_q = p55_proposed_q
        p55_accept += 1
    p55_draws.append(p55_q.copy())
p55_draws = np.array(p55_draws)
assert p55_accept/len(p55_draws) > .9
assert np.allclose(p55_draws.mean(axis=0), 0, atol=.1)
assert np.allclose(np.cov(p55_draws.T), p55_covariance, atol=.15)
# On a transformed positive parameter, the extra +z term changes the log density.
p55_z = .7
assert math.isclose((-math.exp(p55_z)+p55_z)-(-math.exp(p55_z)), p55_z)
print('Leapfrog reversal, corrected Gaussian HMC and transformed-density Jacobian: pass')
```

The finite seeded moment tolerances above are a numerical regression check against a known target, not a proof of mixing for an unknown posterior. The proposal-reversal check tests an exact implementation property. Real inference still needs model-specific gradients, geometry, diagnostics and sensitivity analysis.

### Estimate Monte Carlo error for the quantity being reported

The previous HMC regression check compares finite seeded moments with a known Gaussian target. Add an uncertainty calculation for each scientific estimand. If $f(X_t)$ is stationary with sufficiently summable autocovariances and a suitable Markov-chain central limit theorem, its mean has asymptotic variance $v_f/N$, where

```math
v_f=\gamma_f(0)+2\sum_{k\ge1}\gamma_f(k),\qquad
\gamma_f(k)=\mathrm{Cov}(f(X_0),f(X_k)).
```

An effective sample size for this mean is $N\gamma_f(0)/v_f$. It depends on $f$. Negative autocorrelation can make it exceed $N$; that is not permission to manufacture more independent posterior draws. A tail probability, a coordinate mean, a variance and a predictive decision can have different autocorrelations on the same chain. A quantile's error additionally depends on the density near that quantile, so an ESS for the mean is not a quantile error bar.

Batch means estimate the long-run variance by grouping consecutive draws into $B$ batches of size $b$. If the batches are long compared with the relevant dependence and numerous enough, the sample variance of the batch averages divided by $B$ estimates the variance of the overall mean. Both batch size and number must grow appropriately for asymptotic consistency; twenty or eighty observed batches do not create an exact normal confidence interval. Compare plausible batch sizes and independent chains. Very long-range dependence, rare mode transitions or a chain trapped in one region can invalidate an apparently small reported error.

For the known Gaussian target, the first coordinate has mean zero, and the probability it exceeds 1.5 marginal standard deviations is $1-\Phi(1.5)$. The code estimates Monte Carlo error for those **two different functions**, using batches of 50, 100 and 200. It reports the uncertainty of their finite-chain averages rather than interpreting an arbitrary moment tolerance as an error estimate. A zero estimated batch variance is treated as uninformative diagnostic behavior, not as infinite precision.

```python
from statistics import NormalDist
import math
import numpy as np

def p55_batch_mean_diagnostic(values, batch_size):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or np.any(~np.isfinite(values)) or batch_size <= 0:
        raise ValueError('finite one-dimensional values and positive batch size required')
    batches = len(values)//batch_size
    if batches < 20:
        raise ValueError('at least 20 batches required')
    used = values[:batches*batch_size]
    means = used.reshape(batches, batch_size).mean(axis=1)
    mcse = float(means.std(ddof=1)/np.sqrt(batches))
    ess = float(used.var(ddof=1)/mcse**2) if mcse > 0 else math.nan
    return used.mean(), mcse, ess

p55_marginal_sd = np.sqrt(p55_covariance[0, 0])
p55_functions = [('coordinate mean', p55_draws[:, 0], 0.),
                 ('right-tail probability', (p55_draws[:, 0] > 1.5*p55_marginal_sd).astype(float),
                  1-NormalDist().cdf(1.5))]
for p55_label, p55_values, p55_truth in p55_functions:
    for p55_batch in [50, 100, 200]:
        p55_estimate, p55_mcse, p55_ess = p55_batch_mean_diagnostic(p55_values, p55_batch)
        assert p55_mcse > 0 and np.isfinite(p55_ess)
        # A loose seeded regression check, not a universal confidence statement.
        assert abs(p55_estimate-p55_truth) < 8*p55_mcse
        print(p55_label, 'batch', p55_batch, 'estimate', p55_estimate,
              'MCSE', p55_mcse, 'function-specific ESS', p55_ess)
```

These estimates are not a complete implementation of modern rank-normalized diagnostics. For multiple chains, split each chain into halves, compare within-chain variation with between-chain variation, and inspect both rank-normalized draws and folded deviations from the pooled median to detect location and scale discrepancies. The classical variance ratio uses $\widehat V^+=(n-1)W/n+B/n$ and $\widehat R=\sqrt{\widehat V^+/W}$, where $n$ is the split-chain length, $m$ is the number of split chains, $W=m^{-1}\sum_j s_j^2$, and $B=n\sum_j(\bar x_j-\bar x)^2/(m-1)$. Rank normalization makes the check less dominated by extreme raw magnitudes; folding adds sensitivity to unequal scales.

Bulk ESS applies to a rank-normalized function. Tail ESS commonly examines indicator functions at selected tail quantiles and takes the poorer result. Neither automatically supplies the error bar for every nonlinear posterior decision. Use a validated diagnostic implementation and record its conventions, while retaining explicit function-specific MCSE for the quantities actually reported. Favorable diagnostics across chains that all miss the same mode remain insufficient; the known-target experiment here avoids that uncertainty by construction rather than solving it generally.

**Exercise 55.M1.** The coordinate mean has a large ESS, but almost no draws enter the tail used by a risk constraint. Can the mean's ESS justify the constraint estimate? **Solution.** No. Estimate the error and mixing of the tail indicator or the actual loss function. If the relevant event is almost unobserved, a small sample variance can be misleading. Targeted sampling, longer runs or a different method may be needed; relabeling the mean ESS is not a correction.


**Exercise 55.P1 (acceptance trap).** A random-walk sampler accepts 99.99% of proposals. Is it accurate? **Solution.** It may be proposing steps so small that it explores negligibly. Check movement, autocorrelation, function-specific Monte Carlo error and between-chain behavior. Acceptance alone establishes neither convergence nor useful information.

**Exercise 55.P2 (missing normalizer).** Does HMC require the posterior normalizing constant? **Solution.** No. The constant cancels in energy differences and its derivative is zero. It still needs the unnormalized density and its gradient in the correct parameterization, including transformation Jacobians where required.

**Exercise 55.P3 (one missed mode).** Four chains give nearly identical estimates and favorable convergence summaries, but all start in one mode. What remains possible? **Solution.** They may never visit another mode with substantial posterior mass. Use dispersed initialization, prior/model knowledge, alternative parameterizations or methods and checks targeted to separated regions. Agreement within a common failure mode is not evidence against that failure mode.


## Theory in depth: kernels, scalable inference, Bayesian optimisation and approximate posteriors

The previous sections give the working equations. An expert interview asks what they guarantee and how they scale: what a posterior standard deviation bounds when the truth is not a GP sample, how inducing points approximate the evidence and how many are needed, why Bayesian optimisation has regret guarantees and when its acquisition functions break numerically, what the linearised Laplace approximation is exact for, why stochastic-gradient MCMC is biased, and how a network trained on simulated datasets can perform Bayesian inference. Each section derives the result and tests it in a CPU laboratory with its own random generator.

### Kernels as function spaces: what the posterior variance guarantees

**Bochner's theorem and smoothness.** A continuous stationary kernel $k(x,x')=k(x-x')$ on $\mathbb R^d$ is positive definite if and only if it is the Fourier transform of a finite non-negative measure, its **spectral density** $S$: $k(\tau)=\int e^{i\omega^\top\tau}S(\omega)\thinspace d\omega$. The squared-exponential kernel with length scale $\ell$ has a Gaussian spectral density with standard deviation $1/\ell$, so it has almost no power at high frequencies and its sample paths are infinitely differentiable. The Matérn kernel with parameter $\nu$ has $S(\omega)\propto(2\nu/\ell^2+\lVert\omega\rVert^2)^{-(\nu+d/2)}$, a power-law tail; its samples have $\lceil\nu\rceil-1$ derivatives, and its reproducing-kernel Hilbert space is norm-equivalent to the Sobolev space of order $\nu+d/2$. Choosing a kernel is choosing how fast the prior's power decays with frequency.

**The RKHS and the minimum-norm interpolant.** Every positive definite kernel defines a Hilbert space $\mathcal H$ of functions in which $k(\cdot,x)$ represents evaluation: $f(x)=\langle f,k(\cdot,x)\rangle_{\mathcal H}$ (the reproducing property). For a finite expansion $f=\sum_j\alpha_jk(\cdot,z_j)$, $\lVert f\rVert^2_{\mathcal H}=\alpha^\top K_{zz}\alpha$. The noise-free GP posterior mean, $\mu(x)=k_x^\top K^{-1}f(X)$, is the function of smallest RKHS norm that interpolates the data (representer theorem), and the posterior variance has a second meaning. Writing $c(x)=K^{-1}k_x$,

```math
f(x)-\mu(x)=\Big\langle f,\ k(\cdot,x)-\sum_ic_i(x)k(\cdot,x_i)\Big\rangle_{\mathcal H},\qquad
\Big\lVert k(\cdot,x)-\sum_ic_i(x)k(\cdot,x_i)\Big\rVert^2_{\mathcal H}=k(x,x)-k_x^\top K^{-1}k_x=\sigma^2(x),
```

so by the Cauchy–Schwarz inequality

```math
\lvert f(x)-\mu(x)\rvert\le\lVert f\rVert_{\mathcal H}\thinspace\sigma(x)
```

for every $f$ in the RKHS. The posterior standard deviation is the worst-case interpolation error over the unit ball of $\mathcal H$ (in numerical analysis it is called the power function), and the bound is attained by the "residual" function $g=k(\cdot,x^\ast)-\sum_ic_i(x^\ast)k(\cdot,x_i)$, which vanishes at the data and has $g(x^\ast)=\lVert g\rVert\sigma(x^\ast)$. This gives a frequentist reading of GP uncertainty without any probability: if the truth has RKHS norm at most $B$, then $\mu\pm B\sigma$ contains it. With noisy observations the analogous bound inflates $B$ by a factor that grows with the information gain of the next section (Srinivas et al., 2010; Chowdhury and Gopalan, 2017). Two caveats are standard (Kanagawa et al., 2018). Samples from a GP are almost surely *not* in its own RKHS (for the squared-exponential kernel they are rougher than any RKHS function), so the Bayesian and RKHS pictures describe different function classes. And $B$ is unknown in practice, so the frequentist bound calibrates shape, not width.

**Random Fourier features.** Bochner's integral can be estimated by Monte Carlo: with $\omega_j\sim S/S(\mathbb R^d)$ and $b_j\sim U[0,2\pi]$, the features $\phi(x)=\sqrt{2/D}\thinspace\cos(\omega_j^\top x+b_j)$ satisfy $\mathbb E[\phi(x)^\top\phi(x')]=k(x-x')$ for a kernel normalised to $k(0)=1$, with entrywise error of order $D^{-1/2}$ (Rahimi and Recht, 2007; a uniform bound over a compact set adds logarithmic factors). Bayesian linear regression on $\phi$ then costs $O(nD^2)$ instead of $O(n^3)$, at the price of approximating the kernel worst where its spectral tail matters, which is exactly the short-distance behaviour of rough kernels.

The laboratory takes a function of known RKHS norm, 2.693, and eight noise-free observations. The largest ratio $\lvert f-\mu\rvert/(\lVert f\rVert\sigma)$ over a grid was 0.001: the bound holds with much room for a typical function. For the residual function $g$ at $x^\ast=1.1$ the ratio was 1.000000, so the bound is tight. The worst-case bound on $[0,1]$ fell from $1.28\times10^{-1}$ with 8 points to $9.8\times10^{-3}$ with 16 and $1.3\times10^{-3}$ with 32, while the actual maximum error for $f$ was $6.6\times10^{-5}$, $6.1\times10^{-7}$ and $2.4\times10^{-8}$. Random Fourier features with $D=100$, 1,000 and 10,000 had maximum kernel errors 0.228, 0.059 and 0.020, so the error times $\sqrt D$ stayed near 2, the predicted $D^{-1/2}$ rate.

```python
# The RKHS view of a GP: the posterior standard deviation bounds the error for every function of bounded norm,
# and random Fourier features approximate the kernel with error of order 1/sqrt(D).
import numpy as np
r55a_rng = np.random.default_rng(5501)
def r55_rbf(A, B, ell=0.3): return np.exp(-0.5 * (A[:, None] - B[None, :]) ** 2 / ell ** 2)
Z = r55a_rng.uniform(0, 1, 15); alpha = r55a_rng.normal(size=15)
f = lambda x: r55_rbf(x, Z) @ alpha                                  # a function in the RKHS of the kernel
fnorm = np.sqrt(alpha @ r55_rbf(Z, Z) @ alpha)
X = np.sort(r55a_rng.uniform(0, 1, 8)); xs = np.linspace(-0.2, 1.2, 1401)
K = r55_rbf(X, X) + 1e-10 * np.eye(8); Ks = r55_rbf(xs, X)
mu = Ks @ np.linalg.solve(K, f(X)); sd = np.sqrt(np.clip(1 - np.sum(Ks * np.linalg.solve(K, Ks.T).T, 1), 0, None))
ratio = np.abs(f(xs) - mu) / (fnorm * sd + 1e-300)
print(f"RKHS norm of f {fnorm:.3f}; max |f - mu| / (||f|| sigma) over the grid {ratio[sd > 1e-6].max():.3f} (the bound says <= 1)")
xstar = np.array([1.1])                                                # the worst case: the kernel's residual at x*
g = lambda x: r55_rbf(x, xstar)[:, 0] - r55_rbf(x, X) @ np.linalg.solve(K, r55_rbf(X, xstar)[:, 0])
s2 = 1 - r55_rbf(xstar, X) @ np.linalg.solve(K, r55_rbf(X, xstar)[:, 0])   # sigma^2(x*) = ||g||^2
print(f"worst-case function g: data values {np.abs(g(X)).max():.1e}, so mu = 0; |g(x*)| / (||g|| sigma(x*)) = {g(xstar)[0] / (np.sqrt(s2[0]) * np.sqrt(s2[0])):.6f}")
for n_more in (8, 16, 32):
    Xm = np.sort(r55a_rng.uniform(0, 1, n_more)); Km = r55_rbf(Xm, Xm) + 1e-10 * np.eye(n_more); Kms = r55_rbf(xs, Xm)
    sdm = np.sqrt(np.clip(1 - np.sum(Kms * np.linalg.solve(Km, Kms.T).T, 1), 0, None)); inside = (xs >= 0) & (xs <= 1)
    print(f"  {n_more:2d} points: worst-case error bound ||f|| max sigma on [0,1] = {fnorm * sdm[inside].max():.2e}, actual max error {np.abs(f(xs) - Kms @ np.linalg.solve(Km, f(Xm)))[inside].max():.2e}")
x = r55a_rng.uniform(0, 1, 300); Kx = r55_rbf(x, x)
for D in (100, 1000, 10000):
    W = r55a_rng.normal(0, 1 / 0.3, D); b = r55a_rng.uniform(0, 2 * np.pi, D)
    Phi = np.sqrt(2 / D) * np.cos(np.outer(x, W) + b)
    err = np.abs(Phi @ Phi.T - Kx).max(); print(f"random Fourier features D={D:5d}: max kernel error {err:.4f}, times sqrt(D) {err * np.sqrt(D):.2f}")
```

### Sparse variational GPs and iterative solvers

**Nyström and inducing variables.** Choose $M$ inducing inputs $Z$ with function values $u=f(Z)$. The Nyström approximation $Q_{ff}=K_{fu}K_{uu}^{-1}K_{uf}$ is the covariance of the best linear predictor of $f(X)$ from $u$, and $K_{ff}-Q_{ff}$ is the conditional covariance of $f(X)$ given $u$, which is positive semidefinite. Early sparse methods replaced $K_{ff}$ by $Q_{ff}$ in the model (subset of regressors, DTC) or by $Q_{ff}+\mathrm{diag}(K_{ff}-Q_{ff})$ (FITC); these change the prior, and their evidence can be maximised by inducing locations that overfit.

**The Titsias bound.** Titsias (2009) instead keeps the exact model and approximates the posterior with $q(f,u)=p(f\mid u)\thinspace q(u)$. The evidence lower bound is

```math
\log p(y)\ge\mathbb E_{q(u)}\mathbb E_{p(f\mid u)}\big[\log\mathcal N(y\mid f,\sigma^2I)\big]-\mathrm{KL}\big(q(u)\Vert p(u)\big).
```

The inner expectation is $\log\mathcal N(y\mid K_{fu}K_{uu}^{-1}u,\sigma^2I)-\frac1{2\sigma^2}\mathrm{tr}(K_{ff}-Q_{ff})$, because $f\mid u$ has mean $K_{fu}K_{uu}^{-1}u$ and covariance $K_{ff}-Q_{ff}$. Maximising over $q(u)$ in closed form gives the collapsed bound

```math
\mathcal F=\log\mathcal N\big(y\mid0,\ Q_{ff}+\sigma^2I\big)-\frac1{2\sigma^2}\mathrm{tr}\big(K_{ff}-Q_{ff}\big),
```

computable in $O(nM^2)$. The gap $\log p(y)-\mathcal F$ is the KL divergence from $q$ to the exact posterior, so it is non-negative and vanishes only when the inducing variables carry all the information; the trace term penalises inducing locations that leave much conditional variance, which is what prevents the overfitting of DTC and FITC. Hensman, Fusi and Lawrence (2013) keep $q(u)=\mathcal N(m,S)$ explicit (SVGP), which makes the bound a sum over data points and allows minibatches at cost $O(bM^2+M^3)$ per step. Burt, Rasmussen and van der Wilk (2019) bound the KL gap and show that for the squared-exponential kernel with Gaussian inputs in $D$ dimensions, $M=O(\log^DN)$ inducing points suffice for it to vanish as $N$ grows, because the kernel matrix's eigenvalues decay that fast; for rough kernels or high input dimension, $M$ must grow much faster.

**Iterative solvers.** Exact GP inference needs solves with $K_y=K+\sigma^2I$ and its log-determinant. Conjugate gradients solves $K_y\alpha=y$ with matrix–vector products only, and its error after $t$ steps is bounded by $2\big((\sqrt\kappa-1)/(\sqrt\kappa+1)\big)^t$ times the initial error, where $\kappa$ is the condition number. That is a worst case: CG's error depends on the whole spectrum, and a kernel matrix with a few large eigenvalues and a cluster of small ones near $\sigma^2$ converges in roughly as many iterations as there are large eigenvalues. Gardner et al. (2018) combine CG with pivoted-Cholesky preconditioning and stochastic Lanczos quadrature for the log-determinant, so that GP training is dominated by batched matrix products on GPUs; Wang et al. (2019) report exact GPs on a million points with this approach on multiple GPUs (a hardware-scale claim not tested here).

**Pathwise conditioning.** Matheron's rule writes a posterior sample as a prior sample corrected by data:

```math
f_\ast\mid y\ \overset{d}{=}\ f_\ast+K_{\ast X}(K_{XX}+\sigma^2I)^{-1}(y-f_X-\varepsilon),\qquad(f_\ast,f_X)\sim\text{prior},\ \varepsilon\sim\mathcal N(0,\sigma^2I).
```

The right side is Gaussian with mean $K_{\ast X}K_y^{-1}y$ and covariance $K_{\ast\ast}-2AK_{X\ast}+AK_yA^\top=K_{\ast\ast}-K_{\ast X}K_y^{-1}K_{X\ast}$ for $A=K_{\ast X}K_y^{-1}$, which is the posterior. With the prior sample drawn from random Fourier features, a posterior sample becomes a function that can be evaluated anywhere at linear cost (Wilson et al., 2020), which is what Thompson sampling in Bayesian optimisation needs.

In the laboratory, 600 noisy observations of a function with two frequencies give an exact log evidence of 0.21. With 8, 16, 32 and 64 evenly spaced inducing points, the Titsias bound was $-2776.52$, $-163.93$, 0.11 and 0.21, the trace term 227.0, 17.3, 0.008 and 0.000: the bound becomes tight once the inducing points resolve the length scale, and is useless before. Pathwise samples (40,000 of them) matched the exact posterior mean to 0.0016 and its covariance to 0.0083. CG needed 26, 44, 68 and 119 iterations at noise variances 1, 0.1, 0.01 and 0.001, while $\sqrt\kappa$ grew from 9.2 to 287.9: the iteration count grew far more slowly than the worst-case bound, because the spectrum of a smooth kernel has few large eigenvalues.

```python
# Sparse and scalable GPs: the Titsias bound against the exact evidence, pathwise (Matheron) posterior samples,
# and conjugate-gradient iterations against the condition number.
import numpy as np
r55b_rng = np.random.default_rng(5502)
def r55_k(A, B, ell=0.15, s2=1.0): return s2 * np.exp(-0.5 * (A[:, None] - B[None, :]) ** 2 / ell ** 2)
n, sn2 = 600, 0.05
X = np.sort(r55b_rng.uniform(0, 3, n)); y = np.sin(4 * X) + 0.5 * np.cos(11 * X) + np.sqrt(sn2) * r55b_rng.normal(size=n)
Kff = r55_k(X, X); L = np.linalg.cholesky(Kff + sn2 * np.eye(n)); a = np.linalg.solve(L, y)
exact = -0.5 * a @ a - np.log(np.diag(L)).sum() - 0.5 * n * np.log(2 * np.pi)
for M in (8, 16, 32, 64):
    Zm = np.linspace(0, 3, M); Kuu = r55_k(Zm, Zm) + 1e-8 * np.eye(M); Kfu = r55_k(X, Zm)
    Qff = Kfu @ np.linalg.solve(Kuu, Kfu.T); Lq = np.linalg.cholesky(Qff + sn2 * np.eye(n)); aq = np.linalg.solve(Lq, y)
    bound = -0.5 * aq @ aq - np.log(np.diag(Lq)).sum() - 0.5 * n * np.log(2 * np.pi) - 0.5 * np.trace(Kff - Qff) / sn2
    print(f"M = {M:2d} inducing points: Titsias bound {bound:9.2f}, exact log evidence {exact:.2f}, gap (KL to the posterior) {exact - bound:8.2f}, trace term {np.trace(Kff - Qff):.3f}")
# Matheron's rule: f* | y  =  f*  + K*X (K + sn2 I)^-1 (y - f_X - eps), with (f*, f_X) a joint prior draw.
xs = np.array([0.5, 1.0, 1.02, 2.5, 3.5]); Xs = X[::12]; ys = y[::12]; m = len(Xs)
Kj = r55_k(np.r_[xs, Xs], np.r_[xs, Xs]) + 1e-9 * np.eye(5 + m); Lj = np.linalg.cholesky(Kj)
A = r55_k(xs, Xs) @ np.linalg.inv(r55_k(Xs, Xs) + sn2 * np.eye(m))
draws = (Lj @ r55b_rng.normal(size=(5 + m, 40000))).T; fs, fX = draws[:, :5], draws[:, 5:]
post = fs + (ys - fX - np.sqrt(sn2) * r55b_rng.normal(size=fX.shape)) @ A.T
cov_exact = r55_k(xs, xs) - A @ r55_k(Xs, xs); mean_exact = A @ ys
print(f"Matheron samples: max |mean error| {np.abs(post.mean(0) - mean_exact).max():.4f}, max |covariance error| {np.abs(np.cov(post.T) - cov_exact).max():.4f} (posterior variances {np.diag(cov_exact).round(3)})")
def r55_cg(Aop, b, tol=1e-6, maxit=5000):
    x = np.zeros_like(b); r = b.copy(); p = r.copy(); rs = r @ r
    for it in range(1, maxit + 1):
        Ap = Aop @ p; al = rs / (p @ Ap); x += al * p; r -= al * Ap; rn = r @ r
        if np.sqrt(rn) < tol * np.linalg.norm(b): return x, it
        p = r + rn / rs * p; rs = rn
    return x, maxit
for noise in (1.0, 0.1, 0.01, 0.001):
    Ay = Kff + noise * np.eye(n); ev = np.linalg.eigvalsh(Ay); _, it = r55_cg(Ay, y)
    print(f"noise variance {noise:6.3f}: condition number {ev[-1] / ev[0]:9.1f}, sqrt {np.sqrt(ev[-1] / ev[0]):6.1f}, CG iterations to 1e-6 residual {it}")
```

### Bayesian-optimisation theory: information gain, regret and stable acquisitions

**Information gain.** For observations $y_A$ at a set $A$ of $T$ points with noise variance $\sigma^2$, the mutual information between the observations and the function is $I(y_A;f)=\frac12\log\det(I+\sigma^{-2}K_A)$, and the **maximum information gain** is $\gamma_T=\max_{\lvert A\rvert=T}I(y_A;f)$. It measures how much a kernel can learn from $T$ observations: it grows slowly when the kernel's eigenvalues decay fast. For the squared-exponential kernel $\gamma_T=O((\log T)^{d+1})$; for Matérn-$`\nu`$ kernels the best known bounds are of order $T^{d/(2\nu+d)}$ up to logarithmic factors (Vakili et al., 2021), sublinear but polynomial.

**GP-UCB and its regret.** GP-UCB queries $x_t=\arg\max_x\mu_{t-1}(x)+\beta_t^{1/2}\sigma_{t-1}(x)$. Srinivas et al. (2010) prove that its cumulative regret $R_T=\sum_t(f(x^\ast)-f(x_t))$ is $O^\ast\big(\sqrt{T\beta_T\gamma_T}\big)$ with high probability, in two settings: when $f$ is a sample from the GP prior (Bayesian), and when $f$ has RKHS norm at most $B$ with sub-Gaussian noise (frequentist, with $\beta_t$ growing with $B^2$ and $\gamma_t$). The proof sums the confidence widths: the instantaneous regret is at most $2\beta_t^{1/2}\sigma_{t-1}(x_t)$ on the event that the confidence bands hold, and $\sum_t\sigma^2_{t-1}(x_t)\le C\gamma_T$ because each observation's variance reduction is its information gain. Average regret goes to zero whenever $\gamma_T=o(T/\beta_T)$. The theory explains why smoothness assumptions matter, and why the $\beta_t$ it prescribes is too conservative to use: practical UCB uses a small constant.

**Max-value entropy search.** Information-based acquisitions choose the point whose observation is most informative about the optimum. Max-value entropy search (Wang and Jegelka, 2017) uses the maximum value $f^\ast$, a scalar, instead of its location: $\alpha(x)=H(y_x\mid D)-\mathbb E_{f^\ast}H(y_x\mid D,f^\ast)$. Ignoring observation noise, conditioning on $f^\ast$ truncates the Gaussian $f(x)\sim\mathcal N(\mu,\sigma^2)$ to $f(x)\le f^\ast$ (for maximisation). The entropy of a Gaussian truncated at the standardised point $\gamma=(f^\ast-\mu)/\sigma$ is $\log(\sqrt{2\pi e}\thinspace\sigma\Phi(\gamma))-\gamma\varphi(\gamma)/(2\Phi(\gamma))$, so

```math
\alpha_{\mathrm{MES}}(x)\approx\frac1{\lvert F\rvert}\sum_{f^\ast\in F}\Big[\frac{\gamma\varphi(\gamma)}{2\Phi(\gamma)}-\log\Phi(\gamma)\Big],
```

averaged over samples $F$ of the maximum, drawn for example from pathwise posterior samples. The knowledge gradient instead values a measurement by the expected increase in the maximum of the posterior mean, a one-step look-ahead that suits noisy problems in which the final recommendation is the best posterior mean rather than the best observed value.

**Monte Carlo and batch acquisitions.** For a batch of $q$ points, $\mathrm{qEI}=\mathbb E[\max_j(f^\ast-f(x_j))^+]$ has no closed form. Writing the joint posterior sample as $\mu+Lz$ with fixed base samples $z$ makes the Monte Carlo estimate a deterministic, differentiable function of the $q$ candidate locations (reparameterisation with a sample-average approximation), so it is optimised by gradient methods; this is the design of BoTorch (Balandat et al., 2020).

**Expected improvement underflows.** With $z=(f^\ast-\mu)/\sigma$ for minimisation, $\mathrm{EI}=\sigma h(z)$ with $h(z)=\varphi(z)+z\Phi(z)$. For very negative $z$, which after many observations describes most of the search space, $h(z)\approx\varphi(z)/z^2$ underflows double precision near $z\approx-38$, and before that its gradient is so small that a gradient-based optimiser started there never moves. Ament et al. (2023) propose LogEI, which computes $\log h(z)$ stably: directly for moderate $z$, as $\log\varphi(z)+\log(1+z\thinspace\Phi(z)/\varphi(z))$ with the scaled complementary error function for negative $z$, and from the asymptotic expansion for extreme $z$. LogEI has the same maximiser as EI wherever EI is representable, and the authors report improvements on their numerical benchmarks. [Ament et al., 2023](https://arxiv.org/abs/2310.20708).

**High dimensions.** BO was long considered limited to about 20 dimensions. TuRBO (Eriksson et al., 2019) runs local BO inside trust regions; SAASBO (Eriksson and Jankowiak, 2021) puts sparsity-inducing priors on inverse length scales and samples them with NUTS. Hvarfner, Hellsten and Nardi (2024) argue that the failure is a model-complexity problem: with length-scale priors that do not scale with dimension, the prior over functions in $d$ dimensions is too complex to learn from few points. Scaling the length-scale prior with $\sqrt d$ makes plain BO competitive on their high-dimensional benchmarks (abstract).

The laboratory computes greedy information gain on a one-dimensional grid with noise variance 0.01. Independent repeat measurements are allowed. Regard each grid location as having a finite supply of separately labelled copies. Given independent noise, the information gain is submodular over those copies, and greedy selection attains at least $1-1/e$ of the maximum over the same ground set and budget. For the squared-exponential kernel it was 20.6, 26.4, 31.0 and 35.8 after 10, 20, 40 and 80 observations; for the Matérn-1/2 kernel 22.5, 41.8, 74.2 and 126.5, growing polynomially. For EI, the naive formula gave $8.49\times10^{-3}$, $7.48\times10^{-25}$ and $1.63\times10^{-199}$ at $z=-2,-10,-30$ and exactly zero at $z=-40$ and $-10^4$, while the stable $\log h$ agreed with a 60-digit computation to six decimals at all five points, including $-808.298568$ at $z=-40$.

```python
# Bayesian-optimisation theory in numbers: the information gain that enters GP-UCB's regret bound,
# and why expected improvement must be computed in log space.
import numpy as np, math
from scipy.special import log_ndtr, erfcx
r55c_rng = np.random.default_rng(5503)
grid = np.linspace(0, 1, 801); sn2 = 0.01
kernels = {"squared exponential": lambda A, B: np.exp(-0.5 * (A[:, None] - B[None, :]) ** 2 / 0.1 ** 2),
           "Matern-1/2 (exponential)": lambda A, B: np.exp(-np.abs(A[:, None] - B[None, :]) / 0.1)}
for name, kf in kernels.items():
    Kg = kf(grid, grid); chosen, gains, var = [], [], np.diag(Kg).copy(); C = np.zeros((0, len(grid)))
    for t in range(80):                                                    # greedy maximisation of 0.5 log det(I + K_A / sn2)
        j = int(np.argmax(var)); gains.append(0.5 * np.log1p(var[j] / sn2)); chosen.append(j)
        c = (Kg[j] - C.T @ C[:, j]) / np.sqrt(var[j] + sn2); C = np.vstack([C, c]); var = var - c ** 2
    g = np.cumsum(gains)
    print(f"{name}: greedy information gain after T = 10, 20, 40, 80 observations {g[[9, 19, 39, 79]].round(1)}")
def r55_log_h(z):                                     # log(phi(z) + z Phi(z)), stable for all z (after Ament et al., 2023)
    z = np.asarray(z, float); out = np.empty_like(z); c1 = 0.5 * np.log(2 * np.pi)
    big = z > -1; out[big] = np.log(np.exp(-0.5 * z[big] ** 2 - c1) + z[big] * np.exp(log_ndtr(z[big])))
    mid = (z <= -1) & (z > -1e8)
    zm = z[mid]; out[mid] = -0.5 * zm ** 2 - c1 + np.log1p(zm * erfcx(-zm / np.sqrt(2)) * np.sqrt(np.pi / 2))
    low = z <= -1e8; out[low] = -0.5 * z[low] ** 2 - c1 - 2 * np.log(-z[low])
    return out
import mpmath
mpmath.mp.dps = 60
for z in (-2.0, -10.0, -30.0, -40.0, -1e4):
    naive = z * 0.5 * math.erfc(-z / math.sqrt(2)) + math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    exact = mpmath.log(mpmath.npdf(z) + z * mpmath.ncdf(z))
    print(f"z = {z:8.0f}: naive EI/sigma = {naive:.3e}, stable log h = {r55_log_h([z])[0]:.6f}, 60-digit reference {float(exact):.6f}")
```

### Laplace approximations in depth: the evidence and the linearised predictive

**Generalised Gauss–Newton.** For a network $f(x,\theta)$ and a likelihood $p(y\mid f)$, the Hessian of the negative log-likelihood is $\sum_iJ_i^\top\Lambda_iJ_i+\sum_i\sum_kr_{ik}\nabla^2_\theta f_k(x_i,\theta)$, where $J_i$ is the Jacobian of the outputs with respect to the parameters, $\Lambda_i$ the Hessian of the negative log-likelihood with respect to the outputs, and $r_{ik}$ the derivative of the loss with respect to output $k$ (a residual). The generalised Gauss–Newton matrix (GGN) keeps the first sum. It is positive semidefinite, it equals the Fisher information for exponential-family likelihoods with canonical links, and it is the exact Hessian of the model **linearised** at $\hat\theta$, $f_{\mathrm{lin}}(x,\theta)=f(x,\hat\theta)+J(x)(\theta-\hat\theta)$.

**The linearised predictive is exact for the linearised model.** With a Gaussian likelihood of variance $s^2$ and prior $\mathcal N(0,\alpha^{-1}I)$, the linearised model is linear-Gaussian, so its posterior is exactly $\mathcal N(\hat\theta,\Sigma)$ with $\Sigma=(\sum_iJ_i^\top J_i/s^2+\alpha I)^{-1}$, and its predictive at $x$ is Gaussian with variance $s^2+J(x)\Sigma J(x)^\top$. Equivalently, it is a GP whose kernel is the empirical neural tangent kernel at $\hat\theta$ scaled by the prior precision. Sampling $\theta\sim\mathcal N(\hat\theta,\Sigma)$ and evaluating the *nonlinear* network is a different, inconsistent procedure: $\Sigma$ is wide in directions to which the linearised outputs at the data are insensitive, and moving along them changes the nonlinear network's outputs through curvature, so the sampled functions underfit. Immer, Korzepa and Bauer (2021) showed this and recommended the linearised predictive; Foong et al. (2019) found that the linearised Laplace approximation represents "in-between" uncertainty in gaps between data clusters, which mean-field variational inference fails to do.

**The evidence and MacKay's fixed point.** The Laplace approximation also estimates the log evidence: $\log p(D)\approx\log p(D\mid\hat\theta)+\log p(\hat\theta)+\frac P2\log2\pi-\frac12\log\det(H)$ with $H$ the GGN plus prior precision. For Bayesian linear regression with features $\Phi$, noise precision $\beta$ and prior precision $\alpha$, this is exact, and setting its derivative in $\alpha$ to zero gives MacKay's (1992) fixed point. With $\lambda_i$ the eigenvalues of $\beta\Phi^\top\Phi$ and $m$ the posterior mean,

```math
\alpha=\frac{\gamma}{m^\top m},\qquad\gamma=\sum_i\frac{\lambda_i}{\lambda_i+\alpha}.
```

Each term of $\gamma$ is between 0 and 1: near 1 for directions the data determine ($\lambda_i\gg\alpha$) and near 0 for directions the prior determines. $\gamma$ is the **effective number of parameters**, and the fixed point sets the prior variance to the average squared weight over the well-determined directions. For networks, the same update applied with the GGN eigenvalues tunes weight decay without a validation set (Immer et al., 2021, Laplace Redux by Daxberger et al., 2021); in large language models, a Laplace approximation over LoRA parameters improved the calibration of fine-tuned models (Yang et al., 2024, abstract).

In the laboratory, the fixed point for a 12-parameter regression with eight weakly determined features converged to $\alpha=1.0179$ with $\gamma=8.50$, and a grid search over $\alpha$ found the evidence maximum at 1.0182. A 1,153-parameter tanh network trained on two clusters of data had a full GGN Laplace posterior computed. On held-out points inside the clusters, the negative log-likelihood was $-0.824$ for the MAP prediction with noise only, $-0.827$ for the linearised Laplace predictive and 2.572 for sampling the nonlinear network, whose predictive mean also degraded (RMSE 0.732 against 0.106). The linearised predictive standard deviation was 0.107 inside the data, 0.997 in the gap at $x=0$ and 1.248 at $x=5$; the sampled nonlinear networks gave 5.4 to 5.6 everywhere, uncertainty that no longer depends on the data.

```python
# Laplace in depth: MacKay's evidence fixed point for Bayesian linear regression, and the linearised
# Laplace predictive of a small network against sampling the nonlinear network.
import numpy as np, torch
r55d_rng = np.random.default_rng(5504)
n, d, beta = 60, 12, 1 / 0.3 ** 2
Phi = r55d_rng.normal(size=(n, d)) * np.r_[np.ones(4), 0.05 * np.ones(8)]; w_true = r55d_rng.normal(size=d) * np.r_[np.ones(4), 0.1 * np.ones(8)]
yb = Phi @ w_true + r55d_rng.normal(0, 0.3, n); lam_eig = np.linalg.eigvalsh(beta * Phi.T @ Phi)
def r55_evidence(a):
    S = np.linalg.inv(a * np.eye(d) + beta * Phi.T @ Phi); m = beta * S @ Phi.T @ yb
    E = 0.5 * beta * np.sum((yb - Phi @ m) ** 2) + 0.5 * a * m @ m
    return 0.5 * d * np.log(a) + 0.5 * n * np.log(beta) - E - 0.5 * np.linalg.slogdet(np.linalg.inv(S))[1] - 0.5 * n * np.log(2 * np.pi), m
a = 1.0
for it in range(50):
    _, m = r55_evidence(a); gamma = np.sum(lam_eig / (lam_eig + a)); a = gamma / (m @ m)
grid = np.exp(np.linspace(-6, 6, 4001)); best = grid[np.argmax([r55_evidence(g)[0] for g in grid])]
print(f"MacKay fixed point alpha = {a:.4f}, effective number of parameters gamma = {gamma:.2f} of {d}; grid maximiser of the evidence {best:.4f}")
with torch.random.fork_rng():
    torch.manual_seed(5505); torch.set_default_dtype(torch.float64)
    xt = torch.cat([torch.linspace(-3, -1, 30), torch.linspace(1, 3, 30)])[:, None]; yt = torch.sin(2 * xt) + 0.1 * torch.randn_like(xt)
    xv = torch.cat([torch.linspace(-2.95, -1.05, 200), torch.linspace(1.05, 2.95, 200)])[:, None]; yv = torch.sin(2 * xv) + 0.1 * torch.randn_like(xv)
    net = torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
    params = {k: v.detach() for k, v in net.named_parameters()}; names = list(params); shapes = [params[k].shape for k in names]
    theta = torch.cat([params[k].flatten() for k in names]).requires_grad_(True); prior_prec, s2 = 1.0, 0.1 ** 2
    def r55_f(th, x):
        out, i, ps = x, 0, []
        for sh in shapes: k = int(np.prod(sh)); ps.append(th[i:i + k].view(sh)); i += k
        h = torch.tanh(out @ ps[0].T + ps[1]); h = torch.tanh(h @ ps[2].T + ps[3]); return (h @ ps[4].T + ps[5])[:, 0]
    opt = torch.optim.Adam([theta], 1e-2)
    for _ in range(4000):
        loss = 0.5 * ((r55_f(theta, xt) - yt[:, 0]) ** 2).sum() / s2 + 0.5 * prior_prec * (theta ** 2).sum(); opt.zero_grad(); loss.backward(); opt.step()
    th = theta.detach(); J = torch.func.jacrev(lambda t: r55_f(t, xt))(th)
    Sigma = torch.linalg.inv(J.T @ J / s2 + prior_prec * torch.eye(len(th)))
    def r55_nll(mu, var, y): return (0.5 * torch.log(2 * np.pi * var) + 0.5 * (y - mu) ** 2 / var).mean().item()
    xq = torch.tensor([[-2.0], [0.0], [5.0]]); res = {}
    for name, xx in (("validation", xv), ("queries", xq)):
        Jq = torch.func.jacrev(lambda t: r55_f(t, xx))(th); f0 = r55_f(th, xx).detach()
        lin_var = (Jq @ Sigma * Jq).sum(1) + s2
        Ls = torch.linalg.cholesky(Sigma); samp = torch.stack([r55_f(th + Ls @ torch.randn(len(th)), xx).detach() for _ in range(300)])
        res[name] = (f0, lin_var, samp.mean(0), samp.var(0) + s2)
    f0, lv, sm, sv = res["validation"]
    print(f"{len(th)} parameters; validation NLL: MAP with noise only {r55_nll(f0, torch.full_like(f0, s2), yv[:, 0]):.3f}, linearised Laplace {r55_nll(f0, lv, yv[:, 0]):.3f}, sampled nonlinear network {r55_nll(sm, sv, yv[:, 0]):.3f}")
    print(f"validation RMSE of the predictive mean: MAP / linearised {torch.sqrt(((f0 - yv[:, 0]) ** 2).mean()).item():.3f}, sampled nonlinear {torch.sqrt(((sm - yv[:, 0]) ** 2).mean()).item():.3f}")
    f0, lv, sm, sv = res["queries"]
    print(f"predictive std at x = -2 (data), 0 (gap), 5 (far): linearised {torch.sqrt(lv).numpy().round(3)}, sampled nonlinear {torch.sqrt(sv).numpy().round(3)}")
    torch.set_default_dtype(torch.float32)
```

### Variational inference for networks: known failures and the 2024 revision

Mean-field Gaussian variational inference (Bayes by backprop) optimises $\mathbb E_q[\log p(D\mid\theta)]-\mathrm{KL}(q\Vert p)$, and three failure mechanisms are now understood. First, **under-dispersion** in correlated directions, derived exactly in the bivariate Gaussian example above: the reverse KL penalises mass where the posterior has little, so a factorised $q$ shrinks to the conditional variances. Second, **over-pruning** (Trippe and Turner, 2018): the KL term charges every unit for departing from the prior, so a mean-field posterior often switches whole hidden units off, fitting with fewer effective units than the architecture has. Third, **ignoring the data at large width**: Coker et al. (2022) prove that for fully connected networks with odd activations and a homoscedastic Gaussian likelihood, the optimal mean-field posterior predictive converges to the prior predictive as width grows, and that the conclusion fails for activations that are not odd; their bounds are too loose for standard widths, so the theorem explains a tendency rather than predicting a given network. In addition, Foong et al. (2019) document that mean-field VI fails to give calibrated uncertainty between separated regions of data.

The picture changed in practice with **IVON** (Shen et al., 2024), a natural-gradient variational method whose cost is close to Adam's. The authors report that it matches or outperforms Adam when training GPT-2 and ResNets from scratch, with better predictive uncertainty, and that it improves fine-tuning and model merging of language models. The difference from Bayes by backprop is the optimiser: an online Newton-type update of a diagonal Gaussian whose variance is tied to a running estimate of the Hessian diagonal, rather than plain stochastic gradients on a reparameterised ELBO. Whether its advantages hold across tasks is being tested; the claims here are read from the abstract.

### Stochastic-gradient MCMC and its bias

Langevin dynamics $d\theta=-\nabla U(\theta)\thinspace dt+\sqrt2\thinspace dW_t$ has the stationary density $\propto e^{-U}$, by the Fokker–Planck equation. SGLD (Welling and Teh, 2011) discretises it with step $h$ and a minibatch gradient: $\theta'=\theta-h\widehat{\nabla U}(\theta)+\sqrt{2h}\thinspace\xi$. Neither approximation is corrected by a Metropolis step, because evaluating the acceptance ratio needs the full-data likelihood, so the chain is biased. The bias is explicit for a Gaussian target. With $U(x)=x^2/2$ and a gradient estimate $x+\eta$ where $\mathrm{Var}(\eta)=s^2$, the update is the autoregression $x'=(1-h)x-h\eta+\sqrt{2h}\thinspace\xi$, whose stationary variance $v$ satisfies $v=(1-h)^2v+h^2s^2+2h$, so

```math
v=\frac{1+hs^2/2}{1-h/2}.
```

The discretisation inflates the variance by $1/(1-h/2)$, and the minibatch noise adds $hs^2/2$, which is not negligible when $s^2$ is large; because minibatch-gradient noise scales with the dataset size, it can dominate the injected noise. Welling and Teh prescribe decreasing step sizes with $\sum h_t=\infty$ and $\sum h_t^2< \infty$, under which the bias vanishes asymptotically but mixing slows. SGHMC adds momentum and a friction term to compensate for gradient noise, and cyclical step-size schedules (Zhang et al., 2020) alternate exploration of new modes with sampling inside them. Izmailov et al. (2021) used full-batch HMC on modern architectures as a reference and report that SG-MCMC and deep ensembles give predictive distributions distinct from HMC's.

In the laboratory, 40,000 chains of 1,500 steps on $\mathcal N(0,1)$ gave stationary variances of 1.017, 1.059 and 1.343 with exact gradients at $h=0.01$, 0.1 and 0.5 (predicted 1.005, 1.053 and 1.333), and 1.028, 1.259 and 2.666 with gradient-noise variance 4 (predicted 1.025, 1.263 and 2.667). The differences are within a few standard errors of the variance estimates (about 0.007 to 0.02).

```python
# Stochastic-gradient Langevin dynamics on N(0, 1): the stationary variance is 1/(1 - h/2) for exact gradients
# and (1 + h s^2/2)/(1 - h/2) when the gradient carries noise of variance s^2.
import numpy as np
r55e_rng = np.random.default_rng(5506)
chains, steps = 40000, 1500
for h in (0.01, 0.1, 0.5):
    for s2 in (0.0, 4.0):
        x = r55e_rng.normal(size=chains)
        for _ in range(steps):
            grad = x + np.sqrt(s2) * r55e_rng.normal(size=chains)            # U(x) = x^2/2; minibatch noise on the gradient
            x = x - h * grad + np.sqrt(2 * h) * r55e_rng.normal(size=chains)
        print(f"step {h:4.2f}, gradient-noise variance {s2:3.1f}: sample variance {x.var():.3f}, predicted {(1 + h * s2 / 2) / (1 - h / 2):.3f} (target 1)")
```

### Cold posteriors, priors and ensembles in function space

Wenzel et al. (2020) found that tempered posteriors $p(\theta\mid D)^{1/T}$ with $T<1$ predicted better than the Bayes posterior ($T=1$) for standard networks and Gaussian priors, Their benchmark result concerns finite datasets and prediction metrics. Under the assumed data-generating model, the ordinary posterior predictive minimizes expected logarithmic loss. For true predictive density $p$ and a rival $q$, the excess expected loss is $\mathbb E_p[\log p(Y)-\log q(Y)]$, the nonnegative KL divergence. A rival can still score better on a particular test set or under another decision rule. Three explanations have been tested. **Data augmentation**: augmented copies of each image are not independent observations, so the likelihood of an augmented dataset counts each image several times in an unprincipled way; Izmailov et al. (2021), with full-batch HMC, found little evidence for a cold-posterior effect without augmentation and attributed it largely to augmentation. **Dataset curation**: benchmark labels were kept only when annotators agreed, which Aitchison (2021) models as a likelihood raised to a power, equivalent to a cold posterior. **Prior misspecification**: Fortuin et al. (2022) found that isotropic Gaussian priors misdescribe the weights of trained networks (which are heavy-tailed and correlated) and that better priors reduce the effect in some architectures. A repeatable advantage in held-out log score is reason to check how the likelihood represents the data collection process and what the prior puts mass on.

**Ensembles as model averaging.** Deep ensembles approximate Bayesian model averaging by a sum over a few modes, each with a point mass (Wilson and Izmailov, 2020). They capture between-mode diversity, which local approximations cannot, and miss within-mode spread, which is why MultiSWAG combines the two. He, Lakshminarayanan and Teh (2020) showed that adding to each member a randomised, untrainable function drawn from the right distribution makes the infinite-width ensemble an exact posterior sample of the NTK-GP, so "ensemble or Bayesian" is a question of how members are initialised and regularised. Papamarkou et al. (2024) argue, in a position paper, that Bayesian deep learning is needed for large-scale AI and list its open problems, chief among them scalable inference with priors that mean something in function space.

### Amortised inference: prior-fitted networks

A **prior-fitted network** (PFN; Müller et al., 2022) is trained only on synthetic datasets drawn from a prior over data-generating processes. For each simulated dataset $D_n$ and held-out point $(x,y)$, the network receives $D_n$ and $x$ and outputs a predictive distribution $q(y\mid x,D_n)$, trained to minimise the expected log loss $\mathbb E_{\text{prior}}[-\log q(y\mid x,D_n)]$. Since

```math
\mathbb E\big[-\log q(y\mid x,D_n)\big]=\mathbb E\big[\mathrm{KL}\big(p(y\mid x,D_n)\Vert q(y\mid x,D_n)\big)\big]+\mathbb E\big[H(p(y\mid x,D_n))\big],
```

where $p(y\mid x,D_n)$ is the Bayesian posterior predictive under that prior, the minimiser over unrestricted $q$ is the posterior predictive itself. The network learns to perform Bayesian inference for the prior it was trained on, amortised over datasets, and a new dataset costs one forward pass. TabPFN (Hollmann et al., 2025) applies this to small tabular classification and regression problems with a prior built from random structural causal models; PFNs4BO (Müller et al., 2023) uses a PFN as the surrogate in Bayesian optimisation. Nagler (2023) analyses PFNs as pre-tuned predictors and shows that their variance vanishes when sensitivity to individual samples does, while their bias vanishes only if they localise around the test point, which the Transformer architecture does not ensure. The obvious limit is the prior: a PFN reports the posterior of its training prior even when the data come from elsewhere.

In the laboratory, a small network is trained only on coin-flip datasets with a uniform prior on the bias and up to 20 flips, and its inputs are the counts. Its prediction for the next flip matched Laplace's rule $(k+1)/(n+2)$ to a maximum error of 0.0242 (mean 0.0105) over all 231 count pairs; for 3 heads in 4 flips it predicted 0.662 against 0.667, not the plug-in 0.75. On data from a Beta(8,2) prior, its log loss was 0.5168 against 0.4812 for the correct Bayesian predictive, and with no flips it predicted 0.488, the mean of its training prior, instead of 0.8.

```python
# A prior-fitted network in miniature: a network trained only on datasets simulated from a prior learns the
# posterior predictive of that prior (here Laplace's rule (k+1)/(n+2) for a uniform prior on a coin's bias).
import numpy as np, torch
with torch.random.fork_rng():
    g = torch.Generator().manual_seed(5507); torch.manual_seed(5507)
    net = torch.nn.Sequential(torch.nn.Linear(2, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), 3e-3); N = 20
    def r55_simulate(B, prior="uniform"):
        th = torch.rand(B, generator=g) if prior == "uniform" else torch.distributions.Beta(8.0, 2.0).sample((B,))
        n = torch.randint(0, N + 1, (B,), generator=g).float(); k = torch.binomial(n, th, generator=g)
        nxt = (torch.rand(B, generator=g) < th).float(); return torch.stack([k / N, n / N], 1), nxt, k, n
    for step in range(3000):
        X, yn, _, _ = r55_simulate(4096); loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X)[:, 0], yn)
        opt.zero_grad(); loss.backward(); opt.step()
    kk, nn_ = torch.meshgrid(torch.arange(N + 1.0), torch.arange(N + 1.0), indexing="ij"); valid = kk <= nn_
    with torch.no_grad(): pred = torch.sigmoid(net(torch.stack([kk[valid] / N, nn_[valid] / N], 1))[:, 0])
    laplace = (kk[valid] + 1) / (nn_[valid] + 2)
    print(f"max |network - (k+1)/(n+2)| over all {int(valid.sum())} (k, n) pairs: {(pred - laplace).abs().max().item():.4f}; mean {(pred - laplace).abs().mean().item():.4f}")
    i = ((kk[valid] == 3) & (nn_[valid] == 4)).nonzero()[0, 0]
    print(f"k = 3 of n = 4: network {pred[i].item():.3f}, Laplace's rule {laplace[i].item():.3f}, plug-in estimate k/n {3 / 4:.3f}")
    X, yn, k, n = r55_simulate(200000, prior="beta(8,2)")                 # test data from a different prior
    with torch.no_grad(): pnet = torch.sigmoid(net(X)[:, 0])
    pbayes = (k + 8) / (n + 10)
    nll = lambda p: torch.nn.functional.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), yn).item()
    print(f"datasets from a Beta(8,2) prior: log loss of the network {nll(pnet):.4f}, of the correct Bayes predictive {nll(pbayes):.4f}; at n = 0 the network predicts {pnet[n == 0].mean().item():.3f} (prior mean 0.8)")
```

## Implementation laboratory

```python
import numpy as np, torch, torch.nn as nn, math
from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
rng = np.random.default_rng(0); torch.manual_seed(0)

# 1. GP regression via Cholesky, marginal likelihood optimization, compared with scikit-learn.
def rbf(A, B, ell, s2): d = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1); return s2 * np.exp(-0.5 * d / ell ** 2)
def gp_fit_predict(X, y, Xs, ell, s2, sn2):
    K = rbf(X, X, ell, s2) + (sn2 + 1e-10) * np.eye(len(X)); L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y)); Ks = rbf(X, Xs, ell, s2)
    v = np.linalg.solve(L, Ks); mu = Ks.T @ alpha; var = s2 - (v ** 2).sum(0)
    lml = -0.5 * y @ alpha - np.log(np.diag(L)).sum() - 0.5 * len(X) * np.log(2 * np.pi)
    return mu, var, lml
X = rng.uniform(-3, 3, (25, 1)); y = np.sin(2 * X[:, 0]) + 0.2 * rng.normal(size=25)
neg_lml = lambda p: -gp_fit_predict(X, y, X[:1], *np.exp(p))[2]
best = min((minimize(neg_lml, x0, method="L-BFGS-B") for x0 in np.log([[1, 1, 0.1], [0.2, 1, 0.5], [3, 1, 0.01]])), key=lambda r: r.fun)
ell, s2, sn2 = np.exp(best.x)
sk = GaussianProcessRegressor(ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(0.1), n_restarts_optimizer=5, random_state=0).fit(X, y)
Xs = np.linspace(-6, 6, 7)[:, None]; mu, var, lml = gp_fit_predict(X, y, Xs, ell, s2, sn2)
mu_sk, sd_sk = sk.predict(Xs, return_std=True)
print(f"ours: ell={ell:.3f}, s2={s2:.3f}, noise={sn2:.4f}, log ML {lml:.4f} | sklearn log ML {sk.log_marginal_likelihood_value_:.4f}")
print("posterior mean max diff vs sklearn:", np.abs(mu - mu_sk).max().round(5), "| std (latent) at x = -6..6:", np.sqrt(np.maximum(var, 0)).round(3))

# 2. Bayesian optimization with expected improvement vs random search on a 1D multimodal function.
f = lambda x: np.sin(3 * x) + 0.3 * (x - 0.7) ** 2 + 0.1 * np.cos(11 * x)
grid = np.linspace(-3, 3, 2001)[:, None]; fmin = f(grid[:, 0]).min()
def ei(mu, sd, best): z = (best - mu) / sd; return (best - mu) * norm.cdf(z) + sd * norm.pdf(z)
bo_gap, rs_gap = [], []
for seed in range(20):
    r = np.random.default_rng(seed); Xo = r.uniform(-3, 3, (3, 1)); yo = f(Xo[:, 0])
    for it in range(12):
        ym, ys = yo.mean(), yo.std() + 1e-9
        mu, var, _ = gp_fit_predict(Xo, (yo - ym) / ys, grid, 0.5, 1.0, 1e-4)
        a = ei(mu, np.sqrt(np.maximum(var, 1e-12)), ((yo - ym) / ys).min())
        xn = grid[np.argmax(a)]; Xo = np.vstack([Xo, xn]); yo = np.append(yo, f(xn[0]))
    bo_gap.append(yo.min() - fmin)
    rs_gap.append(f(r.uniform(-3, 3, 15)).min() - fmin)
print(f"after 15 evaluations, gap to global minimum: BO-EI median {np.median(bo_gap):.4f}, random search median {np.median(rs_gap):.4f}")

# 3. Laplace approximation vs MCMC for Bayesian logistic regression (2 parameters).
n = 40; Xl = np.c_[np.ones(n), rng.normal(size=n)]; wt = np.array([-0.5, 2.0]); yl = (rng.random(n) < 1 / (1 + np.exp(-Xl @ wt))).astype(float)
prior_prec = 1.0
def nlp(w): z = Xl @ w; return np.sum(np.logaddexp(0, z) - yl * z) + 0.5 * prior_prec * w @ w
w_map = minimize(nlp, np.zeros(2)).x; p = 1 / (1 + np.exp(-Xl @ w_map))
H = Xl.T @ (Xl * (p * (1 - p))[:, None]) + prior_prec * np.eye(2); cov_lap = np.linalg.inv(H)
samples, w, cur = [], w_map.copy(), -nlp(w_map)
for it in range(60_000):                                                            # random-walk Metropolis
    prop = w + 0.35 * rng.normal(size=2); lp = -nlp(prop)
    if np.log(rng.random()) < lp - cur: w, cur = prop, lp
    if it > 5000 and it % 5 == 0: samples.append(w.copy())
S = np.array(samples)
print("posterior mean  Laplace", w_map.round(3), " MCMC", S.mean(0).round(3))
print("posterior sd    Laplace", np.sqrt(np.diag(cov_lap)).round(3), " MCMC", S.std(0).round(3))

# 4. Epistemic uncertainty away from data: single net vs deep ensemble vs MC dropout (1D regression).
xt = torch.cat([torch.linspace(-3, -1, 40), torch.linspace(1, 3, 40)])[:, None]; yt = torch.sin(2 * xt) + 0.1 * torch.randn_like(xt)
def make(p=0.0): return nn.Sequential(nn.Linear(1, 128), nn.ReLU(), nn.Dropout(p), nn.Linear(128, 128), nn.ReLU(), nn.Dropout(p), nn.Linear(128, 1))
def train(m, seed):
    torch.manual_seed(seed); [nn.init.normal_(q, 0, 0.5) if q.dim() > 1 else nn.init.zeros_(q) for q in m.parameters()]
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    for _ in range(1500): loss = ((m(xt) - yt) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return m
xq = torch.tensor([[-2.0], [0.0], [5.0]])                                           # in-data, gap, far
ens = [train(make(), s) for s in range(5)]
with torch.no_grad(): P = torch.stack([m(xq) for m in ens])[..., 0]
drop = train(make(0.1), 0); drop.train()
with torch.no_grad(): D = torch.stack([drop(xq) for _ in range(200)])[..., 0]
print("ensemble std at x = -2 (data), 0 (gap), 5 (far):", P.std(0).numpy().round(3))
print("MC dropout std at the same points:             ", D.std(0).numpy().round(3))

# 5. Decomposition of predictive entropy for a 2-class ensemble: agreement vs disagreement.
def H(p): p = np.clip(p, 1e-12, 1); return -(p * np.log(p)).sum(-1)
agree = np.array([[0.5, 0.5]] * 5); disagree = np.array([[0.99, 0.01], [0.01, 0.99]] * 2 + [[0.5, 0.5]])
for name, Pm in (("members all say 50/50", agree), ("confident members disagree", disagree)):
    tot = H(Pm.mean(0)); ale = H(Pm).mean(); print(f"{name}: total {tot:.3f} = aleatoric {ale:.3f} + epistemic {tot - ale:.3f}")
print(f"cost-sensitive threshold for c_FP=1, c_FN=9: predict positive when p > {1 / (1 + 9):.2f}")
```

**Measured results.** On 25 noisy samples of $\sin2x$, maximizing the marginal likelihood from three starting points gave length scale 0.757, signal variance 0.737, and noise variance 0.0346, with log marginal likelihood $-8.3096$. That equals scikit-learn's optimum, and the posterior means agreed to printed precision. The latent posterior standard deviation was 0.09 to 0.14 inside the data range $[-3,3]$ and returned to the prior value $\sqrt{0.737}=0.858$ at $x=\pm6$. Over 20 random seeds on a multimodal 1D function, Bayesian optimization with expected improvement reached a median gap of 0.0008 to the global minimum after 15 evaluations, against 0.249 for random search. For Bayesian logistic regression with 40 points, the Laplace approximation's standard deviations (0.416 and 0.534) matched random-walk Metropolis (0.419 and 0.535). The Laplace mean is the MAP estimate $(-0.764, 2.068)$, which differs from the MCMC posterior mean $(-0.798, 2.198)$ because the posterior is skewed, a limitation of any Gaussian approximation centred at the mode. On 1D regression with a gap in the data between $-1$ and $1$, a five-member ensemble's standard deviation was 0.11 at a training location, 1.06 in the gap, and 1.75 at $x=5$, far outside the data. MC dropout ($p=0.1$) gave 0.13, 0.65, and 0.55. Its uncertainty rose in the gap but did not grow further away, consistent with the reports above that dropout underestimates epistemic uncertainty. The entropy decomposition gave zero epistemic uncertainty when all members predicted 50/50 and 0.51 of the 0.69 nats when confident members disagreed.

## Interview questions with model answers

**"What is the difference between aleatoric and epistemic uncertainty, and how do you estimate each?"** Aleatoric is noise inherent in the data, estimated by predicting a variance or the entropy of each model's output. Epistemic is uncertainty about the model, estimated by disagreement across posterior samples or ensemble members, which is the mutual information between prediction and parameters.

**"Derive the GP posterior mean and variance."** Write the joint Gaussian of training targets and the test value and condition: $\mu_\ast=k_\ast^\top(K+\sigma^2I)^{-1}y$ and $\sigma_\ast^2=k_{\ast\ast}-k_\ast^\top(K+\sigma^2I)^{-1}k_\ast$. Compute both with a Cholesky factorization.

**"How are GP hyperparameters learned, and why does this avoid overfitting?"** By maximizing the log marginal likelihood. Its data-fit term is balanced by the log determinant, which penalizes kernels that could explain many datasets.

**"Derive expected improvement."** Integrate the improvement $f^\ast-f$ over the Gaussian posterior below $f^\ast$: $(f^\ast-\mu)\Phi(z)+\sigma\varphi(z)$ with $z=(f^\ast-\mu)/\sigma$.

**"Deep ensembles or MC dropout?"** Ensembles cost more but capture multiple modes and are usually better calibrated and more reliable under shift. MC dropout is cheap but its uncertainty depends on the dropout rate and is often too small.

**"Is a calibrated model a model with good uncertainty?"** Not necessarily. Calibration is an average property. Useful uncertainty must also rank individual inputs by their risk of error and hold under distribution shift.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Bayesian questions in interviews usually ask for a derivation in the linear-Gaussian case, where everything is exact, and then for what survives in deep networks.

**Q1 (math). "Derive the predictive variance of Bayesian linear regression and separate its two parts."** With prior $w\sim\mathcal{N}(0,\alpha^{-1}I)$ and likelihood $y=w^\top x+\varepsilon$, $\varepsilon\sim\mathcal{N}(0,\sigma^2)$, the posterior is Gaussian with covariance $\Sigma=(\alpha I+\sigma^{-2}X^\top X)^{-1}$ and mean $\mu=\sigma^{-2}\Sigma X^\top y$. For a new input $x_\ast$, the predictive distribution of $y_\ast$ is Gaussian with mean $\mu^\top x_\ast$ and variance $\sigma^2+x_\ast^\top\Sigma x_\ast$. The first term is aleatoric, the noise in the observations, which no amount of data removes; the second is epistemic, uncertainty about $w$, which shrinks as data accumulate in the direction of $x_\ast$ (roughly like $1/n$ for inputs similar to the training data) and is much larger for inputs far from the data: in the linear model it grows with the squared distance from the data in the directions of $\Sigma$'s largest eigenvalues, and it is unbounded in directions the data never explored. This decomposition is the template for uncertainty in deep models: ensembles and approximate posteriors try to estimate the second term, while a heteroscedastic output head estimates the first (Chapter 3, Q9). In the laboratory, with inputs drawn from $[-1,1]^2$, the epistemic variance at $(0.5,0.5)$ falls from $0.039$ to $0.0008$ as $n$ grows from 5 to 500, while at the extrapolated input $(10,-10)$ it falls from $67$ to $0.29$, still larger than the noise variance $0.25$.

**Q2 (math). "Decompose the Gaussian-process log marginal likelihood and explain why maximizing it does not simply overfit."** For targets $y$ with kernel matrix $K_\theta$ and noise $\sigma^2$, with $K_y=K_\theta+\sigma^2I$, $\log p(y\mid\theta)=-\tfrac12y^\top K_y^{-1}y-\tfrac12\log\det K_y-\tfrac n2\log2\pi$. The first term rewards fitting the data; the second penalizes complexity, since a flexible kernel (short length scale) spreads prior probability over many possible functions and has a larger determinant, so it pays a price for being able to explain anything. Maximizing their sum trades fit against complexity automatically, the "Bayesian Occam's razor," which is why GP hyperparameters can be fitted on the training data without a validation set. It does not make overfitting impossible: with many hyperparameters (for example one length scale per input dimension in high dimensions) or few data points, the marginal likelihood itself can be overfitted, and its optimization has local optima, such as a short-length-scale, low-noise solution against a long-length-scale, high-noise one. In the laboratory, for 30 noisy samples of a sine, the length scale $0.05$ fits best but pays the largest complexity penalty, the length scale $5$ cannot fit the data at all, and the log marginal likelihood is highest at the intermediate $0.5$.

**Q3 (math). "Derive the closed form of expected improvement."** For minimization with best observed value $f^\ast$ and a Gaussian posterior $f(x)\sim\mathcal{N}(\mu,s^2)$ at a candidate $x$, the improvement is $\max(0,f^\ast-f(x))$. With $z=(f^\ast-\mu)/s$, $\mathrm{EI}=\int_{-\infty}^{f^\ast}(f^\ast-f)\thinspace\mathcal{N}(f;\mu,s^2)\thinspace df=(f^\ast-\mu)\Phi(z)+s\thinspace\varphi(z)$, where $\Phi$ and $\varphi$ are the standard normal CDF and density. The first term rewards a low predicted mean (exploitation), the second rewards high uncertainty (exploration). EI is zero only where $s=0$. Practical issues: EI becomes numerically tiny far from the incumbent, which makes its optimization hard (log-EI formulations fix this); it is myopic, considering one step; and for parallel evaluations one needs batch variants (q-EI estimated by Monte Carlo, or fantasized observations). The laboratory checks the closed form against Monte Carlo.

**Q4 (depth). "Why are deep ensembles often better calibrated than single Bayesian approximations?"** Deep ensembles train several networks from different random initializations (and data orderings) and average their predictions (Lakshminarayanan et al., 2017). Because neural network loss landscapes have many distinct good solutions, different initializations land in different modes that make different errors, especially away from the training data, so disagreement between members is a useful signal of epistemic uncertainty. Variational methods with mean-field Gaussians and MC dropout explore the neighbourhood of a single mode and tend to underestimate uncertainty (Chapter 48, Q4). Fort et al. (2019) found that functions from different initializations are more diverse than samples around one solution. Ensembles cost $M$ times as much in training and inference; cheaper variants include snapshot ensembles, batch ensembles with shared weights, and last-layer Laplace approximations. Ensembles improve calibration under moderate distribution shift but do not guarantee correct uncertainty far from the data.

**Q5 (depth). "What is the cold-posterior effect, and why does it matter?"** Wenzel et al. (2020) found that for deep networks with standard Gaussian priors, sampling from the Bayes posterior $p(\theta\mid D)\propto p(D\mid\theta)p(\theta)$ with accurate MCMC gave worse predictive performance than a "cold" posterior $p(\theta\mid D)^{1/T}$ with temperature $T<1$, which concentrates the posterior more than Bayes' rule prescribes. If the model and prior were correct, the Bayes posterior would be optimal, so the effect points to misspecification. Explanations proposed include poor priors over weights (isotropic Gaussians induce unreasonable priors over functions), data augmentation, which effectively counts each example several times and so is equivalent to a sharper likelihood, and curated datasets with less label noise than the likelihood assumes (Aitchison, 2021). Izmailov et al. (2021) found that without augmentation the effect largely disappears. The practical lesson is that "Bayesian" deep learning depends heavily on choices that the Bayesian derivation treats as given.

**Q6 (depth). "When is Bayesian optimization the right tool for hyperparameter tuning, and when is it not?"** It suits expensive evaluations of a moderately low-dimensional, continuous, and smooth objective: up to about 20 hyperparameters, where each trial takes hours, a GP surrogate with an acquisition function can find good settings in tens to a few hundred trials. It suits less well high-dimensional spaces, many categorical or conditional hyperparameters (tree-structured Parzen estimators handle these better), very noisy objectives, and settings where many trials can run in parallel cheaply, where random search or evolutionary methods with early stopping (Hyperband, ASHA) are hard to beat for the same wall-clock time. Multi-fidelity methods combine both ideas, using cheap low-fidelity evaluations (short training runs, small subsets) to prune poor configurations. Whatever the method, seeds and the final evaluation must be separated from the tuning loop (Chapter 12, Q11).

```python
# Checks for the interview answers of this section.
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)

# Q1: Bayesian linear regression: epistemic variance shrinks with n in-distribution, stays large when extrapolating.
alpha, s2, d = 1.0, 0.25, 2; w_true = np.array([1.0, -0.5])
x_in = np.array([0.5, 0.5]); x_out = np.array([10.0, -10.0])
for n in (5, 50, 500):
    X = rng.uniform(-1, 1, (n, d)); Sigma = np.linalg.inv(alpha * np.eye(d) + X.T @ X / s2)
    print(f"Q1 n={n:>3}: epistemic in-distribution {x_in @ Sigma @ x_in:.4f}, extrapolated {x_out @ Sigma @ x_out:.3f}, aleatoric {s2}")

# Q2: GP marginal likelihood decomposition across length scales.
x = np.sort(rng.uniform(0, 5, 30)); y = np.sin(2 * x) + 0.1 * rng.standard_normal(30)
for ell in (0.05, 0.5, 5.0):
    K = np.exp(-(x[:, None] - x[None]) ** 2 / (2 * ell ** 2)) + 0.01 * np.eye(30); L = np.linalg.cholesky(K)
    alpha_ = np.linalg.solve(L.T, np.linalg.solve(L, y)); fit = -0.5 * y @ alpha_; comp = -np.sum(np.log(np.diag(L)))
    print(f"Q2 length scale {ell}: data-fit {fit:8.2f}, complexity {comp:8.2f}, log ML {fit + comp - 15 * np.log(2 * np.pi):8.2f}")

# Q3: expected improvement closed form vs Monte Carlo.
fstar, mu, s = 1.0, 1.3, 0.5; z = (fstar - mu) / s
ei = (fstar - mu) * stats.norm.cdf(z) + s * stats.norm.pdf(z); mc = np.mean(np.maximum(0, fstar - rng.normal(mu, s, 2_000_000)))
print(f"Q3 EI closed form {ei:.5f}, Monte Carlo {mc:.5f}")
```

**Q7 (math). "What does the GP posterior standard deviation guarantee if the true function is not a sample from the prior?"** If the function lies in the kernel's RKHS with norm $\lVert f\rVert_{\mathcal H}$, then with noise-free data $\lvert f(x)-\mu(x)\rvert\le\lVert f\rVert_{\mathcal H}\sigma(x)$ for every $x$: the interpolation error is the inner product of $f$ with the residual $k(\cdot,x)-\sum_ic_i(x)k(\cdot,x_i)$, whose RKHS norm is exactly $\sigma(x)$, and Cauchy–Schwarz finishes the proof. The bound is tight (the residual function itself attains it; the laboratory measured a ratio of 1.000000) and becomes $\mu\pm\beta\sigma$ with an inflated $\beta$ under noise. A follow-up asks about the gap between pictures: GP samples are not in the RKHS, and the norm bound is unknown, so the frequentist statement fixes the shape of the uncertainty but not its scale.

**Q8 (depth). "Your BO loop with expected improvement stops exploring after 50 evaluations in a 30-dimensional problem. What could be wrong?"** Numerically, EI $=\sigma h(z)$ with $h(z)\approx\varphi(z)/z^2$ underflows for $z$ below about $-38$ and has vanishing gradients long before, so a gradient-based acquisition optimiser started at random points sees a flat zero landscape and returns points near its starts or near the incumbent; LogEI computes $\log h$ stably (the laboratory matched a 60-digit computation at $z=-40$ where naive EI was exactly zero). Statistically, length-scale priors that do not scale with dimension make the GP prior too complex for 50 points, so the model is either over-confident or uninformative; scaling the prior with $\sqrt d$, trust regions (TuRBO) or sparse axis-aligned priors (SAASBO) address it. Also check the noisy-incumbent problem, input normalisation and whether batch evaluations share a stale surrogate.

**Q9 (math). "Why should you use the linearised predictive with a Laplace approximation instead of sampling weights and running the network?"** The GGN is the exact Hessian of the network linearised at the MAP, so with a Gaussian likelihood the Laplace posterior is the exact posterior of the linearised model, and its predictive is the GP with kernel $J(x)\Sigma J(x')^\top$. Sampled weights evaluated through the nonlinear network move along directions that the linearised outputs at the data ignore but the nonlinear outputs do not, so the samples underfit. In the laboratory, the linearised predictive kept the validation NLL of the MAP ($-0.827$) and expressed uncertainty in the gap (standard deviation 0.997 against 0.107 in the data), while nonlinear sampling raised the NLL to 2.572 and the RMSE from 0.106 to 0.732.

**Q10 (stats). "Is SGLD an exact sampler if you run it long enough?"** No, not with a fixed step. For $U(x)=x^2/2$ and gradient noise of variance $s^2$, its stationary variance is $(1+hs^2/2)/(1-h/2)$ instead of 1, measured to within sampling error in the laboratory (2.666 against 2.667 at $h=0.5$, $s^2=4$). Discretisation and minibatch noise both bias it, and no Metropolis correction is available without full-data likelihoods. Decreasing step sizes remove the bias asymptotically at the cost of mixing; in practice SG-MCMC is used as a cheap approximation whose bias should be measured against a reference on a small problem.

```python
# Checks for Q7 and Q10.
import numpy as np
k55q = lambda A, B: np.exp(-0.5 * (A[:, None] - B[None, :]) ** 2 / 0.2 ** 2)
X55q = np.array([0.0, 0.3, 0.7]); x55q = np.array([0.45]); K55q = k55q(X55q, X55q)
c55q = np.linalg.solve(K55q, k55q(X55q, x55q))[:, 0]
# Q7: the squared RKHS norm of k(., x) - sum_i c_i k(., x_i) equals the posterior variance at x.
w55q = np.r_[1.0, -c55q]; P55q = np.r_[x55q, X55q]
print(f"Q7 residual RKHS norm^2 {w55q @ k55q(P55q, P55q) @ w55q:.10f}, posterior variance {1 - k55q(x55q, X55q)[0] @ c55q:.10f}")
# Q10: the AR(1) recursion's stationary variance solves v = (1-h)^2 v + h^2 s^2 + 2h.
h55q, s55q = 0.3, 2.0
print(f"Q10 stationary variance {(h55q ** 2 * s55q + 2 * h55q) / (1 - (1 - h55q) ** 2):.6f}, formula {(1 + h55q * s55q / 2) / (1 - h55q / 2):.6f}")
```

## Exercises

**Exercise 55.1.** Show that the GP posterior variance cannot exceed the prior variance.

*Solution.* $\sigma_\ast^2=k_{\ast\ast}-k_\ast^\top K_y^{-1}k_\ast$, and $K_y^{-1}$ is positive definite, so the subtracted term is nonnegative.

**Exercise 55.2.** Compute EI when $\mu=f^\ast$.

*Solution.* $z=0$, so $\mathrm{EI}=0\cdot\frac12+\sigma\varphi(0)=\sigma/\sqrt{2\pi}\approx0.40\sigma$. The value comes entirely from exploration.

**Exercise 55.3.** For a Laplace approximation of logistic regression with weights $w$, write the Hessian.

*Solution.* $H=\sum_ip_i(1-p_i)x_ix_i^\top+\Sigma_0^{-1}$, with $p_i=\sigma(w_{\text{MAP}}^\top x_i)$ and prior precision $\Sigma_0^{-1}$.

**Exercise 55.4.** Five ensemble members predict class probabilities 0.9, 0.9, 0.1, 0.1, 0.5 for the positive class. Compute total, aleatoric, and epistemic entropy (in nats).

*Solution.* The mean is 0.5, so total entropy is $\log2=0.693$. Member entropies are 0.325 for 0.9 and 0.1, and 0.693 for 0.5, with mean $(4\cdot0.325+0.693)/5=0.399$. Epistemic entropy is $0.693-0.399=0.294$.

**Exercise 55.5.** Derive the collapsed Titsias bound's gap and show it is non-negative.

*Solution.* With $q(f,u)=p(f\mid u)q(u)$, $\log p(y)-\mathrm{ELBO}=\mathrm{KL}(q(f,u)\Vert p(f,u\mid y))\ge0$, because the ELBO is $\log p(y)$ minus the KL from the variational distribution to the exact posterior. Maximising over $q(u)$ gives the collapsed bound, so the remaining gap is the KL at the optimal $q(u)$, which is zero only if $p(f\mid u,y)=p(f\mid u)$, that is, when $u$ is sufficient for $f$ given the data (for example $Z=X$).

**Exercise 55.6.** Show that MacKay's update $\alpha=\gamma/m^\top m$ is the stationarity condition of the evidence of Bayesian linear regression.

*Solution.* The log evidence is $\frac d2\log\alpha+\frac n2\log\beta-E(m)-\frac12\log\det(\alpha I+B)-\frac n2\log2\pi$, with $B=\beta\Phi^\top\Phi$ and $E(m)=\frac\beta2\lVert y-\Phi m\rVert^2+\frac\alpha2m^\top m$ at the posterior mean (whose own derivative vanishes there). Differentiating in $\alpha$: $\frac d{2\alpha}-\frac12m^\top m-\frac12\sum_i\frac1{\lambda_i+\alpha}=0$, so $\alpha m^\top m=d-\sum_i\frac\alpha{\lambda_i+\alpha}=\sum_i\frac{\lambda_i}{\lambda_i+\alpha}=\gamma$.

**Exercise 55.7.** For a Gaussian truncated above at standardised point $\gamma$, verify that the entropy is $\log(\sqrt{2\pi e}\thinspace\sigma\Phi(\gamma))-\gamma\varphi(\gamma)/(2\Phi(\gamma))$, and use it to explain why MES prefers points where $\Phi(\gamma)$ is small.

*Solution.* The truncated density is $\varphi(u)/\Phi(\gamma)$ on $u< \gamma$ (in standardised units), so the entropy is $\log(\sigma\Phi(\gamma))+\mathbb E[\frac12\log2\pi+\frac{u^2}2]$, and $\mathbb E[u^2]=1-\gamma\varphi(\gamma)/\Phi(\gamma)$ for this truncation. Subtracting from the untruncated entropy $\log(\sqrt{2\pi e}\sigma)$ gives the information $\gamma\varphi(\gamma)/(2\Phi(\gamma))-\log\Phi(\gamma)$, which is large when $\Phi(\gamma)$ is small, that is, when knowing the maximum value would rule out much of the predictive mass at $x$, which happens at points that might exceed the current maximum.

**Exercise 55.8.** A PFN is trained on datasets from prior $\pi_1$ and applied to data from $\pi_2$. What does it compute, and how would you detect the mismatch?

*Solution.* It approximates the posterior predictive under $\pi_1$, whatever the data's source, because that minimises its training loss. With little data it reverts to $\pi_1$'s prior predictive (0.488 instead of 0.8 in the laboratory). Detect mismatch with posterior predictive checks of the PFN's own predictions on held-out data, by comparing its log loss with simple fitted baselines, and by checking calibration as the context size grows.

**Exercise 55.9.** Two instruments measure a function near the operating point whose uncertainty matters. The first proposed reading has variance 1 and cross covariance 0.3 with the target. The second has variance 0.5 and cross covariance 0.4. The variances include independent readout noise. Which yields a larger target variance reduction under a fixed GP?

*Solution.* The first reduces it by $0.3^2/1=0.09$. The second reduces it by $0.4^2/0.5=0.32$. The second observation carries more information about the particular target even though its own total variance is lower. For a cost-sensitive decision, compare the gain to measurement cost, and check whether the posterior's correlation structure has been validated near the operating point.

## Fundamentals and follow-up

### Posterior precision

**Fundamentals.** One Gaussian observation $y=4$ has observation variance 1. The prior on its unknown mean has mean 0 and variance 1. What is the posterior mean?

**Follow-up.** Derive the posterior variance for the same problem from the unnormalized density $\exp(-(\mu^2+(4-\mu)^2)/2)$.

### Worked solutions

**Fundamentals.** Equal variances give equal precisions, where precision is inverse variance. The posterior mean gives equal weight to prior center 0 and observation 4, yielding 2.

**Follow-up.** Expanding gives $\mu^2+(4-\mu)^2=2(\mu-2)^2+8$. The constant can be absorbed into the normalizer. Matching $-2(\mu-2)^2/2$ with the exponent $-(\mu-2)^2/(2\sigma^2)$ gives $\sigma^2=1/2$. The two quadratic penalties add their precisions.

## Further reading

Rasmussen and Williams, *Gaussian Processes for Machine Learning* (2006, free online). MacKay, "Bayesian interpolation" (1992) and *Information Theory, Inference, and Learning Algorithms* (2003). Neal, *Bayesian Learning for Neural Networks* (1996). Murphy, *Probabilistic Machine Learning: Advanced Topics* ([B04](source:B04)), chapters on GPs, BNNs, and BO. Garnett, *Bayesian Optimization* (2023). Jones, Schonlau, and Welch, "Efficient global optimization" (1998). Srinivas et al., "GP-UCB" (ICML 2010). Snoek, Larochelle, and Adams, "Practical Bayesian optimization of machine learning algorithms" (NeurIPS 2012). Titsias (2009) and Hensman, Fusi, and Lawrence (2013) on sparse GPs. Blundell et al., "Weight uncertainty in neural networks" (2015). Gal and Ghahramani, "Dropout as a Bayesian approximation" (ICML 2016). Lakshminarayanan, Pritzel, and Blundell, "Deep ensembles" (NeurIPS 2017). Maddox et al., "SWAG" (NeurIPS 2019). Ovadia et al., "Can you trust your model's uncertainty?" (NeurIPS 2019). Izmailov et al., "What are Bayesian neural network posteriors really like?" (ICML 2021). Immer et al. (2021) and Daxberger et al., "Laplace redux" (NeurIPS 2021). Liu et al., "SNGP" (NeurIPS 2020). Kendall and Gal, "What uncertainties do we need in Bayesian deep learning for computer vision?" (NeurIPS 2017). Houlsby et al., "BALD" (2011). [Algorithms for Optimization](source:B06) covers surrogate-based optimization.

For MCMC mechanisms and posterior diagnostics, use the [Stan reference manual](https://mc-stan.org/docs/reference-manual/), distinguishing invariance of a transition, adaptation during warmup and finite-run convergence diagnostics. The Gaussian HMC implementation here is a teaching reference with fixed integration length; it is not a NUTS implementation.

For the theory part: Kanagawa et al., "Gaussian processes and kernel methods: a review on connections and equivalences" ([arXiv:1807.02582](https://arxiv.org/abs/1807.02582)); Rahimi and Recht, "Random features for large-scale kernel machines" (NeurIPS 2007); Titsias, "Variational learning of inducing variables in sparse Gaussian processes" (AISTATS 2009); Hensman, Fusi and Lawrence, "Gaussian processes for big data" ([arXiv:1309.6835](https://arxiv.org/abs/1309.6835)); Burt, Rasmussen and van der Wilk, "Rates of convergence for sparse variational GP regression" ([arXiv:1903.03571](https://arxiv.org/abs/1903.03571)); Gardner et al., GPyTorch ([arXiv:1809.11165](https://arxiv.org/abs/1809.11165)); Wang et al., "Exact Gaussian processes on a million data points" ([arXiv:1903.08114](https://arxiv.org/abs/1903.08114)); Wilson et al., "Efficiently sampling functions from Gaussian process posteriors" ([arXiv:2002.09309](https://arxiv.org/abs/2002.09309)); Srinivas et al., GP-UCB ([arXiv:0912.3995](https://arxiv.org/abs/0912.3995)); Chowdhury and Gopalan, "On kernelized multi-armed bandits" ([arXiv:1704.00445](https://arxiv.org/abs/1704.00445)); Vakili, Khezeli and Picheny, "On information gain and regret bounds in Gaussian process bandits" ([arXiv:2009.06966](https://arxiv.org/abs/2009.06966)); Wang and Jegelka, max-value entropy search ([arXiv:1703.01968](https://arxiv.org/abs/1703.01968)); Balandat et al., BoTorch ([arXiv:1910.06403](https://arxiv.org/abs/1910.06403)); Ament et al., "Unexpected improvements to expected improvement" ([arXiv:2310.20708](https://arxiv.org/abs/2310.20708)); Eriksson et al., TuRBO ([arXiv:1910.01739](https://arxiv.org/abs/1910.01739)); Eriksson and Jankowiak, SAASBO ([arXiv:2103.00349](https://arxiv.org/abs/2103.00349)); Hvarfner, Hellsten and Nardi, "Vanilla Bayesian optimization performs great in high dimensions" ([arXiv:2402.02229](https://arxiv.org/abs/2402.02229)); Immer, Korzepa and Bauer, "Improving predictions of Bayesian neural nets via local linearization" ([arXiv:2008.08400](https://arxiv.org/abs/2008.08400)); Daxberger et al., "Laplace redux" ([arXiv:2106.14806](https://arxiv.org/abs/2106.14806)); Foong et al., "'In-between' uncertainty in Bayesian neural networks" ([arXiv:1906.11537](https://arxiv.org/abs/1906.11537)); Trippe and Turner, "Overpruning in variational Bayesian neural networks" ([arXiv:1801.06230](https://arxiv.org/abs/1801.06230)); Coker et al., "Wide mean-field Bayesian neural networks ignore the data" ([arXiv:2202.11670](https://arxiv.org/abs/2202.11670)); Shen et al., IVON ([arXiv:2402.17641](https://arxiv.org/abs/2402.17641)); Yang et al., Laplace-LoRA ([arXiv:2308.13111](https://arxiv.org/abs/2308.13111)); Zhang et al., cyclical SG-MCMC ([arXiv:1902.03932](https://arxiv.org/abs/1902.03932)); Izmailov et al., "What are Bayesian neural network posteriors really like?" ([arXiv:2104.14421](https://arxiv.org/abs/2104.14421)); Aitchison, "A statistical theory of cold posteriors" ([arXiv:2008.05912](https://arxiv.org/abs/2008.05912)); Fortuin et al., "Bayesian neural network priors revisited" ([arXiv:2102.06571](https://arxiv.org/abs/2102.06571)); He, Lakshminarayanan and Teh, "Bayesian deep ensembles via the neural tangent kernel" ([arXiv:2007.05864](https://arxiv.org/abs/2007.05864)); Papamarkou et al., "Position: Bayesian deep learning is needed in the age of large-scale AI" ([arXiv:2402.00809](https://arxiv.org/abs/2402.00809)); Müller et al., "Transformers can do Bayesian inference" ([arXiv:2112.10510](https://arxiv.org/abs/2112.10510)) and PFNs4BO ([arXiv:2305.17535](https://arxiv.org/abs/2305.17535)); Nagler, "Statistical foundations of prior-data fitted networks" ([arXiv:2305.11097](https://arxiv.org/abs/2305.11097)); Hollmann et al., TabPFN (Nature 2025). The 2023–2025 papers were read at the level of their abstracts.
