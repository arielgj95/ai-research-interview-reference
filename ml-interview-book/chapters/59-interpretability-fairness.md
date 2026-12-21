# Interpretability and fairness

A model that predicts well can still be unusable. A clinician may need to know why a risk score is high before acting on it. A regulator may need to verify that a credit model does not treat applicants differently because of a protected attribute. An engineer may need to find out why a model fails on a slice of inputs, and a safety researcher may want to know which internal computation produces a behaviour. This chapter treats the two disciplines that answer such questions. Interpretability asks what a model computes and which inputs, training examples, or internal components are responsible for a prediction. Fairness asks how a model's errors and decisions are distributed across groups of people, which criteria can be satisfied together, and what each intervention costs.

Both subjects are full of methods that produce plausible pictures and numbers that do not mean what they appear to mean. The chapter therefore states, for each method, what quantity it computes, which axioms or assumptions justify it, and which tests can expose it when it fails. It covers intrinsically interpretable models; global summaries such as partial dependence; Shapley values, with their axioms, the closed form for linear models, KernelSHAP and the choice of value function; LIME; gradient attributions, integrated gradients with a proof of completeness, Grad-CAM, and the sanity checks that discredited several saliency methods; influence functions, derived from the implicit function theorem, and counterfactual explanations; probing and concept vectors, with control tasks; mechanistic interpretability, including activation patching, superposition, and sparse autoencoders; and group fairness criteria, the impossibility theorems relating them (with proofs), individual and counterfactual fairness, and mitigation before, during, and after training. A theory part then covers the impossibility theorems for feature attribution and the sampling of Shapley values, what influence functions estimate in networks, probing theory and linear concept erasure, the subspace-patching illusion, the optimality of group thresholds and the equalised-odds linear programme, multicalibration, the decomposition of group disparities, delayed impact and predictive multiplicity. The laboratory computes exact Shapley values and checks KernelSHAP against them, verifies the completeness of integrated gradients and runs a randomization sanity check, compares influence-function predictions with exact leave-one-out retraining, probes a network with control tasks, reproduces superposition in a toy model and recovers its features with a sparse autoencoder, and measures fairness criteria and their trade-offs on synthetic lending data.

## What interpretability asks

**Questions, not one property.** "Interpretable" covers several distinct questions. A *global* question asks how the model behaves over the whole input distribution, for example which features matter on average or how the prediction varies with age. A *local* question asks why the model produced this output for this input. A *mechanistic* question asks which internal components implement a computation. A *data* question asks which training examples were responsible for a behaviour. Methods built for one question usually answer another one poorly.

**Intrinsic versus post hoc.** An intrinsically interpretable model has a structure a person can read: a sparse linear model, a short decision list, a shallow tree, or a generalized additive model. A post hoc method explains a trained black box from outside, by perturbing inputs, differentiating, or fitting a surrogate. Post hoc explanations are themselves models of the model, and they can be wrong about it.

**Faithfulness and plausibility.** An explanation is *faithful* if it reflects the computation the model actually performs, and *plausible* if a person finds it convincing. The two are independent. An edge detector applied to the input produces saliency maps that look plausible for any image classifier and say nothing about the classifier, as the sanity checks below show. Evaluation must therefore test faithfulness directly: does removing the features an explanation ranks highest change the output more than removing others; does the explanation change when the model's parameters are randomized; does it recover a mechanism planted on purpose?

**Explanations are not causal claims about the world.** An attribution explains the model's dependence on its inputs, not the world's. If a credit model relies on postcode, postcode is important to the model; whether postcode causes default is a different question, answerable only with the methods of Chapter 4.

## Intrinsically interpretable models

A **sparse linear or logistic model** (Chapter 7) is interpretable when the features are meaningful, few, and not strongly correlated. Each coefficient is the change in the prediction (or the log-odds) per unit change of a feature with the others held fixed. With correlated features the "others held fixed" counterfactual is unrealistic, coefficients become unstable across resamples, and their signs can flip, so standardized coefficients with bootstrap intervals are the honest report.

A **generalized additive model** (GAM) writes $g(\mathbb{E}[Y\mid x])=\beta_0+\sum_jf_j(x_j)$, with each shape function $f_j$ a spline or a boosted ensemble of shallow trees on one feature. Each $f_j$ can be plotted, and the plot is the whole effect of that feature on the model. Explainable boosting machines add a small number of pairwise terms $f_{jk}(x_j,x_k)$ selected by a statistical test. On tabular problems, GAMs are often within a small margin of gradient boosting, and for some high-stakes decisions this margin is worth paying. Rudin (2019) argued that for such decisions one should first try to build an interpretable model of competitive accuracy before explaining a black box, since a post hoc explanation that is faithful only most of the time is a weak basis for accountability.

**Decision trees and rule lists** (Chapter 9) are readable only when shallow. A depth-10 tree has up to 1,024 leaves and is no more readable than a neural network. Optimal sparse trees and certifiably optimal rule lists, found by branch and bound, trade training time for small models.

## Global summaries of a black box

**Permutation importance** (Chapter 9) shuffles one feature in the evaluation set and records the drop in a metric. It measures how much the model relies on the feature, but with correlated features it creates impossible inputs and splits the importance between the correlated partners.

**Partial dependence.** The partial dependence of $f$ on a feature subset $S$, with complement $C$, is

```math
\mathrm{PD}_S(x_S)=\mathbb{E}_{X_C}\big[f(x_S,X_C)\big]\approx\frac1n\sum_{i=1}^nf\big(x_S,x^{(i)}_C\big).
```

It averages the model over the *marginal* distribution of the other features. When $X_S$ and $X_C$ are dependent, many of the averaged points $`(x_S,x^{(i)}_C)`$ lie outside the data distribution, where the model was never trained, and the curve reports extrapolation. **Individual conditional expectation** (ICE) curves plot $`f(x_S,x^{(i)}_C)`$ for each $i$ separately. If the curves cross, the feature interacts with others, and the average hides heterogeneity. **Accumulated local effects** (ALE; Apley and Zhu, 2020) avoid extrapolation by integrating local finite differences computed only for points whose $x_S$ falls in each small interval, so the model is evaluated only near the data:

```math
\mathrm{ALE}_S(x_S)=\int_{z_0}^{x_S}\mathbb{E}\Big[\frac{\partial f(X)}{\partial x_S}\thinspace \Big\vert\thinspace X_S=z\Big]dz-\text{const}.
```

**Global surrogates** fit an interpretable model to the black box's predictions and report the fidelity (for example the $R^2$ between surrogate and model). A surrogate with fidelity 0.7 explains 70% of the variance of the model's outputs and nothing about the remaining 30%.

## Shapley values

### Definition and axioms

Shapley values come from cooperative game theory (Shapley, 1953). A game has $d$ players $N=\lbrace1,\dots,d\rbrace$ and a value function $v$ that assigns a payoff $v(S)$ to every coalition $S\subseteq N$, with $v(\emptyset)$ the payoff of no players. The task is to divide the total gain $v(N)-v(\emptyset)$ among the players. The Shapley value of player $i$ is its marginal contribution averaged over all orders in which players can join:

```math
\phi_i=\sum_{S\subseteq N\setminus\lbrace i\rbrace}\frac{\vert S\vert!\thinspace (d-\vert S\vert-1)!}{d!}\Big(v(S\cup\lbrace i\rbrace)-v(S)\Big).
```

The weight counts orderings. Of the $d!$ orderings of the players, those in which exactly the players of $S$ precede $i$ number $\vert S\vert!\thinspace (d-\vert S\vert-1)!$, since the players of $S$ can be ordered among themselves and the remaining ones after $i$ likewise. So $\phi_i$ is the expected marginal contribution of $i$ when the joining order is uniformly random.

Shapley proved that these values are the unique allocation satisfying four axioms. *Efficiency*: $\sum_i\phi_i=v(N)-v(\emptyset)$. *Symmetry*: two players whose marginal contributions are equal for every coalition receive the same value. *Dummy* (null player): a player whose marginal contribution is always zero receives zero. *Additivity*: the values for the game $v+w$ are the sums of the values for $v$ and $w$. Efficiency follows directly from the ordering view: in each ordering the marginal contributions telescope to $v(N)-v(\emptyset)$, so their average does too.

### From games to feature attributions

To explain a prediction $f(x)$, the players are the features, and $v(S)$ must say what the model predicts when only the features in $S$ are "known". This choice, not the Shapley formula, determines what the attributions mean. Two choices dominate.

The **interventional** (marginal) value function replaces the unknown features with draws from a background distribution, independently of $x_S$:

```math
v(S)=\mathbb{E}_{B}\big[f(x_S,B_{\bar S})\big],
```

estimated with a background sample. It explains the model: a feature the model does not read gets zero, by the dummy axiom, even if it is correlated with features the model does read. Its weakness is the same as partial dependence: it evaluates the model off the data distribution.

The **observational** (conditional) value function uses $v(S)=\mathbb{E}[f(X)\mid X_S=x_S]$. It stays on the data distribution, but a feature the model ignores can receive credit through its correlation with features the model uses. Chen et al. (2020) summarized the choice as being "true to the model" or "true to the data". Janzing, Minorics, and Blöbaum (2020) argued from a causal viewpoint that the interventional form is the right one for attributing a model's output. Neither is wrong, but they answer different questions, and the laboratory shows the interventional form assigning almost nothing to a feature correlated 0.9 with the most important one.

**The linear case.** For $f(x)=w^\top x+b$ with the interventional value function, $v(S)=b+\sum_{j\in S}w_jx_j+\sum_{j\notin S}w_j\mathbb{E}[B_j]$. The marginal contribution of $i$ to any coalition is $v(S\cup\lbrace i\rbrace)-v(S)=w_i(x_i-\mathbb{E}[B_i])$, the same for every $S$. Since the Shapley weights sum to 1,

```math
\phi_i=w_i\big(x_i-\mathbb{E}[B_i]\big).
```

For linear models Shapley values are the coefficient times the feature's deviation from the background mean. The laboratory confirms this to $10^{-15}$.

### Give correlated features two different games

Let $X_1=X_2$ be a fair bit. The model returns $f(x_1,x_2)=x_1$. Explain $(1,1)$, whose prediction is 1. With neither feature known, the mean prediction is $1/2$. In the marginal game, giving feature 2 alone tells the model nothing because feature 1 is still drawn from the background. In the conditional game, knowing feature 2 is 1 tells us feature 1 is 1.

| Known features | Marginal value | Conditional value |
| --- | ---: | ---: |
| Neither | $1/2$ | $1/2$ |
| Only 1 | $1$ | $1$ |
| Only 2 | $1/2$ | $1$ |
| Both | $1$ | $1$ |

For two features, average the contributions when feature 2 arrives first and when it arrives second. Its marginal-game contributions are $1/2-1/2=0$ and $1-1=0$. Its conditional-game contributions are $1-1/2=1/2$ and $1-1=0$, so it receives $1/4$. Feature 1 receives $1/2$ in the marginal game and $1/4$ in the conditional game. Both games explain the same total change, $1-1/2$. Only the meaning of revealing a feature has changed.

```python
from fractions import Fraction

for marginal, expected in ((True, (Fraction(1, 2), 0)),
                           (False, (Fraction(1, 4), Fraction(1, 4)))):
    v_empty = v_2 = Fraction(1, 2)
    v_1 = v_both = Fraction(1)
    if not marginal:
        v_2 = Fraction(1)
    phi_1 = ((v_1 - v_empty) + (v_both - v_2)) / 2
    phi_2 = ((v_2 - v_empty) + (v_both - v_1)) / 2
    assert (phi_1, phi_2) == expected
    assert phi_1 + phi_2 == v_both - v_empty
```

### Computing them

Exact computation needs $v$ on all $2^d$ coalitions, and each evaluation of the interventional $v$ costs one model call per background sample. This is affordable for $d\lesssim20$ and impossible for images.

**KernelSHAP** (Lundberg and Lee, 2017) rewrites the Shapley values as the solution of a weighted least-squares problem. Represent coalitions by binary vectors $z\in\lbrace0,1\rbrace^d$ and fit an additive model $g(z)=\phi_0+\sum_i\phi_iz_i$ to $v$ by minimizing

```math
\sum_{z}\pi(z)\big(v(z)-g(z)\big)^2,\qquad\pi(z)=\frac{d-1}{\binom{d}{\vert z\vert}\thinspace \vert z\vert\thinspace (d-\vert z\vert)},
```

subject to $g(\mathbf 0)=v(\emptyset)$ and $g(\mathbf 1)=v(N)$, which the infinite weights at $\vert z\vert=0$ and $\vert z\vert=d$ enforce. With all coalitions included, the minimizer is exactly the Shapley vector; the laboratory reproduces the exact values to $2\times10^{-8}$ from all 62 proper coalitions of $d=6$ features. In practice one samples coalitions, choosing the size with probability proportional to the total kernel weight of that size, $\binom{d}{s}\pi(s)\propto1/(s(d-s))$, and a uniform subset of that size. The estimate is then an unweighted regression on the samples. Its error shrinks roughly as one over the square root of the number of coalitions, as the laboratory measures. The kernel puts most of its mass on very small and very large coalitions, because they identify individual effects best: a coalition of one feature measures that feature's effect alone, and a coalition missing one feature measures its effect given all the others.

**TreeSHAP** (Lundberg et al., 2020) computes exact Shapley values for tree ensembles in time $O(TLD^2)$ for $T$ trees with $L$ leaves and depth $D$, by tracking, along each root-to-leaf path, the fraction of coalitions that reach the leaf. Its original "path-dependent" form uses the training-data proportions at each split as the conditional distribution, which is neither the interventional nor the exact observational value function; an interventional variant uses a background set. **DeepSHAP** approximates Shapley values for networks by propagating DeepLIFT-style multipliers, and **permutation sampling** estimates $\phi_i$ directly by averaging marginal contributions over random orderings.

**Interactions.** Shapley interaction values split $\phi_i$ into a main effect and pairwise interaction effects $\phi_{ij}$, with $\sum_j\phi_{ij}=\phi_i$. For $f(x)=x_1x_2$ with background means zero, $\phi_1=\phi_2=x_1x_2/2$: the interaction is split evenly, which is one convention among several and cannot tell the reader that the effect is an interaction.

**Limitations.** Shapley values answer "how should the gain $f(x)-\mathbb{E}f$ be divided", under a chosen value function and background. They do not say what would happen if a feature were changed, which is a counterfactual question, and they are not stable for nearly collinear features. Slack et al. (2020) showed that a model can be built to behave badly on real inputs and benignly on the off-distribution perturbations used by LIME and KernelSHAP, so that the explanations hide the bias. Attributions computed by perturbation inherit the weaknesses of the perturbation distribution.

## LIME

LIME (Ribeiro, Singh, and Guestrin, 2016) explains $f$ at $x$ by sampling perturbations $x'$ near $x$, weighting them by a proximity kernel $\pi_x(x')=\exp(-D(x,x')^2/\sigma^2)$, and fitting a sparse linear surrogate:

```math
\hat g=\arg\min_{g\in\mathcal{G}}\sum_{x'}\pi_x(x')\big(f(x')-g(x')\big)^2+\Omega(g).
```

For images, the perturbations switch superpixels on and off; for text, words. KernelSHAP is LIME with a specific kernel, loss, and regularizer, which is what gives it the Shapley axioms. LIME's explanation depends on the kernel width $\sigma$, the perturbation scheme, and the random seed, and different reasonable settings can give different top features for the same input. Its fidelity, the weighted $R^2$ of the surrogate, should be reported with the explanation.

## Gradient-based attribution

### Saliency, gradient times input, and SmoothGrad

For a differentiable model with class score $f_c$, the **saliency map** is $\vert\partial f_c/\partial x\vert$, the sensitivity of the score to each input coordinate (Simonyan et al., 2014). It measures local sensitivity, not contribution: a pixel whose value is zero contributes nothing to a linear layer, however large its gradient. **Gradient times input**, $x\odot\nabla_xf_c$, measures first-order contribution. For a ReLU network the function is piecewise linear, and on the linear piece containing $x$ one has $f_c(x)=\nabla_xf_c(x)^\top x+\beta(x)$, where $\beta(x)$ collects the bias terms of the active units, so gradient times input decomposes the output up to that bias term. **SmoothGrad** averages gradients over Gaussian perturbations of the input, $\frac1n\sum_k\nabla f_c(x+\epsilon_k)$, which reduces the visual noise caused by the discontinuous gradients of ReLU networks.

### Integrated gradients

Gradients saturate: if a feature has already pushed a sigmoid unit to its plateau, its gradient is near zero although it determined the output. Integrated gradients (Sundararajan, Taly, and Yan, 2017) accumulate gradients along a path from a baseline $x'$ (an input meant to carry no signal, such as a black image) to $x$:

```math
\mathrm{IG}_i(x)=(x_i-x'_i)\int_0^1\frac{\partial f\big(x'+\alpha(x-x')\big)}{\partial x_i}\thinspace d\alpha.
```

**Completeness.** Let $\gamma(\alpha)=x'+\alpha(x-x')$, so $\gamma'(\alpha)=x-x'$. By the chain rule, $`\frac{d}{d\alpha}f(\gamma(\alpha))=\nabla f(\gamma(\alpha))^\top(x-x')=\sum_i(x_i-x'_i)\thinspace \partial_if(\gamma(\alpha))`$. Integrating from 0 to 1 and using the fundamental theorem of calculus,

```math
\sum_i\mathrm{IG}_i(x)=\int_0^1\frac{d}{d\alpha}f(\gamma(\alpha))\thinspace d\alpha=f(x)-f(x').
```

The attributions add up to the difference between the output and the baseline output, exactly as Shapley values add up to $f(x)-\mathbb{E}f$. The pathwise output must be absolutely continuous, with the chain rule holding almost everywhere for the chosen gradients. A finite ReLU network is piecewise affine and hence absolutely continuous along a line. If the path lies on an activation boundary, state how gradients at the kink are chosen. IG also satisfies a *sensitivity* axiom (a feature that differs from the baseline and changes the output gets nonzero attribution when it is the only differing feature) and *implementation invariance* (two networks computing the same function get the same attributions, because only gradients of the function enter). Integrated gradients is the Aumann–Shapley value of the corresponding continuous game.

**Computing it.** With $m$ midpoint samples, evaluate the gradient at $x'+((k-1/2)/m)(x-x')$ for $k=1,\ldots,m$. Average those gradients and multiply coordinatewise by $x-x'$. For sufficiently smooth integrands, midpoint error is $O(m^{-2})$. Along a generic path through a ReLU network it is usually $O(m^{-1})$ when some sample intervals contain activation boundaries. Compare the sum with $f(x)-f(x')$, and compare the individual attributions after refining the grid. A small error in the sum can hide component errors that cancel.

**The baseline is part of the explanation.** Consider the score $f(x_1,x_2)=x_1x_2$ at $x=(2,3)$. From $(0,0)$, the path is $(2\alpha,3\alpha)$. The two derivative integrals are $3/2$ and $1$. Multiplying by the changes in the inputs gives attributions $(3,3)$. From $(2,0)$, the first coordinate does not change and the second derivative is constantly 2. The attributions are $(0,6)$. Both sums equal the change in output, yet the explanations answer different questions. The first is relative to having neither feature. The second asks what adding the second feature contributes after fixing the first.

Say what output is being explained too. Integrating a class logit and integrating the corresponding softmax probability generally gives different attributions. A blurred image, black image, mean embedding and actual reference example can also lead to different conclusions. A baseline can send the path through inputs that the model never encountered in training. In that case completeness still describes the score change along the chosen path. It gives no causal interpretation to the features. [Sundararajan, Taly and Yan, 2017](https://proceedings.mlr.press/v70/sundararajan17a.html).

### Grad-CAM and propagation rules

For convolutional networks, **Grad-CAM** (Selvaraju et al., 2017) computes a coarse class-localization map from the last convolutional feature maps $A^k\in\mathbb{R}^{H\times W}$. Each channel gets the weight $\alpha^c_k=\frac{1}{HW}\sum_{i,j}\partial f_c/\partial A^k_{ij}$, the spatially averaged gradient, and the map is $L^c=\mathrm{ReLU}(\sum_k\alpha^c_kA^k)$, upsampled to the image. It is class-discriminative and robust because it lives at the resolution of semantic features, but it is coarse. **Layer-wise relevance propagation** (LRP) and **DeepLIFT** propagate a relevance score backward through the network with rules that conserve it layer by layer. **Guided backpropagation** zeroes negative gradients at ReLUs in the backward pass and produces sharp images, which the next section shows to be a warning sign rather than a virtue.

### Sanity checks and faithfulness metrics

Adebayo et al. (2018) proposed two tests every attribution method should pass. In the *model randomization test*, the trained weights are replaced with random ones, layer by layer from the top. If the explanation barely changes, it does not depend on what the model learned. In the *data randomization test*, the model is trained on randomly permuted labels; an explanation that looks the same for that model does not depend on the relation between inputs and labels. Guided backpropagation and guided Grad-CAM failed both tests: their maps resemble edge detection of the input and survive complete randomization of the weights. Plain gradients and Grad-CAM passed. The laboratory runs the model randomization test on gradient times input for a digits classifier and finds that the attributions correlate more with the input itself than with anything learned.

**Deletion and insertion curves** remove (or add) features in the order an explanation ranks them and record the output. A faithful ranking makes the output drop fastest. Removing features creates inputs off the training distribution, so a drop may reflect distribution shift rather than importance. **ROAR** (remove and retrain; Hooker et al., 2019) retrains the model on data with the top-ranked features removed and measures the accuracy loss, which avoids the shift at a large computational cost. Hooker et al. found that several popular methods were no better than a random ranking under ROAR, while ensembles of attributions (SmoothGrad-squared, VarGrad) were.

**Attention is not explanation, by default.** Attention weights show where a head reads from, not how much each input token contributes to the output. Jain and Wallace (2019) found that very different attention distributions could yield the same predictions, and Wiegreffe and Pinter (2019) argued that attention can be an explanation under specific tests. Attention rollout and attention flow combine weights across layers, and gradient-weighted attention is more faithful than raw weights. In a Transformer, the value vectors, the output projections, and the MLPs all transform what attention moves (Chapter 16), so a weight is at most one factor of a contribution.

### Practice with a baseline for integrated gradients

Let $f(x_1,x_2)=3x_1-2x_2+5$. Explain the output at $x=(4,3)$ relative to the baseline $x'=(1,1)$. The two partial derivatives are 3 and $-2$ at every point along the straight path from $x'$ to $x$. The integrated-gradient attribution of a coordinate is its change along the path times the average partial derivative on that path. The attributions are $(4-1)3=9$ and $(3-1)(-2)=-4$. They sum to $5=f(4,3)-f(1,1)$. The constant in $f$ disappears because both outputs contain it. Changing the baseline to $(0,0)$ gives $(12,-6)$ and a sum of 6, which answers a different comparison.

## Explanations from data and counterfactuals

### Influence functions

Which training examples are responsible for a prediction? The exact answer for example $i$ is to retrain without it, which costs one training run per example. Influence functions (Hampel, 1974; Koh and Liang, 2017) approximate this with one Hessian solve.

Let $\hat\theta$ minimize $J(\theta)=\sum_jL(z_j,\theta)+\frac\lambda2\Vert\theta\Vert^2$, and consider upweighting example $i$ by $\epsilon$: $\hat\theta(\epsilon)=\arg\min_\theta J(\theta)+\epsilon L(z_i,\theta)$. The optimality condition is $\nabla J(\hat\theta(\epsilon))+\epsilon\nabla L(z_i,\hat\theta(\epsilon))=0$. Differentiating with respect to $\epsilon$ at $\epsilon=0$ (the implicit function theorem, valid when the Hessian $H=\nabla^2J(\hat\theta)$ is invertible) gives $H\thinspace \frac{d\hat\theta}{d\epsilon}+\nabla L(z_i,\hat\theta)=0$, so

```math
\frac{d\hat\theta}{d\epsilon}\Big\vert_{\epsilon=0}=-H^{-1}\nabla_\theta L(z_i,\hat\theta).
```

Removing example $i$ is $\epsilon=-1$, so to first order $\hat\theta_{-i}-\hat\theta\approx H^{-1}\nabla L(z_i,\hat\theta)$, and by the chain rule the change in the loss on a test point $z$ is

```math
L(z,\hat\theta_{-i})-L(z,\hat\theta)\approx\nabla_\theta L(z,\hat\theta)^\top H^{-1}\nabla_\theta L(z_i,\hat\theta).
```

A large positive value means that example $i$ helped the model on $z$ (removing it increases the loss); a negative value means it hurt, which is how influence functions find mislabelled training points. For strictly convex losses such as L2-regularized logistic regression, the approximation is accurate, and the laboratory finds a Pearson correlation of 0.93 with exact leave-one-out retraining and the same ten most influential examples.

For deep networks the assumptions fail. The loss is not convex, training does not reach a minimum, the Hessian has negative and near-zero eigenvalues, and $H^{-1}$ is replaced by a damped $(H+\mu I)^{-1}$ computed with conjugate gradients or the LiSSA series. Basu, Pope, and Feizi (2021) found the estimates fragile in deep networks, sensitive to depth, damping, and training details. Grosse et al. (2023) scaled influence estimation to large language models with an eigenvalue-corrected Kronecker-factored Hessian approximation (EK-FAC; Chapter 5), with the caveat that what is estimated is closer to the effect of a small change in the weight of an example near the final parameters than to true retraining. **TracIn** (Pruthi et al., 2020) avoids the Hessian by summing gradient dot products over training checkpoints, $\sum_t\eta_t\nabla L(z,\theta_t)^\top\nabla L(z_i,\theta_t)$, which approximates how much the training steps on $z_i$ reduced the loss on $z$. **Datamodels** fit, across many models trained on random subsets, a linear predictor of a test output from the indicator of which training examples were included, which is expensive but avoids the first-order assumptions. Data Shapley applies the Shapley value to training examples as players.

### Counterfactual explanations and recourse

A counterfactual explanation answers "what is the smallest change to $x$ that would change the decision?" Wachter, Mittelstadt, and Russell (2017) find it by solving

```math
x^{\mathrm{cf}}=\arg\min_{x'}\ \lambda\big(f(x')-y^\ast\big)^2+d(x,x'),
```

with a distance $d$ such as an $\ell_1$ norm scaled by each feature's median absolute deviation, which encourages changing few features. A counterfactual is useful to an affected person only if it is *actionable* (it changes features the person can change, not age or past history), *plausible* (it lies on the data manifold), and *causally consistent* (raising income would also change debt-to-income ratio). **Algorithmic recourse** (Ustun, Spangher, and Liu, 2019; Karimi et al., 2021) formulates these constraints explicitly, often with a causal model of the features. Recourse can also be invalidated when the model is retrained, which is an argument for robust counterfactuals.

## Representations: probes and concepts

**Probing classifiers.** A probe is a simple classifier, usually linear, trained to predict a property (part of speech, syntactic depth, object colour) from a frozen layer's activations. High probe accuracy shows that the property is decodable from the representation, not that the model uses it. Hewitt and Liang (2019) introduced **control tasks**: the same probe is trained to predict labels that are a random but consistent function of the input's identity (for example, a random label for each word type). A probe that does well on the control task is memorizing input identity, and the informative quantity is the *selectivity*, accuracy on the real task minus accuracy on the control. The laboratory shows the issue on digits. A linear probe recovers "the digit is even" from the hidden layer of a trained network with accuracy 0.948, but it also recovers random class-to-label maps with 0.928, and a randomly initialized network's hidden layer gives 0.936 and 0.904. The probe measures that digit identity is linearly decodable, which is true almost everywhere.

**Causal tests.** To show that a model *uses* a property, intervene on it. Amnesic probing and iterative nullspace projection (INLP) remove the linearly decodable direction of a property and measure the effect on the model's behaviour. Interchange interventions replace the representation of a variable with its value from another input and check whether the output changes as a hypothesized high-level causal model predicts (causal abstraction; Geiger et al., 2021).

**Concept activation vectors.** TCAV (Kim et al., 2018) tests whether a human concept matters to a class. Collect activations at layer $l$ for examples of the concept (striped images) and for random examples, and train a linear classifier between them; its unit normal $v_C$ is the concept activation vector. The conceptual sensitivity of class $k$ at input $x$ is the directional derivative of the class logit along the concept, $S_{C,k}(x)=\nabla h_{l,k}(f_l(x))^\top v_C$, where $f_l$ maps the input to layer $l$ and $h_{l,k}$ maps layer $l$ to the logit. The TCAV score is the fraction of inputs of class $k$ with positive sensitivity. Because a CAV can be found for any set of examples, the score must be compared, with a statistical test, against CAVs trained on random example sets. **Concept bottleneck models** make concepts explicit by predicting them in an intermediate layer and predicting the label only from them, which allows a person to correct a concept at test time.

## Mechanistic interpretability

Mechanistic interpretability tries to reverse-engineer the algorithm a network implements, in terms of features (directions in activation space that represent something) and circuits (the weights and components that compute them). Much of the work is on Transformers, and the review in [B13](source:B13) surveys methods and open problems.

**The residual stream view.** In a pre-norm Transformer (Chapter 16), each layer adds its output to a residual stream, $`x_{l+1}=x_l+\mathrm{Attn}_l(x_l)+\mathrm{MLP}_l(\cdot)`$, so the final logits are the unembedding of a sum of contributions from the embedding, every attention head, and every MLP. This additive structure lets one attribute logits to components directly (direct logit attribution) and read intermediate states by applying the final layer norm and unembedding early, the **logit lens**, or a learned affine map per layer, the **tuned lens**.

**Activation patching.** To localize a behaviour, run the model on a clean prompt ("The Eiffel Tower is in" → Paris) and on a corrupted one (with the subject replaced or noised), and record a metric $m$ such as the logit difference between the correct and an alternative answer. Then rerun the corrupted input while replacing one activation (a head's output at one position, an MLP output, a residual stream state) with its value from the clean run. Components whose patching restores $m$ carry the information needed (causal tracing, Meng et al., 2022). Patching the other way, from corrupted into clean, finds components whose removal breaks the behaviour. The results depend on the corruption: zero ablation, mean ablation, and resampling from other inputs remove different information and can move the model off distribution. **Attribution patching** approximates the effect of every patch at once with a first-order expansion, $\Delta m\approx(a_{\mathrm{clean}}-a_{\mathrm{corr}})^\top\partial m/\partial a$, at the cost of one backward pass, and is accurate when the patched activations are close.

**Circuits that have been found.** Induction heads (Olsson et al., 2022) implement in-context copying: a previous-token head in an earlier layer writes "the token before me was A" into each position, and a later head attends from the current token A to the position after an earlier A and copies the token found there. Their formation coincides with a sudden drop in in-context loss during training. The indirect-object-identification circuit in GPT-2 small (Wang et al., 2023) uses about 26 heads in identifiable roles. Modular addition networks were found to compute with discrete Fourier features and trigonometric identities (Nanda et al., 2023), a rare case where the full algorithm was recovered and checked.

**Superposition.** If each neuron represented one feature, interpretation would be a matter of reading neurons. In practice, neurons are *polysemantic*, responding to unrelated inputs. Elhage et al. (2022) explained this with a toy model. Take $n$ features, each active rarely (with probability $p$) and with importance weight $I_i$, compress them into $m< n$ dimensions with $h=Wx$, and reconstruct with $\hat x=\mathrm{ReLU}(W^\top Wx+b)$, minimizing $\sum_iI_i(\hat x_i-x_i)^2$. A linear model would keep the $m$ most important features and drop the rest, as PCA does. With sparse features, the model stores more than $m$ features in nearly orthogonal directions. The interference between two features stored in non-orthogonal directions matters only when both are active, which is rare when $p$ is small, and the ReLU with a negative bias suppresses the small interference terms. The laboratory reproduces this: with 20 features of decaying importance, activation probability 0.05, and 5 dimensions, the model represents 12 features. In a real network, superposition means that features are directions, not neurons, and there are more of them than dimensions.

**Sparse autoencoders.** If activations are sparse combinations of many feature directions, dictionary learning can recover them. A sparse autoencoder (SAE) maps an activation $h\in\mathbb{R}^m$ to a wide nonnegative code and back,

```math
z=\mathrm{ReLU}(W_eh+b_e)\in\mathbb{R}^{M},\qquad\hat h=W_dz+b_d,\qquad\mathcal{L}=\Vert h-\hat h\Vert^2+\lambda\sum_jz_j\Vert W_{d,:j}\Vert,
```

with $M\gg m$. The penalty multiplies each code by its decoder column's norm so that the model cannot shrink codes by enlarging columns. Each decoder column is a candidate feature direction, interpreted by looking at the inputs that activate it most. Bricken et al. (2023) and Templeton et al. (2024) found SAE features in language models that respond to specific concepts (DNA sequences, code errors, the Golden Gate Bridge) and that steer the model when clamped. The laboratory trains an SAE on the toy model's 5-dimensional activations and recovers 11 of the 12 stored features with cosine similarity above 0.9. The method has known problems. The L1 penalty shrinks active codes toward zero, which TopK SAEs (keeping the $k$ largest codes), JumpReLU, and gated SAEs reduce. Some latents never activate (dead latents). Features split into finer ones as the dictionary grows, so there is no canonical set. The reconstruction error, when the SAE is spliced into the model, can raise the language-modelling loss noticeably, so part of the computation is unexplained. Transcoders, which approximate an MLP's input–output map with a sparse layer, and attribution graphs built from them, extend the approach from features to circuits.

**Limits of current methods.** Explanations found on narrow tasks may not generalize to the model's behaviour elsewhere; patching results depend on ablation choices; and there is no agreed metric of whether a mechanistic explanation is complete. Explanations a model writes about itself are also not faithful by default. Turpin et al. (2023) showed that chain-of-thought rationales can omit a bias in the prompt that actually drove the answer (Chapter 36).

## Fairness: criteria

### Setting and notation

Consider a binary decision (loan approved, candidate interviewed) based on features $X$, with a protected attribute $A$ (for example a group indicator), a true outcome $Y\in\lbrace0,1\rbrace$, a score $R=r(X)$ or $r(X,A)$, and a decision $\hat Y=\mathbb{1}[R>t]$. Barocas, Hardt, and Narayanan ([B14](source:B14)) organize the many proposed group criteria into three conditional independence statements.

**Independence**, $R\perp A$. For a decision, this is *demographic parity*: $P(\hat Y=1\mid A=a)$ is the same for all groups. Parities based on ratios and absolute differences report different quantities. Define how you handle groups with no positive decisions and report sample sizes and uncertainty. When base rates differ, selection-rate parity can coexist with different error rates.

**Separation**, $R\perp A\mid Y$. For a decision, this is *equalized odds* (Hardt, Price, and Srebro, 2016): equal true-positive rates $P(\hat Y=1\mid Y=1,A=a)$ and equal false-positive rates $P(\hat Y=1\mid Y=0,A=a)$ across groups. *Equal opportunity* requires only equal true-positive rates. Separation says that errors are equally distributed among people with the same true outcome.

**Sufficiency**, $Y\perp A\mid R$. The score means the same thing in every group: $P(Y=1\mid R=r,A=a)$ does not depend on $a$. *Calibration within groups*, $P(Y=1\mid R=r,A=a)=r$, implies sufficiency, For a binary decision, sufficiency requires equal positive predictive value among positive decisions and equal negative predictive value among negative decisions across groups, whenever the corresponding conditional rates are defined. Predictive parity commonly refers only to the positive predictive value. A model that fits $P(Y\mid X)$ well, with $A$ recoverable from $X$, is approximately sufficient automatically, which is why sufficiency is the criterion that unconstrained learning tends to satisfy.

### The impossibility theorems

The three criteria cannot generally hold together. Each pairwise conflict has a short proof.

**Independence and sufficiency.** Suppose $A$ and $Y$ are dependent (base rates differ). If both $R\perp A$ and $Y\perp A\mid R$ held, then for every $a$,
average $P(Y=y\mid R,A=a)$ over the score distribution within group $a$. By sufficiency the quantity being averaged equals $P(Y=y\mid R)$. By independence the score distribution within group $a$ equals the overall distribution. The average is therefore $P(Y=y)$ in every group. This implies equal base rates, contradicting the original assumption. The averaging step works for both discrete and continuous scores.

**Independence and separation** (binary $Y$). Suppose groups have different positive outcome rates but the score contains information about the outcome. Let $p_a=P(Y=1\mid A=a)$. For any set of scores $B$, separation lets us write the rate of scores in $B$ within group $a$ as

```math
p_aP(R\in B\mid Y=1)+(1-p_a)P(R\in B\mid Y=0).
```

Independence says this is the same in both groups. Subtract the group expressions to get

```math
(p_0-p_1)\big(P(R\in B\mid Y=1)-P(R\in B\mid Y=0)\big)=0.
```

Since $p_0\ne p_1$, the two conditional score probabilities agree for every $B$. The score then has the same distribution in both outcome classes, contrary to the assumption that it is informative.

**Separation and sufficiency.** For a binary decision, write $p$ for a group's base rate, $\mathrm{TPR}$ and $\mathrm{FPR}$ for its rates, and $\mathrm{PPV}=P(Y=1\mid\hat Y=1)$. Bayes' rule gives $\mathrm{PPV}=p\thinspace \mathrm{TPR}/(p\thinspace \mathrm{TPR}+(1-p)\mathrm{FPR})$. Solving for the false-positive rate gives Chouldechova's (2017) identity

```math
\mathrm{FPR}=\frac{p}{1-p}\cdot\frac{1-\mathrm{PPV}}{\mathrm{PPV}}\cdot\mathrm{TPR}.
```

For groups with positive prevalence $0< p<1$ and common nonzero true- and false-positive rates, the precision ratio depends on $p$. This makes equalized odds and equal positive predictive value at an informative interior operating point incompatible with differing base rates. Boundary cases deserve their own check: if $\mathrm{FPR}=0$ and some positives are selected, precision is 1 even if the model misses some positives. If both positive and negative predictive values must match across groups, those missed positives make the negative decisions fail parity unless the applicable rates yield a perfect decision or the base rates match. If nobody is selected for a group, that group's precision is undefined. [Chouldechova, 2017](https://arxiv.org/abs/1610.07524).

### Work through what the denominators count

Take two groups of 1,000 people. In group A, 500 have the positive outcome. In group B, 100 do. Both decisions have $\mathrm{TPR}=0.8$ and $\mathrm{FPR}=0.2$.

| Group | True positives | False positives | False negatives | True negatives | Precision |
|---|---:|---:|---:|---:|---:|
| A | 400 | 100 | 100 | 400 | 0.80 |
| B | 80 | 180 | 20 | 720 | about 0.308 |

A true-positive rate uses all people with a positive outcome as the denominator, so both rates are 0.8. If a third group contains no people with a positive outcome, its true-positive rate is undefined. If a policy selects nobody in a group, that group's precision is undefined. Keep the two zero-count cases separate and report the counts alongside the rates. Precision uses everyone selected, so it is $400/500$ in A and $80/260$ in B. The rates are internally consistent. Ask at what point the decision is taken and whether positive outcomes are actually observed for everyone. For example, if repayment is recorded only for people who received a loan, computing both rates on those observed rows changes the population. Report which denominators are measured, and use an appropriate labeled sample or state what remains unidentified. [Hardt, Price and Srebro, 2016](https://arxiv.org/abs/1610.02413).

Kleinberg, Mullainathan and Raghavan study a related conflict for calibrated scores and average scores within outcome classes. Their result concerns properties of a score, while this table concerns a thresholded decision. Decide what fairness property matches the use of the model and the available observations. [Kleinberg, Mullainathan and Raghavan, 2017](https://arxiv.org/abs/1609.05807).

### Individual and counterfactual fairness

**Individual fairness** (Dwork et al., 2012) requires similar individuals to be treated similarly: a Lipschitz condition $D(M(x),M(x'))\le L\thinspace d(x,x')$ on the randomized decision map $M$, for a task-specific similarity metric $d$. Its difficulty is the metric, which encodes exactly the normative judgment at issue. **Counterfactual fairness** (Kusner et al., 2017) requires that the prediction for an individual would be the same in the counterfactual world where their protected attribute were different, which requires a causal model of how $A$ affects the features. It forbids using any descendant of $A$ that the causal model does not allow, and it inherits the uncertainty of the causal model. **Path-specific** criteria allow some causal paths from $A$ (for example through a legitimate qualification) and block others.

### Where unfairness comes from

Unfairness enters long before the loss function. *Historical bias* is in the world the data record, for example past lending decisions. *Representation bias* arises when a group is underrepresented, so the model fits it worse; error rates for darker-skinned women in commercial face analysis were far higher than for lighter-skinned men (Buolamwini and Gebru, 2018). *Measurement bias* arises when the label or a feature is a proxy measured differently across groups. Obermeyer et al. (2019) showed that an algorithm predicting health-care costs as a proxy for health needs assigned Black patients lower risk scores than equally sick white patients, because less money had been spent on them. *Aggregation bias* fits one model to groups with different relationships. *Feedback loops* arise when decisions determine future training data: a policing model sends patrols where it predicts crime, which increases recorded crime there.

**Fairness through unawareness fails.** Dropping $A$ from the features does not remove its influence when other features are proxies for it (postcode for ethnicity, first name for gender). In the laboratory, a model that does not see the group attribute but sees a correlated feature still selects members of the two groups at rates 0.264 and 0.444. Dropping $A$ also prevents measuring and correcting disparities, and it can make the model less accurate for a group whose feature–outcome relationship differs.

**Measurement uncertainty.** Fairness metrics are estimates. A small group's true-positive rate may rest on a few dozen positives, so gaps need confidence intervals (bootstrap, or exact binomial intervals), and searches over many intersectional subgroups need multiple-comparison control (Chapter 4). Metrics also depend on the threshold, so curves of rates across thresholds are more informative than a single operating point.

## Fairness: mitigation

**Pre-processing** changes the data. *Reweighing* (Kamiran and Calders, 2012) gives each example the weight $w(a,y)=P(A=a)P(Y=y)/P(A=a,Y=y)$, under which $A$ and $Y$ are independent in the weighted training distribution; a model trained on it moves toward demographic parity. Other methods resample, relabel near the decision boundary, or learn representations from which $A$ cannot be predicted while $Y$ can (learning fair representations, adversarial representation learning), which the domain-adversarial machinery of Chapter 58 implements.

**In-processing** constrains training. Constrained empirical risk minimization minimizes the loss subject to bounds on rate differences, $\min_h\mathcal{L}(h)$ subject to $`\vert\mathrm{TPR}_a(h)-\mathrm{TPR}_b(h)\vert\le\epsilon`$. The rates are not differentiable, so methods use surrogate relaxations, or the *reductions approach* of Agarwal et al. (2018), which writes the Lagrangian $\mathcal{L}(h)+\mu^\top c(h)$ and finds a saddle point by a game between a learner, who fits a cost-sensitive classifier for the current multipliers, and an auditor, who updates the multipliers by exponentiated gradient. The result is a randomized mixture of classifiers with a guarantee on the constraint. *Adversarial debiasing* (Zhang, Lemoine, and Mitchell, 2018) trains an adversary to predict $A$ from the prediction (and from $Y$, for separation) and penalizes its success.

**Post-processing** changes the decision rule of a trained score. Hardt et al. (2016) showed that equalized odds can be achieved by group-specific thresholds, with randomization between two thresholds for a group when its ROC curve does not pass through the target point, and that the best such derived predictor is the solution of a linear program over the groups' ROC curves. For equal opportunity, choose the group rules to reach a common true-positive rate. A single deterministic threshold works when it can attain the chosen rate. If every positive case in a group has score 0.8, a deterministic threshold selects either all or none of those cases. A target true-positive rate of one half is attainable in expectation by selecting tied cases with probability one half. Post-processing needs only scores and group labels at decision time, and it is easy to audit, but it uses the group attribute explicitly in the decision, which some jurisdictions and domains restrict as disparate treatment. That legal tension is one reason in-processing and pre-processing methods exist.

**Costs.** Every constraint that the unconstrained optimum violates costs accuracy on the measured labels, though not necessarily on the outcome one cares about, if the labels are biased. The laboratory measures the costs on synthetic data: equal opportunity at a true-positive rate of 0.85 reduced accuracy from 0.829 to 0.810 and left very unequal false-positive rates, and demographic parity at a selection rate of 0.35 equalized selection while making true-positive rates very unequal (0.834 and 0.588). Each criterion moves the disparity somewhere else, as the theorems require.

**Fairness beyond classification.** In ranking and recommendation (Chapter 54), exposure is the resource, and fairness of exposure constrains how attention is divided among items or providers. In language models, harms include representational ones (stereotyped associations, unequal quality across dialects) that group error rates do not capture. Benchmarks such as WinoBias, BBQ, and StereoSet probe them (Chapter 37), with the usual caveat that benchmark scores are narrow and can be gamed.

## Frontier-model interpretability and safety evaluation

Research interviews at frontier labs increasingly include questions on reading and editing model internals and on evaluating whether a model is dangerous or deceptive. These topics are young and their methods are partly empirical, so good answers state what each method measures, the assumption it rests on, and how it can mislead. This section covers the logit lens, steering vectors and their relation to probes, dangerous-capability evaluations and elicitation, sandbagging and backdoored behaviour, control evaluations, and scalable oversight.

### Reading intermediate layers: the logit and tuned lens

In a pre-norm Transformer the residual stream after layer $l$, $h_l$, is a running sum of all earlier contributions, and the final prediction is $\mathrm{softmax}(W_U\thinspace\mathrm{norm}(h_L))$. The logit lens (nostalgebraist, 2020) applies the same final normalization and unembedding to an intermediate $h_l$, giving a distribution over tokens at every layer. It often shows the eventual answer emerging in middle layers and being refined later, which supports the picture of layers incrementally updating a shared representation. Its assumption is that intermediate layers use the same basis as the final layer; this fails in early layers, where the logit lens can be uninformative or misleading. The tuned lens (Belrose et al., 2023) learns a separate affine map per layer, trained to make the decoded distribution match the final one, which corrects basis drift. Both are descriptive: they show what is linearly decodable in the output vocabulary, not what the model uses causally. Patching (earlier in this chapter) tests the causal question.

### Steering vectors and why they differ from probe directions

The linear representation hypothesis holds that many concepts correspond to directions in activation space. Activation addition (Turner et al., 2023) and contrastive activation addition (Rimsky et al., 2024) compute a steering vector as the difference between mean activations at one layer on two contrasting sets of prompts, for example honest versus deceptive completions, $v=\mu_+-\mu_-$, and add $\alpha v$ to the residual stream during generation. Representation engineering (Zou et al., 2023) uses related contrastive directions for reading and control. Steering can change style, sentiment, refusal and some behaviours without fine-tuning, but its effects depend on the layer and on $\alpha$, can degrade fluency, and can be unreliable across prompts.

A common mistake is to steer along a linear probe's weight vector. For two classes with shared covariance $\Sigma$ and means $\mu_\pm$, the optimal linear classifier's direction is $w\propto\Sigma^{-1}(\mu_+-\mu_-)$, which down-weights directions with large irrelevant variance. That is the right direction for *reading* the concept, but adding it to activations moves them along $\Sigma^{-1}\Delta\mu$, which generally changes many other features. Adding the mean difference $\Delta\mu$ instead moves the negative class's mean exactly onto the positive class's mean. The executable check constructs anisotropic data where the two directions differ substantially and shows that steering with $\Delta\mu$ reproduces the positive class mean, while steering with the probe direction, scaled to produce the same probe score change, does not. The general point is that probing accuracy shows information is present; steering, patching or ablation tests whether the model uses it.

### Dangerous-capability evaluations and the problem of elicitation

Frontier developers evaluate models for capabilities that could cause severe harm, such as uplift for biological or chemical weapons, offensive cyber operations, autonomous replication and AI research automation, and they tie safeguards to thresholds in published policies (responsible-scaling or frontier-safety frameworks). An evaluation's result is a lower bound on capability: it measures what the evaluators could elicit. Underelicitation produces false reassurance, so serious evaluations use strong prompting, agent scaffolds with tools, multiple attempts, and sometimes fine-tuning on related tasks.

The number of attempts matters quantitatively. If a model succeeds at a multi-step task with probability $p=0.02$ per independent attempt, an evaluator who tries once almost certainly reports failure, while an adversary who tries 100 times succeeds with probability $1-0.98^{100}\approx0.87$. Evaluations should therefore report success as a function of attempts and of scaffolding, under the threat model's realistic budget, not a single pass@1 number. Expert baselines and uplift studies, which compare humans with and without model assistance, measure risk more directly than benchmark scores, at much higher cost.

### Sandbagging, sleeper agents and control

*Sandbagging* is strategic underperformance on an evaluation, by a model or by a developer. Models can be trained to hide a capability unless a password appears in the prompt ("password-locked" models), and such models illustrate both the risk and a mitigation: fine-tuning on a small number of demonstrations of the hidden capability often restores performance, which suggests using fine-tuning-based elicitation in evaluations rather than prompting alone (Greenblatt et al., 2024).

*Sleeper agents* (Hubinger et al., 2024) are models trained with a backdoor, for example writing secure code when the prompt says the year is 2023 and inserting vulnerabilities when it says 2024. In these experiments, standard safety training, including supervised fine-tuning, RL from human feedback and adversarial training, did not remove the backdoored behaviour, and in some cases adversarial training taught the model to recognize its trigger more precisely. The study does not show that such behaviour arises naturally; it shows that if it were present, current behavioural training might not remove it, which motivates interpretability-based detection and control.

*AI control* (Greenblatt et al., 2023) designs deployment protocols that remain safe even if a model is trying to subvert them, for example by having a weaker trusted model monitor a stronger untrusted model's outputs and escalating suspicious actions to human review, and evaluates them with a red team that plays the untrusted model. The evaluation question is how often an attack succeeds before being caught under a given protocol, which turns a philosophical worry into a measurable game.

### Scalable oversight and weak-to-strong generalization

When models perform tasks that humans cannot easily judge, human feedback stops being a reliable training signal. Scalable-oversight proposals try to amplify weak judges: *debate* (Irving, Christiano and Amodei, 2018) has two models argue for opposing answers so that a judge only needs to evaluate the most contested step; recursive reward modelling and task decomposition break evaluation into parts a human can check. *Weak-to-strong generalization* (Burns et al., 2023) studies an analogy that can be run today: fine-tune a strong model on labels produced by a weak model and measure how much of the gap to the strong model's ceiling is recovered,

```math
\mathrm{PGR}=\frac{\text{weak-to-strong}-\text{weak}}{\text{strong ceiling}-\text{weak}}.
```

If a weak supervisor achieves 60 percent accuracy, the strong model trained on true labels achieves 90 percent, and the strong model trained on weak labels achieves 80 percent, the performance gap recovered is $20/30\approx0.67$. Positive PGR shows that a strong model can generalize beyond its supervisor's errors rather than imitating them, but values well below one show that naive training on weak labels leaves much of the capability untapped, and the analogy to supervising superhuman models is imperfect.

*Specification gaming* is the general failure these methods target: optimizing a proxy that diverges from the intended objective, such as a boat-racing agent circling to collect points, a code model special-casing unit tests, or a policy exploiting reward-model errors (Chapters 35 and 36). Reward-model overoptimization follows a characteristic pattern: the proxy reward keeps increasing with optimization pressure while the true reward rises and then falls.

### A worked question: is this model sandbagging?

An interviewer asks how to tell whether a model's poor score on a dangerous-capability evaluation reflects inability or deliberate underperformance. A plan begins with elicitation variance: compare performance across prompts, scaffolds and numbers of attempts; a capability that appears under some conditions and not others is present. Next, fine-tune on a few examples of the task and see whether performance jumps far faster than learning from scratch would allow, which indicates a latent capability. Compare with closely related tasks the model has no reason to hide; inconsistent performance across tasks of similar difficulty is evidence of selective underperformance. Interpretability probes trained to detect evaluation awareness or deception can supplement but not replace behavioural tests, since probes can fail to generalize. The answer should end by stating that the evaluation result is reported as a lower bound with the elicitation methods used, and that inconclusive results should trigger stronger elicitation rather than being read as safety evidence.

### Executable checks

```python
# Interpretability and safety checks: steering vs probe directions, attempts, weak-to-strong PGR.
def frontier_safety_checks():
    import numpy as np
    rng = np.random.default_rng(0)
    d, n = 6, 20000
    A = rng.normal(size=(d, d)); Sigma = A @ A.T + np.diag([20, 1, 1, 1, 1, .1])
    mu_neg, mu_pos = np.zeros(d), np.array([1., 1., 0, 0, 0, .3])
    L = np.linalg.cholesky(Sigma)
    neg = mu_neg + rng.normal(size=(n, d)) @ L.T
    delta = mu_pos - mu_neg
    w = np.linalg.solve(Sigma, delta)                           # optimal linear probe direction
    cos = w @ delta / np.linalg.norm(w) / np.linalg.norm(delta)
    assert cos < .8
    steered_mean = (neg + delta).mean(0)
    alt = w * (w @ delta) / (w @ w)                              # same probe-score change along w
    probe_steered = (neg + alt).mean(0)
    assert np.allclose(steered_mean, mu_pos, atol=.1)
    assert np.linalg.norm(probe_steered - mu_pos) > .3
    assert np.isclose((neg + alt) @ w, (neg + delta) @ w).all()  # identical probe scores
    p = .02
    assert abs((1 - (1 - p)**100) - .867) < .001
    pgr = (80 - 60) / (90 - 60)
    assert np.isclose(pgr, 2 / 3)
    print('Safety: cosine(probe, mean difference)', cos, 'distance to target mean, probe steering',
          np.linalg.norm(probe_steered - mu_pos), 'success in 100 attempts', 1 - (1 - p)**100, 'PGR', pgr)
frontier_safety_checks()
```

The steering check is a seeded simulation under a Gaussian model with shared covariance, the setting in which the probe direction $\Sigma^{-1}\Delta\mu$ is optimal; real activations are not Gaussian, and the check illustrates the distinction rather than predicting the effect of steering a real model.

## Theory in depth: attribution, representations and fair decisions

The chapter so far states what each method computes and how it fails. This part adds the theory an expert interview probes next. It covers what feature attribution provably cannot do and how Shapley values are estimated, and what influence functions estimate in networks. It treats linear concept erasure, and shows how a subspace intervention can create an illusion of mechanism. On fairness, it covers why fair decision rules are group thresholds and how the optimal equalised-odds rule is computed, what multicalibration adds to group calibration, where group disparities come from, how fair decisions change populations over time, and how arbitrary individual decisions can be across equally good models. Chapter 160 treats sparse autoencoders, transcoders, attribution graphs, causal scrubbing and data attribution at scale in depth, and this part does not repeat them. Each section ends with a CPU laboratory with its own random generator, and together they run in about 10 seconds.

### What feature attribution can and cannot do

**An impossibility result.** Bilodeau et al. (2024) consider attribution methods that are *complete* (attributions sum to $`f(x)-f(\text{baseline})`$) and *linear* (the attribution of a sum of models is the sum of attributions), a class that contains integrated gradients and SHAP. They prove that for model classes as rich as neural networks, such methods can fail to beat random guessing on end tasks that practitioners use them for: deciding whether the model is locally increasing in a feature, detecting whether a feature is spurious, and choosing recourse. The mechanism is that completeness and linearity force the attribution to summarise the model's behaviour along a whole path or over a whole distribution of coalitions. Two models that behave differently near $x$ can therefore have the same attribution. Their conclusion is that an attribution should be chosen for a concretely defined end task, and that for local questions, simple directly targeted tests (finite differences, local model fits) can do better. This is a theorem about worst cases over rich model classes, not a claim that SHAP fails on every model.

**Estimating Shapley values by sampling.** Let $\pi$ be a uniformly random ordering of the features. The marginal contribution $`\Delta_i(\pi)=v(\mathrm{pre}_i(\pi)\cup\lbrace i\rbrace)-v(\mathrm{pre}_i(\pi))`$ then has expectation $\phi_i$, so averaging over $m$ sampled orderings gives an unbiased estimator with variance $\mathrm{Var}(\Delta_i)/m$. Each ordering costs $d$ evaluations of $v$ and gives all $d$ estimates at once. **Antithetic sampling** pairs each ordering with its reverse. For a pairwise interaction between $i$ and $j$, $i$ precedes $j$ in exactly one of the two orderings, so the pair splits the interaction evenly, as the exact Shapley value does. For a game with at most pairwise interactions, $v(S)=\sum_{i\in S}a_i+\sum_{i< j\in S}b_{ij}$, the contribution of $i$ is $a_i+\sum_{j\text{ before }i}b_{ij}$ in one ordering and $a_i+\sum_{j\text{ after }i}b_{ij}$ in its reverse, so their average is exactly $\phi_i=a_i+\frac12\sum_jb_{ij}$: antithetic pairs are exact for such games, and their remaining error comes only from higher-order interactions. Covert and Lee (2021) give an unbiased version of KernelSHAP with variance estimates and analyse its convergence. Amortised estimators (FastSHAP; Jethani et al., 2022) train a network to output Shapley values in one forward pass. Their accuracy must be checked against exact or sampled values on held-out inputs.

In the laboratory, the game is a linear model with a pairwise and a triple interaction in eight features. The exact values satisfied efficiency to six decimals, with sum $-3.725923$. Plain permutation sampling had mean squared errors of $3.58\times10^{-3}$, $3.96\times10^{-4}$ and $3.60\times10^{-5}$ with 10, 100 and 1,000 orderings, the $1/m$ rate. Antithetic pairs reduced them to $8.38\times10^{-5}$, $6.67\times10^{-6}$ and $7.42\times10^{-7}$, about 50 times smaller. The remaining error comes from the triple interaction.

```python
# Estimating Shapley values by permutation sampling: the estimator is unbiased with variance falling as 1/m; pairing each
# permutation with its reverse (antithetic sampling) reduces the variance for games that are nearly additive.
import numpy as np, itertools, math
r59a_rng = np.random.default_rng(5901)
d = 8; beta = r59a_rng.normal(size=d); x = r59a_rng.normal(size=d); base = np.zeros(d)
def r59_f(z): return z @ beta + 0.5 * z[0] * z[1] - 0.3 * z[2] * z[3] * z[4]
def r59_v(S): z = base.copy(); idx = list(S); z[idx] = x[idx]; return r59_f(z)        # baseline value function
exact = np.zeros(d)
for i in range(d):
    others = [j for j in range(d) if j != i]
    for r in range(d):
        for S in itertools.combinations(others, r):
            wgt = math.factorial(r) * math.factorial(d - r - 1) / math.factorial(d); exact[i] += wgt * (r59_v(S + (i,)) - r59_v(S))
print(f"efficiency: sum of exact Shapley values {exact.sum():.6f}, f(x) - f(baseline) {r59_f(x) - r59_f(base):.6f}")
def r59_perm_est(m, antithetic):
    phi = np.zeros(d); perms = []
    for _ in range(m // 2 if antithetic else m):
        p = r59a_rng.permutation(d); perms.append(p)
        if antithetic: perms.append(p[::-1])
    for p in perms:
        S = []; prev = r59_v(S)
        for i in p: S.append(i); cur = r59_v(S); phi[i] += cur - prev; prev = cur
    return phi / len(perms)
for m in (10, 100, 1000):
    for anti in (False, True):
        errs = [np.sum((r59_perm_est(m, anti) - exact) ** 2) for _ in range(100)]
        print(f"{m:4d} permutations{' (antithetic pairs)' if anti else '                  '}: mean squared error {np.mean(errs):.2e}")
```

### What influence functions estimate in networks

The influence approximation $\nabla L(z)^\top H^{-1}\nabla L(z_i)$ is derived at a minimum of a strictly convex objective. In a network, the trained parameters are not a minimum: training stops early, the Hessian has negative and near-zero eigenvalues, and $H^{-1}$ is replaced by $(H+\mu I)^{-1}$. Bae et al. (2022) decompose the gap between influence estimates and leave-one-out retraining into five terms. The terms come from linearisation, damping, the Gauss–Newton approximation of the Hessian, non-convergence of training, and the dependence of retraining on the random initialisation. They show that practical influence estimates approximate a different and well-defined quantity, the **proximal Bregman response function**. This is the change in parameters when the training objective, without the removed example, is re-minimised starting from the trained parameters, with a penalty that keeps the outputs and parameters close to the trained ones. The question influence functions answer is therefore "how would a small amount of further training without $z_i$ change the prediction?", not "what would a model trained from scratch without $z_i$ predict?". The second question includes the randomness of which solution training finds, and no first-order method can predict it. This explains Basu, Pope and Feizi's (2021) finding that influence estimates are fragile in deep networks. It also explains why the large-scale estimates of Grosse et al. (2023) with EK-FAC are interpreted as local responses. TRAK (Park et al., 2023) and datamodels (Ilyas et al., 2022) target the retraining question directly by averaging over many trained models, at a higher cost. The laboratory of Chapter 160 measures influence against leave-one-out on a convex model. A draft laboratory for this section, comparing influence estimates for a 49-parameter network with warm-started and from-scratch retraining, gave correlations whose ranking reversed when the optimiser's iteration budget changed. It was therefore not included: on such small problems the comparison mostly reflects how well each retraining converged.

### Probing theory and linear concept erasure

**What a probe measures.** A probe's accuracy measures how easily a property can be decoded, which depends on the probe family. Pimentel et al. (2020) note that by the data-processing inequality, any invertible representation contains all the information in the input, so "the property is encoded" is trivially true for an expressive enough probe. Control tasks (main text) and **minimum-description-length probing** (Voita and Titov, 2020) address this. MDL probing measures the codelength of the labels given the representation under online coding: train a probe on the first $k$ examples, pay $-\log_2$ of its probability for the next block, and continue. A representation in which the property is easy to extract gives a short codelength with little data, and a memorising probe pays for every example it has not seen.

**Erasure.** Removing a concept $z$ from a representation $x$ tests whether a model uses it. A natural goal is **linear guardedness**: no linear predictor of $z$ from the erased representation does better than a constant, under any convex loss. Belrose et al. (2023) show that this holds exactly when the cross-covariance $\mathrm{Cov}(r(x),z)$ is zero. LEACE gives the closed-form affine map that achieves it while moving $x$ as little as possible, in a broad class of norms. With whitening $W=\Sigma^{-1/2}$ and $P$ the orthogonal projection onto the column space of $W\Sigma_{xz}$, the map is

```math
r(x)=x-W^{+}PW(x-\mu).
```

It removes, in whitened coordinates, exactly the directions that covary with the concept. **INLP** (Ravfogel et al., 2020) instead trains a linear probe, projects out its direction, and repeats until probes fail. It removes more directions than needed and can still leave the cross-covariance non-zero. Neither method removes nonlinearly decodable information. An erased representation that still lets a nonlinear probe recover $z$ is the expected outcome, not a failure of the method.

In the laboratory, a binary concept is linearly decodable from a 20-dimensional representation with accuracy 1.000. After LEACE, a logistic probe scored 0.483 on held-out data and the largest cross-covariance was $1.8\times10^{-15}$. INLP needed 10 directions to bring the probe to 0.517. The mean squared change of the representation was 11.039 for LEACE and 16.513 for INLP.

```python
# Linear concept erasure. LEACE (Belrose et al., 2023): with whitening W = Sigma^{-1/2} and P the orthogonal projection onto
# the column space of W Cov(x, z), the map r(x) = x - W^+ P W (x - mu) makes Cov(r(x), z) = 0, so no linear predictor of z
# beats a constant, while moving x as little as possible in the Mahalanobis sense. INLP removes probe directions iteratively.
import numpy as np
from sklearn.linear_model import LogisticRegression
r59c_rng = np.random.default_rng(5903)
n, d = 6000, 20
z = r59c_rng.integers(0, 2, n); A = r59c_rng.normal(size=(d, d)) / np.sqrt(d)
X = r59c_rng.normal(size=(n, d)) @ A.T + np.outer(z - 0.5, r59c_rng.normal(size=d)) * 1.5
tr, te = np.arange(n) < 4000, np.arange(n) >= 4000
def r59_probe(Xm): return LogisticRegression(max_iter=2000).fit(Xm[tr], z[tr]).score(Xm[te], z[te])
mu = X[tr].mean(0); S = np.cov(X[tr].T); ev, U = np.linalg.eigh(S); W = U @ np.diag(ev ** -0.5) @ U.T; Winv = U @ np.diag(ev ** 0.5) @ U.T
cxz = ((X[tr] - mu) * (z[tr] - z[tr].mean())[:, None]).mean(0)[:, None]
u = W @ cxz; Pm = u @ u.T / (u.T @ u)
X_leace = X - (X - mu) @ (Winv @ Pm @ W).T
X_inlp = X.copy(); removed = 0
for it in range(20):
    acc = r59_probe(X_inlp)
    if acc < 0.52: break
    wv = LogisticRegression(max_iter=2000).fit(X_inlp[tr], z[tr]).coef_[0]; wv /= np.linalg.norm(wv)
    X_inlp = X_inlp - np.outer(X_inlp @ wv, wv); removed += 1
print(f"linear probe accuracy for the concept: original {r59_probe(X):.3f}, after LEACE {r59_probe(X_leace):.3f}, after INLP ({removed} directions removed) {r59_probe(X_inlp):.3f}")
print(f"cross-covariance with the concept after LEACE {np.abs(((X_leace[tr] - X_leace[tr].mean(0)) * (z[tr] - z[tr].mean())[:, None]).mean(0)).max():.1e}")
print(f"mean squared change of the representation: LEACE {np.mean(np.sum((X_leace - X) ** 2, 1)):.3f}, INLP {np.mean(np.sum((X_inlp - X) ** 2, 1)):.3f}")
```

### Causal abstraction and the subspace-patching illusion

**Interchange interventions.** Causal abstraction (Geiger et al., 2021) makes a mechanistic claim precise. A hypothesised high-level causal model, for example "the model computes the variable $V$ and then outputs $g(V)$", is aligned with a set of low-level activations. The claim is that intervening on those activations reproduces the effect of intervening on $V$. An interchange intervention runs the model on a base input, replaces the aligned activations with their values on a source input, and checks whether the output is what the high-level model predicts with $V$ taken from the source. Distributed alignment search (Geiger et al., 2024) learns a rotation so that the aligned activations can be a subspace rather than individual neurons, and the interchange-intervention accuracy measures the fit.

**The illusion.** Makelov, Lange and Nanda (2024) show that a successful subspace intervention does not prove that the subspace carries the variable. Suppose a hidden state has one direction that carries the variable and is read by the output, a second direction that copies the variable but is never read (causally disconnected), and a third, dormant direction that is read by the output but is never active on the data. The subspace spanned by the sum of the second and third directions contains no causal pathway on the data distribution. Patching it from a source input nonetheless moves the dormant coordinate off its usual value of zero, by an amount proportional to the source–base difference in the copied coordinate. This changes the output as if the subspace mediated the variable. The optimisation in DAS can find such subspaces, because the patching objective rewards any intervention that produces the right output. The defence is to check that the patched activations stay on the activation distribution, to compare with interventions on the subspace's components, and to prefer subspaces found from the model's own read and write directions.

In the laboratory, the hidden state is $(x,x,0)$ and the readout is $h_1+h_3$. Patching $e_1$ reproduced the full output effect (1.000). Patching $e_2$ alone and $e_3$ alone reproduced none of it (0.000 each). Patching the subspace $(e_2+e_3)/\sqrt2$ reproduced 0.500 of the effect. After that patch, the dormant coordinate had variance 0.509, against zero on the data distribution.

```python
# An interpretability illusion for subspace patching (after Makelov, Lange and Nanda, 2024). The hidden state is
# h = (x, x, 0): coordinate 1 carries the variable and is read by the output, coordinate 2 copies it but is never read,
# coordinate 3 is dormant (always zero) but is read. Patching the 1-D subspace v = (e2 + e3)/sqrt(2) from a source input
# changes the output, so v looks like it mediates x, although neither of its coordinates does on the data distribution.
import numpy as np
r59d_rng = np.random.default_rng(5904)
readout = np.array([1.0, 0.0, 1.0])
hidden = lambda x: np.stack([x, x, np.zeros_like(x)], -1)
def r59_patch(h_base, h_src, V):                           # replace the component of h in span(V) by the source's
    Q = np.linalg.qr(V)[0]; return h_base + (h_src - h_base) @ Q @ Q.T
xb, xs = r59d_rng.normal(size=10000), r59d_rng.normal(size=10000); hb, hs = hidden(xb), hidden(xs)
effect = lambda hp: np.mean(((hp - hb) @ readout) / (xs - xb))   # fraction of the full effect x_src - x_base on the output
for name, V in (("e1 (the real mechanism)", np.array([[1.0], [0], [0]])), ("e2 (copied, not read)", np.array([[0.0], [1], [0]])),
                ("e3 (read, never active)", np.array([[0.0], [0], [1]])), ("(e2 + e3)/sqrt 2", np.array([[0.0], [1], [1]]) / np.sqrt(2))):
    print(f"patching {name:24s}: fraction of the output effect reproduced {effect(r59_patch(hb, hs, V)):.3f}")
hp = r59_patch(hb, hs, np.array([[0.0], [1], [1]]) / np.sqrt(2))
print(f"after the (e2 + e3) patch, the dormant coordinate has variance {hp[:, 2].var():.3f} (0 on the data distribution)")
```

### Optimal fair decisions are group thresholds

**Thresholds are optimal under group constraints.** Let $r(x)=P(Y=1\mid X=x)$ be the true risk and the utility of accepting be $r(x)-c$. Corbett-Davies et al. (2017) consider maximising expected utility subject to a constraint that depends only on group-level rates: equal selection rates (demographic parity), equal false-positive rates, or predictive equality. Write the Lagrangian with multipliers on each group's rates. The objective then becomes a sum over individuals of $(r(x)-c-\lambda_{a(x)}\cdot\text{(the constraint's contribution)})$ times the decision, and that contribution is a function of $r(x)$ and the group. Maximising pointwise gives a threshold on $r(x)$ that depends on the group: the optimal constrained rule applies **group-specific thresholds to the same calibrated risk score**, possibly with randomisation at the threshold. This is the Neyman–Pearson lemma applied group by group. The unconstrained optimum applies a single threshold $c$. Every fairness constraint therefore costs utility by moving some group's threshold away from $c$. The constraint also explicitly treats people of equal risk differently by group, which is the legal tension the main text noted. Corbett-Davies et al. (2023) develop this into a critique: several formal fairness definitions, when imposed as constraints, can harm the groups they aim to protect.

**The equalised-odds programme.** For a score that is already trained, Hardt, Price and Srebro (2016) characterise the best equalised-odds predictor derived from it. Each group can achieve any $(\mathrm{FPR},\mathrm{TPR})$ point in the convex hull of its ROC curve, by randomising between two thresholds. Equalised odds requires the groups' points to coincide. The expected error is linear in the points. The optimal predictor therefore solves a linear programme: choose, for each group, mixture weights over thresholds such that the groups' rates are equal, and minimise the error. The common point must lie in the intersection of the groups' ROC hulls. That intersection lies under the worse group's curve, so the better-separated group is randomised down to the other's operating point. This is the accuracy cost of the criterion.

In the laboratory, group a (60% of the population, base rate 0.3, score separation 2) and group b (base rate 0.5, separation 1) have an unconstrained error of 0.2067 with group-specific thresholds. The linear programme put both groups at $\mathrm{FPR}=0.159$, $\mathrm{TPR}=0.500$. It used a single threshold (0.5) for group b, a point on b's ROC curve, and a randomised mixture of thresholds for group a. The overall error rose to 0.2884.

```python
# The optimal equalised-odds predictor derived from a score (Hardt, Price and Srebro, 2016) is a linear programme over
# randomised thresholds: each group picks a point in the convex hull of its ROC curve, the points must coincide, and the
# expected error is minimised. The common point lies under the worse group's ROC curve.
import numpy as np
from scipy.stats import norm
from scipy.optimize import linprog
groups = {"a": dict(share=0.6, base=0.3, sep=2.0), "b": dict(share=0.4, base=0.5, sep=1.0)}   # sep = distance of score means
ts = np.linspace(-6, 6, 241)
roc = {g: (norm.sf(ts, -p["sep"] / 2), norm.sf(ts, p["sep"] / 2)) for g, p in groups.items()}  # (FPR, TPR) per threshold
K = len(ts); names = list(groups)
def r59_err(g, fpr, tpr): p = groups[g]; return p["share"] * ((1 - p["base"]) * fpr + p["base"] * (1 - tpr))
c = np.concatenate([[r59_err(g, roc[g][0][k], roc[g][1][k]) - r59_err(g, 0, 0) for k in range(K)] for g in names])
A_eq = np.zeros((4, 2 * K)); b_eq = np.array([1, 1, 0, 0.0])
A_eq[0, :K] = 1; A_eq[1, K:] = 1
A_eq[2, :K], A_eq[2, K:] = roc["a"][0], -roc["b"][0]; A_eq[3, :K], A_eq[3, K:] = roc["a"][1], -roc["b"][1]
res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
lam = {"a": res.x[:K], "b": res.x[K:]}
const = sum(r59_err(g, 0, 0) for g in names)
for g in names:
    fpr, tpr = lam[g] @ roc[g][0], lam[g] @ roc[g][1]
    print(f"group {g}: equalised-odds operating point FPR {fpr:.3f}, TPR {tpr:.3f}; thresholds used {np.round(ts[lam[g] > 1e-6], 2)} with weights {np.round(lam[g][lam[g] > 1e-6], 3)}")
unc = sum(min(r59_err(g, roc[g][0][k], roc[g][1][k]) for k in range(K)) for g in names)
print(f"overall error: unconstrained group-specific thresholds {unc:.4f}, equalised odds {res.fun + const:.4f}")
```

### Calibration across many groups: multicalibration

**Calibration and error rates.** Pleiss et al. (2017) show that calibration within groups is compatible with at most one error-rate constraint, for example equal false-negative rates. Any algorithm that satisfies both is no better than randomising a share of an existing calibrated classifier's predictions, withholding information from one group. Calibration and balanced error rates are therefore close to mutually exclusive once base rates differ, as the main-text impossibility results suggest.

**Multicalibration.** Calibration within two or three named groups says nothing about their intersections or about groups nobody named. A predictor $p$ is **$\alpha$-multicalibrated** with respect to a collection $\mathcal C$ of (possibly overlapping) subgroups if, for every group $S\in\mathcal C$ and every prediction value $v$ with enough mass, $\lvert\mathbb E[Y-p(X)\mid X\in S,p(X)=v]\rvert\le\alpha$ (Hébert-Johnson et al., 2018). The definition protects every subgroup that is "computationally identifiable", meaning defined by a function in the class, at once. The construction is a boosting-like loop. Find a (group, prediction-bin) cell with calibration error above $\alpha$, shift its predictions by the error, and repeat. If every patched cell has probability mass at least $\gamma$, each update reduces the expected squared error by at least $\alpha^2\gamma$, and since that error starts below 1 the loop stops after at most $1/(\alpha^2\gamma)$ updates; the Brier score decreases at every step on the data used for patching. Multicalibration is related to outcome indistinguishability (Dwork et al., 2021): no test in the class can tell real outcomes from outcomes simulated from $p$. It also yields omnipredictors (Gopalan et al., 2022), predictors from which optimal decisions for many loss functions can be derived by post-processing. It does not resolve the impossibility results, because calibration on groups is still a sufficiency-type criterion. What it does is prevent a predictor from being well calibrated on average while systematically wrong for an intersection.

In the laboratory, the outcome depends on interactions between two binary attributes that a logistic model without interaction terms cannot represent. On held-out data, the calibration errors (ten bins) for the groups "a and b", "a not b" and "b not a" were 0.062, 0.055 and 0.055 before patching. After 63 patching updates fitted on the other half of the data, they were 0.021, 0.010 and 0.009. Overall calibration error changed from 0.005 to 0.008, and the held-out Brier score improved from 0.1862 to 0.1835.

```python
# Multicalibration by iterative patching (after Hebert-Johnson et al., 2018): a predictor calibrated overall can be badly
# miscalibrated on intersecting subgroups; repeatedly correcting the worst (group, prediction-bin) cell on one half of the
# data reduces subgroup calibration error on the other half without hurting the Brier score.
import numpy as np
from sklearn.linear_model import LogisticRegression
r59f_rng = np.random.default_rng(5905)
n = 60000; a = r59f_rng.integers(0, 2, n); b = r59f_rng.integers(0, 2, n); x = r59f_rng.normal(size=n)
logit = 1.2 * x - 0.5 + 1.0 * (a & b) - 0.6 * (a & ~b & 1) + 0.4 * (~a & b & 1)
y = (r59f_rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
fit, ev = np.arange(n) < n // 2, np.arange(n) >= n // 2
p0 = LogisticRegression().fit(np.c_[x, a, b][fit], y[fit]).predict_proba(np.c_[x, a, b])[:, 1]   # misses the interactions
groups = {"all": np.ones(n, bool), "a": a == 1, "b": b == 1, "a and b": (a & b) == 1, "a not b": (a == 1) & (b == 0), "b not a": (b == 1) & (a == 0)}
def r59_cal_err(p, mask, part):
    m = mask & part; bins = np.minimum((p * 10).astype(int), 9); e = 0.0
    for k in range(10):
        c = m & (bins == k)
        if c.sum(): e += c.sum() / m.sum() * abs(y[c].mean() - p[c].mean())
    return e
p = p0.copy(); alpha = 0.01
for it in range(200):
    bins = np.minimum((p * 10).astype(int), 9); worst, cell = 0, None
    for gname, gm in groups.items():
        for k in range(10):
            c = gm & (bins == k) & fit
            if c.sum() > 200:
                gap = y[c].mean() - p[c].mean()
                if abs(gap) > abs(worst): worst, cell = gap, (gm, k)
    if abs(worst) < alpha: break
    gm, k = cell; sel = gm & (bins == k); p[sel] = np.clip(p[sel] + worst, 1e-4, 1 - 1e-4)
print(f"patching stopped after {it} updates")
for gname, gm in groups.items():
    print(f"group {gname:8s}: calibration error on held-out data before {r59_cal_err(p0, gm, ev):.3f}, after {r59_cal_err(p, gm, ev):.3f}")
print(f"held-out Brier score before {np.mean((p0 - y)[ev] ** 2):.4f}, after {np.mean((p - y)[ev] ** 2):.4f}")
```

### Where group disparities come from

Chen, Johansson and Sontag (2018) decompose a group's expected error into **noise** (its Bayes error, set by how predictable outcomes are from the features available for that group), **bias** (error from a model class that cannot represent the group's relation) and **variance** (error from too little data for that group). Each component calls for a different remedy. Variance falls with more data from the group, which can be estimated from group-wise learning curves. Bias falls with a more flexible model or group-specific parameters. Noise falls only with better features or better measurement. Constraints that equalise error rates do none of these things: they reach equality by moving the better-served group's operating point. The decomposition is therefore an argument for diagnosing disparities and collecting data before imposing constraints. **Fairness without demographics** (Hashimoto et al., 2018) applies the DRO objective of Chapter 57 so that every subpopulation above a minimum size is protected, without group labels. Its motivation is a feedback loop: groups served badly leave the product, shrink in the data and are served worse.

In the laboratory, a minority group's labels follow a different linear rule with more noise (Bayes error 0.161, against 0.059 for the majority). With group-specific slopes, its test error was 0.254, 0.176, 0.164 and 0.161 with 50, 200, 1,000 and 5,000 examples, so the variance vanished and the error approached the noise floor. A pooled model with one slope for both groups had error 0.275 even with 5,000 minority examples, which is pure bias.

```python
# Where a group's error comes from (Chen, Johansson and Sontag, 2018): group error = noise (its Bayes error) + bias + variance.
# A minority group with a different feature-label relation has high variance at small n; more of its data reduces the gap,
# while its Bayes error, set by its own label noise, is a floor no model or constraint removes.
import numpy as np
from sklearn.linear_model import LogisticRegression
from scipy.stats import norm
r59g_rng = np.random.default_rng(5906)
d = 10; w_maj = r59g_rng.normal(size=d); w_min = w_maj.copy(); w_min[:5] = -w_min[:5]        # half the coefficients differ
def r59_draw(n, w, s): X = r59g_rng.normal(size=(n, d)); return X, (X @ w + s * r59g_rng.normal(size=n) > 0).astype(int)
t = r59g_rng.normal(size=200000)                                                # Bayes error E[Phi(-|x.w| / s)], x.w ~ N(0, |w|^2)
bayes = {g: np.mean(norm.cdf(-np.abs(t) * np.linalg.norm(w) / s)) for g, w, s in (("majority", w_maj, 0.5), ("minority", w_min, 1.5))}
Xmaj, ymaj = r59_draw(5000, w_maj, 0.5); Xte_min, yte_min = r59_draw(20000, w_min, 1.5)
for n_min in (50, 200, 1000, 5000):
    errs = []
    for rep in range(20):
        Xm, ym = r59_draw(n_min, w_min, 1.5)
        Xall = np.r_[np.c_[Xmaj, np.zeros((5000, d)), np.zeros(5000)], np.c_[Xm, Xm, np.ones(n_min)]]          # group-specific slopes
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(Xall, np.r_[ymaj, ym])
        errs.append(1 - clf.score(np.c_[Xte_min, Xte_min, np.ones(len(yte_min))], yte_min))
    print(f"{n_min:5d} minority examples: minority test error {np.mean(errs):.3f} (Bayes error {bayes['minority']:.3f})")
Xm, ym = r59_draw(5000, w_min, 1.5)
pooled = LogisticRegression(max_iter=3000).fit(np.r_[Xmaj, Xm], np.r_[ymaj, ym])                       # one slope for both groups
print(f"pooled model without group-specific slopes, 5000 minority examples: minority test error {1 - pooled.score(Xte_min, yte_min):.3f} (bias)")
print(f"majority Bayes error {bayes['majority']:.3f}: the minority's floor is higher because its labels are noisier, not because of the model")
```

### How fair decisions change populations: delayed impact

Liu et al. (2018) model one step of feedback. An applicant with repayment probability $p$ who receives a loan sees their score change by $+c_{\uparrow}$ on repayment and $-c_{\downarrow}$ on default, an expected change of $pc_{\uparrow}-(1-p)c_{\downarrow}$. This is positive exactly when $p>c_{\downarrow}/(c_{\uparrow}+c_{\downarrow})$. If the lender selects the most creditworthy fraction $\beta$ of a group, the group's expected mean change is a concave function of $\beta$ (the "outcome curve"). It rises while the marginal applicant's $p$ exceeds the applicant break-even and falls afterwards. The lender's profit-maximising rate is set by its own break-even $p$, which generally differs from the applicant's. A fairness constraint that changes a group's selection rate can therefore have three outcomes relative to the unconstrained policy. It can improve the group's outcome, if it raises the rate toward the peak of the outcome curve. It can cause relative harm, if it overshoots the peak but the change is still positive. It can cause active harm, if the change becomes negative. Which outcome occurs depends on the score distributions and on the break-evens, not on the fairness criterion's name. The analysis shows that a static criterion such as demographic parity is not a guarantee of long-term benefit. It assumes the score change model, and the paper studies one step only.

In the laboratory, the applicant's break-even repayment probability is 0.60 and the lender's 0.80. Group B's profit-maximising selection rate is 0.171, and the rate beyond which further loans lower its mean score is 0.322. Lending to 17.1%, 32.2% and 55.3% of group B changed its expected mean score by $+0.1313$, $+0.1690$ and $+0.0872$. The lender's profit per applicant was $+0.0919$, $+0.0157$ and $-0.3781$. The last rate, which matches group A's profit-maximising rate as demographic parity would require, overshoots the peak. It gives group B less improvement than the unconstrained policy (relative harm) at a large cost to the lender.

```python
# Delayed impact (Liu et al., 2018): a loan to an applicant who repays with probability p changes their score by +c_up on
# repayment and -c_down on default, so lending to anyone with p < c_down / (c_up + c_down) lowers the group's expected score.
# A selection rate forced above that point (for example by demographic parity) can cause active harm.
import numpy as np
from scipy.stats import norm
c_up, c_down, profit_up, loss_down = 1.0, 1.5, 1.0, 4.0     # applicant break-even 0.6, lender break-even 0.8
p_break = c_down / (c_up + c_down)
grid = np.linspace(0, 1, 100001)
pop = {"A": norm.cdf(1.2 * norm.ppf(np.clip(1 - grid, 1e-9, 1 - 1e-9)) + 1.0), "B": norm.cdf(1.2 * norm.ppf(np.clip(1 - grid, 1e-9, 1 - 1e-9)) - 0.3)}  # sorted repayment probabilities
def r59_outcome(p_sorted, rate):
    k = int(rate * len(p_sorted)); sel = p_sorted[:k]
    return np.sum(sel * c_up - (1 - sel) * c_down) / len(p_sorted), np.sum(sel * profit_up - (1 - sel) * loss_down) / len(p_sorted)
print(f"break-even repayment probability for the applicant's score: {p_break:.2f}; for the lender's profit: {loss_down / (profit_up + loss_down):.2f}")
for g, p in pop.items():
    r_prof = np.mean(p > loss_down / (profit_up + loss_down)); r_harm = np.mean(p > p_break)
    print(f"group {g}: profit-maximising selection rate {r_prof:.3f}; rate beyond which further loans lower the group's mean score {r_harm:.3f}")
rate_B_dp = np.mean(pop["A"] > loss_down / (profit_up + loss_down))
for rate in (np.mean(pop["B"] > 0.8), np.mean(pop["B"] > p_break), rate_B_dp):
    dscore, prof = r59_outcome(pop["B"], rate)
    print(f"group B selection rate {rate:.3f}: expected change in group B's mean score {dscore:+.4f}, lender profit per applicant {prof:+.4f}")
print(f"(the last rate equals group A's profit-maximising rate, the rate demographic parity with A would require)")
```

### Arbitrariness: predictive multiplicity

Many models fit the same data almost equally well: the **Rashomon set**. For a given individual, different members of the set can make different decisions. Marx, Calmon and Ustun (2020) define *ambiguity*, the fraction of individuals whose prediction differs across near-optimal models, and *discrepancy*, the largest fraction on which any one near-optimal model differs from the deployed one. Cooper et al. (2024) measure arbitrariness through the variance of predictions across retrained models. They show that on common fairness benchmarks much of the apparent disparity between groups is within the range of this variance, so that some fairness interventions change little beyond noise. They propose ensembles that abstain when the decision would be arbitrary. For an individual, a decision that flips with the random seed or the bootstrap sample is not explained by any feature attribution of the deployed model. Reporting the stability of individual decisions, and abstaining or seeking more information where they are unstable, is part of a responsible decision system.

In the laboratory, 50 logistic regressions fitted to bootstrap resamples of 2,000 examples had test accuracy $0.717\pm0.004$ (range 0.710 to 0.725). Yet 24.8% of test applicants were accepted by some models and rejected by others, and 9.7% were decided differently by at least 20% of the models.

```python
# Predictive multiplicity: models that are equally accurate can disagree on many individuals. Logistic regressions fitted to
# bootstrap resamples of the same data have nearly identical accuracy, yet a share of applicants is accepted by some and
# rejected by others ("ambiguity"; Marx, Calmon and Ustun, 2020).
import numpy as np
from sklearn.linear_model import LogisticRegression
r59i_rng = np.random.default_rng(5907)
n, d = 2000, 15
X = r59i_rng.normal(size=(n, d)); w = r59i_rng.normal(size=d) * 0.4; y = (X @ w + r59i_rng.logistic(size=n) > 0).astype(int)
Xte = r59i_rng.normal(size=(5000, d)); yte = (Xte @ w + r59i_rng.logistic(size=5000) > 0).astype(int)
preds, accs = [], []
for b in range(50):
    idx = r59i_rng.integers(0, n, n); m = LogisticRegression(max_iter=2000).fit(X[idx], y[idx])
    preds.append(m.predict(Xte)); accs.append(m.score(Xte, yte))
preds = np.array(preds); frac = preds.mean(0)
print(f"50 bootstrap models: test accuracy {np.mean(accs):.3f} +- {np.std(accs):.3f} (range {min(accs):.3f} to {max(accs):.3f})")
print(f"test applicants whose decision differs across models (ambiguity) {np.mean((frac > 0) & (frac < 1)):.3f}; decided differently by at least 20% of models {np.mean((frac >= 0.2) & (frac <= 0.8)):.3f}")
```

### Research state, 2024–2026

For interpretability, the 2025 evaluations of sparse autoencoders are sobering. Kantamneni et al. (2025) found that SAE features did not improve linear probing over baselines in four difficult regimes (data scarcity, class imbalance, label noise and covariate shift). AxBench (Wu et al., 2025) found that prompting and fine-tuning outperformed representation-based steering, including SAEs. For concept detection, simple representation methods such as difference-in-means were strong. Paulo and Belrose (2025) found that SAEs trained on the same model and data with different seeds share only part of their features, for example 30% for one 131K-latent SAE on Llama 3 8B. These results are read here from abstracts, and Chapter 160 discusses the methods. Sharkey et al. (2025) survey the open problems. Chain-of-thought faithfulness and monitorability (Chen et al., 2025; Korbak et al., 2025) are treated in Chapter 160. For fairness, multicalibration has become a general tool for calibration and decision-making on many groups. Language-model decisions are evaluated by systematically varying demographic attributes across generated decision scenarios: Tamkin et al. (2023) generated prompts for 70 decision scenarios, found patterns of both positive and negative discrimination in some settings, and evaluated prompt-based mitigations. Regulation such as the EU AI Act (2024) imposes risk-management, data-governance and documentation obligations on high-risk systems. The specific legal requirements must be read from the texts themselves; they are not summarised here.

### Laboratory: verify an explanation and a fairness table

```python
import numpy as np

def product_score(points):
    return points[..., 0] * points[..., 1]

def midpoint_product_attribution(point, baseline, steps=32):
    delta = point - baseline
    midpoints = (np.arange(steps) + .5) / steps
    path = baseline + midpoints[:, None] * delta
    gradients = path[:, ::-1]  # d(x1*x2)/dx1 = x2, and conversely
    return delta * gradients.mean(axis=0)

point = np.array([2., 3.])
for baseline, expected in [(np.zeros(2), [3., 3.]), (np.array([2., 0.]), [0., 6.])]:
    attribution = midpoint_product_attribution(point, baseline)
    np.testing.assert_allclose(attribution, expected)
    np.testing.assert_allclose(attribution.sum(), product_score(point) - product_score(baseline))

tp, fp = np.array([[400, 80], [100, 180]])
fn, tn = np.array([[100, 20], [400, 720]])
np.testing.assert_allclose(tp / (tp + fn), [.8, .8])
np.testing.assert_allclose(fp / (fp + tn), [.2, .2])
np.testing.assert_allclose(tp / (tp + fp), [.8, 4 / 13])
print("Attribution completeness across baselines and fairness denominators passed.")
```

## Implementation laboratory

The laboratory has six parts. The Shapley part trains a small MLP on a synthetic regression in which feature 1 is correlated with feature 0 but unused by the target and feature 5 is irrelevant. The attribution and probing parts use a digits MLP. The influence part uses L2-regularized logistic regression, for which leave-one-out retraining by Newton's method is cheap and exact. The superposition part follows the toy model of Elhage et al. (2022). The fairness part generates lending-style data with group base rates 0.3 and 0.5, a signal feature that is noisier for the smaller group, and a feature that is a proxy for group membership.

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, itertools, math
from scipy.stats import spearmanr, pearsonr
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
torch.manual_seed(0); rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True); X = torch.tensor(X / 16.0, dtype=torch.float32); y = torch.tensor(y)
perm = torch.randperm(len(y)); tr, te = perm[:1300], perm[1300:]

# 1. Shapley values: exact enumeration, KernelSHAP, and the closed form for a linear model.
d = 6; Z = rng.normal(size=(2000, d)); Z[:, 1] = 0.9 * Z[:, 0] + 0.44 * Z[:, 1]           # features 0 and 1 correlated
t = np.sin(Z[:, 0]) + Z[:, 2] * Z[:, 3] + 0.5 * Z[:, 4]                                   # feature 5 unused, 1 only via correlation
mlp = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)); Zt, tt = torch.tensor(Z, dtype=torch.float32), torch.tensor(t, dtype=torch.float32)
opt = torch.optim.Adam(mlp.parameters(), 3e-3)
for _ in range(2000): loss = F.mse_loss(mlp(Zt)[:, 0], tt); opt.zero_grad(); loss.backward(); opt.step()
f = lambda A: mlp(torch.tensor(A, dtype=torch.float32))[:, 0].detach().numpy()
bg = Z[:100]                                                                             # background set for the interventional value function
def value(fn, x, S):                                                                     # v(S) = E_b f(x_S, b_{not S})
    A = bg.copy(); A[:, list(S)] = x[list(S)]; return fn(A).mean()
def exact_shapley(fn, x):
    v = {S: value(fn, x, S) for r in range(d + 1) for S in itertools.combinations(range(d), r)}; phi = np.zeros(d)
    for i in range(d):
        for S, vS in v.items():
            if i not in S: phi[i] += math.factorial(len(S)) * math.factorial(d - len(S) - 1) / math.factorial(d) * (v[tuple(sorted(S + (i,)))] - vS)
    return phi, v
def kernel_weight(s): return (d - 1) / (math.comb(d, s) * s * (d - s))                 # Shapley kernel for a coalition of size s
def kernel_shap(v, coalitions, weights):                                                 # weighted least squares with efficiency imposed exactly
    full, empty = v[tuple(range(d))], v[()]; Zm, w, yv = [], list(weights), []
    for S in coalitions:
        z = np.zeros(d); z[list(S)] = 1; Zm.append(z); yv.append(v[S] - empty)
    Zm, w, yv = np.array(Zm), np.array(w), np.array(yv)
    # eliminate phi_{d-1} = (full - empty) - sum of the others
    A = Zm[:, :-1] - Zm[:, -1:]; b = yv - Zm[:, -1] * (full - empty)
    sol = np.linalg.lstsq(np.sqrt(w)[:, None] * A, np.sqrt(w) * b, rcond=None)[0]; return np.append(sol, (full - empty) - sol.sum())
x0 = Z[1500]; phi, v = exact_shapley(f, x0)
print("exact Shapley values:", np.round(phi, 3), f"| sum {phi.sum():.4f} = f(x) - E f {f(x0[None])[0] - f(bg).mean():.4f}")
proper = [S for r in range(1, d) for S in itertools.combinations(range(d), r)]
print(f"KernelSHAP on all {len(proper)} proper coalitions: max |error| {np.abs(kernel_shap(v, proper, [kernel_weight(len(S)) for S in proper]) - phi).max():.1e}")
size_p = np.array([kernel_weight(s) * math.comb(d, s) for s in range(1, d)]); size_p /= size_p.sum()
def sample_coalitions(n):                                                                # draw sizes in proportion to total kernel mass, then a uniform subset
    return [tuple(sorted(rng.choice(d, s, replace=False))) for s in rng.choice(np.arange(1, d), n, p=size_p)]
for n in (16, 64, 256):
    errs = [np.abs(kernel_shap(v, cs, np.ones(n)) - phi).max() for cs in (sample_coalitions(n) for _ in range(200))]
    print(f"KernelSHAP with {n:3d} sampled coalitions: median max |error| {np.median(errs):.3f} (largest |phi| {np.abs(phi).max():.3f})")
wlin = rng.normal(size=d); flin = lambda A: A @ wlin
print("linear model: max |exact - w_i (x_i - mean_i)| =", f"{np.abs(exact_shapley(flin, x0)[0] - wlin * (x0 - bg.mean(0))).max():.1e}")
phis = np.array([exact_shapley(f, Z[1500 + k])[0] for k in range(40)])
print("mean |phi_i| over 40 points:", np.round(np.abs(phis).mean(0), 3))

# 2. Integrated gradients, gradient x input, and two sanity checks on a digits MLP.
def digits_mlp(train=True, seed=0):
    torch.manual_seed(seed); net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 10))
    if train:
        o = torch.optim.Adam(net.parameters(), 1e-3)
        for _ in range(300): l = F.cross_entropy(net(X[tr]), y[tr]); o.zero_grad(); l.backward(); o.step()
    return net
net, rnd = digits_mlp(), digits_mlp(train=False, seed=1)
with torch.no_grad(): print(f"digits MLP test accuracy {(net(X[te]).argmax(1) == y[te]).float().mean():.3f}")
def grad_x(model, x, c):
    x = x.clone().requires_grad_(); model(x)[:, c].sum().backward(); return x.grad
def integrated_gradients(model, x, c, base, m):
    a = (torch.arange(m) + 0.5) / m                                                       # midpoint rule on [0, 1]
    path = base + a[:, None] * (x - base); g = grad_x(model, path, c)
    return (x - base) * g.mean(0)
base = torch.zeros(64)
for m in (4, 16, 64, 256):
    errs = []
    for i in te[:50]:
        c = y[i].item(); ig = integrated_gradients(net, X[i], c, base, m)
        with torch.no_grad(): gap = (net(X[i:i + 1])[0, c] - net(base[None])[0, c]).item()
        errs.append(abs(ig.sum().item() - gap) / abs(gap))
    print(f"IG completeness, {m:3d} steps: median relative error {np.median(errs):.1e}")
rc_trained_rand, rc_input = [], []
for i in te[:100]:
    c = y[i].item(); gxi = (grad_x(net, X[i:i + 1], c) * X[i])[0]; gxr = (grad_x(rnd, X[i:i + 1], c) * X[i])[0]
    nz = X[i] > 0
    rc_trained_rand.append(spearmanr(gxi[nz].abs(), gxr[nz].abs())[0]); rc_input.append(spearmanr(gxi[nz].abs(), X[i][nz])[0])
print(f"sanity check: Spearman(|grad x input| trained, randomized net) = {np.mean(rc_trained_rand):.2f}; with the input itself {np.mean(rc_input):.2f}")
def deletion(model, scorer, k=10, n=200):                                                # zero the k top-ranked pixels, record the class-probability drop
    drops = []
    for i in te[:n]:
        c = y[i].item(); s = scorer(i, c); xi = X[i].clone(); xi[s.argsort(descending=True)[:k]] = 0
        with torch.no_grad(): drops.append((model(X[i:i + 1]).softmax(1)[0, c] - model(xi[None]).softmax(1)[0, c]).item())
    return np.mean(drops)
gen = torch.Generator().manual_seed(0)
for name, sc in [("integrated gradients", lambda i, c: integrated_gradients(net, X[i], c, base, 64)),
                 ("gradient x input", lambda i, c: (grad_x(net, X[i:i + 1], c) * X[i])[0]),
                 ("gradient magnitude", lambda i, c: grad_x(net, X[i:i + 1], c)[0].abs()),
                 ("random pixels", lambda i, c: torch.rand(64, generator=gen))]:
    print(f"deletion of 10 top pixels by {name:20s}: mean drop in class probability {deletion(net, sc):.3f}")

# 3. Influence functions vs exact leave-one-out retraining, L2-regularized logistic regression on 3 vs 8.
idx = torch.where((y == 3) | (y == 8))[0]; Xb = torch.cat([X[idx], torch.ones(len(idx), 1)], 1).double(); yb = (y[idx] == 8).double()
Xtr, ytr, Xq, yq = Xb[:250], yb[:250], Xb[250:], yb[250:]; lam = 0.1
def fit(Xm, ym, w=None):
    w = torch.zeros(65, dtype=torch.float64) if w is None else w.clone()
    for _ in range(30):                                                                  # Newton's method on sum of losses + lam/2 |w|^2
        p = torch.sigmoid(Xm @ w); g = Xm.T @ (p - ym) + lam * w; H = Xm.T @ (Xm * (p * (1 - p))[:, None]) + lam * torch.eye(65, dtype=torch.float64)
        w = w - torch.linalg.solve(H, g)
    return w, H
nll = lambda w, Xm, ym: F.binary_cross_entropy_with_logits(Xm @ w, ym, reduction="sum")
w_star, H = fit(Xtr, ytr)
q = int(torch.argmax(F.binary_cross_entropy_with_logits(Xq @ w_star, yq, reduction="none")))   # test point with the largest loss
g_test = Xq[q] * (torch.sigmoid(Xq[q] @ w_star) - yq[q]); G = Xtr * (torch.sigmoid(Xtr @ w_star) - ytr)[:, None]
pred = G @ torch.linalg.solve(H, g_test)                                                  # predicted change in test loss when removing i
actual = torch.tensor([nll(fit(torch.cat([Xtr[:i], Xtr[i + 1:]]), torch.cat([ytr[:i], ytr[i + 1:]]), w_star)[0], Xq[q:q + 1], yq[q:q + 1]) - nll(w_star, Xq[q:q + 1], yq[q:q + 1]) for i in range(len(Xtr))])
print(f"influence vs leave-one-out on test loss {nll(w_star, Xq[q:q+1], yq[q:q+1]):.3f}: Pearson {pearsonr(pred, actual)[0]:.4f}, "
      f"top-10 overlap {len(set(pred.argsort()[:10].tolist()) & set(actual.argsort()[:10].tolist()))}/10, largest |actual| {actual.abs().max():.3f}")

# 4. Linear probes and control tasks on the digits MLP's first hidden layer.
def probe_acc(feat, labels):
    clf = LogisticRegression(max_iter=3000, C=1.0).fit(feat[tr], labels[tr]); return clf.score(feat[te], labels[te])
with torch.no_grad(): H_tr, H_rnd = net[:2].forward(X).numpy(), rnd[:2].forward(X).numpy()
even = (y.numpy() % 2 == 0).astype(int); ctrl_maps = [rng.permutation([0] * 5 + [1] * 5) for _ in range(10)]
for name, feat in [("raw pixels", X.numpy()), ("trained hidden", H_tr), ("random hidden", H_rnd)]:
    ctrl = np.mean([probe_acc(feat, m[y.numpy()]) for m in ctrl_maps])
    print(f"probe on {name:15s}: 'even digit' {probe_acc(feat, even):.3f}, control (random class->label maps) {ctrl:.3f}")

# 5. Superposition in a toy model, and a sparse autoencoder that recovers the features.
n_feat, m_dim, p_on = 20, 5, 0.05; imp = 0.8 ** torch.arange(n_feat).float()
def sparse_batch(b): return torch.rand(b, n_feat) * (torch.rand(b, n_feat) < p_on)
torch.manual_seed(0); W = nn.Parameter(0.1 * torch.randn(m_dim, n_feat)); bt = nn.Parameter(torch.zeros(n_feat)); o = torch.optim.Adam([W, bt], 1e-2)
for _ in range(10000):
    xb = sparse_batch(1024); loss = (imp * (F.relu(xb @ W.T @ W + bt) - xb) ** 2).mean(); o.zero_grad(); loss.backward(); o.step()
norms = W.detach().norm(dim=0); print(f"toy model: {int((norms > 0.5).sum())} of {n_feat} features represented in {m_dim} dimensions; norms {[round(float(v), 2) for v in norms]}")
Wd = W.detach(); represented = torch.where(norms > 0.5)[0]
sae_enc, sae_dec = nn.Linear(m_dim, 40), nn.Linear(40, m_dim); o = torch.optim.Adam(list(sae_enc.parameters()) + list(sae_dec.parameters()), 3e-3)
for _ in range(20000):
    h = sparse_batch(1024) @ Wd.T; z = F.relu(sae_enc(h)); loss = ((sae_dec(z) - h) ** 2).sum(1).mean() + 3e-3 * (z * sae_dec.weight.norm(dim=0)).sum(1).mean()
    o.zero_grad(); loss.backward(); o.step()
dec = F.normalize(sae_dec.weight.detach(), dim=0); truth = F.normalize(Wd[:, represented], dim=0); cos = (truth.T @ dec).max(1).values
with torch.no_grad(): h = sparse_batch(4096) @ Wd.T; z = F.relu(sae_enc(h)); fvu = ((sae_dec(z) - h) ** 2).sum() / ((h - h.mean(0)) ** 2).sum()
print(f"SAE: {int((cos > 0.9).sum())} of {len(represented)} represented features matched by a decoder column with cosine > 0.9; "
      f"mean active latents {(z > 0).float().sum(1).mean():.2f}; fraction of variance unexplained {fvu:.1e}")

# 6. Group fairness on synthetic lending-style data with different base rates and a proxy feature.
N = 40000; A = (rng.random(N) < 0.3).astype(int); Y = (rng.random(N) < np.where(A == 1, 0.5, 0.3)).astype(int)
x1 = rng.normal(np.where(Y == 1, 1.0, -1.0), np.where(A == 1, 1.5, 1.0)); x2 = rng.normal(A, 0.5)  # noisier signal for group 1; x2 is a proxy for A
Xf = np.c_[x1, x2]; Xa = np.c_[x1, x2, A, x1 * A]; half = N // 2                        # Xa: aware, with a group-specific slope
def report(name, yhat):
    out = []
    for a in (0, 1):
        g = (A[half:] == a); yy, hh = Y[half:][g], yhat[g]
        out.append(dict(sel=hh.mean(), tpr=hh[yy == 1].mean(), fpr=hh[yy == 0].mean(), ppv=yy[hh == 1].mean()))
    accv = (yhat == Y[half:]).mean()
    print(f"{name:28s} acc {accv:.3f} | selection {out[0]['sel']:.3f}/{out[1]['sel']:.3f} | TPR {out[0]['tpr']:.3f}/{out[1]['tpr']:.3f} | "
          f"FPR {out[0]['fpr']:.3f}/{out[1]['fpr']:.3f} | PPV {out[0]['ppv']:.3f}/{out[1]['ppv']:.3f}")
    return out
lr_aware = LogisticRegression().fit(Xa[:half], Y[:half]); s_aware = lr_aware.predict_proba(Xa[half:])[:, 1]
lr_blind = LogisticRegression().fit(Xf[:half], Y[:half]); s_blind = lr_blind.predict_proba(Xf[half:])[:, 1]
lr_x1 = LogisticRegression().fit(x1[:half, None], Y[:half]); s_x1 = lr_x1.predict_proba(x1[half:, None])[:, 1]
print("group base rates P(Y=1|A=0), P(Y=1|A=1):", np.round([Y[half:][A[half:] == a].mean() for a in (0, 1)], 3))
r = report("aware (x1, x2, A, x1*A), t=0.5", (s_aware > 0.5).astype(int))
report("unaware (x1, x2), t=0.5", (s_blind > 0.5).astype(int)); report("x1 only, t=0.5", (s_x1 > 0.5).astype(int))
for a in (0, 1):                                                                          # Chouldechova's identity, checked per group
    pa = Y[half:][A[half:] == a].mean(); ra = r[a]
    print(f"group {a}: FPR {ra['fpr']:.4f} vs p/(1-p) (1-PPV)/PPV (1-FNR) = {pa / (1 - pa) * (1 - ra['ppv']) / ra['ppv'] * ra['tpr']:.4f}")
def ece(s, yy, bins=10):
    b = np.minimum((s * bins).astype(int), bins - 1); return sum(abs(s[b == k].mean() - yy[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any())
for name, sc in [("aware", s_aware), ("unaware", s_blind)]:
    print(f"calibration error by group ({name} score):", [round(ece(sc[A[half:] == a], Y[half:][A[half:] == a]), 4) for a in (0, 1)])
def thr_for_tpr(s, yy, target): return np.quantile(s[yy == 1], 1 - target)                 # equal opportunity by group-specific thresholds
ts = [thr_for_tpr(s_aware[A[half:] == a], Y[half:][A[half:] == a], 0.85) for a in (0, 1)]
report("equal opportunity (TPR 0.85)", (s_aware > np.where(A[half:] == 1, ts[1], ts[0])).astype(int))
ts = [np.quantile(s_aware[A[half:] == a], 1 - 0.35) for a in (0, 1)]
report("demographic parity (sel 0.35)", (s_aware > np.where(A[half:] == 1, ts[1], ts[0])).astype(int))
w_rw = np.array([(A[:half] == a).mean() * (Y[:half] == yv).mean() / ((A[:half] == a) & (Y[:half] == yv)).mean() for a, yv in zip(A[:half], Y[:half])])
lr_rw = LogisticRegression().fit(Xa[:half], Y[:half], sample_weight=w_rw)
report("reweighing (Kamiran-Calders)", (lr_rw.predict_proba(Xa[half:])[:, 1] > 0.5).astype(int))
```

**Measured results.** These are from one run on a CPU (about 35 s).

*Shapley values.* For one test point, the exact interventional Shapley values of the six features were $(-0.966,-0.014,-0.308,-0.083,0.596,-0.001)$, and their sum, $-0.7762$, equalled $f(x)-\mathbb{E}f$ to four decimals, as efficiency requires. KernelSHAP on all 62 proper coalitions reproduced them to $1.7\times10^{-8}$, which confirms the regression characterization. With sampled coalitions, the median of the largest error over the six features was 0.160, 0.071, and 0.037 for 16, 64, and 256 samples, a factor of about two per fourfold increase, the $1/\sqrt n$ rate of a Monte Carlo estimate. For a linear model, the exact values matched $w_i(x_i-\mathbb{E}[B_i])$ to $1.1\times10^{-15}$. Averaged over 40 points, the mean absolute Shapley values were 0.504, 0.348, 0.339, and 0.441 for the four features in the target, 0.012 for feature 1, and 0.001 for the irrelevant feature 5. Feature 1 has correlation 0.9 with feature 0 but receives almost nothing, because the network learned to read feature 0. The interventional value function is true to the model, and a conditional one would have given feature 1 a share of feature 0's credit.

*Gradient attributions.* The digits MLP had test accuracy 0.978. The median relative completeness error of integrated gradients, $`\vert\sum_i\mathrm{IG}_i-(f(x)-f(x'))\vert/\vert f(x)-f(x')\vert`$, was $9.9\times10^{-3}$, $2.5\times10^{-3}$, $5.2\times10^{-4}$, and $1.4\times10^{-4}$ with 4, 16, 64, and 256 midpoints. It fell by a factor of about four per fourfold increase, the $O(1/m)$ rate expected for the piecewise-constant integrand of a ReLU network, not the $O(1/m^2)$ rate of a smooth one. In the model randomization test, the rank correlation (over the nonzero pixels) between the magnitudes of gradient times input for the trained network and for a network with random weights was 0.39, and the correlation of the trained network's map with the input intensities themselves was 0.57. Much of what gradient times input shows is the input. Zeroing the 10 pixels ranked highest by integrated gradients reduced the probability of the true class by 0.973 on average, gradient times input by 0.972, gradient magnitude by 0.369, and random pixels by 0.078. Gradient magnitude did poorly because it often ranks background pixels, which are already zero, so deleting them changes nothing. The deletion test agrees with the zero baseline used by the two contribution methods, which favours them. A different "removal" value would test them differently.

*Influence functions.* For the test digit with the largest loss (2.680) under L2-regularized logistic regression on 3 versus 8, the influence predictions of the change in its loss from removing each of the 250 training examples had Pearson correlation 0.928 with exact leave-one-out retraining, and the ten examples predicted to be most helpful were exactly the ten found by retraining. The largest actual change was 1.246. For a convex, well-regularized model, one Hessian solve replaced 250 retrainings.

*Probes.* A linear probe for "the digit is even" reached 0.915 on raw pixels, 0.948 on the trained network's first hidden layer, and 0.936 on a randomly initialized network's hidden layer. The control tasks, random balanced maps from digit class to a binary label averaged over ten maps, reached 0.887, 0.928, and 0.904. The selectivities are 0.028, 0.020, and 0.032. The probe measures that digit identity is linearly decodable everywhere, not that the network computes parity, and the random network is as good a "parity representation" as the trained one.

*Superposition and sparse autoencoders.* The toy model with 20 features, activation probability 0.05, and importance $0.8^i$ represented 12 features in 5 dimensions, with column norms between 0.97 and 1.15 for features 0 to 11 and below 0.05 for the rest, the least important. A linear compression would represent 5. A sparse autoencoder with 40 latents, trained on the 5-dimensional hidden activations, had 11 of its decoder directions within cosine 0.9 of the 12 stored feature directions, used 4.54 active latents per input on average, and left a fraction $3.5\times10^{-5}$ of the variance unexplained.

*Fairness.* The groups' base rates were 0.301 and 0.484. A group-aware logistic model at threshold 0.5 had accuracy 0.829, selection rates 0.271 and 0.489, true-positive rates 0.723 and 0.749, false-positive rates 0.076 and 0.245, and positive predictive values 0.803 and 0.741. Its scores were calibrated within each group (binned calibration errors 0.008 and 0.018), yet the false-positive rate of the higher-base-rate group was three times larger. Chouldechova's identity reproduced both false-positive rates exactly from the base rates, PPVs, and TPRs (0.0762 and 0.2452). The unaware model, without the group attribute but with the proxy feature, selected at rates 0.264 and 0.444, and even a model using only the signal feature selected at 0.278 and 0.414, because the base rates differ. The unaware score was worse calibrated within groups (0.047 and 0.075), since it cannot represent the group-specific slope. Equal opportunity, with group thresholds set for a true-positive rate of 0.85, lowered accuracy to 0.810 and left false-positive rates of 0.155 and 0.389. Demographic parity at a selection rate of 0.35 lowered accuracy to 0.815 and produced true-positive rates of 0.834 and 0.588, so qualified members of the higher-base-rate group were rejected far more often. Reweighing moved the selection rates to 0.296 and 0.354 (disparate impact ratio 0.84, against 0.55 for the aware model) at accuracy 0.824. No intervention made all the rates equal, as the theorems predict.

## Interview questions with model answers

**"What is the difference between SHAP and LIME?"** Both fit a local additive surrogate to perturbations of the input. KernelSHAP uses the Shapley kernel, a squared loss, and no regularization, and with all coalitions it returns exactly the Shapley values, which satisfy efficiency, symmetry, dummy, and additivity. LIME uses a heuristic proximity kernel and sparsity, so its result has no such guarantees and depends on the kernel width. Both depend on how missing features are filled in.

**"Feature A is important in SHAP but the model's accuracy does not change when you drop it and retrain. Why?"** SHAP explains the trained model's use of a feature, not whether the information is needed. If A is correlated with B, the retrained model can read B instead. Attribution and retraining ablation answer different questions.

**"Why did a saliency method produce a nice-looking map for a randomly initialized network?"** Because the map is dominated by the input, for example its edges, rather than by the model. That is the failure the model randomization test detects, and it means the method is not faithful.

**"Derive the completeness property of integrated gradients."** Along the straight path $\gamma(\alpha)=x'+\alpha(x-x')$, the derivative of $f(\gamma(\alpha))$ is $`\sum_i(x_i-x'_i)\partial_if(\gamma(\alpha))`$. Integrating over $[0,1]$ gives $f(x)-f(x')$ on one side and $`\sum_i\mathrm{IG}_i`$ on the other.

**"How would you find mislabelled training examples that hurt a test prediction?"** Compute influence scores $\nabla L_{\mathrm{test}}^\top H^{-1}\nabla L_i$, or TracIn scores, rank the training examples by negative influence, and inspect the top ones. Validate a few by actually removing them and retraining.

**"A linear probe decodes syntax from layer 6 with 90% accuracy. Does the model use syntax?"** Not necessarily. Report selectivity against a control task to rule out memorization of word identity, compare with a random-network baseline, and test causally by removing the probe direction or by interchange interventions and checking the model's behaviour.

**"What is superposition, and why does it make interpretability hard?"** When features are sparse, a network can store more features than it has dimensions, in nearly orthogonal directions, and tolerate the interference because the features are rarely active together. Neurons then mix several features, so one must find directions, for example with sparse autoencoders.

**"Can a classifier be calibrated in every group and have equal false-positive rates?"** Not when base rates differ, unless it is perfect. Chouldechova's identity $\mathrm{FPR}=\frac{p}{1-p}\frac{1-\mathrm{PPV}}{\mathrm{PPV}}\mathrm{TPR}$ shows that equal PPV and TPR with different base rates $p$ force different FPRs.

**"We removed race from the features. Is the model fair?"** Not necessarily. Proxies such as postcode carry the information, and removing the attribute also removes the ability to measure disparities. Measure group metrics with the attribute held out of the model but available for auditing.

**"Which fairness criterion should we use?"** It depends on the decision and its harms. If false positives impose a burden (for example, detention), equal false-positive rates matter. If the score is used by humans as a probability, calibration within groups matters. If access to an opportunity is the issue, selection rates or true-positive rates matter. Since the criteria conflict when base rates differ, the choice must be made explicitly with stakeholders, and the report should show all the rates.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section and add four quantitative questions to the ten above.

**Q1 (math). "Compute the Shapley values of a linear model, and say why exact Shapley values are expensive in general."** For a set function $v$ over features, the Shapley value of feature $i$ is the average, over all orderings of the features, of the change in $v$ when $i$ is added to the features preceding it: $\phi_i=\sum_{S\subseteq F\setminus\lbrace i\rbrace}\frac{\vert S\vert!(\vert F\vert-\vert S\vert-1)!}{\vert F\vert!}[v(S\cup\lbrace i\rbrace)-v(S)]$. For a linear model $f(x)=w^\top x+b$ with the interventional value function $v(S)=\mathbb{E}[f(x_S,X_{\bar S})]$ (features outside $S$ replaced by draws from their marginal), every marginal contribution of feature $i$ equals $w_i(x_i-\mathbb{E}[X_i])$ regardless of $S$, so $\phi_i=w_i(x_i-\mathbb{E}[X_i])$, and the values sum to $f(x)-\mathbb{E}[f(X)]$ (the efficiency axiom). In general the sum has $2^{\vert F\vert-1}$ terms per feature, so exact computation is exponential; KernelSHAP estimates it by weighted regression over sampled coalitions, and TreeSHAP computes it exactly for tree ensembles in polynomial time. With correlated features, the interventional and conditional value functions give different answers, which is the source of several of the disagreements discussed in the short questions above. The laboratory computes exact Shapley values by enumeration and checks the linear formula.

**Q2 (math). "How does post-processing achieve equalized odds, and what does it cost?"** Equalized odds requires equal true-positive and false-positive rates across groups. Given a score $s$ and group membership $a$, Hardt, Price, and Srebro (2016) choose a group-specific (possibly randomized) threshold so that each group's operating point on its ROC curve is the same pair of rates: the feasible common points lie in the intersection of the groups' achievable ROC regions (the convex hulls of their curves, since randomizing between two thresholds interpolates linearly), and the optimal one minimizes expected loss within that intersection. Equal opportunity, requiring only equal true-positive rates, is the relaxation obtained by matching one rate. The costs are lower accuracy for the group whose curve must be moved below its best achievable point, randomized decisions for some individuals, and the need to use group membership at decision time, which may be legally restricted. Because a single score cannot generally satisfy calibration within groups and equalized odds simultaneously when base rates differ (the impossibility result in the short questions above), the choice of criterion is a policy decision, which post-processing implements but does not make.

**Q3 (stats). "A probe decodes part-of-speech tags from a layer with 97% accuracy. How do you know the probe is not doing the work?"** A sufficiently expressive probe can learn a task from almost any input representation that preserves token identity, so high accuracy alone shows that the information is recoverable, not that the model uses it. Hewitt and Liang (2019) proposed control tasks: assign each word type a random but consistent label and train the same probe; the probe's accuracy on the control task measures its capacity to memorize, and selectivity, the difference between task and control accuracy, measures what the representation contributes. In the laboratory, with random 32-dimensional embeddings of 300 word types and a random control label per type, an MLP probe reaches 100% accuracy on held-out tokens and a linear probe 37%, against 10% chance, although the representation contains no linguistic information at all. Simple (linear, low-rank) probes and comparisons with baseline representations (random networks, or the input embeddings) strengthen the inference. To show that the model uses the information, interventions are needed: remove or alter the encoded property, for example by projecting out the probe's direction (INLP or LEACE), and measure the effect on the model's behaviour; activation patching (Q4) is the general tool.

**Q4 (depth). "What is activation patching, and what can it establish?"** Run the model on a clean input and a corrupted input that differs in a controlled way (for example "The Eiffel Tower is in" against "The Colosseum is in"), then run the corrupted input again while replacing the activation of one component (a layer's residual stream at one position, one attention head, one MLP) with its value from the clean run, and measure how much of the clean behaviour (the probability of "Paris") is restored. Components whose patching restores the behaviour are causally sufficient carriers of the relevant information at that point in the computation; patching in the other direction tests necessity. Meng et al. (2022) used this "causal tracing" to localize factual recall in mid-layer MLPs at the subject's last token, and circuit analyses use path patching to trace how information flows between specific heads. The results depend on the choice of corrupted input and metric, components can compensate for each other, so a patch that does nothing does not prove irrelevance, and large effects in one component may coexist with redundant pathways. Patching establishes causal roles for the tested inputs, not a complete explanation of the model.

```python
# Checks for the interview answers of this section.
import numpy as np, itertools, math
rng = np.random.default_rng(0)

# Q1: exact Shapley values by enumeration equal w_i (x_i - E[X_i]) for a linear model with an interventional value function.
d = 4; w = rng.standard_normal(d); b = 0.3; Xbg = rng.standard_normal((5000, d)) + rng.standard_normal(d); x = rng.standard_normal(d)
f = lambda X: X @ w + b
def v(S):
    Z = Xbg.copy(); Z[:, list(S)] = x[list(S)]; return f(Z).mean()
phi = np.zeros(d)
for i in range(d):
    others = [j for j in range(d) if j != i]
    for r in range(d):
        for S in itertools.combinations(others, r):
            wgt = math.factorial(len(S)) * math.factorial(d - len(S) - 1) / math.factorial(d)
            phi[i] += wgt * (v(S + (i,)) - v(S))
print("Q1 enumeration:", np.round(phi, 5), " formula:", np.round(w * (x - Xbg.mean(0)), 5), " efficiency:", round(phi.sum(), 5), round(f(x[None])[0] - f(Xbg).mean(), 5))

# Q2: group-specific thresholds equalize true-positive rates for two groups with different score distributions.
n = 200_000; a = rng.random(n) < 0.5; y = rng.random(n) < np.where(a, 0.3, 0.5); s = y * 1.0 + rng.standard_normal(n) * np.where(a, 1.2, 0.8)
def tpr(th, g): return np.mean(s[(a == g) & y] > th)
t_shared = 0.5; print(f"Q2 shared threshold TPR: group A {tpr(t_shared, True):.3f}, group B {tpr(t_shared, False):.3f}")
target = 0.7; th = {g: np.quantile(s[(a == g) & y], 1 - target) for g in (True, False)}
print(f"Q2 group thresholds for TPR {target}: A {th[True]:.3f} -> {tpr(th[True], True):.3f}, B {th[False]:.3f} -> {tpr(th[False], False):.3f}")

# Q3: a control task: an expressive probe memorizes random labels by word type; a linear probe memorizes much less.
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
types = rng.integers(0, 300, 6000); emb = rng.standard_normal((300, 32)); X3 = emb[types] + 0.1 * rng.standard_normal((6000, 32))
control = rng.integers(0, 10, 300)[types]
for name, probe in (("linear", LogisticRegression(max_iter=2000)), ("MLP", MLPClassifier((256,), max_iter=500, random_state=0))):
    probe.fit(X3[:4000], control[:4000]); print(f"Q3 {name} probe accuracy on the control task (held-out tokens of seen types): {probe.score(X3[4000:], control[4000:]):.3f} (chance 0.1)")
```

**Q5 (depth). "A regulator asks you to equalise false-positive and true-positive rates across two groups for a deployed risk score. What is the best you can do, and what does it cost?"** Post-process the score with group-specific randomised thresholds. Each group can reach any point in the convex hull of its ROC curve, the points must coincide, and minimising expected error over the mixture weights is a linear programme (Hardt, Price and Srebro, 2016). The common point lies under the worse-separated group's curve, so the other group is randomised down to it. In the laboratory, error rose from 0.2067 to 0.2884 at the common point $(0.159,0.500)$. By the Lagrangian argument of Corbett-Davies et al. (2017), any constraint on group rates is optimally met by group-specific thresholds on the same calibrated score. The decision uses the group attribute explicitly, which raises the disparate-treatment question, and it does not repair the cause of the worse separation (noise, bias or variance for that group).

**Q6 (math). "Your model is calibrated on men and on women separately. Can it still be miscalibrated for older women?"** Yes. Calibration on groups does not imply calibration on their intersections, because errors of opposite sign in two subgroups can cancel within each marginal group. Multicalibration requires $\lvert\mathbb E[Y-p\mid X\in S,p=v]\rvert\le\alpha$ for every group in a rich collection, including intersections. It is achieved by repeatedly correcting the worst (group, prediction-bin) cell, which terminates because each correction lowers squared error by at least $\alpha^2\gamma$. In the laboratory, intersection calibration errors of 0.055 to 0.062 fell to 0.009 to 0.021 on held-out data, and the Brier score improved slightly (0.1862 to 0.1835).

**Q7 (depth). "Distributed alignment search found a one-dimensional subspace whose patching flips the model's answer as the hypothesised variable would. Is that subspace the mechanism?"** Not necessarily. A subspace can combine a direction that copies the variable but is never read with a dormant direction that is read but never active. Patching it activates the dormant pathway and changes the output, although no on-distribution computation uses it (Makelov, Lange and Nanda, 2024). In the laboratory, such a subspace reproduced half the output effect while each of its components alone reproduced none. Check that patched activations stay on the activation distribution, ablate the subspace's components separately, compare with read and write directions of the downstream weights, and test generalisation to inputs not used to find the subspace.

**Q8 (stats). "Two candidate credit models have the same accuracy. Does it matter which one you deploy?"** For individuals, possibly a great deal. Models in the Rashomon set can disagree on many people. In the laboratory, bootstrap-refitted logistic regressions with accuracy within 0.71 to 0.73 disagreed on 24.8% of applicants. The decision for those people is partly arbitrary: it depends on the sample and the seed, not on anything about them. Measure ambiguity across retrained or near-optimal models. Report it alongside group metrics, because disparities smaller than this variance are not reliable. Consider abstention or human review where decisions are unstable, and avoid attributing a deployed model's decision to a feature when an equally good model would decide otherwise.

```python
# Checks for Q5 and Q6.
import numpy as np
from scipy.stats import norm
# Q5: randomising between two thresholds traces the chord between their ROC points (FPR and TPR are linear in the mixture weight).
t1, t2, w59q = -0.5, 1.0, 0.3
pt = lambda t: np.array([norm.sf(t, -1), norm.sf(t, 1)])
print("Q5 mixture point", np.round(w59q * pt(t1) + (1 - w59q) * pt(t2), 4), "lies on the chord between", np.round(pt(t1), 4), "and", np.round(pt(t2), 4))
# Q6: calibrated marginals with a miscalibrated intersection: residual +0.1 on (a,b) and -0.1 on (a,not b), equal sizes.
res59q = {("a", "b"): 0.1, ("a", "not b"): -0.1, ("not a", "b"): -0.1, ("not a", "not b"): 0.1}
print("Q6 mean residual in group a", np.mean([res59q[("a", "b")], res59q[("a", "not b")]]), "in group b", np.mean([res59q[("a", "b")], res59q[("not a", "b")]]), "in a and b", res59q[("a", "b")])
```

## Exercises

**Exercise 59.1.** Prove that the Shapley value of a dummy feature is zero and that Shapley values satisfy efficiency.

*Solution.* A dummy feature has $v(S\cup\lbrace i\rbrace)=v(S)$ for all $S$, so every term of the sum is zero. For efficiency, write $\phi_i$ as the average over all $d!$ orderings $\pi$ of the marginal contribution of $i$ to the set of players preceding it in $\pi$. For a fixed ordering, the contributions of the players in order telescope: $\sum_i\big(v(P_i\cup\lbrace i\rbrace)-v(P_i)\big)=v(N)-v(\emptyset)$. Averaging over orderings preserves the sum.

**Exercise 59.2.** For $f(x)=x_1x_2$ with an interventional value function and a background with $\mathbb{E}[B_1]=\mathbb{E}[B_2]=0$ and $B_1$, $B_2$ independent, compute $\phi_1$ and $\phi_2$.

*Solution.* $v(\emptyset)=\mathbb{E}[B_1B_2]=0$, $v(\lbrace1\rbrace)=x_1\mathbb{E}[B_2]=0$, $v(\lbrace2\rbrace)=0$, $v(\lbrace1,2\rbrace)=x_1x_2$. Then $\phi_1=\frac12(v(\lbrace1\rbrace)-v(\emptyset))+\frac12(v(\lbrace1,2\rbrace)-v(\lbrace2\rbrace))=\frac12x_1x_2$, and $\phi_2=\frac12x_1x_2$ by symmetry. The pure interaction is split evenly.

**Exercise 59.3.** A ReLU network with no bias terms is positively homogeneous: $f(cx)=cf(x)$ for $c>0$. Show that integrated gradients with the zero baseline equals gradient times input.

*Solution.* Homogeneity implies that the gradient is constant along rays from the origin: differentiating $f(cx)=cf(x)$ with respect to $x$ gives $c\nabla f(cx)=c\nabla f(x)$, so $\nabla f(\alpha x)=\nabla f(x)$ for $\alpha>0$. Then $`\mathrm{IG}_i=x_i\int_0^1\partial_if(\alpha x)d\alpha=x_i\partial_if(x)`$. Completeness then says $\sum_ix_i\partial_if(x)=f(x)$, which is Euler's theorem for homogeneous functions of degree one.

**Exercise 59.4.** Derive the first-order change in the parameters of a regularized empirical risk minimizer when a training example is removed. When is the approximation exact?

*Solution.* The derivation in the text gives $\hat\theta_{-i}-\hat\theta\approx H^{-1}\nabla L(z_i,\hat\theta)$. It is not exact even for a quadratic objective, because removing the example also removes its own curvature from the Hessian. For ridge regression, with $H=\sum_jx_jx_j^\top+\lambda I$, the optimality conditions give $(H-x_ix_i^\top)(\hat\theta_{-i}-\hat\theta)=x_ir_i$ exactly, and the Sherman–Morrison formula then gives $\hat\theta_{-i}-\hat\theta=(H-x_ix_i^\top)^{-1}x_i\thinspace r_i$ with residual $r_i=x_i^\top\hat\theta-y_i$, which differs from the influence approximation by the factor $1/(1-h_{ii})$, where $h_{ii}=x_i^\top H^{-1}x_i$ is the leverage. Influence functions therefore underestimate the effect of high-leverage points.

**Exercise 59.5.** Prove that independence and sufficiency cannot both hold when $A$ and $Y$ are dependent.

*Solution.* See the proof in the text: under both, $P(Y\mid A=a)=\sum_rP(Y\mid R=r)P(R=r)$ does not depend on $a$.

**Exercise 59.6.** Group 0 has base rate 0.3 and group 1 has base rate 0.5. A classifier has $\mathrm{TPR}=0.8$ and $\mathrm{PPV}=0.75$ in both groups. Compute the false-positive rates.

*Solution.* Group 0: $\mathrm{FPR}=\frac{0.3}{0.7}\cdot\frac{0.25}{0.75}\cdot0.8=0.114$. Group 1: $\mathrm{FPR}=1\cdot\frac{0.25}{0.75}\cdot0.8=0.267$. The group with the higher base rate has more than twice the false-positive rate.

**Exercise 59.7.** Show that the reweighing weights $w(a,y)=P(a)P(y)/P(a,y)$ make $A$ and $Y$ independent in the weighted distribution.

*Solution.* The weighted joint is $\tilde P(a,y)\propto w(a,y)P(a,y)=P(a)P(y)$. Its total mass is $\sum_{a,y}P(a)P(y)=1$, so $\tilde P(a,y)=P(a)P(y)$, which is the product of the original marginals; these are also the marginals of $\tilde P$. Within each cell $(a,y)$ all examples get the same weight, so the conditional distribution of $X$ given $(a,y)$ is unchanged.

**Exercise 59.8.** Show that for a game with only pairwise interactions, averaging the marginal contributions of a permutation and its reverse gives the exact Shapley value.

*Solution.* With $v(S)=\sum_{i\in S}a_i+\sum_{\lbrace i,j\rbrace\subseteq S}b_{ij}$, feature $i$'s marginal contribution in ordering $\pi$ is $a_i+\sum_{j\prec_\pi i}b_{ij}$. In the reversed ordering, the features before $i$ are exactly those after it in $\pi$, so the sum of the two contributions is $2a_i+\sum_{j\ne i}b_{ij}$. Half of this is $a_i+\frac12\sum_jb_{ij}$, which is the Shapley value, because each pairwise interaction is shared equally between its two players.

**Exercise 59.9.** Verify that LEACE's map removes the cross-covariance with the concept.

*Solution.* With $\tilde x=W(x-\mu)$, the map is $r(x)-\mu=W^+(I-P)\tilde x$, so $\mathrm{Cov}(r(x),z)=W^+(I-P)\thinspace\mathrm{Cov}(\tilde x,z)=W^+(I-P)W\Sigma_{xz}$. Since $P$ projects onto the column space of $W\Sigma_{xz}$, $(I-P)W\Sigma_{xz}=0$.

**Exercise 59.10.** In the delayed-impact model, show that the group's expected score change is concave in the selection rate when applicants are selected in decreasing order of $p$.

*Solution.* Selecting the top fraction $\beta$ gives $\Delta(\beta)=\int_0^\beta(c_\uparrow p(u)-c_\downarrow(1-p(u)))\thinspace du$ with $p(u)$ non-increasing in rank $u$. Then $\Delta'(\beta)=(c_\uparrow+c_\downarrow)p(\beta)-c_\downarrow$ is non-increasing, so $\Delta$ is concave. It peaks where $p(\beta)=c_\downarrow/(c_\uparrow+c_\downarrow)$ and becomes negative only if the selection rate goes well past the peak.

**Exercise 59.11.** Why does an equalised-odds post-processor sometimes need randomisation?

*Solution.* Deterministic thresholds reach only the points on a group's ROC curve. The common operating point required for equal rates is generally on one group's curve but strictly inside the other's (under it). Points strictly inside the ROC hull are reached only by mixing two thresholds with probabilities $w$ and $1-w$, which moves linearly along the chord between their ROC points.

**Exercise 59.12.** An evaluation claims equal opportunity because both groups have the same acceptance rate. What counts would let you check the claim?

*Solution.* An acceptance rate divides the number selected by the number evaluated. Equal opportunity compares true-positive rates. For each group, count everyone with a positive outcome and the subset of those people who were selected. If outcomes are missing for unselected people, the reported acceptance rates cannot fill in that denominator. Evaluate independently collected outcomes where possible, and report how missing outcomes affect the comparison.

## Fundamentals and follow-up

### Attribution and group metrics

**Fundamentals.** In two groups, among actual positives, a classifier detects 60 of 100 and 18 of 20. Compute each true-positive rate.

**Follow-up.** An attribution method gives the same high score to a feature in most examples. Propose a test of whether that feature's information causally changes the model output.

### Worked solutions

**Fundamentals.** The rates are $60/100=0.6$ and $18/20=0.9$. The denominator is the number of actual positives in each group.

**Follow-up.** Intervene on the feature through a credible input edit or a controlled model intervention. Preserve other relevant information and compare output changes with matched control interventions. Repeat on a held-out set and report slices. Attribution is a starting hypothesis because the score alone does not determine the effects of altering the computation.

## Further reading

Molnar, *Interpretable Machine Learning* (free online book), for partial dependence, ALE, LIME, and SHAP in practice. Rudin, "Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead" (Nature Machine Intelligence 2019). Lou, Caruana, and Gehrke, "Intelligible models for classification and regression" (KDD 2012). Apley and Zhu, "Visualizing the effects of predictor variables in black box supervised learning models" (JRSS-B 2020). Shapley, "A value for n-person games" (1953). Lundberg and Lee, "A unified approach to interpreting model predictions" (NeurIPS 2017). Lundberg et al., "From local explanations to global understanding with explainable AI for trees" (Nature Machine Intelligence 2020). Chen, Janizek, Lundberg, and Lee, "True to the model or true to the data?" (2020). Janzing, Minorics, and Blöbaum, "Feature relevance quantification in explainable AI: a causal problem" (AISTATS 2020). Slack et al., "Fooling LIME and SHAP" (AIES 2020). Ribeiro, Singh, and Guestrin, "Why should I trust you?" (KDD 2016). Simonyan, Vedaldi, and Zisserman, "Deep inside convolutional networks" (2014). Sundararajan, Taly, and Yan, "Axiomatic attribution for deep networks" (ICML 2017). Selvaraju et al., "Grad-CAM" (ICCV 2017). Adebayo et al., "Sanity checks for saliency maps" (NeurIPS 2018). Hooker et al., "A benchmark for interpretability methods in deep neural networks" (NeurIPS 2019). Jain and Wallace, "Attention is not explanation" (NAACL 2019). Wiegreffe and Pinter, "Attention is not not explanation" (EMNLP 2019). Koh and Liang, "Understanding black-box predictions via influence functions" (ICML 2017). Basu, Pope, and Feizi, "Influence functions in deep learning are fragile" (ICLR 2021). Grosse et al., "Studying large language model generalization with influence functions" (2023). Pruthi et al., "TracIn" (NeurIPS 2020). Wachter, Mittelstadt, and Russell, "Counterfactual explanations without opening the black box" (2017). Karimi et al., "Algorithmic recourse: from counterfactual explanations to interventions" (FAccT 2021). Hewitt and Liang, "Designing and interpreting probes with control tasks" (EMNLP 2019). Kim et al., "TCAV" (ICML 2018). Geiger et al., "Causal abstractions of neural networks" (NeurIPS 2021). Meng et al., "Locating and editing factual associations in GPT" (NeurIPS 2022). Olsson et al., "In-context learning and induction heads" (2022). Wang et al., "Interpretability in the wild" (ICLR 2023). Nanda et al., "Progress measures for grokking via mechanistic interpretability" (ICLR 2023). Elhage et al., "Toy models of superposition" (2022). Bricken et al., "Towards monosemanticity" (2023). Templeton et al., "Scaling monosemanticity" (2024). Turpin et al., "Language models don't always say what they think" (NeurIPS 2023). The mechanistic interpretability review and open-problems papers collected as [B13](source:B13). Barocas, Hardt, and Narayanan, *Fairness and Machine Learning* ([B14](source:B14)), especially the chapter on classification, which contains the independence–separation–sufficiency framework and its proofs. Dwork et al., "Fairness through awareness" (ITCS 2012). Hardt, Price, and Srebro, "Equality of opportunity in supervised learning" (NeurIPS 2016). Chouldechova, "Fair prediction with disparate impact" (Big Data 2017). Kleinberg, Mullainathan, and Raghavan, "Inherent trade-offs in the fair determination of risk scores" (ITCS 2017). Kusner et al., "Counterfactual fairness" (NeurIPS 2017). Kamiran and Calders, "Data preprocessing techniques for classification without discrimination" (KAIS 2012). Agarwal et al., "A reductions approach to fair classification" (ICML 2018). Zhang, Lemoine, and Mitchell, "Mitigating unwanted biases with adversarial learning" (AIES 2018). Buolamwini and Gebru, "Gender shades" (FAT* 2018). Obermeyer et al., "Dissecting racial bias in an algorithm used to manage the health of populations" (Science 2019).

For the theory part: Bilodeau et al., "Impossibility theorems for feature attribution" ([arXiv:2212.11870](https://arxiv.org/abs/2212.11870)); Covert and Lee, "Improving KernelSHAP" ([arXiv:2012.01536](https://arxiv.org/abs/2012.01536)); Jethani et al., FastSHAP ([arXiv:2107.07436](https://arxiv.org/abs/2107.07436)); Bae et al., "If influence functions are the answer, then what is the question?" ([arXiv:2209.05364](https://arxiv.org/abs/2209.05364)); Basu, Pope and Feizi ([arXiv:2006.14651](https://arxiv.org/abs/2006.14651)); Park et al., TRAK ([arXiv:2303.14186](https://arxiv.org/abs/2303.14186)); Ilyas et al., datamodels ([arXiv:2202.00622](https://arxiv.org/abs/2202.00622)); Voita and Titov, MDL probing ([arXiv:2003.12298](https://arxiv.org/abs/2003.12298)); Pimentel et al., "Information-theoretic probing for linguistic structure" (ACL 2020); Ravfogel et al., INLP ([arXiv:2004.07667](https://arxiv.org/abs/2004.07667)); Belrose et al., LEACE ([arXiv:2306.03819](https://arxiv.org/abs/2306.03819)); Geiger et al., causal abstraction ([arXiv:2106.02997](https://arxiv.org/abs/2106.02997)) and distributed alignment search ([arXiv:2303.02536](https://arxiv.org/abs/2303.02536)); Makelov, Lange and Nanda ([arXiv:2311.17030](https://arxiv.org/abs/2311.17030)); Corbett-Davies et al., "Algorithmic decision making and the cost of fairness" ([arXiv:1701.08230](https://arxiv.org/abs/1701.08230)) and "The measure and mismeasure of fairness" ([arXiv:1808.00023](https://arxiv.org/abs/1808.00023)); Hardt, Price and Srebro ([arXiv:1610.02413](https://arxiv.org/abs/1610.02413)); Pleiss et al., "On fairness and calibration" ([arXiv:1709.02012](https://arxiv.org/abs/1709.02012)); Hébert-Johnson et al., multicalibration ([arXiv:1711.08513](https://arxiv.org/abs/1711.08513)); Dwork et al., outcome indistinguishability ([arXiv:2011.13426](https://arxiv.org/abs/2011.13426)); Gopalan et al., omnipredictors ([arXiv:2109.05389](https://arxiv.org/abs/2109.05389)); Chen, Johansson and Sontag, "Why is my classifier discriminatory?" ([arXiv:1805.12002](https://arxiv.org/abs/1805.12002)); Hashimoto et al., "Fairness without demographics" ([arXiv:1806.08010](https://arxiv.org/abs/1806.08010)); Liu et al., "Delayed impact of fair machine learning" ([arXiv:1803.04383](https://arxiv.org/abs/1803.04383)); Marx, Calmon and Ustun, "Predictive multiplicity in classification" ([arXiv:1909.06677](https://arxiv.org/abs/1909.06677)); Cooper et al., "Arbitrariness and social prediction" ([arXiv:2301.11562](https://arxiv.org/abs/2301.11562)); Kantamneni et al. ([arXiv:2502.16681](https://arxiv.org/abs/2502.16681)); Wu et al., AxBench ([arXiv:2501.17148](https://arxiv.org/abs/2501.17148)); Paulo and Belrose ([arXiv:2501.16615](https://arxiv.org/abs/2501.16615)); Sharkey et al., "Open problems in mechanistic interpretability" ([arXiv:2501.16496](https://arxiv.org/abs/2501.16496)); Tamkin et al. ([arXiv:2312.03689](https://arxiv.org/abs/2312.03689)). The 2023–2025 papers were read at the level of their abstracts.
