# Robustness, privacy, and data-centric machine learning

A validation score describes a model on one set of examples. In deployment the inputs can change, the labels can arrive late, and sensitive training records can affect what the model reveals. These are separate questions about the data and how the model is used. We will make the assumptions behind each question explicit, then use small calculations to show what can be guaranteed and what needs to be measured.

## Distribution shift

### Types of shift

Write the joint distribution as $p(x,y)=p(x)p(y\mid x)=p(y)p(x\mid y)$. **Covariate shift** changes $p(x)$ but keeps $p(y\mid x)$: a new hospital's patient mix, or night-time images for a daytime-trained detector. **Label (prior) shift** changes $p(y)$ but keeps $p(x\mid y)$: disease prevalence rising during an epidemic. **Concept shift** changes $p(y\mid x)$ itself: fraud patterns adapting to the detector, or a label definition changing. **Domain shift** in general changes everything, including the appearance of the inputs, and is treated in Chapter 58. Detecting which kind of shift occurred matters, because each has a different remedy, and concept shift can be detected only with fresh labels.

**Covariate shift and importance weighting.** If $p_{\text{test}}(y\mid x)=p_{\text{train}}(y\mid x)$ and the test support is covered by the training distribution, the test risk is a reweighted training risk:

```math
\mathbb{E}_{\text{test}}[\ell]=\mathbb{E}_{\text{train}}\Big[\frac{p_{\text{test}}(x)}{p_{\text{train}}(x)}\ell\Big].
```

The density ratio $w(x)$ is estimated without estimating densities by training a classifier to distinguish test inputs from training inputs: $w(x)=\frac{P(\text{test}\mid x)}{P(\text{train}\mid x)}\cdot\frac{n_{\text{train}}}{n_{\text{test}}}$. Importance weighting matters most for misspecified models. A well-specified, flexible model fit on the training support is already correct where it has data, while a misspecified model places its errors where training data are dense. The weights can have high variance, reducing the effective sample size $(\sum w)^2/\sum w^2$, and they are often clipped or flattened. Without support overlap, nothing can fix covariate shift. Regions of test space unseen in training are extrapolation.

**Label shift.** If $p(x\mid y)$ is fixed and only the priors change, the test posterior is the training posterior reweighted, $p_{\text{test}}(y\mid x)\propto p_{\text{train}}(y\mid x)\thinspace \pi_{\text{test}}(y)/\pi_{\text{train}}(y)$. The new priors can be estimated from unlabelled test data. **Black-box shift estimation** (Lipton et al., 2018) uses the training confusion matrix $C_{ij}=P_{\text{train}}(\hat y=i,y=j)$ and the distribution $\mu_i$ of predictions on test data: since $\mu=Cw$ with $w_j=\pi_{\text{test}}(j)/\pi_{\text{train}}(j)$, solve for $w$. The EM algorithm of Saerens et al. (2002) iterates posterior adjustment and prior re-estimation and requires calibrated probabilities.

### Adversarial examples

Small, deliberately chosen perturbations change neural network predictions while remaining imperceptible to humans (Szegedy et al., 2014). One explanation is linearity in high dimension. A perturbation $\delta=\epsilon\thinspace \mathrm{sign}(w)$ changes a linear score $w^\top x$ by $\epsilon\Vert w\Vert_1$, which grows with dimension even when each coordinate changes by only $\epsilon$ (Goodfellow, Shlens, and Szegedy, 2015). Another is that models rely on predictive but non-robust features in the data (Ilyas et al., 2019).

**Threat models.** A robustness claim is meaningless without the attacker's goal (untargeted or targeted misclassification), knowledge (white-box gradients, black-box queries, or transfer from a surrogate), capability (an $\ell_\infty$ ball of radius $\epsilon$, an $\ell_2$ ball, patches, physical-world changes, or semantic changes such as rotation and lighting), and access (inputs at test time, or training data for poisoning). **FGSM** takes one step, $x'=x+\epsilon\thinspace \mathrm{sign}(\nabla_x\mathcal{L}(\theta,x,y))$, the maximizer of the linearized loss over the $\ell_\infty$ ball. **PGD** (Madry et al., 2018) takes $K$ projected steps from a random start, $x^{k+1}=\Pi_{B_\epsilon(x)}\big(x^k+\alpha\thinspace \mathrm{sign}(\nabla_x\mathcal{L})\big)$, and is the standard strong first-order attack. Carlini–Wagner attacks optimize a margin objective with $\ell_2$ penalties. AutoAttack is an ensemble of parameter-free attacks used for standardized evaluation. Black-box attacks estimate gradients from queries or exploit transferability between models.

**Adversarial training** solves the saddle-point problem $\min_\theta\mathbb{E}\big[\max_{\delta\in B_\epsilon}\mathcal{L}(\theta,x+\delta,y)\big]$ by training on PGD examples generated on the fly. It is the most reliable empirical defence, at several times the training cost, and it typically lowers clean accuracy. TRADES trades clean against robust accuracy explicitly. Many proposed defences were later broken because they obscured gradients (non-differentiable preprocessing, randomness, or saturated softmaxes) rather than removing adversarial examples. Evaluation must use adaptive attacks designed against the specific defence, check that stronger attacks (more steps and restarts) do not lower accuracy further, and confirm that accuracy reaches zero at large $\epsilon$ (Athalye, Carlini, and Wagner, 2018; Tramèr et al., 2020).

**Certified robustness.** Certification proves that no perturbation within a radius changes the prediction. Interval bound propagation and linear relaxations (CROWN) bound network outputs over an input set. They are exact for small networks with verifiers, and loose but scalable when used in training. **Randomized smoothing** (Cohen, Rosenfeld, and Kolter, 2019) defines a smoothed classifier $g(x)=\arg\max_cP(f(x+\eta)=c)$ with $\eta\sim\mathcal{N}(0,\sigma^2I)$. If the top class has probability at least $p_A>\tfrac12$ under noise, then $g$ is constant within the $\ell_2$ radius

```math
R=\sigma\thinspace\Phi^{-1}(p_A),
```

in the two-class form of the bound. The probability is estimated by Monte Carlo with a one-sided confidence bound, so the certificate holds with high probability. It scales to ImageNet. It certifies $\ell_2$ balls naturally, $\ell_\infty$ only weakly in high dimension, and it costs many forward passes per prediction.

### Out-of-distribution detection

Deployed models receive inputs from outside the training distribution: unknown objects, corrupted sensors, or different populations. Detection scores include the maximum softmax probability (a baseline that is often overconfident on OOD inputs, because softmax confidence does not measure distance from the data), the energy score $-\log\sum_ce^{z_c}$ (Liu et al., 2020), feature-space distances (Mahalanobis distance to class-conditional Gaussians in penultimate-layer features, and $k$-nearest-neighbour distances), ensemble disagreement (Chapter 55), and outlier exposure (training with an auxiliary outlier set to push down confidence). Evaluation reports AUROC and the false-positive rate at 95% true-positive rate on near-OOD data (similar but novel classes), which is much harder than far-OOD data (different domains). An OOD detector tuned on one outlier set does not guarantee detection of others. Responses to detected OOD inputs, such as abstention, escalation, or conservative fallbacks, are part of the system design (Chapter 55).

### Poisoning and backdoors

Training-time attackers insert examples that degrade the model generally (availability poisoning) or that implant a **backdoor**: a trigger pattern, such as a small patch or a phrase, causes a chosen output, while clean accuracy is unaffected (Gu et al., 2017). Web-scale data make poisoning practical: source content can change between collection, verification and training. Pin dataset versions and record content provenance so a changed source can be investigated. [Carlini et al., 2024](https://arxiv.org/abs/2302.10149). Defences include data provenance and filtering, detecting anomalous clusters in activation space (spectral signatures), fine-pruning, robust training, and certified defences that bound the influence of few examples. Backdoors in pretrained models and LLMs (sleeper agents) can survive fine-tuning, which makes supply-chain integrity of models and data a security concern.

### Practice with a region missing from training

There are two regions, A and B. The source data put probabilities $0.8$ and $0.2$ on the regions, while deployment puts probability $0.5$ on each. Suppose the model's conditional error rates are $0.1$ in A and $0.4$ in B, and these rates transfer to deployment. Source error is $0.8(0.1)+0.2(0.4)=0.16$. To estimate deployment error using the labeled source data, weight source examples from A by $0.5/0.8$ and examples from B by $0.5/0.2$. The new weighted error is $0.5(0.1)+0.5(0.4)=0.25$. The weighting works because each deployment region is represented in the source and because conditional error transfers within a region. If B has no source examples at all, its weight is undefined and this calculation cannot estimate B's error. Collect labeled examples from B or state a defensible extra assumption before estimating overall deployment error.

## Privacy

### Differential privacy

Suppose a team wants to release the number of people who answered “yes” to a survey. Releasing the exact count can expose the answer of a person whose participation is the only difference between two possible data sets. Differential privacy measures how much the *distribution* of a randomized release can change between those data sets.

Write $D\sim D'$ when the data sets are neighbors. For this example they differ by adding or removing one person's record. If one person can contribute many rows, define neighbors at the person level and limit that person's total contribution. These definitions lead to different guarantees.

A randomized mechanism $M$ is $(\epsilon,\delta)$-differentially private if for every neighboring pair and every measurable set $S$ of possible released outputs,

```math
P(M(D)\in S)\le e^\epsilon P(M(D')\in S)+\delta.
```

The probability is over the mechanism's randomness. Because the condition holds for each ordered pair, it also holds with $D,D'$ exchanged. The parameter $\epsilon$ controls the multiplicative change, while $\delta$ is additive slack. For example, with $\epsilon=\log 2$ and $\delta=0$, an event that occurs with probability $0.2$ on $D'$ has probability at most $0.4$ on $D$ and at least $0.1$ by the reverse inequality. The guarantee concerns what changes when the data set changes by one record. Other information can still reveal facts about that person.

For a real-valued statistic $f$, let $\Delta_1=\sup_{D\sim D'}|f(D)-f(D')|$ be its sensitivity. A release $M(D)=f(D)+Z$ with Laplace noise $Z$ of scale $b=\Delta_1/\epsilon$ has density proportional to $\exp(-|z-f(D)|/b)$ at a released value $z$. The log density ratio between neighboring inputs is $(|z-f(D')|-|z-f(D)|)/b$. The triangle inequality bounds its numerator by $|f(D')-f(D)|\le\Delta_1$. The density ratio is therefore at most $e^\epsilon$. Integrating that pointwise inequality over any output set proves pure $(\epsilon,0)$-DP. In the survey example the count can change by at most one, so $\Delta_1=1$ and the scale is $1/\epsilon$.

A function of a private release inherits its guarantee as long as it uses only that release and independent randomness. For a deterministic function, any set of final outputs corresponds to its preimage under the function, and the original guarantee already covers that set. Releasing several separately private outputs about the same people incurs cumulative privacy loss. Basic composition adds the individual $\epsilon$ values and the individual $\delta$ values. Training with many noisy updates often uses a tighter accountant. The accountant's result depends on the neighboring relation, how contributions were clipped, how samples were selected, and which outputs were actually released.

For a vector statistic one can instead use independent Gaussian noise by coordinate. Calibrate it to the $\ell_2$ sensitivity $\Delta_2=\sup_{D\sim D'}\Vert f(D)-f(D')\Vert_2$. A classical sufficient calibration for $0< \epsilon<1$ and $0< \delta<1$ is noise standard deviation at least $\Delta_2\sqrt{2\log(1.25/\delta)}/\epsilon$. The next section uses Gaussian noise inside training, where the complete guarantee also requires composition over the steps.

### DP-SGD

Training a model with DP (Abadi et al., 2016) requires bounding each example's influence on each update and adding noise. For each example in a batch, compute the gradient $g_i$ and clip it, $\bar g_i=g_i\min(1,C/\Vert g_i\Vert_2)$. Then sum, add Gaussian noise $\mathcal{N}(0,\sigma^2C^2I)$, divide by the expected batch size, and take a step. With batches formed by Poisson sampling with rate $q$, privacy amplification by subsampling makes each step much more private than the noise alone. A **Rényi DP accountant** tracks the cumulative privacy loss over $T$ steps. RDP of order $\alpha$ composes additively, and for integer $\alpha$ the subsampled Gaussian has

```math
\epsilon_{\text{RDP}}(\alpha)=\frac{1}{\alpha-1}\log\sum_{k=0}^\alpha\binom\alpha k(1-q)^{\alpha-k}q^k\exp\Big(\frac{k^2-k}{2\sigma^2}\Big),
```

converted at the end by $\epsilon=\min_\alpha\big(T\epsilon_{\text{RDP}}(\alpha)+\log(1/\delta)/(\alpha-1)\big)$ (Mironov, Talwar, and Zhang, 2019). The laboratory illustrates the arithmetic. Its training loop and the assumptions of a fixed-step accountant are compared below. Per-example gradients are computed efficiently with `vmap` (Chapter 47). Practical issues include a utility cost that grows as $\epsilon$ shrinks and is larger for small datasets; batch size and number of epochs affect both optimization and the privacy accountant. Increasing either does not guarantee better utility at the same privacy budget; BatchNorm mixes examples and must be replaced (GroupNorm); hyperparameter tuning itself consumes privacy if done on private data; and pretraining on public data followed by DP fine-tuning gives much better utility. $\delta$ should be well below $1/n$. Report both privacy parameters together with the unit of adjacency, sampling rule and number of steps. A bound on pure-DP likelihood ratios has a different interpretation from approximate DP with additive slack.

### Practice with the clipping threshold and the neighboring data set

Suppose a step clips each individual gradient $g$ to a vector with Euclidean norm at most $C=2$. Keep the model state fixed for this step and add the clipped vectors. Under add/remove adjacency, changing one person's contribution changes the sum by at most 2, provided that person is represented by one clipped vector. The bound is attained if a vector of length 2 is added. Under replacement adjacency, one vector $u$ is replaced by another $v$, and the change is $v-u$. The triangle inequality gives $\Vert v-u\Vert_2\le\Vert v\Vert_2+\Vert u\Vert_2\le4$. Opposite vectors of length 2 attain that second bound.

If the mechanism divides the sum by a public constant $B=16$, divide the sensitivity bound by 16 as well. The two bounds for the scaled sum are $0.125$ and $0.25$. A mean that divides by the actual private batch size is a different mechanism, since an added row changes the denominator too. The Gaussian noise scale and privacy accounting must agree on whether the operation is a sum or a scaled sum, what counts as a neighbor, and how the batch is sampled. [Abadi et al., Deep Learning with Differential Privacy](https://arxiv.org/abs/1607.00133).

### Choose what one neighboring change protects

A row can be a transaction, visit, image, message, or gradient contribution. A person might contribute many rows. If the required guarantee is for a person joining or leaving, adjacent data sets differ by that person's entire contribution. This is a different neighboring relation from adding or removing one row. State it before deciding what to sample and clip. [NIST SP 800-226, Section 2](https://csrc.nist.gov/pubs/sp/800/226/final).

**Worked example.** A user can submit up to three reports. If each report is represented by a vector clipped to length 2, the sum changes by up to 6 upon adding or removing a user: three vectors of length 2 may point in the same direction. If you instead combine a user's reports first and then clip the aggregate to length 2, the user-level sensitivity is at most 2. That changes both the statistic and its noise calibration. If you sample individual reports, the probability of including a user depends on the number of reports they submitted. An accountant for independent sampling of users should only be used when users are the sampling units.

There is also a way to interpret an existing row-level guarantee. Suppose a mechanism is $(\epsilon,\delta)$-DP for one row, and another data set differs in $m$ rows. Chain the inequalities along intermediate data sets that change one row at a time:

```math
P_0(S)\le e^\epsilon P_1(S)+\delta
\le e^{2\epsilon}P_2(S)+(1+e^\epsilon)\delta.
```

After $m$ changes, the exponent is $m\epsilon$ and the additive term is $\delta\sum_{j=0}^{m-1}e^{j\epsilon}$. For a row-level $(0.2,10^{-6})$ release and a known cap of five rows per person, this gives the person-level bound $(1,7.76\times10^{-6})$. It is a bound for one release under the stated cap. Releasing another privately computed summary still incurs composition. Making a chart from the same private summary is postprocessing when the chart code has no access to the underlying data.

### Match the privacy accountant to the training step

Decide which entity is protected. If one person can contribute many rows, row-level clipping bounds the effect of one row. For a person-level claim, one possible design treats the person as the sampled unit, aggregates their contribution inside each step and clips that aggregate to the stated norm bound. Make the same choice in the sampling rate, sensitivity and accounting.

In a fixed schedule of $T$ Poisson sampling attempts, each protected unit is independently included with probability $q$ at each attempt. If there are $n$ eligible units, an attempt is empty with probability $(1-q)^n$. With three eligible units and $q=1/2$, that happens with probability $1/8$. The clipped sum is then zero, and the prescribed mechanism still adds fresh Gaussian noise and divides by its public scaling constant. Accounting composes over the $T$ planned attempts. The chapter's teaching demonstration skips empty draws and counts nonempty updates. That behavior differs from the fixed schedule just described. Treat its printed values as illustrations, and match the actual sampler and update policy to a vetted accountant before reporting a production guarantee.

The two endpoint sampling rates also have simple interpretations. When $q=0$, a fixed noise-only update is independent of the data and spends zero privacy budget. When $q=1$, everyone participates and the step uses the ordinary Gaussian bound for the chosen sensitivity. For sensitivity $C$ and noise standard deviation $\sigma C$, its Rényi cost at order $\alpha>1$ is $\alpha/(2\sigma^2)$. This value assumes add-or-remove adjacency with one clipped contribution. [NIST SP 800-226](https://csrc.nist.gov/pubs/sp/800/226/final).

### Federated learning

Federated averaging (McMahan et al., 2017) trains on data that stay on clients (phones and hospitals). The server sends the model, each sampled client takes several local SGD steps, and the server averages the updates weighted by client data size. Communication falls by the number of local steps, but with **non-IID** clients, whose label or feature distributions differ, local models drift toward their own optima ("client drift"), which slows or biases convergence. FedProx adds a proximal term to the local objective, and SCAFFOLD uses control variates to correct the drift. Federated learning is not private by itself: updates can leak data through gradient inversion, which reconstructs inputs from gradients, especially for small batches. **Secure aggregation** uses pairwise masks that cancel in the sum (with secret sharing to handle dropouts), so the server sees only the aggregate. Combining it with DP noise on the aggregate (distributed DP) protects against the server and against other clients. Systems issues include stragglers, partial participation, heterogeneous devices, and Byzantine clients, which call for robust aggregation (median or trimmed mean).

### Privacy attacks

**Membership inference** decides whether a record was in the training set, using the fact that models fit training points better. The simplest attack thresholds the loss. Shadow-model attacks and the likelihood-ratio attack (LiRA; Carlini et al., 2022) calibrate per-example difficulty and are far stronger, especially at low false-positive rates, where they should be evaluated: TPR at 0.1% FPR, not average AUC. Overfitting increases vulnerability, and DP bounds it. **Model inversion** reconstructs representative inputs of a class. **Training-data extraction** recovers verbatim training sequences from language models by sampling and ranking by likelihood (Carlini et al., 2021), and memorization grows with model size, duplication in the data, and context length. Deduplication of training data reduces it. **Attribute inference** predicts sensitive attributes. Machine **unlearning** attempts to remove an individual's influence after training. Exact unlearning by retraining is expensive, sharded training (SISA) makes retraining cheaper, and approximate unlearning is hard to verify.

## Data-centric machine learning

**Define the target operationally.** A label must correspond to the decision the model supports. "Fraud" may mean a confirmed chargeback after 90 days, which arrives late and is censored for recent transactions. "Relevant" depends on annotator instructions. Proxy labels (clicks for satisfaction, arrests for crime) encode the biases of the process that produced them (Chapter 59). Document the label definition, its delay, and its known errors.

**Label noise.** With class-conditional noise, the observed label $\tilde Y$ relates to the true label through a transition matrix $T_{ij}=P(\tilde Y=j\mid Y=i)$. If $T$ is known or estimated (from anchor points with near-certain clean posteriors, or from a small clean set), **forward correction** trains with $\tilde p=T^\top p_\theta$, the model's clean prediction mapped through the noise, under the usual cross-entropy. This is consistent for the clean posterior (Patrini et al., 2017). **Confident learning** (Northcutt, Jiang, and Chuang, 2021) estimates the joint distribution of noisy and true labels from out-of-sample predicted probabilities with per-class thresholds and flags likely mislabelled examples for review. Applied to standard test sets, it found that about 3.4% of labels across ten benchmarks were wrong, enough to change model rankings. Robust losses (symmetric losses and generalized cross-entropy), early stopping (networks fit clean labels before memorizing noise), and co-teaching provide implicit robustness.

### Measure agreement and check the labels themselves

Two annotators can agree frequently because both default to the majority class. In 100 double-labelled items, suppose they both choose negative on 85 and both choose positive on five. In the remaining ten, each chooses positive while the other chooses negative five times. Raw agreement is 90%. Each annotator uses the negative label 90% of the time and the positive label 10%. Independent decisions with those same marginals would agree with probability $0.9^2+0.1^2=0.82$. Cohen's kappa normalizes the observed agreement $A$ above this baseline $E$ by the room for improvement:

```math
\kappa=\frac{A-E}{1-E}
      =\frac{0.90-0.82}{1-0.82}\approx0.444.
```

The chance baseline is a model based on the observed marginal label frequencies. Kappa depends on the class mix and is undefined when $E=1$. Report the confusion table and class-specific disagreements as well. If the intended target is clinical urgency but the instructions ask annotators to match what was historically scheduled, even perfect agreement can enforce the wrong target. Check validity against independently adjudicated examples, monitor changes in annotator agreement over time, and record whether annotators saw a model suggestion before labeling. [Cohen, 1960](https://doi.org/10.1177/001316446002000104).

**Weak supervision.** Several heuristic labelling functions (keyword rules, distant supervision from knowledge bases, other models) vote, abstain, and conflict. A generative label model (Snorkel) estimates their accuracies and correlations without ground truth from their agreement patterns and produces probabilistic labels for training a discriminative model that generalizes beyond the rules. Large language models now serve as labelling functions or annotators, which demands agreement checks against human labels.

**Active learning.** When labels are expensive, choose which examples to label. Strategies include uncertainty sampling (least confident, margin, or entropy), query-by-committee and BALD (epistemic uncertainty, Chapter 55), diversity-based core-sets, and combinations, applied in batches for practicality. Pitfalls include sampling bias (the labelled set no longer represents the population, which biases evaluation, so keep a random held-out set), cold start, and outliers attracting queries. Gains over random sampling are real but often smaller than claimed, and they depend on the model and the budget.

**Leakage taxonomy.** *Target leakage* occurs when a feature encodes the label or post-outcome information, such as "treatment administered" when predicting diagnosis. *Train–test contamination* is caused by duplicates or near-duplicates across splits (common with web images and text), by patients, users, or sessions appearing in both splits (split by entity, Chapter 11), and by preprocessing fit on all data. *Temporal leakage* uses future information (Chapter 53). *Benchmark contamination* occurs when test sets appear in pretraining data (Chapter 37). Leakage often shows up as performance that is too good, so the right response to a surprisingly strong result is to look for it.

**Deduplication.** Exact hashes catch exact duplicates. MinHash with locality-sensitive hashing over shingles estimates Jaccard similarity for near-duplicate text at scale, and embedding similarity catches semantic duplicates in images. Deduplication improves language-model training efficiency and reduces memorization (Lee et al., 2022). Deduplicating between training and evaluation sets is essential for valid measurement.

**Monitoring and error analysis.** In production, monitor input feature distributions (the population stability index $\sum(a_i-e_i)\log(a_i/e_i)$ over bins, or KL and Wasserstein distances), embedding drift, prediction distributions, calibration once labels arrive, and data-quality checks (schema, missingness, and ranges). Alerts need thresholds that account for seasonality and multiple testing. **Error slicing** breaks aggregate metrics down by cohort (region, device, language, demographic group, and input type), because a 1% average error can hide a 20% error on an important slice. Slice discovery methods search for coherent high-error subsets automatically. Fixes are usually targeted data collection or relabelling for the failing slice, not architecture changes. **Synthetic data** can augment rare cases and protect privacy, but it inherits the generator's biases, can lack the long tail, and can provide false reassurance if used for evaluation. Synthetic data generated with DP carries formal guarantees, and synthetic data without DP may still memorize.

## Mechanisms in depth: guarantees as numbers

Robustness and privacy claims are often stated in a form that sounds strong and turns out weak once a number is attached. This section translates the main guarantees into concrete quantities: what an $\epsilon$ means for an attacker, what clipping does to DP-SGD's gradient, how large an adversarial effect a tiny perturbation produces in high dimension, how a smoothing certificate is computed from samples, and how shifted distributions are corrected.

### Randomized response: the simplest private mechanism

To estimate the fraction $\pi$ of people with a sensitive attribute, ask each person to answer truthfully with probability $p>\frac12$ and to lie otherwise. For any individual, the ratio of the probabilities of a given answer under the two possible true values is at most $p/(1-p)$, so the mechanism is $\epsilon$-DP with $\epsilon=\log\frac{p}{1-p}$. With $p=0.75$, $\epsilon=\log3\approx1.1$. The observed fraction of "yes" answers is $\lambda=p\pi+(1-p)(1-\pi)$, so the unbiased estimator is

```math
\hat\pi=\frac{\hat\lambda-(1-p)}{2p-1},\qquad
\mathrm{Var}[\hat\pi]=\frac{\lambda(1-\lambda)}{n(2p-1)^2}.
```

At $p=0.75$ the factor $(2p-1)^{-2}=4$ means four times the variance of a non-private survey with the same $\lambda$ variability, so roughly four times as many respondents for the same precision. The example makes the privacy-utility trade-off concrete: stronger privacy, $p$ closer to $\frac12$, inflates variance like $(2p-1)^{-2}$, which diverges as $\epsilon\to0$.

### What $\epsilon$ means for a membership-inference attacker

Differential privacy implies a hypothesis-testing bound (Kairouz, Oh and Viswanath, 2015): any test that tries to decide whether a given record was in the training set satisfies

```math
\mathrm{TPR}\le e^\epsilon\thinspace\mathrm{FPR}+\delta.
```

Membership-inference attacks are rightly evaluated at low false-positive rates, so evaluate the bound there. At $`\mathrm{FPR}=0.1\%`$ and $\delta=10^{-6}$, $\epsilon=1$ allows a true-positive rate of at most about $`0.27\%`$, a strong guarantee. $\epsilon=8$, a value seen in deployed systems, allows $`e^8\times0.1\%\approx298\%`$, which is vacuous: the bound permits a perfect attacker at that false-positive rate. Large-$`\epsilon`$ deployments therefore rely on the fact that real attacks are far weaker than the worst case the bound permits, and on accounting that tightens the bound for specific mechanisms, not on the bound itself. Auditing a DP implementation by running strong membership attacks against it gives an empirical lower bound on the effective $\epsilon$; finding a much larger leakage than the claimed $\epsilon$ allows indicates a bug in the implementation or the accounting.

### Clipping biases DP-SGD's gradient

DP-SGD clips each per-example gradient to norm at most $C$. The average of clipped gradients is not the clipped average, and it is not an unbiased estimate of the true gradient. With two examples whose gradients are $g_1=(10,0)$ and $g_2=(0,1)$, the true mean is $(5,0.5)$, pointing mostly along the first axis. With $C=1$, the clipped gradients are $(1,0)$ and $(0,1)$, whose mean $(0.5,0.5)$ points at 45 degrees: clipping has removed the dominance of the large-gradient example. Clipping thus reweights examples toward those with small gradients, which is a systematic bias, not noise. It also explains a fairness concern: examples from underrepresented groups often have larger gradients, are clipped more, and are learned less (Bagdasaryan et al., 2019).

The noise added to the averaged gradient has standard deviation $\sigma C/B$ per coordinate for batch size $B$, while the clipped signal has magnitude at most $C$. Larger batches therefore improve the signal-to-noise ratio of each step. With fixed sampling rate and number of epochs, the privacy cost depends mainly on $\sigma$ and the number of steps, so practitioners use very large batches with correspondingly fewer steps. Choosing $C$ near the median per-example gradient norm balances the clipping bias against the noise scale, since the noise grows with $C$.

### Adversarial effects grow with dimension

For a linear score $w^\top x$ on an ImageNet-sized input with $d=224\times224\times3=150{,}528$ coordinates, suppose each weight has magnitude $0.01$. The worst-case $\ell_\infty$ perturbation of size $\epsilon=1/255$, one intensity level per pixel, changes the score by

```math
\epsilon\Vert w\Vert_1=\frac{150{,}528\times0.01}{255}\approx5.9,
```

enough to flip a logit margin of several units, although no single pixel changes visibly. The same perturbation budget measured in $\ell_2$ norm is $\epsilon\sqrt d\approx1.5$, which explains why $\ell_\infty$ and $\ell_2$ robustness are different problems and why certification methods that suit one scale poorly to the other. Deep networks are not linear, but they are locally close to linear in many directions, which is why one-step attacks already succeed and why PGD's projected iterations, which follow the curvature, succeed against defences that only flatten the first-order direction.

### Computing a randomized-smoothing certificate from samples

The certificate $R=\sigma\Phi^{-1}(\underline{p_A})$ uses a *lower confidence bound* $\underline{p_A}$ on the probability that the base classifier returns the top class under noise, because $p_A$ itself is unknown. Suppose all $n=1{,}000$ noisy samples return the top class. The one-sided Clopper-Pearson bound at confidence $1-\alpha=0.95$ is $\underline{p_A}=\alpha^{1/n}=0.05^{1/1000}\approx0.997$. With $\sigma=0.5$, the certified radius is $0.5\times\Phi^{-1}(0.997)\approx1.37$ in $\ell_2$. Three facts follow from the formula. The radius is limited by the number of samples: even with every sample correct, $\underline{p_A}<1$ and the radius stays finite, growing only like $\sigma\sqrt{2\log(n/\log(1/\alpha))}$. Larger $\sigma$ gives larger radii but makes the base classifier's task harder, lowering clean accuracy. And the certificate holds with probability $1-\alpha$ over the sampling, not deterministically. For $\ell_\infty$ perturbations of size $\epsilon$, the corresponding $\ell_2$ ball must have radius $\epsilon\sqrt d$, which for $\epsilon=1/255$ on ImageNet is about 1.5, near the limit of what smoothing certifies, which is why smoothing is weak for $\ell_\infty$ in high dimension.

### Correcting covariate shift with a domain classifier

Under covariate shift, $p(y\mid x)$ is unchanged while $p(x)$ changes, and a risk under the test distribution can be estimated from training data by weighting with $w(x)=p_{\text{test}}(x)/p_{\text{train}}(x)$. The density ratio is rarely estimated by modelling each density. Instead, train a classifier to distinguish test inputs from training inputs; if it outputs $P(\text{test}\mid x)$ and the two samples have sizes $n_{\text{test}}$ and $n_{\text{train}}$, Bayes' rule gives

```math
w(x)=\frac{P(\text{test}\mid x)}{P(\text{train}\mid x)}\cdot\frac{n_{\text{train}}}{n_{\text{test}}}.
```

The weights' variance determines whether the correction is usable. The effective sample size $(\sum_iw_i)^2/\sum_iw_i^2$ measures how many training points effectively inform the test estimate; when the domain classifier separates the samples almost perfectly, a few training points receive enormous weights and the estimate is dominated by noise. A nearly perfect domain classifier is a warning that overlap may be poor in the chosen representation. It cannot prove that a region has zero training probability. Inspect the weights and examples on a held-out split, then collect labels in regions with inadequate coverage.

### Estimating label shift from a confusion matrix

Under label shift, $p(x\mid y)$ is unchanged while class proportions change. Black-box shift estimation (Lipton, Wang and Smola, 2018) uses a fixed classifier's confusion matrix $C_{ij}=P(\hat y=i,y=j)$ estimated on held-out training data. The predicted-label distribution on the test set satisfies $\mu_{\text{test}}(\hat y=i)=\sum_jC_{ij}w_j$, where $w_j=q(y=j)/p(y=j)$ are the class-ratio weights, so solving the linear system $Cw=\mu_{\text{test}}$ recovers them. With two classes, training proportions $(0.5,0.5)$ and a classifier with 90% accuracy on each class, $`C=\begin{pmatrix}0.45&0.05\cr 0.05&0.45\end{pmatrix}`$. If the test set has predicted proportions $(0.74,0.26)$, solving gives $w=(1.6,0.4)$, so the test proportions are $(0.8,0.2)$. Unique recovery by this square linear system needs an invertible confusion matrix. Nearly dependent columns can make the estimate unstable even when it is invertible. Finite-sample noise can produce a negative inferred proportion. Use a constrained fit on the probability simplex and report uncertainty, but check whether the confusion matrix and label-shift assumption explain the target data; if $p(x\mid y)$ also changes, the estimated weights absorb that change and can be badly wrong. Reweighting the training loss by $w$, or adjusting predicted probabilities by $w$ and renormalizing, then adapts the classifier.

### Explain a precision drop at a fixed threshold

Let $\pi$ be the fraction of cases that are truly positive, $t$ the true-positive rate at the deployed threshold and $f$ the false-positive rate. Out of $N$ cases, expected true alerts number $N\pi t$, and expected false alerts number $N(1-\pi)f$. Dividing the first by their sum gives

```math
\mathrm{precision}=\frac{\pi t}{\pi t+(1-\pi)f}.
```

If $t=0.9$ and $f=0.1$, then precision is 0.9 when half the cases are positive. If prevalence falls to 0.1, precision becomes $0.09/(0.09+0.09)=0.5$. At $\pi=0.01$, it is only about 0.083. The threshold and the two class-conditional rates can stay fixed while the value of an alert changes substantially. [Saito and Rehmsmeier, 2015](https://doi.org/10.1371/journal.pone.0118432).

A drop in precision is consistent with a change in prevalence. It can also come from a changing true-positive or false-positive rate, such as a sensor replacement or altered labeling policy. Compare the rates by time and group after outcomes have had enough time to arrive. If labels are collected mainly for cases that triggered an alert, estimate the missed positives from an independently labeled sample or report the gap in coverage. Recalibration cannot tell you the performance on cases absent from the evaluation.

### A worked investigation: accuracy fell after deployment

A fraud-detection model's precision drops from 80% to 60% three months after deployment, with no change to the model. The interviewer asks how to determine the cause.

Start with label shift: if the fraud rate itself rose or fell, precision changes even with unchanged class-conditional behaviour, because precision depends on the base rate. Estimate the current class proportions by black-box shift estimation from the model's predictions and compare them with the training proportions. Next test covariate shift by training a domain classifier between training-period and recent inputs; high separability, together with the features that drive it, identifies what changed, for example a new merchant category or device type. Then compare current and historical labels for similar inputs. Changed calibration within a region can indicate that the relationship between the inputs and the outcome has changed. Check whether label delays or the process for deciding which cases to review have changed too. Finally check the data pipeline, since a feature whose computation changed upstream produces apparent covariate shift.

The response depends on the diagnosis: recalibrate or adjust thresholds for label shift, reweight or collect data in new regions for covariate shift, retrain with recent labels for concept shift, and fix the pipeline for a data bug. Input and prediction monitors can sound an early alarm for some changes. Consider a balanced binary input $X$ and a predictor that outputs $X$. If the old label is $Y=X$ and the new label is $Y=1-X$, both the input and prediction distributions stay balanced. The label distribution also stays balanced, but accuracy drops from 1 to 0 as soon as the rule changes. Detecting that change requires a sample with mature labels or independent outcome measurements.

### Executable robustness and privacy checks

```python
# Robustness and privacy checks: randomized response, DP testing bound, clipping, certificates, shift.
def robustness_privacy_checks():
    import numpy as np
    from scipy.stats import norm
    p = .75
    assert np.isclose(np.log(p / (1 - p)), np.log(3)) and np.isclose(1 / (2 * p - 1)**2, 4)
    rng = np.random.default_rng(0)
    pi_true, n = .3, 200000
    truth = rng.uniform(size=n) < pi_true
    answers = np.where(rng.uniform(size=n) < p, truth, ~truth)
    est = (answers.mean() - (1 - p)) / (2 * p - 1)
    assert abs(est - pi_true) < .01
    assert np.exp(1) * 1e-3 + 1e-6 < .0028 and np.exp(8) * 1e-3 > 1
    g = np.array([[10., 0.], [0., 1.]]); C = 1.
    clipped = g * np.minimum(1, C / np.linalg.norm(g, axis=1, keepdims=True))
    assert np.allclose(g.mean(0), [5, .5]) and np.allclose(clipped.mean(0), [.5, .5])
    assert np.isclose(150528 * .01 / 255, 5.903, atol=1e-3)
    lower = .05**(1 / 1000); radius = .5 * norm.ppf(lower)
    assert abs(lower - .997) < 1e-3 and abs(radius - 1.37) < .01
    Cm = np.array([[.45, .05], [.05, .45]]); mu = np.array([.74, .26])
    w = np.linalg.solve(Cm, mu)
    assert np.allclose(w, [1.6, .4]) and np.allclose(w * .5, [.8, .2])
    weights = np.r_[np.ones(99), 50.]
    ess = weights.sum()**2 / (weights**2).sum()
    assert ess < 10
    prevalence = np.array([.5, .1, .01])
    true_alerts = .9 * prevalence
    false_alerts = .1 * (1 - prevalence)
    np.testing.assert_allclose(true_alerts / (true_alerts + false_alerts), [.9, .5, 1/12])

    per_report = np.array([[2., 0.], [2., 0.], [2., 0.]])
    user_total = per_report.sum(axis=0)
    assert np.linalg.norm(user_total) == 6.
    user_clipped = user_total * min(1., 2. / np.linalg.norm(user_total))
    assert np.linalg.norm(user_clipped) == 2.
    np.testing.assert_allclose(1e-6 * np.exp(.2 * np.arange(5)).sum(), 7.76e-6, rtol=1e-3)
    paired_labels = np.array([[85, 5], [5, 5]]) / 100
    chance = paired_labels.sum(axis=0) @ paired_labels.sum(axis=1)
    kappa = (np.trace(paired_labels) - chance) / (1 - chance)
    np.testing.assert_allclose([chance, kappa], [.82, 4/9])
    print('Robustness/privacy: randomized-response estimate', est, 'certified radius', radius,
          'label-shift weights', w, 'ESS with one dominant weight', ess)
robustness_privacy_checks()
```

The randomized-response check is a seeded simulation with a tolerance of several standard errors. The remaining checks evaluate the stated formulas, including the sensitivity change when three aligned reports belong to one user.

## Theory in depth: shift, adversaries, privacy and federated optimisation

The mechanisms section turned several guarantees into numbers. This part derives the results behind them and the ones an expert is asked next: how much information importance weights retain and what distributionally robust objectives compute, how label shift is estimated by maximum likelihood and why calibration matters, the exact robust loss of linear models and what bound propagation certifies, how to control false alarms in out-of-distribution detection, when a backdoor is visible in feature space, the exact privacy curve of the Gaussian mechanism and how compositions are accounted, how to audit a privacy claim, why per-example calibration makes membership inference strong, why federated averaging drifts, and how noisy-label losses are corrected. Each section ends with a CPU laboratory using its own random generator; together they run in about 10 seconds.

### What reweighting can and cannot do

**Variance of importance weights.** With weights $w=q/p$, the importance-weighted average of a bounded loss is unbiased for $\mathbb E_q[\ell]$, and its variance is governed by $\mathbb E_p[w^2]=\exp(D_2(q\Vert p))$, where $D_2$ is the Rényi divergence of order 2. The effective sample size is approximately $n/\mathbb E_p[w^2]$. For $p=\mathcal N(0,1)$ and $q=\mathcal N(\mu,1)$, $w(x)=e^{\mu x-\mu^2/2}$ and $\mathbb E_p[w^2]=e^{\mu^2}$, so a shift of two standard deviations leaves under 2% of the sample. Cortes, Mansour and Mohri (2010) give generalisation bounds for importance-weighted learning in which $D_2$ plays exactly this role, and show that without a bounded second moment of the weights no such guarantee holds. The empirical ESS is itself unreliable when the weights are heavy-tailed: the samples that would reveal the large second moment are rarely drawn, so the estimate looks better than the truth.

**Reweighting in overparameterised networks.** Byrd and Lipton (2019) found that importance weighting changes deep networks early in training but its effect fades with training, and only partly returns with $L_2$ regularisation or batch normalisation. On separable data, gradient descent on the logistic loss converges in direction to the maximum-margin separator, which does not depend on per-example weights; weights matter for models that cannot fit the training data and for losses whose minimiser depends on them. This complements the main-text observation that weighting matters most for misspecified models.

**Distributionally robust optimisation.** Instead of one test distribution, DRO minimises the worst-case risk over a neighbourhood of the training distribution, $\sup_{Q:D_f(Q\Vert P)\le\rho}\mathbb E_Q[\ell]$. For the $\chi^2$ divergence $D(Q\Vert P)=\frac12\mathbb E_P[(dQ/dP-1)^2]$, the worst case reweights each example by $1+\sqrt{2\rho}(\ell-\bar\ell)/\mathrm{sd}(\ell)$ (Lagrange multipliers on the normalisation and divergence constraints), which gives

```math
\sup_{Q:\thinspace D_{\chi^2}(Q\Vert P)\le\rho}\mathbb E_Q[\ell]=\mathbb E_P[\ell]+\sqrt{2\rho\thinspace\mathrm{Var}_P(\ell)}
```

as long as all these weights are non-negative; beyond that the worst case puts zero weight on the easiest examples and the formula becomes an upper bound. DRO is therefore variance regularisation (Duchi and Namkoong, 2021): it penalises losses that are uneven across examples, which protects subpopulations without naming them. **Group DRO** (Sagawa et al., 2020) takes the worst case over named groups and needs strong regularisation to help with overparameterised models; **last-layer retraining** on a small group-balanced set (Kirichenko et al., 2023) and **JTT** (upweighting examples the first model misclassified; Liu et al., 2021) recover much of the worst-group accuracy with less supervision. Empirically, out-of-distribution accuracy across many natural shifts is often a near-linear function of in-distribution accuracy ("accuracy on the line"; Miller et al., 2021), and agreement between models shows the same line, which allows estimating out-of-distribution accuracy without labels when it holds (Baek et al., 2022).

In the laboratory, with 100,000 samples, the measured ESS fraction was 0.7789 and 0.3695 for shifts 0.5 and 1 (predicted 0.7788 and 0.3679), but 0.0124 against 0.0183 at shift 2 and 0.0002 against 0.0001 at shift 3, where the importance-weighted mean of $q$ was 3.450 instead of 3: once the weights become heavy-tailed, both the estimate and its diagnostic fail. For 40 exponential losses, numerical maximisation over the $\chi^2$ ball gave 1.1869 and 1.4226 at $\rho=0.05$ and 0.2, equal to the closed form, with smallest weights 0.618 and 0.235 times uniform (still positive).

```python
# Importance-weight variance and chi-square DRO. For p = N(0, 1) and q = N(mu, 1), E_p[w^2] = exp(mu^2), so the effective
# sample size is n exp(-mu^2). The chi-square-ball worst case equals mean + sqrt(2 rho Var) while the weights stay non-negative.
import numpy as np
from scipy.optimize import minimize
r57a_rng = np.random.default_rng(5701)
n = 100000; xs = r57a_rng.normal(size=n)
for mu in (0.5, 1.0, 2.0, 3.0):
    w = np.exp(mu * xs - mu ** 2 / 2)                                              # q(x) / p(x)
    print(f"shift {mu}: ESS / n measured {w.sum() ** 2 / (w ** 2).sum() / n:.4f}, predicted exp(-mu^2) = {np.exp(-mu ** 2):.4f}; "
          f"IW estimate of E_q[x] = {np.mean(w * xs):.3f} (true {mu})")
m = 40; loss = r57a_rng.exponential(size=m)
for rho in (0.05, 0.2):
    cons = [{"type": "eq", "fun": lambda q: q.sum() - 1}, {"type": "ineq", "fun": lambda q: rho - 0.5 * m * np.sum((q - 1 / m) ** 2)}]
    res = minimize(lambda q: -(q @ loss), np.full(m, 1 / m), constraints=cons, bounds=[(0, 1)] * m, method="SLSQP", options={"maxiter": 500, "ftol": 1e-12})
    closed = loss.mean() + np.sqrt(2 * rho * loss.var())
    print(f"rho = {rho}: numerical worst case {-res.fun:.4f}, mean + sqrt(2 rho Var) = {closed:.4f}, smallest optimal weight x m {res.x.min() * m:.3f}")
```

### Label shift by maximum likelihood

Under label shift, $q(x\mid y)=p(x\mid y)$ and only the priors change, so the target posterior is $q(y\mid x)\propto p(y\mid x)\thinspace q(y)/p(y)$. The marginal likelihood of unlabelled target inputs as a function of the target priors $\pi$ is $\prod_i\sum_yp(x_i\mid y)\pi_y$, and since $p(x\mid y)\propto p(y\mid x)/p(y)$ up to factors not depending on $\pi$, maximising it needs only the source posterior. The EM algorithm of Saerens, Latinne and Decaestecker (2002) alternates the E-step $\hat q(y\mid x_i)\propto p(y\mid x_i)\pi_y/p(y)$ and the M-step $\pi_y=\frac1n\sum_i\hat q(y\mid x_i)$; each iteration increases this likelihood, which is concave in $\pi$. The derivation assumes that $p(y\mid x)$ is the true source posterior, that is, calibrated. Alexandari, Kundaje and Shrikumar (2020) show that with bias-corrected calibration on held-out source data, maximum likelihood is hard to beat and often better than black-box shift estimation (BBSE), whose estimate $w=C^{-1}\mu$ uses only hard predictions and remains consistent for any fixed classifier with an invertible confusion matrix. The price of BBSE's robustness is variance: its error scales with $1/\sigma_{\min}(C)$, which is large for weak classifiers (Lipton, Wang and Smola, 2018); regularised variants shrink toward the source priors (Azizzadenesheli et al., 2019). Garg et al. (2020) unify the two as moment-matching versus likelihood methods and identify calibration as the source of the gap.

In the laboratory, three Gaussian classes have source priors $(1/3,1/3,1/3)$ and target priors $(0.6,0.3,0.1)$. BBSE estimated $(0.587,0.304,0.105)$; EM with calibrated probabilities $(0.596,0.306,0.098)$; with probabilities sharpened by temperature 0.3, $(0.507,0.333,0.160)$; and softened by temperature 3, $(0.837,0.163,0.000)$. A miscalibrated probabilistic classifier biases maximum likelihood in either direction.

```python
# Label shift: EM (maximum likelihood on the target priors) needs calibrated probabilities; BBSE uses hard predictions and a
# confusion matrix and stays consistent when the probabilities are miscalibrated.
import numpy as np
from sklearn.linear_model import LogisticRegression
r57b_rng = np.random.default_rng(5702)
means = np.array([[0, 0], [2, 0], [0, 2]]); p_src = np.array([1 / 3, 1 / 3, 1 / 3]); q_tgt = np.array([0.6, 0.3, 0.1])
def r57_draw(n, pri): yy = r57b_rng.choice(3, n, p=pri); return means[yy] + r57b_rng.normal(size=(n, 2)), yy
Xs, ys = r57_draw(20000, p_src); Xv, yv = r57_draw(20000, p_src); Xt, _ = r57_draw(20000, q_tgt)
clf = LogisticRegression().fit(Xs, ys)
def r57_probs(X, T): z = clf.decision_function(X) / T; z -= z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def r57_em(P, iters=500):
    q = p_src.copy()
    for _ in range(iters):
        post = P * (q / p_src); post /= post.sum(1, keepdims=True); q = post.mean(0)
    return q
C = np.zeros((3, 3))
for a, b in zip(clf.predict(Xv), yv): C[a, b] += 1 / len(yv)
mu_t = np.bincount(clf.predict(Xt), minlength=3) / len(Xt); w = np.linalg.solve(C, mu_t)
print(f"true target priors {q_tgt}; BBSE {np.round(w * p_src, 3)}")
for T in (1.0, 0.3, 3.0):
    print(f"EM with probabilities at temperature {T} ({'calibrated' if T == 1 else 'overconfident' if T < 1 else 'underconfident'}): {np.round(r57_em(r57_probs(Xt, T)), 3)}")
```

### Adversarial robustness: closed forms, trade-offs and certificates

**Linear models exactly.** For a linear score and a perturbation $\lVert\delta\rVert_p\le\epsilon$, $\min_\delta y\thinspace w^\top(x+\delta)=y\thinspace w^\top x-\epsilon\lVert w\rVert_q$ with $1/p+1/q=1$ (Hölder's inequality, attained by aligning $\delta$ against $w$). For a loss that decreases in the margin, such as the logistic loss, the robust loss is therefore the clean loss at a margin reduced by $\epsilon\lVert w\rVert_q$: for an $\ell_\infty$ adversary, $\log(1+\exp(-y\thinspace w^\top x+\epsilon\lVert w\rVert_1))$. Adversarial training of a linear model is thus a margin loss with a data-dependent $\ell_1$ penalty: it prefers sparse weights for $\ell_\infty$ robustness and small $\ell_2$ norm for $\ell_2$ robustness. A point is robustly correct exactly when its margin exceeds $\epsilon\lVert w\rVert_q$.

**Trade-offs and sample complexity.** Tsipras et al. (2019) construct a distribution with one weakly predictive robust feature and many strongly predictive but individually weak features; the standard classifier relies on the weak features and is not robust, and any robust classifier must ignore them and lose accuracy, so robustness and accuracy can conflict even with infinite data. Schmidt et al. (2018) show for a Gaussian mixture that robust generalisation needs a factor of order $\sqrt d$ more samples than standard generalisation, one explanation for the large gap between robust training and test accuracy and for the gains from extra (including generated) data (Wang et al., 2023). Bubeck and Sellke (2021) prove that interpolating $n$ noisy points in dimension $d$ with an $L$-Lipschitz function from a class with $p$ parameters requires, roughly, $L\gtrsim\sqrt{nd/p}$: smooth (hence robust) interpolation needs about $d$ times more parameters than interpolation alone. Rice, Wong and Kolter (2020) found that adversarial training overfits robustly, with test robust accuracy peaking early, so early stopping is part of the method.

**Certification by bound propagation.** Interval bound propagation passes a box through the network: an affine layer maps centre $c$ and radius $r$ to $Wc+b$ and $\lvert W\rvert r$, and a monotone activation maps interval endpoints to their images. The result is a box guaranteed to contain every output reachable from the input set (soundness), but it is loose, because it ignores correlations between neurons: the box grows with the depth and width of the network. Linear relaxations (CROWN, $\alpha,\beta$-CROWN) bound each ReLU by linear functions and propagate them backward, giving much tighter certificates at higher cost; training with these bounds (IBP training, Gowal et al., 2018) makes them tight enough to certify. Randomised smoothing (main text) instead certifies a modified classifier; with an off-the-shelf diffusion denoiser before a classifier it certifies ImageNet models without retraining (Carlini et al., 2023).

In the laboratory, the closed-form robust logistic loss for 2,000 points in 50 dimensions at $\epsilon=0.05$ was 0.4106, equal to the value reached by 20-step PGD (clean loss 0.0760); the fraction of robustly correct points was 0.783 against clean accuracy 0.986. For a random two-layer ReLU network, the IBP interval for one output had widths 0.148, 0.728 and 3.035 at $\epsilon=0.01$, 0.05 and 0.2, while 200,000 random perturbations spanned 0.023, 0.118 and 0.464; the bounds always contained the samples, and were about six times wider than the sampled range (which itself underestimates the true range).

```python
# Robustness of linear models in closed form, and interval bound propagation as a sound but loose certificate.
# For logistic loss and an l_inf ball, max_d loss(y w.(x + d)) = log(1 + exp(-y w.x + eps ||w||_1)), attained at d = -eps y sign(w).
import numpy as np
r57c_rng = np.random.default_rng(5703)
d, n, eps = 50, 2000, 0.05
w = r57c_rng.normal(size=d); X = r57c_rng.normal(size=(n, d)); y = np.where(X @ w + 0.5 * r57c_rng.normal(size=n) > 0, 1.0, -1.0)
closed = np.log1p(np.exp(-y * (X @ w) + eps * np.abs(w).sum()))
Xa = X.copy()                                                                      # PGD on the input, from a random start
Xa += r57c_rng.uniform(-eps, eps, X.shape)
for _ in range(20):
    g = -y[:, None] * w[None, :] / (1 + np.exp(y * (Xa @ w)))[:, None]            # gradient of the loss in x
    Xa = np.clip(Xa + 0.01 * np.sign(g), X - eps, X + eps)
pgd = np.log1p(np.exp(-y * (Xa @ w)))
print(f"logistic loss under the worst l_inf perturbation: closed form {closed.mean():.4f}, 20-step PGD {pgd.mean():.4f}; clean {np.log1p(np.exp(-y * (X @ w))).mean():.4f}")
print(f"robust accuracy: points with margin y w.x > eps ||w||_1 = {np.mean(y * (X @ w) > eps * np.abs(w).sum()):.3f}, clean accuracy {np.mean(y * (X @ w) > 0):.3f}")
# IBP for a random two-layer ReLU network: propagate the box [x - eps, x + eps] layer by layer.
W1, b1 = r57c_rng.normal(size=(64, 10)) / np.sqrt(10), r57c_rng.normal(size=64) * 0.1
W2, b2 = r57c_rng.normal(size=(3, 64)) / 8, np.zeros(3)
net = lambda Z: np.maximum(Z @ W1.T + b1, 0) @ W2.T + b2
x0 = r57c_rng.normal(size=10)
for e in (0.01, 0.05, 0.2):
    lo, hi = x0 - e, x0 + e; c, r = (lo + hi) / 2, (hi - lo) / 2
    c1, r1 = W1 @ c + b1, np.abs(W1) @ r; l1, u1 = np.maximum(c1 - r1, 0), np.maximum(c1 + r1, 0)
    c2, r2 = W2 @ ((l1 + u1) / 2) + b2, np.abs(W2) @ ((u1 - l1) / 2)
    samples = net(x0 + r57c_rng.uniform(-e, e, (200000, 10)))
    sound = np.all(samples.min(0) >= c2 - r2 - 1e-12) and np.all(samples.max(0) <= c2 + r2 + 1e-12)
    print(f"eps = {e}: IBP width of output 0 {2 * r2[0]:.3f}, sampled range {samples[:, 0].max() - samples[:, 0].min():.3f}, bounds contain all samples: {sound}")
```

### Out-of-distribution detection with error control

A detection score can be turned into a test with a guaranteed false-alarm rate without any assumption on the score. Hold out $n$ in-distribution calibration points with scores $s_1,\dots,s_n$; for a test point with score $s$, the **conformal $p$-value** is $`p=(1+\#\lbrace i:s_i\ge s\rbrace)/(n+1)`$. If the test point is exchangeable with the calibration points (it comes from the same distribution), its rank is uniform and $P(p\le\alpha)\le\alpha$ for every $\alpha$ (Bates et al., 2023). For many test points, the Benjamini–Hochberg procedure applied to these $p$-values controls the false discovery rate (the expected share of in-distribution points among those flagged); Bates et al. show that the $p$-values, which are dependent through the shared calibration set, are positively dependent in the way BH requires. Power still depends entirely on the score: a score that does not separate the outliers yields valid but useless $p$-values. Fang et al. (2022) prove that OOD detection is not learnable in general without assumptions linking the in-distribution and the outliers, which is the formal version of the main text's warning that a detector tuned on one outlier set guarantees nothing for others. For generative models, likelihood fails as a score because typical sets differ from high-density regions (Nalisnick et al., 2019; Chapter 23).

In the laboratory, over 300 repetitions with 500 calibration points, the fractions of in-distribution $p$-values below 0.05 and 0.2 were 0.0507 and 0.2007. With 10% outliers whose scale was 1.8 times larger, BH at level 0.1 had a mean false discovery proportion of 0.079 and flagged on average 19.7% of the outliers, valid error control with limited power from a weak score.

```python
# Conformal out-of-distribution detection: p-values from a held-out set of in-distribution scores are valid (uniform
# under the null) whatever the score, and Benjamini-Hochberg on them controls the false discovery rate.
import numpy as np
r57d_rng = np.random.default_rng(5704)
def r57_score(x): return np.abs(x).max(1)                                         # any fixed score; larger = more unusual
def r57_pvals(cal, test): return (1 + (cal[None, :] >= test[:, None]).sum(1)) / (len(cal) + 1)
fdp, power, null_p = [], [], []
for rep in range(300):
    cal = r57_score(r57d_rng.normal(size=(500, 5)))
    test_in = r57d_rng.normal(size=(180, 5)); test_out = r57d_rng.normal(size=(20, 5)) * 1.8   # 10% outliers
    p = r57_pvals(cal, r57_score(np.r_[test_in, test_out])); null_p.append(p[:180])
    order = np.argsort(p); m = len(p); thresh = 0.1 * np.arange(1, m + 1) / m
    k = np.max(np.nonzero(p[order] <= thresh)[0], initial=-1) + 1; rej = np.zeros(m, bool); rej[order[:k]] = True
    fdp.append(rej[:180].sum() / max(rej.sum(), 1)); power.append(rej[180:].mean())
null_p = np.concatenate(null_p)
print(f"null p-values: fraction below 0.05 {np.mean(null_p <= 0.05):.4f}, below 0.2 {np.mean(null_p <= 0.2):.4f}")
print(f"Benjamini-Hochberg at level 0.1: mean false discovery proportion {np.mean(fdp):.3f}, mean power {np.mean(power):.3f}")
```

### When a backdoor is visible: spectral signatures

A backdoor trigger typically moves the poisoned examples' internal representations in a common direction $v$. If a fraction $\beta$ of a class's $n$ examples is shifted by $\Delta v$, the class's feature covariance gains a rank-one spike of size $\beta(1-\beta)\Delta^2$ along $v$, and scoring examples by their squared projection on the top singular vector of the centred features flags them (Tran, Li and Madry, 2018). Random-matrix theory says when this works. For isotropic noise in $d$ dimensions with $n$ samples, a spike of size $\theta$ in the covariance is detectable by the top sample eigenvector only if $\theta>\sqrt{d/n}$ (the Baik–Ben Arous–Péché transition); below the threshold the top sample eigenvector is asymptotically orthogonal to $v$. A small or weakly shifted poison is invisible to the spectral method no matter how it is scored, which is why defences combine spectral checks with provenance, deduplication and activation clustering. The threat is not hypothetical at scale: Carlini et al. (2024) showed that web-scale datasets can be poisoned by buying expired domains, and Souly et al. (2025) report that in pretraining experiments with 600M- to 13B-parameter models, about 250 poisoned documents compromised models of every size although the largest trained on more than 20 times more clean data, so the number of poisoned documents, not their fraction, determines success (abstract).

In the laboratory, $n=2{,}000$ and $d=64$ give the threshold $\sqrt{d/n}=0.179$. A 5% poison shifted by 3 standard deviations has spike $0.05\cdot0.95\cdot9=0.43$; the top singular vector had cosine 0.905 with the trigger direction and 74.0% of the poisoned examples were among the top $1.5k$ scores. With a shift of 1.5 (spike 0.107) the cosine was 0.329 and recall 0.100; with a 1% poison shifted by 3 (spike 0.089) the cosine was 0.109 and recall 0.000.

```python
# Spectral signatures: a backdoor shifts the poisoned examples' features along one direction, which then dominates the
# top singular vector of the class's centred features; scoring by projection finds them.
import numpy as np
r57e_rng = np.random.default_rng(5705)
n, d = 2000, 64
for frac, shift in ((0.05, 3.0), (0.05, 1.5), (0.01, 3.0)):
    k = int(frac * n); F = r57e_rng.normal(size=(n, d)); v = r57e_rng.normal(size=d); v /= np.linalg.norm(v)
    F[:k] += shift * v                                                           # the first k examples carry the trigger
    Fc = F - F.mean(0); u = np.linalg.svd(Fc, full_matrices=False)[2][0]; score = (Fc @ u) ** 2
    flagged = np.argsort(-score)[:int(1.5 * k)]
    print(f"poison {frac:.0%}, shift {shift}: |cos(top singular vector, trigger direction)| {abs(u @ v):.3f}; "
          f"recall of poisoned examples among the top 1.5 k scores {np.isin(np.arange(k), flagged).mean():.3f}")
```

### Differential privacy in exact terms

**The privacy loss random variable.** For a mechanism with output densities $P$ on $D$ and $Q$ on a neighbour $D'$, the privacy loss at output $o$ is $L(o)=\log P(o)/Q(o)$. A mechanism is $(\epsilon,\delta)$-DP if and only if $\delta\ge\mathbb E_P[(1-e^{\epsilon-L})^+]$ for every neighbouring pair, so the whole privacy profile $\delta(\epsilon)$ is a functional of the distribution of $L$. For the Gaussian mechanism with sensitivity $\Delta$ and noise $\sigma$, $L$ is Gaussian with mean $\mu^2/2$ and variance $\mu^2$, where $\mu=\Delta/\sigma$, which gives the exact profile (Balle and Wang, 2018)

```math
\delta(\epsilon)=\Phi\Big(-\frac\epsilon\mu+\frac\mu2\Big)-e^\epsilon\thinspace\Phi\Big(-\frac\epsilon\mu-\frac\mu2\Big).
```

The classical calibration $\sigma=\Delta\sqrt{2\log(1.25/\delta)}/\epsilon$ is a sufficient bound under its stated condition $0< \epsilon<1$. Inverting the exact profile gives the noise required by the analytic Gaussian mechanism. [Balle and Wang, 2018](https://proceedings.mlr.press/v80/balle18a.html).

**Gaussian differential privacy.** Dong, Roth and Su (2022) describe privacy by the trade-off function between type I and type II errors of a test distinguishing $D$ from $D'$. A mechanism is $\mu$-GDP if its trade-off is at least as private as distinguishing $\mathcal N(0,1)$ from $\mathcal N(\mu,1)$. The Gaussian mechanism satisfies $(\Delta/\sigma)$-GDP, tightly when a neighboring pair attains sensitivity $\Delta$. The Gaussian trade-off family has a closed composition rule: $T$ mechanisms that are $\mu_i$-GDP compose to $\sqrt{\sum\mu_i^2}$-GDP. Under a suitable central limit regime, many small privacy losses can give an approximately Gaussian trade-off. A numerical privacy-loss accountant can instead convolve the component privacy-loss distributions with an FFT, with discretization and truncation controlled separately.

**Rényi DP and conversion.** The Gaussian mechanism has RDP $\epsilon(\alpha)=\alpha\mu^2/2$, RDP composes additively, and conversion to $(\epsilon,\delta)$ uses $\epsilon=\min_\alpha T\epsilon(\alpha)+\log(1/\delta)/(\alpha-1)$. The conversion is slightly loose, which is why tight accountants compose the privacy-loss distribution directly.

**Amplification by subsampling.** If a mechanism is $\epsilon$-DP and is applied to a Poisson subsample with rate $q$, the composed mechanism is $\log(1+q(e^\epsilon-1))$-DP: conditioning on whether the differing record is included, the output distribution on $D$ is the mixture $(1-q)M(D_{-})+qM(D_{+})$, and the ratio of mixtures is bounded by $1-q+qe^\epsilon$. For small $q$ this is about $q(e^\epsilon-1)$, the reason DP-SGD with small sampling rates is affordable. The amplification theorem is for Poisson subsampling (or sampling without replacement with matching neighbouring relation). Chua et al. (2024) show a substantial gap between the privacy of DP-SGD with shuffled batches, which most implementations use, and the Poisson analysis that is commonly reported for them.

**Utility and scale.** For private convex empirical risk minimisation, the excess risk lower bound scales as $\sqrt d/(n\epsilon)$ (Bassily, Smith and Thakurta, 2014), so privacy costs grow with dimension and shrink with data; pretraining on public data and fine-tuning few parameters privately exploits both (Li et al., 2022). McKenna et al. (2025) fit scaling laws for DP language-model training that model the compute–privacy–utility trade-off and the optimal configurations, and VaultGemma (Sinha et al., 2025) is a 1-billion-parameter model pretrained entirely with DP on the Gemma 2 data mixture (both read as abstracts).

In the laboratory, at $\delta=10^{-5}$, the classical $\sigma$ for $\epsilon=0.5$, 1 and 4 was 9.690, 4.845 and 1.211, with exact $\delta$ at those values of $1.6\times10^{-8}$, $4.1\times10^{-8}$ and $6.8\times10^{-7}$, all far below the target; the analytic calibration needs only 7.032, 3.731 and 1.081. For 100 compositions with $\sigma=4$, the exact GDP accounting ($\mu=2.5$) gave $\epsilon=13.207$, the RDP bound 15.121, and basic composition of per-step $(\epsilon,\delta/T)$ guarantees 118.2. An $\epsilon=2$ mechanism on a subsample with rate 0.01, 0.1 and 1 has $\epsilon$ 0.0619, 0.4940 and 2.0000.

```python
# Differential privacy in exact numbers: the analytic Gaussian mechanism, composition in Gaussian DP versus an RDP bound,
# and amplification by subsampling for pure DP.
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
def r57_delta(eps, mu): return norm.cdf(-eps / mu + mu / 2) - np.exp(eps) * norm.cdf(-eps / mu - mu / 2)   # exact, mu = Delta / sigma
def r57_eps(delta, mu): return brentq(lambda e: r57_delta(e, mu) - delta, 0, 500)
delta = 1e-5
for eps in (0.5, 1.0, 4.0):
    sigma_classic = np.sqrt(2 * np.log(1.25 / delta)) / eps
    sigma_exact = brentq(lambda s: r57_delta(eps, 1 / s) - delta, 0.01, 100)
    print(f"epsilon {eps}: classical sigma {sigma_classic:.3f} (exact delta at it {r57_delta(eps, 1 / sigma_classic):.1e}); analytic sigma {sigma_exact:.3f}")
sigma, T = 4.0, 100
def r57_rdp_eps(T, sigma, delta):
    alphas = np.linspace(1.01, 200, 20000); return np.min(T * alphas / (2 * sigma ** 2) + np.log(1 / delta) / (alphas - 1))
print(f"{T} compositions of the Gaussian mechanism with sigma {sigma}: exact (GDP, mu = sqrt(T)/sigma = {np.sqrt(T) / sigma:.2f}) epsilon {r57_eps(delta, np.sqrt(T) / sigma):.3f}; "
      f"RDP bound {r57_rdp_eps(T, sigma, delta):.3f}; basic composition of per-step epsilons {T * r57_eps(delta / T, 1 / sigma):.1f}")
for q in (0.01, 0.1, 1.0):
    print(f"pure DP with epsilon 2, applied to a Poisson subsample with rate {q}: epsilon {np.log(1 + q * (np.exp(2) - 1)):.4f}")
```

### Auditing a privacy claim

A privacy audit can test whether outcomes from a mechanism are consistent with a claimed bound. For a fixed binary test on the outputs, call the probability of a positive result on one neighbor $\mathrm{TPR}$ and on the other $\mathrm{FPR}$. The DP definition gives $\mathrm{TPR}\le e^\epsilon\mathrm{FPR}+\delta$. Given a lower confidence bound $L$ on the first rate and an upper confidence bound $U>0$ on the second, the claim requires

```math
\epsilon\ge\log\frac{L-\delta}{U}\qquad\text{when }L>\delta.
```

If $L\le\delta$, these bounds cannot show a positive privacy loss. If an observed lower bound is above the advertised $\epsilon$, investigate the release definition, sampling assumptions, accounting and implementation. An audit can find evidence against a guarantee. A loose lower bound leaves the guarantee to be established by the mechanism and proof.

When selecting the largest lower bound across $m$ fixed thresholds on the same simulated outcomes, account for the selection. For a 95% joint statement, the example gives each of the $2m$ one-sided binomial bounds a failure probability of $0.05/(2m)$. By the union bound, all intervals hold with probability at least 0.95 even though their estimates share the same draws. Another valid design uses exploratory runs to select one threshold, then evaluates that fixed threshold on independent runs. Neither design treats the selected bound as a confidence interval for the exact privacy parameter.

The synthetic Gaussian release has unit sensitivity and unit noise standard deviation. Its analytic privacy parameter is about 4.377 at a delta of $10^{-5}$. With the simultaneous threshold bounds above, the simulated lower bounds were 1.522, 2.098 and 2.473 for 1,000, 10,000 and 100,000 runs per input respectively. These are lower bounds from finite experiments. The analytic value provides an independent reference.

```python
# Auditing a DP claim: run the mechanism many times on two neighbouring datasets, test with a threshold, and turn
# Clopper-Pearson bounds on the error rates into a high-confidence lower bound on epsilon.
import numpy as np
from scipy.stats import norm, beta
from scipy.optimize import brentq
r57g_rng = np.random.default_rng(5707)
def r57_delta(eps, mu): return norm.cdf(-eps / mu + mu / 2) - np.exp(eps) * norm.cdf(-eps / mu - mu / 2)
delta, sigma = 1e-5, 1.0
true_eps = brentq(lambda e: r57_delta(e, 1 / sigma) - delta, 0, 100)
thresholds = (1.5, 2.0, 2.5, 3.0)
tail_probability = .05 / (2 * len(thresholds))
for trials in (1000, 10000, 100000):
    out0 = r57g_rng.normal(0, sigma, trials); out1 = r57g_rng.normal(1, sigma, trials)       # f(D) = 0, f(D') = 1
    best = 0.0
    for t in thresholds:
        k1, k0 = np.sum(out1 > t), np.sum(out0 > t)
        tpr_lo = beta.ppf(tail_probability, k1, trials - k1 + 1) if k1 > 0 else 0.0
        fpr_hi = beta.ppf(1 - tail_probability, k0 + 1, trials - k0) if k0 < trials else 1.0
        if tpr_lo > delta: best = max(best, np.log((tpr_lo - delta) / fpr_hi))
    print(f"{trials:6d} trials per world: audited lower bound on epsilon {best:.3f} (true epsilon at delta = 1e-5: {true_eps:.3f})")
```

### Membership inference as a likelihood-ratio test

Deciding membership is a hypothesis test between "the model was trained with $z$" and "without $z$". By the Neyman–Pearson lemma the most powerful test thresholds the likelihood ratio of the observed statistic, such as the loss on $z$, under the two hypotheses, and these distributions differ greatly across examples: an outlier has high loss whether or not it was trained on, and an easy example has low loss either way. A global loss threshold ignores this and is weak at low false positive rates. **LiRA** (Carlini et al., 2022) estimates the two distributions per example by training shadow models with and without it, fits Gaussians to (a transform of) the loss, and uses the log-likelihood ratio as the score. Its evaluation should report TPR at low FPR, not AUC, because privacy harm comes from confident identification of some individuals. For pretrained language models, Duan et al. (2024) found that membership inference on pretraining data barely beats chance for most settings, attributing this to huge datasets seen for few epochs and to fuzzy member/non-member boundaries, and showing that apparent successes often came from distribution shift between member and non-member sets.

In the laboratory, the "model" is the mean of 40 heavy-tailed points drawn from a pool of 400, and 64 shadow models give per-example loss distributions. On 20,000 queries to 1,000 fresh target models, the global loss threshold had AUC 0.515 and TPR 0.012 at 1% FPR (chance is 0.01); LiRA had AUC 0.613, TPR 0.036 at 1% FPR and 0.011 at 0.1% FPR.

```python
# Membership inference: a global loss threshold against LiRA, which fits per-example loss distributions from shadow
# models trained with and without the example and applies the Neyman-Pearson likelihood-ratio test.
import numpy as np
from scipy.stats import norm
r57h_rng = np.random.default_rng(5708)
N, n, d, S = 400, 40, 20, 64
pool = r57h_rng.standard_t(3, size=(N, d))                                     # heavy tails: some points are outliers
def r57_fit(idx): return pool[idx].mean(0)                                     # the "model" is the training mean
def r57_loss(theta, i): return np.sum((pool[i] - theta) ** 2)
shadow_in = [[] for _ in range(N)]; shadow_out = [[] for _ in range(N)]
for s in range(S):
    idx = r57h_rng.choice(N, n, replace=False); th = r57_fit(idx); member = np.zeros(N, bool); member[idx] = True
    for i in range(N): (shadow_in if member[i] else shadow_out)[i].append(r57_loss(th, i))
lab, glob, lira = [], [], []
for t in range(1000):                                                           # fresh target models
    idx = r57h_rng.choice(N, n, replace=False); th = r57_fit(idx); member = np.zeros(N, bool); member[idx] = True
    for i in r57h_rng.choice(N, 20, replace=False):
        L = r57_loss(th, i); li, lo = np.log(shadow_in[i]), np.log(shadow_out[i])
        lab.append(member[i]); glob.append(-L)
        lira.append(norm.logpdf(np.log(L), li.mean(), li.std() + 1e-9) - norm.logpdf(np.log(L), lo.mean(), lo.std() + 1e-9))
lab, glob, lira = np.array(lab), np.array(glob), np.array(lira)
def r57_tpr_at(score, fpr):
    th = np.quantile(score[~lab], 1 - fpr); return np.mean(score[lab] > th)
from sklearn.metrics import roc_auc_score
for name, sc in (("global loss threshold", glob), ("LiRA, per-example Gaussians", lira)):
    print(f"{name}: AUC {roc_auc_score(lab, sc):.3f}, TPR at 1% FPR {r57_tpr_at(sc, 0.01):.3f}, at 0.1% FPR {r57_tpr_at(sc, 0.001):.3f}")
print(f"{lab.sum()} member and {(~lab).sum()} non-member queries; members are {n} of {N} pool points")
```

### Client drift in federated averaging

Take clients with quadratic objectives $f_i(x)=\frac12(x-c_i)^\top A_i(x-c_i)$. The global objective $\frac1K\sum_if_i$ has minimiser $x^\ast=(\sum A_i)^{-1}\sum A_ic_i$. With one local gradient step per round, FedAvg is gradient descent on the global objective and converges to $x^\ast$. With $E$ local steps of size $\eta$, client $i$ maps $x$ to $c_i+(I-\eta A_i)^E(x-c_i)$, and the averaged map has the fixed point solving $\sum_i(I-(I-\eta A_i)^E)(x-c_i)=0$, a weighted average of the $c_i$ with weights $I-(I-\eta A_i)^E$ instead of $\eta EA_i$. Unless all $A_i$ are equal or all $c_i$ coincide, this is not $x^\ast$: the more local steps, the more each client is pulled to its own optimum, and the bias persists however many rounds are run. This is client drift. **SCAFFOLD** (Karimireddy et al., 2020) corrects each local gradient with control variates, using $\nabla f_i(y)-c_i^{\mathrm{cv}}+c^{\mathrm{cv}}$, where $c_i^{\mathrm{cv}}$ estimates the client's gradient and $c^{\mathrm{cv}}$ the average; at the fixed point the corrected local gradients equal the global gradient, so local steps no longer drift. FedProx adds a proximal term $\frac\mu2\lVert y-x\rVert^2$, which limits but does not remove the drift.

In the laboratory, with 10 clients in 5 dimensions, both methods reached the minimiser to $10^{-15}$ with one local step; with 5 and 20 local steps FedAvg stopped at distances 0.148 and 0.376, while SCAFFOLD reached $8.9\times10^{-16}$ and $7.0\times10^{-16}$.

```python
# Client drift in federated averaging on quadratic clients f_i(x) = 0.5 (x - c_i)' A_i (x - c_i): with several local steps
# FedAvg converges to a point that is not the global minimiser; SCAFFOLD's control variates remove the drift.
import numpy as np
r57i_rng = np.random.default_rng(5709)
K, d, eta = 10, 5, 0.05
A = [np.diag(r57i_rng.uniform(0.2, 5.0, d)) for _ in range(K)]; c = [r57i_rng.normal(0, 2, d) for _ in range(K)]
x_star = np.linalg.solve(sum(A), sum(Ai @ ci for Ai, ci in zip(A, c)))
grad = lambda i, x: A[i] @ (x - c[i])
for local in (1, 5, 20):
    x = np.zeros(d)
    for r in range(500):
        xs = []
        for i in range(K):
            y = x.copy()
            for _ in range(local): y -= eta * grad(i, y)
            xs.append(y)
        x = np.mean(xs, 0)
    xs_s = np.zeros(d); ci_ = [np.zeros(d) for _ in range(K)]; cg = np.zeros(d)
    for r in range(500):                                                         # SCAFFOLD (option II control variates)
        ys, new_c = [], []
        for i in range(K):
            y = xs_s.copy()
            for _ in range(local): y -= eta * (grad(i, y) - ci_[i] + cg)
            new_c.append(ci_[i] - cg + (xs_s - y) / (local * eta)); ys.append(y)
        cg = cg + np.mean([nc - oc for nc, oc in zip(new_c, ci_)], 0); ci_ = new_c; xs_s = np.mean(ys, 0)
    print(f"{local:2d} local steps: distance to the global minimiser after 500 rounds, FedAvg {np.linalg.norm(x - x_star):.2e}, SCAFFOLD {np.linalg.norm(xs_s - x_star):.2e}")
```

### Correcting losses for label noise

For binary labels with class-conditional flip rates $\rho_+=P(\tilde y=-1\mid y=+1)$ and $\rho_-=P(\tilde y=+1\mid y=-1)$ with $\rho_++\rho_-<1$, Natarajan et al. (2013) define the **backward-corrected** loss

```math
\tilde\ell(t,\tilde y)=\frac{(1-\rho_{-\tilde y})\thinspace\ell(t,\tilde y)-\rho_{\tilde y}\thinspace\ell(t,-\tilde y)}{1-\rho_+-\rho_-},
```

which satisfies $\mathbb E_{\tilde y\mid y}[\tilde\ell(t,\tilde y)]=\ell(t,y)$ for every score $t$: minimising the corrected loss on noisy labels minimises the clean risk in expectation. It is the inverse of the noise transition matrix applied to the vector of losses; the forward correction of the main text instead applies the transition matrix to the model's probabilities. Backward correction can produce negative losses, which a flexible model can drive to $-\infty$ by overfitting, so forward correction is usually more stable for networks. Both need the flip rates. They are identified at **anchor points**: at an $x$ that is surely positive, the noisy posterior equals $1-\rho_+$, and at a surely negative one it equals $\rho_-$, so the extremes of a well-estimated noisy posterior give the rates (Patrini et al., 2017, use the most confident examples per class). A misspecified probabilistic model that saturates to 0 and 1 gives wrong extremes.

In the laboratory, the expected corrected loss matched the clean logistic loss to $4.4\times10^{-16}$ for every score, and the corrected loss for a noisy positive at score 4 was $-1.760$. With $\rho_+=0.2$ and $\rho_-=0.35$, a logistic regression fitted to the noisy labels reached noisy-posterior extremes of 0.933 and 0.131, far from the theoretical 0.80 and 0.35, because the logistic model cannot level off at those values; an estimate from 80 equal-count bins gave 0.822 and 0.396, close but pulled toward the middle where bins mix the classes.

```python
# Class-conditional label noise: the backward-corrected loss of Natarajan et al. is unbiased for the clean loss, and the
# noise rates are identified at anchor points, where the noisy posterior reaches 1 - rho_minus and rho_plus.
import numpy as np
from sklearn.linear_model import LogisticRegression
r57j_rng = np.random.default_rng(5710)
rho_p, rho_m = 0.2, 0.35                         # P(noisy -1 | clean +1), P(noisy +1 | clean -1)
logloss = lambda t, y: np.log1p(np.exp(-y * t))
def r57_backward(t, y):                          # y is the noisy label; rho_y is the flip rate of label y
    rho_y = np.where(y > 0, rho_p, rho_m); rho_my = np.where(y > 0, rho_m, rho_p)
    return ((1 - rho_my) * logloss(t, y) - rho_y * logloss(t, -y)) / (1 - rho_p - rho_m)
t = np.linspace(-4, 4, 9); worst = 0.0
for y in (1, -1):
    flip = rho_p if y > 0 else rho_m
    expected = (1 - flip) * r57_backward(t, np.full_like(t, y)) + flip * r57_backward(t, np.full_like(t, -y))
    worst = max(worst, np.abs(expected - logloss(t, y)).max())
print(f"largest |E_noisy[corrected loss] - clean loss| over scores and labels: {worst:.1e}; corrected loss at t = 4, noisy y = +1: {r57_backward(np.array([4.0]), np.array([1.0]))[0]:.3f} (can be negative)")
n = 40000; yc = np.where(r57j_rng.random(n) < 0.5, 1, -1); X = yc[:, None] * 2.0 + r57j_rng.normal(size=(n, 2))
flip = np.where(yc > 0, r57j_rng.random(n) < rho_p, r57j_rng.random(n) < rho_m); yn = np.where(flip, -yc, yc)
pn = LogisticRegression().fit(X, yn).predict_proba(X)[:, 1]                 # a logistic model cannot saturate below 1
proj = X.sum(1); order = np.argsort(proj); bins = np.array_split(order, 80)  # a flexible estimate: 80 equal-count bins
pbin = np.array([np.mean(yn[b] > 0) for b in bins])
print(f"noisy posterior at the anchors (theory: 1 - rho_plus = {1 - rho_p:.2f} at sure positives, rho_minus = {rho_m:.2f} at sure negatives): "
      f"logistic model {pn.max():.3f} and {pn.min():.3f}; binned estimate {pbin[-1]:.3f} and {pbin[0]:.3f}")
```

## Implementation laboratory

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, math
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import norm, binom
rng = np.random.default_rng(0); torch.manual_seed(0)

# 1. Covariate shift with a misspecified (linear) model: importance weighting via a domain classifier.
f_true = lambda x: np.sin(x) + 0.3 * x
xtr = rng.normal(-1, 1, 3000); xte = rng.normal(1.5, 0.7, 3000)
ytr, yte = f_true(xtr) + 0.1 * rng.normal(size=3000), f_true(xte) + 0.1 * rng.normal(size=3000)
dom = LogisticRegression().fit(np.r_[xtr, xte][:, None] ** [1, 2], np.r_[np.zeros(3000), np.ones(3000)])
pt = dom.predict_proba(xtr[:, None] ** [1, 2])[:, 1]; w = pt / (1 - pt); w /= w.mean()
def wls(x, y, w): A = np.c_[np.ones_like(x), x]; return np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * y))
for name, ww in (("unweighted", np.ones(3000)), ("importance-weighted", w)):
    b = wls(xtr, ytr, ww); print(f"{name:20s}: test MSE {np.mean((b[0] + b[1] * xte - yte) ** 2):.4f}")
print(f"effective sample size of the weights: {w.sum() ** 2 / (w ** 2).sum():.0f} of 3000")

# 2. Label shift: black-box shift estimation recovers the new class priors.
X, y = load_digits(return_X_y=True); X = X / 16.0
perm = rng.permutation(len(y)); tr, cal, te = perm[:900], perm[900:1300], perm[1300:]
clf = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
C = np.zeros((10, 10)); pc = clf.predict(X[cal])
for p_, t_ in zip(pc, y[cal]): C[p_, t_] += 1
C /= len(cal)
target = np.r_[np.full(3, 0.25), np.full(7, 0.25 / 7)]                              # classes 0-2 now dominate
probs = target[y[te]] / np.bincount(y[te], minlength=10)[y[te]]; idx = rng.choice(te, 2000, p=probs / probs.sum())
mu = np.bincount(clf.predict(X[idx]), minlength=10) / len(idx)
w_hat = np.linalg.lstsq(C, mu, rcond=None)[0]; prior_hat = np.clip(w_hat * np.bincount(y[cal], minlength=10) / len(cal), 0, None)
print("BBSE estimated priors:", (prior_hat / prior_hat.sum()).round(3), "\ntrue priors:          ", target.round(3))

# 3. Adversarial examples on digits: FGSM and PGD vs standard and adversarially trained MLPs.
Xt, Yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
trn, tst = torch.tensor(perm[:1400]), torch.tensor(perm[1400:])
def mlp(): return nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
def pgd(m, x, y, eps, steps=20, alpha=None, rand=True):
    # Project d so that x + d stays in [0, 1]. Clamping only inside the forward pass instead zeroes the
    # gradient for pixels pushed outside the box, which silently weakens the attack (see the results).
    alpha = alpha or eps / 4; d = (torch.rand_like(x) * 2 - 1) * eps if rand else torch.zeros_like(x)
    d = (x + d).clamp(0, 1) - x
    for _ in range(steps):
        d.requires_grad_(True); loss = F.cross_entropy(m(x + d), y)
        g, = torch.autograd.grad(loss, d); d = (d + alpha * g.sign()).clamp(-eps, eps); d = ((x + d).clamp(0, 1) - x).detach()
    return x + d
def train(adv_eps=0.0, epochs=60, idx=trn):
    torch.manual_seed(0); m = mlp(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(epochs):
        for b in idx[torch.randperm(len(idx))].split(64):
            xb, yb = Xt[b], Yt[b]
            if adv_eps > 0: xb = pgd(m, xb, yb, adv_eps, steps=7)
            loss = F.cross_entropy(m(xb), yb); opt.zero_grad(); loss.backward(); opt.step()
    return m
acc = lambda m, x, y: (m(x).argmax(1) == y).float().mean().item()
std_m, adv_m = train(), train(adv_eps=0.1)
for name, m in (("standard", std_m), ("adversarially trained (eps=0.1)", adv_m)):
    xs, ys = Xt[tst], Yt[tst]
    print(f"{name:32s}: clean {acc(m, xs, ys):.3f} | FGSM eps=0.1 {acc(m, pgd(m, xs, ys, 0.1, steps=1, alpha=0.1, rand=False), ys):.3f} "
          f"| PGD-20 eps=0.1 {acc(m, pgd(m, xs, ys, 0.1), ys):.3f} | PGD-20 eps=0.3 {acc(m, pgd(m, xs, ys, 0.3), ys):.3f}")

# 4. Randomized smoothing certificates (sigma = 0.25) for the standard model on a few test points.
sigma, N0 = 0.25, 2000
with torch.no_grad():
    radii = []
    for i in tst[:200]:
        noisy = Xt[i].expand(N0, -1) + sigma * torch.randn(N0, 64); counts = torch.bincount(std_m(noisy).argmax(1), minlength=10)
        cA = counts.argmax().item(); k = counts[cA].item()
        pA_lower = 0.0 if k == 0 else binom.ppf(0.001, N0, k / N0) / N0                    # crude lower confidence bound
        pA_lower = min(pA_lower, 1 - 1e-6)
        radii.append(sigma * norm.ppf(pA_lower) if (pA_lower > 0.5 and cA == Yt[i].item()) else -1)
radii = np.array(radii)
print(f"smoothed classifier: certified accuracy at l2 radius 0.0 / 0.25 / 0.5: {np.mean(radii >= 0):.2f} / {np.mean(radii >= 0.25):.2f} / {np.mean(radii >= 0.5):.2f}")

# 5. OOD detection on digits: in-distribution test digits vs uniform noise and vs inverted digits.
with torch.no_grad():
    zin, znoise, zinv = std_m(Xt[tst]), std_m(torch.rand(400, 64)), std_m(1 - Xt[tst])
for name, zo in (("uniform noise", znoise), ("inverted digits", zinv)):
    for sname, s in (("max softmax", lambda z: z.softmax(1).max(1).values), ("neg. energy", lambda z: torch.logsumexp(z, 1))):
        auc = roc_auc_score(np.r_[np.ones(len(zin)), np.zeros(len(zo))], np.r_[s(zin).numpy(), s(zo).numpy()])
        print(f"OOD {name:15s} {sname:12s}: AUROC {auc:.3f}")

# 6. DP-SGD with per-example clipping (torch.func) and an RDP accountant for the Poisson-subsampled Gaussian.
from torch.func import functional_call, vmap, grad
def rdp_subsampled_gaussian(q, sigma, alpha):
    ks = np.arange(alpha + 1); logc = np.array([math.lgamma(alpha + 1) - math.lgamma(k + 1) - math.lgamma(alpha - k + 1) for k in ks])
    terms = logc + (alpha - ks) * np.log1p(-q) + ks * np.log(q) + (ks ** 2 - ks) / (2 * sigma ** 2)
    m = terms.max(); return (m + np.log(np.exp(terms - m).sum())) / (alpha - 1)
def epsilon(q, sigma, steps, delta): return min(steps * rdp_subsampled_gaussian(q, sigma, a) + math.log(1 / delta) / (a - 1) for a in range(2, 256))
def dp_train(sigma, C=1.0, epochs=40, batch=64):
    torch.manual_seed(0); m = mlp(); params = {k: v.detach() for k, v in m.named_parameters()}
    lossf = lambda p, x, yy: F.cross_entropy(functional_call(m, p, (x[None],)), yy[None])
    psg = vmap(grad(lossf), in_dims=(None, 0, 0)); q = batch / len(trn); steps = 0; lr = 0.5
    for _ in range(epochs * len(trn) // batch):
        b = trn[torch.rand(len(trn)) < q]                                          # Poisson sampling
        if len(b) == 0: continue
        g = psg(params, Xt[b], Yt[b]); norms = torch.sqrt(sum((v.flatten(1) ** 2).sum(1) for v in g.values()))
        scale = (C / (norms + 1e-12)).clamp(max=1.0)
        for k_ in params:
            noisy = (g[k_] * scale.view(-1, *[1] * (g[k_].dim() - 1))).sum(0) + sigma * C * torch.randn_like(params[k_])
            params[k_] = params[k_] - lr * noisy / (q * len(trn))
        steps += 1
    with torch.no_grad(): a_ = (functional_call(m, params, (Xt[tst],)).argmax(1) == Yt[tst]).float().mean().item()
    return a_, epsilon(q, sigma, steps, 1e-5) if sigma > 0 else float("inf")
for s_ in (0.0, 0.8, 1.5):
    a_, e_ = dp_train(s_); print(f"DP-SGD sigma={s_}: test accuracy {a_:.3f}, epsilon at delta=1e-5: {e_:.2f}")

# 7. Membership inference by loss threshold: members = training points, non-members = held-out points.
def mia_auc(m, members, nonmembers):
    with torch.no_grad():
        li = F.cross_entropy(m(Xt[members]), Yt[members], reduction="none"); lo = F.cross_entropy(m(Xt[nonmembers]), Yt[nonmembers], reduction="none")
    return roc_auc_score(np.r_[np.ones(len(li)), np.zeros(len(lo))], -np.r_[li.numpy(), lo.numpy()])
small = trn[:150]; over = train(epochs=400, idx=small)
print(f"loss-threshold membership inference AUC: model on 1400 examples (60 epochs) {mia_auc(std_m, trn[:397], tst):.3f}; "
      f"model on 150 examples (400 epochs, test accuracy {acc(over, Xt[tst], Yt[tst]):.3f}) {mia_auc(over, small, tst[:150]):.3f}")

# 8. Label noise: 40% of labels of classes 1 and 7 swapped; forward correction with the known transition matrix.
ynoisy = y.copy(); flip = rng.random(len(y)) < 0.4
ynoisy[(y == 1) & flip] = 7; ynoisy[(y == 7) & flip] = 1
T = np.eye(10); T[1, 1] = T[7, 7] = 0.6; T[1, 7] = T[7, 1] = 0.4
def train_noisy(forward, epochs):
    torch.manual_seed(0); m = mlp(); opt = torch.optim.Adam(m.parameters(), 1e-3); Tt = torch.tensor(T, dtype=torch.float32)
    yn = torch.tensor(ynoisy)
    for _ in range(epochs):
        for b in trn[torch.randperm(len(trn))].split(64):
            p = m(Xt[b]).softmax(1); p = p @ Tt if forward else p
            loss = F.nll_loss(torch.log(p + 1e-8), yn[b]); opt.zero_grad(); loss.backward(); opt.step()
    sel = tst[(Yt[tst] == 1) | (Yt[tst] == 7)]
    return acc(m, Xt[tst], Yt[tst]), acc(m, Xt[sel], Yt[sel])
for ep in (15, 60):
    for fw in (False, True):
        a_all, a17 = train_noisy(fw, ep)
        print(f"{ep} epochs, {'forward-corrected' if fw else 'plain CE         '}: clean test accuracy {a_all:.3f}, on classes 1 and 7 {a17:.3f}")

# 9. Federated averaging: IID clients vs non-IID clients (each holding two digit classes), same local computation.
noniid = [trn[(Yt[trn] == 2 * c) | (Yt[trn] == 2 * c + 1)] for c in range(5)]
iid = list(trn[torch.randperm(len(trn))].chunk(5))
def fedavg(clients, local_steps, rounds=60):
    torch.manual_seed(0); g = mlp()
    for _ in range(rounds):
        states, sizes = [], []
        for cl in clients:
            m = mlp(); m.load_state_dict(g.state_dict()); opt = torch.optim.SGD(m.parameters(), 0.05)
            for _ in range(local_steps):
                b = cl[torch.randint(0, len(cl), (32,))]; loss = F.cross_entropy(m(Xt[b]), Yt[b]); opt.zero_grad(); loss.backward(); opt.step()
            states.append(m.state_dict()); sizes.append(len(cl))
        tot = sum(sizes); g.load_state_dict({k: sum(s[k] * n / tot for s, n in zip(states, sizes)) for k in states[0]})
    return acc(g, Xt[tst], Yt[tst])
for ls in (5, 50):
    print(f"FedAvg, {ls:2d} local steps x 60 rounds: IID clients {fedavg(iid, ls):.3f}, non-IID clients {fedavg(noniid, ls):.3f}")
```

**Measured results.** A linear model fit to a nonlinear function on training inputs centred at $-1$ had test MSE 0.351 on inputs centred at 1.5. Importance weighting with domain-classifier ratios halved this to 0.163, although the effective sample size of the weights was only 49 of 3,000, which shows how much variance weighting introduces. On digits, black-box shift estimation recovered the shifted priors (0.248, 0.231, and 0.267 for the three boosted classes, against 0.25) from predictions on 2,000 unlabelled test points. The standard MLP had clean accuracy 0.977, falling to 0.448 under FGSM and 0.401 under 20-step PGD at $\ell_\infty$ radius 0.1, and to 0 at radius 0.3. The PGD-trained model kept 0.907 (FGSM) and 0.882 (PGD) at radius 0.1, with clean accuracy 0.990, and also fell to 0 at radius 0.3, outside its training threat model. That collapse is the sanity check that the attack works. The first version of this laboratory clamped $x+\delta$ to $[0,1]$ inside the forward pass without projecting $\delta$. Its PGD was weaker than FGSM (accuracy 0.607 against 0.448), because the clamp zeroed the gradient for background pixels pushed below 0 by the random start, and they never moved again. A stronger attack doing worse than a weaker one is exactly the warning sign discussed above. Randomized smoothing with $\sigma=0.25$ certified 61% of test points at $\ell_2$ radius 0.25 and 15% at 0.5. For OOD detection, maximum softmax probability separated uniform noise from digits with AUROC 0.882 but inverted digits only with 0.626. The energy score did worse (0.632 and 0.143, the latter meaning that inverted digits looked more in-distribution than real ones), a reminder that no score is reliable across OOD types. DP-SGD reached 0.947 test accuracy without noise, 0.935 at $\epsilon=18.4$, and 0.854 at $\epsilon=5.7$ ($\delta=10^{-5}$), with the Rényi accountant above. The loss-threshold membership attack had AUC 0.487, chance level, against the model trained on 1,400 examples, and 0.615 against a model trained on only 150 examples for 400 epochs. With 40% of labels swapped between classes 1 and 7, forward correction with the known transition matrix raised accuracy on those classes from 0.575 to 0.800 after 15 epochs. After 60 epochs, both models had largely memorized the noise (0.525 and 0.587), which shows that loss correction does not prevent memorization by a high-capacity network and that early stopping matters. FedAvg with IID clients reached 0.909 and 0.962 test accuracy with 5 and 50 local steps per round, against 0.819 and 0.872 when each client held only two digit classes. This is the cost of client drift under non-IID data at equal computation.

## Interview questions with model answers

**"How do you correct for covariate shift?"** Estimate the density ratio with a classifier that distinguishes test from training inputs, and reweight the training loss. Check the effective sample size and the support overlap, because weighting cannot extrapolate. It matters most when the model is misspecified.

**"How should a robustness defence be evaluated?"** Specify the threat model. Use strong adaptive attacks (PGD with restarts, AutoAttack, and attacks tailored to the defence). Check for gradient masking: stronger attacks should not do worse, and accuracy should reach zero at large $\epsilon$. Report certified accuracy if claiming guarantees.

**"Explain DP-SGD."** Compute per-example gradients and clip each to norm $C$, so that one example's influence is bounded. Sum them, add Gaussian noise with standard deviation $\sigma C$, and step. Account for the privacy loss across steps with subsampling amplification, using an RDP or PRV accountant.

**"Is federated learning private?"** Not by itself. Updates can be inverted to reconstruct data. Secure aggregation hides individual updates from the server, and DP noise bounds what the aggregate reveals.

**"How do you find label errors in a dataset?"** Get out-of-sample predicted probabilities by cross-validation, estimate per-class confidence thresholds, flag examples whose given label disagrees confidently with the prediction, and review them. Estimate the noise transition matrix to correct training.

**"Your model has 99% accuracy. What do you check?"** Check for leakage: duplicates across splits, entity overlap, target leakage features, temporal leakage, and preprocessing fit on all data. Also check whether the class balance makes 99% trivial and whether the test set represents deployment.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Robustness and privacy questions test whether a candidate can state a threat model and a guarantee precisely, and then say what the guarantee does not cover.

**Q1 (math). "Why are high-dimensional linear models vulnerable to small adversarial perturbations?"** Goodfellow, Shlens, and Szegedy (2015) gave a linear argument. For a score $w^\top x$, an $\ell_\infty$ perturbation of size $\epsilon$ in the direction $\mathrm{sign}(w)$ changes the score by $\epsilon\Vert w\Vert_1$. If the $d$ weights have typical magnitude $m$, this is about $\epsilon md$, growing linearly with the dimension, while each individual input changes by only $\epsilon$. For an image with $d=150{,}000$ input values, a perturbation of $\epsilon=1/255$ per pixel, invisible to people, can change the score by hundreds of times the typical per-pixel weight. Deep networks are piecewise linear over large regions, so the same argument applies locally, which motivated the fast gradient sign method, $x+\epsilon\thinspace\mathrm{sign}(\nabla_xL)$, and its iterated, projected version (PGD). The laboratory shows the score change growing linearly with dimension at a fixed per-coordinate perturbation.

**Q2 (depth). "What does adversarial training optimize, and what does it cost?"** Adversarial training solves $\min_\theta\mathbb{E}[\max_{\Vert\delta\Vert\le\epsilon}L(f_\theta(x+\delta),y)]$, approximating the inner maximization with a few PGD steps per training example (Madry et al., 2018). It is the most reliable empirical defence against the threat model it was trained for, but costs several times standard training (one forward and backward pass per PGD step), reduces clean accuracy (a trade-off formalized by TRADES), suffers from "robust overfitting," in which robust test accuracy peaks and then declines while robust training accuracy keeps rising (early stopping helps), and gives little protection against other perturbation types (different norms, rotations, or semantic changes). Evaluation must use strong adaptive attacks, such as AutoAttack, because weak attacks or gradient masking make defences look robust when they are not (the short questions above). Certified methods such as randomized smoothing give provable guarantees for small $\ell_2$ radii at a further accuracy cost.

**Q3 (math). "Define $\epsilon$-differential privacy and derive the Laplace mechanism for a counting query."** A randomized mechanism $M$ is $\epsilon$-differentially private if for all datasets $D,D'$ differing in one individual's record and all sets of outputs $S$, $P(M(D)\in S)\le e^\epsilon P(M(D')\in S)$: no output becomes much more or less likely because of any one person. For a query $f$ with sensitivity $\Delta=\max\vert f(D)-f(D')\vert$, the Laplace mechanism releases $f(D)+\mathrm{Lap}(\Delta/\epsilon)$. The density ratio of the outputs at any value $z$ is $\exp((\vert z-f(D')\vert-\vert z-f(D)\vert)\epsilon/\Delta)\le e^\epsilon$ by the triangle inequality, which proves the guarantee. A count has sensitivity one, so with $\epsilon=0.5$ the noise has scale 2 and standard deviation $2\sqrt2\approx2.8$, negligible for counts in the thousands and destructive for counts of a few. Privacy loss composes: $k$ queries at $\epsilon$ each are $k\epsilon$-DP in the worst case, with better bounds from advanced composition and the moments accountant used for DP-SGD (the short questions above).

**Q4 (stats). "How does a loss-threshold membership-inference attack work, and what does it tell you?"** The attacker guesses that an example was in the training set if the model's loss on it is below a threshold, exploiting the fact that models fit training examples better than unseen ones. Its success, measured by the AUC of distinguishing members from non-members, is closely tied to the generalization gap: a model with no gap leaks little through this attack, a heavily overfitted one leaks a lot. Stronger attacks (LiRA, Carlini et al., 2022) calibrate per example using shadow models trained with and without it, and should be evaluated at low false-positive rates, since an attack that confidently identifies a few members is a real privacy breach even if its average accuracy is low. Membership inference is the standard empirical audit of privacy, complementing differential privacy's worst-case guarantee; regularization reduces average leakage, but only DP bounds the leakage for every individual. In the laboratory, a loss-threshold attack on polynomial regressions fitted to 20 noisy points has AUC $0.55$ for degree 1, $0.62$ for degree 5, and $0.92$ for degree 15, tracking the degree of overfitting.

**Q5 (math). "Under label shift, how do you estimate the new class priors from unlabelled data?"** Label shift assumes $p(y)$ changes while $p(x\mid y)$ stays fixed, for example a disease becoming more prevalent with the same symptoms per case. With a fixed classifier $h$, its confusion matrix on source validation data, $C_{ij}=P_{\text{source}}(h(x)=i,y=j)$, and the distribution of its predictions on target data, $\mu_i=P_{\text{target}}(h(x)=i)$, satisfy the linear system $\mu_i=\sum_jC_{ij}w_j$, where $w_j=q(y=j)/p(y=j)$ are the importance weights between target and source priors, because the classifier's behaviour given the class is the same in both domains. Black-box shift estimation (Lipton et al., 2018) solves $w=C^{-1}\mu$, which is consistent when $C$ is invertible (the classifier must be better than chance in a suitable sense), and then corrects the classifier's posteriors by Bayes' rule with the new priors (Chapter 7, Q5) or reweights training. EM-based methods (Saerens et al., 2002) are an alternative for calibrated probabilistic classifiers. The laboratory recovers a shifted prior from unlabelled predictions.

**Q6 (depth). "Does symmetric label noise change the Bayes-optimal classifier?"** For binary classification with labels flipped independently with probability $\eta<1/2$, the noisy posterior is $\tilde\eta(x)=(1-2\eta)\eta(x)+\eta$, an increasing affine function of the clean posterior, so $\tilde\eta(x)>1/2$ exactly when $\eta(x)>1/2$: the Bayes classifier is unchanged, and consistent learners still converge to it with enough data. The noise does reduce the effective signal, so more data are needed, and it distorts probability estimates, which must be corrected if calibrated probabilities are needed. Class-dependent or instance-dependent noise does change the optimal classifier in general, and large networks can memorize noisy labels, which hurts generalization in practice even when the Bayes classifier is unchanged; remedies include early stopping, robust losses, noise-transition-matrix corrections, and finding and fixing mislabelled examples (the short questions above).

```python
# Checks for the interview answers of this section.
import numpy as np
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

# Q1: score change under an l_inf perturbation in the sign direction grows linearly with dimension.
eps = 1 / 255
for d in (100, 10_000, 150_000):
    w = rng.standard_normal(d) * 0.01; print(f"Q1 d={d:>6}: score change {eps * np.abs(w).sum():.3f} = eps * ||w||_1, typical weight 0.01")

# Q3: Laplace mechanism satisfies the eps-DP density-ratio bound.
eps3, Delta = 0.5, 1.0; b = Delta / eps3; z = np.linspace(-20, 20, 2001); f1, f2 = 100.0, 101.0
dens = lambda z, f: np.exp(-np.abs(z - f) / b) / (2 * b)
ratio = dens(z + 100, f1) / dens(z + 100, f2)
print(f"Q3 max density ratio {ratio.max():.4f} <= e^eps = {np.exp(eps3):.4f}; noise sd {np.sqrt(2) * b:.3f}")

# Q4: membership-inference AUC grows with overfitting (polynomial regression of increasing degree, loss-threshold attack).
for deg in (1, 5, 15):
    aucs = []
    for _ in range(200):
        xtr, xte = rng.uniform(-1, 1, 20), rng.uniform(-1, 1, 20); f = lambda x: np.sin(3 * x)
        ytr, yte = f(xtr) + 0.3 * rng.standard_normal(20), f(xte) + 0.3 * rng.standard_normal(20)
        c = np.polyfit(xtr, ytr, deg); ltr, lte = (np.polyval(c, xtr) - ytr) ** 2, (np.polyval(c, xte) - yte) ** 2
        aucs.append(roc_auc_score(np.r_[np.ones(20), np.zeros(20)], -np.r_[ltr, lte]))
    print(f"Q4 degree {deg:>2}: membership-inference AUC {np.mean(aucs):.3f}")

# Q5: black-box shift estimation recovers the target prior.
K = 3; p_src = np.array([0.5, 0.3, 0.2]); q_tgt = np.array([0.2, 0.3, 0.5])
conf_given_y = np.array([[0.8, 0.1, 0.1], [0.15, 0.7, 0.15], [0.1, 0.2, 0.7]])     # P(h = i | y = j) columns sum to 1 below
Cy = conf_given_y.T            # Cy[i, j] = P(h=i | y=j)
C = Cy * p_src[None, :]        # joint P(h=i, y=j) on the source
y_t = rng.choice(K, 100_000, p=q_tgt); h_t = np.array([rng.choice(K, p=Cy[:, j]) for j in y_t[:20000]])
mu = np.bincount(h_t, minlength=K) / len(h_t); w = np.linalg.solve(C, mu)
print("Q5 estimated target prior:", np.round(w * p_src, 3), " true:", q_tgt)

# Q6: symmetric noise keeps the Bayes decision: noisy posterior is (1-2 eta) eta(x) + eta.
eta_x = np.linspace(0, 1, 11); noise = 0.3
print("Q6 decisions agree:", np.array_equal(eta_x > 0.5, ((1 - 2 * noise) * eta_x + noise) > 0.5))
```

**Q7 (math). "Your team reports $(\epsilon,\delta)=(1,10^{-5})$ for 100 releases of a Gaussian mechanism, using the classical calibration per release and basic composition. What is wrong?"** Everything is loose. The classical calibration $\sigma=\Delta\sqrt{2\log(1.25/\delta)}/\epsilon$ is sufficient but not tight (in the laboratory the exact $\delta$ at that $\sigma$ was $4\times10^{-8}$ instead of $10^{-5}$ at $\epsilon=1$), and basic composition adds the per-release values of $\epsilon$. Compose exactly instead: each release is $(\Delta/\sigma)$-GDP, and 100 of them are $(10\Delta/\sigma)$-GDP, whose exact $(\epsilon,\delta)$ curve follows from the analytic formula. For $\sigma=4\Delta$, exact composition gave $\epsilon=13.2$ against 15.1 for RDP and 118 for basic composition. If batches are shuffled rather than Poisson-sampled, the amplification analysis does not apply as reported (Chua et al., 2024).

**Q8 (stats). "How would you check that a DP-SGD implementation actually provides its claimed $\epsilon$?"** Audit it: insert canaries, train with and without them (or, with one run, insert many independently), run the strongest available membership test, and convert Clopper–Pearson bounds on its TPR and FPR into a lower bound $\log((\underline{\mathrm{TPR}}-\delta)/\overline{\mathrm{FPR}})$ on $\epsilon$. A lower bound above the claim proves a bug; one below proves nothing about the claim's tightness. Expect loose bounds unless many runs or strong canaries are used: on an exactly known Gaussian mechanism with $\epsilon=4.38$, 100,000 runs per world gave a bound of only 2.53 in the laboratory.

**Q9 (depth). "Why does federated averaging with many local steps converge to the wrong model on non-IID clients, and what fixes it?"** With $E$ local steps, each client moves toward its own optimum, and the averaged update's fixed point weights client optima by $I-(I-\eta A_i)^E$ rather than by their curvature in the global objective, so it differs from the global minimiser whenever clients' optima and curvatures differ. More rounds do not remove the bias (distance 0.38 after 500 rounds with 20 local steps in the laboratory). SCAFFOLD's control variates make the local gradient equal the global gradient at the fixed point (distance $10^{-15}$); FedProx limits the drift; fewer local steps or smaller learning rates trade communication for accuracy.

**Q10 (depth). "A backdoor detector based on the top singular vector of each class's features misses a known poison. Is the detector broken?"** Not necessarily. A poison that shifts a fraction $\beta$ of $n$ examples by $\Delta$ along a direction adds a covariance spike $\beta(1-\beta)\Delta^2$; for $d$-dimensional isotropic features the top sample eigenvector carries information about it only above the BBP threshold $\sqrt{d/n}$. In the laboratory, a 5% poison shifted by 3 (spike 0.43, threshold 0.18) was found with recall 0.74, while a 1% poison with the same shift (spike 0.09) was invisible. Small, near-constant numbers of poisoned documents can still be effective in pretraining (Souly et al., 2025), so spectral defences must be combined with provenance and data filtering.

```python
# Checks for Q7 and Q9.
import numpy as np
from scipy.stats import norm
# Q7: 100 Gaussian releases with mu = 1/4 compose to mu = 2.5; their exact delta at epsilon = 13.207 is about 1e-5.
mu57q = 0.25 * np.sqrt(100); e57q = 13.207
print(f"Q7 exact delta of the composition at epsilon {e57q}: {norm.cdf(-e57q / mu57q + mu57q / 2) - np.exp(e57q) * norm.cdf(-e57q / mu57q - mu57q / 2):.2e}")
# Q9: the FedAvg fixed point for two one-dimensional clients with curvatures a_i and optima c_i, E local steps.
a57q, c57q, eta57q = np.array([1.0, 4.0]), np.array([0.0, 1.0]), 0.1
for E in (1, 10):
    wts = 1 - (1 - eta57q * a57q) ** E
    print(f"Q9 E = {E}: FedAvg fixed point {np.sum(wts * c57q) / wts.sum():.4f}, global minimiser {np.sum(a57q * c57q) / a57q.sum():.4f}")
```

## Exercises

**Exercise 57.1.** Show that the Gaussian mechanism's noise must scale with the sensitivity.

*Solution.* For neighbouring datasets, the outputs are Gaussians with means differing by at most $\Delta_2$. Their privacy loss random variable is Gaussian with mean $\Delta_2^2/(2\sigma^2)$ and variance $\Delta_2^2/\sigma^2$, so for fixed $(\epsilon,\delta)$, $\sigma$ must grow proportionally to $\Delta_2$.

**Exercise 57.2.** A randomized-smoothing classifier with $\sigma=0.5$ has $p_A=0.99$. What is the certified radius?

*Solution.* $R=0.5\thinspace \Phi^{-1}(0.99)=0.5\times2.326=1.16$ in $\ell_2$.

**Exercise 57.3.** Why does training on PGD examples cost several times more than standard training?

*Solution.* Each PGD step requires a forward and a backward pass with respect to the input. With $K$ steps per batch, the cost is about $K+1$ times that of standard training.

**Exercise 57.4.** Explain why averaging per-class accuracy over random splits can hide leakage from patients appearing in both training and test sets.

*Solution.* Records from the same patient are correlated (same anatomy, scanner, and conditions). A random split puts some in training and some in test, so the model can recognize the patient rather than the disease, which inflates test accuracy relative to new patients. Split by patient instead.

**Exercise 57.5.** Show that $\mathbb E_p[w^2]=e^{\mu^2}$ for $p=\mathcal N(0,1)$, $q=\mathcal N(\mu,1)$ and $w=q/p$.

*Solution.* $w(x)=e^{\mu x-\mu^2/2}$, so $\mathbb E_p[w^2]=e^{-\mu^2}\mathbb E_p[e^{2\mu x}]=e^{-\mu^2}e^{2\mu^2}=e^{\mu^2}$, using the Gaussian moment generating function $\mathbb E[e^{tx}]=e^{t^2/2}$.

**Exercise 57.6.** Derive amplification by Poisson subsampling for an $\epsilon$-DP mechanism.

*Solution.* Let $D'=D\cup\lbrace z\rbrace$. The subsample of $D'$ contains $z$ with probability $q$, so $P_{D'}(S)=(1-q)P_0(S)+qP_1(S)$, where $P_0$ is the output law without $z$ (equal to $`P_D(S)`$) and $P_1$ with it. By $\epsilon$-DP of the base mechanism, coupling the subsamples that differ only in $z$, $P_1(S)\le e^\epsilon P_0(S)$, so $P_{D'}(S)\le(1-q+qe^\epsilon)P_D(S)$. In the other direction, $P_1(S)\ge e^{-\epsilon}P_0(S)$ gives $P_D(S)\le P_{D'}(S)/(1-q+qe^{-\epsilon})$, and $(1-q+qe^{-\epsilon})^{-1}\le1+q(e^\epsilon-1)$ because $(e^\epsilon-q(e^\epsilon-1))(1+q(e^\epsilon-1))=e^\epsilon+q(1-q)(e^\epsilon-1)^2\ge e^\epsilon$. Hence $\epsilon'=\log(1+q(e^\epsilon-1))$.

**Exercise 57.7.** Show that for a linear classifier and an $\ell_2$ adversary of radius $\epsilon$, adversarial training with the hinge loss is the hinge loss with margin $1+\epsilon\lVert w\rVert_2$.

*Solution.* $\min_{\lVert\delta\rVert_2\le\epsilon}y\thinspace w^\top(x+\delta)=y\thinspace w^\top x-\epsilon\lVert w\rVert_2$, so $\max_\delta\max(0,1-yw^\top(x+\delta))=\max(0,1+\epsilon\lVert w\rVert_2-yw^\top x)$. The adversarial objective penalises $\lVert w\rVert_2$ inside the loss, much like a margin-maximising SVM.

**Exercise 57.8.** Verify that the backward-corrected loss is unbiased for a positive clean label.

*Solution.* With $y=+1$, $\tilde y=+1$ with probability $1-\rho_+$ and $-1$ with probability $\rho_+$. The expectation is $\frac{(1-\rho_+)[(1-\rho_-)\ell(t,1)-\rho_+\ell(t,-1)]+\rho_+[(1-\rho_+)\ell(t,-1)-\rho_-\ell(t,1)]}{1-\rho_+-\rho_-}$. The $\ell(t,-1)$ terms cancel, and the $\ell(t,1)$ coefficient is $\frac{(1-\rho_+)(1-\rho_-)-\rho_+\rho_-}{1-\rho_+-\rho_-}=1$.

**Exercise 57.9.** A dashboard releases a histogram with a row-level privacy guarantee. The documentation claims that removing a person has the same guarantee, but a person can contribute up to 12 visits. What clarification and redesign would support the claim?

*Solution.* Identify the actual neighboring relation and every released version of the histogram. Removing a person can remove 12 rows, so the one-row guarantee cannot be used directly for that comparison. State the group bound under the cap, or aggregate by person, cap the person's total contribution and calibrate the mechanism to that person-level sensitivity. Use a matching sampling policy and account for repeated releases. Audit the contribution cap and include it in the release documentation.

## Fundamentals and follow-up

### Robust and subgroup evaluation

**Fundamentals.** A classifier is correct on 92 of 100 clean examples and on 68 of the same examples under a fixed measurement perturbation. Give the absolute accuracy difference.

**Follow-up.** Design a paired check that distinguishes a meaningful robustness improvement from improvement caused by dropping difficult inputs after perturbation.

### Worked solutions

**Fundamentals.** The difference is $`92\%-68\%=24`$ percentage points. The perturbation is part of the evaluation protocol.

**Follow-up.** Fix the original test examples and the perturbation procedure before comparing models. Score every original example in both conditions, retaining failures under a stated outcome policy. Count predictions that switch from correct to incorrect and the reverse, and compute uncertainty by resampling original examples or their parent groups with their paired predictions.

## Further reading

Quiñonero-Candela et al., *Dataset Shift in Machine Learning* (2009). Shimodaira, "Improving predictive inference under covariate shift" (2000). Lipton, Wang, and Smola, "Detecting and correcting for label shift with black box predictors" (ICML 2018). Szegedy et al. (2014). Goodfellow, Shlens, and Szegedy (2015). Madry et al., "Towards deep learning models resistant to adversarial attacks" (ICLR 2018). Athalye, Carlini, and Wagner, "Obfuscated gradients give a false sense of security" (ICML 2018). Croce and Hein, "AutoAttack" (ICML 2020). Cohen, Rosenfeld, and Kolter, "Certified adversarial robustness via randomized smoothing" (ICML 2019). Hendrycks and Gimpel (2017) and Liu et al., "Energy-based out-of-distribution detection" (NeurIPS 2020). Gu et al., "BadNets" (2017). Dwork and Roth, *The Algorithmic Foundations of Differential Privacy* (2014). Abadi et al., "Deep learning with differential privacy" (CCS 2016). Mironov, "Rényi differential privacy" (2017), and Mironov, Talwar, and Zhang (2019). McMahan et al., "Communication-efficient learning of deep networks from decentralized data" (2017). Bonawitz et al., "Practical secure aggregation" (CCS 2017). Karimireddy et al., "SCAFFOLD" (ICML 2020). Shokri et al., "Membership inference attacks" (S&P 2017). Carlini et al., "Membership inference attacks from first principles" (S&P 2022) and "Extracting training data from large language models" (USENIX Security 2021). Patrini et al., "Making deep neural networks robust to label noise: a loss correction approach" (CVPR 2017). Northcutt, Jiang, and Chuang, "Confident learning" (JAIR 2021). Ratner et al., "Snorkel" (VLDB 2018). Settles, "Active learning literature survey" (2009). Lee et al., "Deduplicating training data makes language models better" (ACL 2022). The fairness material in [Fairness and Machine Learning](source:B14) complements the data-centric discussion.

For the theory part: Cortes, Mansour and Mohri, "Learning bounds for importance weighting" (NeurIPS 2010); Byrd and Lipton ([arXiv:1812.03372](https://arxiv.org/abs/1812.03372)); Duchi and Namkoong ([arXiv:1810.08750](https://arxiv.org/abs/1810.08750)); Sagawa et al., group DRO ([arXiv:1911.08731](https://arxiv.org/abs/1911.08731)); Liu et al., JTT ([arXiv:2107.09044](https://arxiv.org/abs/2107.09044)); Kirichenko, Izmailov and Wilson, last-layer retraining ([arXiv:2204.02937](https://arxiv.org/abs/2204.02937)); Miller et al., accuracy on the line ([arXiv:2107.04649](https://arxiv.org/abs/2107.04649)); Baek et al., agreement on the line ([arXiv:2206.13089](https://arxiv.org/abs/2206.13089)); Saerens, Latinne and Decaestecker (Neural Computation 2002); Alexandari, Kundaje and Shrikumar ([arXiv:1901.06852](https://arxiv.org/abs/1901.06852)); Azizzadenesheli et al. ([arXiv:1903.09734](https://arxiv.org/abs/1903.09734)); Garg et al., a unified view of label shift estimation ([arXiv:2003.07554](https://arxiv.org/abs/2003.07554)); Tsipras et al. ([arXiv:1805.12152](https://arxiv.org/abs/1805.12152)); Schmidt et al. ([arXiv:1804.11285](https://arxiv.org/abs/1804.11285)); Bubeck and Sellke, a universal law of robustness ([arXiv:2105.12806](https://arxiv.org/abs/2105.12806)); Rice, Wong and Kolter ([arXiv:2002.11569](https://arxiv.org/abs/2002.11569)); Wang et al. ([arXiv:2302.04638](https://arxiv.org/abs/2302.04638)); Gowal et al., IBP ([arXiv:1810.12715](https://arxiv.org/abs/1810.12715)); Zhang et al., CROWN ([arXiv:1811.00866](https://arxiv.org/abs/1811.00866)); Carlini et al., "(Certified!!) adversarial robustness for free" ([arXiv:2206.10550](https://arxiv.org/abs/2206.10550)); Bates et al., "Testing for outliers with conformal p-values" ([arXiv:2104.08279](https://arxiv.org/abs/2104.08279)); Fang et al., "Is out-of-distribution detection learnable?" ([arXiv:2210.14707](https://arxiv.org/abs/2210.14707)); Tran, Li and Madry, spectral signatures ([arXiv:1811.00636](https://arxiv.org/abs/1811.00636)); Carlini et al., "Poisoning web-scale training datasets is practical" ([arXiv:2302.10149](https://arxiv.org/abs/2302.10149)); Souly et al. ([arXiv:2510.07192](https://arxiv.org/abs/2510.07192)); Balle and Wang, analytic Gaussian mechanism ([arXiv:1805.06530](https://arxiv.org/abs/1805.06530)); Dong, Roth and Su, Gaussian differential privacy ([arXiv:1905.02383](https://arxiv.org/abs/1905.02383)); Gopi, Lee and Wutschitz, PRV accountant ([arXiv:2106.02848](https://arxiv.org/abs/2106.02848)); Chua et al., "How private are DP-SGD implementations?" ([arXiv:2403.17673](https://arxiv.org/abs/2403.17673)); Bassily, Smith and Thakurta (FOCS 2014); Li et al. ([arXiv:2110.05679](https://arxiv.org/abs/2110.05679)); McKenna et al. ([arXiv:2501.18914](https://arxiv.org/abs/2501.18914)); Sinha et al., VaultGemma ([arXiv:2510.15001](https://arxiv.org/abs/2510.15001)); Steinke, Nasr and Jagielski ([arXiv:2305.08846](https://arxiv.org/abs/2305.08846)); Panda et al., privacy auditing of LLMs ([arXiv:2503.06808](https://arxiv.org/abs/2503.06808)); Carlini et al., LiRA ([arXiv:2112.03570](https://arxiv.org/abs/2112.03570)); Duan et al. ([arXiv:2402.07841](https://arxiv.org/abs/2402.07841)); Karimireddy et al., SCAFFOLD ([arXiv:1910.06378](https://arxiv.org/abs/1910.06378)); Natarajan et al., "Learning with noisy labels" (NeurIPS 2013); Patrini et al. ([arXiv:1609.03683](https://arxiv.org/abs/1609.03683)). The 2023–2025 papers were read at the level of their abstracts.
