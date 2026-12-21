# Research reasoning, paper critique, and research proposals

A classifier can reach 87% accuracy on pure noise if feature selection uses labels from the test set. In the laboratory below, the inputs and labels are independent. Selecting features before the split lets test labels influence which features enter the model. Repeating the selection inside the training split removes that route. The comparison shows how the evaluation procedure can create an apparent gain.

The same reasoning applies when a new module raises accuracy by two points or a training run becomes unstable. Start with the observation, name two explanations that predict different outcomes, and choose the smallest experiment that can distinguish them. This chapter develops that method through fair baselines, uncertainty across training runs, paper critique and worked research proposals.

## The research loop

**From observation to update.** A useful loop is: observation, hypotheses, predictions, experiment, result, update. Suppose long-context accuracy collapses beyond 32k tokens. One hypothesis is that the position representation fails to extrapolate. It predicts that changing only the position encoding, with the same model, training tokens, optimizer, and context distribution, should help tasks with long dependency distances and need not help short ones. The result changes the belief in that hypothesis, and the next experiment follows from the new belief. Engineering may legitimately ask only which configuration is best; research also asks why it works and under which conditions it will keep working. A result without an explanation can be useful engineering, but it is weaker knowledge.

**A hypothesis must make a discriminating prediction.** "The model needs better representations" predicts almost nothing. "The degradation comes from extrapolating absolute distances in RoPE, not from insufficient memory capacity" predicts something specific: if rescaling RoPE restores accuracy while retrieval with controlled distances remains intact, the positional explanation gains; if the model cannot recover a relevant token even when its distance is short, retrieval capacity is the problem. The value of a hypothesis lies in the observations it forbids.

**Several hypotheses at once.** The first explanation is rarely the only one. A training-loss spike, for instance, may come from a bad data batch, a learning rate too high for the current curvature, overflow in reduced precision, corrupted communication between devices, or a pathology of the optimizer state. The aim is not to brainstorm endlessly but to find experiments that divide this set efficiently. Halving the learning rate removes the spike under the curvature hypothesis and not under the data hypothesis; skipping the suspect shard does the opposite.

**Information gain.** Write prior probabilities $P(H_i)$ over the hypotheses and, for an experiment with outcomes $o$, the likelihoods $P(o\mid H_i)$. After outcome $o$, multiply each hypothesis's prior by the probability of seeing that outcome under the hypothesis. Normalize these products by their sum, the overall probability $P(o)$, to obtain $P(H_i\mid o)$. For instance, take two equally likely explanations for a loss spike. If the observed recovery has probabilities 0.9 and 0.3 under the two explanations, its overall probability is $0.5\cdot0.9+0.5\cdot0.3=0.6$. The posterior probability of the first explanation becomes $0.45/0.6=0.75$. Let $H$ denote the random hypothesis. The entropy $\mathcal H$ of a discrete distribution with probabilities $p_i$ is $-\sum_i p_i\log p_i$, with terms at zero interpreted by continuity. It measures uncertainty before or after an observation. The *expected information gain* is the prior entropy minus the posterior entropy averaged over possible outcomes,

```math
\mathrm{EIG}=\mathcal{H}\big(P(H)\big)-\sum_oP(o)\thinspace \mathcal{H}\big(P(H\mid o)\big),\qquad P(o)=\sum_iP(o\mid H_i)P(H_i),
```

which is the mutual information between the hypothesis and the outcome by the entropy definition of mutual information. If the likelihood of each outcome is identical under all hypotheses, the common likelihood cancels in Bayes' rule for every outcome of positive probability. The posterior equals the prior after every observation, so information gain is zero; the laboratory shows that rerunning with a new seed tells nothing about the cause of the loss spike, while skipping the suspect data shard gives the most information for that prior. Nobody computes this in an interview, but the formula states the principle: an experiment is valuable when the hypotheses predict different outcomes for it, and its value per unit cost decides the order in which experiments are run.

**Calibrated conclusions.** Results rarely make a hypothesis true or false. "This increases confidence that positional extrapolation contributes materially, but does not rule out a retrieval-capacity limit" is the right form. Distinguish evidence (what was measured), interpretation (what it suggests), and proof (what follows necessarily).

**Observation is not explanation.** "Method A has lower validation loss" is an observation. "Method A learns better representations" is an explanation that needs further evidence, because A may simply have more parameters, more compute, stronger regularization, or an easier optimization problem. Do not smuggle a mechanism into a description.

**Correlation is not mechanism.** If representation rank and accuracy rise together, a third factor may drive both. A mechanistic claim needs an intervention on the proposed cause, through the proposed pathway, with a predicted effect on the outcome. Mediation analysis states what must be shown for a chain $A\to M\to Y$ (treatment $A$, mediator $M$, outcome $Y$): that $A$ changes $M$, that $M$ affects $Y$, and that intervening on $M$ changes $Y$ in the predicted way.

**Ablations are counterfactuals, if they are controlled.** Removing a component approximates the intervention "component set to zero", but only if nothing else changes. Removing a block also removes parameters, compute, depth, and perhaps training stability, and each of these can explain the result. A good ablation changes one scientifically relevant factor, keeps resource budgets comparable, and tests a prediction of the hypothesis.

**Four kinds of validity.** A claim can fail in four distinct ways, and critique is easier when they are separated. *Internal validity*: did the experiment isolate the treatment, or did something else change? *External validity*: does the result hold beyond the tested datasets, scales, and settings? *Construct validity*: does the metric measure the concept claimed? Perplexity is weak evidence of "reasoning", and a judge score is a weak operationalization of "alignment". *Statistical conclusion validity*: is the effect distinguishable from noise, with adequate power and multiplicity control? "Our objective improves alignment" hides one question of each kind.

## Fair comparisons

**Match the resource that the claim concerns.** If a new module adds 20% parameters and improves accuracy by one point, compare with a baseline widened to the same parameter count; if the gain disappears, capacity explains it. If an architecture costs 1.5 times the training FLOPs, compare at equal FLOPs, by shrinking it or training the baseline longer. If FLOPs do not reflect cost (a sparse kernel that runs poorly on GPUs), compare at equal wall-clock time or equal cost. If the method doubles inference latency, compare quality against latency, memory, throughput, and energy. The right control depends on the claim, and a paper that claims efficiency must match the resource it claims to save.

**Pareto frontiers.** When methods differ in quality $Q$ and cost $C$, A dominates B if $Q_A\ge Q_B$ and $C_A\le C_B$ with at least one strict inequality. Only non-dominated methods matter, and "better" is incomplete without the cost axis. A result belongs on a frontier plot.

**Control the data and the recipe.** A method trained on filtered data compared with a baseline on raw data says nothing about the architecture; data (filtering, deduplication, tokenizer, sequence length, augmentation, curriculum) is often a stronger confounder than the model. The optimization recipe is subtler. Some architectures need different hyperparameters, so there are two valid questions: the effect of the architecture under a matched recipe, and the best achievable result of each after fair tuning. They are different experiments, and a careful paper reports both. If a method works only after special tuning, that is itself a finding.

**Tuning budgets.** If the new method receives 100 tuning runs and the baseline three, the comparison is biased, because the maximum over more noisy trials is larger (Problem 61.21). Treat tuning compute as an experimental resource and give each method the same search budget, or report performance as a function of search budget. The laboratory measures the bias directly: the best of 30 random configurations, chosen on a 150-example validation set, scored 2.3 points higher on validation than on test, against 1.2 points for an average configuration.

**Pair runs and repeat the comparison.** Train both methods on the same split and present training examples in the same order within each pair. A split that happens to be easy can raise both scores, and much of that variation can cancel when you subtract. The laboratory uses ten paired seeds. The accuracy of one configuration varied by about 1.1 points across runs, while the paired differences varied by 0.45 points. Pairing helps when the two scores tend to move together. Repeat the pairs with independently chosen seeds to measure how much the result changes across runs. When model shapes differ, identical initial weights may be impossible. The split and example order can still be shared.

**Selection protocols.** Use the same checkpoint-selection rule for every method: reporting the best of 100 evaluations for one method and the final checkpoint for the other is unfair, and repeatedly choosing checkpoints on the same validation set overfits it. For generative models, prompts, few-shot examples, temperature, top-p, beam size, and token limits change scores, so they must be fixed or tuned with equal budgets. Comparing best-of-64 sampling with greedy decoding conflates the model with test-time compute; report quality against inference budget. A model with retrieval or tools against one without is a system comparison, which is legitimate if stated; decomposing base model, retrieval, tools, and reranking shows each component's contribution.

**Baselines.** A method that beats a weak baseline proves little, and a surprising fraction of published gains shrink or vanish against a modern, well-tuned baseline with the same data and augmentation. A *lower-bound* baseline (majority class, nearest neighbour, linear probe, TF-IDF with logistic regression) shows whether complexity is justified. An *oracle* baseline shows the headroom: if perfect retrieval adds only one point, a better retriever cannot add twenty. In a pipeline $A\to B\to C$, replacing each component by an oracle in turn measures the recoverable gap of each, and research should go where the gap is largest. A *ceiling analysis* compares the system with the best achievable score (human agreement, label noise): from 98.7% against a 99% ceiling, a complex method worth 0.05 points is low value.

**Error decomposition and slices.** Instead of one aggregate score, classify failures (for question answering: retrieval failure, reasoning failure, missing knowledge, formatting, hallucination) and count them. If 70% of failures are retrieval, decoder improvements have limited room. The taxonomy needs clear definitions and several annotators, or the research agenda follows annotation noise. Aggregates hide conditional failures, so slice by length, difficulty, domain, language, rarity, and confidence, where mechanisms often show clearly. But searching 100 slices and reporting the one with a large gain is a multiple-comparison problem: discover slices on exploratory data and confirm them on held-out data.

### Practice with a larger batch and the same number of steps

Run A uses batches of 512 examples and run B uses batches of 8,192. Both train for 10,000 optimizer steps. Run A processes $512\cdot10{,}000=5.12$ million examples, while run B processes $8{,}192\cdot10{,}000=81.92$ million. B saw 16 times as many example presentations. Those presentations can include repeats, and sequences of different lengths can give different token counts at the same example count. If B scored better, the experiment does not isolate a benefit from batch size.

For an equal-example comparison with the same 5.12 million presentations, run B for $5{,}120{,}000/8{,}192=625$ steps. Keep the stream of example presentations comparable and state how the learning-rate schedule and warmup are expressed. The step count now differs, which is an inherent part of using larger batches at fixed data. Report a separate fixed-compute comparison if efficiency is the claim, and state whether compute means measured accelerator time, training FLOPs or total cost.

## Testing mechanisms

**Train and validation together.** Comparing training loss as well as validation loss separates explanations. If A beats B on both, better optimization or expressivity is plausible. If training loss is equal and validation better, generalization is. If training loss is worse and validation better, A acts as a regularizer or a better inductive bias, not as a better optimizer. If training improves and validation does not, the extra fit is not transferring: memorization, a distribution mismatch, or a metric that does not capture the improvement. If neither improves, the bottleneck is optimization, data, or capacity. Plotting loss against steps, tokens, and wall-clock time adds a further distinction: a method that reaches the same final loss sooner improves efficiency, not the asymptote. Token efficiency and wall-clock efficiency differ when the cost per token differs, so report both.

**Negative and positive controls.** If a method is said to help through better long-range modelling, test it on a task where long-range dependencies are irrelevant; a gain of the same size there weakens the mechanism (a negative control). If a diagnostic is supposed to detect retrieval failure, check that it detects a failure induced on purpose (a positive control); a metric that misses a known failure cannot be trusted on an unknown one.

**Synthetic tasks that keep the mechanism.** Synthetic tasks with a known ground truth (copying a token at a controlled distance, associative recall with a controlled number of distractors) isolate a mechanism cheaply. They complement, not replace, real tasks. The toy must preserve the phenomenon: a two-layer MLP cannot reproduce an instability that arises from residual accumulation over 80 layers.

**Mechanism-specific scaling and dose–response.** A mechanism predicts how the effect should change along some axis. A method that reduces attention cost from $O(S^2)$ to $O(S)$ should help more as sequence length $S$ grows; if its speedup is the same at 512 and 64k tokens, the bottleneck lies elsewhere. A communication optimization should matter more with more devices, variance reduction more with small noisy batches, a better positional method more beyond the training length. A regularizer should help more with less data. Sweeping the strength of an intervention (a dose–response curve) is stronger than one on/off comparison: if a regularizer raises representation rank monotonically while accuracy peaks and then falls, rank alone cannot explain accuracy. Sweeps must control compute, since a stronger setting may also cost more. The laboratory's conditioning test shows the logic. For the quadratic $\frac12(x^2+\kappa y^2)$, gradient descent needs about $6.5\kappa$ steps to reach a fixed loss (63, 653, and 6,558 steps at $\kappa=10$, 100, and 1000), while a diagonal preconditioner needs one at every $\kappa$. An optimizer claimed to improve conditioning should show an advantage that grows with $\kappa$; one whose advantage is flat in $\kappa$ helps for another reason.

**Pre-specified observables.** Measuring 50 internal statistics after seeing a benchmark gain and picking the one that correlates is post hoc storytelling. A mechanism should name in advance the intermediate quantity it changes. Representation metrics (effective rank, CKA, probe accuracy, attention entropy) are diagnostics, not quality. Attention weights are not explanations; a decodable feature may be unused; and interventions such as activation patching and ablations should keep activations near the data distribution (Chapter 59).

**When an experiment contradicts the hypothesis.** Do not explain it away. Check that the measurement was valid, that the intervention actually manipulated the intended factor, whether the hypothesis needs refinement, and whether a hidden variable interacts. An adequately powered null result eliminates a hypothesis and saves compute; an underpowered null does not. The useful statement is a bound, "we can rule out effects larger than 0.5 points", and a confidence interval works as a falsification tool: if a hypothesis predicts at least three points and the observed effect is $0.2\pm0.4$, it is strongly contradicted. Strong hypotheses predict magnitudes, not only signs, which makes experiments more discriminating.

### Measuring an interaction in a four-run experiment

Suppose you want to test whether a new training schedule helps a classifier more when data augmentation is enabled. Augmentation creates modified training examples, such as cropped or flipped images. Test each schedule with augmentation off and on. These two choices are the experiment's two factors. Running every combination gives a full factorial design. [NIST/SEMATECH Engineering Statistics Handbook](https://www.itl.nist.gov/div898/handbook/prc/section4/prc437.htm)

| Augmentation | Old schedule accuracy | New schedule accuracy | Schedule gain |
| --- | ---: | ---: | ---: |
| Off | 70% | 72% | $72-70=2$ percentage points |
| On | 73% | 80% | $80-73=7$ percentage points |

The interaction on the accuracy scale is the change in the schedule's gain when augmentation is enabled. Here it is $7-2=5$ percentage points. You can also predict the bottom-right cell under an additive model. Starting at 70%, add 2 points for changing the schedule alone and 3 points for enabling augmentation alone. This predicts 75%. The observed 80% is 5 points higher. An equal-weight average of the two schedule gains would be 4.5 points and would answer a different question about a mixture of the two augmentation settings.

Suppose the table comes from the first of four independent repeats. Each repeat contains all four runs and uses a common training split within the repeat. A repeat is a block. Compute the interaction within each block so the uncertainty reflects variation in the measured *difference of differences*. If the four block contrasts are $5,1,3,7$ points, their mean is $4$. To estimate the standard error across independent blocks, subtract the mean from each contrast, square those deviations, and add. The result is $1^2+(-3)^2+(-1)^2+3^2=20$. Divide by $4-1=3$ for the sample variance, then divide by 4 and take a square root for the standard error, $\sqrt{20/(3\cdot4)}\approx1.29$ points.

With four independent, normally distributed block contrasts of common variance, a two-sided 95% Student interval uses the multiplier 3.182 with three degrees of freedom. This gives $4\pm3.182(1.29)$, or roughly $[-0.11,8.11]$ points. Four repeats leave considerable uncertainty about even the direction of the interaction. If all repeats also use a single fixed test set, this interval addresses repeat-to-repeat variation conditional on that test set. To generalize across future test users, the comparison needs a sampling plan and an uncertainty calculation that account for those users as well.

```python
from math import isclose, sqrt
from statistics import mean, variance

# Each block has old/off, new/off, old/on, new/on accuracy in percentage points.
blocks = [(70, 72, 73, 80), (68, 71, 72, 76),
          (69, 71, 72, 77), (72, 73, 74, 82)]
contrasts = [(new_on - old_on) - (new_off - old_off)
             for old_off, new_off, old_on, new_on in blocks]
assert contrasts == [5, 1, 3, 7]
estimate = mean(contrasts)
standard_error = sqrt(variance(contrasts) / len(contrasts))
lower = estimate - 3.182 * standard_error
upper = estimate + 3.182 * standard_error
assert estimate == 4 and isclose(standard_error, sqrt(20 / 12))
assert round(lower, 2) == -0.11 and round(upper, 2) == 8.11
```

## Scaling studies

**Power laws on log–log axes.** A power law $y=ax^b$ becomes $\log y=\log a+b\log x$, a straight line with slope $b$. Language-model losses are often modelled as $L(N)=AN^{-\alpha}+L_\infty$, with an irreducible floor $L_\infty$ (Chapter 12). Four rules make a scaling study trustworthy. Span enough orders of magnitude with a coherent family: if depth-to-width ratios, tokenizers, or data-to-parameter ratios change along the curve, several systems are being fitted at once. Inspect residuals, since systematic curvature means the functional form is wrong and a high $R^2$ over a narrow range is no evidence of the form. Report uncertainty in exponents and predictions, which grows with extrapolation distance. And test extrapolation by holding out the largest scale: fit on the smaller ones and predict it.

The laboratory shows why. Data generated from $L(N)=30N^{-0.3}+1.7$ with 0.5% noise, fitted by a pure power law over $10^6$ to $3.2\times10^7$ parameters, give a slope of $-0.044$ and predict a loss of 1.590 at $10^9$, against a true value of 1.760: the power law without a floor descends forever. The residuals of the fit are curved (positive at the ends, negative in the middle), which signals the misspecification inside the fitted range. A model with a floor predicts 1.755, but with a bootstrap 90% interval of $[1.62,1.85]$, because three parameters fitted to six points over 1.5 decades are poorly determined. Fitting an eight-parameter law to five model sizes would be meaningless.

**When a scaling curve bends or a gain shrinks with scale.** If the 30B and 70B models lie above the predicted curve, check whether tokens per parameter changed, whether the depth–width recipe changed, and whether schedules remained comparable; training the 30B model on more data tests whether it was undertrained. If a method gives +5 points at 100M parameters, +2 at 1B, and nothing at 10B, it may supply something the larger baseline learns by itself (an inductive bias, auxiliary supervision, regularization). That is a finding about $\Delta(N)$, and the method may still reduce the tokens needed to reach a given quality.

**Compute accounting.** State what is counted: training FLOPs, tokens, failed runs, and hyperparameter searches. Efficiency claims about a research program may need the total experimental compute, not only the final run. In industry, wall-clock time and cost on real hardware matter more than asymptotic FLOPs.

## The statistics of training runs

Chapter 4 covers tests, intervals, power, and multiple comparisons; this section adds what is specific to training runs.

**Seeds are samples.** One seed showing a large gain is a hypothesis generator. In the laboratory, seed 0 alone made dropout look 0.6 points better (95.6% against 95.0%), while ten paired seeds gave a mean difference of $-0.04$ points with $p=0.80$; the best seed of each configuration differed by the same misleading 0.6 points. When more seeds are unaffordable, maximize the information per run: pair seeds and data, bootstrap over evaluation examples, compare checkpoints, and estimate the seed variance on smaller proxy runs, stating that the seed uncertainty of the large run remains unresolved.

**Reduce measurement noise before scaling training.** If the effect is 0.2 points and the evaluation noise is $\pm1$ point, a hundred times more training compute does not resolve the question; a larger or paired evaluation set, deterministic decoding, or exact verifiers do. A smaller benchmark can serve as a proxy if past interventions show that its changes correlate with the target's, $\mathrm{corr}(\Delta\text{proxy},\Delta\text{target})$, and the correlation must be rechecked, because optimizing a proxy can break it (Goodhart's law).

**Exploration and confirmation.** Exploratory work generates hypotheses: inspect failures, try variants, plot many metrics. Its statistical claims are weak. Confirmatory work tests a hypothesis with fresh data, a pre-specified primary metric, and a fixed analysis. Presenting an exploratory finding as if predicted (HARKing, hypothesizing after results are known) misstates the evidence. Serendipity is legitimate, but an unexpected result needs a new confirming experiment. Adaptive planning is efficient during exploration, but stopping when the desired result appears biases a confirmatory claim (Problem 61.63). Public benchmarks used repeatedly for model selection are no longer test sets; human-in-the-loop overfitting to a leaderboard is real, and private, fresh evaluations guard against it.

**Robustness over peaks.** A method scoring 90 at best but between 70 and 90 across settings may be worse in practice than one scoring 87 to 89 everywhere. Sensitivity analysis varies one nuisance parameter at a time (learning rate, batch size, temperature, seed, sequence length). One-dimensional sweeps can still mislead when the optimal learning rate shifts with batch size, so inspect the critical interactions.

## The statistics of an evaluation score

A benchmark score is an estimate. Its uncertainty comes from two sources that seeds do not capture: the items are a sample from a population of possible items, and a stochastic decoder gives different answers to the same item. Miller (2024, "Adding error bars to evals", arXiv:2411.00640) sets out the analysis below for language-model evaluations; it is the statistics of Chapter 4 applied to the unit that is actually sampled.

**The basic standard error.** Let item $i$ receive score $s_i\in[0,1]$ and let the reported accuracy be $\bar s=\frac1n\sum_is_i$ over $n$ items drawn independently from an item population. Then $\mathrm{Var}(\bar s)=\sigma^2/n$ with $\sigma^2$ the variance of item scores, estimated by the sample variance; for binary scores this is $\bar s(1-\bar s)/n$. At 70% accuracy on 1,000 items the standard error is 1.45 points, so two models one point apart on that benchmark are not distinguished by their scores alone.

**Two variance components.** If the decoder samples, write $\mu_i$ for item $i$'s expected score and $v_i$ for its within-item variance. The law of total variance gives

```math
\mathrm{Var}(\bar s)=\frac1n\Big(\mathrm{Var}(\mu_i)+\frac{\mathbb E[v_i]}k\Big)
```

when each item's score is the mean of $k$ sampled answers. Resampling answers shrinks only the second term; the first, the spread of item difficulties, is reduced only by more items. The practical rule is that once $k$ makes the within-item term small compared with the between-item term, further samples per item buy nothing.

**Clustered items.** Many benchmarks group several questions under one passage, image, repository or document. Items in a cluster share difficulty, so they are positively correlated. With clusters of size $m$ and intraclass correlation $\rho$ (the share of item-score variance that is common to a cluster), the variance of the mean is multiplied by the *design effect* $1+(m-1)\rho$, and the honest standard error is the cluster-robust one: average within each cluster and use the standard deviation of the cluster means divided by the square root of the number of clusters. Treating 1,500 questions on 300 passages as 1,500 independent items understates the uncertainty whenever $\rho>0$.

**Paired comparisons.** Two models evaluated on the same items give per-item differences $d_i=s^B_i-s^A_i$ with $\mathrm{Var}(d)=\sigma_A^2+\sigma_B^2-2\mathrm{Cov}(s^A,s^B)$. Shared item difficulty often makes the covariance positive. When it is positive, pairing reduces the variance relative to independent item samples of the same size. Pairing still defines the comparison on the same items when the covariance is small or negative. For binary scores, $\mathrm{Var}(d)=\pi_d-\delta^2$, where $\pi_d$ is the *discordance*, the share of items on which exactly one model is right, and $\delta$ the accuracy difference; the paired test is McNemar's (Chapter 4). The number of items needed to detect a difference $\delta$ at two-sided level 5% with 80% power is

```math
n\approx\frac{(z_{0.975}+z_{0.8})^2\thinspace\mathrm{Var}(d)}{\delta^2},
```

which for $\delta=2$ points and 15% discordance is about 2,900 items, against about 8,200 per model if the two evaluations were independent at 70% accuracy. Discordance, not accuracy, sets the size of a comparison: two models that disagree on many items need a large benchmark even when their accuracies are close. Report the mean, its standard error, the number of items and clusters, and the paired difference with its interval; a confidence interval for each model separately is the wrong object for deciding which is better.

```python
# Laboratory: standard errors of an evaluation score, with item heterogeneity, clustering and pairing.
import numpy as np
from scipy import stats
ev_rng = np.random.default_rng(6201)
n_ctx, m = 300, 5                                    # 300 passages, 5 questions each: 1,500 items
def draw_eval():
    ctx = ev_rng.normal(0, 1.0, n_ctx).repeat(m)     # shared passage difficulty
    item = ev_rng.normal(0, 0.8, n_ctx * m)          # item difficulty
    return ctx + item
def scores(diff, skill, k=1):
    p = 1 / (1 + np.exp(-(skill - diff)))
    return ev_rng.binomial(k, p) / k                 # mean of k sampled answers per item
reps = []
for r in range(2000):
    d = draw_eval()
    a, b = scores(d, 1.0), scores(d, 1.15)
    reps.append((a.mean(), b.mean(), (b - a).mean(), a, b))
acc_a = np.array([x[0] for x in reps]); diff = np.array([x[2] for x in reps])
a, b = reps[0][3], reps[0][4]
naive = np.sqrt(a.mean() * (1 - a.mean()) / a.size)
cl_means = a.reshape(n_ctx, m).mean(1); cluster = cl_means.std(ddof=1) / np.sqrt(n_ctx)
icc_num = np.var(cl_means, ddof=1) - np.mean(a.reshape(n_ctx, m).var(1, ddof=1)) / m
icc = icc_num / a.var(ddof=1)
print(f"accuracy SE: naive binomial {naive:.4f}, cluster-robust {cluster:.4f}, true sampling sd {acc_a.std():.4f}; "
      f"estimated intraclass correlation {icc:.3f}, design effect 1 + (m-1) rho = {1 + (m - 1) * icc:.2f}")
unpaired = np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
paired = (b - a).reshape(n_ctx, m).mean(1).std(ddof=1) / np.sqrt(n_ctx)
print(f"difference B - A: mean {diff.mean():.4f}; SE unpaired formula {unpaired:.4f}, paired cluster SE {paired:.4f}, true sd {diff.std():.4f}")
# Resampling k answers per item reduces only the within-item part of the variance.
for k in (1, 4, 16):
    sims = [scores(draw_eval(), 1.0, k).mean() for _ in range(1500)]
    print(f"k = {k:2d} answers per item: sd of the accuracy estimate {np.std(sims):.4f}")
# Sample size for a paired comparison: n = (z_{.975} + z_{.8})^2 Var(d) / delta^2.
z = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
for disc, delta in [(0.15, 0.02), (0.30, 0.02)]:
    print(f"discordance {disc:.2f}, effect {delta}: paired n = {z ** 2 * (disc - delta ** 2) / delta ** 2:,.0f}; "
          f"unpaired n per model at 70% accuracy = {z ** 2 * 2 * 0.21 / delta ** 2:,.0f}")
```

In the simulation, 1,500 items on 300 passages with shared passage difficulty, the naive binomial standard error was 0.0120, the cluster-robust one 0.0151, and the actual sampling standard deviation over 2,000 simulated benchmarks 0.0153: the naive figure understates the uncertainty by a fifth. The estimated intraclass correlation was 0.146, a design effect of 1.58. For a difference between two models of similar skill, the unpaired formula gave 0.0166, the paired cluster-robust standard error 0.0138, and the true standard deviation 0.0149. Averaging 1, 4 and 16 sampled answers per item reduced the standard deviation of the accuracy only from 0.0155 to 0.0117 and 0.0109, because the remaining variance is between items. The sample sizes were 2,935 items for a paired comparison at 15% discordance, 5,879 at 30%, and 8,241 per model for an unpaired comparison.

### Translate a headline lift back into paired counts

A benchmark has 2,000 independently sampled items. Model A misses four, and model B misses two. Error falls from 0.2% to 0.1%, a relative reduction of $`(0.2-0.1)/0.2=50\%`$. The absolute improvement is 0.1 percentage points. To assess the evidence, compare the models' decisions item by item.

If both of B's misses are also A's misses, there are two items both miss, 1,996 both get right, and two that only B gets right. Under equal chances of winning a discordant item, either model winning both has probability $2(1/2)^2=1/2$. This is the exact two-sided paired p-value. If the error sets are disjoint, B wins four discordant items and A wins two. The p-value is the probability of at most two or at least four wins for B among six fair coin flips. There are $1+6+15=22$ outcomes in either tail, giving $44/64=0.6875$. The marginal error rates alone cannot tell you which calculation applies.

Choose a minimum improvement worth acting on before inspecting the results. Report the paired absolute difference and its uncertainty. If items share source documents or users, account for that sampling structure before using the independent-item calculation.

```python
from math import comb, isclose

for wins_a, wins_b, expected in ((0, 2, 0.5), (2, 4, 0.6875)):
    discordant = wins_a + wins_b
    lower_tail = sum(comb(discordant, w) for w in range(wins_a + 1))
    assert isclose(2 * lower_tail / 2 ** discordant, expected)
    assert isclose((wins_b - wins_a) / 2000, 0.001)
```

## Tuning budgets and the expected best result

The laboratory below measures what the earlier section on tuning budgets asserted: a method given more configurations reports a higher best score. The theory makes the comparison fair rather than just warning about it.

**Order statistics.** If the validation scores of randomly drawn configurations of a method are independent with distribution function $F$, the best of $n$ has distribution function $F^n$, and its expectation $E_n=\int x\thinspace dF(x)^n$ increases with $n$. For Gaussian scores with standard deviation $\sigma$, $E_n-E_1$ grows like $\sigma\sqrt{2\ln n}$ to leading order, which overstates the gap at practical budgets (the exact expected maximum of 1,000 standard normals is 3.24 against $\sqrt{2\ln1000}=3.72$). A method with a lower mean and a larger spread of configurations can therefore lose at a budget of one configuration and win at a budget of twenty; "which method is better" has an answer only for a stated budget.

**Estimating the budget curve.** Dodge et al. (2019, "Show your work", arXiv:1909.03004) propose reporting $E_n$ as a curve over $n$, estimated from the $N$ configurations actually run. Sorting the observed scores $v_{(1)}\le\dots\le v_{(N)}$, the average of the maximum over all $\binom Nn$ subsets of size $n$,

```math
\hat E_n=\sum_{i=n}^N\frac{\binom{i-1}{n-1}}{\binom Nn}v_{(i)},
```

is an unbiased estimator of $E_n$ for $n\le N$, because each fixed subset of $n$ distinct runs has the same joint distribution as $n$ fresh runs when the original runs are independent and identically distributed. Taking the average over subsets preserves the expectation even when subsets overlap. Dodge et al. use the closely related expectation under the empirical distribution with replacement, $\sum_iv_{(i)}[(i/N)^n-((i-1)/N)^n]$, which is slightly biased downward for $n$ close to $N$. Neither extrapolates beyond the budget actually spent.

**Selection bias of the winner.** The configuration chosen by validation score is the one whose validation noise was most favourable, so its validation score overstates its test score; the expected gap is the winner's curse of Problem 61.21 and Chapter 74. A comparison should report test performance of the configuration selected by validation, at matched budgets, and the budget curve.

```python
# Laboratory: expected best validation score as a function of tuning budget.
import numpy as np
from math import comb
tb_rng = np.random.default_rng(6202)
def exp_max_unbiased(v, n):
    """Average of max over all n-subsets of the N observed scores: unbiased for E[max of n draws]."""
    v = np.sort(v); N = len(v)
    w = np.array([comb(i - 1, n - 1) for i in range(1, N + 1)], float) / comb(N, n)
    return float(np.sum(w * v))
def exp_max_plugin(v, n):
    """Dodge et al. (2019): expectation of the max of n draws with replacement from the empirical distribution."""
    v = np.sort(v); N = len(v); i = np.arange(1, N + 1)
    return float(np.sum(v * ((i / N) ** n - ((i - 1) / N) ** n)))
methods = {"A (stable)": lambda k: 80 + 1.0 * tb_rng.standard_normal(k), "B (sensitive)": lambda k: 78 + 3.5 * tb_rng.standard_normal(k)}
for name, draw in methods.items():
    obs = draw(50)
    truth = {n: draw((20_000, n)).max(1).mean() for n in (1, 5, 20, 50)}
    print(name + ": " + ", ".join(f"n={n}: true {truth[n]:.2f}, unbiased {exp_max_unbiased(obs, n):.2f}, plug-in {exp_max_plugin(obs, n):.2f}" for n in (1, 5, 20, 50)))
sig = 3.5
for n in (5, 20, 50, 1000):
    print(f"Gaussian growth: E[max of {n}] - mean = {tb_rng.standard_normal((20_000, n)).max(1).mean() * sig:.2f} vs sigma sqrt(2 ln n) = {sig * np.sqrt(2 * np.log(n)):.2f}")
# The selected configuration's validation score overstates its test score when validation is noisy.
true_q = 78 + 3.5 * tb_rng.standard_normal((5000, 20)); val = true_q + 1.5 * tb_rng.standard_normal((5000, 20)); test = true_q + 1.5 * tb_rng.standard_normal((5000, 20))
best = val.argmax(1); r = np.arange(5000)
print(f"best of 20 by validation: validation {val[r, best].mean():.2f}, test {test[r, best].mean():.2f}, gap {np.mean(val[r, best] - test[r, best]):.2f}")
```

Method A (mean 80, spread 1) had expected best scores of 80.00, 81.17, 81.87 and 82.25 at budgets 1, 5, 20 and 50; method B (mean 78, spread 3.5) had 77.98, 82.05, 84.53 and 85.87. A wins with one configuration and loses with five or more. From 50 observed runs, the unbiased estimator gave 81.19 and 81.79 for A at budgets 5 and 20, and 81.70 and 83.95 for B, while the with-replacement estimator was lower at large budgets (83.63 against the true 84.53 for B at 20). At budget 50 the unbiased estimate is the single observed maximum and is noisy (86.21 against 85.87). The leading-order Gaussian formula overstated the expected gain at every budget tested (6.28 against 4.03 at five configurations, with $\sigma=3.5$). Choosing the best of 20 noisy configurations by validation gave a validation score 1.12 points above its test score.

## How reliable is a significant finding?

A significant result is evidence, and its strength depends on how many tested ideas are true and how the test was run, not only on the p-value.

**The positive predictive value.** Suppose that before a study the odds that the tested hypothesis is true are $R$ (one true idea per ten false ones is $R=0.1$), the test has level $\alpha$ and power $1-\beta$ against the true effect. Among many such studies, true hypotheses yield significant results at rate $(1-\beta)R$ and false ones at rate $\alpha$, per unit of false hypotheses, so the probability that a significant result reflects a true hypothesis is

```math
\mathrm{PPV}=\frac{(1-\beta)R}{(1-\beta)R+\alpha}.
```

This is Bayes' rule with the prior odds $R$ and the likelihood ratio $(1-\beta)/\alpha$, and the argument that Ioannidis (2005, "Why most published research findings are false", *PLoS Medicine*) made for whole literatures. With $R=0.1$, $\alpha=0.05$ and power 0.8, $\mathrm{PPV}=0.62$; with power 0.5 it is 0.50.

**Forking paths.** If the analysis is chosen after seeing the data among $k$ roughly independent alternatives (metrics, subsets, checkpoints, seeds), the effective false-positive rate is about $1-(1-\alpha)^k$, which is 0.23 for $k=5$; the PPV for the same $R$ and power 0.5 falls to 0.18. Gelman and Loken ("The garden of forking paths", 2013) emphasize that this happens without conscious fishing, whenever the analysis could have gone differently with different data. Preregistering the primary metric and analysis restores the nominal $\alpha$.

**Exaggeration.** In an underpowered study, a true effect reaches significance only when the noise happened to push the estimate up, so significant estimates of true effects are biased upward. Gelman and Carlin (2014) call the ratio of the expected significant estimate to the true effect the *exaggeration ratio* (type M error); it is large when power is low. The practical rules for research interviews follow: an impressive effect from a small study should be expected to shrink on replication; the prior plausibility of an idea matters to how a positive result is read; and a result obtained after many unreported analyses is weaker than its p-value says.

```python
# Laboratory: how often is a significant finding true? Prior odds, power, forking paths and exaggeration.
import numpy as np
from scipy import stats
rf_rng = np.random.default_rng(6203)
def ppv(R, power, alpha): return power * R / (power * R + alpha)
for R, pw, k in [(0.1, 0.8, 1), (0.1, 0.5, 1), (0.1, 0.5, 5), (1.0, 0.8, 1)]:
    a_k = 1 - (1 - 0.05) ** k
    print(f"prior odds {R}, power {pw}, {k} forking analyses (alpha_eff {a_k:.3f}): PPV {ppv(R, pw, a_k):.3f}")
# Simulate studies: 1 in 11 hypotheses true (odds 0.1) with effect 0.25 sd and n = 64 per arm; a result counts
# as a finding if the best of k outcomes is significant in the predicted direction at one-sided level 0.025.
n_st, n, eff = 100_000, 64, 0.25
true = rf_rng.random(n_st) < 1 / 11
se = np.sqrt(2 / n); crit = stats.norm.ppf(0.975)
for k in (1, 5):
    z = (np.where(true, eff, 0.0)[:, None] + se * rf_rng.standard_normal((n_st, k))) / se
    best = z.max(1); sig = best > crit
    a_eff, pw = sig[~true].mean(), sig[true].mean()
    est = best * se
    print(f"k = {k}: false-positive rate {a_eff:.3f}, power {pw:.3f}, empirical PPV {true[sig].mean():.3f} "
          f"(formula {ppv(0.1, pw, a_eff):.3f}); mean significant estimate among true effects {est[sig & true].mean():.3f} "
          f"(truth {eff}, exaggeration x{est[sig & true].mean() / eff:.2f})")
```

The formula gives PPVs of 0.615, 0.500, 0.181 and 0.941 for the four settings printed. In the simulation of 100,000 studies with prior odds 0.1, an effect of 0.25 standard deviations and 64 units per arm (power 0.294 for a one-sided test at 2.5%), 53.4% of significant findings were true, against 0.538 from the formula with the measured rates; with the best of five analyses the false-positive rate rose to 0.120 and the PPV fell to 0.402 (formula 0.406). Significant estimates of the true effect averaged 0.457 and 0.491 standard deviations, exaggerating the true 0.25 by factors of 1.83 and 1.96.

## Sanity checks and reproducibility

**Suspicious gains are bugs until shown otherwise.** A surprising 20% improvement should first raise the question of leakage, a metric inverted or computed on the wrong split, train–test contamination, or reused seeds. Several cheap tests catch most such bugs. A model should drive the loss near zero on one small batch; if it cannot, the implementation is broken (Chapter 60). With random labels, a high-capacity model should fit the training set and score chance on the test set; above-chance test accuracy signals leakage. Shuffling inputs to destroy their relation to the labels while keeping marginals should collapse performance. Removing a feature claimed to be crucial should hurt; if it does not, the feature is unused or redundant. The laboratory's leakage example selects the 20 features most correlated with random labels using all 100 examples and then cross-validates: the cross-validated accuracy is 0.870 on pure noise. With the selection inside each fold, it is 0.500, chance, as it must be. The label-permutation test would have exposed the leak.

**Reproduction.** When a published result fails to reproduce, the cause may be a missing implementation detail, seed variance, numerical or hardware differences, data mismatch, or an overfit original. Compare conditions systematically: data version, preprocessing, tokenizer, optimizer and schedule, batch semantics, precision, gradient clipping, initialization, and evaluation code. An independent reimplementation guards against hidden bugs and unintended advantages.

**Artifacts and records.** Every run should be reconstructible from the code commit, configuration, dataset version and provenance, seed, environment, hardware, and checkpoint. A research notebook records, for each experiment, the hypothesis, the configuration difference, the expected result, the actual result, the interpretation, and the next decision, written before hindsight can revise them. Decision logs record why branches were abandoned, which prevents a team from rerunning invalidated ideas.

## Prioritizing under limited compute

**The experiment funnel.** Run cheap sanity checks, then mechanism tests on small models or synthetic tasks, then medium-scale ablations, and only then the full-scale run, with the probability of reaching each stage depending on the evidence from the previous one. Set decision thresholds before the expensive experiment ("if the medium-scale gain is below one point, stop"), which protects against sunk-cost bias. With 1,000 GPU-hours or "three experiments", choose experiments that separate the major hypotheses, such as a parameter- or FLOP-matched control, a mechanism-specific synthetic test, and a replication at a second scale, not three hyperparameter sweeps.

**A rough priority score.** Expected value per cost is roughly

```math
\frac{P(\text{works})\times\text{impact}\times\text{information value}}{\text{cost}}.
```

It is not a formula to compute, but it explains why a cheap diagnostic with no direct benchmark gain can be the best next step, and why a portfolio should include some high-risk ideas with large upside.

**Biases to counter.** Confirmation bias: write the strongest alternative hypothesis first and design an experiment that would detect it. Sunk-cost bias: implementation effort already spent does not count toward future value. Availability bias: the trendy method is not necessarily the one the problem calls for, so derive the method from the constraints. Benchmark bias: familiarity with a benchmark's quirks invites optimizing for them, which held-out task families counter. Faster experiments compound, since shortening turnaround from two days to four hours multiplies the hypotheses tested, but speed without hypotheses turns a cluster into a random-search machine.

## Paper critique

**Classify the claim.** An *empirical* claim (A beats B on X) needs a fair comparison, statistics, and reproducibility, but no mechanism. A *mechanistic* claim (A wins because it preserves high-frequency information) needs intermediate measurements, interventions, negative controls, and mechanism-specific ablations; a benchmark win is not enough. A *theoretical* claim needs a correct proof, and the question of whether the real setting satisfies its assumptions; a theorem can be correct and irrelevant. A *systems* claim (two times faster) needs the hardware, batch size, precision, sequence length, kernel maturity, topology, and whether the measurement is end to end or of an isolated kernel.

**A critique in five minutes.** State the main claim precisely. Identify the strongest evidence for it. Identify the most important missing control. Name the most plausible alternative explanation. Propose one decisive experiment, and say how each of its outcomes would be interpreted. Finish by checking scale, data, and compute fairness. A fuller checklist asks, in addition, whether the baseline is strong, whether budgets are matched, whether the effect is statistically meaningful, whether the evaluation is broad enough, and whether failure cases are reported.

**A worked critique.** Claim: "Our sparse attention architecture improves long-context reasoning", supported by five points on a 128k-token benchmark. The gain could come from more long-context training rather than sparsity, so an equal-data baseline is needed. It could come from lower memory allowing a larger batch, so a token- and compute-matched comparison is needed. The mechanistic test holds context length at 128k and varies the distance between the needed information and the question; a gain that grows with distance supports the long-range claim, a constant gain suggests generic capacity or optimization, and a gain only at short distances contradicts it. Planning the interpretation of each outcome before seeing the data is what makes the experiment decisive.

**Is it new?** A new layer name is not a contribution if the operation is equivalent to an existing one. Check mathematical equivalence, reparameterizations, and special cases. For an update $u_t=m_t/(\sqrt{v_t}+\epsilon)+\lambda g_t$, ask what happens at $\lambda=0$ (Adam) and at $\beta_1=0$ (RMSProp with an extra term). Limiting cases (hyperparameters to 0 or 1, infinite width, small learning rate, a single layer) clarify both novelty and correctness: a method that behaves nonsensically in a limit is suspect. Dimensional and scale analysis catches terms added without a coefficient that matches their scale. Symmetry checks ask whether the method respects or deliberately breaks an invariance of the problem, such as permutation invariance for sets. Conservation checks verify that probabilities sum to one and attention rows normalize. Identifiability asks whether the data can distinguish the mechanisms at all: if two parameters appear only as a product $ab$, the data identify $ab$ and not $a$ or $b$, and a claim about one of them is unsupported.

**Communicating claims.** A useful ladder of claims runs: it works; it works reliably; it works under controlled resources; we know when it works; we have evidence why it works; we can predict its behaviour in new regimes. Write claim, evidence, uncertainty, and limitations, and avoid "clearly" and "proves" unless justified. To disagree scientifically, convert the disagreement into an experiment: "your hypothesis predicts X under condition Y and mine predicts Z; let us run Y." When asked which of two methods is better (Transformer or RNN, Adam or SGD, PPO or DPO, CNN or ViT, MoE or dense), name the axes and give a conditional recommendation: "if decoding very long contexts with bounded memory is the constraint, a recurrent or state-space model; if arbitrary content-addressable retrieval and parallel training dominate, attention." Saying "I am not sure whether the effect should grow with scale, because two mechanisms compete; I would plot X against scale to find out" is stronger than bluffing.

**Back-of-the-envelope reasoning before experiments.** Estimates of parameters, FLOPs, memory, and communication can rule out explanations without running code. In a Transformer layer, the projections and MLP cost $O(SD^2)$ per sequence and the attention scores $O(S^2D)$, so the quadratic term dominates only when $S$ exceeds a few times $D$. At $D=8192$ and $S=2048$, the MLP and projections dominate the FLOPs despite the quadratic attention memory. If doubling the sequence length raises memory by only 1.2 times, the $S^2$ attention matrix is not the dominant term. If going from 32 to 64 GPUs adds 30% step time while a communication model ($T\approx\alpha\log P+\beta M$ for latency $\alpha$, inverse bandwidth $\beta$, message size $M$, and $P$ devices) predicts 3%, the cause lies elsewhere. Write the predicted signature of each hypothesis before profiling: a communication bottleneck makes throughput plateau with device count; an input bottleneck lowers GPU utilization while the CPU input queue saturates.

## Interview cases

The cases below are the original reference's drills, answered in the same pattern: what the observation does and does not show, the competing hypotheses, and the decisive experiment.

### Architecture, optimization, and scale

**Case 1. A new attention module raises accuracy from 82% to 84%.** It also adds 30% parameters and 20% FLOPs, so the hypotheses include a genuine inductive bias, extra parameters, extra compute, easier optimization, and different regularization. Run parameter- and FLOP-matched baselines, then compare training curves. Lower training and validation loss point to expressivity or optimization; worse training loss with better validation points to regularization or inductive bias. Finally, build a task in which the dependency the module is meant to capture is manipulated directly.

**Case 2. Training loss improves but validation does not.** The method has shown optimization or capacity gains, not generalization. Candidate explanations are memorization by extra capacity, a train–validation distribution difference, an objective that does not measure the desired capability, and a saturated or noisy validation set. A train–validation gap growing with model size implicates regularization or data coverage; a downstream metric that improves while validation loss stays flat implicates the metric.

**Case 3. Validation improves while training loss worsens.** The method does not fit the objective better, so "better optimizer" is excluded. Regularization, augmentation, or an inductive bias are plausible, and they predict larger gains with less data or noisier labels. A gain of four points at 10% of the data and none at full data supports regularization.

**Case 4. Removing a supposedly essential component improves accuracy.** The ablation changed compute, optimization difficulty, parameter count, regularization, and gradient interference together. If the component added 20% depth, removing it may ease optimization enough to outweigh its benefit. Replace it with an identity, a parameter-matched MLP, and a compute-matched residual block, and compare training and validation losses for each.

**Case 5. Optimizer X beats AdamW (loss 2.5 against 2.6 at 10k steps).** "Better" needs an axis: steps, tokens, or seconds to a target loss, since an expensive preconditioner can win per step and lose per second. Give both optimizers equal tuning budgets. To test a conditioning claim, sweep the condition number $\kappa$ of a quadratic and check that X's advantage grows with $\kappa$, as in the laboratory.

**Case 6. X wins only at batch size two million.** AdamW's learning rate and momentum may not have been retuned for the large batch. Sweep AdamW at each batch size and plot both against batch size; an advantage that persists against a tuned AdamW suggests genuinely better large-batch dynamics, which update-to-weight ratios and the gradient noise scale can corroborate.

**Case 7. Scaling from 7B (70%) to 70B (71%) barely helps.** Decide whether scaling failed in the model or in the benchmark. If held-out language-modelling loss improves as expected, the benchmark may be saturated (a human ceiling of 72% makes 71% nearly maximal) or insensitive. If the loss itself barely improves, the 70B model may be undertrained, data-limited, or poorly optimized; training longer or on more data at fixed size tests it.

**Case 8. A scaling law bends above 10B.** See the section on scaling studies: check tokens per parameter, architecture recipe, schedules, and parallelism changes, and retrain one large model on more data to test undertraining.

**Case 9. A method helps small models and not large ones.** Characterize $\Delta(N)$ instead of concluding failure, and plot performance against tokens: the method may reduce sample complexity without changing the asymptote.

### Long context and systems

**Case 10. A positional encoding beats RoPE at 128k.** Check that both trained with the same maximum context, long-sequence data, and compute. Then hold the sequence length fixed and vary the distance from the query to the needed key (1k, 8k, 32k, 64k, 120k), plotting accuracy $A(d)$. A method that preserves accuracy as $d$ grows, and matches RoPE when the information is nearby in a long padded sequence, supports the distance mechanism.

**Case 11. Needle-in-a-haystack retrieval is 99%, but multi-hop long-context reasoning is 55%.** Simple retrieval is not the bottleneck. Give the model only the relevant facts (oracle retrieval): if accuracy jumps to 90%, selecting and filtering information in long contexts is still the bottleneck; if it stays at 55%, the bottleneck is reasoning over the facts.

**Case 12. Switching to FlashAttention improves model quality.** FlashAttention computes exact attention up to floating-point ordering (Chapter 39), so a large quality change is suspicious. It probably came from more tokens per wall-clock hour, a larger batch, or a longer context that now fits. Train the same model with the same data, steps, batch, and context, changing only the kernel; nearly identical losses confirm that the gain was a systems effect, which is valuable but is not a modelling mechanism.

**Case 13. Scaling efficiency falls from 85% at 32 GPUs to 35% at 256.** Decompose the step time into compute, communication, input, and idle time with profiler and collective traces before touching the model. Constant compute with rising communication indicates a network, bucketing, or overlap problem; shrinking per-GPU batches making kernels inefficient indicates the strong-scaling limit; idle GPUs before each step indicate the input pipeline.

**Case 14. GPU utilization is 40% with memory nearly full.** Memory capacity is not compute use. In training, check SM utilization, HBM bandwidth, occupancy, overlap, and microbatch size. In inference, separate prefill from decode: decode is memory-bandwidth-bound and the KV cache fills memory, so larger batches raise utilization until the cache limit. If fragmentation or cached unused tensors fill memory, fix the allocator first.

### Representation learning and multimodal models

**Case 15. A contrastive model's embeddings collapse.** With InfoNCE, negatives oppose collapse, so suspect the implementation first: missing negatives, a wrong all-gather, misaligned positive indices, an extreme temperature, or misplaced stop-gradients. For BYOL- or SimSiam-style methods, collapse is theoretically plausible if the asymmetry or normalization is wrong. Measure per-dimension standard deviation, covariance spectrum, effective rank, and the distribution of pairwise cosines (Chapter 25).

**Case 16. Contrastive loss improves but the linear probe worsens.** Instance discrimination may improve while class structure degrades, typically because augmentations destroy class-relevant information. An invariance helps only if the transformation preserves the downstream label; vary augmentation strength and check nearest-neighbour retrieval, alignment and uniformity, and class-conditional structure.

**Case 17. ViT loses to a CNN on small data and wins on large data.** The CNN's priors (locality, translation equivariance) give sample efficiency; the ViT's weaker priors pay off with scale. The hypothesis predicts a crossover in learning curves against dataset size at matched parameters and compute, which is a measurable prediction rather than "Transformers need more data".

**Case 18. MoE experts look specialized by domain.** Routing may follow lexical statistics. Causal tests: force French tokens to another expert and measure the loss; ablate an expert and check whether the loss rises specifically on its domain; route paraphrases that remove lexical cues (Chapter 20).

**Case 19. MoE beats dense at equal FLOPs.** It has more total parameters, which is the point of MoE, but compare also at equal total parameters and equal serving cost, and analyse routing entropy, load balance, and specialization to see where the gain comes from.

**Case 20. A multimodal model ignores the image.** Training loss looks normal because language priors answer many questions. Evaluate with the image removed, shuffled, or replaced; if accuracy barely changes, the model is not using it. Rebalance data toward questions that require the image, and check the connector's gradient flow and the image features' scale (Chapter 26).

**Case 21. CLIP zero-shot classification improves but retrieval worsens.** The two use related but different geometry: classification compares an image with a few class prompts, while retrieval ranks among many fine-grained candidates. Temperature, prompt ensembling, and the distribution of hard negatives affect them differently; evaluate both and inspect the similarity distributions.

**Case 22. A diffusion model has lower training loss and worse samples.** The noise-prediction loss weights noise levels in a particular way, and improving it at levels that matter little for perception can coexist with worse samples. Compare per-noise-level losses, the sampler and its step count, guidance strength, and EMA weights (Chapter 24).

**Case 23. A GAN has better FID but visibly less diversity.** FID compares Gaussian summaries of Inception features and can improve while modes are dropped. Report precision and recall for generative models, which separate fidelity from coverage, and inspect nearest-neighbour samples (Chapter 23).

### Reinforcement learning and alignment

**Case 24. PPO reward rises while human preference falls.** Suspect reward hacking. Decompose the reward, check the KL to the reference, response length, and high-reward samples, compare with an independent judge or humans, and collect counterexamples where the proxy ranks wrongly (Chapter 35).

**Case 25. The PPO KL explodes in one update.** Check for an off-by-one in log-probability alignment, mismatched old log-probabilities (dropout on during rollout scoring, a different precision), advantage normalization over a tiny batch, too many epochs, or too large a learning rate. Inspect clip fraction and approximate KL per minibatch (Chapter 60).

**Case 26. DPO loss improves but generations degrade.** DPO needs only the margin between chosen and rejected log-probabilities, which can grow while both fall and probability mass moves to responses outside the pair (Chapter 36). Track the absolute log-probabilities, the KL to the reference, and length, and add an SFT term or a regularizer on the chosen likelihood.

**Case 27. DPO works offline but fails after deployment.** The preference data came from a different distribution than the deployed policy's outputs. Collect on-policy preferences iteratively or use an online method.

**Case 28. GRPO gives no learning signal.** With binary rewards, a group in which all responses succeed or all fail has zero advantages. Increase group size, filter prompts to the difficulty range where the success rate is between 0 and 1, or add partial credit.

**Case 29. GRPO makes reasoning length explode.** Longer reasoning may genuinely help, or the loss normalization may reward length (per-sequence normalization weights tokens of short and long responses differently), or the reward may correlate with length. Check accuracy at matched token budgets and the normalization.

**Case 30. A reasoning model improves on hard math and worsens on easy questions.** Overthinking: long chains introduce errors on problems solvable directly. Measure accuracy against chain length by difficulty, and consider a length penalty or adaptive stopping (Drill 8 below).

**Case 31. A process reward model improves search but hurts RL.** Used for reranking at test time, an imperfect PRM selects among a fixed set; optimized against in RL, its errors are exploited. Check for steps that the PRM scores highly but that are wrong, and measure exploitation as optimization pressure grows.

**Case 32. Rejection-sampling fine-tuning stops improving.** Keeping only successful samples concentrates the policy on problems it already solves; the hardest problems contribute nothing, and diversity shrinks. Track the success rate per difficulty bucket and the diversity of solutions, and add problems at the frontier of competence.

**Case 33. A larger model has better pass@64 but the same pass@1.** The larger model has more correct solutions in its support but does not rank them higher, a mass-concentration problem rather than a capability gap. RL or reranking may convert the pass@64 gain into pass@1.

### Retrieval and fine-tuning

**Case 34. Retrieval improves factuality but hurts latency badly.** This is a Pareto problem: measure quality against latency for retrieval depth, reranker size, and caching, and choose a point on the frontier for the latency target (Chapter 34).

**Case 35. A RAG model ignores retrieved documents.** Insert counterfactual documents that contradict the model's prior and check whether answers follow them, compare with the gold document, and test placement in the context. Training on examples whose answers require the documents fixes reliance.

**Case 36. Fine-tuning improves the task but causes forgetting.** Measure general capabilities before and after, then try lower learning rates, replay of general data, parameter-efficient adapters, and regularization toward the base model (Chapter 58).

**Case 37. LoRA matches full fine-tuning on a small task.** It does not follow that low rank always suffices. The task may need a small update; harder or more distant tasks may need higher rank. Sweep the rank and the task difficulty.

### Replication and evaluation

**Case 38. A paper's +3% does not reproduce (you see 0%).** Compare conditions systematically (data version, preprocessing, tokenizer, schedule, batch semantics, precision, evaluation), check seed variance in both, and contact the authors for the configuration. Neither fraud nor a bug in your code is the default explanation.

**Case 39. A result reverses on a second dataset.** Look for what differs: domain, label noise, size, or an artifact on the first dataset that the method exploited. Claims should match the scope of the evidence.

**Case 40. The gain vanishes with a stronger baseline.** The method may supply what better tuning or augmentation supplies. Report the strong-baseline result; the method may still help in a regime the baseline does not cover.

**Case 41. A method helps one benchmark only.** Suspect an artifact of that benchmark; test on held-out task families and inspect which examples changed.

**Case 42. Higher average, worse worst case.** Report distributions and subgroups. The worst case may be a coherent, safety-critical slice.

**Case 43. Human judges disagree heavily.** Do not majority-vote and move on. Measure agreement, separate ambiguous items from annotator noise, model annotator effects, and revisit the guidelines; disagreement may itself be the signal (Drill 4 below).

**Case 44. An LLM judge prefers the new model and humans do not.** Check judge biases (position, verbosity, self-preference, style), randomize order, calibrate the judge on human-labelled pairs, and report agreement with humans (Chapter 37).

**Case 45. One seed out of six shows a huge improvement.** Treat it as an outlier to investigate (initialization, data order) and run more paired seeds before believing it.

**Case 46. Only three large-model seeds are affordable.** Pair them, bootstrap over evaluation examples, use checkpoint trajectories, estimate seed variance on smaller models, and state that the seed uncertainty is not resolved.

**Case 47. The benchmark improvement is 0.3 points.** Compute its interval with a paired test over examples. If the evaluation noise is larger than the effect, improve measurement before drawing conclusions.

**Case 48. Model A is better on average but slower.** Place both on the quality–latency frontier and decide by the deployment constraint.

### Stability and interpretability

**Case 49. Training becomes unstable after 20k steps.** Find the first anomaly (a loss spike, a gradient-norm jump, an attention-logit or activation growth), check whether it coincides with particular data, the learning-rate schedule, or loss-scale changes, and reproduce from the last good checkpoint with the same data order.

**Case 50. NaNs disappear when the learning rate is lowered.** That does not prove the learning rate was the root cause: a lower rate may only delay or hide an overflow or a bad example. Find the first non-finite tensor at the original rate.

**Case 51. A new normalization prevents NaNs.** It may bound activations, improve conditioning, or simply reduce the residual scale. Match the residual scale without the new normalization; if that also prevents NaNs, the normalization itself is not essential.

**Case 52. Attention maps look interpretable (one head attends to the subject).** Interpretable-looking attention is not evidence of function. Ablate or patch the head and measure the behaviour it supposedly supports (Chapter 59).

**Case 53. A linear probe decodes a feature perfectly.** Decodable is not used. Compare with control tasks and random-network baselines, and test causally by removing the direction.

**Case 54. A neuron correlates with refusals.** Steer it (raise and lower its activation) and measure refusal rates; also check whether the feature is distributed across many neurons in superposition.

**Case 55. A synthetic benchmark shows a huge gain and the real one does not.** The synthetic task may lack what limits the real task, or the method may exploit a regularity of the synthetic data. Check that the synthetic failure mode actually occurs on the real data.

**Case 56. The real benchmark improves while the synthetic mechanism task does not.** The proposed mechanism is probably not why the method works. Look for another explanation of the real gain.

### Data

**Case 57. A model becomes more robust after augmentation.** Test robustness on shifts that the augmentation did not simulate. Augmentation can produce robustness to its own transformations without general robustness.

**Case 58. Too much augmentation hurts.** Strong augmentations stop preserving the label, so the model is trained on noise. Sweep strength and check label preservation by human inspection or a strong classifier.

**Case 59. More data unexpectedly hurts.** The added data may be noisier, from another domain, duplicated, or contaminated; it may shift the mixture away from the evaluation domain; or the training schedule may not have been extended. Evaluate by data source and repeat with a matched schedule.

**Case 60. Synthetic data helps at first and hurts at high fractions.** Synthetic data covers the generator's distribution, which is narrower and biased; at high fractions it displaces real data and can cause collapse toward the generator's modes. Sweep the fraction, measure diversity, and keep a real-data floor.

**Shorter scenarios.** A new loss raising accuracy from 82.0% to 83.1%: ask about matched data, compute, tuning, and seeds, and the interval; then test better optimization, regularization, leakage, and a larger effective gradient scale with training curves, update norms, a matched learning-rate sweep, and a fresh dataset. Lower attention entropy in successful solutions: it may cause success, reflect easier retrieval, or be a consequence of confident representations; change attention temperature while keeping representations intact, and if reasoning does not improve, the correlation is not a mechanism. Longer chains of thought correlating with accuracy: harder questions induce longer traces, and reward models may favour length, so compare at matched token budgets and shorten successful traces to measure the causal effect of length. A bigger model being "more sample-efficient": plot learning curves against examples, tokens, and FLOPs, because sample efficiency is not compute efficiency. RL "discovering" a strategy: check whether the base model already produces it at large pass@$`k`$; amplification of a rare behaviour differs from learning a new one. Preference tuning making a model "safer": check benign refusals, since refusing everything also scores as safe, and plot harmfulness against helpfulness.

## Domain problems

**GNN permutation bug.** Predictions change when nodes are renumbered. Possible causes: node-ID embeddings, wrong edge offsets in batching, order-sensitive neighbour aggregation, order-dependent normalization, or sparse-indexing bugs. Test $f(PX,PAP^\top)\approx Pf(X,A)$ for a permutation matrix $P$ after every block (Chapter 49).

**Oversmoothing or oversquashing.** Nearly identical embeddings after 12 layers indicate oversmoothing (aggregation driving features to the graph's low-frequency modes), addressed by residuals and normalization. Distinct embeddings that still cannot predict long-range labels indicate oversquashing (many distant signals compressed through bottlenecks), addressed by rewiring, global attention, or positional features.

**Collider trap.** Coding skill and networking are independent but both raise hiring probability; among hires they are negatively correlated. Hiring is a collider, so the correlation is selection bias, not a causal effect (Problem 61.23).

**Exact inference scaling.** A 10,000-node chain is easier than an 80-node dense network, because exact inference is exponential in treewidth, not in the number of nodes (Chapter 48).

**Marginal MAP versus Viterbi.** Choosing $\arg\max p(z_t\mid x)$ independently at each time can produce a sequence that has low joint probability or uses impossible transitions; Viterbi maximizes the joint probability.

**Transformer or SSM for a million-sample sensor stream.** A state-space model gives bounded inference state and linear cost, suited to smooth long-term dynamics. If rare exact events in the past matter, add an event memory or sparse attention (Chapter 19).

**Selective SSM diverging in BF16.** Inspect the parameterization of the continuous decay, the exponentials in discretization, recurrent accumulation precision, step-size ranges, and fused kernels. Keep the state update in FP32 and compare with a slow FP32 reference.

**Neural ODE function evaluations growing tenfold.** The learned vector field may be becoming stiff. Inspect local error, the Jacobian spectrum, evaluations per example, the solver, and regularize the dynamics (Chapter 56).

**Adjoint and direct gradients disagree.** They differentiate different numerical objects: direct autodiff differentiates the discrete solver, while the continuous adjoint approximates the gradient of the continuous dynamics with its own integration error. They should converge as tolerances tighten, not agree bitwise.

**NeRF with floaters and wrong depth despite high training PSNR.** Photometric reconstruction can be satisfied by wrong density, especially with sparse views or pose errors. Check calibration, per-ray weight distributions, depth consistency, density regularization, and view coverage (Chapter 51).

**Gaussian splatting memory.** The number of primitives and their attributes (position, covariance, opacity, spherical-harmonic coefficients), plus gradients, optimizer state, and rasterization buffers, determine memory. Prune, lower the SH degree, quantize, or stream.

**BM25 beats dense retrieval on product codes.** Exact lexical identity carries the relevance; dense embeddings smooth rare strings. Use hybrid retrieval, exact-match features, or reranking (Chapter 34).

**A low-resource language degrades.** Measure tokenizer fertility, training-token share, script coverage, truncation rate, and label quality before changing the architecture.

**A recommender wins offline and loses online.** Logged labels are biased by the previous policy; the new ranker may exploit position and exposure, reduce diversity, or add latency. Use counterfactual evaluation and guardrail metrics (Chapter 54).

**Time-series leakage.** Standardizing with full-dataset statistics and a "current inventory" column reconstructed after the fact both leak the future. Fit preprocessing on the training window and build features as known at each forecast origin (Chapter 53).

**DP-SGD utility collapse.** Clipping, noise multiplier, sampling rate, steps, model size, and pretraining interact. Tune the clipping norm from gradient-norm statistics, use public pretraining, and account privacy formally (Chapter 57).

**A PDE surrogate fails outside its training range.** Neural approximation carries no extrapolation guarantee. Add physical constraints, nondimensionalize, widen coverage, detect out-of-range inputs, and fall back to the simulator.

**A molecular energy model is not rotation-invariant.** Test each component under random rotations and translations; check coordinate normalization, vector features passed through ordinary MLPs, orientation-dependent encodings, and pooling. Forces must rotate equivariantly.

**A molecule GNN excels on random splits and fails on new scaffolds.** Random splits leak related scaffolds; scaffold or temporal splits match the deployment question.

**Choosing the simplest adequate model.** With 20,000 labelled texts, a strict CPU latency budget, and a stable vocabulary, establish TF-IDF with logistic regression and a compact encoder before fine-tuning a large Transformer, and adopt the expensive model only if its measured gain justifies its cost.

## Research proposals

**From constraints to a method.** "Design a better X" tests whether a candidate can move from constraints to a coherent, testable proposal: state the objective, identify the bottleneck that prevents current methods from meeting it, name the structural assumption to exploit, write the algorithm, derive its training and inference complexity, list failure modes, and design the cheapest decisive experiment, including the result that would falsify the idea. A modest idea with clear predictions is stronger than a grand untestable one. Start by asking what "better" means. "More efficient attention" may mean training FLOPs, activation memory, decode latency, KV-cache size, or communication, which are different problems, and the proposal must say which capability has to be preserved; a linear-time method that loses arbitrary content-addressable retrieval may not solve the actual problem.

### Drill 1: a language model that uses a million-token context

Full causal attention costs $O(S^2D)$ FLOPs and, naively, $O(S^2)$ memory for the scores, impossible at $S=10^6$. What "use" means matters: arbitrary exact retrieval anywhere requires content-addressable memory, while mostly local interactions with occasional long-range lookups allow structure to be exploited. A three-tier design assumes the latter. Recent tokens receive exact attention over a window $W$, costing $O(SWD)$. Older tokens are compressed into block summaries $c_j=f_\phi(x_{jB:(j+1)B})$ for blocks of $B$ tokens. A lightweight retriever scores the summaries against the current query and selects $K\ll S/B$ blocks, which the decoder attends to at full resolution. Each query then attends to about $W+KB$ tokens; with $W=4096$, $B=1024$, and $K=8$ that is about 12k tokens instead of a million, and the total cost is about $O(SWD+S\thinspace C_{\mathrm{retrieve}}+SKBD)$, where $C_{\mathrm{retrieve}}$ is the cost of scoring block summaries.

The difficult part is learning the retriever. Top-$`K`$ selection is not differentiable. Options include soft retrieval during training ($\alpha_j=\mathrm{softmax}(q^\top k_j/\tau)$ over compressed summaries, materializing only the highest-scoring blocks), straight-through estimators, contrastive supervision for the retriever, or a policy gradient for the discrete choice. The design can fail by losing rare critical details in compression, by missing dependencies spread over many blocks, through low retriever recall, through loss of temporal order, and when the relevant block becomes identifiable only after some reasoning. Iterative retrieval (retrieve, reason, retrieve again) addresses the last. The decisive early experiments are not language benchmarks but synthetic retrieval tasks that vary distance, distractors, and the number of relevant blocks independently, comparing full attention (at lengths where it is feasible), local-only attention, and the hierarchy. The hypothesis predicts accuracy $A(d,K_{\mathrm{relevant}})$ that is stable in distance $d$ as long as few blocks are relevant. An oracle that supplies the correct block separates retrieval failures from integration failures.

### Drill 2: more sample-efficient RL for reasoning

GRPO samples $G$ responses per prompt to estimate the baseline $b(x)\approx\mathbb{E}[R\mid x]$ (Chapter 36); with $G=16$, generation dominates the cost. A learned critic, as in PPO, reintroduces a second large model. A lighter option attaches a value head $V_\psi(s_t)=w^\top\mathrm{stopgrad}(h_t)$ to the policy's hidden states, so only $w$ is trained and the critic adds negligible memory. A hybrid advantage keeps the prompt-relative baseline for prompt difficulty and lets the critic handle credit within a trajectory: train $V_\psi(s_t)\approx\mathbb{E}[R-b_G(x)\mid s_t]$, the residual return relative to the group mean, and use $A_{i,t}=R_i-b_G(x)-V_\psi(s_{i,t})$. The hope is to reduce $G$ from 16 to 4 at equal variance. It can fail because frozen features may not encode whether a partial solution is recoverable, because the policy's representations drift and make the critic nonstationary, and because critic errors may add more bias and variance than they remove. The decisive measurements are the advantage variance, the correlation $\mathrm{corr}(V_\psi(s_t),R)$, and accuracy gained per rollout token; the claim succeeds if the hybrid matches GRPO's quality with four times fewer generated tokens. To "why is this not just PPO?", the answer is that it becomes PPO with a full critic and token-level GAE; the research question is whether a lightweight residual critic on shared features recovers most of the variance reduction without a second large model or large groups.

### Drill 3: multimodal alignment without negatives

Pure positive alignment, $\Vert z_I-z_T\Vert^2$ between image and text embeddings, is minimized by collapse to a constant. A VICReg-style objective adds, for each modality, a variance hinge $\sum_j\max(0,\gamma-\mathrm{std}(z_{\cdot,j}))$ and a covariance penalty $\Vert\mathrm{offdiag}(C)\Vert_F^2$ (Chapter 25). Forcing the full embeddings to be equal, however, discards modality-specific information (texture and layout in images, abstract metadata in text). Split each embedding into a shared part, aligned across modalities, and a private part, kept informative by reconstruction or by its own anti-collapse terms. The failure modes are partial collapse of the shared space, leakage of shared information into the private parts, and weaker retrieval than contrastive methods at scale. Test retrieval and zero-shot accuracy against CLIP at matched compute and batch sizes, with the batch-size dependence as the key curve: the proposal's advantage should be largest at small batches, where contrastive methods lack negatives.

### Further drills in outline

**Drill 4: preference learning with noisy, disagreeing annotators.** Model each label as a draw from an annotator-specific Bradley–Terry model, or replace hard labels with soft targets estimated from repeated annotations, so that the DPO loss uses $\hat p=P(y_w\succ y_l)$ instead of 1. Mixed-group probability matters because a population can prefer A on average while a large minority prefers B. Test with synthetic label noise of known rate and check that the method's advantage grows with noise.

**Drill 5: reasoning RL ten times cheaper.** Generation dominates cost, so stop unpromising trajectories early (with a learned value estimate), reuse prefixes across group members, filter prompts to the informative difficulty band, and distil expensive exploration into the policy. The decisive metric is accuracy per generated token.

**Drill 6: continual learning without forgetting.** Combine replay with a gradient-aware memory that keeps the examples whose gradients conflict most with new tasks, and evaluate properly: the accuracy matrix over tasks, backward and forward transfer, a joint-training upper bound, and class-incremental as well as task-incremental settings (Chapter 58).

**Drill 7: communication-efficient distributed optimization.** Compress gradients (top-$`k`$ or low-rank, as in PowerSGD) with error feedback, or synchronize less often (local SGD), and test whether convergence per step degrades and whether wall-clock time improves at the bandwidths where communication actually dominates (Chapter 41).

**Drill 8: deciding how much to think.** Treat reasoning length as optimal stopping: maximize $\mathbb{E}[R-\lambda T]$ for tokens $T$ and a per-token cost $\lambda$, continuing while the estimated marginal value of another step exceeds $\lambda$. Train the marginal-value estimator from verified trajectories truncated at different lengths. The hypothesis predicts that adaptive stopping dominates fixed budgets on the accuracy–compute frontier, with easy problems becoming shorter and hard ones keeping long chains; if all lengths shrink uniformly, the adaptive-compute hypothesis has failed. The main risk is premature stopping on hard problems from a biased value estimate.

**Drill 9: calibration under distribution shift.** Temperature scaling fitted in distribution does not transfer. Options include ensembles, a temperature predicted from shift indicators, and conformal methods with weighting for covariate shift. Evaluate calibration on several held-out shifts, never one (Chapter 11).

**Drill 10: a research program with 1,000 GPUs for three months.** Allocate compute across an experiment funnel: a small fraction on mechanism tests and scaling-law fits at small sizes, a larger fraction on a medium-scale ablation set, and the rest on a few large runs whose go/no-go thresholds are set in advance, with a reserve for failures and reproduction.

**Drill 11: a loss for long-tailed classes.** Logit adjustment adds $\tau\log\pi_y$ (the log class prior) to the logits during training, which makes the loss consistent for the balanced error, and class-balanced reweighting by effective numbers is an alternative. Compare tail-class accuracy and calibration against a well-tuned re-sampling baseline.

**Drill 12: an architecture invariant to permutations and equivariant to rotations.** For point sets in $\mathbb{R}^3$, build messages from relative distances and directions, aggregate them with sums, and update vector features only through operations that commute with rotations (EGNN-style). Test invariance numerically under random rotations and permutations (Chapter 49).

**Drill 13: a memory-efficient optimizer for 100B models.** Adam's two moment estimates cost eight bytes per parameter in FP32. Factorize the second moment (Adafactor's row and column statistics), quantize the states to 8 bits, or project gradients to a low-rank subspace (GaLore). Check convergence at equal steps and the effect on stability.

**Drill 14: better negatives for contrastive learning.** False negatives (semantically equal items treated as negatives) hurt. Debias the InfoNCE estimate for the expected false-negative rate, down-weight negatives that are too similar, or mine hard negatives with a filter. Test with labels known to identify false negatives.

**Drill 15: a reward model resistant to exploitation.** Use ensembles and penalize disagreement, constrain the policy's KL, train with adversarially found failures, and monitor the gap between proxy and gold rewards as optimization pressure grows, which the overoptimization scaling of Gao et al. (2023) describes (Chapter 35).

**A checklist for any proposal.** What exact problem is being solved? What bottleneck blocks current methods? What structural assumption is exploited? What is the algorithm, in equations? What are its training and inference costs? Which existing method is closest, and why is this not the same? What is the likely failure mode? What is the cheapest decisive experiment, and which result would falsify the idea? What would justify scaling it? A proposal should also come with an ablation map (which component contributes what) and a minimal viable experiment that asks whether the mechanism exists at all, not whether a large benchmark can be beaten after months of tuning.

## Five levels of mastery

Every topic in this book should be answerable at five levels. *Define* the object precisely: not "GNNs aggregate neighbours" but the aggregation and update equations; not "NeRF learns 3D" but the radiance field and the rendering integral. *Derive* the central equation: GCN normalization, the HMM forward recursion, the Kalman update, NeRF's compositing weights, the ODE adjoint, the SSM convolution kernel. *Implement* a small correct version from primitives, starting with shapes and invariants, a slow reference implementation, and analytic tests, and only then vectorizing, compiling, sharding, or fusing; a fast implementation that changes the objective is a different algorithm, not an optimization. *Diagnose* failures by locating them in modelling assumptions, optimization, numerical precision, data, evaluation, or systems. *Compare* alternatives under named constraints: exact against variational inference by accuracy, structure, and compute; Transformers against SSMs by random access, parallel training, inference state, and kernels; NeRF against Gaussian splatting by representation, memory, training, and rendering; BM25 against dense retrieval by lexical precision, semantic generalization, latency, and indexing. Mastery at these five levels transfers to methods invented after this book.

## Laboratory

The laboratory makes the central claims of the chapter measurable with small models on the scikit-learn digits and with synthetic data. It runs in about 13 seconds on a CPU.

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, math, itertools, time
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import SelectKBest, f_classif
rng = np.random.default_rng(0); torch.set_num_threads(8)

# 1. Sanity checks catch leakage: feature selection on all data before cross-validation, with pure-noise data.
Xn = rng.normal(size=(100, 5000)); yn = rng.integers(0, 2, 100); cv = StratifiedKFold(5, shuffle=True, random_state=0)
leaky = cross_val_score(LogisticRegression(max_iter=2000), SelectKBest(f_classif, k=20).fit_transform(Xn, yn), yn, cv=cv).mean()
clean = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=2000)), Xn, yn, cv=cv).mean()
print(f"noise features, random labels: leaky pipeline CV accuracy {leaky:.3f}, selection inside the folds {clean:.3f} (chance 0.5)")

# 2. Seed variance and paired comparison on digits: does dropout 0.2 help a small MLP trained on 300 examples?
X, y = load_digits(return_X_y=True); X = torch.tensor(X / 16.0, dtype=torch.float32); y = torch.tensor(y)
def train_mlp(seed, n_train=300, width=64, depth=1, dropout=0.0, wd=0.0, epochs=150, data_seed=None, return_net=False, noise=0.0):
    g = torch.Generator().manual_seed(1000 + (seed if data_seed is None else data_seed)); perm = torch.randperm(len(y), generator=g)
    tr, te = perm[:n_train], perm[1000:]
    torch.manual_seed(seed); layers, d_in = [], 64
    for _ in range(depth): layers += [nn.Linear(d_in, width), nn.ReLU(), nn.Dropout(dropout)]; d_in = width
    net = nn.Sequential(*layers, nn.Linear(d_in, 10)); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=wd)
    for _ in range(epochs):
        net.train(); xb = X[tr] + noise * torch.randn(len(tr), 64) if noise else X[tr]
        loss = F.cross_entropy(net(xb), y[tr]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): acc = (net(X[te]).argmax(1) == y[te]).float().mean().item()
    return (acc, sum(p.numel() for p in net.parameters())) if return_net else acc
seeds = range(10)
base = np.array([train_mlp(s) for s in seeds]); drop = np.array([train_mlp(s, dropout=0.2) for s in seeds])
print(f"baseline accuracy {base.mean():.4f} +- {base.std(ddof=1):.4f} (min {base.min():.4f}, max {base.max():.4f}); dropout {drop.mean():.4f} +- {drop.std(ddof=1):.4f}")
print(f"unpaired Welch t-test p = {stats.ttest_ind(drop, base, equal_var=False).pvalue:.4f}; paired t-test p = {stats.ttest_rel(drop, base).pvalue:.4f}; "
      f"sd of per-seed differences {np.std(drop - base, ddof=1):.4f}, correlation of paired runs {np.corrcoef(base, drop)[0, 1]:.2f}")
print(f"best single seed of each: baseline {base.max():.4f}, dropout {drop.max():.4f}; seed 0 alone: baseline {base[0]:.4f}, dropout {drop[0]:.4f}")

# 3. Winner's curse: pick the best of 30 random learning-rate/weight-decay settings on a validation split, then test.
def train_eval(lr, wd, seed=0, n_train=300):
    g = torch.Generator().manual_seed(7); perm = torch.randperm(len(y), generator=g); tr, va, te = perm[:n_train], perm[n_train:n_train + 150], perm[1000:]
    torch.manual_seed(seed); net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10)); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    for _ in range(100): loss = F.cross_entropy(net(X[tr]), y[tr]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return [(net(X[s]).argmax(1) == y[s]).float().mean().item() for s in (va, te)]
gaps = []
for trial in range(6):
    r = np.random.default_rng(trial); cfgs = [(10 ** r.uniform(-3.5, -1.5), 10 ** r.uniform(-4, -1)) for _ in range(30)]
    res = np.array([train_eval(lr, wd, seed=trial) for lr, wd in cfgs]); k = res[:, 0].argmax(); gaps.append(res[k, 0] - res[k, 1])
    if trial == 0: print(f"search 0: selected validation accuracy {res[k, 0]:.4f}, its test accuracy {res[k, 1]:.4f}; mean validation-minus-test over all 30 configs {np.mean(res[:, 0] - res[:, 1]):+.4f}")
print(f"winner's curse over 6 searches: selected validation minus test {np.mean(gaps):+.4f} +- {np.std(gaps, ddof=1):.4f}")

# 4. A 'new module' (a second hidden layer) against the original and a parameter-matched baseline, in a capacity-limited regime.
a_base = [train_mlp(s, depth=1, width=8, return_net=True) for s in seeds]; a_new = [train_mlp(s, depth=2, width=16, return_net=True) for s in seeds]
w_match = int(round((a_new[0][1] - 10) / 75)); a_match = [train_mlp(s, depth=1, width=w_match, return_net=True) for s in seeds]   # one layer: 75 w + 10 parameters
for name, res in [("one layer, width 8 (baseline)", a_base), ("two layers, width 16 ('new')", a_new), (f"one layer, width {w_match} (matched)", a_match)]:
    acc_ = np.array([a for a, _ in res]); print(f"{name:34s}: params {res[0][1]:5d}, accuracy {acc_.mean():.4f} +- {acc_.std(ddof=1) / math.sqrt(len(acc_)):.4f} (s.e.)")

# 5. Scaling-law extrapolation: a pure power law fitted on a narrow range misses a loss floor.
Ns = np.array([1e6, 2e6, 4e6, 8e6, 16e6, 32e6, 1e9]); A_, a_, Linf = 30.0, 0.3, 1.7
Ltrue = A_ * Ns ** -a_ + Linf; Lobs = Ltrue * np.exp(rng.normal(0, 0.005, len(Ns)))
fit = slice(0, 6); b, logc = np.polyfit(np.log(Ns[fit]), np.log(Lobs[fit]), 1)
p3, _ = curve_fit(lambda n, A, a, L: A * n ** -a + L, Ns[fit], Lobs[fit], p0=(10, 0.3, 1.0), maxfev=20000)
print(f"scaling fit on 1M-32M: pure power law slope {b:.3f}; predicted loss at 1B {np.exp(logc) * 1e9 ** b:.3f}, with a floor {p3[0] * 1e9 ** -p3[1] + p3[2]:.3f}, true {Ltrue[-1]:.3f}")
resid = np.log(Lobs[fit]) - (logc + b * np.log(Ns[fit]))
print(f"pure power-law residuals on the fitted range (log units): {np.round(resid, 4).tolist()}  (curved, not random)")
boots = []
for _ in range(300):
    idx = rng.integers(0, 6, 6)
    if len(set(idx)) < 3: continue
    try: pb, _ = curve_fit(lambda n, A, a, L: A * n ** -a + L, Ns[fit][idx], Lobs[fit][idx], p0=(10, 0.3, 1.0), maxfev=20000); boots.append(pb[0] * 1e9 ** -pb[1] + pb[2])
    except RuntimeError: pass
print(f"bootstrap 90% interval of the floor-model prediction at 1B: [{np.percentile(boots, 5):.3f}, {np.percentile(boots, 95):.3f}] from {len(boots)} resamples")

# 6. Choosing the next experiment by expected information gain.
H = ["bad data batch", "LR too high", "fp16 overflow", "comm. corruption"]; prior = np.array([0.3, 0.35, 0.2, 0.15])
experiments = {  # P(outcome 'problem disappears' | hypothesis)
    "halve the learning rate":        [0.1, 0.9, 0.5, 0.1],
    "skip the suspect data shard":    [0.95, 0.05, 0.05, 0.05],
    "run in fp32":                    [0.05, 0.1, 0.95, 0.1],
    "rerun on one node":              [0.1, 0.1, 0.1, 0.9],
    "rerun with a new seed":          [0.3, 0.3, 0.3, 0.3]}
Hent = lambda p: -(p[p > 0] * np.log2(p[p > 0])).sum()
for name, lik in experiments.items():
    lik = np.array(lik); eig = Hent(prior)
    for outcome in (lik, 1 - lik):
        po = (prior * outcome).sum(); eig -= po * Hent(prior * outcome / po)
    print(f"{name:30s}: expected information gain {eig:.3f} bits (prior entropy {Hent(prior):.3f})")

# 7. Testing a 'better conditioning' claim: advantage of a diagonal preconditioner over gradient descent grows with kappa.
def steps_to(kappa, precond, tol=1e-6):
    x = np.array([1.0, 1.0]); h = np.array([1.0, kappa]); lr = 1.0 / kappa if not precond else 1.0
    for t in range(1, 10 ** 7):
        g = h * x; x = x - lr * (g / h if precond else g)
        if 0.5 * (h * x ** 2).sum() < tol: return t
for kappa in (1, 10, 100, 1000):
    print(f"kappa {kappa:5d}: gradient descent {steps_to(kappa, False):6d} steps, diagonal preconditioning {steps_to(kappa, True)} step")

# 8. A 2x2 factorial design: model width x training-set size, 8 paired seeds, with the interaction estimated.
cells = {(w, n): np.array([train_mlp(s, n_train=n, width=w) for s in range(8)]) for w in (8, 64) for n in (100, 900)}
for k, v in cells.items(): print(f"width {k[0]:2d}, {k[1]} training examples: {v.mean():.4f} +- {v.std(ddof=1) / math.sqrt(8):.4f}")
eff_small = cells[(64, 100)] - cells[(8, 100)]; eff_large = cells[(64, 900)] - cells[(8, 900)]; inter = eff_large - eff_small
print(f"effect of width 64 vs 8: with 100 examples {eff_small.mean():+.4f}, with 900 {eff_large.mean():+.4f}; interaction {inter.mean():+.4f} +- {inter.std(ddof=1) / math.sqrt(8):.4f} (paired by seed)")
```

**Measured results.** *Leakage.* With 100 examples of 5,000 pure-noise features and random labels, selecting the 20 features most correlated with the labels on all the data and then cross-validating gave accuracy 0.870; doing the selection inside each fold gave 0.500. *Seeds and pairing.* Over ten seeds (each with its own data split and initialization), a one-hidden-layer MLP trained on 300 digits had test accuracy $`93.45\pm1.09\%`$ (standard deviation; range 90.97 to 94.98), and with dropout 0.2 it had $`93.41\pm1.12\%`$. The paired differences had standard deviation 0.45 points, because paired runs correlated at 0.92. Neither test found an effect ($p=0.94$ unpaired, $p=0.80$ paired), yet seed 0 alone, and likewise the best seed of each method, showed dropout ahead by 0.63 points. *Winner's curse.* Over six random searches of 30 learning-rate and weight-decay settings, the configuration with the best validation accuracy scored $2.27\pm1.38$ points lower on test than on validation, against 1.21 points for an average configuration in the first search, so selection added about one point of optimism. *Parameter matching.* A one-hidden-layer MLP of width 8 (610 parameters) reached $`83.1\pm1.7\%`$ (standard error); adding a second layer, with width 16 (1,482 parameters), raised it to $`90.3\pm0.6\%`$, which looks like a strong effect of the "new module"; a one-layer model of width 20 with the same parameter count (1,510) reached $`92.2\pm0.4\%`$, better than the "new module". *Scaling.* A pure power law fitted to losses from $10^6$ to $3.2\times10^7$ parameters predicted 1.590 at $10^9$ against a true 1.760, with curved residuals; a model with a floor predicted 1.755 with a 90% bootstrap interval of $[1.62,1.85]$. *Information gain.* For the loss-spike hypotheses with prior $(0.30,0.35,0.20,0.15)$, skipping the suspect shard had expected information gain 0.62 bits, running in FP32 0.44, halving the learning rate 0.42, rerunning on one node 0.29, and rerunning with a new seed exactly 0. *Conditioning.* Gradient descent took 63, 653, and 6,558 steps at $\kappa=10$, 100, and 1000; the diagonal preconditioner took one. *Interaction.* Width 64 instead of 8 added 16.4 points with 100 training examples and 10.7 with 900, an interaction of $-5.8\pm2.1$ points (paired by seed).

## Exercises

**Exercise 62.1.** Two hypotheses have prior probabilities 0.5 each. Experiment E1 has outcome "fixed" with probability 0.9 under $H_1$ and 0.1 under $H_2$. Experiment E2 has probabilities 0.6 and 0.4. Compute the expected information gain of each.

*Solution.* The prior entropy is 1 bit. For E1, each outcome has probability 0.5 and leaves posterior $(0.9,0.1)$ or $(0.1,0.9)$, with entropy $h(0.1)=0.469$ bits, so $\mathrm{EIG}=1-0.469=0.531$ bits. For E2, the posteriors are $(0.6,0.4)$ and $(0.4,0.6)$ with entropy 0.971, so $\mathrm{EIG}=0.029$ bits, eighteen times less. An experiment with weakly different predictions is nearly worthless, however cheap.

**Exercise 62.2.** A method adds 25% parameters and 25% FLOPs and improves accuracy by 1.5 points. Design the minimal set of controls, and state how each outcome would be read.

*Solution.* Train a baseline widened to the same parameter count and, separately, one trained 25% longer (FLOP-matched), with equal tuning budgets and paired seeds. If both controls close the gap, capacity or compute explains the gain. If the parameter-matched baseline closes it and the FLOP-matched one does not, capacity explains it. If neither closes it, the architecture contributes, and a mechanism-specific test comes next. Compare training and validation loss in every case to separate optimization from generalization.

**Exercise 62.3.** Why does a pure power law fitted over a narrow range overpredict improvement at large scale when the true curve has a floor, and what in the fit reveals it?

*Solution.* With $L=AN^{-\alpha}+L_\infty$, the local slope on a log–log plot is $-\alpha AN^{-\alpha}/(AN^{-\alpha}+L_\infty)$, whose magnitude shrinks as $N$ grows. A straight line fitted to a range extrapolates the average slope of that range beyond it, so it keeps descending where the true curve flattens. The fit's residuals are curved (the true log-loss is convex in $\log N$), which a residual plot shows even when $R^2$ is high.

**Exercise 62.4.** Give an example in which an ablation that removes a component improves performance although the component implements a useful mechanism.

*Solution.* A component that adds depth can make optimization harder, for example by placing the gradient path through an unnormalized block. Removing it eases optimization more than it removes useful capacity. Replacing the component with a parameter- and depth-matched identity-initialized block, or adding a residual path around it, would show whether the mechanism helps once the optimization cost is removed.

**Exercise 62.5.** Critique in five sentences: "Our new optimizer reaches the target loss in 30% fewer steps on a 1B model."

*Solution.* The claim is about steps, so it says nothing about wall-clock time or FLOPs if each step costs more. The comparison is fair only if AdamW received the same tuning budget, including the learning rate and schedule at this batch size. A single model size and seed cannot show reliability or how the gain scales. A decisive test reports time-to-target and FLOPs-to-target at three model sizes with paired seeds against a tuned baseline. If the claim is better conditioning, the advantage should grow with the condition number on a synthetic quadratic and with depth.

## Fundamentals and follow-up

### Claims and alternative explanations

**Fundamentals.** A model improves after an architectural change and a larger training set are introduced together. Which narrower claim does the observed comparison support?

**Follow-up.** Design a controlled study that can separate the two interventions and test whether they interact.

### Worked solutions

**Fundamentals.** The combined intervention improved the measured result under the reported setup. The comparison alone does not allocate the gain between architecture and data.

**Follow-up.** Run both architectures on both dataset sizes under a common evaluation and a declared training budget. Compute the architectural improvement separately at each size using matched runs. Subtract the two improvements to estimate an interaction. Report uncertainty across the experimental units, such as repeated training runs, and state how the data subsets were constructed.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Multiagent Learning (Fall 2026)](source:C03). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Miller, "Adding error bars to evals: a statistical approach to language model evaluations" (2024, arXiv:2411.00640). Dodge, Gururangan, Card, Schwartz, and Smith, "Show your work: improved reporting of experimental results" (EMNLP 2019, arXiv:1909.03004). Ioannidis, "Why most published research findings are false" (PLoS Medicine 2005). Gelman and Loken, "The garden of forking paths" (2013), and Gelman and Carlin, "Beyond power calculations: assessing type S (sign) and type M (magnitude) errors" (Perspectives on Psychological Science 2014). Platt, "Strong inference" (Science 1964), on designing experiments that exclude hypotheses. Shadish, Cook, and Campbell, *Experimental and Quasi-Experimental Designs for Generalized Causal Inference* (2002), for the four kinds of validity. Lindley, "On a measure of the information provided by an experiment" (Annals of Mathematical Statistics 1956), and Chaloner and Verdinelli, "Bayesian experimental design: a review" (Statistical Science 1995). Lipton and Steinhardt, "Troubling trends in machine learning scholarship" (2018). Henderson et al., "Deep reinforcement learning that matters" (AAAI 2018), on seeds and baselines. Melis, Dyer, and Blunsom, "On the state of the art of evaluation in neural language models" (ICLR 2018), and Musgrave, Belongie, and Lim, "A metric learning reality check" (ECCV 2020), on gains that vanish under fair tuning. Bouthillier et al., "Accounting for variance in machine learning benchmarks" (MLSys 2021). Dodge et al., "Show your work: improved reporting of experimental results" (EMNLP 2019), on expected validation performance as a function of tuning budget. Pineau et al., "Improving reproducibility in machine learning research" (JMLR 2021), and the NeurIPS reproducibility checklist. Kaplan et al., "Scaling laws for neural language models" (2020), Hoffmann et al., "Training compute-optimal large language models" (2022), and Besiroglu et al., "Chinchilla scaling: a replication attempt" (2024), on fitting and refitting scaling laws. Kapoor and Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science" (Patterns 2023). Gao, Schulman, and Hilton, "Scaling laws for reward model overoptimization" (ICML 2023). Hamming, "You and your research" (1986 talk). Hardt and Recht, *Patterns, Predictions, and Actions* ([B05](source:B05)), on the holdout method and benchmark reuse, and Chapter 4 of this book for the statistics.
